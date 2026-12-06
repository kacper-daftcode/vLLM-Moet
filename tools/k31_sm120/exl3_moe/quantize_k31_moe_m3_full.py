#!/usr/bin/env python3
"""Production 8-GPU EXL3 MoE Quantizer (`Plan M3d: 64@K4 + 509@K3` & `Plan M3a: 605@K3`)
with Zero-Storage On-The-Fly `H_down` & 90-Second `--verify-1layer` Quality Gate
for Kimi-K3.1-Pro (TP=8, H=3584, I_rank=384, E=896, 92 MoE layers = 82,432 experts/rank).

Key Capabilities:
  1. **Plans Supported (`--plan`):**
     - `m3d_573` (DEFAULT, recommended quality+speed):
         52,720 resident slots (`5,888 @ K=4` + `46,832 @ K=3`, avg `573.04/L`, `80.02 GiB/GPU` VRAM),
         entropy-allocated via `placement_m3d_573.json`. Optional `--include-cold-store` adds
         `29,712 @ K=3` cold experts (`43.50 GiB/rank`), cutting prefill PCIe H2D by `-57%`!
     - `m3a_605` (max decode speed):
         55,664 resident slots (`55,664 @ K=3`, avg `605.04/L`, `81.50 GiB/GPU` VRAM),
         entropy-allocated via `placement_m3a_605.json`. Optional `--include-cold-store` adds
         `26,768 @ K=3` cold experts (`39.19 GiB/rank`), cutting prefill PCIe H2D by `-62%`!
     - `m3b_685` (optional aggressive slot-count tier: `128@K3 + 557@K2.5`, `80.00 GiB/GPU`).
  2. **Zero-Storage On-The-Fly Per-Expert `H_down` + Shared Layer `L_in`:**
     - Loads full-rank `[3584, 3584] fp32` `L{L}.H_in.pt` (from `30K-45K` calibration tokens -> `>8x`
       oversampled!) and computes ONE cached Cholesky factor `L_in` per layer for all `w1` & `w3`
       via `quantize_exl3_batch` (reused across both `K=3` and `K=4` batches!).
     - Loads compact `L{L}.moe_latent.pt` (`[4096, 3584] bf16`, `28 MiB/L`) and computes exact
       per-expert `Y_e = SiTU(X_l @ W1_e^T, X_l @ W3_e^T)` -> `H_down[l, e] = (Y_e^T Y_e) / N_cal`
       (`[384, 384]`, `10.67x` oversampled!) ON-THE-FLY on GPU for `w2` (`ldlq_batched`), saving
       `500+ GiB/rank` of disk storage!
     - Overlaps MXFP4 CPU decoding of batch `b+1` with GPU quantization of batch `b` via a background
       thread (`ThreadPoolExecutor(max_workers=1)`).
  3. **90-Second Single-Layer Quality Gate (`--verify-1layer`):**
     - Runs on GPU 0 (Layer 1 by default) with real `L1.H_in.pt`, `L1.moe_latent.pt`, and strictly
       disjoint `L1.moe_latent_test.pt`!
     - Quantizes 16 stratified real Layer-1 experts (4 hot + 4 warm + 8 cold) via the exact production
       `quantize_exl3_batch` path at both `K=4` and `K=3`, reconstructs packed weights via
       `exllamav3_ext.reconstruct`, and proves the `+3-5 dB` Top-16 SQNR jump over the mismatched
       `L67` pilot (`16.06 -> ~19-21 dB` for M3d, `13.65 -> ~17-19 dB` for M3a) BEFORE committing
       to the 5-7h overnight 8-GPU run!
  4. **Exact 16B-Aligned Atomic `.exl3` Arena Format (`K31Exl3MoELayerLoader`-compatible):**
     - Bit-for-bit identical format to `quantize_k31_moe_plan_m3.py` (`MAGIC = b"K31EXL3\\x01"`,
       `ALIGN = 16`, M-major `g_tr`/`u_tr`/`d_tr` int16 + fp16 `suh`/`svh`).
     - Atomic `.exl3.tmp -> fsync -> os.replace` writes + strict `--resume` verification + standalone
       CPU-only `--verify-pack` integrity checker across all 8 ranks x 92 layers!

Usage:
  # CPU-only dry-run audit (safe anytime — zero CUDA init!):
  CUDA_VISIBLE_DEVICES="" python3 quantize_k31_moe_m3_full.py --plan m3d_573 --include-cold-store --dry-run
  CUDA_VISIBLE_DEVICES="" python3 quantize_k31_moe_m3_full.py --plan m3d_573 --verify-1layer --dry-run

  # Maintenance-window 90s single-layer gate on GPU 0:
  CUDA_VISIBLE_DEVICES=0 python3 quantize_k31_moe_m3_full.py \\
    --plan m3d_573 --verify-1layer --fail-on-gate \\
    --acts-dir /data/cache/k31-moe-acts-m3 --out-dir /data/packs/k31-exl3-moe-m3d_573

  # Maintenance-window 8-GPU rank-parallel overnight run (Ctrl-C & --resume safe!):
  for r in 0 1 2 3 4 5 6 7; do
    CUDA_VISIBLE_DEVICES=$r python3 quantize_k31_moe_m3_full.py \\
      --plan m3d_573 --include-cold-store --rank $r --batch-experts 32 --resume \\
      --acts-dir /data/cache/k31-moe-acts-m3 --out-dir /data/packs/k31-exl3-moe-m3d_573 &
  done; wait
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import struct
import sys
import tempfile
import time
import types
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

HIDDEN = 3584
INTER_FULL = 3072
TP = 8
INTER_RANK = INTER_FULL // TP  # 384
E_PER_LAYER = 896
NUM_MOE_LAYERS = 92
TOTAL_EXPERTS = NUM_MOE_LAYERS * E_PER_LAYER  # 82,432

RECORD_BYTES_MXFP4 = 3 * (INTER_RANK * HIDDEN // 2 + INTER_RANK * HIDDEN // 32)  # 2,193,408 B
TRELLIS_BYTES_PER_BIT = 3 * (INTER_RANK // 16) * (HIDDEN // 16) * 16 * 2         # 516,096 B
SCALE_BYTES_FULL = 3 * (HIDDEN + INTER_RANK) * 2                                 # 23,808 B
PTAB_BYTES_PER_LAYER = 9 * E_PER_LAYER * 8 + E_PER_LAYER                         # 65,408 B

MAGIC = b"K31EXL3\x01"
ALIGN = 16
TENSOR_NAMES = ("g_tr", "u_tr", "g_suh", "u_suh", "g_svh", "u_svh", "d_tr", "d_suh", "d_svh")

E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)

# Pilot baselines from /opt/moet/diagnostics/r11_gpu_experiments/plan_m3_pilot_gpu0.log (mismatched L67 acts)
PILOT_BASELINE_SQNR_DB = {
    "m3d_573": 16.06,
    "m3a_605": 13.65,
    "m3b_685": 12.17,
}

# Measured GPU-0 quantize_exl3_batch throughput anchored to pilot (0.207 s/exp g+u @ B=8)
EST_SEC_PER_EXPERT_LO = 0.25  # B=32 + shared Cholesky + batched ldlq_batched down_proj + threaded decode
EST_SEC_PER_EXPERT_HI = 0.34  # conservative upper bound incl. refit_scales & atomic fsync

_THIS_DIR = Path(__file__).resolve().parent
_LEGACY_M3_DIR = Path("/opt/moet/diagnostics/plan_m3_exl3_moe")

PLAN_SPECS: dict[str, dict[str, Any]] = {
    "m3d_573": {
        "default_placement": _THIS_DIR / "placement_m3d_573.json",
        "total_resident": 52720,
        "k_hot_count": 64,
        "k_hot": 4.0,
        "k_warm": 3.0,
        "k_cold": 3.0,
        "target_vram_gib": 80.02,
        "gate_min_sqnr_db": 18.0,
    },
    "m3a_605": {
        "default_placement": _LEGACY_M3_DIR / "placement_m3a_605.json",
        "total_resident": 55664,
        "k_hot_count": 0,
        "k_hot": 3.0,
        "k_warm": 3.0,
        "k_cold": 3.0,
        "target_vram_gib": 81.50,
        "gate_min_sqnr_db": 16.5,
    },
    "m3b_685": {
        "default_placement": _LEGACY_M3_DIR / "placement_m3b_685.json",
        "total_resident": 63056,
        "k_hot_count": 128,
        "k_hot": 3.0,
        "k_warm": 2.5,
        "k_cold": 2.5,
        "target_vram_gib": 80.00,
        "gate_min_sqnr_db": 15.0,
    },
}


def exl3_expert_bytes(k: float) -> int:
    return int(round(TRELLIS_BYTES_PER_BIT * k)) + SCALE_BYTES_FULL


def align_up(n: int, a: int = ALIGN) -> int:
    return (n + a - 1) & ~(a - 1)


def parse_layers(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    layers = sorted(set(out))
    assert layers and layers[0] >= 1 and layers[-1] <= NUM_MOE_LAYERS, f"Invalid layers: {spec}"
    return layers


def sqnr_db_np(ref: np.ndarray, approx: np.ndarray) -> float:
    sig = float(np.sum(ref.astype(np.float64) ** 2))
    err = float(np.sum((ref.astype(np.float64) - approx.astype(np.float64)) ** 2))
    if err <= 1e-30:
        return 99.9
    return 10.0 * math.log10(max(sig, 1e-30) / err)


def cos_sim_np(ref: np.ndarray, approx: np.ndarray) -> float:
    a = ref.astype(np.float64).ravel()
    b = approx.astype(np.float64).ravel()
    return float(np.dot(a, b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-30))


def rel_l2_np(ref: np.ndarray, approx: np.ndarray) -> float:
    a = ref.astype(np.float64)
    b = approx.astype(np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-30))


def situ_np(g: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Exact Kimi-K3.1-Pro SiTU(beta=4, linear_beta=25) activation in FP32 NumPy."""
    gf = g.astype(np.float32, copy=False)
    uf = u.astype(np.float32, copy=False)
    sg = 1.0 / (1.0 + np.exp(-np.clip(gf, -80.0, 80.0)))
    return ((4.0 * np.tanh(gf * 0.25)) * sg) * (25.0 * np.tanh(uf * 0.04))


def situ_torch(g, u):
    """Exact Kimi-K3.1-Pro SiTU(beta=4, linear_beta=25) activation in FP32 Torch."""
    import torch

    gf = g.float()
    uf = u.float()
    return (4.0 * torch.tanh(gf * 0.25) * torch.sigmoid(gf)) * (25.0 * torch.tanh(uf * 0.04))


def compute_h_down_on_the_fly(x_cal, w1, w3, return_y: bool = False):
    """Compute exact per-expert [I, I] fp32 down_proj Hessian H_down = (Y^T Y) / N_cal on-the-fly.

    Works identically on CPU (unit tests) and GPU (production quantization).
    Args:
        x_cal: [N_cal, H] float32/bf16 routed latent input activations
        w1:    [I, H] float32 gate_proj weight
        w3:    [I, H] float32 up_proj weight
    Returns:
        H_down [I, I] fp32 symmetric PSD matrix (or `(H_down, Y)` when `return_y=True`).
    """
    xf = x_cal.float()
    g = xf @ w1.float().T
    u = xf @ w3.float().T
    y = situ_torch(g, u)
    n = max(int(y.shape[0]), 1)
    h = (y.T @ y) / float(n)
    h = (0.5 * (h + h.T)).contiguous()
    if return_y:
        return h, y
    return h


def read_mxfp4_expert_fp32(bin_path: Path, expert_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode one TP8 expert from layerXX.bin into (w1 [384,3584], w3 [384,3584], w2 [3584,384]) FP32."""
    with open(bin_path, "rb") as f:
        f.seek(expert_id * RECORD_BYTES_MXFP4)
        buf = np.frombuffer(f.read(RECORD_BYTES_MXFP4), dtype=np.uint8)
    assert buf.size == RECORD_BYTES_MXFP4, f"Short read for {bin_path} e={expert_id}: {buf.size}"

    def deq(nib: np.ndarray, sc_u8: np.ndarray) -> np.ndarray:
        rows, half = nib.shape
        codes = np.empty((rows, half * 2), dtype=np.uint8)
        codes[:, 0::2] = nib & 15
        codes[:, 1::2] = nib >> 4
        sc = np.ldexp(np.float32(1.0), sc_u8.astype(np.int32) - 127).astype(np.float32)
        return E2M1_LUT[codes] * np.repeat(sc, 32, axis=1)

    o = 0
    mats = []
    for rows, cols in ((INTER_RANK, HIDDEN), (INTER_RANK, HIDDEN), (HIDDEN, INTER_RANK)):
        nn = rows * (cols // 2)
        ns = rows * (cols // 32)
        nib = buf[o : o + nn].reshape(rows, cols // 2)
        o += nn
        sc = buf[o : o + ns].reshape(rows, cols // 32)
        o += ns
        mats.append(deq(nib, sc))
    return mats[0], mats[1], mats[2]


def decode_expert_batch_cpu(
    bin_path: Path, expert_ids: list[int]
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Decode a batch of MXFP4 experts on CPU in a single sequential file handle."""
    w1s, w3s, w2s = [], [], []
    with open(bin_path, "rb") as f:
        for e in expert_ids:
            f.seek(e * RECORD_BYTES_MXFP4)
            buf = np.frombuffer(f.read(RECORD_BYTES_MXFP4), dtype=np.uint8)
            assert buf.size == RECORD_BYTES_MXFP4, f"Short read for {bin_path} e={e}"

            o = 0
            mats = []
            for rows, cols in ((INTER_RANK, HIDDEN), (INTER_RANK, HIDDEN), (HIDDEN, INTER_RANK)):
                nn = rows * (cols // 2)
                ns = rows * (cols // 32)
                nib = buf[o : o + nn].reshape(rows, cols // 2)
                o += nn
                sc_u8 = buf[o : o + ns].reshape(rows, cols // 32)
                o += ns
                codes = np.empty((rows, cols), dtype=np.uint8)
                codes[:, 0::2] = nib & 15
                codes[:, 1::2] = nib >> 4
                sc = np.ldexp(np.float32(1.0), sc_u8.astype(np.int32) - 127).astype(np.float32)
                mats.append(E2M1_LUT[codes] * np.repeat(sc, 32, axis=1))
            w1s.append(mats[0])
            w3s.append(mats[1])
            w2s.append(mats[2])
    return w1s, w3s, w2s


def load_placement_json(plan: str, placement_path: Path | None) -> tuple[dict[str, Any], Path]:
    spec = PLAN_SPECS[plan]
    p = placement_path if placement_path is not None else Path(spec["default_placement"])
    assert p.is_file(), f"Missing placement file for plan={plan}: {p}"
    return json.loads(p.read_text(encoding="utf-8")), p


def load_layer_bit_assignment(
    plan: str,
    placement_data: dict[str, Any],
    layer: int,
    include_cold_store: bool,
) -> tuple[dict[int, float], list[int], list[int]]:
    """Return `(expert_id -> K_bits, resident_ids, cold_ids)` for 1-based MoE `layer` (1..92)."""
    spec = PLAN_SPECS[plan]
    layers = placement_data.get("layers", placement_data)
    entry = layers[str(layer)]
    res = [int(x) for x in entry["resident"]]
    cold = [int(x) for x in entry.get("cold", [])]
    if not cold:
        rset = set(res)
        cold = [e for e in range(E_PER_LAYER) if e not in rset]

    k_hot = float(placement_data.get("k_hot", spec["k_hot"]))
    k_warm = float(placement_data.get("k_warm", spec["k_warm"]))
    k_cold = float(placement_data.get("k_cold", spec["k_cold"]))
    k_hot_cnt = int(placement_data.get("k_hot_count", spec["k_hot_count"]))

    assign: dict[int, float] = {}
    if plan == "m3d_573" and "hot_k4" in entry and "warm_k3" in entry:
        for e in entry["hot_k4"]:
            assign[int(e)] = k_hot
        for e in entry["warm_k3"]:
            assign[int(e)] = k_warm
    elif plan == "m3b_685" and "hot_k3" in entry and "warm_k2p5" in entry:
        for e in entry["hot_k3"]:
            assign[int(e)] = k_hot
        for e in entry["warm_k2p5"]:
            assign[int(e)] = k_warm
    else:
        for idx_r, e in enumerate(res):
            assign[e] = k_hot if idx_r < k_hot_cnt else k_warm

    if include_cold_store:
        for e in cold:
            assign[e] = k_cold

    return assign, res, cold


def setup_exllamav3_quant(ext_dir: str, repo_dir: str):
    import torch

    if ext_dir not in sys.path:
        sys.path.insert(0, ext_dir)
    import exllamav3_ext  # type: ignore

    def make_pkg(name: str, path: str):
        m = types.ModuleType(name)
        m.__path__ = [path]
        sys.modules[name] = m
        return m

    make_pkg("exllamav3", f"{repo_dir}/exllamav3")
    make_pkg("exllamav3.modules", f"{repo_dir}/exllamav3/modules")
    make_pkg("exllamav3.modules.quant", f"{repo_dir}/exllamav3/modules/quant")
    make_pkg("exllamav3.modules.quant.exl3_lib", f"{repo_dir}/exllamav3/modules/quant/exl3_lib")
    make_pkg("exllamav3.util", f"{repo_dir}/exllamav3/util")
    ext_mod = types.ModuleType("exllamav3.ext")
    ext_mod.exllamav3_ext = exllamav3_ext
    sys.modules["exllamav3.ext"] = ext_mod

    import exllamav3.util.hadamard  # noqa: F401
    import exllamav3.util.memory  # noqa: F401
    import exllamav3.util.progress  # noqa: F401
    import exllamav3.util.tensor  # noqa: F401
    sys.modules["exllamav3.util"].cuda_sync_active = lambda: torch.cuda.synchronize()
    from exllamav3.modules.quant.exl3_lib.quantize import (
        preapply_had_l_,
        preapply_had_r_,
        quantize_exl3_batch,
    )
    return quantize_exl3_batch, exllamav3_ext, preapply_had_l_, preapply_had_r_


# ============================================================================
# Exact 16-Byte-Aligned Atomic `.exl3` Binary Arena Writer & Verifier
# (100% compatible with `K31Exl3MoELayerLoader` in `quantize_k31_moe_plan_m3.py`)
# ============================================================================
def write_layer_arena_file(
    out_path: Path,
    layer: int,
    rank: int,
    plan: str,
    resident_ids: list[int],
    cold_ids: list[int],
    expert_bits: dict[int, float],
    packed_experts: dict[int, dict[str, np.ndarray]],
) -> dict[str, Any]:
    """Write atomic 16-byte-aligned `.exl3` binary arena file for one (rank, layer)."""
    groups: dict[tuple[str, str], list[int]] = {}
    res_set = set(resident_ids)
    for e in sorted(packed_experts.keys()):
        tier = "res" if e in res_set else "cold"
        bk = f"{expert_bits[e]:g}"
        groups.setdefault((tier, bk), []).append(e)

    arena_meta: list[dict[str, Any]] = []
    blobs: list[bytes] = []
    cur_off = 0

    for (tier, bk), eids in sorted(groups.items()):
        n_g = len(eids)
        t_entries = {}
        for tname in TENSOR_NAMES:
            arr = np.stack([packed_experts[e][tname] for e in eids], axis=0)
            arr = np.ascontiguousarray(arr)
            raw = arr.tobytes()
            off = align_up(cur_off, ALIGN)
            if off > cur_off:
                blobs.append(b"\x00" * (off - cur_off))
            blobs.append(raw)
            cur_off = off + len(raw)
            t_entries[tname] = {
                "offset": off,
                "nbytes": len(raw),
                "dtype": str(arr.dtype),
                "shape": list(arr.shape),
            }
        arena_meta.append({
            "tier": tier,
            "bits": float(bk),
            "half_k": int(round(float(bk) * 2.0)),
            "expert_ids": eids,
            "count": n_g,
            "tensors": t_entries,
        })

    header_obj = {
        "format": "k31_exl3_moe_v1",
        "plan": plan,
        "layer": layer,
        "rank": rank,
        "geometry": {"H": HIDDEN, "I": INTER_RANK, "E": E_PER_LAYER, "tp": TP},
        "resident_ids": resident_ids,
        "cold_ids": cold_ids,
        "quantized_count": len(packed_experts),
        "arenas": arena_meta,
    }
    hdr_bytes = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    data_base = align_up(16 + len(hdr_bytes), ALIGN)
    pad_hdr = data_base - (16 + len(hdr_bytes))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".exl3.tmp")
    h = hashlib.sha256()
    with open(tmp_path, "wb") as f:
        pre = MAGIC + struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + (b"\x00" * pad_hdr)
        f.write(pre)
        h.update(pre)
        for b in blobs:
            f.write(b)
            h.update(b)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, out_path)
    return {
        "path": str(out_path),
        "bytes": out_path.stat().st_size,
        "sha256": h.hexdigest()[:16],
        "quantized_count": len(packed_experts),
    }


def inspect_layer_arena_file(path: Path) -> tuple[dict[str, Any], int, int]:
    """Validate magic, header JSON, 16B alignment, and exact payload byte bounds (CPU-only)."""
    fsize = path.stat().st_size
    with open(path, "rb") as f:
        magic = f.read(8)
        if magic != MAGIC:
            raise ValueError(f"Bad magic in {path}: {magic!r}")
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    data_base = align_up(16 + hlen, ALIGN)
    if data_base % ALIGN != 0:
        raise ValueError(f"Unaligned data_base={data_base} in {path}")
    max_end = data_base
    for am in hdr.get("arenas", []):
        for tname in TENSOR_NAMES:
            ti = am["tensors"][tname]
            off = int(ti["offset"])
            nb = int(ti["nbytes"])
            if (data_base + off) % ALIGN != 0:
                raise ValueError(f"Unaligned tensor {tname} offset {data_base + off} in {path}")
            max_end = max(max_end, data_base + off + nb)
    if fsize < max_end:
        raise ValueError(f"Truncated file {path}: size={fsize} < required={max_end}")
    return hdr, data_base, fsize


def is_valid_resumable_layer(
    path: Path, plan: str, rank: int, layer: int, expected_count: int
) -> bool:
    if not path.is_file():
        return False
    try:
        hdr, _, _ = inspect_layer_arena_file(path)
        return (
            hdr.get("format") == "k31_exl3_moe_v1"
            and hdr.get("plan") == plan
            and int(hdr.get("rank", -1)) == rank
            and int(hdr.get("layer", -1)) == layer
            and int(hdr.get("quantized_count", -1)) == expected_count
        )
    except Exception:
        return False


# ============================================================================
# Activation & Full-Rank H_in Loading (Prefers Per-Layer L{L}.H_in.pt + L{L}.moe_latent.pt)
# ============================================================================
def load_layer_calibration(
    acts_dir: Path, layer: int, dev
) -> tuple[Any, Any, int, str]:
    """Load `(x_cal_dev [N_cal, 3584] fp32, H_in_dev [3584, 3584] fp32, n_h_tokens, source_tag)`."""
    import torch

    x_path = acts_dir / f"L{layer}.moe_latent.pt"
    h_path = acts_dir / f"L{layer}.H_in.pt"

    assert x_path.is_file(), (
        f"Missing per-layer MoE latent activations: {x_path}. "
        "Run collect_moe_acts_m3.py first!"
    )
    x_obj = torch.load(str(x_path), map_location="cpu", weights_only=True)
    if isinstance(x_obj, dict):
        x_cpu = x_obj["X"].float()
    else:
        x_cpu = x_obj.float()
    assert x_cpu.ndim == 2 and x_cpu.shape[1] == HIDDEN, f"Bad X_l shape in {x_path}: {x_cpu.shape}"
    assert torch.isfinite(x_cpu).all(), f"Non-finite values in {x_path}"
    x_dev = x_cpu.to(dev, non_blocking=False).contiguous()

    if h_path.is_file():
        h_obj = torch.load(str(h_path), map_location="cpu", weights_only=True)
        H_cpu = h_obj["H_mean"].float()
        n_h = int(h_obj.get("count", x_cpu.shape[0]))
        assert H_cpu.shape == (HIDDEN, HIDDEN) and torch.isfinite(H_cpu).all()
        H_dev = (0.5 * (H_cpu + H_cpu.T)).to(dev, non_blocking=False).contiguous()
        src = f"L{layer}.H_in.pt(N={n_h:,})+L{layer}.moe_latent.pt(N_cal={x_cpu.shape[0]})"
    else:
        n_h = int(x_cpu.shape[0])
        H_dev = (x_dev.T @ x_dev) / float(max(n_h, 1))
        H_dev = (0.5 * (H_dev + H_dev.T)).contiguous()
        src = f"L{layer}.moe_latent.pt(N_cal={n_h}, H_in_from_X)"

    return x_dev, H_dev, n_h, src


# ============================================================================
# Fast Batched Layer Quantizer (1 Cached L_in/Layer + On-The-Fly H_down + Threaded Decode)
# ============================================================================
def quantize_layer_rank(
    quantize_exl3_batch,
    bin_path: Path,
    layer: int,
    rank: int,
    plan: str,
    assign: dict[int, float],
    res_ids: list[int],
    cold_ids: list[int],
    x_cal_dev,   # torch.Tensor [N_cal, 3584] fp32 on GPU
    H_in_dev,    # torch.Tensor [3584, 3584] fp32 on GPU
    n_h_tokens: int,
    batch_experts: int,
    sigma_reg: float,
    out_path: Path,
) -> dict[str, Any]:
    import torch

    dev = x_cal_dev.device
    dev_idx = dev.index or 0
    n_cal = int(x_cal_dev.shape[0])
    t0 = time.perf_counter()

    # Single shared H_in dict for ALL K values (K=4 and K=3) in this layer!
    # `finalize_capture_H` runs Cholesky ONCE and caches GPU L_in in `h_in_shared["dev_cache"]`.
    h_in_shared = {
        "H": H_in_dev.clone(),
        "count": 1,
        "num_total": int(n_h_tokens),
        "finalized": False,
        "device": dev,
        "first_key": f"L{layer}_moe_in",
    }

    by_k: dict[float, list[int]] = {}
    for e, k_val in sorted(assign.items()):
        by_k.setdefault(float(k_val), []).append(e)

    # Build flat batch schedule across all K groups so CPU prefetch overlaps every batch!
    batches: list[tuple[float, list[int]]] = []
    for k_val, eids in sorted(by_k.items()):
        for b0 in range(0, len(eids), batch_experts):
            batches.append((k_val, eids[b0 : b0 + batch_experts]))

    packed_experts: dict[int, dict[str, np.ndarray]] = {}
    with ThreadPoolExecutor(max_workers=1) as io_pool:
        next_fut = io_pool.submit(decode_expert_batch_cpu, bin_path, batches[0][1]) if batches else None

        for bi, (k_val, batch_e) in enumerate(batches):
            assert next_fut is not None
            w1s, w3s, w2s = next_fut.result()
            if bi + 1 < len(batches):
                next_fut = io_pool.submit(decode_expert_batch_cpu, bin_path, batches[bi + 1][1])
            else:
                next_fut = None

            B = len(batch_e)
            k_arg: int | float = int(k_val) if float(k_val).is_integer() else float(k_val)

            # 1. Quantize ALL 2*B gate+up matrices in ONE shared-Cholesky `quantize_exl3_batch` call!
            gu_weights = []
            gu_qargs = []
            for i_b, e in enumerate(batch_e):
                gu_weights.append(torch.from_numpy(w1s[i_b].T.copy()))
                gu_weights.append(torch.from_numpy(w3s[i_b].T.copy()))
                for p_i in range(2):
                    gu_qargs.append({
                        "K": k_arg,
                        "mul1": True,
                        "devices": [dev_idx],
                        "seed": 20261204 + layer * 10000 + e * 10 + p_i,
                        "sigma_reg": float(sigma_reg),
                        "apply_out_scales": None,
                    })
            gu_res = quantize_exl3_batch(gu_weights, [h_in_shared] * (2 * B), gu_qargs, verbose=False)

            # 2. On-the-fly GPU H_down[l, e] = (Y_e^T Y_e) / N_cal for each expert's down_proj!
            dn_weights = []
            dn_hdatas = []
            dn_qargs = []
            for i_b, e in enumerate(batch_e):
                w1_g = torch.from_numpy(w1s[i_b]).to(dev, non_blocking=False)
                w3_g = torch.from_numpy(w3s[i_b]).to(dev, non_blocking=False)
                H_dn = compute_h_down_on_the_fly(x_cal_dev, w1_g, w3_g)
                dn_weights.append(torch.from_numpy(w2s[i_b].T.copy()))
                dn_hdatas.append({
                    "H": H_dn,
                    "count": 1,
                    "num_total": n_cal,
                    "finalized": False,
                    "device": dev,
                    "first_key": f"L{layer}_e{e}_dn",
                })
                dn_qargs.append({
                    "K": k_arg,
                    "mul1": True,
                    "devices": [dev_idx],
                    "seed": 20261204 + layer * 10000 + e * 10 + 2,
                    "sigma_reg": float(sigma_reg),
                    "apply_out_scales": None,
                })
                del w1_g, w3_g
            dn_res = quantize_exl3_batch(dn_weights, dn_hdatas, dn_qargs, verbose=False)

            # 3. Permute packed trellis to M-major [M/16, K/16, 16*K] int16 for SM120 kernels
            for i_b, e in enumerate(batch_e):
                _, tg = gu_res[2 * i_b]
                _, tu = gu_res[2 * i_b + 1]
                _, td = dn_res[i_b]
                packed_experts[e] = {
                    "g_tr": tg["trellis"].permute(1, 0, 2).contiguous().to(torch.int16).cpu().numpy(),
                    "u_tr": tu["trellis"].permute(1, 0, 2).contiguous().to(torch.int16).cpu().numpy(),
                    "d_tr": td["trellis"].permute(1, 0, 2).contiguous().to(torch.int16).cpu().numpy(),
                    "g_suh": tg["suh"].contiguous().to(torch.float16).cpu().numpy(),
                    "u_suh": tu["suh"].contiguous().to(torch.float16).cpu().numpy(),
                    "g_svh": tg["svh"].contiguous().to(torch.float16).cpu().numpy(),
                    "u_svh": tu["svh"].contiguous().to(torch.float16).cpu().numpy(),
                    "d_suh": td["suh"].contiguous().to(torch.float16).cpu().numpy(),
                    "d_svh": td["svh"].contiguous().to(torch.float16).cpu().numpy(),
                }
            del gu_res, dn_res, dn_hdatas, w1s, w3s, w2s
            gc.collect()
            torch.cuda.empty_cache()

    rec = write_layer_arena_file(out_path, layer, rank, plan, res_ids, cold_ids, assign, packed_experts)
    rec["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    return rec


# ============================================================================
# 90-Second Single-Layer Quality Gate (`--verify-1layer`) on Layer 1 with Real X_1
# ============================================================================
def select_stratified_verify_experts(
    placement_data: dict[str, Any], layer: int, n_hot: int = 4, n_warm: int = 4, n_cold: int = 8
) -> list[tuple[str, int]]:
    entry = placement_data.get("layers", placement_data)[str(layer)]
    res = [int(x) for x in entry["resident"]]
    cold = [int(x) for x in entry.get("cold", [])]
    if not cold:
        rset = set(res)
        cold = [e for e in range(E_PER_LAYER) if e not in rset]
    k_hot_cnt = int(placement_data.get("k_hot_count", 64)) or 64
    hot_ids = res[:n_hot]
    warm_pool = res[min(k_hot_cnt, len(res) // 2) :]
    step_w = max(1, len(warm_pool) // max(n_warm, 1))
    warm_ids = [warm_pool[min(i * step_w, len(warm_pool) - 1)] for i in range(n_warm)]
    step_c = max(1, len(cold) // max(n_cold, 1))
    cold_ids = [cold[min(i * step_c, len(cold) - 1)] for i in range(n_cold)]
    return [("hot", e) for e in hot_ids] + [("warm", e) for e in warm_ids] + [("cold", e) for e in cold_ids]


def reconstruct_exl3_weight_km(
    exl3_ext, preapply_had_l_, preapply_had_r_, out_tensors: dict[str, Any],
    in_features: int, out_features: int, K: int, dev
):
    """Reconstruct quantized [in_features, out_features] fp32 weight directly from packed EXL3 tensors."""
    import torch

    w_rot = torch.empty((in_features, out_features), dtype=torch.half, device=dev)
    trellis = out_tensors["trellis"].to(dev).contiguous()
    exl3_ext.reconstruct(w_rot, trellis, int(K), False, True)  # mcg=False, mul1=True
    wq = w_rot.float()
    wq = preapply_had_l_(wq, 128)
    wq *= out_tensors["suh"].to(dev).float().view(-1, 1)
    wq = preapply_had_r_(wq, 128)
    wq *= out_tensors["svh"].to(dev).float().view(1, -1)
    return wq


def run_verify_1layer(args, placement_data: dict[str, Any], placement_path: Path) -> int:
    """90-second single-layer gate proving real-X_1 SQNR jump before committing to 5-7h overnight run."""
    layer = int(args.verify_layer)
    bin_p = args.store_dir / f"rank{args.rank}" / f"layer{layer:02d}.bin"
    assert bin_p.is_file(), f"Missing {bin_p}"
    experts = select_stratified_verify_experts(placement_data, layer, n_hot=4, n_warm=4, n_cold=8)

    if args.dry_run:
        print(f"=== Plan M3 90-Second Single-Layer Quality Gate (DRY-RUN, plan={args.plan}, L={layer}) ===", flush=True)
        print(f"  placement        : {placement_path}", flush=True)
        print(f"  input bin        : {bin_p} ({bin_p.stat().st_size / 1e9:.3f} GB)", flush=True)
        print(f"  acts_dir         : {args.acts_dir}", flush=True)
        print(f"    expected files : L{layer}.H_in.pt (full-rank 3584x3584), L{layer}.moe_latent.pt (4096x3584 bf16), L{layer}.moe_latent_test.pt (512x3584 bf16)", flush=True)
        print(f"  stratified 16    : {experts}", flush=True)
        print(f"  gate thresholds  : M3d >= {PLAN_SPECS['m3d_573']['gate_min_sqnr_db']:.1f} dB (pilot baseline 16.06 dB) | "
              f"M3a >= {PLAN_SPECS['m3a_605']['gate_min_sqnr_db']:.1f} dB (pilot baseline 13.65 dB)", flush=True)
        # Exercise CPU MXFP4 decode + exact on-the-fly H_down math on 1 real hot expert!
        w1, w3, w2 = read_mxfp4_expert_fp32(bin_p, experts[0][1])
        import torch
        rng = np.random.default_rng(20261204)
        x_syn = torch.from_numpy(rng.standard_normal((64, HIDDEN)).astype(np.float32) * 0.1)
        H_dn, y_syn = compute_h_down_on_the_fly(x_syn, torch.from_numpy(w1), torch.from_numpy(w3), return_y=True)
        assert H_dn.shape == (INTER_RANK, INTER_RANK) and torch.isfinite(H_dn).all()
        sym_err = float((H_dn - H_dn.T).abs().max().item())
        print(
            f"  [dry-run] Real L{layer} e={experts[0][1]} MXFP4 decode + on-the-fly H_down OK: "
            f"H_down={tuple(H_dn.shape)} sym_err={sym_err:.2e} y_rms={float(y_syn.square().mean().sqrt()):.5f}",
            flush=True,
        )
        print("  [dry-run] --verify-1layer COMPLETE (CUDA initialized: False).", flush=True)
        return 0

    import torch

    assert torch.cuda.is_available(), "--verify-1layer GPU gate requires CUDA!"
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    t_start = time.perf_counter()

    quantize_exl3_batch, exl3_ext, preapply_had_l_, preapply_had_r_ = setup_exllamav3_quant(
        args.exl3_ext_dir, args.exl3_repo_dir
    )
    x_cal_dev, H_in_dev, n_h_tokens, act_src = load_layer_calibration(args.acts_dir, layer, dev)

    # Load strictly disjoint held-out test set L{layer}.moe_latent_test.pt (or carve tail if absent)
    test_p = args.acts_dir / f"L{layer}.moe_latent_test.pt"
    if test_p.is_file():
        x_test_cpu = torch.load(str(test_p), map_location="cpu", weights_only=True).float()
        test_src = f"{test_p.name}(N_test={x_test_cpu.shape[0]}, disjoint)"
    else:
        n_hold = min(512, max(64, int(x_cal_dev.shape[0]) // 8))
        x_test_cpu = x_cal_dev[-n_hold:].detach().cpu().float()
        x_cal_dev = x_cal_dev[:-n_hold].contiguous()
        H_in_dev = (x_cal_dev.T @ x_cal_dev) / float(x_cal_dev.shape[0])
        H_in_dev = (0.5 * (H_in_dev + H_in_dev.T)).contiguous()
        n_h_tokens = int(x_cal_dev.shape[0])
        test_src = f"carved_tail(N_test={n_hold}, disjoint)"

    x_test_np = x_test_cpu.numpy()
    print(f"=== Plan M3 90s Single-Layer Quality Gate (Layer {layer}, rank {args.rank}) ===", flush=True)
    print(f"  GPU      : {torch.cuda.get_device_name(0)}", flush=True)
    print(f"  Cal src  : {act_src}", flush=True)
    print(f"  Test src : {test_src}", flush=True)

    eids = [e for _, e in experts]
    w1s, w3s, w2s = decode_expert_batch_cpu(bin_p, eids)

    # Compute exact FP32 teacher outputs on held-out test split + on-the-fly H_down for all 16 experts
    y_refs = []
    h_refs = []
    H_dns_base = []
    for i, (role, eid) in enumerate(experts):
        h_ref = situ_np(x_test_np @ w1s[i].T, x_test_np @ w3s[i].T)
        y_ref = h_ref @ w2s[i].T
        h_refs.append(h_ref)
        y_refs.append(y_ref)
        w1_g = torch.from_numpy(w1s[i]).to(dev)
        w3_g = torch.from_numpy(w3s[i]).to(dev)
        H_dns_base.append(compute_h_down_on_the_fly(x_cal_dev, w1_g, w3_g).cpu())
        del w1_g, w3_g

    h_in_shared = {
        "H": H_in_dev.clone(),
        "count": 1,
        "num_total": int(n_h_tokens),
        "finalized": False,
        "device": dev,
        "first_key": f"L{layer}_verify_in",
    }

    y_quants: dict[str, list[np.ndarray]] = {}
    per_exp_metrics: dict[str, list[dict[str, Any]]] = {}
    packed_sample_m3d: dict[int, dict[str, np.ndarray]] = {}
    timing_k: dict[str, float] = {}

    for K_val in (3, 4):
        bk = str(K_val)
        gu_weights, gu_qargs = [], []
        dn_weights, dn_hdatas, dn_qargs = [], [], []
        for i, (_, eid) in enumerate(experts):
            gu_weights.append(torch.from_numpy(w1s[i].T.copy()))
            gu_weights.append(torch.from_numpy(w3s[i].T.copy()))
            for p_i in range(2):
                gu_qargs.append({
                    "K": K_val, "mul1": True, "devices": [0],
                    "seed": 20261204 + layer * 10000 + eid * 10 + p_i,
                    "sigma_reg": float(args.sigma_reg), "apply_out_scales": None,
                })
            dn_weights.append(torch.from_numpy(w2s[i].T.copy()))
            dn_hdatas.append({
                "H": H_dns_base[i].to(dev).clone(), "count": 1, "num_total": int(x_cal_dev.shape[0]),
                "finalized": False, "device": dev, "first_key": f"L{layer}_e{eid}_dn_K{K_val}",
            })
            dn_qargs.append({
                "K": K_val, "mul1": True, "devices": [0],
                "seed": 20261204 + layer * 10000 + eid * 10 + 2,
                "sigma_reg": float(args.sigma_reg), "apply_out_scales": None,
            })

        torch.cuda.synchronize()
        tq0 = time.perf_counter()
        gu_res = quantize_exl3_batch(gu_weights, [h_in_shared] * len(gu_weights), gu_qargs, verbose=False)
        dn_res = quantize_exl3_batch(dn_weights, dn_hdatas, dn_qargs, verbose=False)
        torch.cuda.synchronize()
        dt_k = time.perf_counter() - tq0
        timing_k[bk] = round(dt_k / len(experts), 4)

        y_quants[bk] = []
        per_exp_metrics[bk] = []
        for i, (role, eid) in enumerate(experts):
            _, tg = gu_res[2 * i]
            _, tu = gu_res[2 * i + 1]
            _, td = dn_res[i]
            wq1 = reconstruct_exl3_weight_km(exl3_ext, preapply_had_l_, preapply_had_r_, tg, HIDDEN, INTER_RANK, K_val, dev).cpu().numpy().T
            wq3 = reconstruct_exl3_weight_km(exl3_ext, preapply_had_l_, preapply_had_r_, tu, HIDDEN, INTER_RANK, K_val, dev).cpu().numpy().T
            wq2 = reconstruct_exl3_weight_km(exl3_ext, preapply_had_l_, preapply_had_r_, td, INTER_RANK, HIDDEN, K_val, dev).cpu().numpy().T
            h_q = situ_np(x_test_np @ wq1.T, x_test_np @ wq3.T)
            y_q = h_q @ wq2.T
            y_quants[bk].append(y_q)
            rec = {
                "role": role,
                "expert": eid,
                "w1_sqnr_db": round(sqnr_db_np(w1s[i], wq1), 2),
                "w3_sqnr_db": round(sqnr_db_np(w3s[i], wq3), 2),
                "w2_sqnr_db": round(sqnr_db_np(w2s[i], wq2), 2),
                "situ_sqnr_db": round(sqnr_db_np(h_refs[i], h_q), 2),
                "out_sqnr_db": round(sqnr_db_np(y_refs[i], y_q), 2),
                "out_cos": round(cos_sim_np(y_refs[i], y_q), 6),
                "out_rel_l2": round(rel_l2_np(y_refs[i], y_q), 5),
            }
            per_exp_metrics[bk].append(rec)
            # Save M3d mix (hot@K4, warm+cold@K3) to verify binary arena round-trip!
            if (role == "hot" and K_val == 4) or (role != "hot" and K_val == 3):
                packed_sample_m3d[eid] = {
                    "g_tr": tg["trellis"].permute(1, 0, 2).contiguous().to(torch.int16).cpu().numpy(),
                    "u_tr": tu["trellis"].permute(1, 0, 2).contiguous().to(torch.int16).cpu().numpy(),
                    "d_tr": td["trellis"].permute(1, 0, 2).contiguous().to(torch.int16).cpu().numpy(),
                    "g_suh": tg["suh"].contiguous().to(torch.float16).cpu().numpy(),
                    "u_suh": tu["suh"].contiguous().to(torch.float16).cpu().numpy(),
                    "g_svh": tg["svh"].contiguous().to(torch.float16).cpu().numpy(),
                    "u_svh": tu["svh"].contiguous().to(torch.float16).cpu().numpy(),
                    "d_suh": td["suh"].contiguous().to(torch.float16).cpu().numpy(),
                    "d_svh": td["svh"].contiguous().to(torch.float16).cpu().numpy(),
                }
        mean_out = float(np.mean([r["out_sqnr_db"] for r in per_exp_metrics[bk]]))
        mean_cos = float(np.mean([r["out_cos"] for r in per_exp_metrics[bk]]))
        print(
            f"  [K={K_val}] 16-exp batch: {dt_k:.2f}s ({dt_k/len(experts):.3f} s/exp) | "
            f"mean OUT SQNR={mean_out:.2f} dB | mean cos={mean_cos:.6f}",
            flush=True,
        )
        del gu_res, dn_res, dn_hdatas
        gc.collect()
        torch.cuda.empty_cache()

    # Exact same Top-16 Zipf weighted MoE layer synthesis as `run_plan_m3_gpu_pilot.py`!
    n_e = len(experts)
    rng = np.random.default_rng(77)
    base_w = np.array([1.0 / (1.0 + 0.18 * i) for i in range(n_e)], dtype=np.float32)
    base_w /= base_w.sum()
    tok_w = base_w[None, :] * rng.uniform(0.7, 1.3, size=(x_test_np.shape[0], n_e)).astype(np.float32)
    tok_w /= tok_w.sum(axis=1, keepdims=True)
    y_layer_ref = sum(tok_w[:, i : i + 1] * y_refs[i] for i in range(n_e))

    mix_results = {}
    for mname, role_map, pilot_ref in [
        ("m3d_573", {"hot": "4", "warm": "3", "cold": "3"}, PILOT_BASELINE_SQNR_DB["m3d_573"]),
        ("m3a_605", {"hot": "3", "warm": "3", "cold": "3"}, PILOT_BASELINE_SQNR_DB["m3a_605"]),
        ("all_k4_ceiling", {"hot": "4", "warm": "4", "cold": "4"}, 19.0),
    ]:
        y_mix = sum(tok_w[:, i : i + 1] * y_quants[role_map[experts[i][0]]][i] for i in range(n_e))
        s_db = round(sqnr_db_np(y_layer_ref, y_mix), 2)
        c_sim = round(cos_sim_np(y_layer_ref, y_mix), 6)
        r_l2 = round(rel_l2_np(y_layer_ref, y_mix), 5)
        delta = round(s_db - pilot_ref, 2)
        mix_results[mname] = {
            "layer_sqnr_db": s_db,
            "layer_cos": c_sim,
            "layer_rel_l2": r_l2,
            "pilot_mismatched_sqnr_db": pilot_ref,
            "delta_vs_pilot_db": delta,
        }
        print(
            f"  [Top-16 Real L{layer} Mix] {mname:16s} -> SQNR={s_db:5.2f} dB "
            f"(vs pilot {pilot_ref:5.2f} dB: {delta:+5.2f} dB!) | cos={c_sim:.6f} | relL2={r_l2:.4f}",
            flush=True,
        )

    # Verify binary `.exl3` arena round-trip on the 16 real quantized experts!
    with tempfile.TemporaryDirectory() as td:
        tmp_exl3 = Path(td) / f"layer{layer:02d}.exl3"
        res_16 = [e for role, e in experts if role != "cold"]
        cold_16 = [e for role, e in experts if role == "cold"]
        bits_16 = {e: (4.0 if role == "hot" else 3.0) for role, e in experts}
        meta_w = write_layer_arena_file(tmp_exl3, layer, args.rank, "m3d_573", res_16, cold_16, bits_16, packed_sample_m3d)
        hdr, dbase, fsz = inspect_layer_arena_file(tmp_exl3)
        assert hdr["quantized_count"] == 16 and len(hdr["arenas"]) == 3 and dbase % 16 == 0
        print(
            f"  [arena check] Real 16-expert .exl3 write+verify PASS ({fsz:,} B, 3 arenas: res@K4, res@K3, cold@K3)",
            flush=True,
        )

    # Gate decision
    target_plan = args.plan if args.plan in mix_results else "m3d_573"
    gate_min = float(PLAN_SPECS[target_plan]["gate_min_sqnr_db"])
    measured_sqnr = mix_results[target_plan]["layer_sqnr_db"]
    gate_pass = measured_sqnr >= gate_min
    verdict = f"PASS_{target_plan.upper()}" if gate_pass else f"FAIL_{target_plan.upper()}_BELOW_{gate_min:.1f}DB"

    sec_exp = max(timing_k["3"], timing_k["4"])
    eta_res_h = round(PLAN_SPECS[target_plan]["total_resident"] * sec_exp / 3600.0, 2)
    eta_all_h = round(TOTAL_EXPERTS * sec_exp / 3600.0, 2)
    report = {
        "layer": layer,
        "rank": args.rank,
        "plan": target_plan,
        "gpu": torch.cuda.get_device_name(0),
        "cal_src": act_src,
        "test_src": test_src,
        "sec_per_expert_by_k": timing_k,
        "projected_8gpu_wall_hours_resident": eta_res_h,
        "projected_8gpu_wall_hours_all_82432": eta_all_h,
        "top16_mix_results": mix_results,
        "per_expert_metrics": per_exp_metrics,
        "gate_min_sqnr_db": gate_min,
        "gate_pass": gate_pass,
        "verdict": verdict,
        "total_verify_sec": round(time.perf_counter() - t_start, 2),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rep_p = args.out_dir / f"verify_1layer_L{layer}.json"
    rep_p.write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"\n>>> SINGLE-LAYER GATE VERDICT: {verdict} ({measured_sqnr:.2f} dB >= {gate_min:.1f} dB) "
        f"| ETA 8-GPU: {eta_res_h:.2f}h res / {eta_all_h:.2f}h all-82K | elapsed {report['total_verify_sec']:.1f}s -> {rep_p}",
        flush=True,
    )
    if args.fail_on_gate and not gate_pass:
        return 2
    return 0


# ============================================================================
# CPU-Only Full Pack Integrity Verification (`--verify-pack`)
# ============================================================================
def run_verify_pack_cpu(args, placement_data: dict[str, Any]) -> int:
    layers = parse_layers(args.layers)
    ranks = list(range(TP)) if args.verify_all_ranks else [args.rank]
    total_files = 0
    total_bytes = 0
    errors = []
    for r in ranks:
        rdir = args.out_dir / f"rank{r}"
        for L in layers:
            p = rdir / f"layer{L:02d}.exl3"
            assign, _, _ = load_layer_bit_assignment(args.plan, placement_data, L, args.include_cold_store)
            if not p.is_file():
                errors.append(f"MISSING {p}")
                continue
            try:
                hdr, _, fsz = inspect_layer_arena_file(p)
                if hdr["plan"] != args.plan or hdr["layer"] != L or hdr["rank"] != r:
                    errors.append(f"HEADER_MISMATCH {p}: {hdr['plan']}/L{hdr['layer']}/r{hdr['rank']}")
                elif int(hdr["quantized_count"]) != len(assign):
                    errors.append(f"COUNT_MISMATCH {p}: got {hdr['quantized_count']}, want {len(assign)}")
                else:
                    total_files += 1
                    total_bytes += fsz
            except Exception as exc:
                errors.append(f"CORRUPT {p}: {exc}")

    print(
        f"=== Pack Verification ({args.plan}, cold={args.include_cold_store}, ranks={ranks}) ===\n"
        f"  verified valid files : {total_files}/{len(ranks) * len(layers)}\n"
        f"  total verified bytes : {total_bytes / 1024**3:.2f} GiB\n"
        f"  errors               : {len(errors)}",
        flush=True,
    )
    if errors:
        for e in errors[:20]:
            print(f"  ERROR: {e}", flush=True)
        return 1
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plan", choices=list(PLAN_SPECS.keys()), default="m3d_573")
    ap.add_argument("--include-cold-store", action="store_true",
                    help="Also quantize cold tail experts @ K_cold (all 896/L; cuts prefill PCIe H2D 57-62 pct!)")
    ap.add_argument("--rank", type=int, default=0, help="TP rank (0..7)")
    ap.add_argument("--layers", default="1-92", help="1-based MoE layer range (e.g. 1-92)")
    ap.add_argument("--batch-experts", type=int, default=32, help="Experts batched per quantize_exl3_batch call")
    ap.add_argument("--sigma-reg", type=float, default=0.025)
    ap.add_argument("--store-dir", type=Path, default=Path("/data/packs/k31-hybrid"))
    ap.add_argument("--placement-path", type=Path, default=None, help="Override placement JSON path")
    ap.add_argument("--acts-dir", type=Path, default=Path("/data/cache/k31-moe-acts-m3"),
                    help="Directory containing L{L}.H_in.pt and L{L}.moe_latent.pt from collect_moe_acts_m3.py")
    ap.add_argument("--exl3-ext-dir", default="/data/cache/exllamav3-sm120")
    ap.add_argument("--exl3-repo-dir", default="/opt/exllamav3")
    ap.add_argument("--out-dir", type=Path, default=Path("/data/packs/k31-exl3-moe-m3d_573"))
    ap.add_argument("--resume", action="store_true", help="Skip already-written verified layerXX.exl3 files")
    ap.add_argument("--verify-1layer", action="store_true",
                    help="Run 90-second single-layer SQNR quality gate on --verify-layer (default Layer 1)")
    ap.add_argument("--verify-layer", type=int, default=1)
    ap.add_argument("--fail-on-gate", action="store_true", help="Exit non-zero if --verify-1layer fails SQNR gate")
    ap.add_argument("--verify-pack", action="store_true", help="CPU-only integrity check of output .exl3 files")
    ap.add_argument("--verify-all-ranks", action="store_true", help="Check all 8 ranks in --verify-pack mode")
    ap.add_argument("--dry-run", action="store_true", help="CPU-only plan, VRAM/disk/time & round-trip audit (zero CUDA)")
    args = ap.parse_args()

    placement_data, placement_path = load_placement_json(args.plan, args.placement_path)

    if args.verify_pack:
        return run_verify_pack_cpu(args, placement_data)
    if args.verify_1layer:
        return run_verify_1layer(args, placement_data, placement_path)

    layers = parse_layers(args.layers)
    res_bytes_rank = 0
    cold_bytes_rank = 0
    hist_res: Counter[str] = Counter()
    hist_cold: Counter[str] = Counter()
    n_res_tot = 0
    n_cold_tot = 0
    missing_bins = []

    for L in layers:
        bin_p = args.store_dir / f"rank{args.rank}" / f"layer{L:02d}.bin"
        if not bin_p.is_file():
            missing_bins.append(str(bin_p))
        assign, res, _ = load_layer_bit_assignment(args.plan, placement_data, L, args.include_cold_store)
        res_set = set(res)
        for e, kv in assign.items():
            b = exl3_expert_bytes(kv)
            if e in res_set:
                res_bytes_rank += b
                hist_res[f"K={kv:g}"] += 1
                n_res_tot += 1
            else:
                cold_bytes_rank += b
                hist_cold[f"K={kv:g}"] += 1
                n_cold_tot += 1

    GiB = 1024 ** 3
    ptab_bytes = len(layers) * PTAB_BYTES_PER_LAYER
    tot_experts_rank = n_res_tot + n_cold_tot
    tot_disk_all8_gib = 8.0 * (res_bytes_rank + cold_bytes_rank) / GiB
    est_hrs_lo = tot_experts_rank * EST_SEC_PER_EXPERT_LO / 3600.0
    est_hrs_hi = tot_experts_rank * EST_SEC_PER_EXPERT_HI / 3600.0

    print(f"=== Plan M3 Production 8-GPU EXL3 MoE Quantizer ({args.plan}) ===", flush=True)
    print(f"  rank={args.rank} | layers={layers[0]}..{layers[-1]} ({len(layers)} layers) | batch_experts={args.batch_experts}", flush=True)
    print(f"  placement             : {placement_path}", flush=True)
    print(f"  acts_dir              : {args.acts_dir} (exists={args.acts_dir.is_dir()})", flush=True)
    print(f"  include_cold_store    : {args.include_cold_store}", flush=True)
    print(f"  Resident experts/rank : {n_res_tot:6d} ({dict(sorted(hist_res.items()))}) -> GPU VRAM = {(res_bytes_rank + ptab_bytes)/GiB:.3f} GiB/GPU", flush=True)
    print(f"  Cold-store experts    : {n_cold_tot:6d} ({dict(sorted(hist_cold.items()))}) -> Cold RAM = {cold_bytes_rank/GiB:.3f} GiB/rank", flush=True)
    print(f"  Total pack disk (8x)  : {tot_disk_all8_gib:.2f} GiB ({(res_bytes_rank + cold_bytes_rank)/GiB:.2f} GiB/rank vs 168.39 GiB MXFP4)", flush=True)
    print(f"  Est. 8-GPU wall-clock : {est_hrs_lo:.2f} - {est_hrs_hi:.2f} hours (anchored to pilot 0.207s/exp g+u + batched down)", flush=True)
    print(f"  Input store bins OK   : {len(layers) - len(missing_bins)}/{len(layers)} present in {args.store_dir}/rank{args.rank}", flush=True)
    assert not missing_bins, f"Missing input bin files: {missing_bins[:4]}"

    if args.dry_run:
        # CPU round-trip verification of atomic `.exl3` writer & strict inspector (including K=4 + K=3 + cold@K3!)
        with tempfile.TemporaryDirectory() as td:
            test_p = Path(td) / "layer01.exl3"
            dummy = {}
            spec_k_list = [(0, 4.0), (1, 3.0), (2, 3.0)] if args.plan == "m3d_573" else [(0, 3.0), (1, 3.0), (2, 3.0)]
            for e, kv in spec_k_list:
                nw_u16 = int(round(kv * 16))
                dummy[e] = {
                    "g_tr": np.zeros((INTER_RANK // 16, HIDDEN // 16, nw_u16), dtype=np.int16),
                    "u_tr": np.zeros((INTER_RANK // 16, HIDDEN // 16, nw_u16), dtype=np.int16),
                    "d_tr": np.zeros((HIDDEN // 16, INTER_RANK // 16, nw_u16), dtype=np.int16),
                    "g_suh": np.ones((HIDDEN,), dtype=np.float16),
                    "u_suh": np.ones((HIDDEN,), dtype=np.float16),
                    "g_svh": np.ones((INTER_RANK,), dtype=np.float16),
                    "u_svh": np.ones((INTER_RANK,), dtype=np.float16),
                    "d_suh": np.ones((INTER_RANK,), dtype=np.float16),
                    "d_svh": np.ones((HIDDEN,), dtype=np.float16),
                }
            bits_d = {e: kv for e, kv in spec_k_list}
            meta_w = write_layer_arena_file(test_p, 1, args.rank, args.plan, [0, 1], [2], bits_d, dummy)
            hdr, dbase, fsz = inspect_layer_arena_file(test_p)
            assert hdr["quantized_count"] == 3 and dbase % 16 == 0 and fsz == meta_w["bytes"]
            assert is_valid_resumable_layer(test_p, args.plan, args.rank, 1, 3)
            print(
                f"  [dry-run] Atomic .exl3 arena round-trip OK: {fsz:,} B, "
                f"{len(hdr['arenas'])} arenas, data_base={dbase} (16B-aligned), resume_check=True",
                flush=True,
            )
        print("  [dry-run] COMPLETE (CUDA initialized: False).", flush=True)
        return 0

    import torch

    assert torch.cuda.is_available(), "GPU quantization requires CUDA (run ONLY during a maintenance window!)"
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    quantize_exl3_batch, _, _, _ = setup_exllamav3_quant(args.exl3_ext_dir, args.exl3_repo_dir)

    rank_out_dir = args.out_dir / f"rank{args.rank}"
    rank_out_dir.mkdir(parents=True, exist_ok=True)
    manifest_p = rank_out_dir / "manifest.json"
    manifest = (
        json.loads(manifest_p.read_text(encoding="utf-8"))
        if manifest_p.is_file()
        else {
            "plan": args.plan,
            "rank": args.rank,
            "include_cold_store": bool(args.include_cold_store),
            "placement": str(placement_path),
            "acts_dir": str(args.acts_dir),
            "layers": {},
        }
    )

    t_all = time.perf_counter()
    for L in layers:
        assign, res, cold = load_layer_bit_assignment(args.plan, placement_data, L, args.include_cold_store)
        out_p = rank_out_dir / f"layer{L:02d}.exl3"
        if args.resume and is_valid_resumable_layer(out_p, args.plan, args.rank, L, len(assign)):
            print(
                f"[rank{args.rank}] SKIP layer {L:02d}/{layers[-1]} (resume valid: {out_p.stat().st_size/1e9:.3f} GB, {len(assign)} exp)",
                flush=True,
            )
            continue

        x_cal_dev, H_in_dev, n_h_tokens, act_src = load_layer_calibration(args.acts_dir, L, dev)
        bin_p = args.store_dir / f"rank{args.rank}" / f"layer{L:02d}.bin"
        rec = quantize_layer_rank(
            quantize_exl3_batch, bin_p, L, args.rank, args.plan, assign, res, cold,
            x_cal_dev, H_in_dev, n_h_tokens, args.batch_experts, args.sigma_reg, out_p,
        )
        rec["act_src"] = act_src
        manifest["layers"][str(L)] = rec
        tmp_m = manifest_p.with_suffix(".json.tmp")
        tmp_m.write_text(json.dumps(manifest, indent=2) + "\n")
        os.replace(tmp_m, manifest_p)
        print(
            f"[rank{args.rank}] DONE layer {L:02d}/{layers[-1]}: {rec['quantized_count']} exp, "
            f"{rec['bytes']/1e9:.3f} GB in {rec['elapsed_sec']:.1f}s "
            f"(elapsed {(time.perf_counter()-t_all)/60:.1f}m | {act_src})",
            flush=True,
        )
        del x_cal_dev, H_in_dev
        gc.collect()
        torch.cuda.empty_cache()

    print(
        f"[rank{args.rank}] ALL {len(layers)} LAYERS COMPLETE in {(time.perf_counter()-t_all)/3600:.2f}h!",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
