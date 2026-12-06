#!/usr/bin/env python3
"""Production SM120 Runtime & Zero-Copy Arena Loader for Plan M3d / M3a EXL3 MoE
on Kimi-K3.1-Pro (TP=8, H=3584, I_rank=384, E=896, 92 MoE layers, top_k=16, exact SiTU(4,25)).

Components:
  1. `K31Exl3MoEArenaLoader`:
     Loads per-rank 16B-aligned `.exl3` binary arenas produced by `quantize_k31_moe_m3_full.py`
     (`m3d_573` = 64@K4 + ~509@K3, or `m3a_605` = ~605@K3), verifies format/alignment/bounds,
     and populates GPU `ptab[9, 896]`, `expert_hk[896]`, and rank-wide `k_map[92, 896]`
     (`0` = cold MXFP4 on CPU-tier, `3` = K=3, `4` = K=4).
  2. Decode (`T <= 8`, FULL CUDA-Graph safe):
     Dispatches `libk31_exl3_moe_sm120.so::k31_exl3_wide_layer_mixed4_c` (`k31_exl3_moe_decode`)
     on resident EXL3 experts (`k_map > 0`) in parallel with `cpu_tier` on cold misses
     (`k_map == 0`, `MAX_PROMOTIONS=0`), with zero host syncs and zero dynamic allocations.
  3. Prefill (`T > 8`):
     - Primary path: loads the 4 `CUBIT_VERIFY=1` native SM120 `x4c` SASS cubins
       (`uk3/uk4/dk3/dk4`, `mmajor`, `LDG.E.EF`) via CUDA Driver API (`libcuda.so.1` through
       `libk31_exl3_x4c_bridge.so`, exact 3-arg `(d_tr, d_a, d_c)` ABI, K3.1 `SiTU(4,25)`).
     - Clean fallback: `libk31_exl3_moe_sm120.so` L2-chunked (`B=8`) FP16 unpack + `F.grouped_mm`
       with exact per-projection `g_suh`/`u_suh` H128, `SiTU(4,25)`, and deterministic gather.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import mmap
import os
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

# Exact Kimi-K3.1-Pro TP8 routed MoE geometry & binary arena constants
HIDDEN = 3584
INTER_FULL = 3072
TP = 8
INTER_RANK = INTER_FULL // TP  # 384
E_PER_LAYER = 896
NUM_MOE_LAYERS = 92
TOPK = 16
DECODE_MAX_TOKENS = 8
X4C_SLOT_ROWS = 64

MAGIC = b"K31EXL3\x01"
FORMAT_VERSION = "k31_exl3_moe_v1"
ALIGN = 16
TENSOR_NAMES = ("g_tr", "u_tr", "g_suh", "u_suh", "g_svh", "u_svh", "d_tr", "d_suh", "d_svh")

_THIS_DIR = Path(__file__).resolve().parent
DEFAULT_CUBIN_DIR = _THIS_DIR / "cubins"
DEFAULT_EXL3_MOE_SO = Path("/opt/moet/diagnostics/plan_m3_exl3_moe/libk31_exl3_moe_sm120.so")
DEFAULT_X4C_BRIDGE_SO = _THIS_DIR / "libk31_exl3_x4c_bridge.so"

# Expected 4 verified K3.1 SM120 x4c cubin specs (mmajor, exact 3-param ABI)
EXPECTED_X4C_CUBINS: dict[str, dict[str, Any]] = {
    "uk3_m16x4c_k3584_n384": {"entry": "exl3_wave_uk3cb2", "bits": 3, "dir": "up", "kdim": 3584, "ndim": 384, "groups": 3},
    "uk4_m16x4c_k3584_n384": {"entry": "exl3_wave_uk4cb2", "bits": 4, "dir": "up", "kdim": 3584, "ndim": 384, "groups": 3},
    "dk3_m16x4c_k384_n3584": {"entry": "exl3_wave_dk3cb2", "bits": 3, "dir": "dn", "kdim": 384, "ndim": 3584, "groups": 28},
    "dk4_m16x4c_k384_n3584": {"entry": "exl3_wave_dk4cb2", "bits": 4, "dir": "dn", "kdim": 384, "ndim": 3584, "groups": 28},
}


def align_up(n: int, a: int = ALIGN) -> int:
    return (n + a - 1) & ~(a - 1)


def half_k_to_k_map_code(hk: int) -> int:
    """Map kernel `half_k` (`2*K` in `{0, 4, 5, 6, 8}`) to `k_map` code (`0=cold, 3=K3, 4=K4`, etc.)."""
    if hk == 0:
        return 0
    if hk == 6:
        return 3
    if hk == 8:
        return 4
    if hk == 4:
        return 2
    if hk == 5:
        return 25
    raise ValueError(f"Unsupported half_k={hk} (expected 0, 4, 5, 6, or 8)")


def k_map_code_to_half_k(code: int) -> int:
    if code == 0:
        return 0
    if code == 3:
        return 6
    if code == 4:
        return 8
    if code == 2:
        return 4
    if code == 25:
        return 5
    raise ValueError(f"Unsupported k_map code={code}")


# ============================================================================
# Cubin Manifest & SHA256 Verifier + C ABI Loaders
# ============================================================================
def verify_x4c_cubins(cubin_dir: Path | str = DEFAULT_CUBIN_DIR) -> dict[str, Any]:
    """Verify all 4 SM120 x4c cubins against `manifest.json` & `SHA256SUMS` (CPU-only safe)."""
    cdir = Path(cubin_dir)
    manifest_p = cdir / "manifest.json"
    sha_p = cdir / "SHA256SUMS"
    if not manifest_p.is_file():
        raise FileNotFoundError(f"Missing cubin manifest: {manifest_p}")
    if not sha_p.is_file():
        raise FileNotFoundError(f"Missing cubin SHA256SUMS: {sha_p}")

    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    if manifest.get("layout") != "mmajor":
        raise ValueError(f"Expected mmajor cubin layout, got {manifest.get('layout')!r}")

    sha_table: dict[str, str] = {}
    for line in sha_p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, fname = line.split(None, 1)
        sha_table[fname.strip()] = digest.strip().lower()

    cubins = manifest.get("cubins", {})
    verified: dict[str, dict[str, Any]] = {}
    for name, exp in EXPECTED_X4C_CUBINS.items():
        if name not in cubins:
            raise ValueError(f"Missing cubin entry in manifest.json: {name}")
        rec = cubins[name]
        for k, v in exp.items():
            if rec.get(k) != v:
                raise ValueError(f"Cubin {name} field {k}={rec.get(k)!r} != expected {v!r}")
        if rec.get("hazards_raw_war_tsrc_tbr") != [0, 0, 0, 0]:
            raise ValueError(f"Cubin {name} has non-zero hazards: {rec.get('hazards_raw_war_tsrc_tbr')}")
        if int(rec.get("failed", -1)) != 0 or rec.get("roundtrip_strict") != "PASS":
            raise ValueError(f"Cubin {name} failed CUBIT verification: {rec}")
        if int(rec.get("regcount", -1)) != 64 or int(rec.get("smem_bytes", -1)) != 24576:
            raise ValueError(f"Cubin {name} unexpected regcount/smem: {rec.get('regcount')}/{rec.get('smem_bytes')}")

        fname = str(rec.get("file", f"{name}.cubin"))
        fpath = cdir / fname
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing cubin binary: {fpath}")
        raw = fpath.read_bytes()
        if len(raw) != int(rec["cubin_bytes"]):
            raise ValueError(f"Cubin {fname} byte length {len(raw)} != manifest {rec['cubin_bytes']}")
        actual_sha = hashlib.sha256(raw).hexdigest().lower()
        man_sha = str(rec["sha256"]).lower()
        sum_sha = sha_table.get(fname, "")
        if actual_sha != man_sha or actual_sha != sum_sha:
            raise ValueError(
                f"SHA256 mismatch for {fname}: actual={actual_sha}, manifest={man_sha}, SHA256SUMS={sum_sha}"
            )
        verified[name] = {
            "path": str(fpath),
            "entry": rec["entry"],
            "bytes": len(raw),
            "sha256": actual_sha,
            "groups": rec["groups"],
            "hazards": rec["hazards_raw_war_tsrc_tbr"],
        }

    return {"cubin_dir": str(cdir), "layout": manifest["layout"], "ldg_mod": manifest.get("ldg_mod", ""), "cubins": verified}


def _resolve_so(env_var: str, explicit: Path | str | None, fallbacks: list[Path]) -> Path:
    if explicit is not None:
        p = Path(explicit)
        if p.is_file():
            return p
    ev = os.environ.get(env_var, "").strip()
    if ev and Path(ev).is_file():
        return Path(ev)
    for fb in fallbacks:
        if fb.is_file():
            return fb
    raise FileNotFoundError(f"Could not locate shared library (env={env_var}, tried {[str(f) for f in fallbacks]})")


def load_exl3_moe_lib(so_path: Path | str | None = None) -> ctypes.CDLL:
    """Load `libk31_exl3_moe_sm120.so` with strict ctypes C ABI signatures (CPU-safe dlopen)."""
    p = _resolve_so(
        "VLLM_MOET_K31_EXL3_MOE_SO",
        so_path,
        [_THIS_DIR / "libk31_exl3_moe_sm120.so", DEFAULT_EXL3_MOE_SO],
    )
    lib = ctypes.CDLL(str(p))

    lib.k31_exl3_wide_layer_mixed4_c.argtypes = [
        ctypes.c_int, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.k31_exl3_wide_layer_mixed4_c.restype = ctypes.c_int

    if hasattr(lib, "k31_exl3_wide_layer_k3k4_c"):
        lib.k31_exl3_wide_layer_k3k4_c.argtypes = [
            ctypes.c_int, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        lib.k31_exl3_wide_layer_k3k4_c.restype = ctypes.c_int

    if hasattr(lib, "k31_exl3_fused_up_act_supported_c"):
        lib.k31_exl3_fused_up_act_supported_c.argtypes = []
        lib.k31_exl3_fused_up_act_supported_c.restype = ctypes.c_int

    if hasattr(lib, "k31_exl3_wide_layer_k3k4_fused_c"):
        lib.k31_exl3_wide_layer_k3k4_fused_c.argtypes = [
            ctypes.c_int, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int,
        ]
        lib.k31_exl3_wide_layer_k3k4_fused_c.restype = ctypes.c_int

    if hasattr(lib, "k31_wide_build_slots_host_ref_c"):
        lib.k31_wide_build_slots_host_ref_c.argtypes = [
            ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int,
        ]
        lib.k31_wide_build_slots_host_ref_c.restype = ctypes.c_int

    lib.k31_exl3_unpack_batch_c.argtypes = [
        ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.k31_exl3_unpack_batch_c.restype = ctypes.c_int

    lib.k31_exl3_prefill_had128_gather_c.argtypes = [
        ctypes.c_int, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.k31_exl3_prefill_had128_gather_c.restype = ctypes.c_int

    lib.k31_exl3_prefill_situ_had128_c.argtypes = [
        ctypes.c_int, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_int, ctypes.c_int,
    ]
    lib.k31_exl3_prefill_situ_had128_c.restype = ctypes.c_int

    lib.k31_exl3_prefill_out_det_gather_c.argtypes = [
        ctypes.c_int, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_int, ctypes.c_int,
    ]
    lib.k31_exl3_prefill_out_det_gather_c.restype = ctypes.c_int
    return lib


def load_x4c_bridge_lib(so_path: Path | str | None = None) -> ctypes.CDLL:
    """Load `libk31_exl3_x4c_bridge.so` with strict ctypes C ABI signatures (CPU-safe dlopen)."""
    p = _resolve_so(
        "VLLM_MOET_K31_EXL3_X4C_SO",
        so_path,
        [_THIS_DIR / "libk31_exl3_x4c_bridge.so", DEFAULT_X4C_BRIDGE_SO],
    )
    lib = ctypes.CDLL(str(p))

    lib.k31_x4c_driver_available_c.argtypes = []
    lib.k31_x4c_driver_available_c.restype = ctypes.c_int

    lib.k31_x4c_get_abi_info_c.argtypes = [ctypes.POINTER(ctypes.c_int)]
    lib.k31_x4c_get_abi_info_c.restype = ctypes.c_int

    lib.k31_x4c_init_cubins_c.argtypes = [ctypes.c_int, ctypes.c_char_p]
    lib.k31_x4c_init_cubins_c.restype = ctypes.c_int

    lib.k31_x4c_init_cubin_bytes_c.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.k31_x4c_init_cubin_bytes_c.restype = ctypes.c_int

    lib.k31_x4c_layer_mixed_k3k4_c.argtypes = [
        ctypes.c_int, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.k31_x4c_layer_mixed_k3k4_c.restype = ctypes.c_int

    # Validate exact compiled ABI constants immediately upon load
    abi = (ctypes.c_int * 7)()
    rc = lib.k31_x4c_get_abi_info_c(abi)
    expected = (HIDDEN, INTER_RANK, X4C_SLOT_ROWS, INTER_RANK // 128, HIDDEN // 128, 512, 3)
    if rc != 0 or tuple(abi) != expected:
        raise RuntimeError(f"x4c bridge ABI mismatch: rc={rc}, got {tuple(abi)}, expected {expected}")
    return lib


# ============================================================================
# Part 1: 16B-Aligned `.exl3` Arena Loader (`quantize_k31_moe_m3_full.py` format)
# ============================================================================
@dataclass
class K31Exl3LayerArenas:
    """Loaded 16B-aligned EXL3 arenas + `(9, E)` `ptab` + `expert_hk` + `k_row` for 1 MoE layer."""
    layer: int                         # 1-based MoE layer (1..92)
    rank: int                          # TP rank (0..7)
    plan: str                          # e.g. "m3d_573" or "m3a_605"
    E: int                             # 896
    ptab: torch.Tensor                 # [9, E] int64 on device (0 for cold experts)
    expert_hk: torch.Tensor            # [E] uint8 on device (0=cold, 4=K2, 5=K2.5, 6=K3, 8=K4)
    k_row: torch.Tensor                # [E] uint8 on device (0=cold, 3=K3, 4=K4, ...)
    k_row_cpu: np.ndarray              # [E] uint8 host mirror
    resident_ids: list[int]
    cold_ids: list[int]
    counts_by_hk: dict[int, int]       # {4: n2, 5: n25, 6: n3, 8: n4}
    anchors: tuple[int, int, int, int] # (anc_2, anc_25, anc_3, anc_4)
    arenas_device: list[torch.Tensor]  # retains device tensor backing memory
    cold_host: dict[int, dict[str, np.ndarray]] = field(default_factory=dict)
    device_bytes: int = 0
    load_sec: float = 0.0

    def has_only_k3_k4(self) -> bool:
        return self.counts_by_hk.get(4, 0) == 0 and self.counts_by_hk.get(5, 0) == 0


class K31Exl3MoEArenaLoader:
    """Zero-copy mmap loader for per-rank 16B-aligned `.exl3` packs from `quantize_k31_moe_m3_full.py`."""

    _NP_DT: dict[str, Any] = {"int16": np.int16, "float16": np.float16}

    @staticmethod
    def layer_path(pack_dir: Path | str, rank: int, model_layer: int) -> Path:
        return Path(pack_dir) / f"rank{int(rank)}" / f"layer{int(model_layer):02d}.exl3"

    @classmethod
    def inspect_header(cls, path: Path | str) -> tuple[dict[str, Any], int, int]:
        """Validate magic, header JSON, K3.1 geometry, 16B alignment, and exact payload bounds."""
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Missing EXL3 layer arena: {p}")
        fsize = p.stat().st_size
        with open(p, "rb") as f:
            magic = f.read(8)
            if magic != MAGIC:
                raise ValueError(f"Bad EXL3 magic in {p}: {magic!r} != {MAGIC!r}")
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen).decode("utf-8"))

        if hdr.get("format") != FORMAT_VERSION:
            raise ValueError(f"Unsupported format in {p}: {hdr.get('format')!r} != {FORMAT_VERSION!r}")
        geo = hdr.get("geometry", {})
        if (int(geo.get("H", -1)), int(geo.get("I", -1)), int(geo.get("E", -1))) != (HIDDEN, INTER_RANK, E_PER_LAYER):
            raise ValueError(f"Unexpected K3.1 geometry in {p}: {geo}")

        data_base = align_up(16 + hlen, ALIGN)
        if data_base % ALIGN != 0:
            raise ValueError(f"Unaligned data_base={data_base} in {p}")

        max_end = data_base
        for am in hdr.get("arenas", []):
            hk = int(am["half_k"])
            n_g = int(am["count"])
            eids = am["expert_ids"]
            if len(eids) != n_g:
                raise ValueError(f"Arena count mismatch in {p}: len(expert_ids)={len(eids)} != {n_g}")
            nw_u16 = 8 * hk
            exp_shapes = {
                "g_tr": [n_g, INTER_RANK // 16, HIDDEN // 16, nw_u16],
                "u_tr": [n_g, INTER_RANK // 16, HIDDEN // 16, nw_u16],
                "d_tr": [n_g, HIDDEN // 16, INTER_RANK // 16, nw_u16],
                "g_suh": [n_g, HIDDEN],
                "u_suh": [n_g, HIDDEN],
                "g_svh": [n_g, INTER_RANK],
                "u_svh": [n_g, INTER_RANK],
                "d_suh": [n_g, INTER_RANK],
                "d_svh": [n_g, HIDDEN],
            }
            exp_dtypes = {t: ("int16" if t.endswith("_tr") else "float16") for t in TENSOR_NAMES}
            for tname in TENSOR_NAMES:
                ti = am["tensors"][tname]
                off = int(ti["offset"])
                nb = int(ti["nbytes"])
                if (data_base + off) % ALIGN != 0:
                    raise ValueError(f"Unaligned tensor {tname} offset {data_base + off} in {p}")
                if ti["dtype"] != exp_dtypes[tname]:
                    raise ValueError(f"Bad dtype for {tname} in {p}: {ti['dtype']} != {exp_dtypes[tname]}")
                if list(ti["shape"]) != exp_shapes[tname]:
                    raise ValueError(f"Bad shape for {tname} in {p}: {ti['shape']} != {exp_shapes[tname]}")
                exp_nb = int(np.prod(exp_shapes[tname])) * 2
                if nb != exp_nb:
                    raise ValueError(f"Bad nbytes for {tname} in {p}: {nb} != {exp_nb}")
                max_end = max(max_end, data_base + off + nb)

        if fsize < max_end:
            raise ValueError(f"Truncated EXL3 arena {p}: size={fsize} < required={max_end}")
        return hdr, data_base, fsize

    _CAP_PLAN_CACHE: dict[tuple[str, int, str], dict[int, list[int]]] = {}

    @classmethod
    def _get_cap_gib(cls) -> float:
        raw = os.environ.get("VLLM_MOET_K31_EXL3_MOE_MAX_GB", "").strip()
        if not raw:
            return 0.0
        val = float(raw)
        return val if val > 0.0 else 0.0

    @classmethod
    def _compute_cap_residents(cls, pack_dir: Path, rank: int, cap_gib: float) -> dict[int, list[int]]:
        key = (str(pack_dir.resolve()), int(rank), f"{cap_gib:.4f}")
        cached = cls._CAP_PLAN_CACHE.get(key)
        if cached is not None:
            return cached

        layer_meta: dict[int, tuple[list[int], list[int], int, int]] = {}
        total_k4_bytes = 0
        total_k3_bytes = 0
        total_ptab_bytes = 0
        for ml in range(1, NUM_MOE_LAYERS + 1):
            lp = cls.layer_path(pack_dir, rank, ml)
            if not lp.is_file():
                continue
            hdr, _, _ = cls.inspect_header(lp)
            E = int(hdr["geometry"]["E"])
            total_ptab_bytes += 9 * E * 8 + 2 * E
            k4_set: set[int] = set()
            k4_bpe = 0
            k3_bpe = 0
            for am in hdr["arenas"]:
                if am["tier"] != "res":
                    continue
                cnt = max(int(am["count"]), 1)
                bpe = sum(int(am["tensors"][t]["nbytes"]) for t in TENSOR_NAMES) // cnt
                if int(am["half_k"]) >= 8:
                    k4_set.update(int(e) for e in am["expert_ids"])
                    k4_bpe = bpe
                else:
                    k3_bpe = bpe
            res_ordered = [int(e) for e in hdr["resident_ids"]]
            k4_ids = [e for e in res_ordered if e in k4_set]
            k3_ids = [e for e in res_ordered if e not in k4_set]
            total_k4_bytes += len(k4_ids) * k4_bpe
            total_k3_bytes += len(k3_ids) * k3_bpe
            layer_meta[ml] = (k4_ids, k3_ids, k4_bpe, k3_bpe)

        cap_bytes = int(cap_gib * (1024 ** 3))
        full_bytes = total_k4_bytes + total_k3_bytes + total_ptab_bytes
        if not layer_meta or full_bytes <= cap_bytes:
            plan = {ml: (k4 + k3) for ml, (k4, k3, _, _) in layer_meta.items()}
        else:
            avail_k3 = max(0, cap_bytes - total_k4_bytes - total_ptab_bytes)
            frac = min(1.0, avail_k3 / max(total_k3_bytes, 1))
            plan = {}
            for ml, (k4_ids, k3_ids, _, _) in layer_meta.items():
                n_k4 = len(k4_ids)
                n_k3_keep = int(len(k3_ids) * frac)
                n_tot = max(n_k4, ((n_k4 + n_k3_keep) // 16) * 16)
                keep_k3 = k3_ids[: max(0, n_tot - n_k4)]
                plan[ml] = k4_ids + keep_k3

        cls._CAP_PLAN_CACHE[key] = plan
        return plan

    @classmethod
    def inspect_layer_header(cls, pack_dir: Path | str, rank: int, model_layer: int) -> dict[str, Any]:
        hdr, _, _ = cls.inspect_header(cls.layer_path(pack_dir, rank, model_layer))
        cap_gib = cls._get_cap_gib()
        if cap_gib > 0.0:
            plan = cls._compute_cap_residents(Path(pack_dir), int(rank), cap_gib)
            if int(model_layer) in plan:
                hdr = dict(hdr)
                hdr["orig_resident_ids"] = [int(e) for e in hdr["resident_ids"]]
                keep_list = plan[int(model_layer)]
                keep_set = set(keep_list)
                E = int(hdr["geometry"]["E"])
                hdr["resident_ids"] = list(keep_list)
                hdr["cold_ids"] = [e for e in range(E) if e not in keep_set]
        return hdr

    @classmethod
    def load_layer(
        cls,
        path: Path | str,
        device: str | torch.device = "cuda:0",
        load_cold_to_host: bool = False,
    ) -> K31Exl3LayerArenas:
        """Load one `.exl3` layer file into contiguous 16B-aligned device arenas + `ptab` + `k_row`."""
        t0 = time.perf_counter()
        p = Path(path)
        hdr, data_base, _ = cls.inspect_header(p)
        dev = torch.device(device)
        E = int(hdr["geometry"]["E"])

        keep_list: list[int] | None = None
        keep_set: set[int] | None = None
        cap_gib = cls._get_cap_gib()
        if cap_gib > 0.0 and p.parent.name.startswith("rank"):
            pack_dir = p.parent.parent
            ml = int(hdr["layer"])
            rk = int(hdr["rank"])
            plan = cls._compute_cap_residents(pack_dir, rk, cap_gib)
            if ml in plan:
                keep_list = plan[ml]
                keep_set = set(keep_list)

        ptab_cpu = torch.zeros((9, E), dtype=torch.int64)
        ehk_cpu = torch.zeros((E,), dtype=torch.uint8)
        k_row_np = np.zeros((E,), dtype=np.uint8)
        arenas_dev: list[torch.Tensor] = []
        cold_host: dict[int, dict[str, np.ndarray]] = {}
        dev_bytes = 0
        counts_by_hk: dict[int, int] = {4: 0, 5: 0, 6: 0, 8: 0}
        anchors_d: dict[int, int] = {4: -1, 5: -1, 6: -1, 8: -1}

        fd = os.open(str(p), os.O_RDONLY)
        mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
        try:
            for am in hdr["arenas"]:
                tier = am["tier"]
                hk = int(am["half_k"])
                orig_eids = [int(e) for e in am["expert_ids"]]
                if tier == "res":
                    if keep_set is not None:
                        keep_local = [i for i, eid in enumerate(orig_eids) if eid in keep_set]
                        eids = [orig_eids[i] for i in keep_local]
                    else:
                        keep_local = None
                        eids = orig_eids
                    if not eids:
                        continue
                    k_code = half_k_to_k_map_code(hk)
                    counts_by_hk[hk] = counts_by_hk.get(hk, 0) + len(eids)
                    if eids and anchors_d.get(hk, -1) < 0:
                        anchors_d[hk] = eids[0]
                    for r_idx, tname in enumerate(TENSOR_NAMES):
                        ti = am["tensors"][tname]
                        dt = cls._NP_DT[ti["dtype"]]
                        cnt = int(ti["nbytes"]) // np.dtype(dt).itemsize
                        arr = np.frombuffer(mm, dtype=dt, count=cnt, offset=data_base + int(ti["offset"]))
                        if keep_local is not None and len(keep_local) != len(orig_eids):
                            arr_copy = np.ascontiguousarray(arr.reshape(ti["shape"])[keep_local])
                            del arr
                            t_cpu = torch.from_numpy(arr_copy)
                        else:
                            arr_copy = arr.copy()
                            del arr
                            t_cpu = torch.from_numpy(arr_copy).reshape(ti["shape"])
                        t_dev = t_cpu.to(dev, non_blocking=False).contiguous()
                        if dev.type == "cuda" and (t_dev.data_ptr() % ALIGN) != 0:
                            raise RuntimeError(f"Unaligned GPU tensor pointer for {tname}: {t_dev.data_ptr():#x}")
                        arenas_dev.append(t_dev)
                        dev_bytes += t_dev.numel() * t_dev.element_size()
                        stride_b = t_dev.stride(0) * t_dev.element_size()
                        base = t_dev.data_ptr()
                        for local_i, eid in enumerate(eids):
                            ptab_cpu[r_idx, eid] = base + local_i * stride_b
                    for eid in eids:
                        ehk_cpu[eid] = hk
                        k_row_np[eid] = k_code
                elif load_cold_to_host:
                    eids = orig_eids
                    for tname in TENSOR_NAMES:
                        ti = am["tensors"][tname]
                        dt = cls._NP_DT[ti["dtype"]]
                        cnt = int(ti["nbytes"]) // np.dtype(dt).itemsize
                        arr = np.frombuffer(mm, dtype=dt, count=cnt, offset=data_base + int(ti["offset"]))
                        arr_copy = arr.reshape(ti["shape"]).copy()
                        del arr
                        for local_i, eid in enumerate(eids):
                            cold_host.setdefault(eid, {})[tname] = arr_copy[local_i]
        finally:
            mm.close()
            os.close(fd)

        # Strict resident/cold parity check against header metadata (or capped plan)
        if keep_list is not None and keep_set is not None:
            res_hdr = list(keep_list)
            cold_hdr = [e for e in range(E) if e not in keep_set]
        else:
            res_hdr = [int(e) for e in hdr.get("resident_ids", [])]
            cold_hdr = [int(e) for e in hdr.get("cold_ids", [])]
        loaded_res = set(int(e) for e in np.nonzero(k_row_np > 0)[0].tolist())
        if loaded_res != set(res_hdr):
            raise ValueError(
                f"Resident ID mismatch in {p}: arena has {len(loaded_res)} residents, header lists {len(res_hdr)}"
            )
        if not cold_hdr:
            cold_hdr = [e for e in range(E) if e not in loaded_res]
        elif loaded_res.intersection(cold_hdr):
            raise ValueError(f"Overlap between resident_ids and cold_ids in {p}")

        ptab = ptab_cpu.to(dev).contiguous()
        expert_hk = ehk_cpu.to(dev).contiguous()
        k_row = torch.from_numpy(k_row_np.copy()).to(dev).contiguous()
        dev_bytes += ptab.numel() * 8 + expert_hk.numel() + k_row.numel()

        anchors = (
            max(0, anchors_d[4]),
            max(0, anchors_d[5]),
            max(0, anchors_d[6]),
            max(0, anchors_d[8]),
        )
        return K31Exl3LayerArenas(
            layer=int(hdr["layer"]),
            rank=int(hdr["rank"]),
            plan=str(hdr.get("plan", "unknown")),
            E=E,
            ptab=ptab,
            expert_hk=expert_hk,
            k_row=k_row,
            k_row_cpu=k_row_np,
            resident_ids=res_hdr,
            cold_ids=cold_hdr,
            counts_by_hk=counts_by_hk,
            anchors=anchors,
            arenas_device=arenas_dev,
            cold_host=cold_host,
            device_bytes=dev_bytes,
            load_sec=time.perf_counter() - t0,
        )

    @classmethod
    def load_rank(
        cls,
        pack_dir: Path | str,
        rank: int = 0,
        device: str | torch.device = "cuda:0",
        layers: list[int] | None = None,
        load_cold_to_host: bool = False,
        max_workers: int = 1,
    ) -> tuple[dict[int, K31Exl3LayerArenas], np.ndarray]:
        """Load per-rank `.exl3` layers and populate `k_map[92, 896]` (`0=cold, 3=K3, 4=K4`).

        Returns `(layers_by_li, k_map)` where `li = model_layer - 1` (`0..91`).
        """
        layer_list = list(range(1, NUM_MOE_LAYERS + 1)) if layers is None else [int(x) for x in layers]
        k_map = np.zeros((NUM_MOE_LAYERS, E_PER_LAYER), dtype=np.uint8)
        loaded: dict[int, K31Exl3LayerArenas] = {}

        def _one(ml: int) -> tuple[int, K31Exl3LayerArenas]:
            p = cls.layer_path(pack_dir, rank, ml)
            return ml - 1, cls.load_layer(p, device=device, load_cold_to_host=load_cold_to_host)

        if max_workers > 1 and len(layer_list) > 1:
            with ThreadPoolExecutor(max_workers=min(max_workers, len(layer_list))) as ex:
                for li, st in ex.map(_one, layer_list):
                    loaded[li] = st
                    if 0 <= li < NUM_MOE_LAYERS:
                        k_map[li] = st.k_row_cpu
        else:
            for ml in layer_list:
                li, st = _one(ml)
                loaded[li] = st
                if 0 <= li < NUM_MOE_LAYERS:
                    k_map[li] = st.k_row_cpu

        return loaded, k_map


# ============================================================================
# Part 2: Exact Routing Split & Prefill Slot Builders (CPU + GPU Identical)
# ============================================================================
def split_routing_by_k_map(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    k_row: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Partition `[T, K]` routing into disjoint resident (`k_row > 0`) vs cold (`k_row == 0`) masks."""
    E = int(k_row.shape[0])
    ids = topk_ids.to(torch.int64)
    valid = (ids >= 0) & (ids < E)
    safe = ids.clamp(0, E - 1)
    pair_k = torch.where(valid, k_row[safe], k_row.new_zeros(()))
    nz_w = topk_weights != 0
    resident_mask = (pair_k > 0) & nz_w
    cold_mask = valid & (pair_k == 0) & nz_w
    return {
        "valid_mask": valid,
        "pair_k": pair_k,
        "resident_mask": resident_mask,
        "cold_mask": cold_mask,
        "k3_mask": (pair_k == 3) & nz_w,
        "k4_mask": (pair_k == 4) & nz_w,
    }


@dataclass
class X4cPrefillSlots:
    row_map: torch.Tensor    # [n_tot, 64] int32 (-1 = padded empty row)
    row_w: torch.Tensor      # [n_tot, 64] float32
    up_tr: torch.Tensor      # [2 * n_tot] int64
    up_suh: torch.Tensor     # [2 * n_tot] int64
    up_svh: torch.Tensor     # [2 * n_tot] int64
    dn_tr: torch.Tensor      # [n_tot] int64
    dn_suh: torch.Tensor     # [n_tot] int64
    dn_svh: torch.Tensor     # [n_tot] int64
    slot_experts: torch.Tensor  # [n_tot] int64 (for audit / tests)
    n_k3: int
    n_k4: int


def build_x4c_prefill_slots(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    ptab: torch.Tensor,
    k_row: torch.Tensor,
) -> X4cPrefillSlots:
    """Build 64-row x4c prefill slots partitioned `[0, n_k3)` (K=3) then `[n_k3, n_k3+n_k4)` (K=4).

    Strictly filters out every cold expert (`k_row == 0`) -> mathematically 0 cold-expert leak!
    """
    device = topk_ids.device
    E = int(k_row.shape[0])
    T, topk = int(topk_ids.shape[0]), int(topk_ids.shape[1])

    ids_f = topk_ids.reshape(-1).to(torch.int64)
    wts_f = topk_weights.reshape(-1).to(torch.float32)
    tok_f = torch.arange(T, device=device, dtype=torch.int32).repeat_interleave(topk)

    valid = (ids_f >= 0) & (ids_f < E)
    safe_e = ids_f.clamp(0, E - 1)
    pair_k = torch.where(valid, k_row[safe_e], k_row.new_zeros(()))
    res_mask = ((pair_k == 3) | (pair_k == 4)) & (wts_f != 0.0)

    r_e = ids_f[res_mask]
    r_t = tok_f[res_mask]
    r_w = wts_f[res_mask]
    r_k = pair_k[res_mask]

    if r_e.numel() == 0:
        empty_i32 = torch.empty((0, X4C_SLOT_ROWS), dtype=torch.int32, device=device)
        empty_f32 = torch.empty((0, X4C_SLOT_ROWS), dtype=torch.float32, device=device)
        empty_i64 = torch.empty((0,), dtype=torch.int64, device=device)
        return X4cPrefillSlots(
            row_map=empty_i32, row_w=empty_f32,
            up_tr=empty_i64, up_suh=empty_i64, up_svh=empty_i64,
            dn_tr=empty_i64, dn_suh=empty_i64, dn_svh=empty_i64,
            slot_experts=empty_i64, n_k3=0, n_k4=0,
        )

    sort_key = (r_k == 4).to(torch.int64) * E + r_e
    order = torch.argsort(sort_key, stable=True)
    s_key = sort_key[order]
    s_t = r_t[order]
    s_w = r_w[order]

    uniq_keys, counts = torch.unique_consecutive(s_key, return_counts=True)
    uniq_e = uniq_keys % E
    uniq_is_k4 = uniq_keys >= E
    nsl = (counts + (X4C_SLOT_ROWS - 1)) // X4C_SLOT_ROWS

    n_k3 = int(nsl[~uniq_is_k4].sum().item())
    n_k4 = int(nsl[uniq_is_k4].sum().item())
    n_tot = n_k3 + n_k4

    slot_starts = torch.cumsum(nsl, dim=0) - nsl
    pair_starts = torch.cumsum(counts, dim=0) - counts
    n_uniq = int(uniq_keys.shape[0])
    grp_idx = torch.repeat_interleave(torch.arange(n_uniq, device=device, dtype=torch.int64), counts)
    pos_in_exp = torch.arange(s_t.numel(), device=device, dtype=torch.int64) - pair_starts[grp_idx]
    dest_row = slot_starts[grp_idx] * X4C_SLOT_ROWS + pos_in_exp

    row_map = torch.full((n_tot * X4C_SLOT_ROWS,), -1, dtype=torch.int32, device=device)
    row_w = torch.zeros((n_tot * X4C_SLOT_ROWS,), dtype=torch.float32, device=device)
    row_map[dest_row] = s_t
    row_w[dest_row] = s_w
    row_map = row_map.view(n_tot, X4C_SLOT_ROWS).contiguous()
    row_w = row_w.view(n_tot, X4C_SLOT_ROWS).contiguous()

    slot_e = torch.repeat_interleave(uniq_e, nsl)
    up_tr = torch.stack([ptab[0, slot_e], ptab[1, slot_e]], dim=1).reshape(-1).contiguous()
    up_suh = torch.stack([ptab[2, slot_e], ptab[3, slot_e]], dim=1).reshape(-1).contiguous()
    up_svh = torch.stack([ptab[4, slot_e], ptab[5, slot_e]], dim=1).reshape(-1).contiguous()
    dn_tr = ptab[6, slot_e].contiguous()
    dn_suh = ptab[7, slot_e].contiguous()
    dn_svh = ptab[8, slot_e].contiguous()

    return X4cPrefillSlots(
        row_map=row_map, row_w=row_w,
        up_tr=up_tr, up_suh=up_suh, up_svh=up_svh,
        dn_tr=dn_tr, dn_suh=dn_suh, dn_svh=dn_svh,
        slot_experts=slot_e, n_k3=n_k3, n_k4=n_k4,
    )


@dataclass
class GroupedMmBitGroup:
    half_k: int
    uniq_e: torch.Tensor       # [U] int64 active resident expert IDs
    counts: torch.Tensor       # [U] int64 pair counts per active expert
    tok_ids: torch.Tensor      # [N_g] int32
    local_exp: torch.Tensor    # [N_g] int32 (0..U-1)
    row_w: torch.Tensor        # [N_g] float32
    ptrs: list[torch.Tensor]   # 9 tensors [U] int64 (g_tr..d_svh)


def build_grouped_mm_prefill_groups(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    ptab: torch.Tensor,
    expert_hk: torch.Tensor,
) -> list[GroupedMmBitGroup]:
    """Group resident (`expert_hk > 0`) pairs by `half_k` for L2-chunked FP16 unpack + `F.grouped_mm`."""
    device = topk_ids.device
    E = int(expert_hk.shape[0])
    T, topk = int(topk_ids.shape[0]), int(topk_ids.shape[1])

    ids_f = topk_ids.reshape(-1).to(torch.int64)
    wts_f = topk_weights.reshape(-1).to(torch.float32)
    tok_f = torch.arange(T, device=device, dtype=torch.int32).repeat_interleave(topk)

    valid = (ids_f >= 0) & (ids_f < E)
    safe_e = ids_f.clamp(0, E - 1)
    pair_hk = torch.where(valid, expert_hk[safe_e], expert_hk.new_zeros(()))
    res_mask = (pair_hk > 0) & (wts_f != 0.0)
    if not bool(res_mask.any().item()):
        return []

    r_e = ids_f[res_mask]
    r_t = tok_f[res_mask]
    r_w = wts_f[res_mask]
    r_hk = pair_hk[res_mask]

    groups: list[GroupedMmBitGroup] = []
    for hk in (4, 5, 6, 8):
        m = r_hk == hk
        if not bool(m.any().item()):
            continue
        ge = r_e[m]
        gt = r_t[m]
        gw = r_w[m]
        order = torch.argsort(ge, stable=True)
        se = ge[order]
        st = gt[order].contiguous()
        sw = gw[order].contiguous()
        uniq_e, counts = torch.unique_consecutive(se, return_counts=True)
        u_cnt = int(uniq_e.shape[0])
        local_exp = torch.repeat_interleave(torch.arange(u_cnt, device=device, dtype=torch.int32), counts).contiguous()
        ptrs = [ptab[r, uniq_e].contiguous() for r in range(9)]
        groups.append(
            GroupedMmBitGroup(
                half_k=hk, uniq_e=uniq_e, counts=counts,
                tok_ids=st, local_exp=local_exp, row_w=sw, ptrs=ptrs,
            )
        )
    return groups


# ============================================================================
# Part 3: Preallocated CUDA-Graph-Safe Decode & Prefill Workspaces
# ============================================================================
class _DecodeWorkspace:
    """Fixed-size decode workspace shared across all 92 layers (47.9 MiB, 100% CUDA-graph safe)."""

    def __init__(self, device: torch.device, max_tokens: int = DECODE_MAX_TOKENS, max_slots: int = 256):
        self.device = device
        self.max_tokens = int(max_tokens)
        self.max_slots = int(max_slots)
        self.rmap = torch.full((max_slots, 8), -1, dtype=torch.int32, device=device)
        self.rw = torch.zeros((max_slots, 8), dtype=torch.float32, device=device)
        self.stab = torch.zeros((9 * max_slots,), dtype=torch.int64, device=device)
        self.slot_hk = torch.zeros((max_slots,), dtype=torch.uint8, device=device)
        self.nlive = torch.zeros((5,), dtype=torch.int32, device=device)
        self.tok_cnt = torch.zeros((max_tokens,), dtype=torch.int32, device=device)
        self.tok_src = torch.zeros((max_tokens, TOPK), dtype=torch.int32, device=device)
        self.up_bfrag = torch.zeros((2 * max_slots, HIDDEN // 16, 32, 2), dtype=torch.uint32, device=device)
        self.c_up = torch.empty((2 * max_slots, 8, INTER_RANK), dtype=torch.float16, device=device)
        self.dn_bfrag = torch.zeros((max_slots, INTER_RANK // 16, 32, 2), dtype=torch.uint32, device=device)
        self.c_down = torch.empty((max_slots, 8, HIDDEN), dtype=torch.bfloat16, device=device)
        # r17 Fusion 2: self-resetting partner-handoff counters [max_slots * 3], zero-initialized once!
        self.act_done = torch.zeros((max_slots * (INTER_RANK // 128),), dtype=torch.int32, device=device)


class _X4cPrefillWorkspace:
    """Chunked scratch workspace for native SM120 x4c cubin prefill."""

    def __init__(self, device: torch.device, chunk: int = 64, init_T: int = 4096):
        self.device = device
        self.chunk = int(chunk)
        self.a_buf = torch.empty((2 * chunk, 4, HIDDEN // 16, 256), dtype=torch.float16, device=device)
        self.cu_buf = torch.empty((2 * chunk, X4C_SLOT_ROWS, INTER_RANK), dtype=torch.float16, device=device)
        self.di_buf = torch.empty((chunk, 4, INTER_RANK // 16, 256), dtype=torch.float16, device=device)
        self.cd_buf = torch.empty((chunk, X4C_SLOT_ROWS, HIDDEN), dtype=torch.float16, device=device)
        self.cap_T = 0
        self.tok_cnt: torch.Tensor | None = None
        self.tok_src: torch.Tensor | None = None
        self.ensure_tokens(init_T)

    def ensure_tokens(self, T: int) -> None:
        if T <= self.cap_T:
            return
        cap = max(int(T), 4096)
        self.tok_cnt = torch.empty((cap,), dtype=torch.int32, device=self.device)
        self.tok_src = torch.empty((cap, TOPK), dtype=torch.int32, device=self.device)
        self.cap_T = cap


class _GroupedMmPrefillWorkspace:
    """L2-chunked (`B=8`) FP16 unpack + BF16 `F.grouped_mm` fallback workspace."""

    def __init__(self, device: torch.device, chunk_experts: int = 8):
        self.device = device
        self.B = int(chunk_experts)
        self.w_up_f16 = torch.empty((self.B, INTER_RANK, HIDDEN), dtype=torch.float16, device=device)
        self.w_up_bf16 = torch.empty((self.B, INTER_RANK, HIDDEN), dtype=torch.bfloat16, device=device)
        self.w_dn_f16 = torch.empty((self.B, HIDDEN, INTER_RANK), dtype=torch.float16, device=device)
        self.w_dn_bf16 = torch.empty((self.B, HIDDEN, INTER_RANK), dtype=torch.bfloat16, device=device)


# ============================================================================
# Part 4: Unified Decode + Prefill Runtime (`K31Exl3MoERuntime`)
# ============================================================================
def compute_decode_slot_caps(layer: K31Exl3LayerArenas, T: int, topk: int = TOPK) -> tuple[int, int, int, int]:
    """Exact worst-case 8-row slot caps for `T <= 8` (guarantees 0% overflow inside CUDA graphs)."""
    max_e = T * topk
    c2 = min(max_e, layer.counts_by_hk.get(4, 0))
    c25 = min(max_e, layer.counts_by_hk.get(5, 0))
    c3 = min(max_e, layer.counts_by_hk.get(6, 0))
    c4 = min(max_e, layer.counts_by_hk.get(8, 0))
    return (c2, c25, c3, c4)


def compute_decode_unified_cap(layer: K31Exl3LayerArenas, T: int, topk: int = TOPK) -> int:
    """Exact worst-case unified K=3/K=4 slot cap for `T <= 8` (`min(T * topk, n_k3 + n_k4)`)."""
    return min(T * topk, layer.counts_by_hk.get(6, 0) + layer.counts_by_hk.get(8, 0))


def is_exl3_moe_fused3_enabled() -> bool:
    """Master opt-in toggle for r17 EXL3 MoE 3-fusion decode (default False / '0')."""
    return os.environ.get("VLLM_MOET_K31_EXL3_MOE_FUSED3", "0") == "1"


def get_exl3_moe_fused_up_act_override() -> bool | None:
    """Optional override for Fusion 2 (`up+act` partner handoff): '1' -> True, '0' -> False, unset -> auto."""
    v = os.environ.get("VLLM_MOET_K31_EXL3_MOE_FUSED_UP_ACT", "").strip()
    if v == "1":
        return True
    if v == "0":
        return False
    return None


def k31_exl3_moe_decode(
    lib_moe: ctypes.CDLL,
    layer: K31Exl3LayerArenas,
    ws: _DecodeWorkspace,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    output: torch.Tensor,
    *,
    fast_math: bool = True,
    add_to_out: bool = False,
    use_unified: bool = False,
    use_fused3: bool | None = None,
    fuse_up_act: bool | None = None,
    skip_out_gather: bool = False,
) -> None:
    """CUDA-Graph-safe EXL3 decode (`T <= 8`) via `libk31_exl3_moe_sm120.so`.

    When `use_fused3=True` (or `VLLM_MOET_K31_EXL3_MOE_FUSED3=1` when `use_fused3 is None`)
    and the layer has only K=3/K=4 residents, dispatches `k31_exl3_wide_layer_k3k4_fused_c`:
      - Fusion 1: `build_slots + stage_in` -> 1 launch (`k31_wide_build_and_stage_in_k3k4_kernel`)
      - Fusion 2: `up_k3k4 + act_situ_bfrag` -> 1 launch (`k31_exl3_moe_up_act_k3k4_kernel`) if
                  compiled with `REG<=64, STACK=0, LOCAL=0`, else safe `6->4` fallback
      - Fusion 3: skips `out_det_gather` when `skip_out_gather=True`, handing `(c_down, tok_cnt,
                  pre-sorted tok_src)` directly to `wait_inject_split_reduce_add_exl3_kernel`.

    Otherwise, when `use_unified=True` and the layer has only K=3/K=4 residents, dispatches
    `k31_exl3_wide_layer_k3k4_c` (6 launches). Otherwise dispatches `k31_exl3_wide_layer_mixed4_c`.
    """
    T = int(hidden_states.shape[0])
    topk = int(topk_ids.shape[1])
    if T <= 0:
        return
    if T > ws.max_tokens:
        raise ValueError(f"Decode T={T} exceeds workspace max_tokens={ws.max_tokens}")

    dev_idx = hidden_states.device.index or 0
    stream_u64 = int(torch.cuda.current_stream(hidden_states.device).cuda_stream)
    ids32 = 1 if topk_ids.dtype == torch.int32 else 0
    wts16 = 1 if topk_weights.dtype == torch.float16 else 0

    eff_fused3 = is_exl3_moe_fused3_enabled() if use_fused3 is None else bool(use_fused3)
    if eff_fused3 and layer.has_only_k3_k4() and hasattr(lib_moe, "k31_exl3_wide_layer_k3k4_fused_c"):
        n_cap = compute_decode_unified_cap(layer, T, topk)
        if n_cap > ws.max_slots:
            raise RuntimeError(f"Fused unified decode slot cap {n_cap} > ws.max_slots={ws.max_slots}")
        if n_cap == 0:
            if skip_out_gather:
                ws.tok_cnt[:T].zero_()
            elif not add_to_out:
                output[:T].zero_()
            return
        eff_fuse_up_act = fuse_up_act
        if eff_fuse_up_act is None:
            eff_fuse_up_act = get_exl3_moe_fused_up_act_override()
        if eff_fuse_up_act is None:
            eff_fuse_up_act = bool(
                hasattr(lib_moe, "k31_exl3_fused_up_act_supported_c")
                and int(lib_moe.k31_exl3_fused_up_act_supported_c()) == 1
            )
        rc = lib_moe.k31_exl3_wide_layer_k3k4_fused_c(
            dev_idx, stream_u64,
            int(hidden_states.data_ptr()), int(output.data_ptr()),
            int(topk_ids.data_ptr()), int(topk_weights.data_ptr()),
            int(layer.ptab.data_ptr()), int(layer.expert_hk.data_ptr()),
            int(ws.rmap.data_ptr()), int(ws.rw.data_ptr()),
            int(ws.stab.data_ptr()), int(ws.slot_hk.data_ptr()),
            int(ws.nlive.data_ptr()),
            int(ws.tok_cnt.data_ptr()), int(ws.tok_src.data_ptr()),
            int(ws.up_bfrag.data_ptr()), int(ws.c_up.data_ptr()),
            int(ws.dn_bfrag.data_ptr()), int(ws.c_down.data_ptr()),
            int(ws.act_done.data_ptr()),
            T, topk, layer.E, n_cap,
            ids32, wts16, 1 if fast_math else 0, 1 if add_to_out else 0,
            1 if eff_fuse_up_act else 0, 1 if skip_out_gather else 0,
        )
        if rc != 0:
            raise RuntimeError(
                f"k31_exl3_wide_layer_k3k4_fused_c failed with rc={rc} "
                f"(layer={layer.layer}, T={T}, fuse_up_act={eff_fuse_up_act}, skip_out_gather={skip_out_gather})"
            )
        return
    if skip_out_gather:
        raise RuntimeError(
            "skip_out_gather=True requires k31_exl3_wide_layer_k3k4_fused_c and K3/K4-only layer "
            f"(layer={layer.layer}, has_only_k3_k4={layer.has_only_k3_k4()})"
        )

    if use_unified and layer.has_only_k3_k4() and hasattr(lib_moe, "k31_exl3_wide_layer_k3k4_c"):
        n_cap = compute_decode_unified_cap(layer, T, topk)
        if n_cap > ws.max_slots:
            raise RuntimeError(f"Unified decode slot cap {n_cap} > ws.max_slots={ws.max_slots}")
        if n_cap == 0:
            if not add_to_out:
                output[:T].zero_()
            return
        rc = lib_moe.k31_exl3_wide_layer_k3k4_c(
            dev_idx, stream_u64,
            int(hidden_states.data_ptr()), int(output.data_ptr()),
            int(topk_ids.data_ptr()), int(topk_weights.data_ptr()),
            int(layer.ptab.data_ptr()), int(layer.expert_hk.data_ptr()),
            int(ws.rmap.data_ptr()), int(ws.rw.data_ptr()),
            int(ws.stab.data_ptr()), int(ws.slot_hk.data_ptr()),
            int(ws.nlive.data_ptr()),
            int(ws.tok_cnt.data_ptr()), int(ws.tok_src.data_ptr()),
            int(ws.up_bfrag.data_ptr()), int(ws.c_up.data_ptr()),
            int(ws.dn_bfrag.data_ptr()), int(ws.c_down.data_ptr()),
            T, topk, layer.E, n_cap,
            ids32, wts16, 1 if fast_math else 0, 1 if add_to_out else 0,
        )
        if rc != 0:
            raise RuntimeError(f"k31_exl3_wide_layer_k3k4_c failed with rc={rc} (layer={layer.layer}, T={T})")
        return

    c2, c25, c3, c4 = compute_decode_slot_caps(layer, T, topk)
    n_tot = c2 + c25 + c3 + c4
    if n_tot > ws.max_slots:
        raise RuntimeError(f"Decode slot caps {(c2, c25, c3, c4)} sum={n_tot} > ws.max_slots={ws.max_slots}")
    if n_tot == 0:
        if not add_to_out:
            output[:T].zero_()
        return

    a2, a25, a3, a4 = layer.anchors

    rc = lib_moe.k31_exl3_wide_layer_mixed4_c(
        dev_idx, stream_u64,
        int(hidden_states.data_ptr()), int(output.data_ptr()),
        int(topk_ids.data_ptr()), int(topk_weights.data_ptr()),
        int(layer.ptab.data_ptr()), int(layer.expert_hk.data_ptr()),
        int(ws.rmap.data_ptr()), int(ws.rw.data_ptr()),
        int(ws.stab.data_ptr()), int(ws.nlive.data_ptr()),
        int(ws.tok_cnt.data_ptr()), int(ws.tok_src.data_ptr()),
        int(ws.up_bfrag.data_ptr()), int(ws.c_up.data_ptr()),
        int(ws.dn_bfrag.data_ptr()), int(ws.c_down.data_ptr()),
        T, topk, layer.E,
        c2, c25, c3, c4,
        a2, a25, a3, a4,
        ids32, wts16, 1 if fast_math else 0, 1 if add_to_out else 0,
    )
    if rc != 0:
        raise RuntimeError(f"k31_exl3_wide_layer_mixed4_c failed with rc={rc} (layer={layer.layer}, T={T})")


class K31Exl3MoERuntime:
    """Complete Plan M3d / M3a EXL3 MoE runtime for Kimi-K3.1-Pro TP8 (Decode + Prefill)."""

    def __init__(
        self,
        pack_dir: Path | str,
        *,
        cubin_dir: Path | str | None = None,
        exl3_moe_so: Path | str | None = None,
        x4c_bridge_so: Path | str | None = None,
        prefill_backend: str = "auto",   # "auto" | "x4c" | "grouped_mm"
        fast_math: bool = True,
        x4c_chunk_slots: int = 64,
        grouped_chunk_experts: int = 8,
        verify_cubins: bool = True,
    ):
        self.pack_dir = Path(pack_dir)
        self.cubin_dir = Path(cubin_dir) if cubin_dir else Path(
            os.environ.get("VLLM_MOET_K31_EXL3_CUBIN_DIR", str(DEFAULT_CUBIN_DIR))
        )
        self.exl3_moe_so = exl3_moe_so
        self.x4c_bridge_so = x4c_bridge_so
        self.prefill_backend = prefill_backend.strip().lower()
        if self.prefill_backend not in ("auto", "x4c", "grouped_mm"):
            raise ValueError(f"Invalid prefill_backend={prefill_backend!r}")
        self.fast_math = bool(fast_math)
        self.x4c_chunk_slots = int(x4c_chunk_slots)
        self.grouped_chunk_experts = int(grouped_chunk_experts)
        self.verify_cubins = bool(verify_cubins)

        self.k_map = np.zeros((NUM_MOE_LAYERS, E_PER_LAYER), dtype=np.uint8)
        self.layers: dict[int, K31Exl3LayerArenas] = {}
        self._lib_moe: ctypes.CDLL | None = None
        self._lib_x4c: ctypes.CDLL | None = None
        self._cubin_manifest: dict[str, Any] | None = None
        self._x4c_ready_devs: set[int] = set()
        self._x4c_failed_reason: str | None = None
        self._decode_ws: dict[int, _DecodeWorkspace] = {}
        self._x4c_ws: dict[int, _X4cPrefillWorkspace] = {}
        self._gmm_ws: dict[int, _GroupedMmPrefillWorkspace] = {}

    @property
    def total_device_bytes(self) -> int:
        return sum(st.device_bytes for st in self.layers.values())

    def summary(self) -> dict[str, Any]:
        plans = sorted({st.plan for st in self.layers.values()})
        n_res = int((self.k_map > 0).sum())
        n_k4 = int((self.k_map == 4).sum())
        n_k3 = int((self.k_map == 3).sum())
        n_cold = int(len(self.layers) * E_PER_LAYER - n_res) if self.layers else 0
        return {
            "pack_dir": str(self.pack_dir),
            "layers_loaded": len(self.layers),
            "plans": plans,
            "resident_experts": n_res,
            "k4_experts": n_k4,
            "k3_experts": n_k3,
            "cold_experts": n_cold,
            "device_gib": round(self.total_device_bytes / (1024 ** 3), 4),
            "prefill_backend": self.prefill_backend,
            "x4c_ready_devs": sorted(self._x4c_ready_devs),
            "x4c_fallback_reason": self._x4c_failed_reason,
        }

    def load_layer(
        self,
        li: int,
        model_layer: int,
        rank: int = 0,
        device: str | torch.device = "cuda:0",
        load_cold_to_host: bool = False,
    ) -> K31Exl3LayerArenas:
        """Load one layer (`model_layer` in 1..92) into `self.layers[li]` & `self.k_map[li]`."""
        p = K31Exl3MoEArenaLoader.layer_path(self.pack_dir, rank, model_layer)
        st = K31Exl3MoEArenaLoader.load_layer(p, device=device, load_cold_to_host=load_cold_to_host)
        self.layers[int(li)] = st
        if 0 <= li < NUM_MOE_LAYERS:
            self.k_map[int(li)] = st.k_row_cpu
        return st

    def load_all_layers(
        self,
        rank: int = 0,
        device: str | torch.device = "cuda:0",
        layers: list[int] | None = None,
        load_cold_to_host: bool = False,
        max_workers: int = 1,
    ) -> None:
        loaded, km = K31Exl3MoEArenaLoader.load_rank(
            self.pack_dir, rank=rank, device=device, layers=layers,
            load_cold_to_host=load_cold_to_host, max_workers=max_workers,
        )
        self.layers.update(loaded)
        for li, st in loaded.items():
            if 0 <= li < NUM_MOE_LAYERS:
                self.k_map[li] = st.k_row_cpu

    def _ensure_moe_lib(self) -> ctypes.CDLL:
        if self._lib_moe is None:
            self._lib_moe = load_exl3_moe_lib(self.exl3_moe_so)
        return self._lib_moe

    def _ensure_x4c_ready(self, device: torch.device) -> bool:
        if self.prefill_backend == "grouped_mm":
            return False
        if device.type != "cuda":
            self._x4c_failed_reason = "non-cuda device"
            return False
        dev_idx = device.index or 0
        if dev_idx in self._x4c_ready_devs:
            return True
        try:
            if self.verify_cubins and self._cubin_manifest is None:
                self._cubin_manifest = verify_x4c_cubins(self.cubin_dir)
            if self._lib_x4c is None:
                self._lib_x4c = load_x4c_bridge_lib(self.x4c_bridge_so)
            if self._lib_x4c.k31_x4c_driver_available_c() != 1:
                raise RuntimeError("CUDA Driver API (libcuda.so.1) unavailable")
            rc = self._lib_x4c.k31_x4c_init_cubins_c(dev_idx, str(self.cubin_dir).encode("utf-8"))
            if rc != 0:
                raise RuntimeError(f"k31_x4c_init_cubins_c(dev={dev_idx}) failed rc={rc}")
            self._x4c_ready_devs.add(dev_idx)
            self._x4c_failed_reason = None
            return True
        except Exception as exc:
            self._x4c_failed_reason = f"{type(exc).__name__}: {exc}"
            if self.prefill_backend == "x4c":
                raise
            return False

    def warmup(self, device: str | torch.device, max_decode_tokens: int = DECODE_MAX_TOKENS) -> dict[str, Any]:
        """Preallocate CUDA-graph-safe decode workspace and preload x4c cubins BEFORE graph capture."""
        dev = torch.device(device)
        self._ensure_moe_lib()
        dev_key = dev.index or 0 if dev.type == "cuda" else -1
        if dev_key not in self._decode_ws:
            self._decode_ws[dev_key] = _DecodeWorkspace(dev, max_tokens=max_decode_tokens, max_slots=256)
        x4c_ok = False
        if dev.type == "cuda":
            x4c_ok = self._ensure_x4c_ready(dev)
            if x4c_ok and dev_key not in self._x4c_ws:
                self._x4c_ws[dev_key] = _X4cPrefillWorkspace(dev, chunk=self.x4c_chunk_slots)
            if dev_key not in self._gmm_ws:
                self._gmm_ws[dev_key] = _GroupedMmPrefillWorkspace(dev, chunk_experts=self.grouped_chunk_experts)
        return {"device": str(dev), "x4c_ready": x4c_ok, "x4c_fallback_reason": self._x4c_failed_reason}

    def get_decode_workspace(self, device: str | torch.device) -> _DecodeWorkspace:
        dev = torch.device(device)
        dev_key = dev.index or 0 if dev.type == "cuda" else -1
        ws = self._decode_ws.get(dev_key)
        if ws is None:
            ws = self._decode_ws[dev_key] = _DecodeWorkspace(dev, max_tokens=DECODE_MAX_TOKENS, max_slots=256)
        return ws

    def get_decode_exl3_buffers(self, device: str | torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(c_down, tok_cnt, tok_src)` for r17 Fusion 3 (`wait_inject_split_reduce_add_exl3`)."""
        ws = self.get_decode_workspace(device)
        return ws.c_down, ws.tok_cnt, ws.tok_src

    def fused_up_act_supported(self) -> bool:
        lib = self._ensure_moe_lib()
        return bool(
            hasattr(lib, "k31_exl3_fused_up_act_supported_c")
            and int(lib.k31_exl3_fused_up_act_supported_c()) == 1
        )

    def decode(
        self,
        li: int,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        output: torch.Tensor,
        *,
        add_to_out: bool = False,
        use_unified: bool = False,
        use_fused3: bool | None = None,
        fuse_up_act: bool | None = None,
        skip_out_gather: bool = False,
    ) -> None:
        """CUDA-Graph-safe EXL3 decode (`T <= 8`) for resident experts (`k_map[li] > 0`)."""
        layer = self.layers[li]
        ws = self.get_decode_workspace(hidden_states.device)
        k31_exl3_moe_decode(
            self._ensure_moe_lib(), layer, ws, hidden_states, topk_ids, topk_weights, output,
            fast_math=self.fast_math, add_to_out=add_to_out, use_unified=use_unified,
            use_fused3=use_fused3, fuse_up_act=fuse_up_act, skip_out_gather=skip_out_gather,
        )

    def _prefill_x4c(
        self,
        layer: K31Exl3LayerArenas,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        output: torch.Tensor,
        add_to_out: bool,
    ) -> None:
        T = int(hidden_states.shape[0])
        dev = hidden_states.device
        dev_idx = dev.index or 0
        ws = self._x4c_ws.get(dev_idx)
        if ws is None:
            ws = self._x4c_ws[dev_idx] = _X4cPrefillWorkspace(dev, chunk=self.x4c_chunk_slots, init_T=T)
        ws.ensure_tokens(T)

        slots = build_x4c_prefill_slots(topk_ids, topk_weights, layer.ptab, layer.k_row)
        out_fp32 = 1 if output.dtype == torch.float32 else 0
        if slots.n_k3 + slots.n_k4 == 0:
            if not add_to_out:
                output[:T].zero_()
            return

        x_bf16 = hidden_states if (hidden_states.dtype == torch.bfloat16 and hidden_states.is_contiguous()) else hidden_states.to(torch.bfloat16).contiguous()
        stream_u64 = int(torch.cuda.current_stream(dev).cuda_stream)
        assert self._lib_x4c is not None and ws.tok_cnt is not None and ws.tok_src is not None

        rc = self._lib_x4c.k31_x4c_layer_mixed_k3k4_c(
            dev_idx, stream_u64,
            int(x_bf16.data_ptr()), int(output.data_ptr()),
            int(slots.row_map.data_ptr()), int(slots.row_w.data_ptr()),
            int(slots.up_tr.data_ptr()), int(slots.up_suh.data_ptr()), int(slots.up_svh.data_ptr()),
            int(slots.dn_tr.data_ptr()), int(slots.dn_suh.data_ptr()), int(slots.dn_svh.data_ptr()),
            int(ws.a_buf.data_ptr()), int(ws.cu_buf.data_ptr()), int(ws.di_buf.data_ptr()), int(ws.cd_buf.data_ptr()),
            int(ws.tok_cnt.data_ptr()), int(ws.tok_src.data_ptr()),
            T, slots.n_k3, slots.n_k4, ws.chunk,
            1 if self.fast_math else 0, 1 if add_to_out else 0, out_fp32,
        )
        if rc != 0:
            raise RuntimeError(f"k31_x4c_layer_mixed_k3k4_c failed rc={rc} (layer={layer.layer}, T={T})")

    def _prefill_grouped_mm(
        self,
        layer: K31Exl3LayerArenas,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        output: torch.Tensor,
        add_to_out: bool,
    ) -> None:
        """Fallback prefill: L2-chunked (`B=8`) FP16 unpack + BF16 `F.grouped_mm` via `libk31_exl3_moe_sm120.so`."""
        T = int(hidden_states.shape[0])
        dev = hidden_states.device
        dev_idx = dev.index or 0
        lib = self._ensure_moe_lib()
        ws = self._gmm_ws.get(dev_idx)
        if ws is None:
            ws = self._gmm_ws[dev_idx] = _GroupedMmPrefillWorkspace(dev, chunk_experts=self.grouped_chunk_experts)

        groups = build_grouped_mm_prefill_groups(topk_ids, topk_weights, layer.ptab, layer.expert_hk)
        if not groups:
            if not add_to_out:
                output[:T].zero_()
            return

        x_bf16 = hidden_states if (hidden_states.dtype == torch.bfloat16 and hidden_states.is_contiguous()) else hidden_states.to(torch.bfloat16).contiguous()
        out_is_fp32 = output.dtype == torch.float32
        out_bf16 = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev) if out_is_fp32 else output[:T]
        stream_u64 = int(torch.cuda.current_stream(dev).cuda_stream)
        B = ws.B
        first_write = not add_to_out

        for grp in groups:
            U = int(grp.uniq_e.shape[0])
            N_rows = int(grp.tok_ids.shape[0])
            counts_cpu = grp.counts.cpu().tolist()
            ydn_bf16 = torch.empty((N_rows, HIDDEN), dtype=torch.bfloat16, device=dev)

            row_off = 0
            for e0 in range(0, U, B):
                cnt = min(B, U - e0)
                chunk_counts = counts_cpu[e0 : e0 + cnt]
                n_r = int(sum(chunk_counts))
                r0, r1 = row_off, row_off + n_r
                row_off = r1
                offs = torch.tensor(chunk_counts, dtype=torch.int32, device=dev).cumsum(0).to(torch.int32)
                tok_sub = grp.tok_ids[r0:r1].contiguous()
                exp_sub = (grp.local_exp[r0:r1] - e0).contiguous()

                # Separate H128(x * g_suh) & H128(x * u_suh) for exact real-weight EXL3 gate/up parity
                xh_g = torch.empty((n_r, HIDDEN), dtype=torch.bfloat16, device=dev)
                xh_u = torch.empty((n_r, HIDDEN), dtype=torch.bfloat16, device=dev)
                rc = lib.k31_exl3_prefill_had128_gather_c(
                    dev_idx, stream_u64, x_bf16.data_ptr(), tok_sub.data_ptr(), exp_sub.data_ptr(),
                    grp.ptrs[2][e0:].data_ptr(), xh_g.data_ptr(), 0, n_r, HIDDEN, 1,
                )
                if rc != 0:
                    raise RuntimeError(f"k31_exl3_prefill_had128_gather_c(g) rc={rc}")
                rc = lib.k31_exl3_prefill_had128_gather_c(
                    dev_idx, stream_u64, x_bf16.data_ptr(), tok_sub.data_ptr(), exp_sub.data_ptr(),
                    grp.ptrs[3][e0:].data_ptr(), xh_u.data_ptr(), 0, n_r, HIDDEN, 1,
                )
                if rc != 0:
                    raise RuntimeError(f"k31_exl3_prefill_had128_gather_c(u) rc={rc}")

                # Gate: L2-warm FP16 unpack -> BF16 grouped_mm
                rc = lib.k31_exl3_unpack_batch_c(
                    dev_idx, stream_u64, grp.ptrs[0][e0:].data_ptr(), ws.w_up_f16.data_ptr(),
                    cnt, INTER_RANK, HIDDEN, grp.half_k, 0,
                )
                if rc != 0:
                    raise RuntimeError(f"k31_exl3_unpack_batch_c(g) rc={rc}")
                ws.w_up_bf16[:cnt].copy_(ws.w_up_f16[:cnt])
                yg = F.grouped_mm(xh_g, ws.w_up_bf16[:cnt].transpose(-2, -1), offs=offs, out_dtype=torch.bfloat16)

                # Up: L2-warm FP16 unpack -> BF16 grouped_mm
                rc = lib.k31_exl3_unpack_batch_c(
                    dev_idx, stream_u64, grp.ptrs[1][e0:].data_ptr(), ws.w_up_f16.data_ptr(),
                    cnt, INTER_RANK, HIDDEN, grp.half_k, 0,
                )
                if rc != 0:
                    raise RuntimeError(f"k31_exl3_unpack_batch_c(u) rc={rc}")
                ws.w_up_bf16[:cnt].copy_(ws.w_up_f16[:cnt])
                yu = F.grouped_mm(xh_u, ws.w_up_bf16[:cnt].transpose(-2, -1), offs=offs, out_dtype=torch.bfloat16)

                # Fused H128(yg)*g_svh, H128(yu)*u_svh, exact SiTU(4,25), H128(*d_suh)
                hdn = torch.empty((n_r, INTER_RANK), dtype=torch.bfloat16, device=dev)
                rc = lib.k31_exl3_prefill_situ_had128_c(
                    dev_idx, stream_u64, yg.data_ptr(), yu.data_ptr(), exp_sub.data_ptr(),
                    grp.ptrs[4][e0:].data_ptr(), grp.ptrs[5][e0:].data_ptr(), grp.ptrs[7][e0:].data_ptr(),
                    hdn.data_ptr(), 0, n_r, 1,
                )
                if rc != 0:
                    raise RuntimeError(f"k31_exl3_prefill_situ_had128_c rc={rc}")

                # Down: L2-warm FP16 unpack -> BF16 grouped_mm
                rc = lib.k31_exl3_unpack_batch_c(
                    dev_idx, stream_u64, grp.ptrs[6][e0:].data_ptr(), ws.w_dn_f16.data_ptr(),
                    cnt, HIDDEN, INTER_RANK, grp.half_k, 0,
                )
                if rc != 0:
                    raise RuntimeError(f"k31_exl3_unpack_batch_c(d) rc={rc}")
                ws.w_dn_bf16[:cnt].copy_(ws.w_dn_f16[:cnt])
                ydn_bf16[r0:r1] = F.grouped_mm(hdn, ws.w_dn_bf16[:cnt].transpose(-2, -1), offs=offs, out_dtype=torch.bfloat16)

            # Build per-token inverse gather map for this bit group (0 atomics!)
            tok_order = torch.argsort(grp.tok_ids, stable=True)
            s_toks = grp.tok_ids[tok_order]
            u_toks, t_cnts = torch.unique_consecutive(s_toks, return_counts=True)
            tok_cnt = torch.zeros((T,), dtype=torch.int32, device=dev)
            tok_cnt[u_toks.to(torch.int64)] = t_cnts.to(torch.int32)
            t_starts = torch.cumsum(t_cnts, dim=0) - t_cnts
            t_grp = torch.repeat_interleave(torch.arange(u_toks.numel(), device=dev, dtype=torch.int64), t_cnts)
            t_pos = torch.arange(N_rows, device=dev, dtype=torch.int64) - t_starts[t_grp]
            tok_src = torch.zeros((T, TOPK), dtype=torch.int32, device=dev)
            keep = t_pos < TOPK
            tok_src[s_toks[keep].to(torch.int64), t_pos[keep]] = tok_order[keep].to(torch.int32)

            rc = lib.k31_exl3_prefill_out_det_gather_c(
                dev_idx, stream_u64, ydn_bf16.data_ptr(), grp.local_exp.data_ptr(), grp.row_w.data_ptr(),
                grp.ptrs[8].data_ptr(), tok_cnt.data_ptr(), tok_src.data_ptr(), out_bf16.data_ptr(),
                T, 0 if (first_write and not out_is_fp32) else (0 if out_is_fp32 else 1),
            )
            if rc != 0:
                raise RuntimeError(f"k31_exl3_prefill_out_det_gather_c rc={rc}")
            if out_is_fp32:
                if first_write:
                    output[:T].copy_(out_bf16)
                else:
                    output[:T].add_(out_bf16)
            first_write = False

    def prefill(
        self,
        li: int,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        output: torch.Tensor,
        *,
        add_to_out: bool = False,
    ) -> str:
        """Prefill (`T > 8`) on resident EXL3 experts: primary `x4c` cubins with clean `grouped_mm` fallback."""
        layer = self.layers[li]
        use_x4c = layer.has_only_k3_k4() and self._ensure_x4c_ready(hidden_states.device)
        if use_x4c:
            self._prefill_x4c(layer, hidden_states, topk_ids, topk_weights, output, add_to_out=add_to_out)
            return "x4c"
        self._prefill_grouped_mm(layer, hidden_states, topk_ids, topk_weights, output, add_to_out=add_to_out)
        return "grouped_mm"

    def forward_mock_cpu(
        self,
        li: int,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        resident_expert_fn: Callable[[int, int, torch.Tensor], torch.Tensor],
        cold_expert_fn: Callable[[int, torch.Tensor], torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """CPU-only mock execution verifying exact decode/prefill routing split & 0 cold-expert leak."""
        layer = self.layers[li]
        T = int(hidden_states.shape[0])
        mode = "decode" if T <= DECODE_MAX_TOKENS else "prefill"
        split = split_routing_by_k_map(topk_ids, topk_weights, layer.k_row)

        res_out = torch.zeros((T, hidden_states.shape[1]), dtype=torch.float32)
        cold_out = torch.zeros((T, hidden_states.shape[1]), dtype=torch.float32)
        res_experts_seen: set[int] = set()
        cold_experts_seen: set[int] = set()

        if mode == "decode":
            # Mirrors `k31_exl3_wide_layer_mixed4_c` skipping expert_hk == 0 in parallel with cpu_tier
            for t in range(T):
                for j in range(int(topk_ids.shape[1])):
                    e = int(topk_ids[t, j].item())
                    w = float(topk_weights[t, j].item())
                    if e < 0 or e >= layer.E or w == 0.0:
                        continue
                    k_code = int(layer.k_row_cpu[e])
                    if k_code > 0:
                        res_experts_seen.add(e)
                        res_out[t] += w * resident_expert_fn(e, k_code, hidden_states[t].float())
                    else:
                        cold_experts_seen.add(e)
                        cold_out[t] += w * cold_expert_fn(e, hidden_states[t].float())
        else:
            # Prefill resident path exercises EXACT production `build_x4c_prefill_slots`
            slots = build_x4c_prefill_slots(topk_ids, topk_weights, layer.ptab, layer.k_row)
            for s in range(slots.n_k3 + slots.n_k4):
                e = int(slots.slot_experts[s].item())
                k_code = 3 if s < slots.n_k3 else 4
                assert int(layer.k_row_cpu[e]) == k_code, f"Slot bitwidth leak: e={e} k_row={layer.k_row_cpu[e]} vs {k_code}"
                res_experts_seen.add(e)
                for r in range(X4C_SLOT_ROWS):
                    tok = int(slots.row_map[s, r].item())
                    if tok < 0:
                        continue
                    w = float(slots.row_w[s, r].item())
                    res_out[tok] += w * resident_expert_fn(e, k_code, hidden_states[tok].float())
            # Cold path mirrors `on_apply_end` scratch streaming strictly on cold_mask
            for t in range(T):
                for j in range(int(topk_ids.shape[1])):
                    if not bool(split["cold_mask"][t, j].item()):
                        continue
                    e = int(topk_ids[t, j].item())
                    w = float(topk_weights[t, j].item())
                    cold_experts_seen.add(e)
                    cold_out[t] += w * cold_expert_fn(e, hidden_states[t].float())

        leaked_cold = [e for e in res_experts_seen if int(layer.k_row_cpu[e]) == 0]
        leaked_res = [e for e in cold_experts_seen if int(layer.k_row_cpu[e]) > 0]
        assert not leaked_cold, f"Cold expert leaked into EXL3 path: {leaked_cold[:8]}"
        assert not leaked_res, f"Resident expert leaked into cold CPU path: {leaked_res[:8]}"
        return (res_out + cold_out), {
            "mode": mode,
            "res_pairs": int(split["resident_mask"].sum().item()),
            "cold_pairs": int(split["cold_mask"].sum().item()),
            "k3_pairs": int(split["k3_mask"].sum().item()),
            "k4_pairs": int(split["k4_mask"].sum().item()),
            "res_experts_seen": len(res_experts_seen),
            "cold_experts_seen": len(cold_experts_seen),
            "cold_leaks": len(leaked_cold),
            "res_leaks": len(leaked_res),
        }
