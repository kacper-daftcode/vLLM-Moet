#!/usr/bin/env python3
"""Production SM103a (NVIDIA B300, 268 GiB HBM3e/GPU) 100%-GPU-Resident EXL3 MoE Runtime
& Zero-Copy Arena Loader for Kimi-K3.1-Pro (TP=8, H=3584, I_rank=384, E=896, 92 MoE layers,
top_k=16, exact SiTU(4,25)).

Key B300 Upgrades over SM120 Hybrid Runtime:
  1. ZERO CPU Hybrid Offload (NO EWMA, NO DECODE_PCIE_SPLIT, NO AVX-512, NO PCIe Hypercube!):
     - On 8x B300 (268 GiB/GPU), ALL 896 experts/layer fit 100% in HBM3e!
     - `VLLM_MOET_K31_EXL3_MOE_ALL_RESIDENT=1` (default): loads BOTH `tier=="res"` AND
       `tier=="cold"` arenas from `layerXX.exl3` directly onto GPU (`896/896` experts/layer
       when packed with `--include-cold-store`, `~123.5 GiB/GPU`, saving `44.9 GiB/GPU` vs MXFP4!).
     - `layer.all_resident == True` activates the zero-miss fast path: vLLM allocates 0 bytes of
       MXFP4 MoE weights and dispatches directly into SM103a EXL3 kernels with 0 cold-mask overhead.
     - If a pack contains only `tier=="res"` (e.g. 573/896 experts without `--include-cold-store`),
       the remaining ~323 experts stay 100% GPU-resident in MXFP4 on B300 HBM3e (NEVER CPU-offloaded!).
  2. Decode (`T <= 8`, 100% FULL CUDA-Graph Safe):
     - Default `VLLM_MOET_K31_EXL3_MOE_FUSED3=1`: dispatches `libk31_exl3_moe_sm103.so::k31_exl3_wide_layer_k3k4_fused_c`
       (4 launches/layer standalone: Fusion 1 `build+stage_in` -> Fusion 2 `up_act` -> `down` -> `out_det_gather`;
       `REG<=64, STACK=0, LOCAL=0`, 4 CTAs/SM on 148-SM B300!).
     - Captured `T > 8` (for B300 `--max-cudagraph-capture-size > 8`): automatically chunks into
       8-token CUDA-graph-safe slices with ZERO host syncs!
  3. Eager Prefill (`T > 8`):
     - Primary: 4 CUBIT_VERIFY=1 + sm_103a stallfix + roundtrip-strict SM103a `x4c` SASS cubins
       (`uk3/uk4/dk3/dk4`, ELF `0x6006702`) via `libk31_exl3_x4c_bridge_sm103.so` (`dlopen("libcuda.so.1")`).
     - Fallback: L2-chunked (`B=8`) FP16 unpack + `F.grouped_mm` via `libk31_exl3_moe_sm103.so`.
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
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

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
DEFAULT_CUBIN_DIR = _THIS_DIR / "cubins_x4c_sm103"
DEFAULT_EXL3_MOE_SO = _THIS_DIR / "libk31_exl3_moe_sm103.so"
DEFAULT_X4C_BRIDGE_SO = _THIS_DIR / "libk31_exl3_x4c_bridge_sm103.so"

EXPECTED_X4C_CUBINS: dict[str, dict[str, Any]] = {
    "uk3_m16x4c_k3584_n384": {"entry": "exl3_wave_uk3cb2", "bits": 3, "dir": "up", "kdim": 3584, "ndim": 384, "groups": 3},
    "uk4_m16x4c_k3584_n384": {"entry": "exl3_wave_uk4cb2", "bits": 4, "dir": "up", "kdim": 3584, "ndim": 384, "groups": 3},
    "dk3_m16x4c_k384_n3584": {"entry": "exl3_wave_dk3cb2", "bits": 3, "dir": "dn", "kdim": 384, "ndim": 3584, "groups": 28},
    "dk4_m16x4c_k384_n3584": {"entry": "exl3_wave_dk4cb2", "bits": 4, "dir": "dn", "kdim": 384, "ndim": 3584, "groups": 28},
}


def align_up(n: int, a: int = ALIGN) -> int:
    return (n + a - 1) & ~(a - 1)


def half_k_to_k_map_code(hk: int) -> int:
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


def is_all_resident_mode() -> bool:
    return os.environ.get("VLLM_MOET_K31_EXL3_MOE_ALL_RESIDENT", "1") != "0"


def is_exl3_moe_fused3_enabled() -> bool:
    # Default ON ("1") on B300 (libk31_exl3_moe_sm103.so verified REG<=64 STACK=0 LOCAL=0!)
    return os.environ.get("VLLM_MOET_K31_EXL3_MOE_FUSED3", "1") != "0"


def verify_x4c_cubins(cubin_dir: Path | str = DEFAULT_CUBIN_DIR) -> dict[str, Any]:
    """Verify all 4 SM103a x4c cubins against `manifest.json` & `SHA256SUMS` (CPU-only safe)."""
    cdir = Path(cubin_dir)
    manifest_p = cdir / "manifest.json"
    sha_p = cdir / "SHA256SUMS"
    if not manifest_p.is_file():
        raise FileNotFoundError(f"Missing SM103a cubin manifest: {manifest_p}")
    if not sha_p.is_file():
        raise FileNotFoundError(f"Missing SM103a cubin SHA256SUMS: {sha_p}")

    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    if manifest.get("arch") != "sm_103a":
        raise ValueError(f"Expected sm_103a cubin manifest, got arch={manifest.get('arch')!r}")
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

    return {"arch": "sm_103a", "cubin_dir": str(cdir), "layout": manifest["layout"], "cubins": verified}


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
    """Load `libk31_exl3_moe_sm103.so` with strict ctypes C ABI signatures (CPU-safe dlopen)."""
    p = _resolve_so(
        "VLLM_MOET_K31_EXL3_MOE_SO",
        so_path,
        [_THIS_DIR / "libk31_exl3_moe_sm103.so", DEFAULT_EXL3_MOE_SO],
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

    lib.k31_exl3_fused_up_act_supported_c.argtypes = []
    lib.k31_exl3_fused_up_act_supported_c.restype = ctypes.c_int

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
    """Load `libk31_exl3_x4c_bridge_sm103.so` with strict ctypes C ABI signatures (CPU-safe dlopen)."""
    p = _resolve_so(
        "VLLM_MOET_K31_EXL3_X4C_SO",
        so_path,
        [_THIS_DIR / "libk31_exl3_x4c_bridge_sm103.so", DEFAULT_X4C_BRIDGE_SO],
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

    abi = (ctypes.c_int * 7)()
    rc = lib.k31_x4c_get_abi_info_c(abi)
    expected = (HIDDEN, INTER_RANK, X4C_SLOT_ROWS, INTER_RANK // 128, HIDDEN // 128, 512, 3)
    if rc != 0 or tuple(abi) != expected:
        raise RuntimeError(f"SM103a x4c bridge ABI mismatch: rc={rc}, got {tuple(abi)}, expected {expected}")
    return lib


# ============================================================================
# Part 1: 100% GPU-Resident 16B-Aligned `.exl3` Arena Loader
# ============================================================================
@dataclass
class K31Exl3LayerArenas:
    layer: int                         # 1-based MoE layer (1..92)
    rank: int                          # TP rank (0..7)
    plan: str                          # e.g. "m3d_573" or "m3a_605"
    E: int                             # 896
    ptab: torch.Tensor                 # [9, E] int64 on GPU
    expert_hk: torch.Tensor            # [E] uint8 on GPU (0=non-EXL3, 4=K2, 5=K2.5, 6=K3, 8=K4)
    k_row: torch.Tensor                # [E] uint8 on GPU (0=non-EXL3, 3=K3, 4=K4, ...)
    k_row_cpu: np.ndarray              # [E] uint8 host mirror
    resident_ids: list[int]
    cold_ids: list[int]                # empty when ALL 896 experts are loaded in EXL3!
    counts_by_hk: dict[int, int]       # {4: n2, 5: n25, 6: n3, 8: n4}
    anchors: tuple[int, int, int, int]
    arenas_device: list[torch.Tensor]
    device_bytes: int = 0
    load_sec: float = 0.0

    @property
    def all_resident(self) -> bool:
        return len(self.cold_ids) == 0 and len(self.resident_ids) == self.E

    def has_only_k3_k4(self) -> bool:
        return self.counts_by_hk.get(4, 0) == 0 and self.counts_by_hk.get(5, 0) == 0


class K31Exl3MoEArenaLoader:
    """Zero-copy mmap loader for per-rank `.exl3` packs loading ALL tiers (`res` + `cold`) onto B300 HBM3e."""

    _NP_DT: dict[str, Any] = {"int16": np.int16, "float16": np.float16}
    _CAP_PLAN_CACHE: dict[tuple[str, int, str, bool], dict[int, list[int]]] = {}

    @staticmethod
    def layer_path(pack_dir: Path | str, rank: int, model_layer: int) -> Path:
        return Path(pack_dir) / f"rank{int(rank)}" / f"layer{int(model_layer):02d}.exl3"

    @classmethod
    def inspect_header(cls, path: Path | str) -> tuple[dict[str, Any], int, int]:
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

    @classmethod
    def _get_cap_gib(cls) -> float:
        raw = os.environ.get("VLLM_MOET_K31_EXL3_MOE_MAX_GB", "").strip()
        if not raw:
            return 0.0
        val = float(raw)
        return val if val > 0.0 else 0.0

    @classmethod
    def _available_gpu_expert_ids(cls, hdr: dict[str, Any], include_cold: bool) -> list[int]:
        """Ordered expert IDs available in `.exl3` arenas for GPU loading (res first, then cold)."""
        tiers = ("res", "cold") if include_cold else ("res",)
        seen: set[int] = set()
        out: list[int] = []
        # Preserve K=4 hot first, then res K=3, then cold K=3
        for tier in tiers:
            for am in hdr.get("arenas", []):
                if am.get("tier") != tier:
                    continue
                if int(am["half_k"]) >= 8:
                    for e in am["expert_ids"]:
                        ei = int(e)
                        if ei not in seen:
                            seen.add(ei)
                            out.append(ei)
            for am in hdr.get("arenas", []):
                if am.get("tier") != tier:
                    continue
                if int(am["half_k"]) < 8:
                    for e in am["expert_ids"]:
                        ei = int(e)
                        if ei not in seen:
                            seen.add(ei)
                            out.append(ei)
        return out

    @classmethod
    def _compute_cap_residents(
        cls, pack_dir: Path, rank: int, cap_gib: float, include_cold: bool
    ) -> dict[int, list[int]]:
        key = (str(pack_dir.resolve()), int(rank), f"{cap_gib:.4f}", bool(include_cold))
        cached = cls._CAP_PLAN_CACHE.get(key)
        if cached is not None:
            return cached

        tiers = ("res", "cold") if include_cold else ("res",)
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
            k4_ids: list[int] = []
            k3_ids: list[int] = []
            k4_bpe = 0
            k3_bpe = 0
            for tier in tiers:
                for am in hdr["arenas"]:
                    if am["tier"] != tier:
                        continue
                    cnt = max(int(am["count"]), 1)
                    bpe = sum(int(am["tensors"][t]["nbytes"]) for t in TENSOR_NAMES) // cnt
                    if int(am["half_k"]) >= 8:
                        k4_ids.extend(int(e) for e in am["expert_ids"])
                        k4_bpe = bpe
                    else:
                        k3_ids.extend(int(e) for e in am["expert_ids"])
                        k3_bpe = bpe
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
    def inspect_layer_plan(
        cls, pack_dir: Path | str, rank: int, model_layer: int, include_cold: bool | None = None
    ) -> dict[str, Any]:
        """Return effective GPU resident_ids & missing_ids for B300 (CPU-only metadata read)."""
        inc = is_all_resident_mode() if include_cold is None else bool(include_cold)
        hdr, _, _ = cls.inspect_header(cls.layer_path(pack_dir, rank, model_layer))
        E = int(hdr["geometry"]["E"])
        cap_gib = cls._get_cap_gib()
        if cap_gib > 0.0:
            plan = cls._compute_cap_residents(Path(pack_dir), int(rank), cap_gib, inc)
            keep_list = plan.get(int(model_layer), cls._available_gpu_expert_ids(hdr, inc))
        else:
            keep_list = cls._available_gpu_expert_ids(hdr, inc)
        keep_set = set(keep_list)
        missing = [e for e in range(E) if e not in keep_set]
        return {
            "layer": int(hdr["layer"]),
            "rank": int(hdr["rank"]),
            "plan": str(hdr.get("plan", "unknown")),
            "E": E,
            "resident_ids": keep_list,
            "cold_ids": missing,
            "all_resident": len(missing) == 0 and len(keep_list) == E,
        }

    @classmethod
    def load_layer(
        cls,
        path: Path | str,
        device: str | torch.device = "cuda:0",
        include_cold_on_gpu: bool | None = None,
    ) -> K31Exl3LayerArenas:
        """Load one `.exl3` layer file onto B300 HBM3e (`res` + `cold` when `include_cold_on_gpu=True`)."""
        t0 = time.perf_counter()
        p = Path(path)
        hdr, data_base, _ = cls.inspect_header(p)
        dev = torch.device(device)
        E = int(hdr["geometry"]["E"])
        inc_cold = is_all_resident_mode() if include_cold_on_gpu is None else bool(include_cold_on_gpu)

        keep_set: set[int] | None = None
        cap_gib = cls._get_cap_gib()
        if cap_gib > 0.0 and p.parent.name.startswith("rank"):
            plan = cls._compute_cap_residents(p.parent.parent, int(hdr["rank"]), cap_gib, inc_cold)
            if int(hdr["layer"]) in plan:
                keep_set = set(plan[int(hdr["layer"])])

        allowed_tiers = ("res", "cold") if inc_cold else ("res",)

        ptab_cpu = torch.zeros((9, E), dtype=torch.int64)
        ehk_cpu = torch.zeros((E,), dtype=torch.uint8)
        k_row_np = np.zeros((E,), dtype=np.uint8)
        arenas_dev: list[torch.Tensor] = []
        dev_bytes = 0
        counts_by_hk: dict[int, int] = {4: 0, 5: 0, 6: 0, 8: 0}
        anchors_d: dict[int, int] = {4: -1, 5: -1, 6: -1, 8: -1}

        fd = os.open(str(p), os.O_RDONLY)
        mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
        try:
            for am in hdr["arenas"]:
                if am["tier"] not in allowed_tiers:
                    continue
                hk = int(am["half_k"])
                orig_eids = [int(e) for e in am["expert_ids"]]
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
                if anchors_d.get(hk, -1) < 0:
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
        finally:
            mm.close()
            os.close(fd)

        loaded_res = [int(e) for e in np.nonzero(k_row_np > 0)[0].tolist()]
        loaded_set = set(loaded_res)
        missing_cold = [e for e in range(E) if e not in loaded_set]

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
            resident_ids=loaded_res,
            cold_ids=missing_cold,
            counts_by_hk=counts_by_hk,
            anchors=anchors,
            arenas_device=arenas_dev,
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
        include_cold_on_gpu: bool | None = None,
        max_workers: int = 1,
    ) -> tuple[dict[int, K31Exl3LayerArenas], np.ndarray]:
        layer_list = list(range(1, NUM_MOE_LAYERS + 1)) if layers is None else [int(x) for x in layers]
        k_map = np.zeros((NUM_MOE_LAYERS, E_PER_LAYER), dtype=np.uint8)
        loaded: dict[int, K31Exl3LayerArenas] = {}

        def _one(ml: int) -> tuple[int, K31Exl3LayerArenas]:
            p = cls.layer_path(pack_dir, rank, ml)
            return ml - 1, cls.load_layer(p, device=device, include_cold_on_gpu=include_cold_on_gpu)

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
# Part 2: Prefill Slot Builders
# ============================================================================
@dataclass
class X4cPrefillSlots:
    row_map: torch.Tensor
    row_w: torch.Tensor
    up_tr: torch.Tensor
    up_suh: torch.Tensor
    up_svh: torch.Tensor
    dn_tr: torch.Tensor
    dn_suh: torch.Tensor
    dn_svh: torch.Tensor
    slot_experts: torch.Tensor
    n_k3: int
    n_k4: int


def build_x4c_prefill_slots(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    ptab: torch.Tensor,
    k_row: torch.Tensor,
) -> X4cPrefillSlots:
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
    uniq_e: torch.Tensor
    counts: torch.Tensor
    tok_ids: torch.Tensor
    local_exp: torch.Tensor
    row_w: torch.Tensor
    ptrs: list[torch.Tensor]


def build_grouped_mm_prefill_groups(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    ptab: torch.Tensor,
    expert_hk: torch.Tensor,
) -> list[GroupedMmBitGroup]:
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
# Part 3: Preallocated CUDA-Graph-Safe Workspaces
# ============================================================================
class _DecodeWorkspace:
    """Fixed-size decode workspace shared across all 92 layers (~48 MiB, 100% CUDA-graph safe)."""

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
        self.act_done = torch.zeros((max_slots * (INTER_RANK // 128),), dtype=torch.int32, device=device)


class _X4cPrefillWorkspace:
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
    def __init__(self, device: torch.device, chunk_experts: int = 8):
        self.device = device
        self.B = int(chunk_experts)
        self.w_up_f16 = torch.empty((self.B, INTER_RANK, HIDDEN), dtype=torch.float16, device=device)
        self.w_up_bf16 = torch.empty((self.B, INTER_RANK, HIDDEN), dtype=torch.bfloat16, device=device)
        self.w_dn_f16 = torch.empty((self.B, HIDDEN, INTER_RANK), dtype=torch.float16, device=device)
        self.w_dn_bf16 = torch.empty((self.B, HIDDEN, INTER_RANK), dtype=torch.bfloat16, device=device)


# ============================================================================
# Part 4: 100% GPU-Resident B300 Runtime (`K31Exl3MoERuntimeSM103`)
# ============================================================================
def compute_decode_slot_caps(layer: K31Exl3LayerArenas, T: int, topk: int = TOPK) -> tuple[int, int, int, int]:
    max_e = T * topk
    return (
        min(max_e, layer.counts_by_hk.get(4, 0)),
        min(max_e, layer.counts_by_hk.get(5, 0)),
        min(max_e, layer.counts_by_hk.get(6, 0)),
        min(max_e, layer.counts_by_hk.get(8, 0)),
    )


def compute_decode_unified_cap(layer: K31Exl3LayerArenas, T: int, topk: int = TOPK) -> int:
    return min(T * topk, layer.counts_by_hk.get(6, 0) + layer.counts_by_hk.get(8, 0))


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
    use_unified: bool = True,
    use_fused3: bool | None = None,
    fuse_up_act: bool | None = None,
) -> None:
    """CUDA-Graph-safe SM103a EXL3 MoE decode (`T <= 8`) with ZERO CPU-tier overhead."""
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
    if eff_fused3 and layer.has_only_k3_k4():
        n_cap = compute_decode_unified_cap(layer, T, topk)
        if n_cap > ws.max_slots:
            raise RuntimeError(f"Fused decode slot cap {n_cap} > ws.max_slots={ws.max_slots}")
        if n_cap == 0:
            if not add_to_out:
                output[:T].zero_()
            return
        eff_fuse_up_act = (
            bool(int(lib_moe.k31_exl3_fused_up_act_supported_c()) == 1)
            if fuse_up_act is None
            else bool(fuse_up_act)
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
            1 if eff_fuse_up_act else 0, 0,
        )
        if rc != 0:
            raise RuntimeError(f"k31_exl3_wide_layer_k3k4_fused_c failed rc={rc} (layer={layer.layer}, T={T})")
        return

    if use_unified and layer.has_only_k3_k4():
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
            raise RuntimeError(f"k31_exl3_wide_layer_k3k4_c failed rc={rc} (layer={layer.layer}, T={T})")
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
        raise RuntimeError(f"k31_exl3_wide_layer_mixed4_c failed rc={rc} (layer={layer.layer}, T={T})")


class K31Exl3MoERuntimeSM103:
    """100% GPU-Resident B300 (sm_103a) EXL3 MoE Runtime (Zero CPU Hybrid)."""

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
        include_cold_on_gpu: bool | None = None,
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
        self.include_cold_on_gpu = (
            is_all_resident_mode() if include_cold_on_gpu is None else bool(include_cold_on_gpu)
        )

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

    @property
    def all_layers_resident(self) -> bool:
        return bool(self.layers) and all(st.all_resident for st in self.layers.values())

    def summary(self) -> dict[str, Any]:
        plans = sorted({st.plan for st in self.layers.values()})
        n_res = int((self.k_map > 0).sum())
        n_k4 = int((self.k_map == 4).sum())
        n_k3 = int((self.k_map == 3).sum())
        n_missing = int(len(self.layers) * E_PER_LAYER - n_res) if self.layers else 0
        return {
            "arch": "sm_103a",
            "pack_dir": str(self.pack_dir),
            "layers_loaded": len(self.layers),
            "plans": plans,
            "all_resident": self.all_layers_resident,
            "resident_experts": n_res,
            "k4_experts": n_k4,
            "k3_experts": n_k3,
            "non_exl3_experts": n_missing,
            "device_gib": round(self.total_device_bytes / (1024 ** 3), 4),
            "prefill_backend": self.prefill_backend,
            "x4c_ready_devs": sorted(self._x4c_ready_devs),
            "x4c_fallback_reason": self._x4c_failed_reason,
            "fused3_enabled": is_exl3_moe_fused3_enabled(),
        }

    def load_layer(
        self,
        li: int,
        model_layer: int,
        rank: int = 0,
        device: str | torch.device = "cuda:0",
    ) -> K31Exl3LayerArenas:
        p = K31Exl3MoEArenaLoader.layer_path(self.pack_dir, rank, model_layer)
        st = K31Exl3MoEArenaLoader.load_layer(
            p, device=device, include_cold_on_gpu=self.include_cold_on_gpu
        )
        self.layers[int(li)] = st
        if 0 <= li < NUM_MOE_LAYERS:
            self.k_map[int(li)] = st.k_row_cpu
        return st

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
        if torch.cuda.is_current_stream_capturing():
            return False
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

    def decode(
        self,
        li: int,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        output: torch.Tensor,
        *,
        add_to_out: bool = False,
        use_unified: bool = True,
        use_fused3: bool | None = None,
        fuse_up_act: bool | None = None,
    ) -> None:
        layer = self.layers[li]
        ws = self.get_decode_workspace(hidden_states.device)
        k31_exl3_moe_decode(
            self._ensure_moe_lib(), layer, ws, hidden_states, topk_ids, topk_weights, output,
            fast_math=self.fast_math, add_to_out=add_to_out, use_unified=use_unified,
            use_fused3=use_fused3, fuse_up_act=fuse_up_act,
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

                rc = lib.k31_exl3_unpack_batch_c(
                    dev_idx, stream_u64, grp.ptrs[0][e0:].data_ptr(), ws.w_up_f16.data_ptr(),
                    cnt, INTER_RANK, HIDDEN, grp.half_k, 0,
                )
                if rc != 0:
                    raise RuntimeError(f"k31_exl3_unpack_batch_c(g) rc={rc}")
                ws.w_up_bf16[:cnt].copy_(ws.w_up_f16[:cnt])
                yg = F.grouped_mm(xh_g, ws.w_up_bf16[:cnt].transpose(-2, -1), offs=offs, out_dtype=torch.bfloat16)

                rc = lib.k31_exl3_unpack_batch_c(
                    dev_idx, stream_u64, grp.ptrs[1][e0:].data_ptr(), ws.w_up_f16.data_ptr(),
                    cnt, INTER_RANK, HIDDEN, grp.half_k, 0,
                )
                if rc != 0:
                    raise RuntimeError(f"k31_exl3_unpack_batch_c(u) rc={rc}")
                ws.w_up_bf16[:cnt].copy_(ws.w_up_f16[:cnt])
                yu = F.grouped_mm(xh_u, ws.w_up_bf16[:cnt].transpose(-2, -1), offs=offs, out_dtype=torch.bfloat16)

                hdn = torch.empty((n_r, INTER_RANK), dtype=torch.bfloat16, device=dev)
                rc = lib.k31_exl3_prefill_situ_had128_c(
                    dev_idx, stream_u64, yg.data_ptr(), yu.data_ptr(), exp_sub.data_ptr(),
                    grp.ptrs[4][e0:].data_ptr(), grp.ptrs[5][e0:].data_ptr(), grp.ptrs[7][e0:].data_ptr(),
                    hdn.data_ptr(), 0, n_r, 1,
                )
                if rc != 0:
                    raise RuntimeError(f"k31_exl3_prefill_situ_had128_c rc={rc}")

                rc = lib.k31_exl3_unpack_batch_c(
                    dev_idx, stream_u64, grp.ptrs[6][e0:].data_ptr(), ws.w_dn_f16.data_ptr(),
                    cnt, HIDDEN, INTER_RANK, grp.half_k, 0,
                )
                if rc != 0:
                    raise RuntimeError(f"k31_exl3_unpack_batch_c(d) rc={rc}")
                ws.w_dn_bf16[:cnt].copy_(ws.w_dn_f16[:cnt])
                ydn_bf16[r0:r1] = F.grouped_mm(hdn, ws.w_dn_bf16[:cnt].transpose(-2, -1), offs=offs, out_dtype=torch.bfloat16)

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
        layer = self.layers[li]
        use_x4c = layer.has_only_k3_k4() and self._ensure_x4c_ready(hidden_states.device)
        if use_x4c:
            self._prefill_x4c(layer, hidden_states, topk_ids, topk_weights, output, add_to_out=add_to_out)
            return "x4c"
        self._prefill_grouped_mm(layer, hidden_states, topk_ids, topk_weights, output, add_to_out=add_to_out)
        return "grouped_mm"

    def forward_b300(
        self,
        li: int,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        output: torch.Tensor | None = None,
        *,
        add_to_out: bool = False,
    ) -> torch.Tensor:
        """Unified B300 entrypoint (100% GPU-resident, CUDA-graph safe for ANY captured T!)."""
        x2d = hidden_states.reshape(-1, hidden_states.shape[-1])
        T = int(x2d.shape[0])
        if x2d.dtype != torch.bfloat16:
            x2d = x2d.to(torch.bfloat16)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        if topk_ids.dtype not in (torch.int32, torch.int64):
            topk_ids = topk_ids.to(torch.int32)
        if not topk_ids.is_contiguous():
            topk_ids = topk_ids.contiguous()
        if topk_weights.dtype not in (torch.float32, torch.float16):
            topk_weights = topk_weights.to(torch.float32)
        if not topk_weights.is_contiguous():
            topk_weights = topk_weights.contiguous()
        if output is None:
            output = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=x2d.device)
            add_to_out = False
        if T == 0:
            return output
        if T <= DECODE_MAX_TOKENS:
            self.decode(li, x2d, topk_ids, topk_weights, output, add_to_out=add_to_out)
            return output
        if torch.cuda.is_current_stream_capturing():
            # CUDA-graph-safe chunked decode for captured batch sizes T > 8 (0 host syncs!)
            for t0 in range(0, T, DECODE_MAX_TOKENS):
                t1 = min(T, t0 + DECODE_MAX_TOKENS)
                self.decode(
                    li, x2d[t0:t1], topk_ids[t0:t1], topk_weights[t0:t1], output[t0:t1],
                    add_to_out=add_to_out,
                )
            return output
        self.prefill(li, x2d, topk_ids, topk_weights, output, add_to_out=add_to_out)
        return output


# ============================================================================
# Part 5: vLLM Mxfp4MoEMethod 100% GPU-Resident B300 Singleton Bridge
# ============================================================================
_GLOBAL_RT: K31Exl3MoERuntimeSM103 | None = None
_LAYER_META: dict[int, dict[str, Any]] = {}


def is_exl3_moe_enabled() -> bool:
    return bool(os.environ.get("VLLM_MOET_K31_EXL3_MOE_DIR", "").strip())


def get_runtime() -> K31Exl3MoERuntimeSM103:
    global _GLOBAL_RT
    if _GLOBAL_RT is None:
        pack_dir = os.environ.get("VLLM_MOET_K31_EXL3_MOE_DIR", "").strip()
        if not pack_dir:
            raise RuntimeError("VLLM_MOET_K31_EXL3_MOE_DIR is not set")
        _GLOBAL_RT = K31Exl3MoERuntimeSM103(
            pack_dir,
            prefill_backend=os.environ.get("VLLM_MOET_K31_EXL3_PREFILL_BACKEND", "auto"),
            fast_math=os.environ.get("VLLM_MOET_K31_EXL3_FAST_MATH", "1") != "0",
            include_cold_on_gpu=is_all_resident_mode(),
        )
    return _GLOBAL_RT


def parse_model_layer_from_prefix(prefix: str) -> int | None:
    """Extract 1-based MoE layer index (1..92) from vLLM prefix e.g. `language_model.model.layers.17.block_sparse_moe.experts`."""
    parts = prefix.split(".")
    for i, tok in enumerate(parts):
        if tok == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
            layer_idx = int(parts[i + 1])
            if 1 <= layer_idx <= NUM_MOE_LAYERS:
                return layer_idx
    return None


def is_target_k31_moe_geometry(num_experts: int, hidden_size: int, intermediate_size_per_partition: int) -> bool:
    return (
        int(num_experts) == E_PER_LAYER
        and int(hidden_size) == HIDDEN
        and int(intermediate_size_per_partition) == INTER_RANK
    )


def inspect_layer_for_vllm(prefix: str, tp_rank: int) -> dict[str, Any] | None:
    if not is_exl3_moe_enabled():
        return None
    ml = parse_model_layer_from_prefix(prefix)
    if ml is None:
        return None
    pack_dir = os.environ.get("VLLM_MOET_K31_EXL3_MOE_DIR", "").strip()
    return K31Exl3MoEArenaLoader.inspect_layer_plan(pack_dir, tp_rank, ml)


def load_layer_for_vllm(prefix: str, tp_rank: int, device: torch.device) -> tuple[int, K31Exl3LayerArenas]:
    ml = parse_model_layer_from_prefix(prefix)
    if ml is None:
        raise ValueError(f"Could not parse MoE layer index from prefix {prefix!r}")
    li = ml - 1
    rt = get_runtime()
    st = rt.load_layer(li, ml, rank=tp_rank, device=device)
    rt.warmup(device, max_decode_tokens=DECODE_MAX_TOKENS)
    if tp_rank == 0 and (li == 0 or li == NUM_MOE_LAYERS - 1):
        print(
            f"[k31-exl3-moe-sm103] rank {tp_rank} layer {ml:02d}/92 loaded: "
            f"all_resident={st.all_resident} ({len(st.resident_ids)}/{st.E} EXL3, "
            f"K4={st.counts_by_hk.get(8,0)} K3={st.counts_by_hk.get(6,0)}, "
            f"total={rt.total_device_bytes/(1024**3):.2f} GiB/GPU)",
            flush=True,
        )
    return li, st
