# SPDX-License-Identifier: Apache-2.0
"""SM120 Zero-Plane 12+4 (BF16) and 24+8 (FP32) hardware-compressed module.

Reuses `tools/dsv41_sm120/moe_l2/vmm_compress_sm120.py` for fail-closed CUDA VMM
`CU_MEM_ALLOCATION_COMP_GENERIC = 1` allocation of the high-entropy-reduced plane
(`W_hi4` for BF16 12+4, byte-3 `hi8` for FP32 24+8) and writes every compressed plane
through GPU SM coalesced 128-bit stores so Blackwell's L2-ROP compressor assigns
Tier-0 Zero-Clear comptags.

Opt-in runtime switches (all default OFF `0`):
  VLLM_MOET_ZPLANE_LMHEAD=1   DeepSeek-V4.1 bit-exact BF16 lm_head at M <= 8
  VLLM_MOET_ZPLANE_BF16=1     Ripple-65B / generic BF16 linears & lm_head at M <= 8
  VLLM_MOET_ZPLANE_KV=1       BF16 KV-cache page writer/reader hook
"""
from __future__ import annotations

import ctypes
import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent

DEFAULT_MIN_ZERO_LINE_FRAC = 0.85
DEFAULT_MAX_M = 8
MAX_SUPPORTED_M = 8
REQUIRED_K_ALIGN = 512
KV_PAGE_ELEM_ALIGN = 256
BF16_LINE_ELEMS = 256  # 256 BF16 elements = 128 B of hi4 plane
FP32_LINE_ELEMS = 128  # 128 FP32 elements = 128 B of hi8 plane

_VMM_MOD: Any = None
_LIB: ctypes.CDLL | None = None
_LIB_PATH: Path | None = None
_CALIB_SCRATCH: dict[int, torch.Tensor] = {}


# -----------------------------------------------------------------------------
# Opt-in runtime switch & policy helpers (default OFF)
# -----------------------------------------------------------------------------

def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return default


def zplane_lmhead_enabled() -> bool:
    return _env_flag("VLLM_MOET_ZPLANE_LMHEAD", default=False)


def zplane_bf16_enabled() -> bool:
    return _env_flag("VLLM_MOET_ZPLANE_BF16", default=False)


def zplane_kv_enabled() -> bool:
    return _env_flag("VLLM_MOET_ZPLANE_KV", default=False)


def zplane_min_zero_line_frac() -> float:
    raw = os.environ.get("VLLM_MOET_ZPLANE_MIN_ZERO_LINE_FRAC", "").strip()
    if not raw:
        return DEFAULT_MIN_ZERO_LINE_FRAC
    val = float(raw)
    if val > 1.0:
        val /= 100.0
    return max(0.0, min(1.0, val))


def zplane_max_m() -> int:
    raw = os.environ.get("VLLM_MOET_ZPLANE_MAX_M", "").strip()
    if not raw:
        return DEFAULT_MAX_M
    return max(1, min(MAX_SUPPORTED_M, int(raw)))


def zplane_keep_raw() -> bool:
    return _env_flag("VLLM_MOET_ZPLANE_KEEP_RAW", default=True)


def zplane_min_bytes() -> int:
    raw = os.environ.get("VLLM_MOET_ZPLANE_MIN_BYTES", "").strip()
    return int(raw) if raw else 1024 * 1024


def zplane_site_allowed(prefix: str, sites_spec: str | None = None) -> bool:
    """Match a layer prefix against `VLLM_MOET_ZPLANE_BF16_SITES` (default `all`)."""
    spec = (
        os.environ.get("VLLM_MOET_ZPLANE_BF16_SITES", "all")
        if sites_spec is None
        else sites_spec
    ).strip()
    if not spec or spec.lower() in ("all", "*"):
        return True
    if spec.lower() in ("none", "0"):
        return False
    tokens = [tok.strip().lower() for tok in spec.split(",") if tok.strip()]
    low = (prefix or "").lower()
    return any(tok in low for tok in tokens)


def is_sm120_device(device: torch.device | int | None = None) -> bool:
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability(device)[0] == 12


# -----------------------------------------------------------------------------
# VMM COMP_GENERIC=1 allocator reuse (tools/dsv41_sm120/moe_l2/vmm_compress_sm120.py)
# -----------------------------------------------------------------------------

def load_vmm_module():
    """Import `vmm_compress_sm120` from the shared `dsv41_sm120/moe_l2` directory."""
    global _VMM_MOD
    if _VMM_MOD is not None:
        return _VMM_MOD

    candidates = [
        os.environ.get("VLLM_MOET_MOE_L2_DIR", ""),
        str(_HERE.parent / "dsv41_sm120" / "moe_l2"),
        "/opt/vllm-moet/dsv41_sm120/moe_l2",
    ]
    for d in candidates:
        if not d:
            continue
        mod_path = Path(d) / "vmm_compress_sm120.py"
        if mod_path.is_file():
            spec = importlib.util.spec_from_file_location("vmm_compress_sm120", str(mod_path))
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                sys.modules.setdefault("vmm_compress_sm120", mod)
                spec.loader.exec_module(mod)
                _VMM_MOD = mod
                return _VMM_MOD
    raise FileNotFoundError(
        "sm120_zplane: could not locate vmm_compress_sm120.py in "
        f"{[c for c in candidates if c]}"
    )


def alloc_compressed_plane(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device | int,
    *,
    compress: bool = True,
    require_grant: bool = True,
) -> tuple[torch.Tensor, bool]:
    """Allocate a CUDA tensor in SM120 VMM (`COMP_GENERIC=1` when `compress=True`), fail-closed."""
    dev_obj = torch.device(device)
    dev_idx = dev_obj.index if dev_obj.index is not None else torch.cuda.current_device()
    if not compress:
        return torch.empty(shape, dtype=dtype, device=dev_obj), False

    vmm = load_vmm_module()
    caps = vmm.query_compression_support(dev_idx)
    if caps.get("generic_compression_supported") != 1:
        if require_grant:
            raise RuntimeError(
                f"sm120_zplane: device {dev_idx} does not report generic_compression_supported=1 ({caps})"
            )
        return torch.empty(shape, dtype=dtype, device=dev_obj), False

    t = vmm.alloc_compressible_tensor(shape, dtype, dev_obj, compress=True)
    info = vmm.verify_tensor_compressed(t)
    granted = bool(info.get("found")) and info.get("granted_comp") == vmm.CU_MEM_ALLOCATION_COMP_GENERIC
    if require_grant and not granted:
        raise RuntimeError(
            f"sm120_zplane: fail-closed VMM grant check failed on device {dev_idx}: {info}"
        )
    return t, granted


# -----------------------------------------------------------------------------
# Shared library build & ctypes bindings (libzplane_bf16_sm120.so)
# -----------------------------------------------------------------------------

def _find_nvcc() -> str:
    for cand in (
        os.environ.get("VLLM_MOET_ZPLANE_NVCC", "").strip(),
        os.path.join(os.environ.get("CUDA_HOME", ""), "bin", "nvcc") if os.environ.get("CUDA_HOME") else "",
        "/usr/local/cuda/bin/nvcc",
        shutil.which("nvcc") or "",
    ):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError(
        "sm120_zplane: nvcc not found; set VLLM_MOET_ZPLANE_SO to a prebuilt "
        "libzplane_bf16_sm120.so or VLLM_MOET_ZPLANE_NVCC / CUDA_HOME"
    )


def ensure_zplane_so() -> Path:
    """Locate or build `libzplane_bf16_sm120.so` into a temporary build cache."""
    global _LIB_PATH
    if _LIB_PATH is not None and _LIB_PATH.exists():
        return _LIB_PATH

    env_so = os.environ.get("VLLM_MOET_ZPLANE_SO", "").strip()
    if env_so and Path(env_so).is_file():
        _LIB_PATH = Path(env_so)
        return _LIB_PATH

    src = _HERE / "zplane_bf16_sm120.cu"
    prebuilt = _HERE / "libzplane_bf16_sm120.so"
    if prebuilt.is_file() and (not src.exists() or prebuilt.stat().st_mtime >= src.stat().st_mtime):
        _LIB_PATH = prebuilt
        return _LIB_PATH

    if not src.is_file():
        raise FileNotFoundError(f"sm120_zplane: missing CUDA source {src}")

    arch = os.environ.get("VLLM_MOET_ZPLANE_ARCH", "sm_120")
    src_hash = hashlib.sha256(src.read_bytes() + arch.encode()).hexdigest()[:12]
    cache_dir = Path(
        os.environ.get("VLLM_MOET_ZPLANE_CACHE", Path(tempfile.gettempdir()) / "vllm_moet_zplane")
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    so_path = cache_dir / f"libzplane_bf16_sm120_{arch}_{src_hash}.so"
    if not so_path.is_file():
        nvcc = _find_nvcc()
        tmp_so = cache_dir / f".tmp_{os.getpid()}_{src_hash}.so"
        cmd = [
            nvcc,
            "-O3",
            "-std=c++17",
            f"-arch={arch}",
            "-shared",
            "-Xcompiler",
            "-fPIC",
            str(src),
            "-o",
            str(tmp_so),
        ]
        subprocess.run(cmd, check=True)
        os.replace(tmp_so, so_path)

    _LIB_PATH = so_path
    return so_path


def _load_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB

    lib = ctypes.CDLL(str(ensure_zplane_so()))
    u64 = ctypes.c_uint64
    u32 = ctypes.c_uint32
    sz = ctypes.c_size_t
    i32 = ctypes.c_int

    lib.zplane_flush_l2.argtypes = [u64, sz, u64, u64]
    lib.zplane_flush_l2.restype = i32

    lib.zplane_calibrate_bf16.argtypes = [
        u64, sz, i32, u64, u64,
        ctypes.POINTER(u32), ctypes.POINTER(u32),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(u64),
    ]
    lib.zplane_calibrate_bf16.restype = i32

    lib.zplane_pack_bf16.argtypes = [u64, u64, u64, u64, sz, u32, u32, u64]
    lib.zplane_pack_bf16.restype = i32

    lib.zplane_unpack_bf16.argtypes = [u64, u64, u64, u64, sz, u32, u32, u64]
    lib.zplane_unpack_bf16.restype = i32

    lib.zplane_gemm_bf16.argtypes = [u64, u64, u64, u64, u64, u64, i32, i32, i32, u32, u32, i32, u64]
    lib.zplane_gemm_bf16.restype = i32

    lib.zplane_gemm_raw_bf16.argtypes = [u64, u64, u64, u64, i32, i32, i32, i32, u64]
    lib.zplane_gemm_raw_bf16.restype = i32

    lib.zplane_kv_write_pages.argtypes = [u64, u64, u64, u64, u64, i32, sz, i32, u32, u32, u64]
    lib.zplane_kv_write_pages.restype = i32

    lib.zplane_kv_read_pages.argtypes = [u64, u64, u64, u64, u64, i32, sz, i32, u32, u32, u64]
    lib.zplane_kv_read_pages.restype = i32

    lib.zplane_kv_read_raw_hash.argtypes = [u64, sz, u64, u64]
    lib.zplane_kv_read_raw_hash.restype = i32

    lib.zplane_kv_read_hash.argtypes = [u64, u64, u64, sz, u32, u32, u64, u64]
    lib.zplane_kv_read_hash.restype = i32

    lib.zplane_fp32_calibrate.argtypes = [
        u64, sz, i32, u64, u64,
        ctypes.POINTER(u32),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(u64),
    ]
    lib.zplane_fp32_calibrate.restype = i32

    lib.zplane_fp32_pack.argtypes = [u64, u64, u64, u64, sz, u32, u64]
    lib.zplane_fp32_pack.restype = i32

    lib.zplane_fp32_unpack.argtypes = [u64, u64, u64, u64, sz, u32, u64]
    lib.zplane_fp32_unpack.restype = i32

    lib.zplane_fp32_read_raw_hash.argtypes = [u64, sz, u64, u64]
    lib.zplane_fp32_read_raw_hash.restype = i32

    lib.zplane_fp32_read_hash.argtypes = [u64, u64, u64, sz, u32, u64, u64]
    lib.zplane_fp32_read_hash.restype = i32

    _LIB = lib
    return _LIB


def _chk_cuda(rc: int, what: str) -> None:
    if rc != 0:
        raise RuntimeError(f"sm120_zplane: {what} failed with cudaError={rc}")


def _stream_u64(device: torch.device) -> int:
    return int(torch.cuda.current_stream(device).cuda_stream)


def _calib_scratch(device: torch.device) -> torch.Tensor:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    buf = _CALIB_SCRATCH.get(dev_idx)
    if buf is None:
        buf = torch.zeros(512, dtype=torch.int64, device=device)
        _CALIB_SCRATCH[dev_idx] = buf
    return buf


def flush_l2(buf: torch.Tensor, sink: torch.Tensor) -> None:
    """Launch an un-DCE'd L2-evicting sweep over `buf` for cold-L2 benchmarks."""
    lib = _load_lib()
    rc = lib.zplane_flush_l2(
        int(buf.data_ptr()),
        int(buf.nbytes),
        int(sink.data_ptr()),
        _stream_u64(buf.device),
    )
    _chk_cuda(rc, "zplane_flush_l2")


# -----------------------------------------------------------------------------
# Fast < 5 ms auto-bias calibrators (BF16 12+4 & FP32 24+8) with RAW fallback
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class BF16CalibResult:
    bias: int
    mode: int
    elem_zero_frac: float
    line_zero_frac: float
    sampled_lines: int
    elapsed_ms: float
    should_use_zplane: bool
    reason: str


@dataclass(frozen=True)
class FP32CalibResult:
    mode_b3: int
    elem_zero_frac: float
    line_zero_frac: float
    sampled_lines: int
    elapsed_ms: float
    should_use_zplane: bool
    reason: str


def _calibrate_bf16_cpu(
    weight: torch.Tensor,
    min_zero_line_frac: float,
    max_sample_lines: int,
) -> BF16CalibResult:
    t0 = time.perf_counter()
    flat = weight.contiguous().view(torch.uint16).reshape(-1)
    total_lines = flat.numel() // BF16_LINE_ELEMS
    if total_lines == 0:
        return BF16CalibResult(
            bias=4,
            mode=7,
            elem_zero_frac=0.0,
            line_zero_frac=0.0,
            sampled_lines=0,
            elapsed_ms=(time.perf_counter() - t0) * 1e3,
            should_use_zplane=False,
            reason="tensor_too_small",
        )
    sample_lines = min(total_lines, max_sample_lines) if max_sample_lines > 0 else total_lines
    line_idx = (torch.arange(sample_lines, dtype=torch.int64) * total_lines) // sample_lines
    lines = flat[: total_lines * BF16_LINE_ELEMS].view(total_lines, BF16_LINE_ELEMS)[line_idx]
    mag = (lines.to(torch.int32) & 0x7FFF)  # [S, 256]
    mag_sub = mag[:, ::4]  # [S, 64] fast histogram subsample

    best_b, best_m, best_zl, best_ze = 4, 7, -1, -1
    for b in range(16):
        bsh = b << 7
        hi_sub = ((mag_sub + bsh) & 0x7FFF) >> 11
        hist = torch.bincount(hi_sub.reshape(-1), minlength=16)
        bm = int(torch.argmax(hist[1:]).item()) + 1
        hi_full = ((mag + bsh) & 0x7FFF) >> 11
        eq = hi_full == bm
        zl = int(eq.all(dim=1).sum().item())
        ze = int(eq.sum().item())
        if zl > best_zl or (zl == best_zl and ze > best_ze):
            best_b, best_m, best_zl, best_ze = b, bm, zl, ze

    line_frac = best_zl / float(sample_lines)
    elem_frac = best_ze / float(sample_lines * BF16_LINE_ELEMS)
    ok = line_frac >= min_zero_line_frac
    return BF16CalibResult(
        bias=best_b,
        mode=best_m,
        elem_zero_frac=elem_frac,
        line_zero_frac=line_frac,
        sampled_lines=sample_lines,
        elapsed_ms=(time.perf_counter() - t0) * 1e3,
        should_use_zplane=ok,
        reason="ok" if ok else f"line_zero_frac={line_frac:.4f}<{min_zero_line_frac:.4f}",
    )


def calibrate_bf16(
    weight: torch.Tensor,
    *,
    min_zero_line_frac: float | None = None,
    max_sample_lines: int = 16384,
    force_cpu: bool = False,
) -> BF16CalibResult:
    """Find optimal `(bias in 0..15, mode in 1..15)` maximizing 128 B all-zero `hi4` lines.

    Runs on GPU SM in < 1 ms for CUDA tensors (or vectorized on CPU when `weight` is on CPU).
    Falls back cleanly to RAW BF16 when `line_zero_frac < min_zero_line_frac` (default 0.85).
    """
    if weight.dtype != torch.bfloat16:
        raise TypeError(f"calibrate_bf16 expects bfloat16 tensor, got {weight.dtype}")
    thresh = zplane_min_zero_line_frac() if min_zero_line_frac is None else float(min_zero_line_frac)
    if force_cpu or not weight.is_cuda:
        cpu_sample = min(max_sample_lines, 4096) if max_sample_lines > 0 else 4096
        return _calibrate_bf16_cpu(weight.detach().cpu(), thresh, cpu_sample)

    t0 = time.perf_counter()
    w_c = weight.contiguous()
    lib = _load_lib()
    out_bias = ctypes.c_uint32(4)
    out_mode = ctypes.c_uint32(7)
    out_ef = ctypes.c_double(0.0)
    out_lf = ctypes.c_double(0.0)
    out_sl = ctypes.c_uint64(0)
    scratch = _calib_scratch(w_c.device)
    rc = lib.zplane_calibrate_bf16(
        int(w_c.data_ptr()),
        int(w_c.numel()),
        int(max_sample_lines),
        int(scratch.data_ptr()),
        _stream_u64(w_c.device),
        ctypes.byref(out_bias),
        ctypes.byref(out_mode),
        ctypes.byref(out_ef),
        ctypes.byref(out_lf),
        ctypes.byref(out_sl),
    )
    _chk_cuda(rc, "zplane_calibrate_bf16")
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    lf = float(out_lf.value)
    ef = float(out_ef.value)
    sl = int(out_sl.value)
    ok = (sl > 0) and (lf >= thresh)
    return BF16CalibResult(
        bias=int(out_bias.value),
        mode=int(out_mode.value),
        elem_zero_frac=ef,
        line_zero_frac=lf,
        sampled_lines=sl,
        elapsed_ms=elapsed_ms,
        should_use_zplane=ok,
        reason="ok" if ok else f"line_zero_frac={lf:.4f}<{thresh:.4f}",
    )


def _calibrate_fp32_cpu(
    tensor: torch.Tensor,
    min_zero_line_frac: float,
    max_sample_lines: int,
) -> FP32CalibResult:
    t0 = time.perf_counter()
    flat = tensor.contiguous().view(torch.int32).reshape(-1)
    total_lines = flat.numel() // FP32_LINE_ELEMS
    if total_lines == 0:
        return FP32CalibResult(
            mode_b3=0,
            elem_zero_frac=0.0,
            line_zero_frac=0.0,
            sampled_lines=0,
            elapsed_ms=(time.perf_counter() - t0) * 1e3,
            should_use_zplane=False,
            reason="tensor_too_small",
        )
    sample_lines = min(total_lines, max_sample_lines) if max_sample_lines > 0 else total_lines
    line_idx = (torch.arange(sample_lines, dtype=torch.int64) * total_lines) // sample_lines
    lines = flat[: total_lines * FP32_LINE_ELEMS].view(total_lines, FP32_LINE_ELEMS)[line_idx]
    b3 = ((lines >> 24) & 0xFF).to(torch.int32)
    hist = torch.bincount(b3[:, ::4].reshape(-1), minlength=256)
    mode_b3 = int(torch.argmax(hist).item())
    eq = b3 == mode_b3
    lf = float(eq.all(dim=1).sum().item()) / float(sample_lines)
    ef = float(eq.sum().item()) / float(sample_lines * FP32_LINE_ELEMS)
    ok = lf >= min_zero_line_frac
    return FP32CalibResult(
        mode_b3=mode_b3,
        elem_zero_frac=ef,
        line_zero_frac=lf,
        sampled_lines=sample_lines,
        elapsed_ms=(time.perf_counter() - t0) * 1e3,
        should_use_zplane=ok,
        reason="ok" if ok else f"line_zero_frac={lf:.4f}<{min_zero_line_frac:.4f}",
    )


def calibrate_fp32(
    tensor: torch.Tensor,
    *,
    min_zero_line_frac: float | None = None,
    max_sample_lines: int = 16384,
    force_cpu: bool = False,
) -> FP32CalibResult:
    """Find dominant top byte `mode_b3` for FP32 24+8 Zero-Plane compression."""
    if tensor.dtype != torch.float32:
        raise TypeError(f"calibrate_fp32 expects float32 tensor, got {tensor.dtype}")
    thresh = zplane_min_zero_line_frac() if min_zero_line_frac is None else float(min_zero_line_frac)
    if force_cpu or not tensor.is_cuda:
        cpu_sample = min(max_sample_lines, 4096) if max_sample_lines > 0 else 4096
        return _calibrate_fp32_cpu(tensor.detach().cpu(), thresh, cpu_sample)

    t0 = time.perf_counter()
    t_c = tensor.contiguous()
    lib = _load_lib()
    out_mode = ctypes.c_uint32(0)
    out_ef = ctypes.c_double(0.0)
    out_lf = ctypes.c_double(0.0)
    out_sl = ctypes.c_uint64(0)
    scratch = _calib_scratch(t_c.device)
    rc = lib.zplane_fp32_calibrate(
        int(t_c.data_ptr()),
        int(t_c.numel()),
        int(max_sample_lines),
        int(scratch.data_ptr()),
        _stream_u64(t_c.device),
        ctypes.byref(out_mode),
        ctypes.byref(out_ef),
        ctypes.byref(out_lf),
        ctypes.byref(out_sl),
    )
    _chk_cuda(rc, "zplane_fp32_calibrate")
    lf = float(out_lf.value)
    ef = float(out_ef.value)
    sl = int(out_sl.value)
    ok = (sl > 0) and (lf >= thresh)
    return FP32CalibResult(
        mode_b3=int(out_mode.value),
        elem_zero_frac=ef,
        line_zero_frac=lf,
        sampled_lines=sl,
        elapsed_ms=(time.perf_counter() - t0) * 1e3,
        should_use_zplane=ok,
        reason="ok" if ok else f"line_zero_frac={lf:.4f}<{thresh:.4f}",
    )


# -----------------------------------------------------------------------------
# Bit-exact BF16 Zero-Plane 12+4 Weight & GEMV/Small-Batch GEMM (M = 1..8)
# -----------------------------------------------------------------------------

def raw_gemm_bf16(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Reference RAW BF16 LDG.256 GEMV/GEMM with identical FP32 accumulation order to Zero-Plane."""
    assert x.is_cuda and w.is_cuda and x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16
    assert w.dim() == 2
    n, k = w.shape
    x_2d = x.reshape(-1, k).contiguous()
    m = x_2d.shape[0]
    assert 1 <= m <= MAX_SUPPORTED_M and k % REQUIRED_K_ALIGN == 0
    w_c = w.contiguous()
    b_c = bias.contiguous() if bias is not None else None
    if b_c is not None:
        assert b_c.dtype == torch.bfloat16 and b_c.numel() == n
    target_dtype = torch.bfloat16 if out_dtype is None else out_dtype
    assert target_dtype in (torch.bfloat16, torch.float32)
    y = torch.empty((m, n), dtype=target_dtype, device=x.device)
    lib = _load_lib()
    rc = lib.zplane_gemm_raw_bf16(
        int(w_c.data_ptr()),
        int(x_2d.data_ptr()),
        int(b_c.data_ptr()) if b_c is not None else 0,
        int(y.data_ptr()),
        int(m),
        int(n),
        int(k),
        1 if target_dtype == torch.bfloat16 else 0,
        _stream_u64(x.device),
    )
    _chk_cuda(rc, "zplane_gemm_raw_bf16")
    return y.reshape(*x.shape[:-1], n)


class ZPlaneBF16Weight:
    """Bit-exact SM120 Zero-Plane 12+4 packed BF16 weight matrix `[N, K]`.

    Dispatches `M in 1..max_m` (default 8) to the Zero-Plane 12+4 kernel and automatically
    hands off `M > max_m` to standard BF16/cuBLAS. If calibration falls below
    `min_zero_line_frac` (default 85%) or `K % 512 != 0`, stays in RAW BF16 fallback mode.
    """

    def __init__(
        self,
        *,
        shape: tuple[int, int],
        device: torch.device,
        calib: BF16CalibResult,
        active: bool,
        w_lo8: torch.Tensor | None = None,
        w_mid4: torch.Tensor | None = None,
        w_hi4: torch.Tensor | None = None,
        hi4_compressed: bool = False,
        raw_weight: torch.Tensor | None = None,
        fallback_reason: str = "",
    ) -> None:
        self.shape = shape
        self.n, self.k = shape
        self.device = device
        self.calib = calib
        self.active = active
        self.w_lo8 = w_lo8
        self.w_mid4 = w_mid4
        self.w_hi4 = w_hi4
        self.hi4_compressed = hi4_compressed
        self.raw_weight = raw_weight
        self.fallback_reason = fallback_reason

    @classmethod
    def from_tensor(
        cls,
        weight: torch.Tensor,
        *,
        min_zero_line_frac: float | None = None,
        keep_raw: bool | None = None,
        compress: bool = True,
        require_grant: bool = True,
        force_pack: bool = False,
        max_sample_lines: int = 16384,
    ) -> ZPlaneBF16Weight:
        if weight.dim() != 2 or weight.dtype != torch.bfloat16:
            raise ValueError(f"Expected 2-D BF16 weight, got shape={tuple(weight.shape)} dtype={weight.dtype}")
        n, k = weight.shape
        keep = zplane_keep_raw() if keep_raw is None else bool(keep_raw)
        w_c = weight.contiguous()

        if not w_c.is_cuda:
            calib = calibrate_bf16(w_c, min_zero_line_frac=min_zero_line_frac, max_sample_lines=max_sample_lines)
            return cls(
                shape=(n, k),
                device=w_c.device,
                calib=calib,
                active=False,
                raw_weight=w_c,
                fallback_reason="non_cuda_tensor",
            )

        if k % REQUIRED_K_ALIGN != 0:
            calib = calibrate_bf16(w_c, min_zero_line_frac=min_zero_line_frac, max_sample_lines=max_sample_lines)
            return cls(
                shape=(n, k),
                device=w_c.device,
                calib=calib,
                active=False,
                raw_weight=w_c,
                fallback_reason=f"K={k} not divisible by {REQUIRED_K_ALIGN}",
            )

        calib = calibrate_bf16(w_c, min_zero_line_frac=min_zero_line_frac, max_sample_lines=max_sample_lines)
        if not calib.should_use_zplane and not force_pack:
            return cls(
                shape=(n, k),
                device=w_c.device,
                calib=calib,
                active=False,
                raw_weight=w_c,
                fallback_reason=calib.reason,
            )

        w_lo8 = torch.empty((n, k), dtype=torch.uint8, device=w_c.device)
        w_mid4 = torch.empty((n, k // 2), dtype=torch.uint8, device=w_c.device)
        w_hi4, granted = alloc_compressed_plane(
            (n, k // 2),
            torch.uint8,
            w_c.device,
            compress=compress,
            require_grant=require_grant,
        )

        # Write all 3 planes through GPU SM coalesced 128-bit stores so L2-ROP compresses w_hi4.
        lib = _load_lib()
        rc = lib.zplane_pack_bf16(
            int(w_c.data_ptr()),
            int(w_lo8.data_ptr()),
            int(w_mid4.data_ptr()),
            int(w_hi4.data_ptr()),
            int(w_c.numel()),
            int(calib.bias),
            int(calib.mode),
            _stream_u64(w_c.device),
        )
        _chk_cuda(rc, "zplane_pack_bf16")

        return cls(
            shape=(n, k),
            device=w_c.device,
            calib=calib,
            active=True,
            w_lo8=w_lo8,
            w_mid4=w_mid4,
            w_hi4=w_hi4,
            hi4_compressed=granted,
            raw_weight=w_c if keep else None,
            fallback_reason="",
        )

    @property
    def logical_plane_bytes(self) -> int:
        if not self.active:
            return self.n * self.k * 2
        assert self.w_lo8 is not None and self.w_mid4 is not None and self.w_hi4 is not None
        return self.w_lo8.nbytes + self.w_mid4.nbytes + self.w_hi4.nbytes

    def unpack_bf16(self, out: torch.Tensor | None = None) -> torch.Tensor:
        """Reconstruct the exact `[N, K]` BF16 tensor bit-for-bit."""
        if not self.active:
            assert self.raw_weight is not None
            if out is None:
                return self.raw_weight.clone()
            out.copy_(self.raw_weight)
            return out
        assert self.w_lo8 is not None and self.w_mid4 is not None and self.w_hi4 is not None
        dst = torch.empty((self.n, self.k), dtype=torch.bfloat16, device=self.device) if out is None else out
        lib = _load_lib()
        rc = lib.zplane_unpack_bf16(
            int(self.w_lo8.data_ptr()),
            int(self.w_mid4.data_ptr()),
            int(self.w_hi4.data_ptr()),
            int(dst.data_ptr()),
            int(self.n * self.k),
            int(self.calib.bias),
            int(self.calib.mode),
            _stream_u64(self.device),
        )
        _chk_cuda(rc, "zplane_unpack_bf16")
        return dst

    def _cublas_linear(
        self,
        x_2d: torch.Tensor,
        bias: torch.Tensor | None,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        w = self.raw_weight if self.raw_weight is not None else self.unpack_bf16()
        if out_dtype == torch.float32:
            y = torch.mm(x_2d, w.t(), out_dtype=torch.float32)
            if bias is not None:
                y = y + bias.to(torch.float32)
            return y
        return F.linear(x_2d, w, bias)

    def linear(
        self,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        out_dtype: torch.dtype | None = None,
        max_m: int | None = None,
    ) -> torch.Tensor:
        """Compute `x @ W^T (+ bias)`. Uses Zero-Plane for `1 <= M <= max_m`, cuBLAS for `M > max_m`."""
        target_dtype = x.dtype if out_dtype is None else out_dtype
        x_2d = x.reshape(-1, self.k)
        m = x_2d.shape[0]
        m_cap = zplane_max_m() if max_m is None else min(int(max_m), MAX_SUPPORTED_M)

        if (
            not self.active
            or m < 1
            or m > m_cap
            or not x_2d.is_cuda
            or x_2d.dtype != torch.bfloat16
            or target_dtype not in (torch.bfloat16, torch.float32)
            or (bias is not None and (not bias.is_cuda or bias.dtype != torch.bfloat16))
        ):
            y = self._cublas_linear(x_2d, bias, target_dtype)
            return y.reshape(*x.shape[:-1], self.n)

        x_c = x_2d.contiguous()
        b_c = bias.contiguous() if bias is not None else None
        y = torch.empty((m, self.n), dtype=target_dtype, device=self.device)
        assert self.w_lo8 is not None and self.w_mid4 is not None and self.w_hi4 is not None
        lib = _load_lib()
        rc = lib.zplane_gemm_bf16(
            int(self.w_lo8.data_ptr()),
            int(self.w_mid4.data_ptr()),
            int(self.w_hi4.data_ptr()),
            int(x_c.data_ptr()),
            int(b_c.data_ptr()) if b_c is not None else 0,
            int(y.data_ptr()),
            int(m),
            int(self.n),
            int(self.k),
            int(self.calib.bias),
            int(self.calib.mode),
            1 if target_dtype == torch.bfloat16 else 0,
            _stream_u64(self.device),
        )
        _chk_cuda(rc, "zplane_gemm_bf16")
        return y.reshape(*x.shape[:-1], self.n)


# -----------------------------------------------------------------------------
# Live Dynamic GPU BF16 KV-Cache (Zero-Plane 12+4, coalesced L2-ROP writes)
# -----------------------------------------------------------------------------

class ZPlaneBF16KVCache:
    """Dynamic GPU BF16 KV-cache stored in Zero-Plane 12+4 with `hi4` in VMM `COMP_GENERIC=1`."""

    def __init__(
        self,
        *,
        num_pages: int,
        page_elems: int,
        device: torch.device,
        bias: int,
        mode: int,
        lo8: torch.Tensor,
        mid4: torch.Tensor,
        hi4: torch.Tensor,
        hi4_compressed: bool,
    ) -> None:
        self.num_pages = num_pages
        self.page_elems = page_elems
        self.total_elems = num_pages * page_elems
        self.device = device
        self.bias = bias
        self.mode = mode
        self.lo8 = lo8
        self.mid4 = mid4
        self.hi4 = hi4
        self.hi4_compressed = hi4_compressed

    @classmethod
    def allocate(
        cls,
        num_pages: int,
        page_elems: int,
        device: torch.device | int,
        *,
        bias: int = 4,
        mode: int = 7,
        compress: bool = True,
        require_grant: bool = True,
    ) -> ZPlaneBF16KVCache:
        if num_pages <= 0 or page_elems <= 0 or page_elems % KV_PAGE_ELEM_ALIGN != 0:
            raise ValueError(
                f"num_pages ({num_pages}) > 0 and page_elems ({page_elems}) must be a multiple of {KV_PAGE_ELEM_ALIGN}"
            )
        dev_obj = torch.device(device)
        lo8 = torch.empty((num_pages, page_elems), dtype=torch.uint8, device=dev_obj)
        mid4 = torch.empty((num_pages, page_elems // 2), dtype=torch.uint8, device=dev_obj)
        hi4, granted = alloc_compressed_plane(
            (num_pages, page_elems // 2),
            torch.uint8,
            dev_obj,
            compress=compress,
            require_grant=require_grant,
        )
        return cls(
            num_pages=num_pages,
            page_elems=page_elems,
            device=dev_obj,
            bias=int(bias),
            mode=int(mode),
            lo8=lo8,
            mid4=mid4,
            hi4=hi4,
            hi4_compressed=granted,
        )

    def calibrate_from(self, sample_bf16: torch.Tensor, min_zero_line_frac: float | None = None) -> BF16CalibResult:
        res = calibrate_bf16(sample_bf16, min_zero_line_frac=min_zero_line_frac)
        self.bias = res.bias
        self.mode = res.mode
        return res

    def write_flat(self, src_bf16: torch.Tensor) -> None:
        src_c = src_bf16.contiguous()
        if src_c.dtype != torch.bfloat16 or src_c.numel() != self.total_elems:
            raise ValueError(
                f"Expected {self.total_elems} BF16 elements, got {src_c.numel()} ({src_c.dtype})"
            )
        lib = _load_lib()
        rc = lib.zplane_pack_bf16(
            int(src_c.data_ptr()),
            int(self.lo8.data_ptr()),
            int(self.mid4.data_ptr()),
            int(self.hi4.data_ptr()),
            int(self.total_elems),
            int(self.bias),
            int(self.mode),
            _stream_u64(self.device),
        )
        _chk_cuda(rc, "zplane_kv_write_flat")

    def read_flat(self, out: torch.Tensor | None = None) -> torch.Tensor:
        dst = (
            torch.empty((self.num_pages, self.page_elems), dtype=torch.bfloat16, device=self.device)
            if out is None
            else out
        )
        if dst.dtype != torch.bfloat16 or dst.numel() != self.total_elems or not dst.is_contiguous():
            raise ValueError("out must be a contiguous BF16 tensor matching total_elems")
        lib = _load_lib()
        rc = lib.zplane_unpack_bf16(
            int(self.lo8.data_ptr()),
            int(self.mid4.data_ptr()),
            int(self.hi4.data_ptr()),
            int(dst.data_ptr()),
            int(self.total_elems),
            int(self.bias),
            int(self.mode),
            _stream_u64(self.device),
        )
        _chk_cuda(rc, "zplane_kv_read_flat")
        return dst

    def write_pages(self, src_pages_bf16: torch.Tensor, page_ids: torch.Tensor) -> None:
        src_c = src_pages_bf16.contiguous()
        ids_c = page_ids.to(dtype=torch.int32, device=self.device).contiguous()
        n_pages = ids_c.numel()
        if n_pages == 0:
            return
        if src_c.dtype != torch.bfloat16 or src_c.numel() != n_pages * self.page_elems:
            raise ValueError(
                f"Expected {n_pages * self.page_elems} BF16 elements, got {src_c.numel()} ({src_c.dtype})"
            )
        lib = _load_lib()
        rc = lib.zplane_kv_write_pages(
            int(src_c.data_ptr()),
            int(ids_c.data_ptr()),
            int(self.lo8.data_ptr()),
            int(self.mid4.data_ptr()),
            int(self.hi4.data_ptr()),
            int(n_pages),
            int(self.page_elems),
            int(self.num_pages),
            int(self.bias),
            int(self.mode),
            _stream_u64(self.device),
        )
        _chk_cuda(rc, "zplane_kv_write_pages")

    def read_pages(self, page_ids: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        ids_c = page_ids.to(dtype=torch.int32, device=self.device).contiguous()
        n_pages = ids_c.numel()
        dst = (
            torch.empty((n_pages, self.page_elems), dtype=torch.bfloat16, device=self.device)
            if out is None
            else out
        )
        if n_pages == 0:
            return dst
        if dst.dtype != torch.bfloat16 or dst.numel() != n_pages * self.page_elems or not dst.is_contiguous():
            raise ValueError("out must be contiguous BF16 with n_pages * page_elems elements")
        lib = _load_lib()
        rc = lib.zplane_kv_read_pages(
            int(self.lo8.data_ptr()),
            int(self.mid4.data_ptr()),
            int(self.hi4.data_ptr()),
            int(ids_c.data_ptr()),
            int(dst.data_ptr()),
            int(n_pages),
            int(self.page_elems),
            int(self.num_pages),
            int(self.bias),
            int(self.mode),
            _stream_u64(self.device),
        )
        _chk_cuda(rc, "zplane_kv_read_pages")
        return dst

    def read_hash(self, out_u64_256: torch.Tensor) -> None:
        lib = _load_lib()
        rc = lib.zplane_kv_read_hash(
            int(self.lo8.data_ptr()),
            int(self.mid4.data_ptr()),
            int(self.hi4.data_ptr()),
            int(self.total_elems),
            int(self.bias),
            int(self.mode),
            int(out_u64_256.data_ptr()),
            _stream_u64(self.device),
        )
        _chk_cuda(rc, "zplane_kv_read_hash")

    @staticmethod
    def read_raw_hash(raw_bf16: torch.Tensor, out_u64_256: torch.Tensor) -> None:
        lib = _load_lib()
        rc = lib.zplane_kv_read_raw_hash(
            int(raw_bf16.data_ptr()),
            int(raw_bf16.numel()),
            int(out_u64_256.data_ptr()),
            _stream_u64(raw_bf16.device),
        )
        _chk_cuda(rc, "zplane_kv_read_raw_hash")


def kv_write_zplane(cache: ZPlaneBF16KVCache, src_bf16: torch.Tensor, page_ids: torch.Tensor | None = None) -> None:
    """Convenience entry point for dynamic BF16 KV-cache writes (flat or paged)."""
    if page_ids is None:
        cache.write_flat(src_bf16)
    else:
        cache.write_pages(src_bf16, page_ids)


def kv_read_zplane(
    cache: ZPlaneBF16KVCache,
    page_ids: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Convenience entry point for dynamic BF16 KV-cache reads (flat or paged)."""
    if page_ids is None:
        return cache.read_flat(out=out)
    return cache.read_pages(page_ids, out=out)


# -----------------------------------------------------------------------------
# FP32 24+8 Lossless Helper (AdamW second-moment v / master states)
# -----------------------------------------------------------------------------

class ZPlaneFP32Tensor:
    """Bit-exact SM120 Zero-Plane 24+8 FP32 tensor (byte 3 XOR mode in `COMP_GENERIC=1`)."""

    def __init__(
        self,
        *,
        shape: tuple[int, ...],
        device: torch.device,
        calib: FP32CalibResult,
        lo16: torch.Tensor,
        mid8: torch.Tensor,
        hi8: torch.Tensor,
        hi8_compressed: bool,
    ) -> None:
        self.shape = shape
        self.numel = int(lo16.numel())
        self.device = device
        self.calib = calib
        self.lo16 = lo16
        self.mid8 = mid8
        self.hi8 = hi8
        self.hi8_compressed = hi8_compressed

    @classmethod
    def from_tensor(
        cls,
        tensor: torch.Tensor,
        *,
        min_zero_line_frac: float | None = None,
        compress: bool = True,
        require_grant: bool = True,
        mode_b3: int | None = None,
    ) -> ZPlaneFP32Tensor:
        if not tensor.is_cuda or tensor.dtype != torch.float32 or tensor.numel() % 16 != 0:
            raise ValueError("ZPlaneFP32Tensor requires a CUDA float32 tensor with numel % 16 == 0")
        t_c = tensor.contiguous()
        calib = calibrate_fp32(t_c, min_zero_line_frac=min_zero_line_frac)
        chosen_mode = calib.mode_b3 if mode_b3 is None else int(mode_b3) & 0xFF
        n = t_c.numel()
        lo16 = torch.empty((n,), dtype=torch.uint16, device=t_c.device)
        mid8 = torch.empty((n,), dtype=torch.uint8, device=t_c.device)
        hi8, granted = alloc_compressed_plane(
            (n,),
            torch.uint8,
            t_c.device,
            compress=compress,
            require_grant=require_grant,
        )
        lib = _load_lib()
        rc = lib.zplane_fp32_pack(
            int(t_c.data_ptr()),
            int(lo16.data_ptr()),
            int(mid8.data_ptr()),
            int(hi8.data_ptr()),
            int(n),
            int(chosen_mode),
            _stream_u64(t_c.device),
        )
        _chk_cuda(rc, "zplane_fp32_pack")
        if mode_b3 is not None:
            calib = FP32CalibResult(
                mode_b3=chosen_mode,
                elem_zero_frac=calib.elem_zero_frac,
                line_zero_frac=calib.line_zero_frac,
                sampled_lines=calib.sampled_lines,
                elapsed_ms=calib.elapsed_ms,
                should_use_zplane=calib.should_use_zplane,
                reason=calib.reason,
            )
        return cls(
            shape=tuple(t_c.shape),
            device=t_c.device,
            calib=calib,
            lo16=lo16,
            mid8=mid8,
            hi8=hi8,
            hi8_compressed=granted,
        )

    def to_fp32(self, out: torch.Tensor | None = None) -> torch.Tensor:
        dst = torch.empty(self.shape, dtype=torch.float32, device=self.device) if out is None else out
        lib = _load_lib()
        rc = lib.zplane_fp32_unpack(
            int(self.lo16.data_ptr()),
            int(self.mid8.data_ptr()),
            int(self.hi8.data_ptr()),
            int(dst.data_ptr()),
            int(self.numel),
            int(self.calib.mode_b3),
            _stream_u64(self.device),
        )
        _chk_cuda(rc, "zplane_fp32_unpack")
        return dst

    def read_hash(self, out_u64: torch.Tensor) -> None:
        lib = _load_lib()
        rc = lib.zplane_fp32_read_hash(
            int(self.lo16.data_ptr()),
            int(self.mid8.data_ptr()),
            int(self.hi8.data_ptr()),
            int(self.numel),
            int(self.calib.mode_b3),
            int(out_u64.data_ptr()),
            _stream_u64(self.device),
        )
        _chk_cuda(rc, "zplane_fp32_read_hash")

    @staticmethod
    def read_raw_hash(raw_fp32: torch.Tensor, out_u64: torch.Tensor) -> None:
        lib = _load_lib()
        rc = lib.zplane_fp32_read_raw_hash(
            int(raw_fp32.data_ptr()),
            int(raw_fp32.numel()),
            int(out_u64.data_ptr()),
            _stream_u64(raw_fp32.device),
        )
        _chk_cuda(rc, "zplane_fp32_read_raw_hash")
