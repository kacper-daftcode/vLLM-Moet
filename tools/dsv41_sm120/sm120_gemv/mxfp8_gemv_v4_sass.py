# SPDX-License-Identifier: Apache-2.0
"""Opt-in SM120 bare-metal cubit SASS launcher for `mxfp8_gemv_v4` (Target 4A).

Uses native SM120 block-scaled `QMMA.SF.16832.F32.E4M3.E4M3.E8` (0x47a) with hardware
UR byte selectors + direct `LDGSTS.E.BYPASS.128` (`UR6:UR7=0x12f00000`, L2::evict_first)
into XOR-swizzled bank-conflict-free SMEM + PDL (`ACQBULK`/`PREEXIT`, attr=6).

Numerics note: Hardware `QMMA.SF` accumulates scaled products directly in FP32 (matching
CUTLASS `mm_mxfp8`), vs `v3`'s per-kb `fmaf(d, fa*fb, acc)` — verified 99.98-100.00%
exact 0-ULP and 100.00% <=1 BF16 ULP vs both FP32 reference and `v3` across normal and
wide-scale (2^[-12..+12]) distributions.

Runtime switch (opt-in, default OFF):
  VLLM_MOET_GEMV_V4_SASS=1
  VLLM_MOET_GEMV_V4_CUBIN_DIR=<dir containing verified .cubin files>
"""
from __future__ import annotations

import ctypes as C
import os
import struct
from pathlib import Path

import torch

CU_LAUNCH_PARAM_END = C.c_void_p(0)
CU_LAUNCH_PARAM_BUFFER_POINTER = C.c_void_p(1)
CU_LAUNCH_PARAM_BUFFER_SIZE = C.c_void_p(2)
CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION = 6


class _CUlaunchAttributeValue(C.Union):
    _fields_ = [("programmaticStreamSerializationAllowed", C.c_int), ("pad", C.c_ubyte * 64)]


class _CUlaunchAttribute(C.Structure):
    _fields_ = [("id", C.c_int), ("pad", C.c_ubyte * 4), ("value", _CUlaunchAttributeValue)]


class _CUlaunchConfig(C.Structure):
    _fields_ = [
        ("gridDimX", C.c_uint), ("gridDimY", C.c_uint), ("gridDimZ", C.c_uint),
        ("blockDimX", C.c_uint), ("blockDimY", C.c_uint), ("blockDimZ", C.c_uint),
        ("sharedMemBytes", C.c_uint), ("hStream", C.c_void_p),
        ("attrs", C.POINTER(_CUlaunchAttribute)), ("numAttrs", C.c_uint),
    ]


# Per-(N, K) winning cubin table verified in cold-L2 quantize->GEMV PDL chains on RTX PRO 6000 SM120.
def _select_spec(N: int, K: int) -> tuple[str, int] | None:
    if K == 1280:
        return ("mxfp8_gemv_v4b_ldgsts_k1280_w5_r2_pre1_p1", 5)
    if K == 2048:
        return ("mxfp8_gemv_v4b_ldgsts_k2048_w8_r1_p1", 8)
    if K == 4096:
        return ("mxfp8_gemv_v4b_ldgsts_k4096_w8_r2_pre1_p1", 8)
    if K == 5120:
        if N <= 1280:
            return ("mxfp8_gemv_v4b_ldgsts_k5120_w10_r2_pre1_p1", 10)
        return ("mxfp8_gemv_v4b_ldgsts_k5120_w8_r2_pre1_p1", 8)
    if K == 6144:
        return ("mxfp8_gemv_v4b_ldgsts_k6144_w8_r2_pre1_p1", 8)
    return None


class _V4SassRuntime:
    def __init__(self, cubin_dir: Path):
        self.cubin_dir = cubin_dir
        self.lib = C.CDLL("libcuda.so.1")
        self.lib.cuModuleLoadData.argtypes = [C.POINTER(C.c_void_p), C.c_void_p]
        self.lib.cuModuleGetFunction.argtypes = [C.POINTER(C.c_void_p), C.c_void_p, C.c_char_p]
        self.lib.cuLaunchKernelEx.argtypes = [
            C.POINTER(_CUlaunchConfig), C.c_void_p, C.POINTER(C.c_void_p), C.POINTER(C.c_void_p),
        ]
        self._mods: dict[str, tuple[C.c_void_p, C.Array]] = {}
        self._fns: dict[str, C.c_void_p | None] = {}
        self._pdl_attr = _CUlaunchAttribute()
        self._pdl_attr.id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        self._pdl_attr.value.programmaticStreamSerializationAllowed = 1

    def get_fn(self, entry: str) -> C.c_void_p | None:
        if entry in self._fns:
            return self._fns[entry]
        p = self.cubin_dir / f"{entry}.cubin"
        if not p.is_file():
            self._fns[entry] = None
            return None
        img = C.create_string_buffer(p.read_bytes())
        mod, fn = C.c_void_p(), C.c_void_p()
        if self.lib.cuModuleLoadData(C.byref(mod), C.cast(img, C.c_void_p)) != 0:
            self._fns[entry] = None
            return None
        if self.lib.cuModuleGetFunction(C.byref(fn), mod, entry.encode()) != 0:
            self._fns[entry] = None
            return None
        self._mods[entry] = (mod, img)
        self._fns[entry] = fn
        return fn

    def launch(self, fn: C.c_void_p, wk: int, a: torch.Tensor, a_sf: torch.Tensor,
               b: torch.Tensor, b_sf: torch.Tensor) -> torch.Tensor:
        M, K = a.shape
        N = b.shape[0]
        out = torch.empty((M, N), device=a.device, dtype=torch.bfloat16)
        buf = struct.pack(
            "<5Q5I",
            a.data_ptr(), a_sf.data_ptr(), b.data_ptr(), b_sf.data_ptr(), out.data_ptr(),
            M, N, K, K // 128, N,
        )
        cbuf = C.create_string_buffer(buf, len(buf))
        sz = C.c_size_t(len(buf))
        extra = (C.c_void_p * 5)(
            CU_LAUNCH_PARAM_BUFFER_POINTER, C.cast(cbuf, C.c_void_p),
            CU_LAUNCH_PARAM_BUFFER_SIZE, C.cast(C.pointer(sz), C.c_void_p),
            CU_LAUNCH_PARAM_END,
        )
        cfg = _CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = (N + 7) // 8, 1, 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = wk * 32, 1, 1
        cfg.sharedMemBytes = 0
        cfg.hStream = C.c_void_p(torch.cuda.current_stream(a.device).cuda_stream)
        cfg.attrs = C.pointer(self._pdl_attr)
        cfg.numAttrs = 1
        rc = self.lib.cuLaunchKernelEx(C.byref(cfg), fn, None, extra)
        if rc != 0:
            raise RuntimeError(f"mxfp8_gemv_v4_sass: cuLaunchKernelEx failed rc={rc}")
        return out


_RUNTIME: dict[int, _V4SassRuntime] = {}
_V4_CALLS: dict[int, int] = {}
_V4_LOGGED: set[int] = set()
_ALL_V4_ENTRIES = (
    "mxfp8_gemv_v4b_ldgsts_k1280_w5_r2_pre1_p1",
    "mxfp8_gemv_v4b_ldgsts_k2048_w8_r1_p1",
    "mxfp8_gemv_v4b_ldgsts_k4096_w8_r2_pre1_p1",
    "mxfp8_gemv_v4b_ldgsts_k5120_w10_r2_pre1_p1",
    "mxfp8_gemv_v4b_ldgsts_k5120_w8_r2_pre1_p1",
    "mxfp8_gemv_v4b_ldgsts_k6144_w8_r2_pre1_p1",
)


def preload_v4_sass(dev: int | None = None) -> int:
    """Eagerly load all 6 verified V4 SASS cubins before CUDA graph capture."""
    if os.environ.get("VLLM_MOET_GEMV_V4_SASS", "0") != "1":
        return 0
    if dev is None:
        dev = torch.cuda.current_device()
    rt = _RUNTIME.get(dev)
    if rt is None:
        default_dir = Path(__file__).resolve().parent / "cubins_v4"
        cdir = Path(os.environ.get("VLLM_MOET_GEMV_V4_CUBIN_DIR", str(default_dir)))
        rt = _V4SassRuntime(cdir)
        _RUNTIME[dev] = rt
    loaded = sum(1 for e in _ALL_V4_ENTRIES if rt.get_fn(e) is not None)
    if dev not in _V4_LOGGED:
        import sys
        _V4_LOGGED.add(dev)
        print(f"[vllm-moet sm120 gemv_v4_sass, device {dev}] preloaded {loaded}/{len(_ALL_V4_ENTRIES)} verified QMMA.SF cubins from {rt.cubin_dir}", file=sys.stderr, flush=True)
    return loaded


def try_mxfp8_gemv_v4_sass(
    a: torch.Tensor,
    a_sf: torch.Tensor,
    w: torch.Tensor,
    w_sf: torch.Tensor,
    pdl: int | None = None,
) -> torch.Tensor | None:
    """Return [M, N] bf16 output if VLLM_MOET_GEMV_V4_SASS=1 and a verified cubin matches; else None."""
    if os.environ.get("VLLM_MOET_GEMV_V4_SASS", "0") != "1":
        return None
    if pdl == 0 or a.dim() != 2 or w.dim() != 2:
        return None
    M, K = int(a.shape[0]), int(a.shape[1])
    N = int(w.shape[0])
    if M < 1 or M > 8 or (N & 1) != 0:
        return None
    spec = _select_spec(N, K)
    if spec is None:
        return None
    dev = a.device.index if a.device.index is not None else torch.cuda.current_device()
    rt = _RUNTIME.get(dev)
    if rt is None:
        default_dir = Path(__file__).resolve().parent / "cubins_v4"
        cdir = Path(os.environ.get("VLLM_MOET_GEMV_V4_CUBIN_DIR", str(default_dir)))
        rt = _V4SassRuntime(cdir)
        _RUNTIME[dev] = rt
    entry, wk = spec
    fn = rt.get_fn(entry)
    if fn is None:
        return None
    _V4_CALLS[dev] = _V4_CALLS.get(dev, 0) + 1
    if _V4_CALLS[dev] == 1:
        import sys
        print(f"[vllm-moet sm120 gemv_v4_sass, device {dev}] first launch active ({entry}, M={M}, N={N}, K={K})", file=sys.stderr, flush=True)
    return rt.launch(fn, wk, a.contiguous(), a_sf.contiguous(), w.contiguous(), w_sf.contiguous())
