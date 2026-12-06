# SPDX-License-Identifier: Apache-2.0
"""Opt-in SM120 bare-metal cubit SASS launcher for fused `wo_a` MXFP8 GEMV + swizzled quant (Target 4B).

Single-CTA SPLIT_K=1 (0 global partials/counters/atomics), 1024 threads (32 warps),
LDGSTS.E.BYPASS.128 on UR6:UR7=0x12f00000 (L2::evict_first), native QMMA.SF.16832 (0x47a)
with hardware UR byte selectors, FlashInfer-exact F8_128x4 swizzled quant epilogue, and PDL
(ACQBULK + PREEXIT, CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION=6).

Numerics note: Hardware `QMMA.SF` (1-ULP parity vs software `ue8m0_to_float`; measured 100.00%
exact `out_q` and `out_sf` match across normal and wide-scale 2^[-12..+12] DS4.1 inputs).

Runtime switch (opt-in, default OFF):
  VLLM_MOET_WOA_FUSED_SASS=1
  VLLM_MOET_GEMV_V4_CUBIN_DIR=<dir containing verified woa_fused_v4_*.cubin>
"""
from __future__ import annotations

import ctypes as C
import os
import struct
from pathlib import Path

import torch

CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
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


class _WoaSassRuntime:
    def __init__(self, cubin_dir: Path):
        self.cubin_dir = cubin_dir
        self.lib = C.CDLL("libcuda.so.1")
        self.lib.cuModuleLoadData.argtypes = [C.POINTER(C.c_void_p), C.c_void_p]
        self.lib.cuModuleGetFunction.argtypes = [C.POINTER(C.c_void_p), C.c_void_p, C.c_char_p]
        self.lib.cuFuncSetAttribute.argtypes = [C.c_void_p, C.c_int, C.c_int]
        self.lib.cuLaunchKernelEx.argtypes = [
            C.POINTER(_CUlaunchConfig), C.c_void_p, C.POINTER(C.c_void_p), C.POINTER(C.c_void_p),
        ]
        self._mods: dict[str, tuple[C.c_void_p, C.Array]] = {}
        self._fns: dict[str, C.c_void_p | None] = {}
        self._pdl_attr = _CUlaunchAttribute()
        self._pdl_attr.id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        self._pdl_attr.value.programmaticStreamSerializationAllowed = 1

    def get_fn(self, entry: str, dyn_smem: int) -> C.c_void_p | None:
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
        if dyn_smem > 0:
            if self.lib.cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, dyn_smem) != 0:
                self._fns[entry] = None
                return None
        self._mods[entry] = (mod, img)
        self._fns[entry] = fn
        return fn

    def launch(self, fn: C.c_void_p, dyn_smem: int,
               a: torch.Tensor, a_sf: torch.Tensor, w: torch.Tensor, w_sf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        G, T, K = int(a.shape[0]), int(a.shape[1]), int(a.shape[2])
        Ng = int(w.shape[0]) // G
        N_tot = G * Ng
        out_nkt = (N_tot + 127) // 128
        out_q = torch.empty((T, N_tot), device=a.device, dtype=torch.float8_e4m3fn)
        out_sf = torch.empty((128, out_nkt * 4), device=a.device, dtype=torch.uint8)
        buf = struct.pack(
            "<6Q10I",
            a.data_ptr(), a_sf.data_ptr(), w.data_ptr(), w_sf.data_ptr(), out_q.data_ptr(), out_sf.data_ptr(),
            T, Ng, K, G, int(a_sf.stride(2)), out_nkt,
            T * K, int(a_sf.stride(0)) * 4, Ng * K, Ng * (K // 32),
        )
        cbuf = C.create_string_buffer(buf, len(buf))
        sz = C.c_size_t(len(buf))
        extra = (C.c_void_p * 5)(
            CU_LAUNCH_PARAM_BUFFER_POINTER, C.cast(cbuf, C.c_void_p),
            CU_LAUNCH_PARAM_BUFFER_SIZE, C.cast(C.pointer(sz), C.c_void_p),
            CU_LAUNCH_PARAM_END,
        )
        cfg = _CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = Ng // 32, G, 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = 1024, 1, 1
        cfg.sharedMemBytes = dyn_smem
        cfg.hStream = C.c_void_p(torch.cuda.current_stream(a.device).cuda_stream)
        cfg.attrs = C.pointer(self._pdl_attr)
        cfg.numAttrs = 1
        rc = self.lib.cuLaunchKernelEx(C.byref(cfg), fn, None, extra)
        if rc != 0:
            raise RuntimeError(f"woa_fused_v4_sass: cuLaunchKernelEx failed rc={rc}")
        return out_q, out_sf


_RUNTIME: dict[int, _WoaSassRuntime] = {}
_WOA_CALLS: dict[int, int] = {}
_WOA_LOGGED: set[int] = set()


def preload_woa_v4_sass(dev: int | None = None) -> bool:
    """Eagerly load & set dyn_smem on woa_fused_v4 cubin before CUDA graph capture."""
    if os.environ.get("VLLM_MOET_WOA_FUSED_SASS", "0") != "1":
        return False
    if dev is None:
        dev = torch.cuda.current_device()
    rt = _RUNTIME.get(dev)
    if rt is None:
        default_dir = Path(__file__).resolve().parent / "cubins_v4"
        cdir = Path(os.environ.get("VLLM_MOET_GEMV_V4_CUBIN_DIR", str(default_dir)))
        rt = _WoaSassRuntime(cdir)
        _RUNTIME[dev] = rt
    entry = "woa_fused_v4_k4096_w8_r2_pre1_p1"
    ok = rt.get_fn(entry, 65536) is not None
    if dev not in _WOA_LOGGED:
        import sys
        _WOA_LOGGED.add(dev)
        print(f"[vllm-moet sm120 woa_fused_v4_sass, device {dev}] preloaded {entry} ok={ok} from {rt.cubin_dir}", file=sys.stderr, flush=True)
    return ok


def try_woa_fused_v4_sass(
    a: torch.Tensor,
    a_sf: torch.Tensor,
    w: torch.Tensor,
    w_sf: torch.Tensor,
    pdl: int = -1,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return (out_q, out_sf) if VLLM_MOET_WOA_FUSED_SASS=1 and shape matches (T<=8, K=4096, Ng%32==0); else None."""
    if os.environ.get("VLLM_MOET_WOA_FUSED_SASS", "0") != "1":
        return None
    if pdl == 0 or a.dim() != 3:
        return None
    G, T, K = int(a.shape[0]), int(a.shape[1]), int(a.shape[2])
    Ng = int(w.shape[0]) // G
    if T < 1 or T > 8 or K != 4096 or (Ng % 32) != 0:
        return None
    dev = a.device.index if a.device.index is not None else torch.cuda.current_device()
    rt = _RUNTIME.get(dev)
    if rt is None:
        default_dir = Path(__file__).resolve().parent / "cubins_v4"
        cdir = Path(os.environ.get("VLLM_MOET_GEMV_V4_CUBIN_DIR", str(default_dir)))
        rt = _WoaSassRuntime(cdir)
        _RUNTIME[dev] = rt
    entry = "woa_fused_v4_k4096_w8_r2_pre1_p1"
    dyn_smem = 65536
    fn = rt.get_fn(entry, dyn_smem)
    if fn is None:
        return None
    _WOA_CALLS[dev] = _WOA_CALLS.get(dev, 0) + 1
    if _WOA_CALLS[dev] == 1:
        import sys
        print(f"[vllm-moet sm120 woa_fused_v4_sass, device {dev}] first launch active ({entry}, G={G}, T={T}, Ng={Ng}, K={K})", file=sys.stderr, flush=True)
    return rt.launch(fn, dyn_smem, a, a_sf, w, w_sf)
