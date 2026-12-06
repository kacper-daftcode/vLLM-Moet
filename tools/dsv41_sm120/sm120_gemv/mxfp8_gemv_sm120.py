"""JIT loader for the sm_120 small-M MXFP8 GEMV (see mxfp8_gemv_sm120.cu).

    from mxfp8_gemv_sm120 import mxfp8_gemv
    c = mxfp8_gemv(a_fp8, a_sf_swizzled, w_fp8, w_sf_swizzled)   # [M, N] bf16, M <= 16

The first import compiles the extension with torch.utils.cpp_extension.load
(~40 s, cached under $TORCH_EXTENSIONS_DIR or ~/.cache/torch_extensions).

Launch switches (read once per process, bit-identical either way; test_gemv_pdl_sm120.py):
VLLM_MOET_GEMV_PDL=1 (default; 0 = plain launches, 2 / 3 = later launch_dependents) launches the
v3 / v1 / grouped kernels with programmatic dependent launch; VLLM_MOET_GEMV_EVICT_FIRST=1
(default) gives v3's weight loads an L2 evict-first policy under PDL, and =2 selects the
opt-in zero-register LDG.E.NA.128.CONSTANT (ld.global.nc.L1::no_allocate, no createpolicy).
"""

from __future__ import annotations

import functools
import os
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
MAX_GEMV_M = 16


@functools.lru_cache(maxsize=None)
def _ext():
    from torch.utils.cpp_extension import load

    # The serving image sets TORCH_CUDA_ARCH_LIST for eight architectures; this
    # kernel is sm_120-only (uses the e4m3 cvt intrinsics), so compile just that.
    os.environ.setdefault("VLLM_MOET_GEMV_ARCH", "12.0")
    os.environ["TORCH_CUDA_ARCH_LIST"] = os.environ["VLLM_MOET_GEMV_ARCH"]
    cuda_flags = ["-O3", "--use_fast_math", "-std=c++20"]
    if os.environ.get("VLLM_MOET_GEMV_PTXAS", "0") == "1":
        cuda_flags += ["-Xptxas", "-v"]  # register / spill report per instantiation
    return load(
        name="vllm_moet_mxfp8_gemv_sm120",
        sources=[str(_HERE / "mxfp8_gemv_sm120.cu")],
        extra_cuda_cflags=cuda_flags,
        extra_cflags=["-O3", "-std=c++20"],
        verbose=bool(int(os.environ.get("VLLM_MOET_GEMV_VERBOSE", "0"))),
    )


def mxfp8_gemv(
    a: torch.Tensor,
    a_sf: torch.Tensor,
    w: torch.Tensor,
    w_sf: torch.Tensor,
    pdl: int | None = None,
    evict: int | None = None,
) -> torch.Tensor:
    """C[M, N] = A[M, K] (e4m3 + F8_128x4 ue8m0 scales) x W[N, K]^T (same format).

    pdl / evict override VLLM_MOET_GEMV_PDL / VLLM_MOET_GEMV_EVICT_FIRST for this call
    (None = the environment's choice); every combination returns the same bits.
    """
    if os.environ.get("VLLM_MOET_GEMV_V4_SASS", "0") == "1":
        # Opt-in SM120 bare-metal cubit SASS QMMA.SF + LDGSTS.E.BYPASS.128 (1-ULP parity vs v3).
        from mxfp8_gemv_v4_sass import try_mxfp8_gemv_v4_sass

        v4_out = try_mxfp8_gemv_v4_sass(a, a_sf, w, w_sf, pdl=pdl)
        if v4_out is not None:
            return v4_out
    return _ext().mxfp8_gemv(
        a.contiguous(), a_sf.contiguous(), w.contiguous(), w_sf.contiguous(),
        -1 if pdl is None else int(pdl), -1 if evict is None else int(evict),
    )


MAX_GROUPED_GEMV_T = 64


def mxfp8_gemv_grouped(
    a: torch.Tensor,
    a_sf: torch.Tensor,
    w: torch.Tensor,
    w_sf: torch.Tensor,
    pdl: int | None = None,
    evict: int | None = None,
) -> torch.Tensor:
    """Grouped o-projection GEMV (DeepSeek-V4 `wo_a`), T <= 64 tokens.

    a    : [G, T, K] e4m3 contiguous (fused_inv_rope_fp8_quant output, group-major)
    a_sf : int32 [G, T, ceil(K/128)] MN-major view (strides (S*T_al, 1, T_al)) — the
           packed ue8m0 scales fused_inv_rope_fp8_quant(tma_aligned_scales=True) writes
    w    : [G*Ng, K] e4m3 (layer.weight), w_sf: [G*Ng, K/32] uint8 (layer.weight_scale)
    pdl / evict: as for mxfp8_gemv
    returns [T, G, Ng] bf16
    """
    return _ext().mxfp8_gemv_grouped(
        a, a_sf, w, w_sf, -1 if pdl is None else int(pdl), -1 if evict is None else int(evict)
    )



def mxfp8_gemv_grouped_quant(
    a: torch.Tensor,
    a_sf: torch.Tensor,
    w: torch.Tensor,
    w_sf: torch.Tensor,
    variant: int = 0,
    pdl: int = -1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused wo_a MXFP8 grouped GEMV + FlashInfer-bit-exact F8_128x4 swizzled quant -> (z_q, z_sf)."""
    if os.environ.get("VLLM_MOET_WOA_FUSED_SASS", "0") == "1":
        # Opt-in SM120 bare-metal cubit SASS QMMA.SF + LDGSTS.E.BYPASS.128 (SPLIT_K=1, T<=8, 1-ULP parity).
        from woa_fused_v4_sass import try_woa_fused_v4_sass

        s_res = try_woa_fused_v4_sass(a, a_sf, w, w_sf, pdl=int(pdl))
        if s_res is not None:
            return s_res
    res = _ext().mxfp8_gemv_grouped_quant(a, a_sf, w, w_sf, int(variant), int(pdl))
    return res[0], res[1]


_WOA_PREALLOC_LOGGED: set[int] = set()


def woa_prealloc_scratch(n_blks: int, dev: int) -> None:
    """Preallocate and zero wo_a fused quant split-K scratch eagerly before CUDA graph capture."""
    _ext().woa_prealloc_scratch(int(n_blks), int(dev))
    if os.environ.get("VLLM_MOET_GEMV_V4_SASS", "0") == "1":
        from mxfp8_gemv_v4_sass import preload_v4_sass
        preload_v4_sass(int(dev))
    if os.environ.get("VLLM_MOET_WOA_FUSED_SASS", "0") == "1":
        from woa_fused_v4_sass import preload_woa_v4_sass
        preload_woa_v4_sass(int(dev))
    if int(dev) not in _WOA_PREALLOC_LOGGED:
        import sys
        _WOA_PREALLOC_LOGGED.add(int(dev))
        v3c = os.environ.get("VLLM_MOET_WOA_FUSED_V3C", "0")
        wsass = os.environ.get("VLLM_MOET_WOA_FUSED_SASS", "0")
        gsass = os.environ.get("VLLM_MOET_GEMV_V4_SASS", "0")
        min_t = os.environ.get("VLLM_MOET_WOA_FUSED_QUANT_MIN_T", "1" if (v3c == "1" or wsass == "1") else "33")
        print(f"[vllm-moet sm120 woa_fused, device {dev}] ready: WOA_FUSED_V3C={v3c} MIN_T={min_t} WOA_FUSED_SASS={wsass} GEMV_V4_SASS={gsass} n_blks={n_blks}", file=sys.stderr, flush=True)
