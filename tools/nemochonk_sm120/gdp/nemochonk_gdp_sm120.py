# SPDX-License-Identifier: Apache-2.0
"""Python wrapper for native SM120 Fused Rank-3 Householder GDP decode kernel."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

_HERE = Path(__file__).resolve().parent
_EXT: Any = None


def _ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load

        _EXT = load(
            name="vllm_moet_nemochonk_gdp_sm120",
            sources=[str(_HERE / "nemochonk_gdp_sm120.cu")],
            extra_cuda_cflags=[
                "-O3",
                "-std=c++20",
                "-gencode=arch=compute_120a,code=sm_120a",
                "-lineinfo",
            ],
            extra_ldflags=["-lcublas"],
            verbose=False,
        )
    return _EXT


def sm120_gdp_decode_mtp(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    initial_state: torch.Tensor,
    initial_state_indices: torch.Tensor,
    A_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    b: torch.Tensor,
    *,
    ssm_state_indices: torch.Tensor | None = None,
    disable_state_update: bool = False,
    output: torch.Tensor | None = None,
    decay_lower_bound: float | None = None,
) -> torch.Tensor:
    """Drop-in SM120 replacement for `flashinfer.cake_gdp.cake_gated_delta_product_mtp`."""
    assert not disable_state_update
    if output is None:
        output = torch.empty((q.shape[0], q.shape[1], q.shape[2], v.shape[4]), dtype=q.dtype, device=q.device)
    _ext().gdp_decode_fp32(
        q, k, v, initial_state, initial_state_indices, A_log, a, dt_bias, b,
        ssm_state_indices, output, decay_lower_bound,
    )
    return output


_SMALL_N_V2_FN: Any = None


def sm120_bf16_small_n_gemv(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    global _SMALL_N_V2_FN
    if _SMALL_N_V2_FN is None:
        _SMALL_N_V2_FN = False
        try:
            import os, sys
            fd = os.environ.get("VLLM_MOET_FLASH_DIR", "/opt/vllm-moet/nemochonk_sm120")
            if fd not in sys.path:
                sys.path.insert(0, fd)
            from flash_pro6000.sm120_flash_ops import sm120_small_n_splitk
            _SMALL_N_V2_FN = sm120_small_n_splitk
        except Exception:
            _SMALL_N_V2_FN = False
    if _SMALL_N_V2_FN:
        res = _SMALL_N_V2_FN(x, w)
        if res is not None:
            return res
    return _ext().bf16_small_n_gemv(x.contiguous(), w.contiguous())


def sm120_fp32_gate_gemv(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return _ext().fp32_gate_gemv(x.contiguous(), w.contiguous())


_GATE_V5_FN: Any = None


def sm120_bf16_gate_gemv_f32out(x: torch.Tensor, w_bf16: torch.Tensor) -> torch.Tensor:
    global _GATE_V5_FN
    if _GATE_V5_FN is None:
        _GATE_V5_FN = False
        try:
            import os, sys
            fd = os.environ.get("VLLM_MOET_FLASH_DIR", "/opt/vllm-moet/nemochonk_sm120")
            if fd not in sys.path:
                sys.path.insert(0, fd)
            from flash_pro6000.sm120_flash_ops import sm120_bf16_gate_hmma256_f32out
            _GATE_V5_FN = sm120_bf16_gate_hmma256_f32out
        except Exception:
            _GATE_V5_FN = False
    xc = x.contiguous()
    wc = w_bf16.contiguous()
    if _GATE_V5_FN and 1 <= xc.shape[0] <= 16 and wc.shape[0] == 512 and (xc.shape[1] % 64) == 0:
        res = _GATE_V5_FN(xc, wc)
        if res is not None:
            return res
    if xc.shape[0] <= 8:
        return _ext().bf16_gate_gemv_f32out(xc, wc)
    return _ext().bf16_to_fp32_gemm(xc, wc)


def sm120_bf16_to_fp32_gemm(x: torch.Tensor, w_bf16: torch.Tensor) -> torch.Tensor:
    return _ext().bf16_to_fp32_gemm(x.contiguous(), w_bf16.contiguous())



def warmup_gate_sm120() -> None:
    _ext().warmup_gate_sm120()
