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


def sm120_bf16_small_n_gemv(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return _ext().bf16_small_n_gemv(x.contiguous(), w.contiguous())


def sm120_fp32_gate_gemv(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return _ext().fp32_gate_gemv(x.contiguous(), w.contiguous())


def sm120_bf16_gate_gemv_f32out(x: torch.Tensor, w_bf16: torch.Tensor) -> torch.Tensor:
    return _ext().bf16_gate_gemv_f32out(x.contiguous(), w_bf16.contiguous())


def sm120_bf16_to_fp32_gemm(x: torch.Tensor, w_bf16: torch.Tensor) -> torch.Tensor:
    return _ext().bf16_to_fp32_gemm(x.contiguous(), w_bf16.contiguous())


