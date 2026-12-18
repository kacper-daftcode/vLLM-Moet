# SPDX-License-Identifier: Apache-2.0
"""Python wrapper for native SM120 Swapped-HMMA Sparse-MQA prefill kernel (H_q=8, D=256)."""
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
            name="vllm_moet_nemochonk_sparse_mqa_sm120",
            sources=[str(_HERE / "nemochonk_sparse_mqa_sm120.cu")],
            extra_cuda_cflags=[
                "-O3",
                "-std=c++20",
                "-gencode=arch=compute_120a,code=sm_120a",
                "-lineinfo",
            ],
            verbose=False,
        )
    return _EXT


def sm120_sparse_mqa_bf16_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    attn_sink: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    assert attn_sink is None
    return _ext().sparse_mqa_bf16_h8_fwd(q, kv, indices, float(sm_scale), topk_length, out)
