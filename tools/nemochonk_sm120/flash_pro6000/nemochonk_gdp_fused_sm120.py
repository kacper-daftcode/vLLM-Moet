# SPDX-License-Identifier: Apache-2.0
"""Python wrapper for native SM120 fused GDP pre/post + MoE router/act CUDA kernels."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

_HERE = Path(__file__).resolve().parent
_EXT: Any = None


def _ext():
    global _EXT
    if _EXT is None:
        import importlib.util
        import os
        build_dir = Path(os.environ.get("VLLM_MOET_FLASH_BUILD_DIR", str(_HERE / "build")))
        prebuilt = build_dir / "vllm_moet_nemochonk_gdp_fused_sm120.so"
        if prebuilt.is_file():
            spec = importlib.util.spec_from_file_location("vllm_moet_nemochonk_gdp_fused_sm120", str(prebuilt))
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _EXT = mod
            return _EXT
        from torch.utils.cpp_extension import load

        build_dir.mkdir(parents=True, exist_ok=True)
        _EXT = load(
            name="vllm_moet_nemochonk_gdp_fused_sm120",
            sources=[str(_HERE / "nemochonk_gdp_fused_sm120.cu")],
            build_directory=str(build_dir),
            extra_cuda_cflags=[
                "-O3",
                "-std=c++20",
                "-gencode=arch=compute_120a,code=sm_120a",
                "-lineinfo",
            ],
            verbose=False,
        )
    return _EXT


def gdp_pre_fused_sm120(
    mixed_qkv: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    state_indices: torch.Tensor,
    *,
    query_start_loc: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    has_initial_state: torch.Tensor | None = None,
    out_qkv: torch.Tensor | None = None,
    snapshot_slots_out: torch.Tensor | None = None,
    read_slots_out: torch.Tensor | None = None,
    null_block_id: int = 0,
    pad_slot_id: int = -1,
    block_threads: int = 128,
    use_pdl: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Fused width-4 causal_conv1d_update + SiLU (strided x) + cake_window_slots."""
    if (
        snapshot_slots_out is None
        and read_slots_out is None
        and query_start_loc is not None
        and state_indices.dim() == 2
    ):
        B, W = state_indices.shape
        snapshot_slots_out = torch.empty((B, W), dtype=torch.int32, device=state_indices.device)
        read_slots_out = torch.empty((B,), dtype=torch.int32, device=state_indices.device)
    if (
        has_initial_state is None
        and state_indices.dtype == torch.int32
        and conv_state.stride(1) == 1
        and (mixed_qkv.shape[1] & 1) == 0
        and (query_start_loc is None or (query_start_loc.dtype == torch.int32 and num_accepted_tokens is not None and num_accepted_tokens.dtype == torch.int32))
    ):
        try:
            from .sm120_flash_ops import _gdp_pre_v2_ext
            v2_var = 0 if state_indices.shape[0] <= 2 else 3
            _gdp_pre_v2_ext().gdp_pre_v2_sm120(
                mixed_qkv, conv_state, conv_weight, state_indices,
                query_start_loc, num_accepted_tokens, out_qkv,
                snapshot_slots_out, read_slots_out,
                int(null_block_id), int(pad_slot_id), int(v2_var), bool(use_pdl),
            )
            return (out_qkv if out_qkv is not None else mixed_qkv), snapshot_slots_out, read_slots_out
        except Exception:
            pass
    _ext().gdp_pre_fused_sm120(
        mixed_qkv,
        conv_state,
        conv_weight,
        state_indices,
        query_start_loc,
        num_accepted_tokens,
        has_initial_state,
        out_qkv,
        snapshot_slots_out,
        read_slots_out,
        int(null_block_id),
        int(pad_slot_id),
        int(block_threads),
        bool(use_pdl),
    )
    return (out_qkv if out_qkv is not None else mixed_qkv), snapshot_slots_out, read_slots_out


def gdp_post_norm_gate_sm120(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1e-5,
    group_size: int = 64,
    norm_before_gate: bool = False,
    out: torch.Tensor | None = None,
    num_valid_tokens: int = -1,
    variant: int = -1,
    use_pdl: bool = True,
) -> torch.Tensor:
    """Fused gated group RMSNorm (group_size=64) reading strided z directly."""
    if variant < 0:
        variant = 0 if x.shape[0] <= 2 else 1
    return _ext().gdp_post_norm_gate_sm120(
        x,
        z,
        weight,
        float(eps),
        int(group_size),
        bool(norm_before_gate),
        out,
        int(num_valid_tokens),
        int(variant),
        bool(use_pdl),
    )


def sigmoid_bias_topk_sm120(
    logits: torch.Tensor,
    bias: torch.Tensor,
    topk: int = 10,
    routed_scale: float = 3.16,
    bias_on_logits: bool = True,
    is_padding: torch.Tensor | None = None,
    variant: int = 0,
    use_pdl: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fast 1-CTA-per-token SM120 pre-sorted REDUX.SYNC Top-10 of 512 router."""
    return _ext().sigmoid_bias_topk_sm120(
        logits,
        bias,
        int(topk),
        float(routed_scale),
        bool(bias_on_logits),
        is_padding,
        int(variant),
        bool(use_pdl),
    )


def clamped_relu2_sm120(
    x: torch.Tensor, clamp_scale: float = 16.0, *, use_pdl: bool = True
) -> torch.Tensor:
    """Fast vectorized SM120 clamped squared-ReLU with tanh.approx + max.NaN + PDL."""
    return _ext().clamped_relu2_sm120(x, float(clamp_scale), bool(use_pdl))
