"""Native SM120 Blackwell CUDA KDA RecoverSSM Verify + Commit + Gated RMSNorm runtime for Kimi-K3.1-Pro.

Gated by `VLLM_MOET_K31_NATIVE_KDA_SM120=1` (opt-in; automatic fallback to Triton if any shape,
stride, alignment, or dtype is unsupported).

Replaces ALL Triton KDA fallbacks on RTX PRO 6000 Blackwell (sm_120, 188 SMs):
  - Verify (69x/step inside FULL CUDA graphs):
      1. `kda_conv1d_update_spec_kernel` (width=4, SiLU, SD/DS layouts, zero alloc via static scratch)
      2. `kda_recoverssm_verify_kernel`  (192 CTAs at B=1,H=12; BV=8; 0 smem, 0 barriers, 0 spills,
                                          single-pass over checkpoint_state across all Q in 1..8 tokens,
                                          SM120 L2::evict_last 0x14f00000_00000000 on KDA state!)
  - Output norm (69x/step inside FULL CUDA graphs):
      3. `kda_rms_norm_gated_sigmoid_kernel` (1 warp per (tok,head), D=128, 0 smem, 0 spills)
  - Commit (1x/step across all 69 layers):
      4. `kda_prepare_commit_plan_kernel`
      5. `kda_compact_conv_state_kernel` (all 69 layers in 1 launch, L2::evict_last)
      6. `kda_commit_kda_state_kernel`   (all 69x12 heads in 1 launch, L2::evict_last on state R/W,
                                          L2::evict_first on dead verify records)
"""
from __future__ import annotations

import functools
import importlib.util
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from vllm.models.kimi_k3.nvidia.ops.recoverssm import (
        KDARecoverSSMCommitContext,
        KDARecoverSSMRecords,
    )

_HERE = Path(__file__).resolve().parent
_EXT_DIR = Path(os.environ.get("K31_FAST_SM120_EXT_DIR", str(_HERE / "ext")))

NATIVE_KDA_SM120 = os.environ.get("VLLM_MOET_K31_NATIVE_KDA_SM120", "0") == "1"
KDA_L2_EVICT_LAST = os.environ.get("VLLM_MOET_K31_KDA_L2_EVICT_LAST", "1") == "1"
KDA_NATIVE_ONORM = os.environ.get("VLLM_MOET_K31_NATIVE_KDA_ONORM", "1") == "1"

_HEAD_DIM = 128
_CONV_WIDTH = 4
_MAX_WINDOW = 8
_NULL_BLOCK_ID = 0

_EXT_MOD: Any = None
_CONV_SCRATCH: dict[tuple[int, int], torch.Tensor] = {}


@functools.lru_cache(maxsize=1)
def kda_ext():
    global _EXT_MOD
    build_dir = _EXT_DIR / "k31_kda_recoverssm_sm120"
    so_path = build_dir / "k31_kda_recoverssm_sm120.so"
    if so_path.is_file():
        spec = importlib.util.spec_from_file_location("k31_kda_recoverssm_sm120", str(so_path))
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _EXT_MOD = mod
            return mod
    from torch.utils.cpp_extension import load

    build_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0"
    mod = load(
        name="k31_kda_recoverssm_sm120",
        sources=[str(_HERE / "k31_kda_recoverssm_sm120.cu")],
        extra_cuda_cflags=["-O3", "-std=c++20"],
        extra_cflags=["-O3", "-std=c++20"],
        build_directory=str(build_dir),
        verbose=False,
    )
    _EXT_MOD = mod
    return mod


def _get_conv_scratch(device: torch.device, num_tokens: int, dim: int) -> torch.Tensor:
    """Return a preallocated static BF16 scratch tensor `[cap, dim]` (CUDA-graph safe, zero alloc on hot path)."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (idx, dim)
    buf = _CONV_SCRATCH.get(key)
    if buf is not None and buf.shape[0] >= num_tokens:
        return buf
    if torch.cuda.is_current_stream_capturing():
        # Should never hit if warmup pre-sizes to >= max_cudagraph_capture_size, but stay safe.
        return torch.empty((num_tokens, dim), dtype=torch.bfloat16, device=device)
    cap = max(num_tokens, 64)
    buf = torch.empty((cap, dim), dtype=torch.bfloat16, device=device)
    _CONV_SCRATCH[key] = buf
    return buf


def can_use_native_sm120_recoverssm(
    *,
    head_dim: int,
    window: int,
    conv_width: int,
    activation_dtype: torch.dtype,
    conv_state_dtype: torch.dtype,
    state_dtype: torch.dtype,
    conv_weight_dtype: torch.dtype,
    device: torch.device | None = None,
) -> tuple[bool, str | None]:
    """Check whether native SM120 CUDA KDA RecoverSSM Verify + Commit can run."""
    if not NATIVE_KDA_SM120:
        return False, "VLLM_MOET_K31_NATIVE_KDA_SM120 is not enabled"
    if not torch.cuda.is_available():
        return False, "CUDA is not available"
    cc = torch.cuda.get_device_capability(device)
    if cc[0] != 12:
        return False, f"native SM120 KDA RecoverSSM requires sm_12x (got sm_{cc[0]}{cc[1]})"
    if head_dim != _HEAD_DIM or conv_width != _CONV_WIDTH:
        return False, f"requires head_dim={_HEAD_DIM} and conv_width={_CONV_WIDTH}"
    if not (1 <= window <= _MAX_WINDOW):
        return False, f"requires 1 <= window <= {_MAX_WINDOW} (got {window})"
    if activation_dtype != torch.bfloat16 or conv_state_dtype != torch.bfloat16:
        return False, "requires bfloat16 activations and conv_state"
    if state_dtype not in (torch.float32, torch.bfloat16):
        return False, f"requires float32 or bfloat16 recurrent state (got {state_dtype})"
    if conv_weight_dtype not in (torch.float32, torch.bfloat16):
        return False, f"requires float32 or bfloat16 conv weight (got {conv_weight_dtype})"
    return True, None


def warmup_native_sm120_kda(device: torch.device, num_heads: int, max_tokens: int = 64) -> None:
    """Load/compile the SM120 KDA extension and pre-size static scratch BEFORE CUDA graph capture."""
    kda_ext()
    _get_conv_scratch(device, max_tokens, 3 * num_heads * _HEAD_DIM)


def _is_aligned(t: torch.Tensor, align: int) -> bool:
    return (t.data_ptr() % align) == 0


def sm120_recoverssm_verify(
    *,
    mixed_qkv: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor | None,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
    checkpoint_state: torch.Tensor,
    records: "KDARecoverSSMRecords",
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    spec_query_len: int,
    out: torch.Tensor,
    conv_dim_first: bool,
    null_block_id: int = _NULL_BLOCK_ID,
) -> bool:
    """Run native SM120 CUDA RecoverSSM conv1d_update + verify.

    Returns True on success, or False (without modifying outputs) if any tensor layout/alignment
    is unsupported so the caller can fall back cleanly to Triton.
    """
    if not NATIVE_KDA_SM120:
        return False
    num_tokens = int(mixed_qkv.shape[0])
    batch = int(state_indices.shape[0])
    num_heads = int(A_log.shape[0])
    dim = 3 * num_heads * _HEAD_DIM
    if num_tokens == 0 or batch == 0:
        return True

    # Orientation: kernel expects conv_state oriented as [num_blocks, dim, state_len] via strides.
    cs = conv_state if conv_dim_first else conv_state.transpose(-1, -2)

    # Strict layout & alignment checks (fall back cleanly to Triton on any exotic layout).
    if (
        mixed_qkv.ndim != 2
        or mixed_qkv.shape[1] != dim
        or mixed_qkv.dtype != torch.bfloat16
        or mixed_qkv.stride(1) != 1
        or cs.ndim != 3
        or cs.dtype != torch.bfloat16
        or cs.shape[1] != dim
        or conv_weight.ndim != 2
        or conv_weight.shape != (dim, _CONV_WIDTH)
        or conv_weight.dtype not in (torch.float32, torch.bfloat16)
        or (conv_bias is not None and (conv_bias.dtype != torch.float32 or not conv_bias.is_contiguous()))
        or raw_g.ndim != 4
        or raw_g.shape != (1, num_tokens, num_heads, _HEAD_DIM)
        or raw_g.dtype != torch.bfloat16
        or raw_g.stride()[2:] != (_HEAD_DIM, 1)
        or raw_beta.ndim != 3
        or raw_beta.shape != (1, num_tokens, num_heads)
        or raw_beta.dtype != torch.bfloat16
        or raw_beta.stride(2) != 1
        or checkpoint_state.ndim != 4
        or checkpoint_state.shape[1:] != (num_heads, _HEAD_DIM, _HEAD_DIM)
        or checkpoint_state.dtype not in (torch.float32, torch.bfloat16)
        or checkpoint_state.stride(3) != 1
        or out.ndim != 4
        or out.shape != (1, num_tokens, num_heads, _HEAD_DIM)
        or out.dtype != torch.bfloat16
        or out.stride()[2:] != (_HEAD_DIM, 1)
        or not (1 <= spec_query_len <= _MAX_WINDOW)
    ):
        return False

    corr, kg = records.correction, records.key_gate
    if (
        corr.dtype != torch.float32
        or corr.stride(3) != 1
        or kg.dtype != torch.bfloat16
        or kg.stride(3) != 1
        or A_log.dtype != torch.float32
        or not A_log.is_contiguous()
        or dt_bias.dtype != torch.float32
        or not dt_bias.is_contiguous()
    ):
        return False

    # Vector load/store alignment checks (16B for float4 state & dt_bias; 8B for uint2 bf16x4)
    st_align = 16 if checkpoint_state.dtype == torch.float32 else 8
    st_es = checkpoint_state.element_size()
    if (
        not _is_aligned(checkpoint_state, st_align)
        or (checkpoint_state.stride(0) * st_es) % st_align != 0
        or (checkpoint_state.stride(1) * st_es) % st_align != 0
        or (checkpoint_state.stride(2) * st_es) % st_align != 0
        or not _is_aligned(dt_bias, 16)
        or not _is_aligned(raw_g, 8)
        or (raw_g.stride(1) * 2) % 8 != 0
        or not _is_aligned(kg, 8)
        or (kg.stride(0) * 2) % 8 != 0
        or (kg.stride(1) * 2) % 8 != 0
        or (kg.stride(2) * 2) % 8 != 0
    ):
        return False

    ext = _EXT_MOD if _EXT_MOD is not None else kda_ext()
    scratch = _get_conv_scratch(mixed_qkv.device, num_tokens, dim)
    ext.kda_recoverssm_verify_sm120(
        mixed_qkv,
        cs,
        conv_weight,
        conv_bias,
        scratch,
        raw_g,
        raw_beta,
        A_log,
        dt_bias,
        checkpoint_state,
        corr,
        kg,
        query_start_loc,
        state_indices,
        num_accepted_tokens,
        out,
        int(spec_query_len),
        float(lower_bound) if lower_bound is not None else 0.0,
        lower_bound is not None,
        int(null_block_id),
        bool(KDA_L2_EVICT_LAST),
    )
    return True


def sm120_recoverssm_commit(
    context: "KDARecoverSSMCommitContext",
    num_accepted_tokens: torch.Tensor,
    state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    request_indices: torch.Tensor | None = None,
    block_table: torch.Tensor | None = None,
    num_computed_tokens: torch.Tensor | None = None,
    mamba_block_size: int | None = None,
    null_block_id: int = _NULL_BLOCK_ID,
) -> bool:
    """Run native SM120 CUDA RecoverSSM commit (plan + 69-layer conv compact + 69-layer KDA fold).

    Returns True on success, or False if layout/alignment is unsupported (caller falls back to Triton).
    """
    if not NATIVE_KDA_SM120:
        return False
    state_ref = context.checkpoints[0]
    conv_ref = context.conv_states[0]
    corr_ref = context.correction_caches[0]
    kg_ref = context.kg_caches[0]

    _, num_heads, value_dim, key_dim = state_ref.shape
    if (
        value_dim != _HEAD_DIM
        or key_dim != _HEAD_DIM
        or conv_ref.dtype != torch.bfloat16
        or state_ref.dtype not in (torch.float32, torch.bfloat16)
        or corr_ref.dtype != torch.float32
        or kg_ref.dtype != torch.bfloat16
        or state_ref.stride(3) != 1
        or corr_ref.stride(3) != 1
        or kg_ref.stride(3) != 1
        or context.dt_bias.stride(2) != 1
        or not (1 <= context.spec_query_len <= _MAX_WINDOW)
        or not (1 <= context.conv_history_len <= 8)
    ):
        return False

    st_align = 16 if state_ref.dtype == torch.float32 else 8
    st_es = state_ref.element_size()
    if (
        (state_ref.stride(1) * st_es) % st_align != 0
        or (state_ref.stride(2) * st_es) % st_align != 0
        or not _is_aligned(context.dt_bias, 16)
        or (context.dt_bias.stride(0) * 4) % 16 != 0
        or (context.dt_bias.stride(1) * 4) % 16 != 0
        or (kg_ref.stride(1) * 2) % 8 != 0
        or (kg_ref.stride(2) * 2) % 8 != 0
    ):
        return False

    ext = _EXT_MOD if _EXT_MOD is not None else kda_ext()
    ext.kda_recoverssm_commit_sm120(
        context.conv_state_base_addrs,
        context.conv_state_block_strides,
        context.conv_state_dim_strides,
        context.conv_state_token_strides,
        int(conv_ref.shape[1]),
        int(context.conv_history_len),
        context.state_base_addrs,
        context.state_block_strides,
        context.correction_cache_base_addrs,
        context.correction_cache_block_strides,
        context.kg_cache_base_addrs,
        context.kg_cache_block_strides,
        context.A_log,
        context.dt_bias,
        num_accepted_tokens,
        request_indices,
        state_indices,
        query_start_loc,
        block_table,
        num_computed_tokens,
        int(mamba_block_size) if mamba_block_size is not None else 1,
        context.commit_lens,
        context.final_state_indices,
        context.boundary_state_indices,
        context.boundary_recovery_lens,
        int(state_ref.stride(1)),
        int(state_ref.stride(2)),
        int(corr_ref.stride(1)),
        int(corr_ref.stride(2)),
        int(kg_ref.stride(1)),
        int(kg_ref.stride(2)),
        state_ref.dtype == torch.float32,
        int(context.spec_query_len),
        float(context.lower_bound) if context.lower_bound is not None else 0.0,
        context.lower_bound is not None,
        int(null_block_id),
        bool(KDA_L2_EVICT_LAST),
    )
    return True


def try_sm120_rms_norm_gated_sigmoid(
    x: torch.Tensor,
    g: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    max_tokens: int = 16,
) -> bool:
    """In-place native SM120 RMSNorm + sigmoid gate for decode (`x` shape `[1, T, H, 128]`).

    Returns True if applied in-place to `x`, False if caller should run stock `self.o_norm(x, g)`.
    """
    if not (NATIVE_KDA_SM120 and KDA_NATIVE_ONORM):
        return False
    if (
        x.ndim != 4
        or x.shape[0] != 1
        or x.shape[3] != _HEAD_DIM
        or x.shape[1] == 0
        or x.shape[1] > max_tokens
        or x.dtype != torch.bfloat16
        or g.ndim != 3
        or g.shape != x.shape[1:]
        or g.dtype != torch.bfloat16
        or weight.ndim != 1
        or weight.shape[0] != _HEAD_DIM
        or weight.dtype not in (torch.bfloat16, torch.float32)
        or not weight.is_contiguous()
        or x.stride()[2:] != (_HEAD_DIM, 1)
        or g.stride()[1:] != (_HEAD_DIM, 1)
        or not _is_aligned(x, 8)
        or (x.stride(1) * 2) % 8 != 0
        or not _is_aligned(g, 8)
        or (g.stride(0) * 2) % 8 != 0
        or not _is_aligned(weight, 16 if weight.dtype == torch.float32 else 8)
    ):
        return False
    ext = _EXT_MOD if _EXT_MOD is not None else kda_ext()
    ext.kda_rms_norm_gated_sigmoid_sm120(x, g, weight, x, float(eps))
    return True
