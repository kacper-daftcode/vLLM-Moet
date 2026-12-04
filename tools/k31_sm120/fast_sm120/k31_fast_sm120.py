"""SM120 Blackwell fast ops for Kimi-K3.1-Pro on RTX PRO 6000 (sm_120 / sm_120a).

Provides:
  - bf16_gemv_sm120        : Blackwell LDG.E.256.EF streaming BF16 GEMV (1440-1540 GB/s, zero splitKreduce)
  - bf16_gemv_addmm_sm120  : Fused out += x @ w^T for TP8-sharded routed_expert_up_proj [896, 3584]
  - bf16_gemv_scatter_sm120: TP8-sharded routed_expert_down_proj [448, 7168] -> zeroed [M, 3584] in 1 launch
  - k31_topk16_sm120       : Register-resident 8-warp TopK-16 over E=896 (bit-exact order & weights)
  - k31_attn_res_sm120     : 2-barrier LDG.E.256/STG.E.256 AttnRes for H=7168 (2.5x faster than Triton, 0 diff)
  - b12x_moe_fused_k31     : Persistent 1-launch FC1+SiTU(4,25)+FC2 W4A8 kernel (0 bit-diffs vs b12x)

All ops are registered as torch.library.custom_op so they work cleanly with torch.compile and CUDA graphs.
"""
from __future__ import annotations

import functools
import importlib.util
import os
from pathlib import Path

import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_EXT_DIR = Path(os.environ.get("K31_FAST_SM120_EXT_DIR", str(_HERE / "ext")))

FAST_GEMV = os.environ.get("VLLM_MOET_K31_FAST_GEMV", "1") == "1"
FAST_TOPK = os.environ.get("VLLM_MOET_K31_FAST_TOPK", "1") == "1"
FAST_ATTN_RES = os.environ.get("VLLM_MOET_K31_FAST_ATTN_RES", "1") == "1"
SHARD_LATENT_PROJS = os.environ.get("VLLM_MOET_K31_SHARD_LATENT_PROJS", "1") == "1"
FUSED_MOE = os.environ.get("VLLM_MOET_K31_FUSED_MOE", "0") == "1"
GEMV_MAX_M = int(os.environ.get("VLLM_MOET_K31_FAST_GEMV_MAX_M", "8"))


def _load_prebuilt_or_jit(name: str, src: str, arch: str):
    build_dir = _EXT_DIR / name
    so_path = build_dir / f"{name}.so"
    if so_path.is_file():
        spec = importlib.util.spec_from_file_location(name, str(so_path))
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    from torch.utils.cpp_extension import load

    build_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TORCH_CUDA_ARCH_LIST"] = arch
    return load(
        name=name,
        sources=[str(_HERE / src)],
        extra_cuda_cflags=["-O3", "-std=c++20"],
        extra_cflags=["-O3", "-std=c++20"],
        build_directory=str(build_dir),
        verbose=False,
    )


@functools.lru_cache(maxsize=1)
def ops_ext():
    return _load_prebuilt_or_jit("k31_fast_ops_sm120", "k31_fast_ops_sm120.cu", "12.0")


@functools.lru_cache(maxsize=1)
def fused_moe_ext():
    return _load_prebuilt_or_jit("b12x_moe_fused_k31_sm120", "b12x_moe_fused_k31_sm120.cu", "12.0a")


# ---- torch.library custom ops (compile + CUDA graph safe) ------------------------------------------------------

@torch.library.custom_op("k31_fast::bf16_gemv", mutates_args=())
def _op_bf16_gemv(x: torch.Tensor, w: torch.Tensor, out_f32: bool) -> torch.Tensor:
    if ((x.data_ptr() & 31) == 0 and (w.data_ptr() & 31) == 0
            and (x.stride(0) & 15) == 0 and x.stride(1) == 1 and w.is_contiguous()):
        return ops_ext().bf16_gemv_sm120(x, w, out_f32)
    if out_f32:
        return torch.mm(x, w.T, out_dtype=torch.float32)
    return F.linear(x, w)


@_op_bf16_gemv.register_fake
def _op_bf16_gemv_fake(x: torch.Tensor, w: torch.Tensor, out_f32: bool) -> torch.Tensor:
    return x.new_empty((x.shape[0], w.shape[0]), dtype=torch.float32 if out_f32 else torch.bfloat16)


@torch.library.custom_op("k31_fast::bf16_gemv_addmm", mutates_args=("out",))
def _op_bf16_gemv_addmm(out: torch.Tensor, x: torch.Tensor, w: torch.Tensor) -> None:
    if ((x.data_ptr() & 31) == 0 and (w.data_ptr() & 31) == 0
            and (x.stride(0) & 15) == 0 and x.stride(1) == 1 and w.is_contiguous() and out.stride(1) == 1):
        ops_ext().bf16_gemv_addmm_sm120(out, x, w)
    else:
        out.addmm_(x, w.t())


@_op_bf16_gemv_addmm.register_fake
def _op_bf16_gemv_addmm_fake(out: torch.Tensor, x: torch.Tensor, w: torch.Tensor) -> None:
    return None


@torch.library.custom_op("k31_fast::bf16_gemv_scatter", mutates_args=())
def _op_bf16_gemv_scatter(x: torch.Tensor, w: torch.Tensor, tp_rank: int, tp_size: int) -> torch.Tensor:
    if ((x.data_ptr() & 31) == 0 and (w.data_ptr() & 31) == 0
            and (x.stride(0) & 15) == 0 and x.stride(1) == 1 and w.is_contiguous()):
        return ops_ext().bf16_gemv_scatter_sm120(x, w, tp_rank, tp_size)
    n_shard = w.shape[0]
    out = x.new_zeros((x.shape[0], n_shard * tp_size))
    out[:, tp_rank * n_shard:(tp_rank + 1) * n_shard] = F.linear(x, w)
    return out


@_op_bf16_gemv_scatter.register_fake
def _op_bf16_gemv_scatter_fake(x: torch.Tensor, w: torch.Tensor, tp_rank: int, tp_size: int) -> torch.Tensor:
    return x.new_empty((x.shape[0], w.shape[0] * tp_size), dtype=torch.bfloat16)


@torch.library.custom_op("k31_fast::topk16", mutates_args=())
def _op_topk16(
    logits: torch.Tensor,
    bias: torch.Tensor | None,
    routed_scaling: float,
    renormalize: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not logits.is_contiguous():
        logits = logits.contiguous()
    return ops_ext().k31_topk16_sm120(logits, bias, float(routed_scaling), bool(renormalize))


@_op_topk16.register_fake
def _op_topk16_fake(
    logits: torch.Tensor,
    bias: torch.Tensor | None,
    routed_scaling: float,
    renormalize: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    m = logits.shape[0]
    return (
        logits.new_empty((m, 16), dtype=torch.float32),
        logits.new_empty((m, 16), dtype=torch.int32),
    )


@torch.library.custom_op("k31_fast::attn_res", mutates_args=("prefix", "blocks"))
def _op_attn_res(
    prefix: torch.Tensor,
    delta: torch.Tensor | None,
    blocks: torch.Tensor,
    norm_w: torch.Tensor,
    qk_w: torch.Tensor,
    out_norm_w: torch.Tensor | None,
    num_blocks: int,
    block_write_idx: int,
    eps: float,
    out_norm_eps: float,
) -> torch.Tensor:
    return ops_ext().k31_attn_res_sm120(
        prefix, delta, blocks, norm_w, qk_w, out_norm_w,
        int(num_blocks), int(block_write_idx), float(eps), float(out_norm_eps),
    )


@_op_attn_res.register_fake
def _op_attn_res_fake(
    prefix: torch.Tensor,
    delta: torch.Tensor | None,
    blocks: torch.Tensor,
    norm_w: torch.Tensor,
    qk_w: torch.Tensor,
    out_norm_w: torch.Tensor | None,
    num_blocks: int,
    block_write_idx: int,
    eps: float,
    out_norm_eps: float,
) -> torch.Tensor:
    return torch.empty_like(prefix)


# ---- Public fast-path entrypoints called from patched vLLM sites ----------------------------------------------

def try_bf16_gemv(x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor | None, out_f32: bool = False) -> torch.Tensor | None:
    if not FAST_GEMV or bias is not None:
        return None
    if (x.ndim != 2 or w.ndim != 2 or not x.is_cuda or not w.is_cuda
            or x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16):
        return None
    m, k = x.shape[0], x.shape[1]
    n = w.shape[0]
    if m < 1 or m > GEMV_MAX_M or n < 256 or k != w.shape[1] or (k & 15) != 0:
        return None
    if x.stride(1) != 1 or (x.stride(0) & 15) != 0 or not w.is_contiguous():
        return None
    return torch.ops.k31_fast.bf16_gemv(x, w, out_f32)


def try_bf16_gemv_addmm(out: torch.Tensor, x: torch.Tensor, w: torch.Tensor) -> bool:
    if not FAST_GEMV:
        return False
    if (x.ndim != 2 or w.ndim != 2 or out.ndim != 2
            or not x.is_cuda or not w.is_cuda or not out.is_cuda
            or x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16 or out.dtype != torch.bfloat16):
        return False
    m, k = x.shape[0], x.shape[1]
    if m < 1 or m > GEMV_MAX_M or k != w.shape[1] or (k & 15) != 0:
        return False
    if x.stride(1) != 1 or (x.stride(0) & 15) != 0 or not w.is_contiguous() or out.stride(1) != 1:
        return False
    torch.ops.k31_fast.bf16_gemv_addmm(out, x, w)
    return True


def bf16_gemv_scatter(x: torch.Tensor, w: torch.Tensor, tp_rank: int, tp_size: int) -> torch.Tensor:
    return torch.ops.k31_fast.bf16_gemv_scatter(x, w, int(tp_rank), int(tp_size))


def try_topk16(
    logits: torch.Tensor,
    topk: int,
    renormalize: bool,
    bias: torch.Tensor | None,
    num_expert_group: int,
    topk_group: int,
    scoring_func: str,
    routed_scaling_factor: float,
    is_padding: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if not FAST_TOPK or is_padding is not None:
        return None
    if (topk != 16 or scoring_func != "sigmoid" or num_expert_group > 1 or topk_group > 1
            or not logits.is_cuda or logits.dtype != torch.float32 or logits.ndim != 2):
        return None
    m, e = logits.shape[0], logits.shape[1]
    if m < 1 or m > 16 or e > 1024:
        return None
    if bias is not None and (not bias.is_cuda or bias.dtype != torch.float32 or not bias.is_contiguous()):
        return None
    return torch.ops.k31_fast.topk16(logits, bias, float(routed_scaling_factor), bool(renormalize))


def try_attn_res(
    prefix: torch.Tensor,
    delta: torch.Tensor | None,
    blocks: torch.Tensor,
    norm_weight: torch.Tensor,
    qk_weight: torch.Tensor,
    output_norm_weight: torch.Tensor | None,
    num_blocks: int,
    block_write_idx: int,
    eps: float,
    output_norm_eps: float,
) -> torch.Tensor | None:
    if not FAST_ATTN_RES:
        return None
    if (not prefix.is_cuda or prefix.dtype != torch.bfloat16 or prefix.ndim != 2
            or prefix.shape[1] != 7168 or prefix.shape[0] < 1 or prefix.shape[0] > 16
            or not (0 <= num_blocks <= 8)):
        return None
    if ((prefix.stride(0) & 15) != 0
            or (delta is not None and (delta.dtype != torch.bfloat16 or (delta.stride(0) & 15) != 0))
            or blocks.dtype != torch.bfloat16 or (blocks.stride(0) & 15) != 0 or (blocks.stride(1) & 15) != 0
            or norm_weight.dtype != torch.bfloat16 or qk_weight.dtype != torch.bfloat16
            or (output_norm_weight is not None and output_norm_weight.dtype != torch.bfloat16)):
        return None
    return torch.ops.k31_fast.attn_res(
        prefix, delta, blocks, norm_weight, qk_weight, output_norm_weight,
        int(num_blocks), int(block_write_idx), float(eps), float(output_norm_eps),
    )


# ---- Persistent fused MoE runner for _Compact in vllm_moet_k31_cpu_tier.py ------------------------------------

class FusedMoeK31Runner:
    """Drop-in replacement for b12x launch_w4a8_compact_micro(activation='situ') in decode (T <= 8)."""

    def __init__(self, device: torch.device):
        self.ext = fused_moe_ext()
        self.ctrl = torch.empty(self.ext.ctrl_ints(), dtype=torch.int32, device=device)
        self.ext.ctrl_init(self.ctrl)
        # [vllm-moet] k31 r9 core (Patch A)
        self.max_experts = int(self.ext.max_expert_ids()) if hasattr(self.ext, "max_expert_ids") else 352
        self.ctas_per_sm = int(os.environ.get("VLLM_MOET_K31_FUSED_MOE_CTAS", "2"))
        self.pf_depth = int(os.environ.get("VLLM_MOET_K31_FUSED_MOE_PF", "0"))

    def launch(self, CM, scratch: torch.Tensor, T: int, x: torch.Tensor, ids: torch.Tensor,
               weights: torch.Tensor, W, ones: torch.Tensor, one: torch.Tensor,
               fast_math: bool, quantize=None) -> torch.Tensor:
        K, N, TOPK = 3584, 384, 16
        layout = CM._layout(T, TOPK, K, N)
        def region(name, dtype, shape):
            o, sz = layout[name]
            return scratch[o:o + sz].view(dtype).view(*shape)
        a_val = region("a_values", torch.uint8, (T, K))
        a_sf = region("a_scales", torch.uint8, (T, K // 32))
        a_mma = region("a_mma_scales", torch.uint8, (layout["a_mma_scales"][1],))
        proj = region("projections", torch.bfloat16, (T * TOPK, 2 * N))
        inter = region("intermediate", torch.uint8, (layout["intermediate"][1],))
        out = region("route_output", torch.bfloat16, (T * TOPK, K))
        if quantize is not None:
            quantize(x, a_val, a_sf, a_mma)
        else:
            from b12x._lib.quant.mxfp8_rows import quantize_mxfp8_rows_cute
            quantize_mxfp8_rows_cute(x, a_val, a_sf, a_mma, expected_m=T)
        self.ext.moe_fused_k31(
            a_val, a_sf, W.w13, W.w13s, proj, inter, W.w2, W.w2s,
            ids.reshape(-1), weights.reshape(-1), ones, one, ones, one,
            out, self.ctrl, T * TOPK, TOPK, T * TOPK,
            self.ctas_per_sm, self.pf_depth, bool(fast_math), 1024,
        )
        return out
