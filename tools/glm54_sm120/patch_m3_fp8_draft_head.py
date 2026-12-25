#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Anchored, idempotent Wave M3 patcher: Online Per-Channel FP8 W8A8 for
DFlash2 dense linears + Target/Draft `ParallelLMHead` on SM120.

Eliminates the live C=1 profiler BF16 `cutlass_80_wmma_tensorop_bf16` hotspot
(`27.5 ms / 378 ms = 7.3%`, `~2.1 ms/step`) by quantizing unquantized BF16/FP16
weights online inside `process_weights_after_loading` to per-output-channel
FP8 E4M3 (`kFp8StaticChannelSym`) + dynamic per-token FP8 activations
(`kFp8DynamicTokenSym`) dispatched to native SM120 `CutlassFP8ScaledMMLinearKernel`
(`ops.cutlass_scaled_mm`, QMMA.16832) with a clean `torch._scaled_mm` fallback
(refusing silent W8A16 Marlin/Humming fallbacks).

Two independent opt-in toggles for clean A/B quality & acceptance testing:
  - `VLLM_MOET_GLM54_FP8_DRAFT_LINEARS=1`:
      Quantizes all unquantized dense `LinearBase` layers inside
      `DFlashQwen3ForCausalLM` / `DFlash2Qwen3ForCausalLM` (all 5 layers'
      `qkv_proj`, `o_proj`, `gate_up_proj`, `down_proj`,
      `attention_conv.kernel_projection`, `mlp_conv.kernel_projection`, plus
      `fc`, `candidate_selector.hidden_projection`, AND builds a single fused
      5-layer FP8 `_context_kv_proj` GEMM so `precompute_and_store_context_kv`
      never falls back to 5 redundant `qkv_proj` calls or BF16 `F.linear`).
      Saves ~1.92 GB VRAM (`3.84 GB -> 1.92 GB`) and cuts DFlash2 bandwidth 2x.
  - `VLLM_MOET_GLM54_FP8_LM_HEAD=1`:
      Quantizes `ParallelLMHead` online to per-channel FP8 W8A8 across both
      `UnquantizedEmbeddingMethod` (standard / draft heads) and
      `UnquantizedLinearMethod` (ModelOpt-excluded `lm_head`, e.g.,
      `Inferact/GLM-5.4-NVFP4`). Preserves `embed_tokens.weight` untouched when
      tied (`tie_word_embeddings=True`) and skips if `head_dtype == float32`.
      Because `DFlash2` shares `target_model.lm_head`, this accelerates both
      target sampling and `DFlash2.compute_candidates` while saving ~0.95 GB.

Optional tuning knobs:
  - `VLLM_MOET_GLM54_FP8_BACKEND=cutlass|torch` (default: `cutlass`)
  - `VLLM_MOET_GLM54_FP8_DRAFT_MIN_N=<int>` (default: `16`)
  - `VLLM_MOET_GLM54_FP8_DRAFT_MIN_K=<int>` (default: `64`)

Usage:
  python3 tools/glm54_sm120/patch_m3_fp8_draft_head.py --check [--vllm-root DIR]
  python3 tools/glm54_sm120/patch_m3_fp8_draft_head.py --apply [--vllm-root DIR]
"""
from __future__ import annotations

import argparse
import ast
import dataclasses
import os
import pathlib
import sys

MARKER_PREFIX = "[vllm-moet-glm54-m3-fp8-draft-head]"


@dataclasses.dataclass(frozen=True)
class Hunk:
    name: str
    old: str
    new: str


@dataclasses.dataclass(frozen=True)
class FilePatch:
    group: str
    rel_path: str
    marker: str
    hunks: tuple[Hunk, ...]


def discover_vllm_root(explicit: pathlib.Path | None = None) -> pathlib.Path:
    if explicit is not None:
        return explicit.resolve()
    env_root = os.environ.get("VLLM_ROOT") or os.environ.get("TQ_VLLM_ROOT")
    if env_root:
        return pathlib.Path(env_root).resolve()
    try:
        import vllm  # type: ignore[import-not-found]

        return pathlib.Path(vllm.__file__).resolve().parent
    except ImportError:
        for cand in (
            "/usr/local/lib/python3.14/dist-packages/vllm",
            "/usr/local/lib/python3.13/dist-packages/vllm",
            "/usr/local/lib/python3.12/dist-packages/vllm",
            "/usr/local/lib/python3.11/dist-packages/vllm",
        ):
            p = pathlib.Path(cand)
            if p.is_dir():
                return p
        raise RuntimeError(
            "Could not locate vLLM package root; pass --vllm-root or set VLLM_ROOT"
        ) from None


# ==============================================================================
# Patch 1: model_executor/layers/linear.py
#   - Shared `_MoetOnlineFp8PtpcLinearMethod` + `_moet_quantize_module_fp8_ptpc`
#   - Hook `UnquantizedLinearMethod.process_weights_after_loading` for
#     ModelOpt-excluded `ParallelLMHead` (`VLLM_MOET_GLM54_FP8_LM_HEAD=1`).
# ==============================================================================

_ONLINE_FP8_HELPER_CODE = f'''
# {MARKER_PREFIX}:online-fp8-ptpc-helper
_MOET_FP8_QUANT_CHUNK_ELEMS = 16 * 1024 * 1024


def _moet_fp8_env_enabled(var_name: str) -> bool:
    import os as _moet_os

    return _moet_os.environ.get(var_name, "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _moet_fp8_pad_to_16(
    x: torch.Tensor, dim: int, value: float = 0.0
) -> torch.Tensor:
    rem = x.shape[dim] % 16
    if rem == 0:
        return x
    pad_spec = [0] * (2 * x.dim())
    pad_spec[-(2 * dim + 1)] = 16 - rem
    return torch.nn.functional.pad(x, pad_spec, value=value)


class _MoetOnlineFp8PtpcLinearMethod(LinearMethodBase):
    """Online per-output-channel FP8 E4M3 + dynamic per-token FP8 W8A8 method.

    Dispatches to native SM120 `CutlassFP8ScaledMMLinearKernel`
    (`ops.cutlass_scaled_mm`) with an automatic `torch._scaled_mm` rowwise
    fallback, refusing silent W8A16 Marlin/Humming fallbacks.
    """

    supports_pre_processed_weights = True

    def __init__(
        self,
        *,
        weight_shape: tuple[int, int],
        orig_dtype: torch.dtype,
        weight_param_name: str = "weight",
        scale_param_name: str = "weight_scale",
        input_scale_name: str = "input_scale",
        input_scale_ub_name: str = "input_scale_ub",
    ) -> None:
        super().__init__()
        import os as _moet_os

        self.orig_dtype = orig_dtype
        self.out_dtype = orig_dtype
        self.input_dtype = orig_dtype
        self.logical_output_size = int(weight_shape[0])
        self.logical_input_size = int(weight_shape[1])
        self.weight_param_name = weight_param_name
        self.scale_param_name = scale_param_name
        self.input_scale_name = input_scale_name
        self.input_scale_ub_name = input_scale_ub_name
        self.fp8_linear = None
        self.backend_name = "torch_scaled_mm"

        prefer_backend = (
            _moet_os.environ.get("VLLM_MOET_GLM54_FP8_BACKEND", "cutlass")
            .strip()
            .lower()
        )
        if prefer_backend != "torch" and current_platform.is_cuda():
            try:
                from vllm.model_executor.kernels.linear import (
                    init_fp8_linear_kernel,
                )
                from vllm.model_executor.kernels.linear.scaled_mm import (
                    MarlinFP8ScaledMMLinearKernel,
                )
                from vllm.model_executor.kernels.linear.scaled_mm.humming import (
                    HummingFP8ScaledMMLinearKernel,
                )
                from vllm.model_executor.layers.quantization.utils.quant_utils import (
                    kFp8DynamicTokenSym,
                    kFp8StaticChannelSym,
                )

                kernel = init_fp8_linear_kernel(
                    activation_quant_key=kFp8DynamicTokenSym,
                    weight_quant_key=kFp8StaticChannelSym,
                    weight_shape=weight_shape,
                    input_dtype=orig_dtype,
                    out_dtype=orig_dtype,
                    module_name=self.__class__.__name__,
                )
                if not isinstance(
                    kernel,
                    (MarlinFP8ScaledMMLinearKernel, HummingFP8ScaledMMLinearKernel),
                ):
                    kernel.layer_param_names = (
                        weight_param_name,
                        scale_param_name,
                        input_scale_name,
                        input_scale_ub_name,
                    )
                    self.fp8_linear = kernel
                    self.backend_name = type(kernel).__name__
            except Exception as _exc:  # noqa: BLE001
                logger.warning_once(
                    "M3 online FP8 PTPC: falling back from init_fp8_linear_kernel "
                    "to torch._scaled_mm (%s)",
                    _exc,
                )
                self.fp8_linear = None

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        raise RuntimeError(
            "_MoetOnlineFp8PtpcLinearMethod is attached post-load only"
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if getattr(layer, "_moet_fp8_ptpc_processed", False):
            return
        if self.fp8_linear is not None:
            self.fp8_linear.process_weights_after_loading(layer)
        else:
            # Ensure (K, N) col-major weight is 16-aligned for torch._scaled_mm.
            from vllm.model_executor.utils import replace_parameter

            w = getattr(layer, self.weight_param_name)
            ws = getattr(layer, self.scale_param_name)
            pad_k = (16 - w.shape[0] % 16) % 16
            pad_n = (16 - w.shape[1] % 16) % 16
            if pad_k > 0 or pad_n > 0:
                w_pad = torch.nn.functional.pad(
                    w.t().contiguous(), (0, pad_k, 0, pad_n)
                ).t()
                replace_parameter(layer, self.weight_param_name, w_pad.data)
                if pad_n > 0 and ws.numel() > 1:
                    ws_pad = _moet_fp8_pad_to_16(
                        ws.reshape(-1), dim=0, value=1.0
                    ).view(-1, 1)
                    replace_parameter(layer, self.scale_param_name, ws_pad.data)
        layer._moet_fp8_ptpc_processed = True

    def _apply_torch_scaled_mm(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            get_fp8_min_max,
        )

        orig_shape = x.shape
        out_dtype = self.out_dtype
        x_2d = x.reshape(-1, x.shape[-1])
        if x_2d.dtype != out_dtype:
            x_2d = x_2d.to(out_dtype)

        w = getattr(layer, self.weight_param_name)
        ws = getattr(layer, self.scale_param_name)
        padded_k, padded_n = w.shape
        logical_n = self.logical_output_size
        pad_k = padded_k - x_2d.shape[1]
        pad_n = padded_n - logical_n

        if pad_k > 0:
            x_2d = _moet_fp8_pad_to_16(x_2d, dim=1, value=0.0)
        if pad_n > 0 and bias is not None:
            bias = _moet_fp8_pad_to_16(bias, dim=0, value=0.0)

        fp8_dtype = current_platform.fp8_dtype()
        try:
            from vllm import _custom_ops as _moet_ops

            x_q, x_s = _moet_ops.scaled_fp8_quant(
                x_2d.contiguous(),
                scale=None,
                use_per_token_if_dynamic=True,
            )
        except Exception:  # noqa: BLE001
            fp8_min, fp8_max = get_fp8_min_max()
            x_f = x_2d.to(torch.float32)
            x_s = (x_f.abs().amax(dim=-1, keepdim=True) / fp8_max).clamp_min(
                1.0 / (fp8_max * 512.0)
            )
            x_q = (x_f / x_s).clamp_(fp8_min, fp8_max).to(fp8_dtype).contiguous()

        scale_a = x_s.reshape(-1, 1)
        scale_b = ws.reshape(1, -1)
        out = torch._scaled_mm(
            x_q,
            w,
            scale_a=scale_a,
            scale_b=scale_b,
            out_dtype=out_dtype,
            bias=bias,
        )
        if isinstance(out, tuple):
            out = out[0]
        if pad_n > 0:
            out = out[..., :logical_n].contiguous()
        return out.view(*orig_shape[:-1], logical_n)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if envs.VLLM_BATCH_INVARIANT:
            from vllm.model_executor.kernels.linear import (
                fp8_scaled_mm_is_batch_invariant,
            )

            if self.fp8_linear is not None and fp8_scaled_mm_is_batch_invariant(
                self.fp8_linear
            ):
                return self.fp8_linear.apply_weights(layer, x, bias)
            w = getattr(layer, self.weight_param_name)
            ws = getattr(layer, self.scale_param_name)
            logical_n = self.logical_output_size
            logical_k = self.logical_input_size
            w_deq = (
                w[:logical_k, :logical_n].to(x.dtype)
                * ws[:logical_n].reshape(1, -1).to(x.dtype)
            )
            return torch.nn.functional.linear(x, w_deq.t(), bias)

        if self.fp8_linear is not None:
            if not isinstance(x, QuantizedActivation) and x.dtype != self.orig_dtype:
                x = x.to(self.orig_dtype)
            return self.fp8_linear.apply_weights(layer, x, bias)
        return self._apply_torch_scaled_mm(layer, x, bias)

    def embedding(
        self, layer: torch.nn.Module, input_: torch.Tensor
    ) -> torch.Tensor:
        return torch.nn.functional.embedding(input_, layer.weight)

    def tie_weights(
        self, layer: torch.nn.Module, embed_tokens: torch.nn.Module
    ) -> torch.nn.Module:
        layer._moet_fp8_tied_weight = True
        layer.weight = embed_tokens.weight
        return layer


def _moet_quantize_module_fp8_ptpc(
    layer: torch.nn.Module,
    *,
    keep_orig_weight: bool = False,
    min_n: int = 16,
    min_k: int = 64,
) -> bool:
    """Quantize an already-loaded BF16/FP16 linear or ParallelLMHead in place
    to per-output-channel FP8 E4M3 + dynamic per-token FP8 W8A8.

    Returns True if quantized, False if skipped (wrong dtype/device/shape or
    already quantized).
    """
    if getattr(layer, "_moet_fp8_ptpc_processed", False):
        return False
    if isinstance(
        getattr(layer, "quant_method", None), _MoetOnlineFp8PtpcLinearMethod
    ):
        return False
    weight = getattr(layer, "weight", None)
    if (
        not isinstance(weight, torch.Tensor)
        or weight.ndim != 2
        or weight.is_meta
        or not weight.is_cuda
        or weight.dtype not in (torch.bfloat16, torch.float16)
    ):
        return False
    n, k = int(weight.shape[0]), int(weight.shape[1])
    if n < min_n or k < min_k:
        return False
    if not current_platform.is_cuda():
        return False
    cap = current_platform.get_device_capability()
    if cap is not None and cap.to_int() < 89:
        return False

    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        amax_for_tp_weight_quant,
        get_fp8_min_max,
        weight_amax,
    )
    from vllm.model_executor.utils import replace_parameter
    from vllm.utils.torch_utils import set_default_torch_dtype

    orig_dtype = weight.dtype
    fp8_dtype = current_platform.fp8_dtype()
    fp8_min, fp8_max = get_fp8_min_max()

    with torch.no_grad():
        amax = weight_amax(weight, dim=-1, keepdim=True)
        tp_size = getattr(layer, "tp_size", 1)
        input_size = getattr(layer, "input_size", k)
        input_size_part = getattr(layer, "input_size_per_partition", k)
        in_sharded = tp_size > 1 and input_size != input_size_part
        amax = amax_for_tp_weight_quant(amax, in_sharded)

        fp8_max_t = torch.tensor(fp8_max, device=weight.device, dtype=torch.float32)
        weight_scale = (amax.to(torch.float32) / fp8_max_t).clamp_min(
            1.0 / (fp8_max * 512.0)
        )

        qweight = torch.empty((n, k), dtype=fp8_dtype, device=weight.device)
        chunk_rows = max(1, _MOET_FP8_QUANT_CHUNK_ELEMS // max(1, k))
        for start in range(0, n, chunk_rows):
            rows = slice(start, start + chunk_rows)
            qweight[rows] = (
                (weight[rows].to(torch.float32) / weight_scale[rows])
                .clamp_(fp8_min, fp8_max)
                .to(fp8_dtype)
            )
        # Column-major (K, N) view matching CutlassFP8ScaledMMLinearKernel & torch._scaled_mm
        qweight_t = qweight.t()

    if keep_orig_weight:
        w_name = "_moet_fp8_weight"
        s_name = "_moet_fp8_weight_scale"
        is_name = "_moet_fp8_input_scale"
        is_ub_name = "_moet_fp8_input_scale_ub"
    else:
        w_name = "weight"
        s_name = "weight_scale"
        is_name = "input_scale"
        is_ub_name = "input_scale_ub"

    with set_default_torch_dtype(orig_dtype):
        method = _MoetOnlineFp8PtpcLinearMethod(
            weight_shape=(n, k),
            orig_dtype=orig_dtype,
            weight_param_name=w_name,
            scale_param_name=s_name,
            input_scale_name=is_name,
            input_scale_ub_name=is_ub_name,
        )

    setattr(layer, is_name, None)
    layer.orig_dtype = orig_dtype
    layer.weight_block_size = None
    if keep_orig_weight:
        layer.register_parameter(
            w_name, torch.nn.Parameter(qweight_t.data, requires_grad=False)
        )
        layer.register_parameter(
            s_name, torch.nn.Parameter(weight_scale.data, requires_grad=False)
        )
    else:
        replace_parameter(layer, w_name, qweight_t.data)
        layer.processed_weight_dims = (0, 1)
        replace_parameter(layer, s_name, weight_scale.data)

    layer.quant_method = method
    method.process_weights_after_loading(layer)
    return True


def _moet_maybe_quantize_lm_head_fp8(layer: torch.nn.Module) -> bool:
    """Opt-in online per-channel FP8 W8A8 for ParallelLMHead
    (`VLLM_MOET_GLM54_FP8_LM_HEAD=1`)."""
    if not _moet_fp8_env_enabled("VLLM_MOET_GLM54_FP8_LM_HEAD"):
        return False
    config = get_current_vllm_config_or_none()
    head_dtype = (
        config.model_config.head_dtype
        if (config is not None and config.model_config is not None)
        else None
    )
    weight = getattr(layer, "weight", None)
    if (
        head_dtype is not None
        and isinstance(weight, torch.Tensor)
        and head_dtype != weight.dtype
    ):
        return False
    keep_orig = bool(getattr(layer, "_moet_fp8_tied_weight", False))
    n = int(weight.shape[0]) if isinstance(weight, torch.Tensor) and weight.ndim == 2 else 0
    k = int(weight.shape[1]) if isinstance(weight, torch.Tensor) and weight.ndim == 2 else 0
    ok = _moet_quantize_module_fp8_ptpc(layer, keep_orig_weight=keep_orig)
    if ok:
        backend = getattr(layer.quant_method, "backend_name", "unknown")
        logger.info_once(
            "M3 online FP8 PTPC lm_head enabled: quantized ParallelLMHead "
            "(%d x %d per rank, tied=%s, backend=%s)",
            n,
            k,
            keep_orig,
            backend,
        )
    return ok
'''

PATCH_LINEAR = FilePatch(
    group="fp8_draft_head",
    rel_path="model_executor/layers/linear.py",
    marker=f"{MARKER_PREFIX}:online-fp8-ptpc-helper",
    hunks=(
        Hunk(
            name="hook_unquantized_linear_lm_head_and_add_online_fp8_helper",
            old=(
                "        elif self._gemm_impl is cuda_unquantized_gemm:\n"
                "            maybe_use_skinny_gemm(layer)\n"
                "\n"
                "    def apply(\n"
                "        self,\n"
                "        layer: torch.nn.Module,\n"
                "        x: torch.Tensor,\n"
                "        bias: torch.Tensor | None = None,\n"
                "    ) -> torch.Tensor:\n"
                "        if envs.VLLM_BATCH_INVARIANT and (\n"
                "            current_platform.is_cuda_alike() or current_platform.is_xpu()\n"
                "        ):\n"
                "            return linear_batch_invariant(x, layer.weight, bias)\n"
                "        return self._gemm_impl(layer, x, layer.weight, bias)\n"
            ),
            new=(
                "        elif self._gemm_impl is cuda_unquantized_gemm:\n"
                "            from vllm.model_executor.layers.vocab_parallel_embedding import (\n"
                "                ParallelLMHead,\n"
                "            )\n"
                "\n"
                "            if isinstance(layer, ParallelLMHead) and _moet_maybe_quantize_lm_head_fp8(\n"
                "                layer\n"
                "            ):\n"
                "                return\n"
                "            maybe_use_skinny_gemm(layer)\n"
                "\n"
                "    def apply(\n"
                "        self,\n"
                "        layer: torch.nn.Module,\n"
                "        x: torch.Tensor,\n"
                "        bias: torch.Tensor | None = None,\n"
                "    ) -> torch.Tensor:\n"
                "        if envs.VLLM_BATCH_INVARIANT and (\n"
                "            current_platform.is_cuda_alike() or current_platform.is_xpu()\n"
                "        ):\n"
                "            return linear_batch_invariant(x, layer.weight, bias)\n"
                "        return self._gemm_impl(layer, x, layer.weight, bias)\n"
                + _ONLINE_FP8_HELPER_CODE
            ),
        ),
    ),
)


# ==============================================================================
# Patch 2: model_executor/layers/vocab_parallel_embedding.py
#   - Hook `UnquantizedEmbeddingMethod.process_weights_after_loading` for
#     `ParallelLMHead` (`VLLM_MOET_GLM54_FP8_LM_HEAD=1`).
#   - Mark tied heads in `ParallelLMHead.tie_weights` so tied `embed_tokens`
#     weights are never overwritten in place.
# ==============================================================================

PATCH_VOCAB_EMBED = FilePatch(
    group="fp8_draft_head",
    rel_path="model_executor/layers/vocab_parallel_embedding.py",
    marker=f"{MARKER_PREFIX}:fp8-lm-head",
    hunks=(
        Hunk(
            name="hook_unquantized_embedding_lm_head_fp8",
            old=(
                "        elif current_platform.is_cuda() and isinstance(layer, ParallelLMHead):\n"
                "            maybe_use_skinny_gemm(layer)\n"
            ),
            new=(
                "        elif current_platform.is_cuda() and isinstance(layer, ParallelLMHead):\n"
                f"            # {MARKER_PREFIX}:fp8-lm-head\n"
                "            from vllm.model_executor.layers.linear import (\n"
                "                _moet_maybe_quantize_lm_head_fp8,\n"
                "            )\n"
                "\n"
                "            if _moet_maybe_quantize_lm_head_fp8(layer):\n"
                "                return\n"
                "            maybe_use_skinny_gemm(layer)\n"
            ),
        ),
        Hunk(
            name="mark_tied_lm_head_for_online_fp8",
            old=(
                "    def tie_weights(self, embed_tokens: VocabParallelEmbedding):\n"
                '        """Tie the weights with word embeddings."""\n'
                "        return self.quant_method.tie_weights(self, embed_tokens)\n"
            ),
            new=(
                "    def tie_weights(self, embed_tokens: VocabParallelEmbedding):\n"
                '        """Tie the weights with word embeddings."""\n'
                "        self._moet_fp8_tied_weight = True\n"
                "        return self.quant_method.tie_weights(self, embed_tokens)\n"
            ),
        ),
    ),
)


# ==============================================================================
# Patch 3: model_executor/models/qwen3_dflash.py
#   - Hook `DFlashQwen3ForCausalLM.process_weights_after_loading` (inherited by
#     `DFlash2Qwen3ForCausalLM`) controlled by
#     `VLLM_MOET_GLM54_FP8_DRAFT_LINEARS=1`:
#       1) Build a single fused 5-layer FP8 `_context_kv_proj` from the raw
#          BF16 `qkv_proj` K/V slices BEFORE quantizing `qkv_proj` so
#          `precompute_and_store_context_kv` runs 1 native FP8 GEMM instead of
#          5 redundant `qkv_proj` GEMMs or BF16 `F.linear`.
#       2) Online-quantize all unquantized dense `LinearBase` layers inside
#          `self.model` (`qkv_proj`, `o_proj`, `gate_up_proj`, `down_proj`,
#          `attention_conv.kernel_projection`, `mlp_conv.kernel_projection`,
#          `fc`, `candidate_selector.hidden_projection`) to per-channel FP8
#          E4M3 + dynamic per-token FP8 activations (`CutlassFP8ScaledMM`).
#       3) Call `self.model._build_fused_kv_buffers()` (which leaves
#          `_fused_kv_weight = None` while populating `_k_norm_weights`, RoPE
#          metadata, and `_attn_layers`).
# ==============================================================================

PATCH_DFLASH = FilePatch(
    group="fp8_draft_head",
    rel_path="model_executor/models/qwen3_dflash.py",
    marker=f"{MARKER_PREFIX}:fp8-dflash-linears",
    hunks=(
        Hunk(
            name="quantize_dflash_dense_linears_and_fused_context_kv_fp8",
            old=(
                "    def process_weights_after_loading(self) -> None:\n"
                "        self.model._build_fused_kv_buffers()\n"
            ),
            new=(
                "    def _moet_quantize_draft_linears_fp8(self) -> None:\n"
                f"        # {MARKER_PREFIX}:fp8-dflash-linears\n"
                "        import os as _moet_os\n"
                "        from vllm.model_executor.layers.linear import (\n"
                "            LinearBase,\n"
                "            _moet_fp8_env_enabled,\n"
                "            _moet_quantize_module_fp8_ptpc,\n"
                "        )\n"
                "\n"
                '        if not _moet_fp8_env_enabled("VLLM_MOET_GLM54_FP8_DRAFT_LINEARS"):\n'
                "            return\n"
                "        if not current_platform.is_cuda():\n"
                "            return\n"
                '        min_n = int(_moet_os.environ.get("VLLM_MOET_GLM54_FP8_DRAFT_MIN_N", "16"))\n'
                '        min_k = int(_moet_os.environ.get("VLLM_MOET_GLM54_FP8_DRAFT_MIN_K", "64"))\n'
                "\n"
                "        quantized_count = 0\n"
                "        saved_bytes = 0\n"
                "        backend_used = None\n"
                "\n"
                "        # 1. Build a single fused 5-layer FP8 context K/V projection\n"
                "        #    from the raw BF16 qkv_proj slices BEFORE quantizing qkv_proj.\n"
                "        layers_attn = [layer.self_attn for layer in self.model.layers]\n"
                "        if (\n"
                "            self.model._context_kv_proj is None\n"
                "            and layers_attn\n"
                "            and _reads_raw_weights([a.qkv_proj for a in layers_attn])\n"
                "        ):\n"
                "            first_qkv = layers_attn[0].qkv_proj\n"
                "            first_w = first_qkv.weight\n"
                "            if (\n"
                "                first_w.is_cuda\n"
                "                and first_w.dtype in (torch.bfloat16, torch.float16)\n"
                "            ):\n"
                "                has_bias = first_qkv.bias is not None\n"
                "                kv_out = sum(2 * a.kv_size for a in layers_attn)\n"
                "                ctx_proj = ReplicatedLinear(\n"
                "                    int(first_w.shape[1]),\n"
                "                    kv_out,\n"
                "                    bias=has_bias,\n"
                "                    params_dtype=first_w.dtype,\n"
                "                    quant_config=None,\n"
                '                    prefix=maybe_prefix(first_qkv.prefix, "context_kv_fp8"),\n'
                "                    return_bias=False,\n"
                "                    disable_tp=True,\n"
                "                ).to(device=first_w.device)\n"
                "                with torch.no_grad():\n"
                "                    ctx_w = torch.cat(\n"
                "                        [a.qkv_proj.weight[a.q_size :] for a in layers_attn],\n"
                "                        dim=0,\n"
                "                    )\n"
                "                    ctx_proj.weight.data.copy_(ctx_w)\n"
                "                    if has_bias:\n"
                "                        ctx_b = torch.cat(\n"
                "                            [a.qkv_proj.bias[a.q_size :] for a in layers_attn],\n"
                "                            dim=0,\n"
                "                        )\n"
                "                        ctx_proj.bias.data.copy_(ctx_b)\n"
                "                if _moet_quantize_module_fp8_ptpc(\n"
                "                    ctx_proj, min_n=min_n, min_k=min_k\n"
                "                ):\n"
                "                    self.model._context_kv_proj = ctx_proj\n"
                "                    quantized_count += 1\n"
                '                    backend_used = getattr(ctx_proj.quant_method, "backend_name", backend_used)\n'
                "\n"
                "        # 2. Quantize all unquantized dense LinearBase layers in DFlash/DFlash2\n"
                "        #    (qkv_proj, o_proj, gate_up_proj, down_proj, conv kernel_projections,\n"
                "        #    fc, candidate_selector.hidden_projection).\n"
                "        ctx_proj_ref = self.model._context_kv_proj\n"
                "        for _name, mod in self.model.named_modules():\n"
                "            if mod is ctx_proj_ref or isinstance(mod, ParallelLMHead):\n"
                "                continue\n"
                "            if not isinstance(mod, LinearBase):\n"
                "                continue\n"
                "            if not isinstance(\n"
                '                getattr(mod, "quant_method", None), UnquantizedLinearMethod\n'
                "            ):\n"
                "                continue\n"
                '            w = getattr(mod, "weight", None)\n'
                "            orig_bytes = w.numel() * w.element_size() if isinstance(w, torch.Tensor) else 0\n"
                "            if _moet_quantize_module_fp8_ptpc(\n"
                "                mod, min_n=min_n, min_k=min_k\n"
                "            ):\n"
                "                quantized_count += 1\n"
                "                saved_bytes += orig_bytes // 2\n"
                '                backend_used = getattr(mod.quant_method, "backend_name", backend_used)\n'
                "\n"
                "        if quantized_count > 0:\n"
                "            logger.info_once(\n"
                '                "M3 online FP8 PTPC DFlash linears enabled: quantized %d modules "\n'
                '                "(fused_context_kv=%s, ~%.1f MiB VRAM saved per rank, backend=%s)",\n'
                "                quantized_count,\n"
                "                self.model._context_kv_proj is not None,\n"
                "                saved_bytes / (1024.0 * 1024.0),\n"
                '                backend_used or "unknown",\n'
                "            )\n"
                "\n"
                "    def process_weights_after_loading(self) -> None:\n"
                "        self._moet_quantize_draft_linears_fp8()\n"
                "        self.model._build_fused_kv_buffers()\n"
            ),
        ),
    ),
)

ALL_PATCHES: tuple[FilePatch, ...] = (
    PATCH_LINEAR,
    PATCH_VOCAB_EMBED,
    PATCH_DFLASH,
)


def _check_or_apply_file(
    vllm_root: pathlib.Path, fp: FilePatch, *, apply: bool
) -> str:
    path = vllm_root / fp.rel_path
    if not path.is_file():
        raise FileNotFoundError(f"Target vLLM file not found: {path}")
    src = path.read_text(encoding="utf-8")

    if fp.marker in src:
        # Verify every hunk's new text is actually present (fail-closed)
        for h in fp.hunks:
            if h.new not in src:
                raise RuntimeError(
                    f"[FAIL-CLOSED] {fp.rel_path}: marker {fp.marker!r} present, "
                    f"but hunk {h.name!r} does not match expected patched text!"
                )
        ast.parse(src, filename=str(path))
        return "already-patched"

    patched = src
    for h in fp.hunks:
        count = patched.count(h.old)
        if count != 1:
            raise RuntimeError(
                f"[FAIL-CLOSED] {fp.rel_path} hunk {h.name!r}: expected exactly 1 "
                f"occurrence of anchor, found {count}!"
            )
        patched = patched.replace(h.old, h.new, 1)

    if fp.marker not in patched:
        raise RuntimeError(
            f"[FAIL-CLOSED] {fp.rel_path}: marker {fp.marker!r} missing after apply!"
        )
    # Fail-closed syntax validation BEFORE touching disk
    ast.parse(patched, filename=str(path))

    if apply:
        path.write_text(patched, encoding="utf-8")
        return "patched"
    return "applicable"


def run(vllm_root: pathlib.Path, *, apply: bool) -> int:
    counts: dict[str, int] = {}
    mode = "apply" if apply else "check"
    for fp in ALL_PATCHES:
        status = _check_or_apply_file(vllm_root, fp, apply=apply)
        counts[status] = counts.get(status, 0) + 1
        print(f"[{mode}] {fp.rel_path}: {status}")
    summary = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
    print(f"patch_m3_fp8_draft_head ({mode}): {len(ALL_PATCHES)} files ({summary})")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=(
            "Anchored, idempotent Wave M3 patcher for online per-channel FP8 W8A8 "
            "on DFlash2 dense linears (VLLM_MOET_GLM54_FP8_DRAFT_LINEARS=1) and "
            "ParallelLMHead (VLLM_MOET_GLM54_FP8_LM_HEAD=1)."
        )
    )
    act = ap.add_mutually_exclusive_group(required=True)
    act.add_argument("--check", action="store_true", help="Verify anchors without writing")
    act.add_argument("--apply", action="store_true", help="Apply patches idempotently")
    ap.add_argument(
        "--vllm-root",
        type=pathlib.Path,
        default=None,
        help="Path to vllm package directory (auto-discovered if omitted)",
    )
    args = ap.parse_args(argv)
    vllm_root = discover_vllm_root(args.vllm_root)
    return run(vllm_root, apply=bool(args.apply))


if __name__ == "__main__":
    raise SystemExit(main())
