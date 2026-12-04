# SPDX-License-Identifier: Apache-2.0
"""vLLM `@register_quantization_config("exl3")` plugin for Qwen4-35B-A3B on 1x RTX 5090.

Serves:
  - Routed MoE experts (trunk layers 0..39 + MTP layer 40) from an EXL3 MUL1 checkpoint via
    Exl3Qwen4MoETier (`exl3_moe_coop` CUDA-graph decode + `exl3_moe` prefill)
  - All 6-bpw dense Linears (GDN, QSA, QSA indexer, shared experts, lm_head, ViT, MTP dense) via
    Exl3Qwen4LinearMethod (`BC_LinearEXL3` decode + fused reconstruct prefill)
  - Small/unquantized modules (embed_tokens, PLE n-gram table in host RAM, hyper_connections,
    routers, in_proj_a/b, norms, conv1d) stay in native BF16/FP32.

Activated via `--quantization exl3` and `VLLM_MOET_EXL3_CKPT=/path/to/Qwen4-35B-A3B-exl3-...`.
"""
from __future__ import annotations

import os
from typing import Any

import torch

from .exl3_ckpt_qwen4 import Exl3Qwen4Checkpoint
from .exl3_qwen4_linear import build_exl3_linear_method_cls, resolve_exl3_shard_keys
from .exl3_qwen4_moe import Exl3Qwen4MoETier, build_exl3_moe_method_cls

_REGISTERED = False


def register_exl3_quant_config():
    global _REGISTERED
    if _REGISTERED:
        return
    from vllm.logger import init_logger
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
    from vllm.model_executor.layers.quantization import register_quantization_config
    from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        UnquantizedEmbeddingMethod,
    )

    from .sm120_ext import load_sm120_ext

    logger = init_logger(__name__)
    Exl3LinearMethod = build_exl3_linear_method_cls()
    Exl3MoEMethod = build_exl3_moe_method_cls()
    use_sm120_bf16 = os.environ.get("VLLM_MOET_QWEN4_SM120_BF16", "1") != "0"

    class Sm120FastBf16LinearMethod(UnquantizedLinearMethod):
        """Replaces cutlass_80_wmma / gemvx on tiny & skinny BF16 Linears (M <= 16) with
        SM120 zero-reg LDG.E.NA.128 warp-GEMV (~3-6x faster on HC up, router, in_proj_ba, shared_gate)."""

        def __init__(self):
            super().__init__()
            self._sm120 = load_sm120_ext()

        def apply(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            w = layer.weight
            if (
                x.dtype == torch.bfloat16
                and w.dtype == torch.bfloat16
                and w.ndim == 2
                and w.is_contiguous()
            ):
                x2d = x.reshape(-1, x.shape[-1])
                M, K = int(x2d.shape[0]), int(x2d.shape[1])
                N = int(w.shape[0])
                if 0 < M <= 32 and (K & 7) == 0 and ((N >= 1024 and K <= 2048) or (N <= 512 and K <= 4096)):
                    xc = x2d if x2d.is_contiguous() else x2d.contiguous()
                    y2d = torch.empty((M, N), dtype=torch.bfloat16, device=xc.device)
                    b = bias if (bias is not None and bias.dtype == torch.bfloat16 and bias.is_contiguous()) else None
                    self._sm120.qwen4_bf16_gemv_sm120(xc, w, b, y2d)
                    y = y2d.reshape(*x.shape[:-1], N)
                    if bias is not None and b is None:
                        y = y + bias
                    return y
            return super().apply(layer, x, bias)

    @register_quantization_config("exl3")
    class Exl3QuantConfig(QuantizationConfig):
        def __init__(self, ckpt_dir: str | None = None, num_trunk_layers: int = 40):
            super().__init__()
            self.ckpt_dir = (
                ckpt_dir
                or os.environ.get("VLLM_MOET_EXL3_CKPT", "").strip()
            )
            self.num_trunk_layers = int(num_trunk_layers)
            self._ckpt: Exl3Qwen4Checkpoint | None = None
            self._moe_tier: Exl3Qwen4MoETier | None = None
            self._dense_bytes: int = 0
            self._shared_linears: dict[str, Any] = {}

        def get_cached_linear(self, key: str):
            return self._shared_linears.get(key)

        def cache_linear(self, key: str, runner: Any) -> None:
            self._shared_linears[key] = runner

        @classmethod
        def get_name(cls) -> str:
            return "exl3"

        @classmethod
        def get_supported_act_dtypes(cls) -> list[torch.dtype]:
            return [torch.bfloat16, torch.float16]

        @classmethod
        def get_min_capability(cls) -> int:
            return 80

        @classmethod
        def get_config_filenames(cls) -> list[str]:
            return []

        @classmethod
        def from_config(cls, config: dict[str, Any]) -> "Exl3QuantConfig":
            ckpt_dir = config.get("exl3_ckpt_dir") or os.environ.get("VLLM_MOET_EXL3_CKPT", "").strip()
            return cls(ckpt_dir=ckpt_dir)

        def get_checkpoint(self) -> Exl3Qwen4Checkpoint:
            if self._ckpt is None:
                assert self.ckpt_dir and os.path.isdir(self.ckpt_dir), (
                    f"Exl3QuantConfig requires VLLM_MOET_EXL3_CKPT pointing to an EXL3 checkpoint dir, got {self.ckpt_dir!r}"
                )
                self._ckpt = Exl3Qwen4Checkpoint(self.ckpt_dir, num_trunk_layers=self.num_trunk_layers)
                logger.info(
                    "EXL3 checkpoint indexed: %s (%d linear keys, %d MoE layers)",
                    self.ckpt_dir, len(self._ckpt.linear_keys), len(self._ckpt.num_experts),
                )
            return self._ckpt

        def get_moe_tier(self) -> Exl3Qwen4MoETier:
            if self._moe_tier is None:
                dev = torch.device(f"cuda:{torch.cuda.current_device()}")
                act_limit = float(os.environ.get("VLLM_MOET_EXL3_ACT_LIMIT", "0"))
                self._moe_tier = Exl3Qwen4MoETier(self.get_checkpoint(), dev, act_limit=act_limit)
            return self._moe_tier

        def account_dense_bytes(self, nbytes: int) -> None:
            self._dense_bytes += nbytes

        def get_quant_method(self, layer: torch.nn.Module, prefix: str):
            ckpt = self.get_checkpoint()
            if isinstance(layer, RoutedExperts):
                return Exl3MoEMethod(self, layer.moe_config, prefix)

            if isinstance(layer, ParallelLMHead):
                if ckpt.has_linear("lm_head"):
                    return Exl3LinearMethod(self, prefix, ["lm_head"])
                return UnquantizedEmbeddingMethod()

            if isinstance(layer, LinearBase):
                out_sizes = getattr(layer, "output_partition_sizes", None) or [
                    getattr(layer, "output_size_per_partition", 0)
                ]
                shard_keys = resolve_exl3_shard_keys(
                    prefix, ckpt, list(out_sizes), num_trunk_layers=self.num_trunk_layers
                )
                if shard_keys is not None:
                    return Exl3LinearMethod(self, prefix, shard_keys)
                return Sm120FastBf16LinearMethod() if use_sm120_bf16 else UnquantizedLinearMethod()

            return None

    _REGISTERED = True
    return Exl3QuantConfig
