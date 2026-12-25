#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Hybrid MXFP8 + EXL3 quantization plugin (`@register_quantization_config("exl3")`)
for `GlmLoopForConditionalGeneration` / `GlmLoopForCausalLM` on SM120.

Key GLM-5.4 architectural properties handled cleanly:
  1. **Zero-duplication loop weight sharing**:
     Cycle-0 (`slots 26..53`) and Cycle-1 (`slots 54..81`) map to the same
     physical checkpoint layers (`L26..53`). `Exl3LoopTier.add_layer(phys_layer)`
     is idempotent and returns the single shared `Exl3LayerStore` backed by
     `Exl3Arena` (128 MiB exact power-of-2 slabs), guaranteeing 0 duplicated
     routed-expert bytes across loop cycles.
  2. **Pure-integer per-expert mixed K in {3, 4, 5, 6}**:
     Explicitly rejects fractional EXL3 widths (such as `2.5` or `3.5`) with an
     actionable `ValueError`, because SM120 MUL1 EXL3 cubins require integer
     trellis tile widths (`shape[2] == 16 * K`, `K in {3, 4, 5, 6}`).
  3. **Dual L2 Policy metadata**:
     Tags each execution slot as `"cycle0"` (L2-retain weight hints, because
     Cycle-1 re-reads the exact same physical experts 28 layers later) versus
     `"streaming"` (`L2::evict_first` weight hints for prelude `0..25`,
     Cycle-1 `54..81`, and coda `82..105` to protect KV cache in L2).
  4. **WIDE_MAX_ROWS envelope validation**:
     Fails closed whenever `max_num_seqs * (1 + spec_k) * 2 > wide_max_rows`
     across MTP3 (`K=3`) and DFlash2 (`K=5/7`) configurations.
"""
from __future__ import annotations

import dataclasses
import math
import os
import re
from typing import Any

try:
    import torch
except ImportError:  # pragma: no cover - pure-Python CLI / recipe generation
    torch = None  # type: ignore[assignment]

try:
    from tools.glm53_sm120.exl3_ckpt import Exl3Arena, Exl3Checkpoint, Exl3LayerStore
except ImportError:  # pragma: no cover - container /opt/exl3 path layout
    try:
        from exl3_ckpt import Exl3Arena, Exl3Checkpoint, Exl3LayerStore  # type: ignore[import-not-found]
    except ImportError:  # pragma: no cover
        Exl3Arena = None  # type: ignore[assignment]
        Exl3Checkpoint = None  # type: ignore[assignment]
        Exl3LayerStore = None  # type: ignore[assignment]

from tools.glm54_sm120.reentrant_pp2 import (
    GLM54_CODA_LAYERS,
    GLM54_LOOP_CYCLES,
    GLM54_LOOP_LAYERS,
    GLM54_PHYSICAL_LAYERS,
    GLM54_PRELUDE_LAYERS,
    effective_to_physical,
)

ALLOWED_INTEGER_K: frozenset[int] = frozenset({3, 4, 5, 6})
DEFAULT_SLAB_MB = 128
DEFAULT_WIDE_MAX_ROWS = 256
_LAYER_PREFIX_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def validate_integer_k(k: Any, *, context: str = "") -> int:
    """Validate that an EXL3 bit-width is a pure integer in {3, 4, 5, 6}.

    Rejects fractional widths (e.g. 2.5, 3.5) fail-closed with a clear error.
    """
    where = f" ({context})" if context else ""
    if isinstance(k, bool):
        raise ValueError(f"EXL3 bit-width K cannot be bool{where}")
    if isinstance(k, float):
        if not math.isfinite(k) or not k.is_integer():
            raise ValueError(
                f"Fractional EXL3 bit-width K={k!r} is unsupported on SM120{where}. "
                f"SM120 MUL1 EXL3 cubins require pure-integer K in {sorted(ALLOWED_INTEGER_K)}; "
                "use per-expert mixed integer K (e.g. K3/K4 or K4/K5) via "
                "tools/glm54_sm120/quantize_glm54_exl3.py instead of fractional 2.5/3.5 tiles."
            )
        k = int(k)
    if not isinstance(k, int):
        raise ValueError(
            f"EXL3 bit-width K must be an integer in {sorted(ALLOWED_INTEGER_K)}, got {k!r}{where}"
        )
    if k not in ALLOWED_INTEGER_K:
        raise ValueError(
            f"Unsupported EXL3 bit-width K={k}{where}; supported pure-integer widths are "
            f"{sorted(ALLOWED_INTEGER_K)}"
        )
    return k


def validate_trellis_shape_k(shape: tuple[int, ...], *, context: str = "") -> int:
    """Infer and strictly validate pure-integer K from a trellis tensor shape."""
    where = f" ({context})" if context else ""
    if len(shape) != 3 or shape[2] <= 0 or shape[2] % 16 != 0:
        raise ValueError(
            f"Invalid EXL3 trellis shape {shape!r}{where}: last dim must be a positive "
            f"multiple of 16 (16 * K with integer K in {sorted(ALLOWED_INTEGER_K)}); "
            "fractional 2.5/3.5 trellis tiles are rejected."
        )
    return validate_integer_k(shape[2] // 16, context=context)


def validate_wide_max_rows(
    *,
    max_num_seqs: int,
    spec_k: int,
    wide_max_rows: int = DEFAULT_WIDE_MAX_ROWS,
    spec_method: str = "dflash2",
) -> int:
    """Fail-closed EXL3 CUDA-graph WIDE row envelope check:
    `max_num_seqs * (1 + spec_k) * 2 <= wide_max_rows`."""
    if max_num_seqs <= 0:
        raise ValueError(f"max_num_seqs must be > 0, got {max_num_seqs}")
    if spec_k < 0:
        raise ValueError(f"spec_k must be >= 0, got {spec_k}")
    if wide_max_rows <= 0:
        raise ValueError(f"wide_max_rows must be > 0, got {wide_max_rows}")
    needed = max_num_seqs * (1 + spec_k) * 2
    if needed > wide_max_rows:
        max_safe = wide_max_rows // (2 * (1 + spec_k))
        raise ValueError(
            f"EXL3 WIDE_MAX_ROWS envelope exceeded for {spec_method} (K={spec_k}): "
            f"max_num_seqs={max_num_seqs} * (1 + {spec_k}) * 2 = {needed} > "
            f"WIDE_MAX_ROWS={wide_max_rows}. Set MAX_SEQS <= {max_safe}, lower K, "
            f"or raise WIDE_MAX_ROWS."
        )
    return needed


@dataclasses.dataclass(frozen=True)
class SlotL2Policy:
    effective_slot: int
    physical_layer: int
    region: str  # "prelude" | "cycle0" | "cycle1" | "coda" | "mtp"
    l2_hint: str  # "retain" (cycle0 reused by cycle1) | "evict_first" (streaming)


def slot_l2_policy(
    effective_slot: int,
    *,
    prelude: int = GLM54_PRELUDE_LAYERS,
    loop: int = GLM54_LOOP_LAYERS,
    cycles: int = GLM54_LOOP_CYCLES,
    coda: int = GLM54_CODA_LAYERS,
    is_mtp: bool = False,
) -> SlotL2Policy:
    """Dual L2 Policy metadata for GLM-5.4 loop execution on SM120.

    Cycle-0 slots (`26..53`) tag weight loads `"retain"` (normal / L2-keep) when
    the active expert footprint can benefit Cycle-1 reuse; prelude (`0..25`),
    Cycle-1 (`54..81`), coda (`82..105`), and MTP tag weight loads
    `"evict_first"` (`L2::evict_first`) to protect MLA KV cache lines in L2.
    """
    if is_mtp:
        return SlotL2Policy(
            effective_slot=effective_slot,
            physical_layer=GLM54_PHYSICAL_LAYERS,
            region="mtp",
            l2_hint="evict_first",
        )
    phys = effective_to_physical(
        effective_slot, prelude=prelude, loop=loop, cycles=cycles, coda=coda
    )
    if effective_slot < prelude:
        return SlotL2Policy(effective_slot, phys, "prelude", "evict_first")
    if effective_slot < prelude + loop:
        return SlotL2Policy(effective_slot, phys, "cycle0", "retain")
    if effective_slot < prelude + cycles * loop:
        return SlotL2Policy(effective_slot, phys, "cycle1", "evict_first")
    return SlotL2Policy(effective_slot, phys, "coda", "evict_first")


def resolve_physical_layer_from_prefix(prefix: str) -> tuple[int, int, bool]:
    """Return `(effective_slot, physical_layer, is_mtp)` from a vLLM module prefix."""
    is_mtp = ".mtp_block." in prefix or ".mtp." in prefix or prefix.startswith("mtp.")
    m = _LAYER_PREFIX_RE.search(prefix)
    if m is None:
        raise ValueError(f"Cannot resolve layer index from prefix {prefix!r}")
    slot = int(m.group(1))
    if is_mtp or slot == GLM54_PHYSICAL_LAYERS:
        return slot, GLM54_PHYSICAL_LAYERS, True
    return slot, effective_to_physical(slot), False


class Exl3LoopTier:
    """Loop-aware EXL3 routed-expert tier sharing ONE `Exl3LayerStore` per
    physical layer inside a single `Exl3Arena` (128 MiB power-of-2 slabs)."""

    def __init__(
        self,
        ckpt: Any,
        *,
        device: str = "cuda:0",
        tp: int = 4,
        rank: int = 0,
        slab_mb: int = DEFAULT_SLAB_MB,
        wide_max_rows: int = DEFAULT_WIDE_MAX_ROWS,
        verify_mul1: bool = True,
    ) -> None:
        if slab_mb < 0 or (slab_mb > 0 and (slab_mb & (slab_mb - 1)) != 0):
            raise ValueError(f"slab_mb must be 0 or a positive power of 2, got {slab_mb}")
        self.ckpt = (
            ckpt
            if not isinstance(ckpt, (str, os.PathLike))
            else Exl3Checkpoint(str(ckpt))
        )
        if torch is None:
            raise RuntimeError("Exl3LoopTier requires PyTorch")
        self.device = torch.device(device)
        self.tp = int(tp)
        self.rank = int(rank)
        self.wide_max_rows = int(wide_max_rows)
        self.verify_mul1 = bool(verify_mul1)
        self.arena = (
            Exl3Arena(self.device, slab_bytes=slab_mb * 1024 * 1024)
            if (slab_mb > 0 and Exl3Arena is not None)
            else None
        )
        self.stores: dict[int, Any] = {}
        self.slot_to_phys: dict[int, int] = {}
        self.slot_policies: dict[int, SlotL2Policy] = {}

    def add_layer(self, phys_layer: int) -> Any:
        """Idempotently load physical layer `phys_layer` into the shared `Exl3Arena`."""
        phys = int(phys_layer)
        if phys in self.stores:
            return self.stores[phys]
        meta = self.ckpt.layer_meta(phys)
        for e_idx, eb in enumerate(meta["expert_bits"]):
            validate_integer_k(eb, context=f"layer {phys} expert {e_idx}")
        store = Exl3LayerStore(
            self.ckpt,
            phys,
            self.device,
            tp=self.tp,
            rank=self.rank,
            arena=self.arena,
            verify_mul1=self.verify_mul1,
        )
        self.stores[phys] = store
        return store

    def bind_slot(self, effective_slot: int, *, is_mtp: bool = False) -> tuple[Any, SlotL2Policy]:
        """Bind an effective execution slot (e.g. Cycle-0 26 or Cycle-1 54) to
        its shared physical `Exl3LayerStore` and record its Dual L2 Policy."""
        pol = slot_l2_policy(effective_slot, is_mtp=is_mtp)
        store = self.add_layer(pol.physical_layer)
        self.slot_to_phys[effective_slot] = pol.physical_layer
        self.slot_policies[effective_slot] = pol
        return store, pol

    @property
    def num_physical_loaded(self) -> int:
        return len(self.stores)

    def total_weight_bytes(self) -> int:
        return sum(int(st.nbytes) for st in self.stores.values())


class Exl3Glm54QuantConfig:
    """Hybrid MXFP8 (dense/MLA/shared) + EXL3 (routed MoE) quantization config
    for GLM-5.4 (`GlmLoopForConditionalGeneration` / `GlmLoopForCausalLM`)."""

    def __init__(
        self,
        *,
        exl3_dir: str,
        default_bits: int = 4,
        allowed_bits: tuple[int, ...] = (3, 4, 5, 6),
        non_routed_quant: str = "modelopt_mxfp8",
        slab_mb: int = DEFAULT_SLAB_MB,
        wide_max_rows: int = DEFAULT_WIDE_MAX_ROWS,
        modules_to_not_convert: list[str] | None = None,
    ) -> None:
        self.exl3_dir = str(exl3_dir)
        self.default_bits = validate_integer_k(default_bits, context="default_bits")
        self.allowed_bits = tuple(
            validate_integer_k(b, context="allowed_bits") for b in allowed_bits
        )
        self.non_routed_quant = str(non_routed_quant)
        self.slab_mb = int(slab_mb)
        self.wide_max_rows = int(wide_max_rows)
        self.modules_to_not_convert = list(modules_to_not_convert or [])

    @classmethod
    def get_name(cls) -> str:
        return "exl3"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[Any]:
        if torch is None:
            return ["bfloat16", "float16"]
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 120

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return ["exl3_quant_config.json", "MIX.json"]

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "Exl3Glm54QuantConfig":
        exl3_dir = (
            config.get("exl3_dir")
            or os.environ.get("VLLM_TQ_EXL3_MOE", "").strip()
            or "/exl3ckpt"
        )
        default_bits = config.get("default_bits", 4)
        raw_allowed = config.get("allowed_bits", [3, 4, 5, 6])
        return cls(
            exl3_dir=exl3_dir,
            default_bits=default_bits,
            allowed_bits=tuple(raw_allowed),
            non_routed_quant=config.get("non_routed_quant", "modelopt_mxfp8"),
            slab_mb=int(config.get("slab_mb", os.environ.get("VLLM_TQ_EXL3_SLAB_MB", str(DEFAULT_SLAB_MB)))),
            wide_max_rows=int(
                config.get(
                    "wide_max_rows",
                    os.environ.get("VLLM_MOET_EXL3_WIDE_MAX_ROWS", str(DEFAULT_WIDE_MAX_ROWS)),
                )
            ),
            modules_to_not_convert=config.get("modules_to_not_convert"),
        )

    def is_routed_moe_prefix(self, prefix: str) -> bool:
        return "mlp.experts" in prefix

    def is_excluded(self, prefix: str) -> bool:
        return any(ex == prefix or prefix.endswith(ex) or ex in prefix for ex in self.modules_to_not_convert)

    def route_module(self, prefix: str) -> str:
        """Return which backend serves `prefix`: 'exl3_moe', 'bf16', or 'mxfp8'."""
        if self.is_routed_moe_prefix(prefix):
            return "exl3_moe"
        if self.is_excluded(prefix) or "visual." in prefix or "loop_damp_gates" in prefix:
            return "bf16"
        return self.non_routed_quant


def register_vllm_exl3_plugin() -> bool:
    """Register `@register_quantization_config("exl3")` inside a vLLM runtime.

    Returns True when registered with vLLM, False when imported outside vLLM
    (e.g. CPU-only unit tests).
    """
    try:
        from vllm.model_executor.layers.quantization import (  # type: ignore[import-not-found]
            QUANTIZATION_METHODS,
            register_quantization_config,
        )
        from vllm.model_executor.layers.quantization.base_config import (  # type: ignore[import-not-found]
            QuantizationConfig,
        )
        from vllm.model_executor.layers.quantization.modelopt import (  # type: ignore[import-not-found]
            ModelOptMxFp8Config,
        )
    except ImportError:
        return False

    if "exl3" in QUANTIZATION_METHODS:
        return True

    @register_quantization_config("exl3")
    class VllmExl3Glm54Config(QuantizationConfig):
        def __init__(self, inner: Exl3Glm54QuantConfig):
            super().__init__()
            self.inner = inner
            self._mxfp8 = ModelOptMxFp8Config(
                is_checkpoint_mxfp8_serialized=True,
                kv_cache_quant_method=None,
                exclude_modules=inner.modules_to_not_convert,
            )

        @classmethod
        def get_name(cls) -> str:
            return "exl3"

        @classmethod
        def get_supported_act_dtypes(cls) -> list[torch.dtype]:
            return Exl3Glm54QuantConfig.get_supported_act_dtypes()

        @classmethod
        def get_min_capability(cls) -> int:
            return Exl3Glm54QuantConfig.get_min_capability()

        @classmethod
        def get_config_filenames(cls) -> list[str]:
            return Exl3Glm54QuantConfig.get_config_filenames()

        @classmethod
        def from_config(cls, config: dict[str, Any]) -> "VllmExl3Glm54Config":
            return cls(Exl3Glm54QuantConfig.from_config(config))

        def get_quant_method(self, layer: torch.nn.Module, prefix: str):
            route = self.inner.route_module(prefix)
            if route == "exl3_moe":
                from vllm.model_executor.layers.fused_moe import (  # type: ignore[import-not-found]
                    FusedMoEMethodBase,
                )

                slot, phys, is_mtp = resolve_physical_layer_from_prefix(prefix)
                pol = slot_l2_policy(slot, is_mtp=is_mtp)

                class _BoundExl3MoE(FusedMoEMethodBase):
                    def __init__(self, moe_config, inner_cfg: Exl3Glm54QuantConfig):
                        super().__init__(moe_config)
                        self.inner_cfg = inner_cfg
                        self.phys_layer = phys
                        self.l2_policy = pol

                    def create_weights(self, layer, num_experts, hidden_size, intermediate_size_per_partition, params_dtype, **extra):
                        layer.num_experts = num_experts
                        layer.params_dtype = params_dtype

                    def get_fused_moe_quant_config(self, layer):
                        return None

                    def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
                        raise NotImplementedError("Attach Exl3LoopTier via process_weights_after_loading")

                return _BoundExl3MoE(layer.moe_config, self.inner)
            return self._mxfp8.get_quant_method(layer, prefix)

    return True
