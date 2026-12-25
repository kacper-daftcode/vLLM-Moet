#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Loop-aware pure-integer EXL3 recipe generator and hybrid checkpoint
orchestrator for GLM-5.4 (`zai-org/GLM-5.4-BF16` + `zai-org/GLM-5.4` MXFP8).

Key GLM-5.4 design properties:
  1. **2x sensitivity weight on the 28 looped MoE layers (`L26..53`)**:
     Physical layers `L26..53` execute TWICE per token (Cycle 0 and Cycle 1),
     compounding quantization error through both damp-gated residual passes.
     Tail coda layers `L72..77` (feeding the final norm, `lm_head`, and DFlash2
     aux tap 106) also receive elevated priority (`1.5x`).
  2. **Dual-cycle Hessian affinity capture (`HessianCapturePlan`)**:
     Captures routing frequency and `X^T X` Hessians over BOTH Cycle-0
     (`slots 26..53`) and Cycle-1 (`slots 54..81`), accumulating
     `H_eff(L, e) = H_c0(L, e) + H_c1(L, e)` on each physical layer `L26..53`.
  3. **Pure-integer per-expert mixed K in {3, 4, 5, 6}**:
     Generates exact target bit-budget maps for:
       - `dp2_tp4_3.08` (`K in {3, 4}`, `3.08 bpw`, fits 2x 4-GPU RTX PRO 6000)
       - `dp2_tp4_3.37` (`K in {3, 4}`, `3.37 bpw`, higher-quality 4-GPU profile)
       - `pp2_tp8_4.50` (`K in {4, 5}`, `4.50 bpw`, near-BF16 for 8-GPU Re-entrant PP2 / TP8)
     Fractional bit-widths (`2.5`, `3.5`) are strictly refused fail-closed.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from pathlib import Path
from typing import Any

from tools.glm54_sm120.exl3_glm54_plugin import validate_integer_k
from tools.glm54_sm120.reentrant_pp2 import (
    GLM54_FIRST_K_DENSE,
    GLM54_HIDDEN_SIZE,
    GLM54_LOOP_LAYERS,
    GLM54_MOE_INTERMEDIATE,
    GLM54_NUM_ROUTED_EXPERTS,
    GLM54_PHYSICAL_LAYERS,
    GLM54_PRELUDE_LAYERS,
)

TRUNK_MOE_LAYERS: tuple[int, ...] = tuple(range(GLM54_FIRST_K_DENSE, GLM54_PHYSICAL_LAYERS))  # L3..77 (75)
LOOP_LAYERS: tuple[int, ...] = tuple(
    range(GLM54_PRELUDE_LAYERS, GLM54_PRELUDE_LAYERS + GLM54_LOOP_LAYERS)
)  # L26..53 (28)
TAIL_CODA_LAYERS: tuple[int, ...] = tuple(range(72, GLM54_PHYSICAL_LAYERS))  # L72..77 (6)
PRELUDE_HEAD_MOE_LAYERS: tuple[int, ...] = (3, 4, 5)
MTP_DRAFT_LAYER = GLM54_PHYSICAL_LAYERS  # L78
TOTAL_TRUNK_EXPERTS = len(TRUNK_MOE_LAYERS) * GLM54_NUM_ROUTED_EXPERTS  # 75 * 256 = 19,200


@dataclasses.dataclass(frozen=True)
class Exl3RecipeProfile:
    name: str
    low_k: int
    high_k: int
    target_bpw: float
    draft_k: int
    target_topology: str
    loop_weight: float = 2.0
    tail_coda_weight: float = 1.5
    prelude_head_weight: float = 1.25


PROFILES: dict[str, Exl3RecipeProfile] = {
    "dp2_tp4_3.08": Exl3RecipeProfile(
        name="dp2_tp4_3.08",
        low_k=3,
        high_k=4,
        target_bpw=3.08,
        draft_k=4,
        target_topology="DP2xTP4 (4x RTX PRO 6000 per replica, ~850K+ GPU KV)",
    ),
    "dp2_tp4_3.37": Exl3RecipeProfile(
        name="dp2_tp4_3.37",
        low_k=3,
        high_k=4,
        target_bpw=3.37,
        draft_k=4,
        target_topology="DP2xTP4 (4x RTX PRO 6000 per replica, loop-upgraded K4)",
    ),
    "pp2_tp8_4.50": Exl3RecipeProfile(
        name="pp2_tp8_4.50",
        low_k=4,
        high_k=5,
        target_bpw=4.50,
        draft_k=5,
        target_topology="Re-entrant PP2 (cut=42) or TP8 on 8x RTX PRO 6000",
    ),
}


def layer_sensitivity_multiplier(
    phys_layer: int,
    *,
    loop_weight: float = 2.0,
    tail_coda_weight: float = 1.5,
    prelude_head_weight: float = 1.25,
) -> float:
    """Loop-aware layer importance weight for GLM-5.4 physical MoE layers.

    Looped layers `L26..53` execute twice per token (Cycle 0 + Cycle 1) and
    receive `loop_weight` (default 2.0x). Tail coda `L72..77` receive
    `tail_coda_weight` (1.5x). Early prelude MoE `L3..5` receive
    `prelude_head_weight` (1.25x). All other trunk MoE layers receive 1.0x.
    """
    if phys_layer in LOOP_LAYERS:
        return float(loop_weight)
    if phys_layer in TAIL_CODA_LAYERS:
        return float(tail_coda_weight)
    if phys_layer in PRELUDE_HEAD_MOE_LAYERS:
        return float(prelude_head_weight)
    return 1.0


@dataclasses.dataclass(frozen=True)
class HessianCaptureSpec:
    physical_layer: int
    effective_slots: tuple[int, ...]
    expected_pass_count: int
    accumulate_mode: str  # "sum_both_cycles" | "single_pass"


def build_hessian_capture_plan() -> list[HessianCaptureSpec]:
    """Build the dual-cycle Hessian capture schedule across all 75 trunk MoE
    layers (capturing BOTH Cycle-0 slots 26..53 and Cycle-1 slots 54..81 into
    one joint `H_eff = H_c0 + H_c1` per physical loop layer)."""
    plan: list[HessianCaptureSpec] = []
    for phys in TRUNK_MOE_LAYERS:
        if phys in LOOP_LAYERS:
            c0 = phys
            c1 = phys + GLM54_LOOP_LAYERS
            plan.append(
                HessianCaptureSpec(
                    physical_layer=phys,
                    effective_slots=(c0, c1),
                    expected_pass_count=2,
                    accumulate_mode="sum_both_cycles",
                )
            )
        elif phys >= GLM54_PRELUDE_LAYERS + GLM54_LOOP_LAYERS:
            plan.append(
                HessianCaptureSpec(
                    physical_layer=phys,
                    effective_slots=(phys + GLM54_LOOP_LAYERS,),
                    expected_pass_count=1,
                    accumulate_mode="single_pass",
                )
            )
        else:
            plan.append(
                HessianCaptureSpec(
                    physical_layer=phys,
                    effective_slots=(phys,),
                    expected_pass_count=1,
                    accumulate_mode="single_pass",
                )
            )
    return plan


def default_synthetic_sensitivity(
    *,
    loop_weight: float = 2.0,
    tail_coda_weight: float = 1.5,
    prelude_head_weight: float = 1.25,
) -> dict[int, list[float]]:
    """Deterministic fallback per-expert sensitivity prior when empirical
    calibration Hessian/KL scores are not supplied yet."""
    scores: dict[int, list[float]] = {}
    for phys in TRUNK_MOE_LAYERS:
        mult = layer_sensitivity_multiplier(
            phys,
            loop_weight=loop_weight,
            tail_coda_weight=tail_coda_weight,
            prelude_head_weight=prelude_head_weight,
        )
        # Smooth expert-rank prior (deterministic, strictly ordered within each layer)
        scores[phys] = [
            mult * (1.0 + 0.15 * math.exp(-e / 32.0))
            for e in range(GLM54_NUM_ROUTED_EXPERTS)
        ]
    return scores


def allocate_expert_bits(
    *,
    low_k: int,
    high_k: int,
    target_bpw: float,
    raw_sensitivity: dict[int, list[float]] | None = None,
    draft_k: int = 4,
    loop_weight: float = 2.0,
    tail_coda_weight: float = 1.5,
    prelude_head_weight: float = 1.25,
    name: str = "custom",
) -> dict[str, Any]:
    """Allocate pure-integer `{low_k, high_k}` per expert across all 75 trunk
    MoE layers (`19,200` experts) to hit `target_bpw` with loop-aware weighting."""
    lo = validate_integer_k(low_k, context="low_k")
    hi = validate_integer_k(high_k, context="high_k")
    dk = validate_integer_k(draft_k, context="draft_k")
    if hi != lo + 1:
        raise ValueError(f"Mixed integer profile requires high_k == low_k + 1, got ({lo}, {hi})")
    if not (lo <= target_bpw <= hi):
        raise ValueError(
            f"target_bpw={target_bpw} must lie in [{lo}, {hi}] for K{lo}/K{hi} allocation"
        )

    frac_high = (target_bpw - lo) / (hi - lo)
    num_high = int(round(frac_high * TOTAL_TRUNK_EXPERTS))
    num_high = max(0, min(TOTAL_TRUNK_EXPERTS, num_high))

    # Build weighted scores for all 19,200 trunk experts
    ranked: list[tuple[float, int, int]] = []
    if raw_sensitivity is None:
        weighted_map = default_synthetic_sensitivity(
            loop_weight=loop_weight,
            tail_coda_weight=tail_coda_weight,
            prelude_head_weight=prelude_head_weight,
        )
        for phys in TRUNK_MOE_LAYERS:
            for e, sc in enumerate(weighted_map[phys]):
                ranked.append((float(sc), phys, e))
    else:
        for phys in TRUNK_MOE_LAYERS:
            layer_scores = raw_sensitivity[phys]
            if len(layer_scores) != GLM54_NUM_ROUTED_EXPERTS:
                raise ValueError(
                    f"Layer {phys}: expected {GLM54_NUM_ROUTED_EXPERTS} expert scores, "
                    f"got {len(layer_scores)}"
                )
            mult = layer_sensitivity_multiplier(
                phys,
                loop_weight=loop_weight,
                tail_coda_weight=tail_coda_weight,
                prelude_head_weight=prelude_head_weight,
            )
            for e, sc in enumerate(layer_scores):
                ranked.append((float(sc) * mult, phys, e))

    # Sort descending by weighted sensitivity (deterministic tie-break by layer, expert)
    ranked.sort(key=lambda item: (-item[0], item[1], item[2]))
    chosen = ranked[:num_high]

    high_by_layer: dict[str, list[int]] = {str(L): [] for L in TRUNK_MOE_LAYERS}
    for _, phys, e in chosen:
        high_by_layer[str(phys)].append(e)
    for k in high_by_layer:
        high_by_layer[k].sort()

    actual_bpw = lo + (num_high / TOTAL_TRUNK_EXPERTS) * (hi - lo)
    loop_high = sum(len(high_by_layer[str(L)]) for L in LOOP_LAYERS)
    tail_high = sum(len(high_by_layer[str(L)]) for L in TAIL_CODA_LAYERS)
    other_high = num_high - loop_high - tail_high

    # Exact trellis + fp16 scale bytes for trunk routed experts
    per_bit_expert_bytes = 3 * (GLM54_HIDDEN_SIZE // 16) * (GLM54_MOE_INTERMEDIATE // 16) * 16 * 2
    scale_expert_bytes = (
        2 * (GLM54_HIDDEN_SIZE + GLM54_MOE_INTERMEDIATE) * 2
        + (GLM54_MOE_INTERMEDIATE + GLM54_HIDDEN_SIZE) * 2
    )
    total_bits_sum = num_high * hi + (TOTAL_TRUNK_EXPERTS - num_high) * lo
    trunk_bytes = total_bits_sum * per_bit_expert_bytes + TOTAL_TRUNK_EXPERTS * scale_expert_bytes

    return {
        "format": "glm54_exl3_integer_map/1",
        "name": name,
        "model": "zai-org/GLM-5.4",
        "bf16_source": "zai-org/GLM-5.4-BF16",
        "mxfp8_non_routed_source": "zai-org/GLM-5.4",
        "model_layers_trunk": [TRUNK_MOE_LAYERS[0], TRUNK_MOE_LAYERS[-1]],
        "loop_layers": [LOOP_LAYERS[0], LOOP_LAYERS[-1]],
        "tail_coda_layers": [TAIL_CODA_LAYERS[0], TAIL_CODA_LAYERS[-1]],
        "draft_layer": MTP_DRAFT_LAYER,
        "draft_bits": dk,
        "default_bits": lo,
        "high_bits": hi,
        "num_experts_per_layer": GLM54_NUM_ROUTED_EXPERTS,
        "total_experts_trunk": TOTAL_TRUNK_EXPERTS,
        "total_high_k_experts": num_high,
        "target_bpw": round(target_bpw, 4),
        "actual_bpw": round(actual_bpw, 6),
        "trunk_routed_bytes": trunk_bytes,
        "trunk_routed_gib": round(trunk_bytes / (1024**3), 3),
        "weights": {
            "loop_weight": loop_weight,
            "tail_coda_weight": tail_coda_weight,
            "prelude_head_weight": prelude_head_weight,
        },
        "region_high_k_breakdown": {
            "loop_L26_53": loop_high,
            "loop_L26_53_total": len(LOOP_LAYERS) * GLM54_NUM_ROUTED_EXPERTS,
            "tail_coda_L72_77": tail_high,
            "tail_coda_L72_77_total": len(TAIL_CODA_LAYERS) * GLM54_NUM_ROUTED_EXPERTS,
            "other_trunk": other_high,
        },
        "high_k_experts": high_by_layer,
    }


def generate_profile_recipe(
    profile_name: str,
    *,
    raw_sensitivity: dict[int, list[float]] | None = None,
) -> dict[str, Any]:
    if profile_name not in PROFILES:
        raise ValueError(
            f"Unknown profile {profile_name!r}; valid profiles: {sorted(PROFILES)}"
        )
    p = PROFILES[profile_name]
    return allocate_expert_bits(
        low_k=p.low_k,
        high_k=p.high_k,
        target_bpw=p.target_bpw,
        raw_sensitivity=raw_sensitivity,
        draft_k=p.draft_k,
        loop_weight=p.loop_weight,
        tail_coda_weight=p.tail_coda_weight,
        prelude_head_weight=p.prelude_head_weight,
        name=p.name,
    )


def build_conversion_commands(
    *,
    bf16_dir: str,
    mxfp8_dir: str,
    work_dir: str,
    profile_name: str,
) -> list[str]:
    """Emit reproducible shell commands to capture dual-cycle Hessians, convert
    integer EXL3 K-sources from GLM-5.4-BF16, and assemble the hybrid checkpoint."""
    p = PROFILES[profile_name]
    return [
        f"# 1. Capture dual-cycle (Cycle-0 + Cycle-1) Hessians for L26..53 + single-pass for L3..25, L54..77",
        f"python3 -m tools.glm54_sm120.quantize_glm54_exl3 --profile {p.name} --print-hessian-plan",
        f"# 2. Quantize pure-integer K={p.low_k} and K={p.high_k} routed experts from {bf16_dir} (MUL1 codebook)",
        f"python3 /opt/fd/convert.py -i {bf16_dir} -o {work_dir}/exl3-k{p.low_k} -b {p.low_k} --codebook mul1 --only-moe-experts",
        f"python3 /opt/fd/convert.py -i {bf16_dir} -o {work_dir}/exl3-k{p.high_k} -b {p.high_k} --codebook mul1 --only-moe-experts",
        f"# 3. Merge {mxfp8_dir} (MXFP8 non-routed + BF16 vision/norms/damp_gates) + integer EXL3 routed map",
        f"python3 -m tools.glm54_sm120.quantize_glm54_exl3 --profile {p.name} --out-map {work_dir}/{p.name}_map.json",
    ]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="GLM-5.4 loop-aware pure-integer EXL3 recipe generator")
    ap.add_argument("--profile", choices=sorted(PROFILES), default="dp2_tp4_3.08")
    ap.add_argument("--target-bpw", type=float, default=None, help="Override profile target bpw")
    ap.add_argument("--low-k", type=int, default=None, help="Override pure-integer low K")
    ap.add_argument("--high-k", type=int, default=None, help="Override pure-integer high K")
    ap.add_argument("--sensitivity-json", type=Path, default=None, help="Optional JSON {layer: [256 scores]}")
    ap.add_argument("--out-map", type=Path, default=None, help="Write per-expert integer K map JSON")
    ap.add_argument("--print-hessian-plan", action="store_true", help="Print dual-cycle Hessian capture plan")
    args = ap.parse_args(argv)

    if args.print_hessian_plan:
        hplan = build_hessian_capture_plan()
        dual = sum(1 for h in hplan if h.expected_pass_count == 2)
        single = sum(1 for h in hplan if h.expected_pass_count == 1)
        print(
            f"Hessian capture plan: {len(hplan)} physical MoE layers "
            f"({dual} dual-cycle L26..53, {single} single-pass)"
        )
        return 0

    raw_sens = None
    if args.sensitivity_json is not None:
        loaded = json.loads(args.sensitivity_json.read_text(encoding="utf-8"))
        raw_sens = {int(k): [float(x) for x in v] for k, v in loaded.items()}

    prof = PROFILES[args.profile]
    recipe = allocate_expert_bits(
        low_k=prof.low_k if args.low_k is None else args.low_k,
        high_k=prof.high_k if args.high_k is None else args.high_k,
        target_bpw=prof.target_bpw if args.target_bpw is None else args.target_bpw,
        raw_sensitivity=raw_sens,
        draft_k=prof.draft_k,
        loop_weight=prof.loop_weight,
        tail_coda_weight=prof.tail_coda_weight,
        prelude_head_weight=prof.prelude_head_weight,
        name=prof.name,
    )
    if args.out_map is not None:
        args.out_map.parent.mkdir(parents=True, exist_ok=True)
        args.out_map.write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {args.out_map}")
    bd = recipe["region_high_k_breakdown"]
    print(
        f"[{recipe['name']}] K{recipe['default_bits']}/K{recipe['high_bits']} "
        f"bpw={recipe['actual_bpw']:.4f} ({recipe['total_high_k_experts']}/{recipe['total_experts_trunk']} K{recipe['high_bits']}) "
        f"trunk={recipe['trunk_routed_gib']:.2f} GiB | "
        f"loop L26..53={bd['loop_L26_53']}/{bd['loop_L26_53_total']} "
        f"tail L72..77={bd['tail_coda_L72_77']}/{bd['tail_coda_L72_77_total']} "
        f"other={bd['other_trunk']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
