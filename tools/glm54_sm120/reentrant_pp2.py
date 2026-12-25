#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Re-entrant Loop-PP2 (cut=42) stage planner, cyclic schedule, proof verifier,
and VRAM/KV capacity calculator for GLM-5.4 on 8x RTX PRO 6000 (sm_120).

Why Re-entrant Loop-PP2 (cut=42) beats upstream PP2 (54, 52):
  Upstream PR #77220 cuts at region boundaries (26, 54, 82). With PP=2, cutting
  at slot 54 puts Cycle 0 on Stage 0 and Cycle 1 on Stage 1, forcing Stage 1 to:
    - duplicate all 28 looped MoE layers (L26..53 -> 106 physical layers total!),
    - replicate all 28 Cycle-0 full-attention KV caches on Stage 1, and
    - relay 28 layers of Cycle-0 KV rows + 7 Top-K buffers across P2P every step.

  Re-entrant Loop-PP2 splits the 78 physical layers ONCE at physical layer 42:
    Stage 0 (S0): physical L0..41  (42 physical layers; 58 effective slots)
    Stage 1 (S1): physical L42..77 (36 physical layers; 48 effective slots) + DFlash2 / MTP

  Cyclic 4-phase schedule per forward pass:
    Phase 0 (S0): slots  0..41   (prelude 0..25 + Cycle-0 lower 26..41)
                  -> hop 1 (S0->S1): hidden_states, cycle0_input, beta0
    Phase 1 (S1): slots 42..53   (Cycle-0 upper 42..53 -> commit Cycle 0, compute
                  beta1, stash (cycle1_input, beta1) locally on S1)
                  -> hop 2 (S1->S0): hidden_states
    Phase 2 (S0): slots 54..69   (Cycle-1 lower, reusing local L26..41 + local KV 26..41)
                  -> hop 3 (S0->S1): hidden_states
    Phase 3 (S1): slots 70..81   (Cycle-1 upper, reusing local L42..53 + local KV 42..53
                  -> commit Cycle 1 with local (cycle1_input, beta1))
                  + slots 82..105 (Coda L54..77, all 5 DFlash2 taps [82,88,94,100,106])
                  + final norm + lm_head + DFlash2

  Mathematical invariants verified for cut=42:
    1. 0 duplicated physical layers (78 total, NOT 106).
    2. 0 duplicated Cycle-0 KV caches (every Cycle-1 slot runs on the stage that
       owns its paired Cycle-0 KV cache).
    3. 0 cross-stage Top-K anchor relays (physical layer 42 is a "full" indexer
       anchor, so anchors {26,30,34,38} stay on S0 and {42,46,50} stay on S1).
    4. 0 cross-stage DFlash2 aux hidden-state relays (all 5 taps [82,88,94,100,106]
       lie on S1).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from typing import Any, Callable

# Verified zai-org/GLM-5.4 physical & expanded geometry (PR #77220 / HF config.json)
GLM54_PRELUDE_LAYERS = 26
GLM54_LOOP_LAYERS = 28
GLM54_LOOP_CYCLES = 2
GLM54_CODA_LAYERS = 24
GLM54_PHYSICAL_LAYERS = GLM54_PRELUDE_LAYERS + GLM54_LOOP_LAYERS + GLM54_CODA_LAYERS  # 78
GLM54_EFFECTIVE_LAYERS = (
    GLM54_PRELUDE_LAYERS + GLM54_LOOP_CYCLES * GLM54_LOOP_LAYERS + GLM54_CODA_LAYERS
)  # 106
GLM54_FIRST_K_DENSE = 3
GLM54_HIDDEN_SIZE = 6144
GLM54_MOE_INTERMEDIATE = 2048
GLM54_DENSE_INTERMEDIATE = 12288
GLM54_NUM_ROUTED_EXPERTS = 256
GLM54_SWA_WINDOW = 128
GLM54_INDEX_TOPK = 2048
GLM54_DFLASH2_TAPS: tuple[int, ...] = (82, 88, 94, 100, 106)
GLM54_FULL_INDEXER_PHYSICAL: tuple[int, ...] = (
    0, 1, 2, 6, 10, 14, 18, 22,
    26, 30, 34, 38, 42, 46, 50,
    54, 58, 62, 66, 70, 74,
)
GLM54_INDEXER_TYPES: tuple[str, ...] = tuple(
    "full" if i in GLM54_FULL_INDEXER_PHYSICAL else "shared"
    for i in range(GLM54_PHYSICAL_LAYERS)
)
GLM54_FP32_EPS = float(math.ldexp(1.0, -23))  # torch.finfo(torch.float32).eps = 1.1920928955078125e-07


def effective_to_physical(
    slot: int,
    *,
    prelude: int = GLM54_PRELUDE_LAYERS,
    loop: int = GLM54_LOOP_LAYERS,
    cycles: int = GLM54_LOOP_CYCLES,
    coda: int = GLM54_CODA_LAYERS,
) -> int:
    effective = prelude + cycles * loop + coda
    if not (0 <= slot < effective):
        raise ValueError(f"slot {slot} out of range 0..{effective - 1}")
    if slot < prelude:
        return slot
    first_coda = prelude + cycles * loop
    if slot < first_coda:
        return prelude + (slot - prelude) % loop
    return slot - (cycles - 1) * loop


def expanded_index_topk_pattern(
    indexer_types: tuple[str, ...] = GLM54_INDEXER_TYPES,
    *,
    prelude: int = GLM54_PRELUDE_LAYERS,
    loop: int = GLM54_LOOP_LAYERS,
    cycles: int = GLM54_LOOP_CYCLES,
) -> str:
    physical = "".join("F" if t == "full" else "S" for t in indexer_types)
    first_loop_end = prelude + loop
    coda_shift = (cycles - 1) * loop
    return physical[:first_loop_end] + "S" * coda_shift + physical[first_loop_end:]


def slot_topk_anchor(
    slot: int,
    indexer_types: tuple[str, ...] = GLM54_INDEXER_TYPES,
    *,
    prelude: int = GLM54_PRELUDE_LAYERS,
    loop: int = GLM54_LOOP_LAYERS,
    cycles: int = GLM54_LOOP_CYCLES,
) -> int:
    """Effective slot id of the indexer anchor providing Top-K for `slot`."""
    pattern = expanded_index_topk_pattern(
        indexer_types, prelude=prelude, loop=loop, cycles=cycles
    )
    first_coda = prelude + cycles * loop
    if prelude + loop <= slot < first_coda:
        # Later-cycle slot reuses its paired cycle-0 slot's anchor.
        src = prelude + (slot - prelude) % loop
    else:
        src = slot
    while src >= 0 and pattern[src] != "F":
        src -= 1
    if src < 0:
        raise ValueError(f"Slot {slot} has no Top-K anchor")
    return src


@dataclasses.dataclass(frozen=True)
class SchedulePhase:
    phase_id: int
    stage: int
    name: str
    slots: tuple[int, ...]
    physical_layers: tuple[int, ...]
    outgoing_tensors: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class StageAssignment:
    stage: int
    physical_layers: tuple[int, ...]
    slots: tuple[int, ...]
    full_kv_slots: tuple[int, ...]
    swa_kv_slots: tuple[int, ...]
    full_indexer_slots: tuple[int, ...]
    dflash2_taps: tuple[int, ...]
    hosts_draft: bool
    hosts_embed: bool
    hosts_lm_head: bool

    @property
    def num_physical_layers(self) -> int:
        return len(self.physical_layers)

    @property
    def num_moe_layers(self) -> int:
        return sum(1 for p in self.physical_layers if p >= GLM54_FIRST_K_DENSE)

    @property
    def num_effective_slots(self) -> int:
        return len(self.slots)


@dataclasses.dataclass(frozen=True)
class ReentrantPP2Plan:
    cut: int
    stages: tuple[StageAssignment, StageAssignment]
    phases: tuple[SchedulePhase, ...]
    dflash2_taps: tuple[int, ...]
    indexer_types: tuple[str, ...]

    def stage_of_slot(self, slot: int) -> int:
        for st in self.stages:
            if slot in st.slots:
                return st.stage
        raise KeyError(f"Slot {slot} not assigned to any stage")

    def stage_of_physical(self, phys: int) -> int:
        for st in self.stages:
            if phys in st.physical_layers:
                return st.stage
        raise KeyError(f"Physical layer {phys} not assigned to any stage")


@dataclasses.dataclass(frozen=True)
class ReentrantPP2Proof:
    cut: int
    valid: bool
    total_physical_stored: int
    duplicated_physical_layers: int
    duplicated_cycle0_kv_layers: int
    cross_stage_topk_relays: int
    cross_stage_dflash2_aux_relays: int
    slot_coverage_exact: bool
    cut_is_full_anchor: bool
    s0_physical: int
    s1_physical: int
    s0_slots: int
    s1_slots: int
    p2p_bytes_per_token_bf16: int
    stock_pp2_duplicated_layers: int
    stock_pp2_duplicated_kv_layers: int
    stock_pp2_topk_relays: int


def plan_reentrant_pp2(
    cut: int = 42,
    *,
    indexer_types: tuple[str, ...] = GLM54_INDEXER_TYPES,
    dflash2_taps: tuple[int, ...] = GLM54_DFLASH2_TAPS,
) -> ReentrantPP2Plan:
    """Build the 4-phase cyclic Re-entrant Loop-PP2 execution plan for `cut`."""
    loop_lo = GLM54_PRELUDE_LAYERS
    loop_hi = GLM54_PRELUDE_LAYERS + GLM54_LOOP_LAYERS
    if not (loop_lo < cut < loop_hi):
        raise ValueError(
            f"Re-entrant PP2 cut must lie strictly inside loop region "
            f"({loop_lo}..{loop_hi - 1}), got {cut}"
        )
    if indexer_types[cut] != "full":
        valid_cuts = [
            i for i in range(loop_lo + 1, loop_hi) if indexer_types[i] == "full"
        ]
        raise ValueError(
            f"cut={cut} is not a 'full' indexer anchor (would force cross-stage "
            f"Top-K relays); valid zero-relay cuts are {valid_cuts}"
        )

    c1_start = GLM54_PRELUDE_LAYERS + GLM54_LOOP_LAYERS  # 54
    c1_cut = c1_start + (cut - GLM54_PRELUDE_LAYERS)     # 70 for cut=42
    coda_start = GLM54_PRELUDE_LAYERS + GLM54_LOOP_CYCLES * GLM54_LOOP_LAYERS  # 82

    phase0_slots = tuple(range(0, cut))
    phase1_slots = tuple(range(cut, c1_start))
    phase2_slots = tuple(range(c1_start, c1_cut))
    phase3_slots = tuple(range(c1_cut, GLM54_EFFECTIVE_LAYERS))

    phases = (
        SchedulePhase(
            phase_id=0,
            stage=0,
            name="S0: prelude(0..25) + cycle0_lower(26..cut-1)",
            slots=phase0_slots,
            physical_layers=tuple(effective_to_physical(s) for s in phase0_slots),
            outgoing_tensors=("hidden_states", "cycle0_input", "beta0"),
        ),
        SchedulePhase(
            phase_id=1,
            stage=1,
            name="S1: cycle0_upper(cut..53) + commit_c0 + gate_c1",
            slots=phase1_slots,
            physical_layers=tuple(effective_to_physical(s) for s in phase1_slots),
            outgoing_tensors=("hidden_states",),
        ),
        SchedulePhase(
            phase_id=2,
            stage=0,
            name="S0: cycle1_lower(54..c1_cut-1) [re-entrant]",
            slots=phase2_slots,
            physical_layers=tuple(effective_to_physical(s) for s in phase2_slots),
            outgoing_tensors=("hidden_states",),
        ),
        SchedulePhase(
            phase_id=3,
            stage=1,
            name="S1: cycle1_upper(c1_cut..81) + commit_c1 + coda(82..105) + draft",
            slots=phase3_slots,
            physical_layers=tuple(effective_to_physical(s) for s in phase3_slots),
            outgoing_tensors=(),
        ),
    )

    pattern = expanded_index_topk_pattern(indexer_types)
    s0_phys = tuple(range(0, cut))
    s1_phys = tuple(range(cut, GLM54_PHYSICAL_LAYERS))
    s0_slots = phase0_slots + phase2_slots
    s1_slots = phase1_slots + phase3_slots

    def _stage_assignment(stage: int, phys: tuple[int, ...], slots: tuple[int, ...]) -> StageAssignment:
        full_kv = tuple(s for s in slots if not (c1_start <= s < coda_start))
        swa_kv = tuple(s for s in slots if c1_start <= s < coda_start)
        idx_slots = tuple(s for s in slots if pattern[s] == "F")
        slot_set = set(slots)
        if stage == 1:
            slot_set.add(GLM54_EFFECTIVE_LAYERS)  # final norm input (tap 106)
        taps = tuple(t for t in dflash2_taps if t in slot_set)
        return StageAssignment(
            stage=stage,
            physical_layers=phys,
            slots=slots,
            full_kv_slots=full_kv,
            swa_kv_slots=swa_kv,
            full_indexer_slots=idx_slots,
            dflash2_taps=taps,
            hosts_draft=(stage == 1),
            hosts_embed=(stage == 0),
            hosts_lm_head=(stage == 1),
        )

    s0 = _stage_assignment(0, s0_phys, s0_slots)
    s1 = _stage_assignment(1, s1_phys, s1_slots)
    return ReentrantPP2Plan(
        cut=cut,
        stages=(s0, s1),
        phases=phases,
        dflash2_taps=dflash2_taps,
        indexer_types=indexer_types,
    )


def verify_reentrant_pp2(plan: ReentrantPP2Plan) -> ReentrantPP2Proof:
    """Mathematically verify all zero-duplication and zero-relay invariants."""
    s0, s1 = plan.stages
    p0, p1 = set(s0.physical_layers), set(s1.physical_layers)
    duplicated_phys = len(p0 & p1)
    total_phys_stored = len(s0.physical_layers) + len(s1.physical_layers)

    # Check exact sequential slot visit order 0..105 across the 4 phases.
    ordered_slots: list[int] = []
    for ph in plan.phases:
        ordered_slots.extend(ph.slots)
    slot_coverage_exact = ordered_slots == list(range(GLM54_EFFECTIVE_LAYERS))

    # Every Cycle-1 slot must live on the exact same stage as its paired Cycle-0 slot.
    c1_start = GLM54_PRELUDE_LAYERS + GLM54_LOOP_LAYERS
    coda_start = c1_start + GLM54_LOOP_LAYERS
    duplicated_c0_kv = 0
    for c1_slot in range(c1_start, coda_start):
        c0_slot = c1_slot - GLM54_LOOP_LAYERS
        if plan.stage_of_slot(c1_slot) != plan.stage_of_slot(c0_slot):
            duplicated_c0_kv += 1

    # Every slot's Top-K anchor must live on the same stage as the slot.
    cross_stage_topk = 0
    for slot in range(GLM54_EFFECTIVE_LAYERS):
        anchor = slot_topk_anchor(slot, plan.indexer_types)
        if plan.stage_of_slot(slot) != plan.stage_of_slot(anchor):
            cross_stage_topk += 1

    # Every DFlash2 aux hidden-state tap must live on Stage 1 (which hosts DFlash2).
    s1_taps = set(s1.dflash2_taps)
    cross_stage_aux = sum(1 for t in plan.dflash2_taps if t not in s1_taps)

    # Exact P2P bytes/token in BF16:
    #   Hop 1 (S0->S1): hidden_states (2H) + cycle0_input (2H) + beta0 (2 B)
    #   Hop 2 (S1->S0): hidden_states (2H)
    #   Hop 3 (S0->S1): hidden_states (2H)
    #   Total = 4 * 2 * H + 2 = 49,154 B/tok (~48 KiB/tok)
    p2p_bytes = 4 * 2 * GLM54_HIDDEN_SIZE + 2

    # Upstream stock PP2 (54, 52) penalties for direct comparison:
    stock_dup_layers = GLM54_LOOP_LAYERS  # 28 duplicated MoE layers (106 vs 78)
    stock_dup_kv = GLM54_LOOP_LAYERS      # 28 duplicated Cycle-0 KV caches
    stock_topk_relays = sum(
        1
        for i in range(GLM54_PRELUDE_LAYERS, GLM54_PRELUDE_LAYERS + GLM54_LOOP_LAYERS)
        if plan.indexer_types[i] == "full"
    )  # 7 Cycle-0 anchors

    valid = (
        duplicated_phys == 0
        and total_phys_stored == GLM54_PHYSICAL_LAYERS
        and duplicated_c0_kv == 0
        and cross_stage_topk == 0
        and cross_stage_aux == 0
        and slot_coverage_exact
        and plan.indexer_types[plan.cut] == "full"
    )
    return ReentrantPP2Proof(
        cut=plan.cut,
        valid=valid,
        total_physical_stored=total_phys_stored,
        duplicated_physical_layers=duplicated_phys,
        duplicated_cycle0_kv_layers=duplicated_c0_kv,
        cross_stage_topk_relays=cross_stage_topk,
        cross_stage_dflash2_aux_relays=cross_stage_aux,
        slot_coverage_exact=slot_coverage_exact,
        cut_is_full_anchor=(plan.indexer_types[plan.cut] == "full"),
        s0_physical=s0.num_physical_layers,
        s1_physical=s1.num_physical_layers,
        s0_slots=s0.num_effective_slots,
        s1_slots=s1.num_effective_slots,
        p2p_bytes_per_token_bf16=p2p_bytes,
        stock_pp2_duplicated_layers=stock_dup_layers,
        stock_pp2_duplicated_kv_layers=stock_dup_kv,
        stock_pp2_topk_relays=stock_topk_relays,
    )


def simulate_reentrant_pp2_forward(
    x0: Any,
    layer_fn: Callable[[int, int, Any], Any],
    gate_fns: tuple[Callable[[Any], Any], Callable[[Any], Any]],
    *,
    cut: int = 42,
    aux_taps: tuple[int, ...] = GLM54_DFLASH2_TAPS,
) -> tuple[Any, dict[int, Any]]:
    """Execute the 4-phase cyclic Re-entrant PP2 schedule over CPU/GPU tensors
    and return `(final_stream, {tap_id: tensor})` for equivalence verification."""
    plan = plan_reentrant_pp2(cut=cut, dflash2_taps=aux_taps)
    tap_set = set(aux_taps)
    aux: dict[int, Any] = {}

    # Phase 0 (Stage 0): slots 0..cut-1
    h = x0
    cycle0_input = None
    beta0 = None
    for slot in plan.phases[0].slots:
        if slot == GLM54_PRELUDE_LAYERS:
            cycle0_input = h
            beta0 = gate_fns[0](h)
            h = h.clone()
        if slot in tap_set:
            aux[slot] = h.clone()
        h = layer_fn(slot, effective_to_physical(slot), h)

    # Hop 1 (S0 -> S1): (h, cycle0_input, beta0)
    # Phase 1 (Stage 1): slots cut..53 + commit Cycle 0 + compute/stash Cycle 1 gate
    for slot in plan.phases[1].slots:
        if slot in tap_set:
            aux[slot] = h.clone()
        h = layer_fn(slot, effective_to_physical(slot), h)
    assert cycle0_input is not None and beta0 is not None
    h = cycle0_input + beta0 * (h - cycle0_input)  # Commit Cycle 0 on S1
    cycle1_input = h
    beta1 = gate_fns[1](h)

    # Hop 2 (S1 -> S0): h only (cycle1_input, beta1 stay stashed on S1!)
    h = h.clone()
    for slot in plan.phases[2].slots:
        if slot in tap_set:
            aux[slot] = h.clone()
        h = layer_fn(slot, effective_to_physical(slot), h)

    # Hop 3 (S0 -> S1): h only
    coda_start = GLM54_PRELUDE_LAYERS + GLM54_LOOP_CYCLES * GLM54_LOOP_LAYERS
    for slot in plan.phases[3].slots:
        if slot == coda_start:
            # Commit Cycle 1 on S1 using locally stashed (cycle1_input, beta1)
            h = cycle1_input + beta1 * (h - cycle1_input)
        if slot in tap_set:
            aux[slot] = h.clone()
        h = layer_fn(slot, effective_to_physical(slot), h)

    if GLM54_EFFECTIVE_LAYERS in tap_set:
        aux[GLM54_EFFECTIVE_LAYERS] = h.clone()
    return h, aux


# ==============================================================================
# VRAM & KV Capacity Calculator
# ==============================================================================

WEIGHT_BYTES_PER_PARAM: dict[str, float] = {
    "mxfp8": 1.03125,         # 1 B E4M3 + 1/32 B UE8M0 scale
    "nvfp4": 0.5625,          # 0.5 B E2M1 + 1/16 B E4M3 scale
    "mxfp4": 0.53125,         # 0.5 B E2M1 + 1/32 B UE8M0 scale
    "exl3_3.08": 3.08 / 8.0 + 0.006,  # trellis + suh/svh fp16 scales (~0.391 B/param)
    "exl3_3.37": 3.37 / 8.0 + 0.006,  # ~0.427 B/param
    "exl3_4.50": 4.50 / 8.0 + 0.006,  # ~0.5685 B/param
}

KV_ROW_BYTES: dict[str, tuple[int, int]] = {
    # (mla_row_bytes, indexer_row_bytes)
    "fp8_ds_mla": (656, 132),
    "trellis_mla": (400, 68),
    "nvfp4_ds_mla": (352, 68),
}

DRAFT_GIB: dict[str, float] = {
    "dflash2": 3.10,   # 5 BF16 layers (H=6144, I=12288, 96Q/12KV), replicated on last stage
    "mtp3": 3.55,      # 1 physical MoE layer L78 sharded across TP4 + eh_proj
    "none": 0.0,
}


@dataclasses.dataclass(frozen=True)
class TopologyEstimate:
    topology: str
    num_gpus: int
    weight_format: str
    kv_dtype: str
    spec: str
    gpu_vram_gib: float
    gpu_util: float
    max_weight_gib_per_gpu: float
    stage_weight_gib: tuple[float, ...]
    kv_bytes_per_token_bottleneck: int
    gpu_kv_tokens_per_replica: int
    total_gpu_kv_tokens: int
    duplicated_moe_layers: int
    fits: bool


def _moe_layer_params() -> int:
    return GLM54_NUM_ROUTED_EXPERTS * 3 * GLM54_HIDDEN_SIZE * GLM54_MOE_INTERMEDIATE  # 9,663,676,416


def _non_routed_layer_gib(tp: int) -> float:
    # Per-layer MXFP8 MLA (165.15M params) + shared expert (37.75M params) -> ~203M params
    # Sharded across TP: ~0.195 GiB/layer at TP=1 -> ~0.049 GiB/layer at TP=4.
    return (203e6 * 1.03125 / (1024**3)) / tp


def estimate_topology(
    topology: str,
    *,
    weight_format: str = "exl3_3.08",
    kv_dtype: str = "nvfp4_ds_mla",
    spec: str = "dflash2",
    gpu_vram_gib: float = 95.0,
    gpu_util: float = 0.94,
    activation_overhead_gib: float = 4.5,
    cut: int = 42,
) -> TopologyEstimate:
    """Estimate per-GPU weight footprint and GPU KV token capacity for GLM-5.4."""
    if weight_format not in WEIGHT_BYTES_PER_PARAM:
        raise ValueError(f"Unknown weight_format {weight_format!r}")
    if kv_dtype not in KV_ROW_BYTES:
        raise ValueError(f"Unknown kv_dtype {kv_dtype!r}")
    if spec not in DRAFT_GIB:
        raise ValueError(f"Unknown spec {spec!r}")

    bpp = WEIGHT_BYTES_PER_PARAM[weight_format]
    moe_gib_full = _moe_layer_params() * bpp / (1024**3)
    mla_b, idx_b = KV_ROW_BYTES[kv_dtype]
    embed_gib = 154880 * GLM54_HIDDEN_SIZE * 2 / (1024**3)  # ~1.77 GiB
    visual_gib = 0.65
    dense3_gib = 3 * 3 * GLM54_HIDDEN_SIZE * GLM54_DENSE_INTERMEDIATE * 1.03125 / (1024**3)
    usable_gib = gpu_vram_gib * gpu_util - activation_overhead_gib

    if topology == "dp2_tp4":
        tp = 4
        replicas = 2
        w_per_gpu = (
            75 * (moe_gib_full / tp)
            + 78 * _non_routed_layer_gib(tp)
            + dense3_gib / tp
            + 2 * (embed_gib / tp)
            + visual_gib
            + DRAFT_GIB[spec]
        )
        stage_weights = (round(w_per_gpu, 2),)
        # DCP=2 on 4-GPU replica halves full-retention MLA+indexer KV per GPU
        kv_bpt = (78 * mla_b + 21 * idx_b) // 2
        dup_layers = 0
        num_gpus = 8
    elif topology == "pp2_reent":
        plan = plan_reentrant_pp2(cut=cut)
        s0, s1 = plan.stages
        tp = 4
        replicas = 1
        w_s0 = (
            s0.num_moe_layers * (moe_gib_full / tp)
            + s0.num_physical_layers * _non_routed_layer_gib(tp)
            + dense3_gib / tp
            + embed_gib / tp
            + visual_gib
        )
        w_s1 = (
            s1.num_moe_layers * (moe_gib_full / tp)
            + s1.num_physical_layers * _non_routed_layer_gib(tp)
            + embed_gib / tp
            + DRAFT_GIB[spec]
        )
        stage_weights = (round(w_s0, 2), round(w_s1, 2))
        kv_s0 = len(s0.full_kv_slots) * mla_b + len(s0.full_indexer_slots) * idx_b
        kv_s1 = len(s1.full_kv_slots) * mla_b + len(s1.full_indexer_slots) * idx_b
        # Bottleneck stage defines max tokens fitting simultaneously on both stages
        free_s0 = max(0.0, usable_gib - w_s0) * (1024**3)
        free_s1 = max(0.0, usable_gib - w_s1) * (1024**3)
        tok_s0 = int(free_s0 // kv_s0) if kv_s0 else 0
        tok_s1 = int(free_s1 // kv_s1) if kv_s1 else 0
        kv_tok = min(tok_s0, tok_s1)
        kv_bpt = max(kv_s0, kv_s1)
        dup_layers = 0
        num_gpus = 8
        return TopologyEstimate(
            topology=topology,
            num_gpus=num_gpus,
            weight_format=weight_format,
            kv_dtype=kv_dtype,
            spec=spec,
            gpu_vram_gib=gpu_vram_gib,
            gpu_util=gpu_util,
            max_weight_gib_per_gpu=max(stage_weights),
            stage_weight_gib=stage_weights,
            kv_bytes_per_token_bottleneck=kv_bpt,
            gpu_kv_tokens_per_replica=kv_tok,
            total_gpu_kv_tokens=kv_tok,
            duplicated_moe_layers=dup_layers,
            fits=max(stage_weights) < usable_gib and kv_tok > 0,
        )
    elif topology == "pp2_stock":
        # Upstream PP2 (54, 52): S0 = L0..53 (51 MoE), S1 = dup L26..53 + L54..77 (52 MoE)
        tp = 4
        replicas = 1
        w_s0 = (
            51 * (moe_gib_full / tp)
            + 54 * _non_routed_layer_gib(tp)
            + dense3_gib / tp
            + embed_gib / tp
            + visual_gib
        )
        w_s1 = (
            52 * (moe_gib_full / tp)
            + 52 * _non_routed_layer_gib(tp)
            + embed_gib / tp
            + DRAFT_GIB[spec]
        )
        stage_weights = (round(w_s0, 2), round(w_s1, 2))
        # S0 has 54 full MLA + 15 idx; S1 has 28 replicated C0 + 24 Coda = 52 full MLA + 6 idx
        kv_s0 = 54 * mla_b + 15 * idx_b
        kv_s1 = 52 * mla_b + 6 * idx_b
        free_s0 = max(0.0, usable_gib - w_s0) * (1024**3)
        free_s1 = max(0.0, usable_gib - w_s1) * (1024**3)
        kv_tok = min(int(free_s0 // kv_s0), int(free_s1 // kv_s1))
        return TopologyEstimate(
            topology=topology,
            num_gpus=8,
            weight_format=weight_format,
            kv_dtype=kv_dtype,
            spec=spec,
            gpu_vram_gib=gpu_vram_gib,
            gpu_util=gpu_util,
            max_weight_gib_per_gpu=max(stage_weights),
            stage_weight_gib=stage_weights,
            kv_bytes_per_token_bottleneck=max(kv_s0, kv_s1),
            gpu_kv_tokens_per_replica=kv_tok,
            total_gpu_kv_tokens=kv_tok,
            duplicated_moe_layers=GLM54_LOOP_LAYERS,
            fits=max(stage_weights) < usable_gib and kv_tok > 0,
        )
    elif topology == "tp8":
        tp = 8
        replicas = 1
        w_per_gpu = (
            75 * (moe_gib_full / tp)
            + 78 * _non_routed_layer_gib(tp)
            + dense3_gib / tp
            + 2 * (embed_gib / tp)
            + visual_gib
            + DRAFT_GIB[spec]
        )
        stage_weights = (round(w_per_gpu, 2),)
        kv_bpt = 78 * mla_b + 21 * idx_b
        dup_layers = 0
        num_gpus = 8
    else:
        raise ValueError(
            f"Unknown topology {topology!r}; expected dp2_tp4, pp2_reent, pp2_stock, or tp8"
        )

    free_bytes = max(0.0, usable_gib - max(stage_weights)) * (1024**3)
    kv_tok = int(free_bytes // kv_bpt)
    return TopologyEstimate(
        topology=topology,
        num_gpus=num_gpus,
        weight_format=weight_format,
        kv_dtype=kv_dtype,
        spec=spec,
        gpu_vram_gib=gpu_vram_gib,
        gpu_util=gpu_util,
        max_weight_gib_per_gpu=max(stage_weights),
        stage_weight_gib=stage_weights,
        kv_bytes_per_token_bottleneck=kv_bpt,
        gpu_kv_tokens_per_replica=kv_tok,
        total_gpu_kv_tokens=kv_tok * replicas,
        duplicated_moe_layers=dup_layers,
        fits=max(stage_weights) < usable_gib and kv_tok > 0,
    )


def compare_topologies(
    *,
    weight_format: str = "exl3_4.50",
    kv_dtype: str = "nvfp4_ds_mla",
    spec: str = "dflash2",
    cut: int = 42,
) -> list[TopologyEstimate]:
    return [
        estimate_topology(
            topo, weight_format=weight_format, kv_dtype=kv_dtype, spec=spec, cut=cut
        )
        for topo in ("dp2_tp4", "pp2_reent", "pp2_stock", "tp8")
    ]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="GLM-5.4 Re-entrant Loop-PP2 planner & verifier")
    ap.add_argument("--cut", type=int, default=42, help="Physical cut layer inside L27..53 (default 42)")
    ap.add_argument(
        "--weight-format",
        choices=sorted(WEIGHT_BYTES_PER_PARAM),
        default="exl3_4.50",
    )
    ap.add_argument("--kv-dtype", choices=sorted(KV_ROW_BYTES), default="nvfp4_ds_mla")
    ap.add_argument("--spec", choices=sorted(DRAFT_GIB), default="dflash2")
    ap.add_argument("--json", action="store_true", help="Emit JSON proof + topology table")
    args = ap.parse_args(argv)

    plan = plan_reentrant_pp2(cut=args.cut)
    proof = verify_reentrant_pp2(plan)
    estimates = compare_topologies(
        weight_format=args.weight_format,
        kv_dtype=args.kv_dtype,
        spec=args.spec,
        cut=args.cut,
    )
    if args.json:
        print(
            json.dumps(
                {
                    "proof": dataclasses.asdict(proof),
                    "estimates": [dataclasses.asdict(e) for e in estimates],
                },
                indent=2,
            )
        )
    else:
        print(
            f"Re-entrant PP2 cut={proof.cut} valid={proof.valid} "
            f"phys=({proof.s0_physical}+{proof.s1_physical}={proof.total_physical_stored}) "
            f"slots=({proof.s0_slots}+{proof.s1_slots}) "
            f"dup_phys={proof.duplicated_physical_layers} "
            f"dup_c0_kv={proof.duplicated_cycle0_kv_layers} "
            f"topk_relays={proof.cross_stage_topk_relays} "
            f"dflash2_aux_relays={proof.cross_stage_dflash2_aux_relays} "
            f"p2p={proof.p2p_bytes_per_token_bf16} B/tok"
        )
        print(
            f"\nTopology comparison (weights={args.weight_format}, kv={args.kv_dtype}, spec={args.spec}):"
        )
        print(f"{'topology':<12} {'max_w_GiB':>10} {'dup_moe':>8} {'kv_B/tok':>10} {'kv_tok/rep':>12} {'total_kv':>12} {'fits':>6}")
        for e in estimates:
            print(
                f"{e.topology:<12} {e.max_weight_gib_per_gpu:>10.2f} {e.duplicated_moe_layers:>8d} "
                f"{e.kv_bytes_per_token_bottleneck:>10d} {e.gpu_kv_tokens_per_replica:>12,d} "
                f"{e.total_gpu_kv_tokens:>12,d} {str(e.fits):>6}"
            )
    return 0 if proof.valid else 1


if __name__ == "__main__":
    sys.exit(main())
