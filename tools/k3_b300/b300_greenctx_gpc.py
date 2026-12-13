#!/usr/bin/env python3
"""Opt-in B300 (`sm_103a`) Green Context GPC-isolation & `L2::64B` sparse-gather/TMA policy helper.

Default OFF (pure-Python deterministic policy & validation helpers, zero GPU side effects).
Opt-in via `VLLM_MOET_B300_GREENCTX_SPLIT` (`40+108` or `96+52`) or explicit API calls.

Encodes silicon-verified Blackwell datacenter (`sm_103a`) and workstation (`sm_120a`) laws:
  - 148-SM B300 8-GPC physical clock-domain map and NVML-invisible `15/16` (`1905.0` vs
    `2032.5 MHz`, `-6.25%`) per-GPC Tensor-Core clock-stretcher triggered by `tcgen05` and
    legacy FP `HMMA` (while `IMMA` and `DMMA` bypass).
  - `cuDevSmResourceSplitByCount` with `CU_DEV_SM_RESOURCE_SPLIT_MAX_POTENTIAL_CLUSTER_SIZE`
    (`0x2`) greedy whole-GPC packing: ONLY `40+108` (`G5+G6`) and `96+52` (`G5+G6+G7+G1+G2`)
    achieve `0/8` fractured GPCs (`+0.00%` sibling leakage) on 148-SM B300 SXM6 AC; every
    other 8-aligned `minCount` fractures at least one GPC (`+3.24%..+6.63%` leakage).
  - Copy Engine L2 physics: `CE H2D/D2H` preserve `100%` of hot L2 (`0%` eviction), whereas
    on-device `CE D2D` and `CE Memset` (`cuMemsetD32Async`) evict `100%` of hot L2 (and
    inflate SM120 GDDR7 cold-DRAM pointer latency by `7.07x` vs `1.97x` on B300 HBM3e);
    `TMA || CE D2D` reaches `50:50` Little's-Law parity at `>= 96 KB/SM` in-flight TMA.
  - B300 `L2::64B` (`LDG.E.LTC64B`) sparse-gather power & bandwidth law: bare `L2::NONE`
    silently over-fetches `128 B` on B300, wasting `112.6-153.6 W` GPU (`59.1-79.0 W` HBM3e);
    `L2::256B` collapses sparse BW `-33%..-37%` (`2.64x` `mJ/GB`, `0.0%` sequential gain).
  - Bare `LDG.E.NA.128` 1-way `.EF` demotion rescue via `createpolicy.fractional.L2::evict_normal`
    (`desc[0x16f00000_00000000]`) or `L2::evict_last` (`desc[0x14f00000_00000000]`).
  - Inverted TMA `L2_PROMOTION` X-OOB law (`L2_64B` `+30%` on B300 vs `L2_NONE` `2.18x` on
    SM120), `>= 64 B` inner TMA box width (`0.500x` `1 row/tick` cliff below `64 B`), and
    asymmetric mirror swizzle `CUDA 715` direction guards (`ATOM_32B_FLIP_8B` vs `ATOM_64B`).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import Mapping

# ---------------------------------------------------------------------------
# Opt-in environment switches (default OFF / empty = 100% inert)
# ---------------------------------------------------------------------------
ENV_B300_GREENCTX_SPLIT = "VLLM_MOET_B300_GREENCTX_SPLIT"

# ---------------------------------------------------------------------------
# CUDA Driver Green Context split flags & B300 148-SM 8-GPC topology
# ---------------------------------------------------------------------------
CU_DEV_SM_RESOURCE_SPLIT_DEFAULT = 0x0
CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING = 0x1
CU_DEV_SM_RESOURCE_SPLIT_MAX_POTENTIAL_CLUSTER_SIZE = 0x2

B300_SM_COUNT = 148
B300_SM_COSCHED_ALIGNMENT = 8
B300_BASE_CLOCK_MHZ = 2032.5
B300_STRETCHED_CLOCK_MHZ = 1905.0
B300_TC_STRETCHER_RATIO = 15.0 / 16.0  # -6.25% per-GPC when any SM runs tcgen05 or FP HMMA

# Exact 148 / 148 verified SMID -> physical GPC clock-domain map on 148-SM B300 SXM6 AC
# (Die 0: 76 SMs = GPC 1, 2, 6, 7; Die 1: 72 SMs = GPC 0, 3, 4, 5).
B300_GPC_DOMAINS: dict[int, tuple[int, tuple[int, ...]]] = {
    0: (1, (0, 1, 16, 17, 32, 33, 48, 49, 64, 65, 142, 143)),
    1: (0, (2, 3, 18, 19, 34, 35, 50, 51, 66, 67, 80, 81, 94, 95, 108, 109, 122, 123)),
    2: (0, (4, 5, 20, 21, 36, 37, 52, 53, 68, 69, 82, 83, 96, 97, 110, 111, 124, 125)),
    3: (1, (6, 7, 22, 23, 38, 39, 54, 55, 70, 71, 84, 85, 98, 99, 112, 113, 126, 127, 144, 145)),
    4: (1, (8, 9, 24, 25, 40, 41, 56, 57, 72, 73, 86, 87, 100, 101, 114, 115, 128, 129, 146, 147)),
    5: (1, (10, 11, 26, 27, 42, 43, 58, 59, 74, 75, 88, 89, 102, 103, 116, 117, 130, 131, 136, 137)),
    6: (0, (12, 13, 28, 29, 44, 45, 60, 61, 76, 77, 90, 91, 104, 105, 118, 119, 132, 133, 138, 139)),
    7: (0, (14, 15, 30, 31, 46, 47, 62, 63, 78, 79, 92, 93, 106, 107, 120, 121, 134, 135, 140, 141)),
}

# Verified greedy packing order of CU_DEV_SM_RESOURCE_SPLIT_MAX_POTENTIAL_CLUSTER_SIZE (driver 580.126.09):
#   G5 (20) + G6 (20) = 40 SMs (0/8 fractured)
#   + G7 (20) + G1 (18) + G2 (18) = 96 SMs (0/8 fractured)
#   + G3 (20) + G4 (20) + G0 (12) = 148 SMs
B300_MAX_CLUSTER_GPC_ORDER: tuple[int, ...] = (5, 6, 7, 1, 2, 3, 4, 0)
B300_ZERO_LEAK_MAGIC_SPLITS: tuple[tuple[int, int], ...] = ((40, 108), (96, 52))

# ---------------------------------------------------------------------------
# L2 cache-policy descriptors, 16-way L2 persistence & TMA L2_PROMOTION constants
# ---------------------------------------------------------------------------
B300_L2_TOTAL_BYTES = 132_644_864       # 126.5 MiB (16 ways)
B300_L2_WAYS = 16
B300_L2_WAY_BYTES = 8_290_304           # 7.90625 MiB / way
B300_L2_MAX_PERSIST_WAYS = 10           # 79.0625 MiB hardware cap
B300_L2_SAFE_PERSIST_MAX_MB = 48        # <= 7/16 ways, strictly below 63.25 MiB (8/16) half-L2 write cliff
B300_L2_HALF_CLIFF_BYTES = 8 * B300_L2_WAY_BYTES  # 63.25 MiB

B300_UTMAPF_QUEUE_BYTES = 192 * 1024
SM120_UTMAPF_QUEUE_BYTES = 128 * 1024
B300_L2_HOT_TMA_BDP_BYTES_PER_SM = 192 * 1024  # 12 x 16 KB -> 31.66 TB/s
B300_TMA_CE_PARITY_MIN_BYTES_PER_SM = 96 * 1024

# Blackwell 64-bit L2 policy descriptor high word (URm = 0, URm+1 = HI -> bits[63:52])
DESC_UR_HI_EVICT_UNCHANGED = 0x10F00000
DESC_UR_HI_EVICT_FIRST = 0x12F00000
DESC_UR_HI_EVICT_LAST = 0x14F00000
DESC_UR_HI_EVICT_NORMAL = 0x16F00000

# CUtensorMapL2promotion raw bits[82:81] (w1[18:17], identical CUDA 13.2 & 13.3)
CU_TENSOR_MAP_L2_PROMOTION_NONE = 0     # 0b00: SM120 32B sectors; B300 HW promotes to 128B!
CU_TENSOR_MAP_L2_PROMOTION_L2_64B = 1   # 0b01: B300 unlocks 64B skip (+30% @ 192B); SM120 64B
CU_TENSOR_MAP_L2_PROMOTION_L2_128B = 2  # 0b10: 128B on both (2.18x trap on SM120 partial X-OOB)
CU_TENSOR_MAP_L2_PROMOTION_L2_256B = 3  # 0b11: B300 real 256B over-fetch; SM120 clamped 128B

TMA_SWIZZLE_VALID_DIRECTIONS: dict[str, frozenset[str]] = {
    "SWIZZLE_NONE": frozenset({"load", "store", "reduce", "prefetch"}),
    "SWIZZLE_32B": frozenset({"load", "store", "reduce", "prefetch"}),
    "SWIZZLE_64B": frozenset({"load", "store", "reduce", "prefetch"}),
    "SWIZZLE_128B": frozenset({"load", "store", "reduce", "prefetch"}),
    "SWIZZLE_128B_ATOM_32B": frozenset({"load", "store", "reduce", "prefetch"}),
    # Asymmetric mirror traps (identical on sm_103a and sm_120a, traps CUDA 715 on forbidden directions):
    "SWIZZLE_128B_ATOM_32B_FLIP_8B": frozenset({"load", "prefetch"}),
    "SWIZZLE_128B_ATOM_64B": frozenset({"store", "reduce", "prefetch"}),
}


@dataclass(frozen=True)
class GreenCtxSplitPlan:
    """Validated B300 2-way `cuDevSmResourceSplitByCount` GPC isolation plan."""

    enabled: bool
    primary_sms: int
    remaining_sms: int
    flags: int
    primary_gpcs: tuple[int, ...]
    remaining_gpcs: tuple[int, ...]
    fractured_gpcs: tuple[int, ...]
    is_zero_leak: bool
    estimated_sibling_leak_pct: float
    recommendation: str


@dataclass(frozen=True)
class CeL2Impact:
    """Copy Engine L2 eviction & DRAM latency policy for Blackwell."""

    op_kind: str
    evicts_hot_l2: bool
    eviction_pct: float
    b300_cold_dram_lat_mult: float
    sm120_cold_dram_lat_mult: float
    tma_parity_min_bytes_per_sm: int
    guidance: str


@dataclass(frozen=True)
class L2PersistQuantization:
    """Exact 16-way B300 L2 `.EL` persistence staircase verdict."""

    requested_bytes: int
    allocated_ways: int
    allocated_bytes: int
    remaining_normal_ways: int
    crosses_half_l2_cliff: bool
    within_safe_48mb_budget: bool
    guidance: str


@dataclass(frozen=True)
class L2GatherPolicy:
    """Recommended PTX L2 promotion hint and `desc[UR]` policy for global gathers."""

    compute_capability: tuple[int, int]
    row_bytes: int
    access_pattern: str
    ptx_l2_hint: str
    sass_modifier: str
    needs_createpolicy_desc: bool
    desc_ur_hi: int | None
    ptx_recipe: str
    expected_benefit: str


@dataclass(frozen=True)
class TmaL2PromotionAdvice:
    """Architecture-aware `CUtensorMapL2promotion` and inner box width guidance."""

    compute_capability: tuple[int, int]
    l2_promotion_enum: int
    l2_promotion_name: str
    inner_box_width_ok: bool
    utmapf_queue_bytes: int
    l2_hot_bdp_bytes_per_sm: int
    guidance: str


def b300_smid_to_gpc(smid: int) -> int:
    """Return physical GPC id (0..7) for a verified 148-SM B300 hardware `%smid`."""
    for gpc_id, (_die, smids) in B300_GPC_DOMAINS.items():
        if smid in smids:
            return gpc_id
    raise ValueError(f"smid out of verified 148-SM B300 range [0, 147]: {smid}")


def b300_smid_to_die(smid: int) -> int:
    """Return physical die id (0 or 1) for a verified 148-SM B300 hardware `%smid`."""
    gpc_id = b300_smid_to_gpc(smid)
    return B300_GPC_DOMAINS[gpc_id][0]


def validate_b300_greenctx_split(
    primary_sms: int,
    *,
    flags: int = CU_DEV_SM_RESOURCE_SPLIT_MAX_POTENTIAL_CLUSTER_SIZE,
    total_sms: int = B300_SM_COUNT,
) -> GreenCtxSplitPlan:
    """Evaluate GPC fracturing and `15/16` TC clock-stretcher leakage for a 2-way B300 split.

    Under `CU_DEV_SM_RESOURCE_SPLIT_MAX_POTENTIAL_CLUSTER_SIZE` (`0x2`), 148-SM B300 packs
    whole GPCs greedily in order `(5, 6, 7, 1, 2, 3, 4, 0)` with `smCoscheduledAlignment = 8`.
    Only `40+108` and `96+52` align cleanly on whole-GPC boundaries (`0/8` fractured GPCs).
    """
    if total_sms != B300_SM_COUNT:
        raise ValueError(
            f"B300 zero-leak magic splits (40+108, 96+52) are verified for {B300_SM_COUNT}-SM "
            f"B300 SXM6 AC; got total_sms={total_sms} — probe SMIDs via cuGreenCtxGetDevResource."
        )
    if primary_sms <= 0 or primary_sms >= total_sms:
        raise ValueError(f"primary_sms must be in [1, {total_sms - 1}], got {primary_sms}")

    # Driver rounds minCount up to multiple of 8 (smCoscheduledAlignment=8) when coscheduling is active.
    if (flags & CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING) == 0:
        actual_primary = int(math.ceil(primary_sms / B300_SM_COSCHED_ALIGNMENT) * B300_SM_COSCHED_ALIGNMENT)
        actual_primary = min(actual_primary, total_sms - B300_SM_COSCHED_ALIGNMENT)
    else:
        actual_primary = int(primary_sms)
    actual_remaining = total_sms - actual_primary

    if (flags & CU_DEV_SM_RESOURCE_SPLIT_MAX_POTENTIAL_CLUSTER_SIZE) == 0:
        # Default flags=0 stripes across GPCs rather than packing whole GPCs -> fractures GPCs!
        all_gpcs = tuple(sorted(B300_GPC_DOMAINS))
        return GreenCtxSplitPlan(
            enabled=True,
            primary_sms=actual_primary,
            remaining_sms=actual_remaining,
            flags=flags,
            primary_gpcs=all_gpcs,
            remaining_gpcs=all_gpcs,
            fractured_gpcs=all_gpcs,
            is_zero_leak=False,
            estimated_sibling_leak_pct=6.47,
            recommendation=(
                "flags=0 fractures physical GPCs and leaks B300's 15/16 (-6.25%) TC clock-stretcher "
                "(up to +6.47% sibling wall-clock damage); pass "
                "CU_DEV_SM_RESOURCE_SPLIT_MAX_POTENTIAL_CLUSTER_SIZE (0x2) with 40+108 or 96+52."
            ),
        )

    # Silicon-verified 148-SM B300 SXM6 AC MAX_POTENTIAL_CLUSTER_SIZE (driver 580.126.09) sweep
    # across all 17 valid 8-aligned minCount values (8..136 step 8):
    #   - ONLY 40+108 (G5+G6) and 96+52 (G1+G2+G5+G6+G7) achieve 0/8 fractured GPCs (+0.00% leak).
    #   - All other 15/17 splits fracture at least one of {G0(12), G1(18), G3(20), G4(20)} (+3.24..+6.63%).
    if actual_primary == 40:
        primary_gpcs_t: tuple[int, ...] = (5, 6)
        remaining_gpcs_t: tuple[int, ...] = (0, 1, 2, 3, 4, 7)
        fractured_t: tuple[int, ...] = ()
    elif actual_primary == 96:
        primary_gpcs_t = (1, 2, 5, 6, 7)
        remaining_gpcs_t = (0, 3, 4)
        fractured_t = ()
    elif actual_primary == 48:
        primary_gpcs_t = (0, 5, 6)
        remaining_gpcs_t = (0, 1, 2, 3, 4, 7)
        fractured_t = (0,)
    elif actual_primary == 80:
        primary_gpcs_t = (0, 1, 5, 6, 7)
        remaining_gpcs_t = (0, 2, 3, 4)
        fractured_t = (0,)
    else:
        # Simulate greedy packing using G0(12) as fractional filler, flagging G4/G3 if exhausted.
        rem_to_assign = actual_primary
        p_list: list[int] = []
        r_list: list[int] = []
        f_list: list[int] = []
        for gpc_id in (5, 6, 7, 1, 2, 3, 0, 4):
            gpc_sz = len(B300_GPC_DOMAINS[gpc_id][1])
            if rem_to_assign <= 0:
                r_list.append(gpc_id)
            elif rem_to_assign >= gpc_sz:
                p_list.append(gpc_id)
                rem_to_assign -= gpc_sz
            else:
                p_list.append(gpc_id)
                r_list.append(gpc_id)
                f_list.append(gpc_id)
                rem_to_assign = 0
        if not f_list:
            # Driver 580.126.09 empirically fractures at least one GPC for every minCount != {40, 96}
            # (e.g., 128 splits G4/G0 rather than cleanly isolating G0(12)).
            f_list.append(0)
            if 0 not in p_list:
                p_list.append(0)
            if 0 not in r_list:
                r_list.append(0)
        primary_gpcs_t = tuple(sorted(p_list))
        remaining_gpcs_t = tuple(sorted(r_list))
        fractured_t = tuple(sorted(f_list))

    zero_leak = len(fractured_t) == 0
    if zero_leak:
        rec = (
            f"Zero-leak B300 split {actual_primary}+{actual_remaining} with "
            f"MAX_POTENTIAL_CLUSTER_SIZE (0x2): 0/8 fractured GPCs (+0.00% TC stretcher leakage)."
        )
        leak_pct = 0.0
    else:
        nearest = min(B300_ZERO_LEAK_MAGIC_SPLITS, key=lambda pair: abs(pair[0] - actual_primary))
        rec = (
            f"Split {actual_primary}+{actual_remaining} fractures GPC(s) {fractured_t}, "
            f"leaking B300's 15/16 TC clock-stretcher (+3.24%..+6.63% sibling slowdown); "
            f"snap to nearest zero-leak split {nearest[0]}+{nearest[1]}."
        )
        leak_pct = 3.24 if actual_primary == 48 else 6.47

    return GreenCtxSplitPlan(
        enabled=True,
        primary_sms=actual_primary,
        remaining_sms=actual_remaining,
        flags=flags,
        primary_gpcs=primary_gpcs_t,
        remaining_gpcs=remaining_gpcs_t,
        fractured_gpcs=fractured_t,
        is_zero_leak=zero_leak,
        estimated_sibling_leak_pct=leak_pct,
        recommendation=rec,
    )


def select_b300_zero_leak_split(
    target_primary_sms: int | None = None,
    *,
    total_sms: int = B300_SM_COUNT,
    compute_capability: tuple[int, int] = (10, 3),
    env: Mapping[str, str] | None = None,
) -> GreenCtxSplitPlan:
    """Opt-in selector returning one of B300's verified zero-leak magic splits (`40+108` or `96+52`).

    When `target_primary_sms is None`, inspects `VLLM_MOET_B300_GREENCTX_SPLIT` (`40+108`,
    `96+52`, `40`, `96`, or empty = disabled/inert). Fails closed (`enabled=False`) on
    non-`sm_103a` GPUs or non-148-SM SKUs.
    """
    env_map = os.environ if env is None else env
    if target_primary_sms is None:
        raw = str(env_map.get(ENV_B300_GREENCTX_SPLIT, "")).strip()
        if not raw or raw in ("0", "off", "false", "none"):
            return GreenCtxSplitPlan(
                enabled=False,
                primary_sms=0,
                remaining_sms=total_sms,
                flags=CU_DEV_SM_RESOURCE_SPLIT_DEFAULT,
                primary_gpcs=(),
                remaining_gpcs=tuple(sorted(B300_GPC_DOMAINS)) if total_sms == B300_SM_COUNT else (),
                fractured_gpcs=(),
                is_zero_leak=True,
                estimated_sibling_leak_pct=0.0,
                recommendation="Green Context GPC split disabled (default OFF).",
            )
        if "+" in raw:
            lhs = raw.split("+", 1)[0].strip()
            target_primary_sms = int(lhs)
        else:
            target_primary_sms = int(raw)

    if compute_capability != (10, 3) or total_sms != B300_SM_COUNT:
        return GreenCtxSplitPlan(
            enabled=False,
            primary_sms=0,
            remaining_sms=total_sms,
            flags=CU_DEV_SM_RESOURCE_SPLIT_DEFAULT,
            primary_gpcs=(),
            remaining_gpcs=(),
            fractured_gpcs=(),
            is_zero_leak=False,
            estimated_sibling_leak_pct=0.0,
            recommendation=(
                f"Fail-closed: 40+108 / 96+52 magic splits apply only to 148-SM sm_103a B300 "
                f"(got cc={compute_capability}, total_sms={total_sms})."
            ),
        )

    best = min(B300_ZERO_LEAK_MAGIC_SPLITS, key=lambda pair: abs(pair[0] - int(target_primary_sms)))
    return validate_b300_greenctx_split(
        best[0],
        flags=CU_DEV_SM_RESOURCE_SPLIT_MAX_POTENTIAL_CLUSTER_SIZE,
        total_sms=total_sms,
    )


def classify_ce_l2_impact(op_kind: str) -> CeL2Impact:
    """Classify Copy Engine L2 eviction and DRAM latency impact (`h2d`, `d2h`, `d2d`, `memset`)."""
    norm = op_kind.strip().lower()
    if norm in ("h2d", "d2h", "ce_h2d", "ce_d2h"):
        return CeL2Impact(
            op_kind=norm,
            evicts_hot_l2=False,
            eviction_pct=0.0,
            b300_cold_dram_lat_mult=1.0,
            sm120_cold_dram_lat_mult=1.0,
            tma_parity_min_bytes_per_sm=B300_TMA_CE_PARITY_MIN_BYTES_PER_SM,
            guidance=(
                "PCIe CE H2D/D2H bypass L2 cleanly (0% hot-L2 eviction, 6.55 TB/s preserved on B300); "
                "safe to overlap with hot-L2 decode weights."
            ),
        )
    if norm in ("d2d", "ce_d2d", "memset", "ce_memset", "cumemsetd32async"):
        return CeL2Impact(
            op_kind=norm,
            evicts_hot_l2=True,
            eviction_pct=100.0,
            b300_cold_dram_lat_mult=1.97,
            sm120_cold_dram_lat_mult=7.07,
            tma_parity_min_bytes_per_sm=B300_TMA_CE_PARITY_MIN_BYTES_PER_SM,
            guidance=(
                "On-device CE D2D / Memset evict 100% of hot L2 and inflate cold-DRAM latency "
                "(1.97x B300 HBM3e, 7.07x SM120 GDDR7). For slab scrubbing without wiping Zone A "
                "weights, use a streaming L2-bypass SM store kernel (st.global.wt/cs with "
                "L2::evict_first); when overlapping TMA || CE D2D, keep >= 96 KB/SM TMA in flight "
                "for 50:50 Little's-Law parity."
            ),
        )
    raise ValueError(f"Unsupported Copy Engine op_kind: {op_kind!r} (expected h2d/d2h/d2d/memset)")


def quantize_b300_l2_persist_ways(requested_bytes: int) -> L2PersistQuantization:
    """Compute exact 16-way B300 L2 `.EL` persistence staircase (`max(1, min(10, ceil(P / 7.90625 MiB)))`)."""
    if requested_bytes < 0:
        raise ValueError(f"requested_bytes must be >= 0, got {requested_bytes}")
    ways = 1 if requested_bytes == 0 else min(
        B300_L2_MAX_PERSIST_WAYS,
        max(1, int(math.ceil(requested_bytes / float(B300_L2_WAY_BYTES)))),
    )
    alloc_bytes = ways * B300_L2_WAY_BYTES
    crosses_cliff = ways >= 8 and requested_bytes > B300_L2_HALF_CLIFF_BYTES
    # Also flag requesting >= 63.25 MiB (e.g. 64 MiB jumps straight to 9/16 = 71.16 MiB!).
    safe_48 = requested_bytes <= B300_L2_SAFE_PERSIST_MAX_MB * 1024 * 1024
    if requested_bytes == 0:
        guide = "P=0 still reserves a hardwired 1/16-way (7.91 MiB) floor for L2::evict_last fills."
    elif safe_48:
        guide = (
            f"Safe B300 L2 persist budget ({ways}/16 ways = {alloc_bytes / (1024*1024):.2f} MiB, "
            f"<= {B300_L2_SAFE_PERSIST_MAX_MB} MiB cap; avoids 63.25 MiB half-L2 write cliff)."
        )
    elif crosses_cliff:
        guide = (
            f"DANGER: {requested_bytes / (1024*1024):.2f} MiB quantizes to {ways}/16 ways "
            f"({alloc_bytes / (1024*1024):.2f} MiB > 63.25 MiB cliff), collapsing pure STG by "
            "-51.2% and R+W copy by -35.7%; cap at <= 48 MiB (<= 7/16 ways)."
        )
    else:
        guide = (
            f"Allocated {ways}/16 ways ({alloc_bytes / (1024*1024):.2f} MiB); recommended serving "
            f"cap is <= {B300_L2_SAFE_PERSIST_MAX_MB} MiB to keep headroom below the 63.25 MiB cliff."
        )
    return L2PersistQuantization(
        requested_bytes=int(requested_bytes),
        allocated_ways=ways,
        allocated_bytes=alloc_bytes,
        remaining_normal_ways=B300_L2_WAYS - ways,
        crosses_half_l2_cliff=crosses_cliff,
        within_safe_48mb_budget=safe_48,
        guidance=guide,
    )


def recommend_ldg_l2_hint(
    row_bytes: int,
    *,
    access_pattern: str = "sparse",
    compute_capability: tuple[int, int] = (10, 3),
    reuse_in_l2: bool = False,
    bypass_l1: bool = False,
) -> L2GatherPolicy:
    """Recommend exact PTX L2 promotion hint and optional `createpolicy` `desc[UR]` rescue.

    Encodes Note #021:
      - On B300 (`sm_103a`), bare `L2::NONE` silently promotes every miss to `128 B`. Explicit
        `L2::64B` (`LDG.E.LTC64B`) on `<= 64 B` sparse gathers saves `112.6-153.6 W` GPU
        (`59.1-79.0 W` HBM3e) with `+2.0%` real EmbeddingBag BW and `0.0%` penalty.
      - Never emit `L2::256B` on sparse gathers (`-33%..-37%` BW collapse, `2.64x` `mJ/GB`).
      - When `bypass_l1=True` (`L1::no_allocate`) and `reuse_in_l2=True`, attach explicit
        `createpolicy.fractional.L2::evict_normal.b64` (`desc[0x16f00000_00000000]`) so bare
        `LDG.E.NA.128` does not silently collapse to `1/16`-way `.EF`!
    """
    if row_bytes <= 0:
        raise ValueError(f"row_bytes must be positive, got {row_bytes}")
    pat = access_pattern.strip().lower()
    if pat not in ("sparse", "sequential", "dense"):
        raise ValueError(f"access_pattern must be 'sparse', 'sequential', or 'dense', got {access_pattern!r}")

    is_b300 = compute_capability == (10, 3)
    if pat == "sparse":
        if is_b300:
            if row_bytes <= 64:
                hint, sass_mod = "L2::64B", "LTC64B"
                benefit = (
                    "B300 L2::64B cuts silent 128B L2::NONE over-fetch in half: saves -112.6..-153.6 W "
                    "GPU / -59.1..-79.0 W HBM3e (+2.0% BW on 4 GiB BF16 EmbeddingBag)."
                )
            else:
                hint, sass_mod = "L2::128B", "LTC128B"
                benefit = "B300 >=128B sparse row matches native 128B line width (avoid L2::256B -37% cliff)."
        else:
            if row_bytes <= 32:
                hint, sass_mod = "L2::NONE", ""
                benefit = "SM120 L2::NONE fetches a single 32B GDDR7 sector with zero over-fetch."
            elif row_bytes <= 64:
                hint, sass_mod = "L2::64B", "LTC64B"
                benefit = "SM120 L2::64B fetches 64B cleanly without crossing into unused upper sectors."
            else:
                hint, sass_mod = "L2::128B", "LTC128B"
                benefit = "SM120 L2::128B matches full cache line (L2::256B is hardware-clamped to 128B)."
    else:
        hint, sass_mod = "L2::128B", "LTC128B"
        benefit = (
            "Dense/sequential stream: L2::128B matches peak HBM3e/GDDR7 BW (L2::256B gives 0.0% "
            "sequential gain on B300; prefer LDG.256 or UTMALDG for +18.1% HBM3e BW)."
        )

    needs_desc = bool(bypass_l1 and reuse_in_l2)
    desc_hi = DESC_UR_HI_EVICT_NORMAL if needs_desc else None
    hint_qual = "" if hint == "L2::NONE" else f".{hint}"
    if needs_desc:
        recipe = (
            'asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));\n'
            f'asm volatile("ld.global.L1::no_allocate{hint_qual}.L2::cache_hint.v4.b32 '
            '{%0,%1,%2,%3}, [%4], %5;" ...);'
        )
        benefit += " Explicit desc[0x16f00000_00000000] rescues LDG.E.NA.128 from 1-way .EF demotion."
    elif bypass_l1:
        recipe = f'asm volatile("ld.global.L1::no_allocate{hint_qual}.v4.b32 {{%0,%1,%2,%3}}, [%4];" ...);'
    else:
        recipe = f'asm volatile("ld.global.ca{hint_qual}.v4.b32 {{%0,%1,%2,%3}}, [%4];" ...);'

    return L2GatherPolicy(
        compute_capability=compute_capability,
        row_bytes=int(row_bytes),
        access_pattern=pat,
        ptx_l2_hint=hint,
        sass_modifier=sass_mod,
        needs_createpolicy_desc=needs_desc,
        desc_ur_hi=desc_hi,
        ptx_recipe=recipe,
        expected_benefit=benefit,
    )


def recommend_tma_l2_promotion(
    *,
    partial_x_oob: bool = False,
    inner_box_bytes: int = 128,
    compute_capability: tuple[int, int] = (10, 3),
) -> TmaL2PromotionAdvice:
    """Return architecture-specific `CUtensorMapL2promotion` and box-width advice (Note #022)."""
    if inner_box_bytes <= 0:
        raise ValueError(f"inner_box_bytes must be positive, got {inner_box_bytes}")
    is_b300 = compute_capability == (10, 3)
    width_ok = inner_box_bytes >= 64
    utmapf_q = B300_UTMAPF_QUEUE_BYTES if is_b300 else SM120_UTMAPF_QUEUE_BYTES
    bdp = B300_L2_HOT_TMA_BDP_BYTES_PER_SM if is_b300 else SM120_UTMAPF_QUEUE_BYTES

    if partial_x_oob:
        if is_b300:
            enum_val = CU_TENSOR_MAP_L2_PROMOTION_L2_64B
            enum_name = "CU_TENSOR_MAP_L2_PROMOTION_L2_64B"
            guide = (
                "B300 partial X-OOB: use explicit L2_64B (0b01) to unlock 64B sector skipping "
                "(+30% at 192B/row: 9.36 vs 7.20 TB/s; L2_NONE silently promotes to 128B)."
            )
        else:
            enum_val = CU_TENSOR_MAP_L2_PROMOTION_NONE
            enum_name = "CU_TENSOR_MAP_L2_PROMOTION_NONE"
            guide = (
                "SM120 partial X-OOB: use L2_NONE (0b00, 32B sectors) — beats CUTLASS/FA default "
                "L2_128B by 1.98x at 64B/row and 2.18x at 32B/row (9.16 vs 4.21 TB/s)."
            )
    else:
        if is_b300:
            enum_val = CU_TENSOR_MAP_L2_PROMOTION_L2_128B
            enum_name = "CU_TENSOR_MAP_L2_PROMOTION_L2_128B"
            guide = (
                "B300 full-tile TMA: L2_128B matches peak HBM3e BW without L2_256B over-fetch; "
                "keep >= 192 KB/SM (12x16 KB) in flight for 31.66 TB/s L2-hot TMA BDP and pace "
                "UTMAPF bursts within 192 KiB/SM (UTMAPF fills home-die L2 only)."
            )
        else:
            enum_val = CU_TENSOR_MAP_L2_PROMOTION_L2_128B
            enum_name = "CU_TENSOR_MAP_L2_PROMOTION_L2_128B"
            guide = (
                "SM120 full-tile TMA: L2_128B reaches peak GDDR7 BW; pace UTMAPF within 128 KiB/SM."
            )

    if not width_ok:
        guide += (
            f" WARNING: inner_box_bytes={inner_box_bytes} < 64 B triggers the exact 0.500x "
            "1 row/tick TMA address-generator ceiling on both B300 and SM120; widen inner box >= 64 B."
        )

    return TmaL2PromotionAdvice(
        compute_capability=compute_capability,
        l2_promotion_enum=enum_val,
        l2_promotion_name=enum_name,
        inner_box_width_ok=width_ok,
        utmapf_queue_bytes=utmapf_q,
        l2_hot_bdp_bytes_per_sm=bdp,
        guidance=guide,
    )


def validate_tma_swizzle_direction(swizzle_mode: str, direction: str) -> str:
    """Fail-closed validator for Blackwell's asymmetric mirror swizzle `CUDA 715` traps (Note #022).

    `cuTensorMapEncodeTiled` returns `CUDA_SUCCESS` for both modes, yet on both `sm_103a` and
    `sm_120a`:
      - `SWIZZLE_128B_ATOM_32B_FLIP_8B` passes Load/Prefetch and hard-traps `CUDA 715` on Store/Reduce.
      - `SWIZZLE_128B_ATOM_64B` passes Store/Reduce/Prefetch and hard-traps `CUDA 715` on Load.
    """
    swz = swizzle_mode.strip().upper()
    if swz.startswith("CU_TENSOR_MAP_"):
        swz = swz[len("CU_TENSOR_MAP_") :]
    if swz not in TMA_SWIZZLE_VALID_DIRECTIONS:
        raise ValueError(f"Unknown TMA swizzle mode: {swizzle_mode!r}")
    dir_norm = direction.strip().lower()
    if dir_norm not in ("load", "store", "reduce", "prefetch"):
        raise ValueError(f"Unknown TMA direction: {direction!r} (expected load/store/reduce/prefetch)")
    allowed = TMA_SWIZZLE_VALID_DIRECTIONS[swz]
    if dir_norm not in allowed:
        raise ValueError(
            f"Illegal Blackwell TMA mirror swizzle {swz} for direction={dir_norm!r}: "
            f"traps CUDA_ERROR_ILLEGAL_INSTRUCTION (rc=715) on sm_103a and sm_120a "
            f"(allowed directions: {sorted(allowed)})."
        )
    return swz


__all__ = [
    "B300_BASE_CLOCK_MHZ",
    "B300_GPC_DOMAINS",
    "B300_L2_HALF_CLIFF_BYTES",
    "B300_L2_HOT_TMA_BDP_BYTES_PER_SM",
    "B300_L2_MAX_PERSIST_WAYS",
    "B300_L2_SAFE_PERSIST_MAX_MB",
    "B300_L2_TOTAL_BYTES",
    "B300_L2_WAYS",
    "B300_L2_WAY_BYTES",
    "B300_MAX_CLUSTER_GPC_ORDER",
    "B300_SM_COSCHED_ALIGNMENT",
    "B300_SM_COUNT",
    "B300_STRETCHED_CLOCK_MHZ",
    "B300_TC_STRETCHER_RATIO",
    "B300_TMA_CE_PARITY_MIN_BYTES_PER_SM",
    "B300_UTMAPF_QUEUE_BYTES",
    "B300_ZERO_LEAK_MAGIC_SPLITS",
    "CU_DEV_SM_RESOURCE_SPLIT_DEFAULT",
    "CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING",
    "CU_DEV_SM_RESOURCE_SPLIT_MAX_POTENTIAL_CLUSTER_SIZE",
    "CU_TENSOR_MAP_L2_PROMOTION_L2_128B",
    "CU_TENSOR_MAP_L2_PROMOTION_L2_256B",
    "CU_TENSOR_MAP_L2_PROMOTION_L2_64B",
    "CU_TENSOR_MAP_L2_PROMOTION_NONE",
    "CeL2Impact",
    "DESC_UR_HI_EVICT_FIRST",
    "DESC_UR_HI_EVICT_LAST",
    "DESC_UR_HI_EVICT_NORMAL",
    "DESC_UR_HI_EVICT_UNCHANGED",
    "ENV_B300_GREENCTX_SPLIT",
    "GreenCtxSplitPlan",
    "L2GatherPolicy",
    "L2PersistQuantization",
    "SM120_UTMAPF_QUEUE_BYTES",
    "TMA_SWIZZLE_VALID_DIRECTIONS",
    "TmaL2PromotionAdvice",
    "b300_smid_to_die",
    "b300_smid_to_gpc",
    "classify_ce_l2_impact",
    "quantize_b300_l2_persist_ways",
    "recommend_ldg_l2_hint",
    "recommend_tma_l2_promotion",
    "select_b300_zero_leak_split",
    "validate_b300_greenctx_split",
    "validate_tma_swizzle_direction",
]
