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
B300_TC_STRETCHER_DISENGAGE_KNEE_MHZ = (1690, 1790)  # RD10 X5 tightened disengagement band (r=0.983 @ 1683, 0.944 @ 1791)

# RD11 DD-B300-1B: single-die safe SM counts under MAX_POTENTIAL_CLUSTER_SIZE (0x2) on 76+72 B300
# (32, 72, 76, and 2x72 still straddle dies under all split flags).
B300_SINGLE_DIE_MAX_CLUSTER_SPLITS: tuple[int, ...] = (8, 16, 24, 48, 64)

# RD11 DD-B300-3A: B300 Dynamic MPS collision & UVM cure ceiling (sum <= 90%, e.g. 80/10 -> 0 UVM freezes;
# 10/84 = 94% already collides +8.0%, 90/10 = 100% explodes +78.9% and bleeds 54-72 >5 ms UVM freezes).
B300_DYN_MPS_MAX_SUM_PCT = 90

# RD10 X1 & X-SM120-1A exact cluster domain vectors (sum_{N_g >= C} floor(B * N_g / C)):
#   - B300 (11 domains, 76+72=148 SMs; SM 142..147 blacklisted at C>=3; relinquish_alloc_permit unlocks
#     floor(512/NCOLS) up to 16 CTAs/SM non-cluster and 8 CTAs/SM clustered 1CTA & 2CTA).
#   - SM120 (12 domains, 10x16 + 2x14 = 188 SMs; Domains 0&1 blacklisted at C=15/16; C=9 strands 80 SMs;
#     hard 2 CTAs/SM cluster residency cap even at clusterDim=(1,1,1)).
B300_CLUSTER_DOMAINS: tuple[int, ...] = (18, 18, 18, 18, 2, 2, 20, 20, 20, 10, 2)
SM120_CLUSTER_DOMAINS: tuple[int, ...] = (14, 14, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16)

# RD11/RD13 Front AA & Front HH TMA descriptor queue depth, G2S:S2G port & mbarrier limits
# Note (RD13 HH-SM120-2b / HH-B300-1b): SYNCS.ARRIVE.TRANS64 consumes 0 TMA queue slots on BOTH chips!
B300_TMA_1D_QUEUE_SLOTS = 128            # TMA2D exact 128 slots (128->129); STAGES=16..32 wins +45.7..+96.3%
B300_TMA_GATHER4_QUEUE_SLOTS = (120, 122)  # RD13 HH-B300-1b: GATHER4 cliffs 6-8 slots earlier (480-488 rows/SM)
SM120_TMA_1D_QUEUE_SLOTS = 15            # 14 physical entries (8 active + 6 FIFO) + 1 issue skid latch (15 unr / 14 loop)
SM120_TMA_QUEUE_PHYSICAL_SLOTS = 14      # GATHER4 >= 256 B & 3D+ drop 1 slot (13 loop / 14 unr)
B300_L2_RETURN_BYTES_PER_CY_SM = 128     # 4x SM120 (32 B/cy/SM)
B300_TMA_G2S_BYTES_PER_CY_SM = 125.9     # RD13 HH-B300-3c: 4x SM120, 4:1 G2S:S2G (1 row/cy x min(box_w, 128 B))
B300_TMA_S2G_BYTES_PER_CY_SM = 31.88     # B300 1-SM TMA S2G port across IF=4..24
SM120_TMA_G2S_BYTES_PER_CY_SM = 31.8     # SM120 1-SM G2S == S2G == 31.8 B/cy/SM
BLACKWELL_MBAR_EXPECT_TX_LIMIT = 1 << 20         # 1,048,576 B: single-call >= 2^20 traps rc=719 (RD13 HH-B300-2b)
BLACKWELL_MBAR_EXPECT_TX_MAX_BYTES = (1 << 20) - 1  # 1,048,575 B legal single-call max
BLACKWELL_3WG_CTAPOOL_MAX_REG_SUM = 504          # RD13 II-6: hard 3-WG CTAPOOL cap (3x168; >504 deadlocks TRY_ALLOC!)

# RD11 P0 Two-Layer GreenCtx Escape & DevGraph TailLaunch drain race guardrail summary:
#   - Layer 1 (CDP2 uncurable): cudaLaunchDevice escapes CUgreenCtx onto all SMs on SM120 & B300.
#   - Layer 2 (explicit graphs): cudaGraphAddKernelNode created under PrimaryCtx escapes CUgreenCtx;
#     cure via (a) cudaStreamBeginCapture(st_small), (b) cuCtxPushCurrent(ctx_small) BEFORE
#     cudaGraphConditionalHandleCreate + AddKernelNode, or (c) Driver CUkernel + ctx_small.
#   - Drain race: cudaDeviceSynchronize() does NOT drain DevGraph TailLaunch children on a GreenCtx
#     stream (returns 0.01 ms, done=0); always call cudaStreamSynchronize(st_small)!
GREENCTX_TWO_LAYER_ESCAPE_GUARDRAIL = (
    "Forbid CDP2 under CUgreenCtx; create graphs via StreamCapture, cuCtxPushCurrent(ctx_small) before "
    "HandleCreate+AddKernelNode, or Driver CUkernel+ctx_small; drain DevGraph TailLaunch via cudaStreamSynchronize."
)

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
VALID_WORKLOAD_KINDS: frozenset[str] = frozenset({"compute", "memory_decode"})

# RD7 #026 B300 cluster Wave-1 ceilings (clusters cannot span GPCs; harvested GPCs strand remainders)
B300_CLUSTER4_MAX_WAVE1_CTAS = 132   # 33 clusters (16 stranded SMs; 136..148 -> 2.00x Wave-2 cliff)
B300_CLUSTER8_MAX_WAVE1_CTAS = 120   # 15 clusters (28 stranded SMs; 128..148 -> 2.00x Wave-2 cliff)
B300_CLUSTER16_MAX_WAVE1_CTAS = 112  #  7 clusters across 7 GPCs with >=16 SMs (36 stranded SMs)

# RD7 #026 SM120 (188-SM RTX PRO 6000 Blackwell) MPS TPC-quantization & Pareto constants
SM120_SM_COUNT = 188
SM120_FORBIDDEN_MPS_PCTS: frozenset[int] = frozenset({25, 74})
SM120_PARETO_MPS_PAIR: tuple[int, int] = (26, 75)  # 26% -> 48 SMs, 75% -> 140 SMs
CUDA_DEVICE_MAX_CONNECTIONS_RECOMMENDED = 32

# RD14 Front NN certified Copy Engine, LAZY module-loading & cuBLAS split-K constants
CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE = 0x1
BLACKWELL_H2D_BATCH_INLINE_CLIFF_BYTES = 24_576      # <= 24,576 B inline COMPUTE; >= 24,577 B ASYNC_MEMCPY
BLACKWELL_H2D_LOOP_SPILL_THRESHOLD_BYTES = 1_024     # <= 1,024 B unlimited inline; 1,025..24,576 B 2-slot spill
BLACKWELL_MEMCPY_BATCH_CAP_RANGE: tuple[int, int] = (64, 128)
B300_MIN_SAFE_CUBLAS_VERSION = 130802                # cuBLAS >= 13.8.2.12 fixes ALGO_ID=66 & TF32/sm=16 losses
B300_CUBLAS_SPLITK_BROKEN_ALGO_ID = 66
B300_CUBLAS_SPLITK_TILE_BYTES = 128                  # B = 128 / sizeof(dtype) (FP16/BF16=64, FP8=128, TF32=32)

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

# RD13 P0 (HH-SM120-4b / HH-B300-3a): full absolute-SMEM swizzle period alignment.
# Any non-NONE swizzle at 0x080 phase (128 B aligned but not full period) causes 100% silent
# data corruption with ZERO CUDA 716 trap! All modes (incl. NONE) require >= 128 B (rc=716).
TMA_SWIZZLE_REQUIRED_ALIGNMENT_BYTES: dict[str, int] = {
    "SWIZZLE_NONE": 128,
    "SWIZZLE_32B": 256,
    "SWIZZLE_64B": 512,
    "SWIZZLE_128B": 1024,
    "SWIZZLE_128B_ATOM_32B": 512,
    "SWIZZLE_128B_ATOM_32B_FLIP_8B": 512,
    "SWIZZLE_128B_ATOM_64B": 256,
}

# Swizzle span width in bytes (used by RD13 B300 UTMALDG.3D.W128 sparse-stride footprint law)
TMA_SWIZZLE_SPAN_BYTES: dict[str, int] = {
    "SWIZZLE_NONE": 16,
    "SWIZZLE_32B": 32,
    "SWIZZLE_64B": 64,
    "SWIZZLE_128B": 128,
    "SWIZZLE_128B_ATOM_32B": 128,
    "SWIZZLE_128B_ATOM_32B_FLIP_8B": 128,
    "SWIZZLE_128B_ATOM_64B": 128,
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
    workload_kind: str = "compute"


@dataclass(frozen=True)
class B300ClusterGridVerdict:
    """Validated B300 thread-block cluster Wave-1 ceiling verdict (RD7 #026)."""

    grid_ctas: int
    cluster_size: int
    max_wave1_ctas: int
    stranded_sms: int
    waves: int
    fits_single_wave: bool
    guidance: str


@dataclass(frozen=True)
class Sm120MpsVerdict:
    """Validated 188-SM SM120 MPS active-thread-percentage verdict & Pareto frontier (RD7 #026)."""

    mps_pct: int
    total_sms: int
    allocated_sms: int
    pareto_frontier: str
    guidance: str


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
    tmu_l2_note: str = ""


@dataclass(frozen=True)
class MemcpyBatchPolicy:
    """Certified RD14 (`NN-1..NN-4`, `NN-S2`, `NN-S3`) `cuMemcpyBatchAsync` channel & batching policy."""

    arch: str
    piece_bytes: int
    total_pieces: int
    direction: str
    channel_without_flags: str
    require_prefer_overlap_flag: bool
    memcpy_flags: int
    allow_event_disable_timing_fallback: bool
    fallback_recipe: str
    recommended_batch_cap: int | None
    recommended_cap_range: tuple[int, int]
    h2d_loop_regime: str
    guidance: str


@dataclass(frozen=True)
class LazyModuleLoadingVerdict:
    """Certified RD14 (`NN-5`, `NN-S4`) `CUDA_MODULE_LOADING=LAZY` + `cuStreamWaitValue*` safety verdict."""

    module_loading_mode: str
    safe: bool
    cure: str
    nonblocking_stream_is_unsafe: bool
    guidance: str


@dataclass(frozen=True)
class CublasVersionVerdict:
    """Certified RD14 (`NN-9`, `NN-10`, `NN-S1`) cuBLAS `ALGO_ID=66` split-K version & arch verdict."""

    arch: str
    cublas_version: int
    min_safe_version: int
    safe: bool
    sm120_arch_immune: bool
    sm_count_target_safe: bool
    guidance: str


@dataclass(frozen=True)
class Fp4MmaPortability:
    """Certified RD14 (`MM-1..MM-3` + GPU 6 `threeway_audit`) Blackwell Gen-2 FP4 MMA portability law."""

    law_name: str
    equivalence: str
    q_formula: str
    merge_group_k: int
    max_r_minus_s: int
    accumulator_span_bits: int
    sm120_vs_b300_diffs: int
    sm120_vs_b300_checked: int
    b200_identical_divergences: int
    cta_group_2_vs_1_diffs: int
    cta_group_2_vs_1_checked: int
    mxf4_k96_2cta_supported: bool
    sm120_188sm_determinism_checked: int
    summary: str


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


@dataclass(frozen=True)
class W128Footprint:
    """Certified RD13 B300 `UTMALDG.3D.W128` transfer, SMEM & right-halo footprint (`HH-B300-2a`)."""

    c_bytes: int
    w_halo: int
    swizzle_mode: str
    swizzle_span_bytes: int
    total_pixels: int
    expect_tx_bytes: int
    smem_stride_bytes: int
    smem_bytes: int
    sparse_stride_doubled: bool
    required_smem_align_bytes: int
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
    workload_kind: str = "compute",
) -> GreenCtxSplitPlan:
    """Evaluate GPC fracturing and `15/16` TC clock-stretcher leakage for a 2-way B300 split.

    RD7 #026 matched-40-CTA compute vs. memory-decode dichotomy:
      - `workload_kind="compute"` (default): use `MAX_POTENTIAL_CLUSTER_SIZE` (`0x2`) with
        `40+108` (`G5+G6`) or `96+52` (`G1+G2+G5+G6+G7`) for `0/8` fractured GPCs (avoids
        `+6.28%..+6.66%` `16/15` straggler tax).
      - `workload_kind="memory_decode"`: on 40-SM memory-bound Decode (`512 MiB` GEMV), 5-GPC
        `DEFAULT` (`0x0`) fan-out outperforms 2-GPC `MAX_POTENTIAL_CLUSTER_SIZE` (`0x2`) by
        `+1.9%..+6.7%` (`5,513 vs 5,167 GB/s` sub-TDP, `4,805 vs 4,525` P-L2, `3,840 vs 3,767`
        P-HBM) because L2/NoC fan-out overwhelms the `15/16` SM clock stretch.
    """
    kind = workload_kind.strip().lower()
    if kind not in VALID_WORKLOAD_KINDS:
        raise ValueError(
            f"workload_kind must be one of {sorted(VALID_WORKLOAD_KINDS)}, got {workload_kind!r}"
        )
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
        # Default flags=0 stripes across GPCs rather than packing whole GPCs -> fractures GPCs.
        all_gpcs = tuple(sorted(B300_GPC_DOMAINS))
        if kind == "memory_decode":
            return GreenCtxSplitPlan(
                enabled=True,
                primary_sms=actual_primary,
                remaining_sms=actual_remaining,
                flags=flags,
                primary_gpcs=all_gpcs,
                remaining_gpcs=all_gpcs,
                fractured_gpcs=all_gpcs,
                is_zero_leak=False,
                estimated_sibling_leak_pct=0.0,
                recommendation=(
                    f"RD7 #026 memory_decode split {actual_primary}+{actual_remaining} with "
                    "DEFAULT (0x0): 5-GPC L2/NoC fan-out wins +1.9%..+6.7% BW on memory-bound "
                    "40-SM Decode (5,513 vs 5,167 GB/s sub-TDP, 4,805 vs 4,525 P-L2, "
                    "3,840 vs 3,767 P-HBM), outweighing the 15/16 SM clock stretch."
                ),
                workload_kind=kind,
            )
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
                "(up to +6.47% compute sibling wall-clock damage); pass "
                "CU_DEV_SM_RESOURCE_SPLIT_MAX_POTENTIAL_CLUSTER_SIZE (0x2) with 40+108 or 96+52 "
                "(or workload_kind='memory_decode' for 40-SM memory-bound Decode +1.9%..+6.7% fan-out)."
            ),
            workload_kind=kind,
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
        if kind == "memory_decode":
            rec = (
                f"Zero-leak B300 split {actual_primary}+{actual_remaining} with "
                "MAX_POTENTIAL_CLUSTER_SIZE (0x2): 0/8 fractured GPCs, ideal for compute-bound "
                "slices; for memory-bound 40-SM Decode, DEFAULT (0x0) 5-GPC fan-out gains +1.9%..+6.7% BW."
            )
        else:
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
        workload_kind=kind,
    )


def select_b300_zero_leak_split(
    target_primary_sms: int | None = None,
    *,
    total_sms: int = B300_SM_COUNT,
    compute_capability: tuple[int, int] = (10, 3),
    env: Mapping[str, str] | None = None,
    workload_kind: str = "compute",
) -> GreenCtxSplitPlan:
    """Opt-in selector returning a verified B300 split (`40+108` or `96+52`), workload-aware (#026).

    When `workload_kind="compute"` (default), uses `MAX_POTENTIAL_CLUSTER_SIZE` (`0x2`) for `0/8`
    fractured GPCs. When `workload_kind="memory_decode"`, selects `DEFAULT` (`0x0`) 5-GPC fan-out
    (`+1.9%..+6.7%` higher Decode BW at 40 SMs). Fails closed (`enabled=False`) on non-`sm_103a`
    GPUs or non-148-SM SKUs.
    """
    kind = workload_kind.strip().lower()
    if kind not in VALID_WORKLOAD_KINDS:
        raise ValueError(
            f"workload_kind must be one of {sorted(VALID_WORKLOAD_KINDS)}, got {workload_kind!r}"
        )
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
                workload_kind=kind,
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
            workload_kind=kind,
        )

    best = min(B300_ZERO_LEAK_MAGIC_SPLITS, key=lambda pair: abs(pair[0] - int(target_primary_sms)))
    split_flags = (
        CU_DEV_SM_RESOURCE_SPLIT_DEFAULT
        if kind == "memory_decode"
        else CU_DEV_SM_RESOURCE_SPLIT_MAX_POTENTIAL_CLUSTER_SIZE
    )
    return validate_b300_greenctx_split(
        best[0],
        flags=split_flags,
        total_sms=total_sms,
        workload_kind=kind,
    )


def validate_b300_cluster_grid(
    grid_ctas: int,
    cluster_size: int,
    *,
    total_sms: int = B300_SM_COUNT,
    allow_multiwave: bool = False,
) -> B300ClusterGridVerdict:
    """Validate B300 thread-block cluster grids against GPC-stranding Wave-2 cliffs (RD7 #026).

    Because Blackwell clusters cannot span GPC boundaries, 148-SM B300 caps Wave 1 at:
      - `cluster_size = 4`: **`132` CTAs** (`33` clusters; `16` stranded SMs, `136..148` -> `2.00x` cliff).
      - `cluster_size = 8`: **`120` CTAs** (`15` clusters; `28` stranded SMs, `128..148` -> `2.00x` cliff).
      - `cluster_size = 16`: **`112` CTAs** (`7` clusters; `36` stranded SMs).
    """
    if total_sms != B300_SM_COUNT:
        raise ValueError(
            f"B300 cluster ceilings are verified for {B300_SM_COUNT}-SM B300 SXM6 AC; got {total_sms}"
        )
    if cluster_size not in (1, 2, 4, 8, 16):
        raise ValueError(f"cluster_size must be one of (1, 2, 4, 8, 16), got {cluster_size}")
    if grid_ctas <= 0:
        raise ValueError(f"grid_ctas must be positive, got {grid_ctas}")
    if (grid_ctas % cluster_size) != 0:
        raise ValueError(
            f"grid_ctas={grid_ctas} must be an integer multiple of cluster_size={cluster_size}"
        )

    max_wave1_map = {
        1: B300_SM_COUNT,
        2: B300_SM_COUNT,
        4: B300_CLUSTER4_MAX_WAVE1_CTAS,
        8: B300_CLUSTER8_MAX_WAVE1_CTAS,
        16: B300_CLUSTER16_MAX_WAVE1_CTAS,
    }
    max_w1 = max_wave1_map[cluster_size]
    stranded = total_sms - max_w1
    waves = int(math.ceil(grid_ctas / float(max_w1)))
    fits = grid_ctas <= max_w1

    if not fits and not allow_multiwave:
        raise ValueError(
            f"B300 cluster_size={cluster_size} grid_ctas={grid_ctas} exceeds Wave-1 ceiling "
            f"{max_w1} CTAs ({stranded} stranded SMs across harvested GPCs), triggering a "
            f"{waves}.00x Wave-{waves} cliff; cap persistent grids at <= {max_w1} CTAs."
        )

    if fits:
        guide = (
            f"B300 cluster_size={cluster_size} grid_ctas={grid_ctas} fits cleanly in Wave 1 "
            f"(<= {max_w1} CTAs; {stranded} SMs stranded by GPC boundaries)."
        )
    else:
        guide = (
            f"Multi-wave B300 cluster_size={cluster_size} grid_ctas={grid_ctas} spans {waves} waves "
            f"(Wave-1 ceiling = {max_w1} CTAs, {stranded} stranded SMs); avoid persistent grids "
            f"in ({max_w1 + cluster_size}..{total_sms}] which pay a 2.00x Wave-2 cliff."
        )
    return B300ClusterGridVerdict(
        grid_ctas=int(grid_ctas),
        cluster_size=int(cluster_size),
        max_wave1_ctas=max_w1,
        stranded_sms=stranded,
        waves=waves,
        fits_single_wave=fits,
        guidance=guide,
    )


def recommend_sm120_mps_pct(target_sms: int, *, total_sms: int = SM120_SM_COUNT) -> int:
    """Return smallest `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` achieving `>= target_sms` after TPC floor."""
    if total_sms <= 0 or (total_sms % 2) != 0:
        raise ValueError(f"total_sms must be a positive even SM count, got {total_sms}")
    if target_sms <= 0 or target_sms > total_sms:
        raise ValueError(f"target_sms must be in [1, {total_sms}], got {target_sms}")
    pct = max(1, min(100, int(math.ceil((target_sms * 100) / float(total_sms)))))
    while pct < 100 and (((pct * total_sms) // 100) & ~1) < target_sms:
        pct += 1
    return pct


def validate_sm120_mps_pct(
    mps_pct: int,
    *,
    target_sms: int | None = None,
    total_sms: int = SM120_SM_COUNT,
) -> Sm120MpsVerdict:
    """Fail-closed validator for SM120 `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` quantization traps (#026).

    On 188-SM SM120 (RTX PRO 6000 Blackwell), CUDA MPS floors `pct * 188 / 100` to 2-SM TPCs:
      - `25%` -> **`46` SMs** (NOT `48`! Triggers a `+40.6%` Wave-2 cliff on 48-CTA decode grids; use `26%`).
      - `74%` -> **`138` SMs** (NOT `140`! Triggers a `-17.4%` 5th-wave tail on 560-CTA prefill; use `75%`).
      - Honest zero-tail Pareto frontier (`MPS 26%+75%` vs `GreenCtx 48+140`):
        P-GDDR `+30.1%` Decode (`785.9 vs 604.1 GB/s`) at `-12.0%` Prefill (`187.0 vs 212.6 TF/s`);
        P-L2 `+17.2%` Decode (`1,908.0 vs 1,628.1 GB/s`) at `-17.6%` Prefill (`201.2 vs 244.2 TF/s`).
    """
    if not isinstance(mps_pct, int) or isinstance(mps_pct, bool) or not (1 <= mps_pct <= 100):
        raise ValueError(f"mps_pct must be an integer in [1, 100], got {mps_pct!r}")
    if total_sms <= 0 or (total_sms % 2) != 0:
        raise ValueError(f"total_sms must be a positive even SM count, got {total_sms}")

    allocated = ((mps_pct * total_sms) // 100) & ~1
    if total_sms == SM120_SM_COUNT and mps_pct == 25:
        raise ValueError(
            "SM120 MPS 25% floors to 46 SMs (not 48), triggering a +40.6% Wave-2 cliff on "
            "48-CTA decode grids; use 26% (48 SMs) on the 26%+75% Pareto frontier."
        )
    if total_sms == SM120_SM_COUNT and mps_pct == 74:
        raise ValueError(
            "SM120 MPS 74% floors to 138 SMs (not 140), triggering a -17.4% 5th-wave tail on "
            "560-CTA prefill grids; use 75% (140 SMs) on the 26%+75% Pareto frontier."
        )
    if target_sms is not None and allocated < target_sms:
        rec_pct = recommend_sm120_mps_pct(target_sms, total_sms=total_sms)
        raise ValueError(
            f"MPS {mps_pct}% on {total_sms}-SM GPU floors to {allocated} SMs (< requested "
            f"target_sms={target_sms}); raise to >= {rec_pct}% to avoid wave-quantization cliffs."
        )

    pareto = (
        "SM120 MPS 26%+75% (48+140 SMs) vs GreenCtx 48+140 Pareto frontier: "
        "P-GDDR +30.1% Decode (785.9 vs 604.1 GB/s) at -12.0% Prefill (187.0 vs 212.6 TF/s); "
        "P-L2 +17.2% Decode (1,908.0 vs 1,628.1 GB/s) at -17.6% Prefill (201.2 vs 244.2 TF/s)."
    )
    guide = (
        f"Valid SM120 MPS allocation: {mps_pct}% -> {allocated}/{total_sms} SMs (2-SM TPC aligned). "
        + pareto
    )
    return Sm120MpsVerdict(
        mps_pct=mps_pct,
        total_sms=total_sms,
        allocated_sms=allocated,
        pareto_frontier=pareto,
        guidance=guide,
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

    Encodes Note #021 & RD14 Front LL (`LL-2`, `LL-5`, `LL-6`, `LL-7`, `LL-8`):
      - On B300 (`sm_103a`), bare `L2::NONE` silently promotes every miss to `128 B`. Explicit
        `L2::64B` (`LDG.E.LTC64B`) on `<= 64 B` sparse gathers saves `112.6-153.6 W` GPU
        (`59.1-79.0 W` HBM3e) with `+2.0%` real EmbeddingBag BW and `0.0%` penalty.
      - Never emit `L2::256B` on sparse gathers (`-33%..-37%` BW collapse, `2.64x` `mJ/GB`).
      - When `bypass_l1=True` (`L1::no_allocate`) and `reuse_in_l2=True`, attach explicit
        `createpolicy.fractional.L2::evict_normal.b64` (`desc[0x16f00000_00000000]`) so bare
        `LDG.E.NA.128` does not silently collapse to `1/16`-way `.EF`!
      - B300 TMU (`TLD`/`TLD4`/`TEX`/`SULD`) enforces a mandatory `128 B` L2 fill (`-42.1%`
        open-row penalty vs `LDG L2::64B`: `57.32` vs `99.03 Greq/s`, `+185.5 W`, `+21.0% pJ/B`;
        at matched 2-lines/`1 KiB`-row locality `L2::64B` crushes `GOBcorner` `TLD4` `+75%` rate /
        `-40.5% pJ/B`) with 3 mutually non-aliasing L1 tag domains (`LDG != TLD != SULD`).
      - B300 `SUST` beats ALL 5 `STG` modes (`WB`, `NA`, `cs/EF`, `cg`, `wt`) on L2 scatter stores
        (`+60.5%..+69.0%` 1-SM L2, `+19.5%..+34.5%` 148-SM L2, `-11.35% pJ/B` on `37 MiB` L2 `div`;
        matches `4 B` DRAM WA cliff).
      - P0 `SUST -> TLD 2D` silent stale-L1 hazard (`16/16 OLD`): `CCTL.IVALL` wipes ONLY `LDG` L1
        (leaving `TLD 2D` and `SULD` resident in L1); cured ONLY by `SULD` or a kernel boundary!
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
                    "GPU / -59.1..-79.0 W HBM3e (+2.0% BW on 4 GiB BF16 EmbeddingBag); RD13 8 GiB Cold-HBM3e "
                    "PagedKV/FP8-MoE gains +45.3%..+49.7% open-row BW (-27.4%..-29.2% pJ/B) and -137.4..-142.6 W "
                    "(-13.7%..-14.2% pJ/B) cross-row random (or use B300 GATHER4_L2_64B: #1 @ 64 B, 3,178.8 GB/s)."
                )
            else:
                hint, sass_mod = "L2::128B", "LTC128B"
                benefit = (
                    "B300 >=128B sparse row matches native 128B default (LTC128B is a 1.000x NULL on B300; "
                    "avoid L2::256B -24%..-37% sparse cliff)."
                )
        else:
            if row_bytes <= 32:
                hint, sass_mod = "L2::NONE", ""
                benefit = (
                    "SM120 L2::NONE fetches a single 32B GDDR7 sector with zero over-fetch "
                    "(WARNING RD13: on SM120 32 B GATHER4, L2::64B doubles MemU 48.2->95.9% and inflates "
                    "pJ/B +5.77%, while L2::128B regresses -7.74%..-24.0% BW / +21.71%..+32.5% pJ/B!)."
                )
            elif row_bytes <= 64:
                hint, sass_mod = "L2::64B", "LTC64B"
                benefit = (
                    "SM120 L2::64B fetches 64B cleanly for 64B sparse rows (WARNING: NEVER apply "
                    "L2::64B to SM120 32 B GATHER4 where it doubles MemU and inflates +5.77% pJ/B!)."
                )
            else:
                hint, sass_mod = "L2::128B", "LTC128B"
                benefit = (
                    "SM120 L2::128B matches full cache line on regular strided/transposed streams "
                    "(+180-200% on strided 32B transpose; avoid on zero-reuse sparse random gathers!)."
                )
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

    if is_b300:
        tmu_note = (
            "RD14 B300 TMU/SUST (LL-2/5/7/8): TLD/TLD4/TEX/SULD enforce mandatory 128 B L2 fill "
            "(-42.1% open-row penalty vs LDG L2::64B, +185.5 W, +21.0% pJ/B; matched 2-line/row "
            "L2::64B beats GOBcorner TLD4 +75% / -40.5% pJ/B) across 3 non-aliasing L1 domains "
            "(LDG != TLD != SULD); SUST beats all 5 STG modes (WB/NA/cs/cg/wt) +19.5..+34.5% 148-SM "
            "L2 (-11.35% pJ/B); P0 SUST -> TLD 2D is CCTL.IVALL-immune (CCTL.IVALL wipes ONLY LDG "
            "L1 — cure via SULD or kernel boundary)."
        )
    else:
        tmu_note = (
            "RD14 SM120 TMU/SUST (SM120 Explorer-measured LL-S2/S4/S5): TLD/TEX/SULD promote 32 B "
            "in L2; STG_NA leaks 59.4% GDDR7 MemUtil at 188-SM L2_div (696 vs 621 pJ/B); P0 "
            "SUST -> TLD 2D stale-L1 is likewise CCTL.IVALL-immune (cure via SULD or kernel boundary)."
        )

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
        tmu_l2_note=tmu_note,
    )


def recommend_tma_l2_promotion(
    *,
    partial_x_oob: bool = False,
    inner_box_bytes: int = 128,
    compute_capability: tuple[int, int] = (10, 3),
    gather4: bool = False,
) -> TmaL2PromotionAdvice:
    """Return architecture-specific `CUtensorMapL2promotion` and box-width advice (Note #022 & RD13 HH)."""
    if inner_box_bytes <= 0:
        raise ValueError(f"inner_box_bytes must be positive, got {inner_box_bytes}")
    is_b300 = compute_capability == (10, 3)
    width_ok = inner_box_bytes >= 64
    utmapf_q = B300_UTMAPF_QUEUE_BYTES if is_b300 else SM120_UTMAPF_QUEUE_BYTES
    bdp = B300_L2_HOT_TMA_BDP_BYTES_PER_SM if is_b300 else SM120_UTMAPF_QUEUE_BYTES

    if gather4:
        if is_b300:
            if inner_box_bytes <= 64:
                enum_val = CU_TENSOR_MAP_L2_PROMOTION_L2_64B
                enum_name = "CU_TENSOR_MAP_L2_PROMOTION_L2_64B"
                guide = (
                    "RD13 B300 GATHER4_L2_64B shrink inversion (120-122 GATHER4 slots/SM, SYNCS=0): "
                    "32 B hits 1,589.4 GB/s (-178.9 W / -22.36% pJ/B vs NONE); 64 B hits 3,178.8 GB/s, "
                    "237.63 pJ/B (#1 sparse engine on B300). NEVER use L2_256B on <= 128 B (-24.07% cliff!)."
                )
            elif inner_box_bytes <= 128:
                enum_val = CU_TENSOR_MAP_L2_PROMOTION_NONE
                enum_name = "CU_TENSOR_MAP_L2_PROMOTION_NONE"
                guide = (
                    "RD13 B300 128 B GATHER4: use L2_NONE (6,236.0 GB/s, 162.67 pJ/B Cold-HBM3e; "
                    "15,503.3 GB/s batched L2 = +62.95% vs 4x TMA_2D; 120-122 slots/SM). "
                    "STRICTLY FORBID L2_256B (-24.07% BW collapse, +26.24%..+30.89% pJ/B!)."
                )
            else:
                enum_val = CU_TENSOR_MAP_L2_PROMOTION_NONE
                enum_name = "CU_TENSOR_MAP_L2_PROMOTION_NONE"
                guide = (
                    "RD13 B300 >= 256 B GATHER4: L2_NONE hits 7,080.9 GB/s, 148.58 pJ/B Cold-HBM3e "
                    "(thr=0x0) at 120-122 GATHER4 slots/SM; L2_256B is strictly gated to >= 256 B rows."
                )
        else:
            enum_val = CU_TENSOR_MAP_L2_PROMOTION_NONE
            enum_name = "CU_TENSOR_MAP_L2_PROMOTION_NONE"
            if inner_box_bytes <= 32:
                guide = (
                    "RD13 SM120 32 B GATHER4: keep L2_NONE (482.8 GB/s = 15.09 Greq/s; still loses to "
                    "LDGSTS 618.7 GB/s — prefer LDGSTS/LDG_CG at 32 B). WARNING: L2::64B doubles MemU "
                    "(48.2%->95.9%) and inflates +5.77% pJ/B; L2::128B degrades -7.74% BW / +21.71% pJ/B!"
                )
            else:
                slot_note = (
                    " (drops 1 SM120 queue slot at >= 256 B: 13 loop / 14 unr vs 14 loop / 15 unr)"
                    if inner_box_bytes >= 256
                    else " (14 physical + 1 skid slot; SYNCS=0)"
                )
                guide = (
                    f"RD13 SM120 {inner_box_bytes} B GATHER4: use L2_NONE (1,775.5 GB/s @ 128 B, "
                    f"1,960.5 GB/s @ 512 B Cold-GDDR7; 5,668.4 GB/s L2 @ 128 B = 3.45x 4x TMA2D){slot_note}."
                )
    elif partial_x_oob:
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
                "B300 full-tile TMA: L2_128B matches native 128B default without L2_256B over-fetch; "
                "RD13 1-SM G2S port is 125.9 B/cy/SM (4:1 G2S:S2G, 1 row/cy x min(box_w, 128 B)); "
                "prefer boxDim[0] >= 128 B (+4.6% Cold-HBM3e vs 64 B, 23.90 TB/s / 24.44 pJ/B 100% OOB); "
                "keep >= 192 KB/SM in flight (TMA2D=128 slots, GATHER4=120-122 slots, SYNCS=0) and "
                "pace UTMAPF within 192 KiB/SM (home-die L2 only)."
            )
        else:
            enum_val = CU_TENSOR_MAP_L2_PROMOTION_L2_128B
            enum_name = "CU_TENSOR_MAP_L2_PROMOTION_L2_128B"
            guide = (
                "SM120 full-tile TMA: L2_128B reaches peak GDDR7 BW on regular/transposed tiles "
                "(2.10x on TMA_2D Trans32x8; avoid L2_128B on sparse zero-reuse gathers); G2S=S2G=31.8 B/cy; "
                "14 physical + 1 skid queue slots (SYNCS=0; 3D+ & GATHER4>=256B drop 1 slot); "
                "pace UTMAPF within 128 KiB/SM."
            )

    if not width_ok and not (gather4 and is_b300 and inner_box_bytes == 32):
        guide += (
            f" WARNING: inner_box_bytes={inner_box_bytes} < 64 B triggers the exact 0.500x "
            "1 row/tick TMA address-generator ceiling (and 1.000 cy/px 4D im2col wall) on both B300 "
            "and SM120; widen inner box >= 64 B (>= 128 B on B300 for full 125.9 B/cy/SM G2S port)."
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


def _normalize_tma_swizzle_mode(swizzle_mode: str) -> str:
    swz = swizzle_mode.strip().upper()
    if swz.startswith("CU_TENSOR_MAP_"):
        swz = swz[len("CU_TENSOR_MAP_") :]
    if swz not in TMA_SWIZZLE_VALID_DIRECTIONS:
        raise ValueError(f"Unknown TMA swizzle mode: {swizzle_mode!r}")
    return swz


def validate_tma_swizzle_direction(swizzle_mode: str, direction: str) -> str:
    """Fail-closed validator for Blackwell's asymmetric mirror swizzle `CUDA 715` traps (Note #022).

    `cuTensorMapEncodeTiled` returns `CUDA_SUCCESS` for both modes, yet on both `sm_103a` and
    `sm_120a`:
      - `SWIZZLE_128B_ATOM_32B_FLIP_8B` passes Load/Prefetch and hard-traps `CUDA 715` on Store/Reduce.
      - `SWIZZLE_128B_ATOM_64B` passes Store/Reduce/Prefetch and hard-traps `CUDA 715` on Load.
    """
    swz = _normalize_tma_swizzle_mode(swizzle_mode)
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


def validate_tma_swizzle_alignment(smem_phys_addr: int, swizzle_mode: str) -> int:
    """Fail-closed RD13 validator for Blackwell's `128 B` (`rc=716`) & `0x080` swizzle phase traps.

    RD13 Front HH (`HH-SM120-2f`, `HH-SM120-4b`, `HH-B300-3a`) proved:
      - Every TMA engine (`UTMALDG.2D`, `GATHER4`, `UTMASTG.2D`, `SCATTER4`) traps `rc=716`
        (`CUDA_ERROR_MISALIGNED_ADDRESS`) if `smem_phys_addr % 128 != 0`, even under `SWIZZLE_NONE`.
      - All 6 non-NONE swizzle modes compute swizzle XOR from the ABSOLUTE SMEM address: a single
        `8 B` `__shared__ uint64_t mbar` placed before `extern __shared__ __align__(128)` shifts
        the buffer base to `0x080` (passes with ZERO `716` trap, causing `100%` silent data
        corruption!). Enforce full swizzle-period alignment:
          * `256 B`: `SWIZZLE_32B`, `SWIZZLE_128B_ATOM_64B`
          * `512 B`: `SWIZZLE_64B`, `SWIZZLE_128B_ATOM_32B`, `SWIZZLE_128B_ATOM_32B_FLIP_8B`
          * `1024 B`: `SWIZZLE_128B`
      - Bonus (`FLIP_8B`): `ldmatrix` on odd rows requires `& ~15U` masking (else `rc=716`,
        returning `{hi8, lo8}` swapped).
    """
    swz = _normalize_tma_swizzle_mode(swizzle_mode)
    if smem_phys_addr < 0:
        raise ValueError(f"smem_phys_addr must be non-negative, got {smem_phys_addr}")
    if (smem_phys_addr % 128) != 0:
        raise ValueError(
            f"Misaligned TMA SMEM address 0x{smem_phys_addr:x} (not 128 B aligned): "
            f"traps CUDA_ERROR_MISALIGNED_ADDRESS (rc=716) even under SWIZZLE_NONE."
        )
    req_align = TMA_SWIZZLE_REQUIRED_ALIGNMENT_BYTES[swz]
    if (smem_phys_addr % req_align) != 0:
        raise ValueError(
            f"RD13 P0 0x080 absolute-SMEM swizzle phase-shift trap: address 0x{smem_phys_addr:x} "
            f"is 128 B aligned but NOT {req_align} B aligned for {swz} — hardware throws ZERO "
            f"rc=716 trap and silently corrupts 100% of data! Align SMEM base to {req_align} B "
            f"(place mbarriers AFTER swizzled buffers or pad to {req_align} B)."
        )
    return req_align


def validate_mbar_expect_tx(
    tx_bytes: int,
    *,
    cumulative_outstanding_bytes: int | None = None,
) -> int:
    """Fail-closed RD13 guard for Blackwell's 20-bit `mbarrier.expect_tx` overflow (`rc=719`).

    RD13 `HH-B300-2b`: single-call `mbarrier.expect_tx(>= 2^20 = 1,048,576 B)` deterministically
    traps `CUDA_ERROR_LAUNCH_FAILED (rc=719)` (`1,048,575 B` passes); cumulative separate calls
    pass up to `2^20` (signed 21-bit internal `tx-count` `[-2^20, 2^20-1]`) and trap `rc=719`
    above `2^20` (`N=129 x 8,192 B`).
    """
    if tx_bytes <= 0:
        raise ValueError(f"mbarrier.expect_tx tx_bytes must be positive, got {tx_bytes}")
    if tx_bytes >= BLACKWELL_MBAR_EXPECT_TX_LIMIT:
        raise ValueError(
            f"RD13 P0 20-bit mbarrier.expect_tx overflow: single-call tx_bytes={tx_bytes} "
            f"(>= 2^20 = {BLACKWELL_MBAR_EXPECT_TX_LIMIT} B) deterministically traps "
            f"CUDA_ERROR_LAUNCH_FAILED (rc=719); cap single call <= {BLACKWELL_MBAR_EXPECT_TX_MAX_BYTES} B."
        )
    if cumulative_outstanding_bytes is not None:
        if cumulative_outstanding_bytes <= 0:
            raise ValueError(
                f"cumulative_outstanding_bytes must be positive, got {cumulative_outstanding_bytes}"
            )
        if cumulative_outstanding_bytes > BLACKWELL_MBAR_EXPECT_TX_LIMIT:
            raise ValueError(
                f"RD13 P0 cumulative mbarrier.expect_tx overflow: outstanding={cumulative_outstanding_bytes} B "
                f"(> 2^20 = {BLACKWELL_MBAR_EXPECT_TX_LIMIT} B signed 21-bit tx-count limit, e.g. "
                f"N=129 x 8,192 B) deterministically traps CUDA_ERROR_LAUNCH_FAILED (rc=719)."
            )
    return int(tx_bytes)


def validate_tma_gather4_descriptor(
    *,
    box_dim_1: int,
    coord_row: int = 0,
    coord_col: int = 0,
    direction: str = "load",
    smem_phys_addr: int = 0,
    swizzle_mode: str = "SWIZZLE_NONE",
) -> None:
    """Fail-closed RD13 validator for `GATHER4`/`SCATTER4` `boxDim[1]==1`, `r<0` store & alignment."""
    if box_dim_1 != 1:
        raise ValueError(
            f"RD13 P0 GATHER4/SCATTER4 hardware trap: boxDim[1]={box_dim_1} != 1 "
            "(cuTensorMapEncodeTiled silently returns CUDA_SUCCESS, but runtime traps rc=715 "
            "on both sm_103a and sm_120a!)."
        )
    dir_norm = direction.strip().lower()
    validate_tma_swizzle_direction(swizzle_mode, dir_norm)
    validate_tma_swizzle_alignment(smem_phys_addr, swizzle_mode)
    if dir_norm == "store" and (coord_row < 0 or coord_col < 0):
        raise ValueError(
            f"RD13 P0 negative-OOB UTMASTG/SCATTER4 trap: coord=({coord_col}, {coord_row}) < 0 "
            "traps CUDA_ERROR_ILLEGAL_INSTRUCTION (rc=715) on SM120 & B300 "
            "(whereas positive r >= NROWS silently drops with rc=0!)."
        )


def b300_w128_halo_pixel_index(h: int, k: int) -> int:
    """Return SMEM pixel slot for B300 `UTMALDG.3D.W128` right-halo `(h, k)` (`128 + 4*h + k`)."""
    if h < 0 or not (0 <= k < 4):
        raise ValueError(f"Expected h >= 0 and 0 <= k < 4, got h={h}, k={k}")
    return 128 + 4 * h + k


def b300_w128_halo_source_w(w_offset: int, h: int, k: int) -> int:
    """Return source `W` coordinate for B300 `UTMALDG.3D.W128` right-halo `(h, k)` (`wOffset + 32*(k+1) + h`)."""
    if h < 0 or not (0 <= k < 4):
        raise ValueError(f"Expected h >= 0 and 0 <= k < 4, got h={h}, k={k}")
    return w_offset + 32 * (k + 1) + h


def compute_b300_w128_footprint(
    c_bytes: int,
    w_halo: int = 0,
    *,
    swizzle_mode: str = "SWIZZLE_128B",
    compute_capability: tuple[int, int] = (10, 3),
) -> W128Footprint:
    """Compute exact RD13 B300-exclusive `UTMALDG.3D.W128` transfer, halo & sparse-stride footprint.

    RD13 `HH-B300-2a` & `HH-SM120-1d`:
      - SM120 (`sm_120a`): `UTMALDG.3D.W128` (`0x3b4, bit 82=0`) decodes as `INVALID2` and
        hard-traps `CUDA_ERROR_ILLEGAL_INSTRUCTION (rc=715)` — rejected fail-closed!
      - B300 (`sm_103a`): LIVE (`18,940.6 GB/s / 39.74 pJ/B` L2, `7,224.9 GB/s / 148.30 pJ/B`
        Cold-HBM3e). Ignores `pixelsPerColumn`, transfers `(128 + 4 * wHalo) * C_bytes` (`expect_tx`),
        writes 4x32 interleaved right-halo at `px = 128 + 4*h + k` from `wOffset + 32*(k+1) + h`,
        and doubles SMEM stride to `swz_span` whenever `C_bytes < swz_span` (`8,192 B` @ `C=32 B,
        SWZ_64B`; `16,384 B` @ `C=64 B, SWZ_128B`).
    """
    if compute_capability != (10, 3):
        raise ValueError(
            f"RD13 P0: UTMALDG.3D.W128 is B300 (sm_103a)-exclusive; on CC {compute_capability} "
            "(e.g. SM120) bit 82=0 decodes as UTMALDG.3D.INVALID2 and traps rc=715!"
        )
    if c_bytes <= 0 or (c_bytes % 16) != 0:
        raise ValueError(f"c_bytes must be a positive multiple of 16, got {c_bytes}")
    if w_halo < 0:
        raise ValueError(f"w_halo must be non-negative, got {w_halo}")
    swz = validate_tma_swizzle_direction(swizzle_mode, "load")
    swz_span = TMA_SWIZZLE_SPAN_BYTES[swz]
    req_align = TMA_SWIZZLE_REQUIRED_ALIGNMENT_BYTES[swz]
    total_px = 128 + 4 * w_halo
    expect_tx = total_px * c_bytes
    validate_mbar_expect_tx(expect_tx)
    sparse_doubled = c_bytes < swz_span
    smem_stride = max(c_bytes, swz_span)
    smem_bytes = total_px * smem_stride
    guide = (
        f"B300 UTMALDG.3D.W128: expect_tx={expect_tx} B ((128 + 4*{w_halo})*{c_bytes}), "
        f"SMEM={smem_bytes} B (align >= {req_align} B for {swz}); "
        "right-halo px=128+4*h+k reads wOffset+32*(k+1)+h."
    )
    if sparse_doubled:
        guide += (
            f" WARNING (P0 sparse-stride): C_bytes={c_bytes} < {swz} span={swz_span} B "
            f"expands SMEM footprint to {smem_bytes} B (stride={smem_stride} B/px)!"
        )
    return W128Footprint(
        c_bytes=c_bytes,
        w_halo=w_halo,
        swizzle_mode=swz,
        swizzle_span_bytes=swz_span,
        total_pixels=total_px,
        expect_tx_bytes=expect_tx,
        smem_stride_bytes=smem_stride,
        smem_bytes=smem_bytes,
        sparse_stride_doubled=sparse_doubled,
        required_smem_align_bytes=req_align,
        guidance=guide,
    )


def max_active_clusters_for_domains(
    cluster_size: int,
    *,
    blocks_per_sm: int = 1,
    compute_capability: tuple[int, int] = (10, 3),
) -> int:
    """Exact closed-form cluster capacity sum_{N_g >= C} floor(B * N_g / C) (RD10 Front X).

    Accounts for B300's 11-domain vector [18,18,18,18,2,2 | 20,20,20,10,2] (SM 142..147 dead for C>=3)
    and SM120's 12-domain vector [14,14,16x10] (hard B <= 2 CTAs/SM cluster residency cap even at C=1!).
    """
    if cluster_size <= 0 or blocks_per_sm <= 0:
        raise ValueError(f"cluster_size and blocks_per_sm must be positive, got {cluster_size}, {blocks_per_sm}")
    is_b300 = compute_capability == (10, 3)
    domains = B300_CLUSTER_DOMAINS if is_b300 else SM120_CLUSTER_DOMAINS
    eff_b = blocks_per_sm if is_b300 else min(blocks_per_sm, 2)
    return sum((eff_b * n_g) // cluster_size for n_g in domains if n_g >= cluster_size)


def validate_sm120_nccl_pcie_env(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Fail-closed RD12 validator for NCCL 2.30.7 PCIe Gen5 SM120 environment knobs.

    RD12 Front FF proved two safe NCCL 2.30.7 rescue configurations on PCIe Gen5 4xSM120:
      - `NCCL_P2P_READ_ENABLE=1` (`P2P/CUMEM/read`): MoE EP=4 All-to-All (`86.68 GB/s`, +51% vs SHM)
        & Tree (`25.32 GB/s`, 11.2x vs bare SYS).
      - `NCCL_P2P_USE_CUDA_MEMCPY=1` + `NCCL_BUFFSIZE=16777216` (`P2P/CUMEM/CE`): large AR (`27.42 GB/s`,
        98.7% Ring CE ceiling; sync every <= 16 async launches to avoid CE-proxy FIFO stall at ~2,000 ops).
      - HARD BAN: setting BOTH `NCCL_P2P_USE_CUDA_MEMCPY=1` and `NCCL_P2P_READ_ENABLE=1` crashes
        immediately in NCCL 2.30.7 with `ncclInternalError: Internal check failed`.
    """
    env_map = os.environ if env is None else env
    use_memcpy = str(env_map.get("NCCL_P2P_USE_CUDA_MEMCPY", "0")).strip().lower() in ("1", "true", "yes", "on")
    read_enable = str(env_map.get("NCCL_P2P_READ_ENABLE", "0")).strip().lower() in ("1", "true", "yes", "on")
    if use_memcpy and read_enable:
        raise ValueError(
            "Forbidden NCCL 2.30.7 combination: NCCL_P2P_USE_CUDA_MEMCPY=1 AND NCCL_P2P_READ_ENABLE=1 "
            "crashes immediately with ncclInternalError (Internal check failed). Pick READ_ENABLE=1 for "
            "MoE A2A/Tree or USE_CUDA_MEMCPY=1 + NCCL_BUFFSIZE=16777216 for large AllReduce."
        )
    return {k: str(v) for k, v in env_map.items() if k.startswith("NCCL_")}


def recommend_sm120_nccl_pcie_env(workload: str = "moe_a2a") -> dict[str, str]:
    """Return certified RD12 NCCL 2.30.7 PCIe Gen5 SM120 env knobs for `moe_a2a`, `large_ar`, or `decode_tp4`."""
    kind = workload.strip().lower()
    if kind in ("moe_a2a", "a2a", "tree", "dcp"):
        env = {
            "NCCL_P2P_DISABLE": "0",
            "NCCL_P2P_LEVEL": "SYS",
            "NCCL_P2P_READ_ENABLE": "1",
        }
    elif kind in ("large_ar", "prefill_ar", "training_ar"):
        env = {
            "NCCL_P2P_DISABLE": "0",
            "NCCL_P2P_LEVEL": "SYS",
            "NCCL_P2P_USE_CUDA_MEMCPY": "1",
            "NCCL_BUFFSIZE": "16777216",
        }
    elif kind in ("decode_tp4", "decode"):
        env = {
            "NCCL_P2P_DISABLE": "0",
            "NCCL_P2P_LEVEL": "SYS",
        }
    else:
        raise ValueError(f"Unknown workload {workload!r} (expected moe_a2a, large_ar, or decode_tp4)")
    validate_sm120_nccl_pcie_env(env)
    return env


def _normalize_blackwell_arch(arch: str) -> str:
    norm = arch.strip().lower().replace("-", "_")
    if norm in ("sm_103a", "sm103a", "sm_103", "sm103", "b300", "10.3", "103"):
        return "sm_103a"
    if norm in ("sm_120a", "sm120a", "sm_120", "sm120", "rtx_pro_6000", "12.0", "120"):
        return "sm_120a"
    raise ValueError(
        f"Unsupported Blackwell arch {arch!r} (expected 'sm_103a' / 'b300' or 'sm_120a' / 'sm120')"
    )


def recommend_memcpy_batch_policy(
    piece_bytes: int,
    total_pieces: int,
    arch: str = "sm_103a",
    *,
    direction: str = "h2d",
) -> MemcpyBatchPolicy:
    """Return certified RD14 (`NN-1..NN-4`, `NN-S2`, `NN-S3`) `cuMemcpyBatchAsync` policy.

    Blind-certified on BOTH B300 (`sm_103a`, R580 `580.126.09`) and SM120 (`sm_120a`, R610 `610.43.02`):
      - **H2D `<= 24,576 B` inline `COMPUTE` cliff:** without attributes or a pending timing event,
        `cuMemcpyBatchAsync` takes the slow CPU-inline `COMPUTE` pushbuffer path (`2.37-3.04x` B300
        cliff: `9.1-14.6 -> 34.7 GB/s`; `1.74-2.30x` SM120 cliff). Mandate
        **`CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE` (`0x1`)** (native cure, `+3.6%..+16.5%` faster
        than `cudaEventRecord` with zero single-call scope pitfall!). If constrained to an older API
        wrapper lacking attribute flags, fallback to recording a timing-enabled `cudaEventRecord(ev, s)`
        immediately before *every* batch call (**NEVER** `cudaEventDisableTiming`, which still pays
        the `2.28x` B300 / `1.86x` SM120 cliff!).
      - **Large uniform H2D batches (e.g. `117,216 B` KV offload):** chunk to **`cap = 64..128`**
        (`+12.7%` B300 / `+12.4%..+13.1%` SM120 end-to-end BW by overlapping `~1.18 ms` CPU descriptor
        construction with DMA; `cap=128` slightly edges out `cap=64` on SM120 solo H2D).
      - **H2D `loop` (`cudaMemcpyAsync`) 3-regime thresholds:** `<= 1,024 B` unlimited inline,
        `1,025..24,576 B` strict 2-slot inline spill (`2 COMPUTE + N-2 ASYNC_MEMCPY`), `>= 24,577 B`
        `100% ASYNC_MEMCPY`. **D2H:** `100% ASYNC_MEMCPY` across all sizes.
    """
    if piece_bytes <= 0:
        raise ValueError(f"piece_bytes must be positive, got {piece_bytes}")
    if total_pieces <= 0:
        raise ValueError(f"total_pieces must be positive, got {total_pieces}")
    arch_norm = _normalize_blackwell_arch(arch)
    dir_norm = direction.strip().lower()
    if dir_norm not in ("h2d", "d2h"):
        raise ValueError(f"direction must be 'h2d' or 'd2h', got {direction!r}")

    if dir_norm == "d2h":
        loop_regime = "d2h_100pct_async_memcpy"
        channel_default = "ASYNC_MEMCPY"
        need_flag = False
        flags = 0x0
        fallback = "None needed: D2H is 100% ASYNC_MEMCPY across 1 KiB..1 MiB."
    else:
        if piece_bytes <= BLACKWELL_H2D_LOOP_SPILL_THRESHOLD_BYTES:
            loop_regime = "unlimited_inline_le_1024b"
        elif piece_bytes <= BLACKWELL_H2D_BATCH_INLINE_CLIFF_BYTES:
            loop_regime = "two_slot_spill_1025_to_24576b"
        else:
            loop_regime = "async_memcpy_ge_24577b"

        if piece_bytes <= BLACKWELL_H2D_BATCH_INLINE_CLIFF_BYTES:
            channel_default = "COMPUTE_INLINE"
            need_flag = True
            flags = CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE
            fallback = (
                "Fallback only when CUmemcpyAttributes flags are unavailable: call timing-enabled "
                "cudaEventRecord(ev, stream) immediately before EVERY cuMemcpyBatchAsync call "
                "(single-call scope only; NEVER use cudaEventDisableTiming — still suffers 2.28x "
                "B300 / 1.86x SM120 cliff!)."
            )
        else:
            channel_default = "ASYNC_MEMCPY"
            need_flag = False
            flags = 0x0
            fallback = "None needed: H2D >= 24,577 B routes 100% to ASYNC_MEMCPY natively."

    rec_cap: int | None = None
    if total_pieces > BLACKWELL_MEMCPY_BATCH_CAP_RANGE[0]:
        rec_cap = 128 if arch_norm == "sm_120a" else 64

    parts: list[str] = []
    if dir_norm == "d2h":
        parts.append(
            f"RD14 ({arch_norm}) D2H {piece_bytes} B x {total_pieces}: 100% ASYNC_MEMCPY (no inline cliff)."
        )
    elif need_flag:
        cliff_mult = "2.37-3.04x" if arch_norm == "sm_103a" else "1.74-2.30x"
        parts.append(
            f"RD14 ({arch_norm}) H2D {piece_bytes} B <= 24,576 B hits the real {cliff_mult} inline "
            "COMPUTE pushbuffer cliff (9.1-14.6 -> 34.7 GB/s B300): mandate "
            "CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE (0x1) (+3.6%..+16.5% over cudaEventRecord, "
            "zero single-call scope pitfall; fallback: per-call timing-enabled cudaEventRecord, "
            "NEVER cudaEventDisableTiming)."
        )
    else:
        parts.append(
            f"RD14 ({arch_norm}) H2D {piece_bytes} B >= 24,577 B runs natively on 100% ASYNC_MEMCPY."
        )

    if rec_cap is not None:
        parts.append(
            f"Chunk total_pieces={total_pieces} with cap=64..128 (recommended cap={rec_cap}) for "
            "+12.4%..+13.1% end-to-end BW by overlapping ~1.18 ms host descriptor build with DMA."
        )
    parts.append(
        "H2D loop thresholds: <=1,024 B unlimited inline, 1,025..24,576 B 2-slot spill, "
        ">=24,577 B 100% ASYNC_MEMCPY; D2H 100% ASYNC_MEMCPY."
    )

    return MemcpyBatchPolicy(
        arch=arch_norm,
        piece_bytes=int(piece_bytes),
        total_pieces=int(total_pieces),
        direction=dir_norm,
        channel_without_flags=channel_default,
        require_prefer_overlap_flag=need_flag,
        memcpy_flags=flags,
        allow_event_disable_timing_fallback=False,
        fallback_recipe=fallback,
        recommended_batch_cap=rec_cap,
        recommended_cap_range=BLACKWELL_MEMCPY_BATCH_CAP_RANGE,
        h2d_loop_regime=loop_regime,
        guidance=" ".join(parts),
    )


def validate_lazy_module_loading_for_memop(
    env: Mapping[str, str] | None = None,
    prewarmed_all_kernels: bool = False,
    *,
    preloaded_via_func_get_attributes: bool = False,
    uses_nonblocking_streams: bool = False,
) -> LazyModuleLoadingVerdict:
    """Fail-closed RD14 (`NN-5`, `NN-S4`) guard for `CUDA_MODULE_LOADING=LAZY` + `cuStreamWaitValue*`.

    Blind-certified on BOTH R580 (`580.126.09`, B300) and R610 (`610.43.02`, SM120):
      - Under `CUDA_MODULE_LOADING=LAZY` (CUDA 12/13 default when unset), lazy per-function module
        loading synchronizes the ENTIRE CUDA context across blocking AND non-blocking streams alike.
      - **`cudaStreamNonBlocking` STILL 100% deadlocks** (`T03/T04/T08/T10` on both R580 & R610!),
        and partial prewarming (warming only trigger OR only answer kernels) STILL 100% deadlocks!
      - Certified cures: (1) `CUDA_MODULE_LOADING=EAGER`, (2) prewarm EVERY kernel (both trigger and
        parked-stream answer kernels) prior to parking any stream, or (3) zero-launch
        `cudaFuncGetAttributes(&fa, kernel)` on every kernel (`NN-S4` `T18`).
    """
    env_map = os.environ if env is None else env
    raw_mode = str(env_map.get("CUDA_MODULE_LOADING", "")).strip().upper()
    mode = raw_mode if raw_mode else "LAZY"

    if mode == "EAGER":
        return LazyModuleLoadingVerdict(
            module_loading_mode="EAGER",
            safe=True,
            cure="CUDA_MODULE_LOADING=EAGER",
            nonblocking_stream_is_unsafe=True,
            guidance=(
                "Safe: CUDA_MODULE_LOADING=EAGER prevents context-wide lazy-load deadlocks under "
                "cuStreamWaitValue32/64 on both R580 (B300) and R610 (SM120)."
            ),
        )

    if prewarmed_all_kernels or preloaded_via_func_get_attributes:
        cure = (
            "cudaFuncGetAttributes_zero_launch"
            if preloaded_via_func_get_attributes
            else "full_prewarm_all_kernels"
        )
        return LazyModuleLoadingVerdict(
            module_loading_mode=mode,
            safe=True,
            cure=cure,
            nonblocking_stream_is_unsafe=True,
            guidance=(
                f"Safe under CUDA_MODULE_LOADING={mode} ONLY because EVERY kernel (both trigger and "
                f"parked-stream answer kernels) is preloaded via {cure} before parking any stream "
                "(note: partial prewarm or relying on cudaStreamNonBlocking STILL 100% deadlocks "
                "on R580 & R610!)."
            ),
        )

    nb_note = (
        " NOTE: uses_nonblocking_streams=True (cudaStreamNonBlocking) does NOT cure this — "
        if uses_nonblocking_streams
        else " WARNING: cudaStreamNonBlocking STILL 100% deadlocks on BOTH R580 (580.126.09) "
        "and R610 (610.43.02) — "
    )
    raise ValueError(
        f"RD14 P0 (NN-5/NN-S4) context-wide deadlock rejected: CUDA_MODULE_LOADING={mode} "
        "without full kernel prewarming deadlocks cuStreamWaitValue32/64 (10/10 B300 R580, "
        f"11/11 SM120 R610, incl. host CPU thread HANG_AT_launch_ack and partial prewarm).{nb_note}"
        "Set CUDA_MODULE_LOADING=EAGER, prewarm EVERY kernel (trigger + parked-stream answer), "
        "or call zero-launch cudaFuncGetAttributes(&fa, kernel) on every kernel before parking."
    )


def validate_b300_cublas_version(
    cublas_version: int,
    arch: str = "sm_103a",
) -> CublasVersionVerdict:
    """Fail-closed RD14 (`NN-9`, `NN-10`, `NN-S1`) cuBLAS `ALGO_ID=66` split-K version guard.

    - **B300 (`sm_103a`):** REQUIRES **`cublas_version >= 130802` (`13.8.2.12`)**! Earlier cuBLAS
      (`13.1.1.3`, `13.4.1.3`, and stock CUDA 13.3 `13.6.0.2`) silently drops the final K-tail under
      `ALGO_ID=66` (`B = 128 / sizeof(dtype)`: FP16/BF16 `B=64`, FP8 `B=128` up to `K=131,072`, both
      `cuBLASLt` and `cublasGemmEx`), `13.6.0.2` adds a `1,784`-shape **`TF32` (`B=32`, `K>=2,404`)**
      regression, and **`SM_COUNT_TARGET=16`** injects **`272` newly broken shapes** (`492` total)!
    - **SM120 (`sm_120a`, e.g. `ds41-flash` `13.1.1.3`):** architecturally immune
      (`AlgoCheck(id=66) = 8 [ARCH_MISMATCH]`, `0 / 172,261` errors across `13.1.1.3`, `13.4.1.3`,
      `13.8.2.12`).
    """
    if not isinstance(cublas_version, int) or isinstance(cublas_version, bool) or cublas_version <= 0:
        raise ValueError(
            f"cublas_version must be a positive integer (e.g. 130802 for 13.8.2.12), got {cublas_version!r}"
        )
    arch_norm = _normalize_blackwell_arch(arch)

    if arch_norm == "sm_120a":
        return CublasVersionVerdict(
            arch="sm_120a",
            cublas_version=cublas_version,
            min_safe_version=cublas_version,
            safe=True,
            sm120_arch_immune=True,
            sm_count_target_safe=True,
            guidance=(
                f"SM120 (sm_120a, cuBLAS {cublas_version}) is architecturally IMMUNE to B300's "
                "ALGO_ID=66 split-K tail-loss bug: AlgoCheck(id=66) = 8 (ARCH_MISMATCH), verified "
                "0 / 172,261 executed GEMM errors across 13.1.1.3 (ds41-flash), 13.4.1.3, and 13.8.2.12."
            ),
        )

    if cublas_version < B300_MIN_SAFE_CUBLAS_VERSION:
        raise ValueError(
            f"RD14 P0 (NN-9/NN-10) B300 (sm_103a) cuBLAS {cublas_version} < {B300_MIN_SAFE_CUBLAS_VERSION} "
            "(13.8.2.12) REJECTED: suffers silent split-K ALGO_ID=66 128-Byte K-tile tail-loss "
            "(B = 128 / sizeof(dtype): FP16/BF16 B=64, FP8 B=128 up to K=131,072 across cuBLASLt & "
            "cublasGemmEx), 13.6.0.2 TF32 B=32 1,784-shape regression (K >= 2,404), and "
            "SM_COUNT_TARGET=16 injecting 272 newly broken shapes (492 total)! Upgrade to "
            "libcublas{,Lt}.so.13 >= 13.8.2.12 (130802)."
        )

    return CublasVersionVerdict(
        arch="sm_103a",
        cublas_version=cublas_version,
        min_safe_version=B300_MIN_SAFE_CUBLAS_VERSION,
        safe=True,
        sm120_arch_immune=False,
        sm_count_target_safe=True,
        guidance=(
            f"B300 (sm_103a) cuBLAS {cublas_version} >= 130802 (13.8.2.12) CERTIFIED SAFE: "
            "0 / 816 sm=16 critical ALGO_ID=66 losses, 0 / 4,490 TF32 losses, 0 / 137 high-entropy "
            "random-vs-FP64 losses across cuBLASLt & cublasGemmEx."
        ),
    )


def describe_fp4_mma_portability() -> Fp4MmaPortability:
    """Return the certified RD14 Blackwell Gen-2 FP4 MMA Law (`MM-1..MM-3` + GPU 6 `threeway_audit`).

    Live silicon-to-silicon proof establishes **`SM120 (OMMA.SF) == B300 (UTCOMMA) != B200 (sm_100a)`**:
      - `0 / 38,426` bit diffs between live SM120 GPU 6 `OMMA.SF` and live B300 `UTCOMMA` (`206 / 206`
        identical divergences vs Gen-1 B200 `sm_100a`).
      - Exact shared accumulator law: `q = max(S, raw_exp(C)) - 35`, `K = 16` merge groups, verified
        to physical max `R - S <= 12` (`48`-bit span), `2^-174` per-`K=16` floor, subnormal `C`
        `raw_exp = -126`.
      - B300 `cta_group::2 == cta_group::1` across all 5 formats including `mxf4_k96` (`0 / 250,839,040`
        bit diffs across 148 SMs / 74 pairs); SM120 `188/188`-SM determinism `0 / 15,400,960` diffs.
    """
    return Fp4MmaPortability(
        law_name="Blackwell Gen-2 FP4 MMA Law",
        equivalence="SM120 (OMMA.SF) == B300 (UTCOMMA) != B200 (sm_100a)",
        q_formula="q = max(S, raw_exp(C)) - 35",
        merge_group_k=16,
        max_r_minus_s=12,
        accumulator_span_bits=48,
        sm120_vs_b300_diffs=0,
        sm120_vs_b300_checked=38_426,
        b200_identical_divergences=206,
        cta_group_2_vs_1_diffs=0,
        cta_group_2_vs_1_checked=250_839_040,
        mxf4_k96_2cta_supported=True,
        sm120_188sm_determinism_checked=15_400_960,
        summary=(
            "Blackwell Gen-2 FP4 MMA Law (RD14 MM-1..MM-3 + GPU 6 threeway_audit): live SM120 "
            "OMMA.SF == B300 UTCOMMA != B200 (sm_100a) with 0 / 38,426 bit diffs (206 / 206 "
            "identical divergences vs B200). Both chips obey q = max(S, raw_exp(C)) - 35, "
            "K = 16 merge groups, R - S <= 12 (48-bit span), 2^-174 per-K=16 floor, and "
            "subnormal C raw_exp = -126. B300 cta_group::2 == cta_group::1 across all 5 formats "
            "including mxf4_k96 (0 / 250,839,040 diffs); SM120 188-SM determinism = 0 / 15,400,960."
        ),
    )


__all__ = [
    "B300_BASE_CLOCK_MHZ",
    "B300_CLUSTER16_MAX_WAVE1_CTAS",
    "B300_CLUSTER4_MAX_WAVE1_CTAS",
    "B300_CLUSTER8_MAX_WAVE1_CTAS",
    "B300_CLUSTER_DOMAINS",
    "B300_CUBLAS_SPLITK_BROKEN_ALGO_ID",
    "B300_CUBLAS_SPLITK_TILE_BYTES",
    "B300_DYN_MPS_MAX_SUM_PCT",
    "B300_GPC_DOMAINS",
    "B300_L2_HALF_CLIFF_BYTES",
    "B300_L2_HOT_TMA_BDP_BYTES_PER_SM",
    "B300_L2_MAX_PERSIST_WAYS",
    "B300_L2_RETURN_BYTES_PER_CY_SM",
    "B300_L2_SAFE_PERSIST_MAX_MB",
    "B300_L2_TOTAL_BYTES",
    "B300_L2_WAYS",
    "B300_L2_WAY_BYTES",
    "B300_MAX_CLUSTER_GPC_ORDER",
    "B300_MIN_SAFE_CUBLAS_VERSION",
    "B300_SINGLE_DIE_MAX_CLUSTER_SPLITS",
    "B300_SM_COSCHED_ALIGNMENT",
    "B300_SM_COUNT",
    "B300_STRETCHED_CLOCK_MHZ",
    "B300_TC_STRETCHER_DISENGAGE_KNEE_MHZ",
    "B300_TC_STRETCHER_RATIO",
    "B300_TMA_1D_QUEUE_SLOTS",
    "B300_TMA_CE_PARITY_MIN_BYTES_PER_SM",
    "B300_TMA_G2S_BYTES_PER_CY_SM",
    "B300_TMA_GATHER4_QUEUE_SLOTS",
    "B300_TMA_S2G_BYTES_PER_CY_SM",
    "B300_UTMAPF_QUEUE_BYTES",
    "B300_ZERO_LEAK_MAGIC_SPLITS",
    "B300ClusterGridVerdict",
    "BLACKWELL_3WG_CTAPOOL_MAX_REG_SUM",
    "BLACKWELL_H2D_BATCH_INLINE_CLIFF_BYTES",
    "BLACKWELL_H2D_LOOP_SPILL_THRESHOLD_BYTES",
    "BLACKWELL_MBAR_EXPECT_TX_LIMIT",
    "BLACKWELL_MBAR_EXPECT_TX_MAX_BYTES",
    "BLACKWELL_MEMCPY_BATCH_CAP_RANGE",
    "CUDA_DEVICE_MAX_CONNECTIONS_RECOMMENDED",
    "CU_DEV_SM_RESOURCE_SPLIT_DEFAULT",
    "CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING",
    "CU_DEV_SM_RESOURCE_SPLIT_MAX_POTENTIAL_CLUSTER_SIZE",
    "CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE",
    "CU_TENSOR_MAP_L2_PROMOTION_L2_128B",
    "CU_TENSOR_MAP_L2_PROMOTION_L2_256B",
    "CU_TENSOR_MAP_L2_PROMOTION_L2_64B",
    "CU_TENSOR_MAP_L2_PROMOTION_NONE",
    "CeL2Impact",
    "CublasVersionVerdict",
    "DESC_UR_HI_EVICT_FIRST",
    "DESC_UR_HI_EVICT_LAST",
    "DESC_UR_HI_EVICT_NORMAL",
    "DESC_UR_HI_EVICT_UNCHANGED",
    "ENV_B300_GREENCTX_SPLIT",
    "Fp4MmaPortability",
    "GREENCTX_TWO_LAYER_ESCAPE_GUARDRAIL",
    "GreenCtxSplitPlan",
    "L2GatherPolicy",
    "L2PersistQuantization",
    "LazyModuleLoadingVerdict",
    "MemcpyBatchPolicy",
    "SM120_CLUSTER_DOMAINS",
    "SM120_FORBIDDEN_MPS_PCTS",
    "SM120_PARETO_MPS_PAIR",
    "SM120_SM_COUNT",
    "SM120_TMA_1D_QUEUE_SLOTS",
    "SM120_TMA_G2S_BYTES_PER_CY_SM",
    "SM120_TMA_QUEUE_PHYSICAL_SLOTS",
    "SM120_UTMAPF_QUEUE_BYTES",
    "Sm120MpsVerdict",
    "TMA_SWIZZLE_REQUIRED_ALIGNMENT_BYTES",
    "TMA_SWIZZLE_SPAN_BYTES",
    "TMA_SWIZZLE_VALID_DIRECTIONS",
    "TmaL2PromotionAdvice",
    "VALID_WORKLOAD_KINDS",
    "W128Footprint",
    "b300_smid_to_die",
    "b300_smid_to_gpc",
    "b300_w128_halo_pixel_index",
    "b300_w128_halo_source_w",
    "classify_ce_l2_impact",
    "compute_b300_w128_footprint",
    "describe_fp4_mma_portability",
    "max_active_clusters_for_domains",
    "quantize_b300_l2_persist_ways",
    "recommend_ldg_l2_hint",
    "recommend_memcpy_batch_policy",
    "recommend_sm120_mps_pct",
    "recommend_sm120_nccl_pcie_env",
    "recommend_tma_l2_promotion",
    "select_b300_zero_leak_split",
    "validate_b300_cluster_grid",
    "validate_b300_cublas_version",
    "validate_b300_greenctx_split",
    "validate_lazy_module_loading_for_memop",
    "validate_mbar_expect_tx",
    "validate_sm120_mps_pct",
    "validate_sm120_nccl_pcie_env",
    "validate_tma_gather4_descriptor",
    "validate_tma_swizzle_alignment",
    "validate_tma_swizzle_direction",
]
