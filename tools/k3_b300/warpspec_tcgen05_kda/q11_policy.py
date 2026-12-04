"""Shape-aware OPT Q11 warp-split & regime selector for B300 (sm_103a) tcgen05 + B1/B2 kernels.

Materializes the four winning B300 (NVIDIA B300 SXM6 AC, sm_103a, 148 SMs) OPT Q11 regimes:
  1. K=7168, N=4096, B1 (KDA/MUFU):      4+4 CTA256, 256 TMEM cols, 65616 B SMEM,  95 regs -> R2-normal (-15.6%)
  2. K=7168, N=4096, B2 (FP4/INT4 deq):  4+4 CTA256, 256 TMEM cols, 65616 B SMEM, 107 regs -> R2-normal (-20.4%)
  3. K=3584, N=3584, B1 (KDA/MUFU):      4+4 CTA256, 256 TMEM cols, 65616 B SMEM,  95 regs -> R2-normal (-40.1%)
  4. K=3584, N=3584, B2 (FP4/INT4 deq):  4+8 CTA384, 256 TMEM cols, 65616 B SMEM, 107 regs -> R2-normal (-30.5%, beats 4+4 by ~11%)

Policy invariants:
  - Default fused regime is R2-normal (`LDG.E.128`); R3 (`LDG.E.EF.128` + capture-baked 64 MiB L2)
    is strictly opt-in via `VLLM_MOET_K3_Q11_REGIME=r3` or `regime="r3"`.
  - `CCTL.E.PF2` is strictly OFF on `sm_103a` (enforced via `l2_persist_k3.allow_cctl_pf2`).
  - TMEM column budget is `tensor_warps * 64` (128 cols for 2+2, 256 cols for 4+4 and 4+8).
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import sys

_THIS_DIR = Path(__file__).resolve().parent
_K3_B300_DIR = _THIS_DIR.parent
if str(_K3_B300_DIR) not in sys.path:
    sys.path.insert(0, str(_K3_B300_DIR))

import l2_persist_k3 as k3l2  # noqa: E402

ENV_Q11_REGIME = "VLLM_MOET_K3_Q11_REGIME"
ENV_Q11_SPLIT = "VLLM_MOET_K3_Q11_SPLIT"

WS_Q11_SPLIT_2_2 = 0
WS_Q11_SPLIT_4_4 = 1
WS_Q11_SPLIT_4_8 = 2

WS_Q11_KIND_B1_KDA_MUFU = 0
WS_Q11_KIND_B2_DEQUANT = 1

WS_Q11_REGIME_R0_SEP_NORMAL = 0
WS_Q11_REGIME_R2_FUSED_NORMAL = 2
WS_Q11_REGIME_R3_FUSED_EF = 3

WS_Q11_MAX_TIMING_TASKS = 3
WS_Q11_STATE_WORDS = (64 * 1024 * 1024) // 4
WS_Q11_STATE_VECTORS = WS_Q11_STATE_WORDS // 4
WS_Q11_PACKED_WORDS = (8 * 1024 * 1024) // 4
WS_Q11_PACKED_SCALE_WORDS = WS_Q11_PACKED_WORDS // 4
WS_Q11_DEQUANT_HALVES_ONE = 8 * WS_Q11_PACKED_WORDS
WS_Q11_DEQUANT_HALVES = 2 * WS_Q11_DEQUANT_HALVES_ONE

VALID_Q11_SPLITS = ("2+2", "4+4", "4+8")
VALID_Q11_REGIMES = ("r0", "r2", "r3")
VALID_Q11_KINDS = ("b1", "b2")


@dataclass(frozen=True)
class Q11SplitGeometry:
    """Hardware CTA / TMEM / SMEM geometry for one Q11 warp-specialization split."""

    split: str
    split_id: int
    tensor_warps: int
    consumer_warps: int
    cta_threads: int
    tmem_columns: int
    shared_bytes: int
    active_blocks_per_sm: int = 1

    @property
    def timer_records_per_block(self) -> int:
        return self.tensor_warps * WS_Q11_MAX_TIMING_TASKS + self.consumer_warps


Q11_SPLIT_GEOMETRIES: dict[str, Q11SplitGeometry] = {
    "2+2": Q11SplitGeometry(
        split="2+2",
        split_id=WS_Q11_SPLIT_2_2,
        tensor_warps=2,
        consumer_warps=2,
        cta_threads=128,
        tmem_columns=128,
        shared_bytes=49200,
        active_blocks_per_sm=1,
    ),
    "4+4": Q11SplitGeometry(
        split="4+4",
        split_id=WS_Q11_SPLIT_4_4,
        tensor_warps=4,
        consumer_warps=4,
        cta_threads=256,
        tmem_columns=256,
        shared_bytes=65616,
        active_blocks_per_sm=1,
    ),
    "4+8": Q11SplitGeometry(
        split="4+8",
        split_id=WS_Q11_SPLIT_4_8,
        tensor_warps=4,
        consumer_warps=8,
        cta_threads=384,
        tmem_columns=256,
        shared_bytes=65616,
        active_blocks_per_sm=1,
    ),
}


@dataclass(frozen=True)
class Q11ReferenceCandidate:
    """Frozen OPT Q11 silicon reference record for one of the four winning B300 regimes."""

    k: int
    n: int
    consumer_kind: str
    split: str
    selected_regime: str
    tmem_columns: int
    shared_bytes: int
    expected_registers: int
    weights_mib: int
    num_tiles: int
    num_k_panels: int
    num_weight_panels: int
    r2_wall_us_primary: float
    r2_wall_us_reverse: float
    r2_gain_vs_r0_pct_primary: float
    r2_gain_vs_r0_pct_reverse: float
    r2_sw_primary: float
    r2_sw_reverse: float


Q11_WINNING_REGIMES: dict[tuple[int, str], Q11ReferenceCandidate] = {
    (7168, "b1"): Q11ReferenceCandidate(
        k=7168,
        n=4096,
        consumer_kind="b1",
        split="4+4",
        selected_regime="r2",
        tmem_columns=256,
        shared_bytes=65616,
        expected_registers=95,
        weights_mib=560,
        num_tiles=640,
        num_k_panels=448,
        num_weight_panels=1,
        r2_wall_us_primary=771.296,
        r2_wall_us_reverse=771.136,
        r2_gain_vs_r0_pct_primary=15.5584,
        r2_gain_vs_r0_pct_reverse=15.7294,
        r2_sw_primary=1.184292,
        r2_sw_reverse=1.186571,
    ),
    (7168, "b2"): Q11ReferenceCandidate(
        k=7168,
        n=4096,
        consumer_kind="b2",
        split="4+4",
        selected_regime="r2",
        tmem_columns=256,
        shared_bytes=65616,
        expected_registers=107,
        weights_mib=560,
        num_tiles=640,
        num_k_panels=448,
        num_weight_panels=1,
        r2_wall_us_primary=779.296,
        r2_wall_us_reverse=780.992,
        r2_gain_vs_r0_pct_primary=20.3812,
        r2_gain_vs_r0_pct_reverse=20.2053,
        r2_sw_primary=1.255985,
        r2_sw_reverse=1.253216,
    ),
    (3584, "b1"): Q11ReferenceCandidate(
        k=3584,
        n=3584,
        consumer_kind="b1",
        split="4+4",
        selected_regime="r2",
        tmem_columns=256,
        shared_bytes=65616,
        expected_registers=95,
        weights_mib=392,
        num_tiles=448,
        num_k_panels=224,
        num_weight_panels=2,
        r2_wall_us_primary=218.176,
        r2_wall_us_reverse=218.176,
        r2_gain_vs_r0_pct_primary=40.1300,
        r2_gain_vs_r0_pct_reverse=40.1562,
        r2_sw_primary=1.670725,
        r2_sw_reverse=1.671018,
    ),
    (3584, "b2"): Q11ReferenceCandidate(
        k=3584,
        n=3584,
        consumer_kind="b2",
        split="4+8",
        selected_regime="r2",
        tmem_columns=256,
        shared_bytes=65616,
        expected_registers=107,
        weights_mib=392,
        num_tiles=448,
        num_k_panels=224,
        num_weight_panels=2,
        r2_wall_us_primary=226.304,
        r2_wall_us_reverse=226.336,
        r2_gain_vs_r0_pct_primary=30.4690,
        r2_gain_vs_r0_pct_reverse=30.4660,
        r2_sw_primary=1.438066,
        r2_sw_reverse=1.438145,
    ),
}


@dataclass(frozen=True)
class Q11WarpspecConfig:
    """Resolved Q11 warp-specialization execution config for a (K, consumer_kind) workload."""

    k: int
    n: int | None
    consumer_kind: str
    consumer_kind_id: int
    split: str
    split_id: int
    regime: str
    regime_id: int
    tensor_warps: int
    consumer_warps: int
    cta_threads: int
    tmem_columns: int
    shared_bytes: int
    expected_registers: int
    active_blocks_per_sm: int
    fused: bool
    use_ldg_ef: bool
    l2_persist_mb: int
    use_cctl_pf2: bool
    reason: str


def normalize_q11_kind(consumer_kind: str | int) -> str:
    """Normalize consumer kind ('b1'|'kda_mufu'|0 or 'b2'|'dequant'|1)."""
    if isinstance(consumer_kind, int):
        if consumer_kind == WS_Q11_KIND_B1_KDA_MUFU:
            return "b1"
        if consumer_kind == WS_Q11_KIND_B2_DEQUANT:
            return "b2"
        raise ValueError(f"warpspec_q11: invalid consumer_kind={consumer_kind!r}")
    norm = str(consumer_kind).strip().lower()
    if norm in ("b1", "kda", "kda_mufu", "mufu"):
        return "b1"
    if norm in ("b2", "deq", "dequant", "fp4_int4", "fp4_int4_dequant"):
        return "b2"
    raise ValueError(
        f"warpspec_q11: invalid consumer_kind={consumer_kind!r}; expected 'b1' or 'b2'"
    )


def q11_kind_to_id(consumer_kind: str | int) -> int:
    return WS_Q11_KIND_B1_KDA_MUFU if normalize_q11_kind(consumer_kind) == "b1" else WS_Q11_KIND_B2_DEQUANT


def normalize_q11_split(split: str | int | None) -> str | None:
    """Normalize explicit warp split ('2+2'|'4+4'|'4+8') or return None for 'auto'."""
    if split is None:
        return None
    if isinstance(split, int):
        mapping = {
            WS_Q11_SPLIT_2_2: "2+2",
            WS_Q11_SPLIT_4_4: "4+4",
            WS_Q11_SPLIT_4_8: "4+8",
        }
        if split in mapping:
            return mapping[split]
        raise ValueError(f"warpspec_q11: invalid split_id={split!r}")
    norm = str(split).strip().lower()
    if norm in ("", "auto"):
        return None
    if norm in VALID_Q11_SPLITS:
        return norm
    raise ValueError(
        f"warpspec_q11: invalid split={split!r}; expected 'auto' or one of {VALID_Q11_SPLITS}"
    )


def q11_split_to_id(split: str | int) -> int:
    norm = normalize_q11_split(split)
    if norm is None:
        raise ValueError("warpspec_q11: concrete split required ('2+2', '4+4', or '4+8')")
    return Q11_SPLIT_GEOMETRIES[norm].split_id


def configured_q11_regime(env_value: str | None = None) -> str:
    """Return configured Q11 regime from VLLM_MOET_K3_Q11_REGIME (default: 'r2' normal)."""
    raw = os.environ.get(ENV_Q11_REGIME, "r2") if env_value is None else env_value
    norm = str(raw).strip().lower()
    if norm in ("", "r2", "r2_normal", "normal", "default"):
        return "r2"
    if norm in ("r3", "r3_ef", "ef"):
        return "r3"
    if norm in ("0", "off", "r0", "sep", "sequential"):
        return "r0"
    raise ValueError(
        f"warpspec_q11: invalid {ENV_Q11_REGIME}={raw!r}; expected one of {VALID_Q11_REGIMES} (default 'r2')"
    )


def normalize_q11_regime(regime: str | int | None) -> str:
    """Normalize explicit Q11 regime ('r0'|'r2'|'r3') or resolve env default when None."""
    if regime is None:
        return configured_q11_regime()
    if isinstance(regime, int):
        mapping = {
            WS_Q11_REGIME_R0_SEP_NORMAL: "r0",
            WS_Q11_REGIME_R2_FUSED_NORMAL: "r2",
            WS_Q11_REGIME_R3_FUSED_EF: "r3",
        }
        if regime in mapping:
            return mapping[regime]
        raise ValueError(f"warpspec_q11: invalid regime_id={regime!r}")
    return configured_q11_regime(str(regime))


def q11_regime_to_id(regime: str | int) -> int:
    norm = normalize_q11_regime(regime)
    return {
        "r0": WS_Q11_REGIME_R0_SEP_NORMAL,
        "r2": WS_Q11_REGIME_R2_FUSED_NORMAL,
        "r3": WS_Q11_REGIME_R3_FUSED_EF,
    }[norm]


def select_q11_warpspec_config(
    k: int,
    consumer_kind: str | int,
    *,
    n: int | None = None,
    regime: str | int | None = None,
    split: str | int | None = None,
    persist_mb: int | None = None,
    compute_capability: tuple[int, int] | None = k3l2.B300_COMPUTE_CAPABILITY,
    request_pf2: bool = False,
    raise_on_sm103a_pf2: bool = True,
) -> Q11WarpspecConfig:
    """Resolve the winning B300 (sm_103a) OPT Q11 split, regime, TMEM, and cache policy.

    Auto split routing:
      - K=7168, B1 -> 4+4 (CTA256, 256 TMEM cols, 65616 B SMEM,  95 regs)
      - K=7168, B2 -> 4+4 (CTA256, 256 TMEM cols, 65616 B SMEM, 107 regs)
      - K=3584, B1 -> 4+4 (CTA256, 256 TMEM cols, 65616 B SMEM,  95 regs)
      - K=3584, B2 -> 4+8 (CTA384, 256 TMEM cols, 65616 B SMEM, 107 regs; beats 4+4 by ~11%)
      - General fallback: B2 with K <= 3584 -> 4+8; otherwise -> 4+4.

    Regime default:
      - R2-normal (`LDG.E.128`, `use_ldg_ef=False`) unless overridden via `regime="r3"` /
        `VLLM_MOET_K3_Q11_REGIME=r3` (opt-in `LDG.E.EF.128` + capture-baked 64 MiB L2 persist)
        or `regime="r0"` (sequential baseline).
    """
    if k <= 0 or k % 16 != 0:
        raise ValueError(f"warpspec_q11: k must be a positive multiple of 16, got k={k}")
    if n is not None and n <= 0:
        raise ValueError(f"warpspec_q11: n must be positive when provided, got n={n}")

    kind_norm = normalize_q11_kind(consumer_kind)
    kind_id = q11_kind_to_id(kind_norm)

    # Enforce sm_103a CCTL.E.PF2 strictly OFF.
    use_pf2 = k3l2.allow_cctl_pf2(
        compute_capability=compute_capability,
        requested=request_pf2,
        raise_on_sm103a=raise_on_sm103a_pf2,
    )

    env_split_raw = os.environ.get(ENV_Q11_SPLIT) if split is None else None
    chosen_split = normalize_q11_split(split if split is not None else env_split_raw)
    if chosen_split is None:
        if (k, kind_norm) in Q11_WINNING_REGIMES:
            chosen_split = Q11_WINNING_REGIMES[(k, kind_norm)].split
            split_reason = f"Q11 winning split {chosen_split} for K={k} {kind_norm.upper()}"
        elif kind_norm == "b2" and k <= 3584:
            chosen_split = "4+8"
            split_reason = f"Q11 consumer-heavy fallback 4+8 for K={k} <= 3584 B2"
        else:
            chosen_split = "4+4"
            split_reason = f"Q11 balanced fallback 4+4 for K={k} {kind_norm.upper()}"
    else:
        split_reason = f"explicit split override {chosen_split}"

    geom = Q11_SPLIT_GEOMETRIES[chosen_split]
    regime_norm = normalize_q11_regime(regime)
    regime_id = q11_regime_to_id(regime_norm)
    fused = regime_id != WS_Q11_REGIME_R0_SEP_NORMAL
    use_ef = regime_id == WS_Q11_REGIME_R3_FUSED_EF

    if use_ef:
        resolved_persist_mb = (
            k3l2.B300_DEFAULT_PERSIST_MB if persist_mb is None else max(0, int(persist_mb))
        )
    else:
        resolved_persist_mb = 0 if persist_mb is None else max(0, int(persist_mb))

    if chosen_split == "2+2":
        expected_regs = 95 if kind_norm == "b1" else 106
    else:
        expected_regs = 95 if kind_norm == "b1" else 107

    reason = (
        f"sm_103a Q11: {split_reason}, CTA{geom.cta_threads}, {geom.tmem_columns} TMEM cols, "
        f"{geom.shared_bytes} B SMEM, regime={regime_norm.upper()} "
        f"({'opt-in EF + ' + str(resolved_persist_mb) + ' MiB capture-baked L2' if use_ef else 'normal LDG.E.128'}), "
        f"PF2={'ON' if use_pf2 else 'OFF'}"
    )

    return Q11WarpspecConfig(
        k=int(k),
        n=int(n) if n is not None else None,
        consumer_kind=kind_norm,
        consumer_kind_id=kind_id,
        split=geom.split,
        split_id=geom.split_id,
        regime=regime_norm,
        regime_id=regime_id,
        tensor_warps=geom.tensor_warps,
        consumer_warps=geom.consumer_warps,
        cta_threads=geom.cta_threads,
        tmem_columns=geom.tmem_columns,
        shared_bytes=geom.shared_bytes,
        expected_registers=expected_regs,
        active_blocks_per_sm=geom.active_blocks_per_sm,
        fused=fused,
        use_ldg_ef=use_ef,
        l2_persist_mb=resolved_persist_mb,
        use_cctl_pf2=use_pf2,
        reason=reason,
    )
