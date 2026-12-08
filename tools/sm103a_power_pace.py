#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Opt-in Power-Pace Interleaving scheduler for power-capped Blackwell GPUs.

Encodes silicon-measured hardware power-governor dynamics for datacenter B300 (`sm_103a`, 1100 W)
and workstation SM120 (`sm_120a`, 400 W):

  - `sm_103a` (B300, 1100 W): `50 ms` BF16/MXFP8 turbo window (`60 ms` NVFP4) with smooth
    leaky-integrator clamping, recovery time constant `tau_rec ~ 42 ms` (`35-50 ms`), full
    integrator recharge during active HBM3e reads (`~640 W`, `dP ~ 460 W`), wall-clock sweet
    spot `2-14 ms` (`-5.8%..-6.5%` vs contiguous, `-24.6%..-28.9%` vs concurrent 2-stream), and
    energy sweet spot `~28 ms` (`-11.1%` energy/tok vs contiguous, `-27.0%` vs concurrent).
  - `sm_120a` (400 W): `58 ms` turbo window followed by a `-51%` PID undershoot (`1,168 MHz`),
    idle recovery `tau_rec ~ 22 ms` (`20-25 ms`), NO recharge during active GDDR7 streaming
    (`374 W / 400 W`, `dP = 26 W < 50 W`). AllReduce-wait phases (`dP >= 150 W`) recharge cleanly
    (`-7.4%` vs contiguous).

Fail-closed guardrails:
  - Default OFF (`VLLM_MOET_POWER_PACE=0`, 100% inert contiguous execution).
  - Fails closed whenever power contrast `dP = P_cap - P_low < min_power_contrast_w` (`50 W`) or
    when `low_power_kind == "memory"` on an architecture where memory reads do not recharge the
    integrator (`sm_120a` GDDR7).
  - Explicitly rejects concurrent `GEMM || HBM` 2-stream overlap under power cap (`+24..+33%`
    wall-clock regression and `+26..+27%` energy regression from power-cap contention).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import Callable, Mapping, Sequence, TypeVar

ENV_POWER_PACE = "VLLM_MOET_POWER_PACE"

VALID_LOW_POWER_KINDS: frozenset[str] = frozenset({"memory", "allreduce", "idle"})
VALID_OBJECTIVES: frozenset[str] = frozenset({"wall_clock", "energy"})

_T = TypeVar("_T")


@dataclass(frozen=True)
class GovernorProfile:
    """Silicon-characterized hardware power-governor parameters for one Blackwell architecture."""

    arch: str
    tdp_w: float
    turbo_window_ms: float
    nvfp4_turbo_window_ms: float
    pid_undershoot_mhz: int
    tau_rec_ms: float
    recharges_during_hbm: bool
    min_power_contrast_w: float
    optimal_burst_min_ms: float
    optimal_burst_max_ms: float
    wall_clock_target_ms: float
    energy_target_ms: float

    def turbo_window_for_dtype(self, dtype: str = "bf16") -> float:
        norm = str(dtype).strip().lower()
        if norm in ("nvfp4", "fp4", "nvint4", "mxfp4"):
            return self.nvfp4_turbo_window_ms
        return self.turbo_window_ms


GOVERNOR_PROFILES: dict[str, GovernorProfile] = {
    "sm_103a": GovernorProfile(
        arch="sm_103a",
        tdp_w=1100.0,
        turbo_window_ms=50.0,
        nvfp4_turbo_window_ms=60.0,
        pid_undershoot_mhz=0,
        tau_rec_ms=42.0,
        recharges_during_hbm=True,
        min_power_contrast_w=50.0,
        optimal_burst_min_ms=2.0,
        optimal_burst_max_ms=28.0,
        wall_clock_target_ms=4.5,
        energy_target_ms=28.0,
    ),
    "sm_120a": GovernorProfile(
        arch="sm_120a",
        tdp_w=400.0,
        turbo_window_ms=58.0,
        nvfp4_turbo_window_ms=60.0,
        pid_undershoot_mhz=1168,
        tau_rec_ms=22.0,
        recharges_during_hbm=False,
        min_power_contrast_w=50.0,
        optimal_burst_min_ms=2.0,
        optimal_burst_max_ms=45.0,
        wall_clock_target_ms=12.0,
        energy_target_ms=28.0,
    ),
}


@dataclass(frozen=True)
class SchedulePhase:
    """One time-multiplexed phase inside a Power-Pace schedule."""

    kind: str  # "compute" | "memory" | "allreduce" | "idle"
    op_count: int
    estimated_ms: float


@dataclass(frozen=True)
class PowerPacePlan:
    """Validated execution plan emitted by `plan_power_pace_schedule`."""

    enabled: bool
    interleave_active: bool
    arch: str
    dtype: str
    objective: str
    low_power_kind: str
    power_contrast_w: float
    turbo_window_ms: float
    burst_ops: int
    burst_ms: float
    num_bursts: int
    low_power_slice_ms: float
    reject_concurrent_overlap: bool
    concurrent_overlap_note: str
    phases: tuple[SchedulePhase, ...]
    reason: str


def _parse_bool_env(raw: str) -> bool:
    norm = raw.strip().lower()
    if norm in ("", "0", "false", "no", "off"):
        return False
    if norm in ("1", "true", "yes", "on"):
        return True
    raise ValueError(f"sm103a_power_pace: invalid {ENV_POWER_PACE}={raw!r}; expected 0 or 1")


def resolve_power_pace_enabled(
    enabled: bool | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Resolve runtime enablement from an explicit bool or `VLLM_MOET_POWER_PACE` (default OFF)."""
    if enabled is not None:
        if not isinstance(enabled, bool):
            raise ValueError(f"sm103a_power_pace: enabled must be bool or None, got {enabled!r}")
        return enabled
    source = os.environ if env is None else env
    return _parse_bool_env(str(source.get(ENV_POWER_PACE, "")))


def _normalize_arch(arch: str | tuple[int, int]) -> str:
    if isinstance(arch, tuple):
        if arch == (10, 3):
            return "sm_103a"
        if arch[0] == 12:
            return "sm_120a"
        return f"sm_{arch[0]}{arch[1]}"
    norm = str(arch).strip().lower()
    if norm in ("sm_103a", "sm103a", "sm_103", "sm103", "b300"):
        return "sm_103a"
    if norm in ("sm_120a", "sm120a", "sm_120", "sm120"):
        return "sm_120a"
    return norm


def get_governor_profile(arch: str | tuple[int, int]) -> GovernorProfile:
    """Return the silicon-verified `GovernorProfile` for `sm_103a` or `sm_120a`."""
    ar = _normalize_arch(arch)
    if ar not in GOVERNOR_PROFILES:
        raise ValueError(
            f"sm103a_power_pace: unsupported arch={arch!r}; expected 'sm_103a' or 'sm_120a'"
        )
    return GOVERNOR_PROFILES[ar]


def should_reject_concurrent_overlap(
    arch: str | tuple[int, int],
    low_power_kind: str,
    *,
    power_cap_bound: bool = True,
) -> tuple[bool, str]:
    """Return `(reject, reason)` for concurrent 2-stream `GEMM || Memory` overlap under a power cap.

    Under a hard power ceiling, concurrent `GEMM || HBM` steals power directly from Tensor Cores,
    regressing wall-clock time by `+24..+33%` and total energy by `+26..+27%`.
    """
    ar = _normalize_arch(arch)
    kind = str(low_power_kind).strip().lower()
    if kind not in VALID_LOW_POWER_KINDS:
        raise ValueError(f"sm103a_power_pace: invalid low_power_kind={low_power_kind!r}")
    if power_cap_bound and kind == "memory":
        return (
            True,
            f"reject concurrent GEMM || HBM 2-stream overlap on {ar} under power cap "
            "(+24..+33% wall-clock and +26..+27% energy regression vs time-multiplexed pacing)",
        )
    return False, "overlap_not_power_contended"


def _build_contiguous_phases(
    compute_ops: int,
    compute_op_ms: float,
    low_power_kind: str,
    low_power_phase_ms: float,
) -> tuple[SchedulePhase, ...]:
    phases: list[SchedulePhase] = [
        SchedulePhase(kind="compute", op_count=compute_ops, estimated_ms=round(compute_ops * compute_op_ms, 4))
    ]
    if low_power_phase_ms > 0.0:
        phases.append(SchedulePhase(kind=low_power_kind, op_count=1, estimated_ms=round(low_power_phase_ms, 4)))
    return tuple(phases)


def plan_power_pace_schedule(
    compute_ops: int,
    compute_op_ms: float,
    low_power_phase_ms: float,
    low_power_draw_w: float,
    *,
    low_power_kind: str = "memory",
    arch: str | tuple[int, int] = "sm_103a",
    dtype: str = "bf16",
    objective: str = "wall_clock",
    requested_concurrent_overlap: bool = False,
    enabled: bool | None = None,
    env: Mapping[str, str] | None = None,
) -> PowerPacePlan:
    """Partition compute and low-power phases into `< turbo_window_ms` bursts with fail-closed guards.

    When `enabled=False` or `env` leaves `VLLM_MOET_POWER_PACE` disabled, returns a 100%-inert
    contiguous plan. When active:
      - Rejects concurrent `GEMM || HBM` 2-stream overlap under power cap.
      - Fails closed when `dP = P_cap - P_low < min_power_contrast_w` or when `low_power_kind ==
        "memory"` on `sm_120a` (GDDR7 draws 374 W / 400 W and blocks recharge).
      - Partitions compute ops into bursts strictly shorter than `turbo_window_ms`, targeting
        `~4.5 ms` (`wall_clock`) or `~28 ms` (`energy` sweet spot) on `sm_103a`.
    """
    if isinstance(compute_ops, bool) or not isinstance(compute_ops, int) or compute_ops <= 0:
        raise ValueError(f"sm103a_power_pace: compute_ops must be a positive int, got {compute_ops!r}")
    if compute_op_ms <= 0.0 or not math.isfinite(compute_op_ms):
        raise ValueError(f"sm103a_power_pace: compute_op_ms must be > 0, got {compute_op_ms!r}")
    if low_power_phase_ms < 0.0 or not math.isfinite(low_power_phase_ms):
        raise ValueError(f"sm103a_power_pace: low_power_phase_ms must be >= 0, got {low_power_phase_ms!r}")
    if low_power_draw_w < 0.0 or not math.isfinite(low_power_draw_w):
        raise ValueError(f"sm103a_power_pace: low_power_draw_w must be >= 0, got {low_power_draw_w!r}")

    kind = str(low_power_kind).strip().lower()
    if kind not in VALID_LOW_POWER_KINDS:
        raise ValueError(
            f"sm103a_power_pace: invalid low_power_kind={low_power_kind!r}; expected {sorted(VALID_LOW_POWER_KINDS)}"
        )
    obj = str(objective).strip().lower()
    if obj not in VALID_OBJECTIVES:
        raise ValueError(
            f"sm103a_power_pace: invalid objective={objective!r}; expected {sorted(VALID_OBJECTIVES)}"
        )

    profile = get_governor_profile(arch)
    turbo_ms = profile.turbo_window_for_dtype(dtype)
    total_compute_ms = float(compute_ops) * float(compute_op_ms)
    power_contrast_w = round(profile.tdp_w - float(low_power_draw_w), 3)
    contig_phases = _build_contiguous_phases(compute_ops, compute_op_ms, kind, low_power_phase_ms)

    if enabled is False or (enabled is None and env is not None and not resolve_power_pace_enabled(env=env)):
        return PowerPacePlan(
            enabled=False,
            interleave_active=False,
            arch=profile.arch,
            dtype=str(dtype).strip().lower(),
            objective=obj,
            low_power_kind=kind,
            power_contrast_w=power_contrast_w,
            turbo_window_ms=turbo_ms,
            burst_ops=compute_ops,
            burst_ms=round(total_compute_ms, 4),
            num_bursts=1,
            low_power_slice_ms=round(low_power_phase_ms, 4),
            reject_concurrent_overlap=False,
            concurrent_overlap_note="",
            phases=contig_phases,
            reason="disabled_default_off",
        )

    reject_conc, conc_note = should_reject_concurrent_overlap(profile.arch, kind, power_cap_bound=True)
    if requested_concurrent_overlap and reject_conc:
        conc_note = f"BLOCKED requested concurrent overlap: {conc_note}"

    # Fail closed if there is no low-power phase to interleave with.
    if low_power_phase_ms <= 0.0:
        return PowerPacePlan(
            enabled=True,
            interleave_active=False,
            arch=profile.arch,
            dtype=str(dtype).strip().lower(),
            objective=obj,
            low_power_kind=kind,
            power_contrast_w=power_contrast_w,
            turbo_window_ms=turbo_ms,
            burst_ops=compute_ops,
            burst_ms=round(total_compute_ms, 4),
            num_bursts=1,
            low_power_slice_ms=0.0,
            reject_concurrent_overlap=reject_conc,
            concurrent_overlap_note=conc_note,
            phases=contig_phases,
            reason="no_low_power_phase_available",
        )

    # Fail closed if memory phase cannot recharge the governor (e.g. SM120 GDDR7 at 374 W).
    if kind == "memory" and not profile.recharges_during_hbm:
        return PowerPacePlan(
            enabled=True,
            interleave_active=False,
            arch=profile.arch,
            dtype=str(dtype).strip().lower(),
            objective=obj,
            low_power_kind=kind,
            power_contrast_w=power_contrast_w,
            turbo_window_ms=turbo_ms,
            burst_ops=compute_ops,
            burst_ms=round(total_compute_ms, 4),
            num_bursts=1,
            low_power_slice_ms=round(low_power_phase_ms, 4),
            reject_concurrent_overlap=reject_conc,
            concurrent_overlap_note=conc_note,
            phases=contig_phases,
            reason=(
                f"fail_closed_no_memory_recharge({profile.arch} dP={power_contrast_w:.1f}W; "
                "memory phase does not recharge hardware power integrator)"
            ),
        )

    # Fail closed when power contrast dP = P_cap - P_low < min_power_contrast_w.
    if power_contrast_w < profile.min_power_contrast_w:
        return PowerPacePlan(
            enabled=True,
            interleave_active=False,
            arch=profile.arch,
            dtype=str(dtype).strip().lower(),
            objective=obj,
            low_power_kind=kind,
            power_contrast_w=power_contrast_w,
            turbo_window_ms=turbo_ms,
            burst_ops=compute_ops,
            burst_ms=round(total_compute_ms, 4),
            num_bursts=1,
            low_power_slice_ms=round(low_power_phase_ms, 4),
            reject_concurrent_overlap=reject_conc,
            concurrent_overlap_note=conc_note,
            phases=contig_phases,
            reason=(
                f"fail_closed_insufficient_power_contrast(dP={power_contrast_w:.1f}W < "
                f"min={profile.min_power_contrast_w:.1f}W)"
            ),
        )

    # Already fits well within a single turbo burst -> no need to fragment further.
    target_ms = profile.energy_target_ms if obj == "energy" else profile.wall_clock_target_ms
    max_safe_burst_ms = min(profile.optimal_burst_max_ms, 0.90 * turbo_ms)
    target_ms = max(profile.optimal_burst_min_ms, min(target_ms, max_safe_burst_ms))

    if total_compute_ms <= target_ms or compute_ops == 1:
        return PowerPacePlan(
            enabled=True,
            interleave_active=False,
            arch=profile.arch,
            dtype=str(dtype).strip().lower(),
            objective=obj,
            low_power_kind=kind,
            power_contrast_w=power_contrast_w,
            turbo_window_ms=turbo_ms,
            burst_ops=compute_ops,
            burst_ms=round(total_compute_ms, 4),
            num_bursts=1,
            low_power_slice_ms=round(low_power_phase_ms, 4),
            reject_concurrent_overlap=reject_conc,
            concurrent_overlap_note=conc_note,
            phases=contig_phases,
            reason="already_within_single_turbo_burst",
        )

    raw_burst_ops = max(1, int(round(target_ms / compute_op_ms)))
    max_ops_below_turbo = max(1, int(math.floor((turbo_ms - 1e-9) / compute_op_ms)))
    burst_ops = max(1, min(compute_ops, raw_burst_ops, max_ops_below_turbo))
    if burst_ops >= compute_ops:
        burst_ops = max(1, compute_ops // 2)

    num_bursts = (compute_ops + burst_ops - 1) // burst_ops
    mem_slice_ms = low_power_phase_ms / float(num_bursts)

    phases: list[SchedulePhase] = []
    remaining = compute_ops
    for _ in range(num_bursts):
        chunk = min(burst_ops, remaining)
        remaining -= chunk
        phases.append(SchedulePhase(kind="compute", op_count=chunk, estimated_ms=round(chunk * compute_op_ms, 4)))
        phases.append(SchedulePhase(kind=kind, op_count=1, estimated_ms=round(mem_slice_ms, 4)))
    assert remaining == 0

    return PowerPacePlan(
        enabled=True,
        interleave_active=True,
        arch=profile.arch,
        dtype=str(dtype).strip().lower(),
        objective=obj,
        low_power_kind=kind,
        power_contrast_w=power_contrast_w,
        turbo_window_ms=turbo_ms,
        burst_ops=burst_ops,
        burst_ms=round(burst_ops * compute_op_ms, 4),
        num_bursts=num_bursts,
        low_power_slice_ms=round(mem_slice_ms, 4),
        reject_concurrent_overlap=reject_conc,
        concurrent_overlap_note=conc_note,
        phases=tuple(phases),
        reason=f"interleaved_{obj}_{profile.arch}_burst_below_turbo",
    )


def resolve_power_pace_schedule(
    compute_ops: int,
    compute_op_ms: float,
    low_power_phase_ms: float,
    low_power_draw_w: float,
    *,
    low_power_kind: str = "memory",
    arch: str | tuple[int, int] = "sm_103a",
    dtype: str = "bf16",
    objective: str = "wall_clock",
    requested_concurrent_overlap: bool = False,
    enabled: bool | None = None,
    env: Mapping[str, str] | None = None,
) -> PowerPacePlan:
    """Resolve a `PowerPacePlan` honoring `VLLM_MOET_POWER_PACE` (default OFF)."""
    is_on = resolve_power_pace_enabled(enabled, env=env)
    return plan_power_pace_schedule(
        compute_ops,
        compute_op_ms,
        low_power_phase_ms,
        low_power_draw_w,
        low_power_kind=low_power_kind,
        arch=arch,
        dtype=dtype,
        objective=objective,
        requested_concurrent_overlap=requested_concurrent_overlap,
        enabled=is_on,
    )


def execute_power_pace_schedule(
    plan: PowerPacePlan,
    compute_ops_seq: Sequence[_T],
    run_compute_op: Callable[[_T], None],
    run_low_power_slice: Callable[[int, int], None],
) -> tuple[int, int]:
    """Execute a planned schedule in strict time-multiplexed order.

    Returns `(compute_ops_executed, low_power_slices_executed)`. Guarantees every compute op in
    `compute_ops_seq` executes exactly once in original order.
    """
    cursor = 0
    total_low = sum(1 for ph in plan.phases if ph.kind != "compute")
    low_idx = 0
    for phase in plan.phases:
        if phase.kind == "compute":
            for _ in range(phase.op_count):
                run_compute_op(compute_ops_seq[cursor])
                cursor += 1
        else:
            run_low_power_slice(low_idx, total_low)
            low_idx += 1
    if cursor != len(compute_ops_seq):
        raise RuntimeError(
            f"sm103a_power_pace: executed {cursor} compute ops, expected {len(compute_ops_seq)}"
        )
    return cursor, low_idx
