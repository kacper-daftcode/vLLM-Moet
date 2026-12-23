"""Strictly opt-in, default-OFF B300 (`sm_103a`) admission policies for W4A8 UBLKRED and 512 B MLA TMA GATHER4.

Mirrors the exact compile-time C++ constants and fail-closed gates in:
  - `w4a8_2cta_ublkred_sm103a.cuh` (`kB300W4A8UblkredMinFp8WeightBytes = 128 MiB`)
  - `mla_tma_gather4_512b_sm103a.cuh` (`kB300TmaGather4MinRowBytes = 512 B`)

Both levers default strictly OFF unless explicitly enabled via their environment variable:
  - `VLLM_MOET_B300_W4A8_UBLKRED=1`
  - `VLLM_MOET_B300_MLA_TMA_GATHER4=1`
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Mapping

ENV_B300_W4A8_UBLKRED = "VLLM_MOET_B300_W4A8_UBLKRED"
ENV_B300_MLA_TMA_GATHER4 = "VLLM_MOET_B300_MLA_TMA_GATHER4"

B300_SM_ARCH = 103
B300_W4A8_UBLKRED_MIN_FP8_WEIGHT_BYTES = 128 * 1024 * 1024  # 128 MiB
B300_W4A8_UBLKRED_SMALL_REJECT_CEILING_BYTES = 64 * 1024 * 1024  # <= 64 MiB rejected
B300_W4A8_UBLKRED_N_ALIGN = 256
B300_W4A8_UBLKRED_K_ALIGN = 128
B300_W4A8_UBLKRED_MIN_BATCH = 1
B300_W4A8_UBLKRED_MAX_BATCH = 32

B300_TMA_GATHER4_MIN_ROW_BYTES = 32
B300_TMA_GATHER4_L2_256B_MIN_ROW_BYTES = 256
B300_MLA_GATHER4_STAGES = 4


@dataclass(frozen=True)
class W4A8UblkredDecision:
    """Fail-closed admission decision for B300 2-CTA W4A8 UBLKRED."""

    enabled: bool
    reason: str
    n_out: int
    k_dim: int
    m_act: int
    sm_arch: int
    fp8_weight_bytes: int
    w4a8_total_bytes: int
    fp8_total_bytes: int
    persist_clusters: int


@dataclass(frozen=True)
class MlaGather4Decision:
    """Fail-closed dispatch decision for B300 4-stage MLA TMA GATHER4 (RD13 HH-B300 policy)."""

    enabled: bool
    backend: str  # "tma_gather4_l2_64b" | "tma_gather4_l2_none" | "tma_gather4_l2_256b" | "ldg_sts_fallback" | "rejected_invalid"
    reason: str
    row_bytes: int
    sm_arch: int


def _is_truthy(raw: str | None) -> bool:
    if raw is None:
        return False
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def is_w4a8_ublkred_requested(env: Mapping[str, str] | None = None) -> bool:
    e = os.environ if env is None else env
    return _is_truthy(e.get(ENV_B300_W4A8_UBLKRED))


def is_mla_tma_gather4_requested(env: Mapping[str, str] | None = None) -> bool:
    e = os.environ if env is None else env
    return _is_truthy(e.get(ENV_B300_MLA_TMA_GATHER4))


def recommended_w4a8_persist_clusters(n_out: int, k_dim: int, sm_count: int = 148) -> int:
    if n_out <= 0 or k_dim <= 0 or sm_count <= 0:
        return 0
    num_n_clusters = n_out // B300_W4A8_UBLKRED_N_ALIGN
    total_k_tiles = k_dim // B300_W4A8_UBLKRED_K_ALIGN
    total_linear = num_n_clusters * total_k_tiles
    return min(total_linear, sm_count * 2)


def decide_w4a8_ublkred_admission(
    *,
    n_out: int,
    k_dim: int,
    m_act: int,
    sm_arch: int = B300_SM_ARCH,
    sm_count: int = 148,
    env: Mapping[str, str] | None = None,
) -> W4A8UblkredDecision:
    """Fail-closed policy gate for B300 2-CTA W4A8 UBLKRED.

    Default OFF unless `VLLM_MOET_B300_W4A8_UBLKRED=1`.
    Admits wide projections with `N * K >= 128 MiB` (`18944x8192`, `18944x16384`, `M in 1..32`);
    explicitly rejects small `<= 64 MiB` linears (`8192x8192`) to avoid the 2-CTA launch floor.
    """
    fp8_w = max(0, int(n_out)) * max(0, int(k_dim))
    sf_b = max(0, int(n_out)) * (max(0, int(k_dim)) // 32)
    w4_tot = (fp8_w // 2) + sf_b
    fp8_tot = fp8_w + sf_b

    if not is_w4a8_ublkred_requested(env):
        return W4A8UblkredDecision(
            enabled=False,
            reason=f"disabled_by_default (set {ENV_B300_W4A8_UBLKRED}=1 to opt in)",
            n_out=n_out,
            k_dim=k_dim,
            m_act=m_act,
            sm_arch=sm_arch,
            fp8_weight_bytes=fp8_w,
            w4a8_total_bytes=w4_tot,
            fp8_total_bytes=fp8_tot,
            persist_clusters=0,
        )
    if int(sm_arch) != B300_SM_ARCH:
        return W4A8UblkredDecision(
            enabled=False,
            reason=f"unsupported_arch sm_{sm_arch} (requires sm_103a)",
            n_out=n_out,
            k_dim=k_dim,
            m_act=m_act,
            sm_arch=sm_arch,
            fp8_weight_bytes=fp8_w,
            w4a8_total_bytes=w4_tot,
            fp8_total_bytes=fp8_tot,
            persist_clusters=0,
        )
    if (
        n_out <= 0
        or k_dim <= 0
        or (n_out % B300_W4A8_UBLKRED_N_ALIGN) != 0
        or (k_dim % B300_W4A8_UBLKRED_K_ALIGN) != 0
    ):
        return W4A8UblkredDecision(
            enabled=False,
            reason=(
                f"unaligned_shape N={n_out}, K={k_dim} "
                f"(requires N % {B300_W4A8_UBLKRED_N_ALIGN} == 0 and K % {B300_W4A8_UBLKRED_K_ALIGN} == 0)"
            ),
            n_out=n_out,
            k_dim=k_dim,
            m_act=m_act,
            sm_arch=sm_arch,
            fp8_weight_bytes=fp8_w,
            w4a8_total_bytes=w4_tot,
            fp8_total_bytes=fp8_tot,
            persist_clusters=0,
        )
    if not (B300_W4A8_UBLKRED_MIN_BATCH <= m_act <= B300_W4A8_UBLKRED_MAX_BATCH):
        return W4A8UblkredDecision(
            enabled=False,
            reason=(
                f"batch_out_of_range M={m_act} "
                f"(requires {B300_W4A8_UBLKRED_MIN_BATCH} <= M <= {B300_W4A8_UBLKRED_MAX_BATCH})"
            ),
            n_out=n_out,
            k_dim=k_dim,
            m_act=m_act,
            sm_arch=sm_arch,
            fp8_weight_bytes=fp8_w,
            w4a8_total_bytes=w4_tot,
            fp8_total_bytes=fp8_tot,
            persist_clusters=0,
        )
    if fp8_w < B300_W4A8_UBLKRED_MIN_FP8_WEIGHT_BYTES:
        return W4A8UblkredDecision(
            enabled=False,
            reason=(
                f"rejected_small_weight_matrix ({fp8_w / (1024 * 1024):.1f} MiB < "
                f"{B300_W4A8_UBLKRED_MIN_FP8_WEIGHT_BYTES // (1024 * 1024)} MiB floor; fall back to cuBLASLt)"
            ),
            n_out=n_out,
            k_dim=k_dim,
            m_act=m_act,
            sm_arch=sm_arch,
            fp8_weight_bytes=fp8_w,
            w4a8_total_bytes=w4_tot,
            fp8_total_bytes=fp8_tot,
            persist_clusters=0,
        )
    return W4A8UblkredDecision(
        enabled=True,
        reason="ok_sm103a_w4a8_2cta_ublkred",
        n_out=n_out,
        k_dim=k_dim,
        m_act=m_act,
        sm_arch=sm_arch,
        fp8_weight_bytes=fp8_w,
        w4a8_total_bytes=w4_tot,
        fp8_total_bytes=fp8_tot,
        persist_clusters=recommended_w4a8_persist_clusters(n_out, k_dim, sm_count=sm_count),
    )


def decide_mla_tma_gather4(
    *,
    row_bytes: int,
    sm_arch: int = B300_SM_ARCH,
    prefer_l2_256b: bool = False,
    env: Mapping[str, str] | None = None,
) -> MlaGather4Decision:
    """Fail-closed RD13 policy gate for B300 4-stage Sparse MLA TMA GATHER4.

    Default OFF unless `VLLM_MOET_B300_MLA_TMA_GATHER4=1`.
    On `sm_103a`:
      - `32 B` / `64 B`: `tma_gather4_l2_64b` (`CU_TENSOR_MAP_L2_PROMOTION_L2_64B`; `-22.36% pJ/B`
        @ `32 B`, `#1` on chip `3,178.8 GB/s, 237.63 pJ/B` @ `64 B`).
      - `128 B`: `tma_gather4_l2_none` (`6,236.0 GB/s`; forbids `L2_256B`'s `-24.07%` cliff!).
      - `>= 256 B` (multiples of `128 B`): `tma_gather4_l2_none` (`7,080.9 GB/s` Cold-HBM3e @ `512 B`)
        or `tma_gather4_l2_256b` when `prefer_l2_256b=True` (`L2_256B` strictly gated `>= 256 B`).
      - Non-`sm_103a` or unaligned widths fall back cleanly to `LDG+STS`.
    """
    if row_bytes <= 0 or (row_bytes % 16) != 0:
        return MlaGather4Decision(
            enabled=False,
            backend="rejected_invalid",
            reason=f"invalid_row_bytes {row_bytes} (must be positive multiple of 16)",
            row_bytes=row_bytes,
            sm_arch=sm_arch,
        )
    if not is_mla_tma_gather4_requested(env):
        return MlaGather4Decision(
            enabled=False,
            backend="ldg_sts_fallback",
            reason=f"disabled_by_default (set {ENV_B300_MLA_TMA_GATHER4}=1 to opt in)",
            row_bytes=row_bytes,
            sm_arch=sm_arch,
        )
    if int(sm_arch) != B300_SM_ARCH:
        return MlaGather4Decision(
            enabled=False,
            backend="ldg_sts_fallback",
            reason=f"unsupported_arch sm_{sm_arch} (B300 GATHER4 policy is sm_103a-only; fall back to LDG+STS)",
            row_bytes=row_bytes,
            sm_arch=sm_arch,
        )
    if row_bytes in (32, 64):
        return MlaGather4Decision(
            enabled=True,
            backend="tma_gather4_l2_64b",
            reason="ok_sm103a_mla_tma_gather4_l2_64b",
            row_bytes=row_bytes,
            sm_arch=sm_arch,
        )
    if row_bytes == 128:
        return MlaGather4Decision(
            enabled=True,
            backend="tma_gather4_l2_none",
            reason="ok_sm103a_mla_tma_gather4_128b_none",
            row_bytes=row_bytes,
            sm_arch=sm_arch,
        )
    if row_bytes >= B300_TMA_GATHER4_L2_256B_MIN_ROW_BYTES and (row_bytes % 128) == 0:
        if prefer_l2_256b:
            return MlaGather4Decision(
                enabled=True,
                backend="tma_gather4_l2_256b",
                reason="ok_sm103a_mla_tma_gather4_l2_256b",
                row_bytes=row_bytes,
                sm_arch=sm_arch,
            )
        return MlaGather4Decision(
            enabled=True,
            backend="tma_gather4_l2_none",
            reason="ok_sm103a_mla_tma_gather4_none",
            row_bytes=row_bytes,
            sm_arch=sm_arch,
        )
    return MlaGather4Decision(
        enabled=False,
        backend="ldg_sts_fallback",
        reason=(
            f"row_bytes={row_bytes} unsupported by B300 TMA GATHER4 policy "
            "(supported: 32, 64, 128, or >= 256 B multiples of 128 B); fall back to LDG+STS"
        ),
        row_bytes=row_bytes,
        sm_arch=sm_arch,
    )
