"""Hardware L2 persisting window and cache-policy utility for Kimi K3 / K3.1 (sm_103a B300 & sm_120).

Kimi K3 / K3.1 runs a hybrid 69 KDA (linear attention with recurrent state) + 24 Gated MLA +
92 MoE layers (896 experts, top-16 + 2 BF16 shared experts). Each MoE layer streams hundreds of
megabytes of routed expert weights through L2, evicting hot KDA recurrent states, MLA KV pages,
and shared-expert weights between layers unless protected by hardware L2 persistence and
streaming cache hints.

Silicon-verified B300 (NVIDIA B300 SXM6 AC, sm_103a, 148 SMs, driver 580.126.09) parameters:
  - Total L2 cache:            132,644,864 B (126.5 MiB)
  - Max persisting L2 cache:    82,903,040 B (79.0625 MiB / 79.06 MiB)
  - Max access-policy window:  134,217,728 B (128 MiB)
  - OPT Q5 (opTC-Q5-L2-1.md):
      * Default VLLM_MOET_K3_L2_PERSIST_MB=64 on sm_103a (NOT 79 MiB and NOT 128 MiB, which
        regresses -4.7%..-7.6% when exceeding the 79.06 MiB persisting cap).
      * Capture-baked CUDA Graph rule: setting the 64 MiB persisting window before/inside
        CUDA Graph capture cuts KDA re-read -27.74% (inside) / -27.26% (pre), whereas
        replay-only (setting the window only before graph replay) yields just -3.85%
        (range -2.41%..+16.14%). Use `prepare_capture_persisting_l2()` before capture and
        `k3_capture_baked_l2_persist_window()` inside capture.
      * CCTL.E.PF2 (`prefetch.global.L2`) is NEGATIVE on B300 HBM3e (-4.66% at +2 lines,
        -3.65% at +4 lines) and is strictly DISABLED on sm_103a.
  - OPT Q7 (opTC-Q7-K3STREAM-1.md):
      * Per-shape LDG.E.EF.128 (`ld.global.cs.v4.u32`) routing on Kimi K3.1:
          - M=1 (all K: K=3584 N=3072/3584, K=7168 N=4096): EF ON
            (-42.9..-43.1% KDA re-read, -5.88..-6.98% combined wall).
          - K=7168, M=4 (N=4096): EF ON
            (-9.06..-9.09% combined wall, +14.4..+15.6% solo weight BW).
          - K=3584, M=4 (N=3072/3584): EF OFF (normal LDG.E.128; EF regresses solo BW
            -2.66..-4.68% and yields 0.00% combined wall gain).
          - Unverified shapes default to EF OFF (no blanket global EF).
  - OPT Q12 co-residency cap (`Q12_B300_SAFE_L2_PERSIST_MB = 48`):
      * Physical 16-way mechanism on B300 (`126.5 MiB` total L2 = `16` ways x `7.90625 MiB/way`,
        `8,290,304 B/way`; hardware max persisting cap = `10/16` ways = `79.0625 MiB`): the
        half-L2 write-partition cliff sits at `8/16` ways (`63.25 MiB`). Reserving `>= 64 MiB`
        locks `>= 9/16` ways (`> 50%` of L2) into the persisting partition, starving streaming
        write-allocate / eviction ways and collapsing streaming `STG` throughput by `-38%..-49%`
        (`+40.9%` MoE scratch write latency, `+8.83%` 12-layer prefill regression). Capping
        persisting L2 to `<= 48 MiB` (`<= 7/16` ways, strictly `< 63.25 MiB`) keeps `>= 9/16`
        ways free for streaming writes (`+0.0%` write overhead) while preserving the full `-25.0%`
        KDA re-read speedup on both decode and prefill.
      * Legacy default (`VLLM_MOET_B300_VMM_COMPRESS` unset / `0`) stays 100% untouched.
  - Opt-in streaming-write RFO bypass (`VLLM_MOET_B300_STREAMING_WRITE_WINDOW_MB`, default `0`):
      * Legal range `4..20 MiB` on `sm_103a`, configured with `hitProp = CU_ACCESS_PROPERTY_PERSISTING`
        and `missProp = CU_ACCESS_PROPERTY_STREAMING` (1). Large streaming `STG` writes outside the
        small anchor window inherit `missProp = STREAMING` and bypass L2 write-allocate
        Read-For-Ownership (RFO), accelerating global stores while staying strictly below the
        `48 MiB` safe cap and `63.25 MiB` half-L2 cliff. Fails closed outside `4..20 MiB` or when
        combined persisting reservations exceed the safe budget.
  - Dynamic per-device dual-die probing (`probe_smid_to_die_map()`):
      * B300 (`sm_103a`) is a dual-die package connected over NV-HBI (`~+75` cycle cross-die hop).
        Because per-card binning/floorsweep shifts `%smid -> die` assignments across parts, never
        hardcode static `% 16` or `< 74` splits; probe SM-to-SM acquire/release latency dynamically
        once per device and cache the resulting `SmidDieMap`.
  - sm_120 (RTX PRO 6000 Blackwell Server, stock 610.43.02):
      * LIVE VERIFIED: 64 MiB KDA state pool under 128 MiB MoE FC1 weight streaming drops
        51.20 -> 18.43 us (-64.0%, 2.78x). Opt-in via VLLM_MOET_K3_L2_PERSIST_MB=<int>.
"""
from __future__ import annotations

import contextlib
import ctypes
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import tempfile
from typing import Iterator, Mapping, Sequence
import warnings

try:
    import torch
except ImportError:  # Allow policy/driver-API use in torch-free environments
    torch = None  # type: ignore[assignment]

CU_LIMIT_PERSISTING_L2_CACHE_SIZE = 0x06
CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW = 1
CU_ACCESS_PROPERTY_NORMAL = 0
CU_ACCESS_PROPERTY_STREAMING = 1
CU_ACCESS_PROPERTY_PERSISTING = 2
CU_STREAM_CAPTURE_STATUS_NONE = 0
CU_STREAM_CAPTURE_STATUS_ACTIVE = 1
_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75
_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76

# Verified NVIDIA B300 SXM6 AC (sm_103a) hardware constants (OPT Q5 / Q7 / Q9 / Q12).
B300_COMPUTE_CAPABILITY: tuple[int, int] = (10, 3)
B300_SM_COUNT: int = 148
B300_L2_CACHE_BYTES: int = 132_644_864          # 126.5 MiB (16 ways x 7.90625 MiB/way)
B300_L2_NUM_WAYS: int = 16
B300_L2_WAY_BYTES: int = B300_L2_CACHE_BYTES // B300_L2_NUM_WAYS  # 8,290,304 B (7.90625 MiB/way)
B300_L2_HALF_BYTES: int = B300_L2_CACHE_BYTES // 2                # 66,322,432 B (63.25 MiB = 8/16 ways)
B300_MAX_PERSISTING_L2_BYTES: int = 82_903_040  # 79.0625 MiB (10/16 ways)
B300_MAX_WINDOW_BYTES: int = 134_217_728        # 128 MiB
B300_DEFAULT_PERSIST_MB: int = 64               # OPT Q5 frozen selection (64 MiB)
Q12_B300_SAFE_L2_PERSIST_MB: int = 48           # OPT Q12 co-resident cap (<= 7/16 ways, < 63.25 MiB cliff)
B300_STREAMING_WRITE_WINDOW_MIN_MB: int = 4     # Opt-in STG RFO-bypass minimum window (MiB)
B300_STREAMING_WRITE_WINDOW_MAX_MB: int = 20    # Opt-in STG RFO-bypass maximum window (MiB)

ENV_B300_VMM_COMPRESS: str = "VLLM_MOET_B300_VMM_COMPRESS"
ENV_B300_Q12_L2_PERSIST_MB: str = "VLLM_MOET_B300_Q12_L2_PERSIST_MB"
ENV_B300_STREAMING_WRITE_WINDOW_MB: str = "VLLM_MOET_B300_STREAMING_WRITE_WINDOW_MB"

_CU: ctypes.CDLL | None = None
_LIMITS: dict[int, int] = {}
_SMID_PROBE_LIB_CACHE: dict[str, ctypes.CDLL] = {}
_SMID_DIE_MAP_CACHE: dict[tuple[int, int], "SmidDieMap"] = {}


@dataclass(frozen=True)
class B300L2HardwareProfile:
    """Verified B300 (sm_103a) L2 cache and persisting partition geometry."""

    compute_capability: tuple[int, int] = B300_COMPUTE_CAPABILITY
    sm_count: int = B300_SM_COUNT
    l2_cache_bytes: int = B300_L2_CACHE_BYTES
    max_persisting_l2_bytes: int = B300_MAX_PERSISTING_L2_BYTES
    max_window_bytes: int = B300_MAX_WINDOW_BYTES
    default_persist_mb: int = B300_DEFAULT_PERSIST_MB
    cctl_pf2_allowed: bool = False
    q12_safe_persist_mb: int = Q12_B300_SAFE_L2_PERSIST_MB
    l2_num_ways: int = B300_L2_NUM_WAYS
    l2_way_bytes: int = B300_L2_WAY_BYTES
    l2_half_bytes: int = B300_L2_HALF_BYTES
    streaming_write_window_min_mb: int = B300_STREAMING_WRITE_WINDOW_MIN_MB
    streaming_write_window_max_mb: int = B300_STREAMING_WRITE_WINDOW_MAX_MB

    @property
    def l2_cache_mib(self) -> float:
        return self.l2_cache_bytes / float(1 << 20)

    @property
    def l2_way_mib(self) -> float:
        return self.l2_way_bytes / float(1 << 20)

    @property
    def l2_half_mib(self) -> float:
        return self.l2_half_bytes / float(1 << 20)

    @property
    def max_persisting_l2_mib(self) -> float:
        return self.max_persisting_l2_bytes / float(1 << 20)

    @property
    def max_window_mib(self) -> float:
        return self.max_window_bytes / float(1 << 20)


B300_SM103A_HW_PROFILE = B300L2HardwareProfile()


@dataclass(frozen=True)
class StreamingWriteWindowDecision:
    """Fail-closed resolution for opt-in B300 streaming-write RFO bypass (`missProp=STREAMING`)."""

    enabled: bool
    window_mb: int
    hit_prop: int
    miss_prop: int
    safe_budget_mb: int
    reason: str


@dataclass(frozen=True)
class SmidDieMap:
    """Dynamically probed per-device `%smid -> die` mapping (never hardcoded across binned cards)."""

    device: int
    sm_count: int
    anchor_smid: int
    smid_to_die: dict[int, int]
    die0_smids: tuple[int, ...]
    die1_smids: tuple[int, ...]
    threshold_cycles: float
    gap_cycles: float
    intra_die_median_cycles: float
    cross_die_median_cycles: float
    dual_die_detected: bool
    latencies_cycles: dict[int, float]


@dataclass(frozen=True)
class K3B300MemoryPolicy:
    """Resolved Kimi K3 / K3.1 memory-hierarchy policy for a (M, K, N) GEMM + KDA step."""

    m: int
    k: int
    n: int | None
    compute_capability: tuple[int, int] | None
    l2_persist_mb: int
    use_ldg_ef: bool
    use_cctl_pf2: bool
    pf2_distance_lines: int
    require_capture_baked: bool
    reason: str
    q12_co_resident: bool = False


class _CuAccessPolicyWindow(ctypes.Structure):
    _fields_ = [
        ("base_ptr", ctypes.c_void_p),
        ("num_bytes", ctypes.c_size_t),
        ("hitRatio", ctypes.c_float),
        ("hitProp", ctypes.c_int),
        ("missProp", ctypes.c_int),
    ]


class _CuStreamAttrValue(ctypes.Union):
    _fields_ = [
        ("accessPolicyWindow", _CuAccessPolicyWindow),
        ("_pad", ctypes.c_byte * 64),
    ]


def _driver() -> ctypes.CDLL:
    global _CU
    if _CU is None:
        _CU = ctypes.CDLL("libcuda.so.1")
        _CU.cuInit(0)
    return _CU


def _chk(rc: int, what: str) -> None:
    if rc != 0:
        raise RuntimeError(f"l2_persist_k3: {what} failed (CUresult={rc})")


def _resolve_device_index(device: int | None = None) -> int:
    if device is not None:
        return int(device)
    if torch is not None and torch.cuda.is_available():
        return int(torch.cuda.current_device())
    return 0


def _detect_compute_capability(
    device: int | None = None,
    compute_capability: tuple[int, int] | None = None,
) -> tuple[int, int] | None:
    if compute_capability is not None:
        return (int(compute_capability[0]), int(compute_capability[1]))
    try:
        if torch is not None:
            if not torch.cuda.is_available():
                return None
            dev = torch.cuda.current_device() if device is None else int(device)
            cc = torch.cuda.get_device_capability(dev)
            return (int(cc[0]), int(cc[1]))
        if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
            return None
        cu = _driver()
        dev = 0 if device is None else int(device)
        maj = ctypes.c_int(0)
        min_v = ctypes.c_int(0)
        rc1 = cu.cuDeviceGetAttribute(
            ctypes.byref(maj),
            ctypes.c_int(_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR),
            ctypes.c_int(dev),
        )
        rc2 = cu.cuDeviceGetAttribute(
            ctypes.byref(min_v),
            ctypes.c_int(_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR),
            ctypes.c_int(dev),
        )
        if rc1 == 0 and rc2 == 0:
            return (int(maj.value), int(min_v.value))
        return None
    except Exception:
        return None


def is_sm103a(
    device: int | None = None,
    *,
    compute_capability: tuple[int, int] | None = None,
) -> bool:
    """Return True iff the target device is B300 (sm_103a / compute capability 10.3)."""
    return _detect_compute_capability(device, compute_capability) == B300_COMPUTE_CAPABILITY


def is_q12_vmm_compress_enabled() -> bool:
    """Return True iff OPT Q12 B300 VMM compression is enabled via VLLM_MOET_B300_VMM_COMPRESS=1."""
    val = os.environ.get(ENV_B300_VMM_COMPRESS, "0").strip().lower()
    return val in ("1", "true", "yes", "on")


def is_q12_co_resident(q12_co_resident: bool | None = None) -> bool:
    """Resolve whether persisting L2 is co-resident with Q12 VMM compressed MoE arenas.

    - Explicit `q12_co_resident=True` forces Q12 co-residency capping (`<= 48 MiB` on sm_103a).
    - Explicit `q12_co_resident=False` disables Q12 co-residency capping even if the env var is set.
    - Default `q12_co_resident=None` automatically tracks `VLLM_MOET_B300_VMM_COMPRESS=1`.
    """
    if q12_co_resident is not None:
        return bool(q12_co_resident)
    return is_q12_vmm_compress_enabled()


def apply_q12_co_residency_cap(
    limit_mb: int,
    *,
    device: int | None = None,
    compute_capability: tuple[int, int] | None = None,
    q12_co_resident: bool | None = None,
    warn_on_clamp: bool = True,
) -> int:
    """Clamp persisting L2 budget to `<= Q12_B300_SAFE_L2_PERSIST_MB` (48 MiB) when Q12-active on B300.

    Physical mechanism on B300 (`sm_103a`, `126.5 MiB` L2 = `16` ways x `7.90625 MiB/way`):
    `8/16` ways = `63.25 MiB` is the half-L2 write-partition cliff. Reserving `>= 64 MiB` locks
    `>= 9/16` ways (`> 50%` L2) into the persisting partition alongside Q12 compressed zero-padded
    MoE scratch writes (`448 MiB/layer`), starving streaming write ways (`-38%..-49%` streaming
    write collapse; `+40.9%` MoE scratch write latency; `+8.83%` 12-layer prefill regression).
    Capping to `48 MiB` (`<= 7/16` ways, strictly `< 63.25 MiB`) avoids the write cliff (`+0.0%`)
    while preserving the full `-25.0%` KDA re-read gain. Non-sm_103a devices and legacy default
    (`VLLM_MOET_B300_VMM_COMPRESS` unset / `0` and `q12_co_resident` not True) pass through
    untouched.
    """
    mb = max(0, int(limit_mb))
    if mb <= 0:
        return 0
    if not is_q12_co_resident(q12_co_resident):
        return mb
    if not is_sm103a(device, compute_capability=compute_capability):
        return mb

    cap_mb = Q12_B300_SAFE_L2_PERSIST_MB
    raw_q12 = os.environ.get(ENV_B300_Q12_L2_PERSIST_MB)
    if raw_q12 is not None and raw_q12.strip() != "":
        try:
            cap_mb = max(0, int(raw_q12.strip()))
        except ValueError:
            cap_mb = 0

    if mb > cap_mb:
        if warn_on_clamp:
            warnings.warn(
                f"l2_persist_k3: capping persisting L2 from {mb} MiB to {cap_mb} MiB for "
                "Q12 VMM compression co-residency on B300 (sm_103a, 126.5 MiB L2): "
                "64 MiB (>50% L2) triggers a +40.9% MoE scratch write-partition cliff "
                "(+8.83% 12-layer prefill regression), whereas 48 MiB eliminates the cliff "
                "while preserving the full -25.0% KDA re-read speedup.",
                UserWarning,
                stacklevel=3,
            )
        return cap_mb
    return mb


def configured_persist_mb(
    device: int | None = None,
    *,
    compute_capability: tuple[int, int] | None = None,
    q12_co_resident: bool | None = None,
) -> int:
    """Configured persisting L2 budget in MiB from VLLM_MOET_K3_L2_PERSIST_MB.

    - If VLLM_MOET_K3_L2_PERSIST_MB is explicitly set, starts from max(0, int(val))
      ("0" explicitly disables persisting L2 on every architecture).
    - If unset, defaults to 64 MiB on sm_103a B300 (OPT Q5 frozen optimum: -27.74%
      capture-baked KDA re-read vs 126.5 MiB L2 / 79.06 MiB persisting cap) and 0 (off)
      on other architectures.
    - When `VLLM_MOET_B300_VMM_COMPRESS=1` or explicit `q12_co_resident=True` on sm_103a,
      automatically caps persisting L2 to `<= Q12_B300_SAFE_L2_PERSIST_MB` (48 MiB) unless
      tuned via `VLLM_MOET_B300_Q12_L2_PERSIST_MB` (explicit "0" still stays 0).
    """
    raw = os.environ.get("VLLM_MOET_K3_L2_PERSIST_MB")
    if raw is not None and raw.strip() != "":
        try:
            base_mb = max(0, int(raw.strip()))
        except ValueError:
            base_mb = 0
    elif is_sm103a(device, compute_capability=compute_capability):
        base_mb = B300_DEFAULT_PERSIST_MB
    else:
        base_mb = 0

    return apply_q12_co_residency_cap(
        base_mb,
        device=device,
        compute_capability=compute_capability,
        q12_co_resident=q12_co_resident,
        warn_on_clamp=False,
    )


def allow_cctl_pf2(
    compute_capability: tuple[int, int] | None = None,
    *,
    device: int | None = None,
    requested: bool = False,
    raise_on_sm103a: bool = False,
) -> bool:
    """Guardrail for CCTL.E.PF2 (`prefetch.global.L2`).

    OPT Q5 proved CCTL.E.PF2 is strictly negative on B300 (sm_103a) HBM3e:
      - +2 lines (0x100): -4.656% .. -0.563% on 256 MiB, -0.194% .. -0.116% on 512 MiB
      - +4 lines (0x200): -3.649% .. -1.904% on 256 MiB, -0.310% .. -0.232% on 512 MiB
    Therefore CCTL.E.PF2 is ALWAYS disabled on sm_103a, even if requested via argument or
    VLLM_MOET_K3_PF2=1.
    """
    cc = _detect_compute_capability(device, compute_capability)
    env_req = os.environ.get("VLLM_MOET_K3_PF2", "").strip().lower() in ("1", "true", "on", "yes")
    want_pf2 = bool(requested or env_req)
    if cc == B300_COMPUTE_CAPABILITY:
        if want_pf2:
            msg = (
                "l2_persist_k3: CCTL.E.PF2 (prefetch.global.L2) is strictly DISABLED on "
                "sm_103a (B300 HBM3e): OPT Q5 measured -4.66% (+2 lines) and -3.65% (+4 lines) "
                "regression."
            )
            if raise_on_sm103a:
                raise ValueError(msg)
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
        return False
    return want_pf2


def select_ldg_ef(
    m: int,
    k: int,
    n: int | None = None,
    *,
    compute_capability: tuple[int, int] | None = B300_COMPUTE_CAPABILITY,
    device: int | None = None,
    env_override: str | None = None,
) -> bool:
    """OPT Q7 per-shape LDG.E.EF.128 (`ld.global.cs.v4.u32`) routing selector for Kimi K3.1.

    Silicon-verified B300 (sm_103a) Q7 decision table (with 64 MiB resident KDA state):
      - M == 1 (all K > 0; verified on K=3584 N=3072/3584 and K=7168 N=4096):
          EF ON  -> KDA re-read -42.9..-43.1%, combined wall -5.88..-6.98%.
      - K == 7168 and M == 4 (verified on N=4096):
          EF ON  -> combined wall -9.06..-9.09%, solo weight BW +14.4..+15.6%.
      - K == 3584 and M == 4 (verified on N=3072/3584):
          EF OFF -> normal LDG.E.128 (EF regresses solo BW -2.66..-4.68%, 0.00% combined).
      - All other / unverified shapes:
          EF OFF -> conservative normal LDG.E.128 (Q7 rejects blanket global EF).

    Override via VLLM_MOET_K3_LDG_EF_POLICY=auto|0|1 (or `env_override`).
    """
    if m <= 0 or k <= 0:
        raise ValueError(f"l2_persist_k3: m and k must be positive, got m={m}, k={k}")
    if n is not None and n <= 0:
        raise ValueError(f"l2_persist_k3: n must be positive when provided, got n={n}")

    raw = (
        os.environ.get("VLLM_MOET_K3_LDG_EF_POLICY", "auto")
        if env_override is None
        else env_override
    )
    mode = raw.strip().lower()
    if mode in ("1", "on", "true", "ef"):
        return True
    if mode in ("0", "off", "false", "normal"):
        return False
    if mode not in ("", "auto"):
        raise ValueError(
            f"l2_persist_k3: invalid VLLM_MOET_K3_LDG_EF_POLICY={raw!r}; "
            "expected 'auto', '0'/'off', or '1'/'on'"
        )

    cc = _detect_compute_capability(device, compute_capability)
    if cc != B300_COMPUTE_CAPABILITY:
        return False

    # Q7 proven B300 per-shape routing:
    if m == 1:
        return True
    if m == 4 and k == 7168:
        return True
    if m == 4 and k == 3584:
        return False
    return False


def select_k3_b300_memory_policy(
    m: int,
    k: int,
    n: int | None = None,
    *,
    compute_capability: tuple[int, int] | None = None,
    device: int | None = None,
    persist_mb: int | None = None,
    ef_override: str | None = None,
    request_pf2: bool = False,
    raise_on_sm103a_pf2: bool = False,
    q12_co_resident: bool | None = None,
) -> K3B300MemoryPolicy:
    """Resolve the complete Q5 + Q7 + Q12 memory policy for a Kimi K3.1 shape on sm_103a / sm_120."""
    cc = _detect_compute_capability(device, compute_capability)
    if cc is None and compute_capability is None:
        cc = B300_COMPUTE_CAPABILITY

    co_res = is_q12_co_resident(q12_co_resident)
    if persist_mb is None:
        mb = configured_persist_mb(
            device=device,
            compute_capability=cc,
            q12_co_resident=co_res,
        )
    else:
        mb = apply_q12_co_residency_cap(
            persist_mb,
            device=device,
            compute_capability=cc,
            q12_co_resident=co_res,
            warn_on_clamp=True,
        )
    use_ef = select_ldg_ef(m, k, n, compute_capability=cc, device=device, env_override=ef_override)
    use_pf2 = allow_cctl_pf2(
        compute_capability=cc,
        device=device,
        requested=request_pf2,
        raise_on_sm103a=raise_on_sm103a_pf2,
    )
    q12_active_b300 = bool(co_res and cc == B300_COMPUTE_CAPABILITY)

    if cc == B300_COMPUTE_CAPABILITY:
        if m == 1:
            ef_reason = "Q7 M=1 all-K EF ON (-5.9..-7.0% wall, -43% KDA)"
        elif m == 4 and k == 7168:
            ef_reason = "Q7 K=7168 M=4 EF ON (-9.09% wall, +15.6% solo BW)"
        elif m == 4 and k == 3584:
            ef_reason = "Q7 K=3584 M=4 EF OFF (normal LDG.E.128; avoids -3.8..-4.7% solo BW tax)"
        else:
            ef_reason = f"Q7 unverified shape (M={m}, K={k}) conservative EF OFF"
        q12_tag = (
            f", Q12-co-resident cap<={Q12_B300_SAFE_L2_PERSIST_MB}MiB"
            if q12_active_b300
            else ""
        )
        reason = (
            f"sm_103a B300: persist={mb}MiB (capture-baked, cap=79.06MiB/126.5MiB L2{q12_tag}), "
            f"{ef_reason}, CCTL.E.PF2=OFF"
        )
    else:
        reason = f"cc={cc}: persist={mb}MiB, EF={use_ef}, PF2={use_pf2}"

    return K3B300MemoryPolicy(
        m=int(m),
        k=int(k),
        n=int(n) if n is not None else None,
        compute_capability=cc,
        l2_persist_mb=mb,
        use_ldg_ef=use_ef,
        use_cctl_pf2=use_pf2,
        pf2_distance_lines=2 if use_pf2 else 0,
        require_capture_baked=mb > 0,
        reason=reason,
        q12_co_resident=q12_active_b300,
    )


def _stream_handle(stream: torch.cuda.Stream | int | None) -> int:
    if stream is None:
        if torch is not None and torch.cuda.is_available():
            return int(torch.cuda.current_stream().cuda_stream)
        return 0
    if hasattr(stream, "cuda_stream"):
        return int(stream.cuda_stream)
    return int(stream)


def is_stream_capturing(stream: torch.cuda.Stream | int | None = None) -> bool:
    """Return True if `stream` (or current CUDA stream) is actively capturing a CUDA Graph."""
    if stream is None:
        if torch is None or not torch.cuda.is_available():
            return False
        return bool(torch.cuda.is_current_stream_capturing())
    status = ctypes.c_int(CU_STREAM_CAPTURE_STATUS_NONE)
    rc = _driver().cuStreamIsCapturing(
        ctypes.c_void_p(_stream_handle(stream)),
        ctypes.byref(status),
    )
    if rc != 0:
        if torch is not None and torch.cuda.is_available():
            return bool(torch.cuda.is_current_stream_capturing())
        return False
    return int(status.value) == CU_STREAM_CAPTURE_STATUS_ACTIVE


def query_device_l2(device: int | None = None) -> dict[str, int]:
    """Query L2 cache total, max persisting L2, and max access-policy window bytes."""
    cu = _driver()
    dev = _resolve_device_index(device)
    out: dict[str, int] = {}
    for k, aid in (
        ("l2_cache_bytes", 38),
        ("max_persisting_l2_bytes", 108),
        ("max_window_bytes", 109),
    ):
        v = ctypes.c_int(0)
        rc = cu.cuDeviceGetAttribute(ctypes.byref(v), ctypes.c_int(aid), ctypes.c_int(dev))
        out[k] = int(v.value) if rc == 0 else 0
    return out


def reset_persisting_l2_cache() -> None:
    """Reset hardware persisting L2 cache lines on the current CUDA context."""
    _chk(_driver().cuCtxResetPersistingL2Cache(), "cuCtxResetPersistingL2Cache")


def set_persisting_l2_limit(limit_bytes: int, device: int | None = None) -> int:
    """Reserve up to `limit_bytes` (clamped to device hardware max) of persisting L2 cache.

    Must be invoked outside CUDA Graph capture (before `cudaStreamBeginCapture`).
    """
    if torch is not None and torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "l2_persist_k3: set_persisting_l2_limit() cannot be called during CUDA Graph capture; "
            "call prepare_capture_persisting_l2() before entering capture."
        )
    dev = _resolve_device_index(device)
    max_b = query_device_l2(dev)["max_persisting_l2_bytes"]
    target = min(max(0, int(limit_bytes)), max_b) if max_b > 0 else 0
    if _LIMITS.get(dev) == target:
        return target
    if target == 0 and dev not in _LIMITS:
        return 0
    _chk(
        _driver().cuCtxSetLimit(
            ctypes.c_int(CU_LIMIT_PERSISTING_L2_CACHE_SIZE),
            ctypes.c_size_t(target),
        ),
        "cuCtxSetLimit",
    )
    _LIMITS[dev] = target
    return target


def prepare_capture_persisting_l2(
    limit_mb: int | None = None,
    *,
    device: int | None = None,
    reset_lines: bool = True,
    compute_capability: tuple[int, int] | None = None,
    is_capturing: bool | None = None,
    q12_co_resident: bool | None = None,
) -> int:
    """Reserve persisting L2 cache limit BEFORE CUDA Graph capture begins.

    OPT Q5 showed that on B300 (L2=126.5 MiB, maxPersist=79.06 MiB), reserving the 64 MiB
    limit before capture and binding the accessPolicyWindow inside capture yields -27.74%
    KDA re-read vs -3.85% for replay-only. When co-resident with OPT Q12 compressed MoE
    arenas (`VLLM_MOET_B300_VMM_COMPRESS=1` or `q12_co_resident=True`), automatically caps
    the reservation at `<= 48 MiB` (`Q12_B300_SAFE_L2_PERSIST_MB`) to avoid B300's half-L2
    prefill scratch write cliff.
    """
    capturing = is_stream_capturing(None) if is_capturing is None else bool(is_capturing)
    if capturing:
        raise RuntimeError(
            "l2_persist_k3: prepare_capture_persisting_l2() MUST be called BEFORE CUDA Graph "
            "capture begins (cuCtxSetLimit / cuCtxResetPersistingL2Cache cannot run inside capture)."
        )
    if limit_mb is None:
        mb = configured_persist_mb(
            device=device,
            compute_capability=compute_capability,
            q12_co_resident=q12_co_resident,
        )
    else:
        mb = apply_q12_co_residency_cap(
            limit_mb,
            device=device,
            compute_capability=compute_capability,
            q12_co_resident=q12_co_resident,
            warn_on_clamp=True,
        )
    if mb <= 0:
        return 0
    dev = _resolve_device_index(device)
    caps = query_device_l2(dev)
    req_bytes = mb << 20
    if caps["max_persisting_l2_bytes"] > 0 and req_bytes > caps["max_persisting_l2_bytes"]:
        warnings.warn(
            f"l2_persist_k3: requested {mb} MiB exceeds device max persisting L2 "
            f"({caps['max_persisting_l2_bytes'] / float(1 << 20):.2f} MiB); clamping. "
            "On B300 (sm_103a), OPT Q5 measured -4.7%..-7.6% regression at 128 MiB vs "
            "optimal 64 MiB.",
            UserWarning,
            stacklevel=2,
        )
    reserved = set_persisting_l2_limit(req_bytes, device=dev)
    if reset_lines and reserved > 0:
        reset_persisting_l2_cache()
    return reserved


def guard_capture_baked_graph(
    *,
    graph_captured_with_persist: bool,
    is_capturing: bool,
    strict: bool = True,
) -> bool:
    """Guard against the OPT Q5 replay-only persisting L2 trap on CUDA Graphs.

    On B300 (sm_103a) at 64 MiB resident KDA:
      - Capture-baked (window set pre-capture or inside capture): -27.26% .. -27.74% KDA re-read
      - Replay-only   (window set only before graph.replay()):    -3.85%  (-2.41% .. +16.14%)
    """
    if is_capturing or graph_captured_with_persist:
        return True
    msg = (
        "l2_persist_k3: replay-only persisting L2 window detected! OPT Q5 proved replay-only "
        "recovers only -3.85% KDA re-read on B300 (vs -27.74% capture-baked). Bake the "
        "accessPolicyWindow inside CUDA Graph capture via k3_capture_baked_l2_persist_window()."
    )
    if strict:
        raise RuntimeError(msg)
    warnings.warn(msg, RuntimeWarning, stacklevel=2)
    return False


def pin_kda_or_kv(
    tensor: torch.Tensor,
    *,
    limit_mb: int | None = None,
    stream: torch.cuda.Stream | None = None,
    hit_ratio: float = 1.0,
    warn_if_exceeds_persist: bool = True,
    q12_co_resident: bool | None = None,
    compute_capability: tuple[int, int] | None = None,
) -> int:
    """Pin a KDA recurrent state cache, MLA KV cache, or shared-expert buffer in persisting L2."""
    if not tensor.is_cuda or tensor.nbytes == 0:
        return 0
    dev = (
        tensor.device.index
        if tensor.device.index is not None
        else _resolve_device_index(None)
    )
    if limit_mb is None:
        mb = configured_persist_mb(
            device=dev,
            compute_capability=compute_capability,
            q12_co_resident=q12_co_resident,
        )
    else:
        mb = apply_q12_co_residency_cap(
            limit_mb,
            device=dev,
            compute_capability=compute_capability,
            q12_co_resident=q12_co_resident,
            warn_on_clamp=warn_if_exceeds_persist,
        )
    if mb <= 0:
        return 0
    caps = query_device_l2(dev)
    if caps["max_persisting_l2_bytes"] <= 0 or caps["max_window_bytes"] <= 0:
        return 0
    req_bytes = mb << 20
    if warn_if_exceeds_persist and req_bytes > caps["max_persisting_l2_bytes"]:
        warnings.warn(
            f"l2_persist_k3: requested {mb} MiB exceeds max persisting L2 "
            f"({caps['max_persisting_l2_bytes'] / float(1 << 20):.2f} MiB); B300 Q5 optimum is 64 MiB.",
            UserWarning,
            stacklevel=2,
        )
    st_h = _stream_handle(stream)
    if not is_stream_capturing(stream):
        set_persisting_l2_limit(req_bytes, device=dev)
    win = min(int(tensor.nbytes), req_bytes, caps["max_window_bytes"])
    val = _CuStreamAttrValue()
    val.accessPolicyWindow.base_ptr = ctypes.c_void_p(int(tensor.data_ptr()))
    val.accessPolicyWindow.num_bytes = ctypes.c_size_t(win)
    val.accessPolicyWindow.hitRatio = ctypes.c_float(max(0.0, min(1.0, float(hit_ratio))))
    val.accessPolicyWindow.hitProp = ctypes.c_int(CU_ACCESS_PROPERTY_PERSISTING)
    val.accessPolicyWindow.missProp = ctypes.c_int(CU_ACCESS_PROPERTY_NORMAL)
    _chk(
        _driver().cuStreamSetAttribute(
            ctypes.c_void_p(st_h),
            ctypes.c_int(CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW),
            ctypes.byref(val),
        ),
        "cuStreamSetAttribute",
    )
    return win


def clear_window(*, stream: torch.cuda.Stream | int | None = None, reset_lines: bool = False) -> None:
    """Clear the access-policy window on `stream` and optionally reset persisting lines."""
    st_h = _stream_handle(stream)
    val = _CuStreamAttrValue()
    val.accessPolicyWindow.num_bytes = 0
    _chk(
        _driver().cuStreamSetAttribute(
            ctypes.c_void_p(st_h),
            ctypes.c_int(CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW),
            ctypes.byref(val),
        ),
        "cuStreamSetAttribute(clear)",
    )
    if reset_lines:
        if is_stream_capturing(stream):
            raise RuntimeError(
                "l2_persist_k3: clear_window(reset_lines=True) cannot call "
                "cuCtxResetPersistingL2Cache while stream is capturing."
            )
        reset_persisting_l2_cache()


@contextlib.contextmanager
def k3_l2_persist_window(
    tensor: torch.Tensor | None,
    *,
    limit_mb: int | None = None,
    stream: torch.cuda.Stream | None = None,
    hit_ratio: float = 1.0,
    clear_on_exit: bool = True,
    q12_co_resident: bool | None = None,
) -> Iterator[int]:
    """Context manager pinning a Kimi K3 KDA/MLA tensor in hardware persisting L2."""
    pinned = (
        pin_kda_or_kv(
            tensor,
            limit_mb=limit_mb,
            stream=stream,
            hit_ratio=hit_ratio,
            q12_co_resident=q12_co_resident,
        )
        if tensor is not None
        else 0
    )
    try:
        yield pinned
    finally:
        if pinned > 0 and clear_on_exit:
            clear_window(stream=stream, reset_lines=False)


@contextlib.contextmanager
def k3_capture_baked_l2_persist_window(
    tensor: torch.Tensor | None,
    *,
    limit_mb: int | None = None,
    stream: torch.cuda.Stream | None = None,
    hit_ratio: float = 1.0,
    clear_on_exit: bool = True,
    require_capturing: bool = False,
    warn_on_non_capturing: bool = True,
    is_capturing: bool | None = None,
    q12_co_resident: bool | None = None,
) -> Iterator[int]:
    """Capture-baked CUDA Graph persisting L2 context manager with replay-only guardrail.

    Call `prepare_capture_persisting_l2()` BEFORE `torch.cuda.graph(...)` /
    `cudaStreamBeginCapture`, then enter this context INSIDE capture before the first
    captured KDA warmup/work kernel node so the persisting window is baked into
    the graph executable (OPT Q5: -27.74% vs -3.85% replay-only; automatically capped
    at <= 48 MiB when Q12 VMM compression is co-resident on sm_103a).

    If entered outside CUDA Graph capture:
      - `require_capturing=True`: raises RuntimeError (blocks accidental replay-only use).
      - `require_capturing=False` & `warn_on_non_capturing=True`: emits RuntimeWarning
        warning against the replay-only trap while still pinning for eager execution.
    """
    capturing = is_stream_capturing(stream) if is_capturing is None else bool(is_capturing)
    if not capturing:
        msg = (
            "l2_persist_k3: k3_capture_baked_l2_persist_window() entered outside CUDA Graph "
            "capture. On B300 (sm_103a), replay-only persisting windows recover only -3.85% "
            "KDA re-read vs -27.74% when capture-baked inside capture (OPT Q5)."
        )
        if require_capturing:
            raise RuntimeError(msg)
        if warn_on_non_capturing:
            warnings.warn(msg, RuntimeWarning, stacklevel=2)

    pinned = (
        pin_kda_or_kv(
            tensor,
            limit_mb=limit_mb,
            stream=stream,
            hit_ratio=hit_ratio,
            q12_co_resident=q12_co_resident,
        )
        if tensor is not None
        else 0
    )
    try:
        yield pinned
    finally:
        if pinned > 0 and clear_on_exit:
            clear_window(stream=stream, reset_lines=False)


# ---------------------------------------------------------------------------
# Opt-in B300 Streaming-Write RFO Bypass (`missProp = CU_ACCESS_PROPERTY_STREAMING`)
# ---------------------------------------------------------------------------


def resolve_streaming_write_rfo_bypass(
    window_mb: int | None = None,
    *,
    device: int | None = None,
    compute_capability: tuple[int, int] | None = None,
    active_persist_mb: int = 0,
    safe_budget_mb: int = Q12_B300_SAFE_L2_PERSIST_MB,
    env: Mapping[str, str] | None = None,
    warn_on_reject: bool = False,
) -> StreamingWriteWindowDecision:
    """Fail-closed policy check for B300 streaming-write RFO bypass (`missProp=STREAMING`).

    Default OFF (`VLLM_MOET_B300_STREAMING_WRITE_WINDOW_MB` unset or `"0"`).
    Legal window size on B300 (`sm_103a`) is `4..20 MiB`. When active, accesses outside the small
    anchor window inherit `missProp = CU_ACCESS_PROPERTY_STREAMING`, bypassing L2 write-allocate
    Read-For-Ownership (RFO) on large streaming `STG` buffers while remaining strictly below the
    `48 MiB` safe cap (`<= 7/16` ways) and `63.25 MiB` (`8/16` ways) half-L2 cliff.
    """
    effective_safe_cap = min(max(0, int(safe_budget_mb)), int(B300_L2_HALF_BYTES >> 20))
    if window_mb is None:
        e = os.environ if env is None else env
        raw = e.get(ENV_B300_STREAMING_WRITE_WINDOW_MB, "").strip()
        if raw == "" or raw == "0":
            return StreamingWriteWindowDecision(
                enabled=False,
                window_mb=0,
                hit_prop=CU_ACCESS_PROPERTY_NORMAL,
                miss_prop=CU_ACCESS_PROPERTY_NORMAL,
                safe_budget_mb=effective_safe_cap,
                reason="disabled_by_default",
            )
        try:
            mb = int(raw)
        except ValueError:
            reason = f"invalid_env_value({raw!r})"
            if warn_on_reject:
                warnings.warn(
                    f"l2_persist_k3: streaming-write RFO bypass disabled: {reason}",
                    UserWarning,
                    stacklevel=2,
                )
            return StreamingWriteWindowDecision(
                enabled=False,
                window_mb=0,
                hit_prop=CU_ACCESS_PROPERTY_NORMAL,
                miss_prop=CU_ACCESS_PROPERTY_NORMAL,
                safe_budget_mb=effective_safe_cap,
                reason=reason,
            )
    else:
        mb = int(window_mb)
        if mb == 0:
            return StreamingWriteWindowDecision(
                enabled=False,
                window_mb=0,
                hit_prop=CU_ACCESS_PROPERTY_NORMAL,
                miss_prop=CU_ACCESS_PROPERTY_NORMAL,
                safe_budget_mb=effective_safe_cap,
                reason="explicitly_disabled",
            )

    cc = _detect_compute_capability(device, compute_capability)
    if cc != B300_COMPUTE_CAPABILITY:
        reason = f"unsupported_arch(cc={cc}, requires sm_103a)"
        if warn_on_reject:
            warnings.warn(
                f"l2_persist_k3: streaming-write RFO bypass disabled: {reason}",
                UserWarning,
                stacklevel=2,
            )
        return StreamingWriteWindowDecision(
            enabled=False,
            window_mb=0,
            hit_prop=CU_ACCESS_PROPERTY_NORMAL,
            miss_prop=CU_ACCESS_PROPERTY_NORMAL,
            safe_budget_mb=effective_safe_cap,
            reason=reason,
        )

    if mb < B300_STREAMING_WRITE_WINDOW_MIN_MB or mb > B300_STREAMING_WRITE_WINDOW_MAX_MB:
        reason = (
            f"window_mb_out_of_range({mb} MiB; legal range "
            f"{B300_STREAMING_WRITE_WINDOW_MIN_MB}..{B300_STREAMING_WRITE_WINDOW_MAX_MB} MiB)"
        )
        if warn_on_reject:
            warnings.warn(
                f"l2_persist_k3: streaming-write RFO bypass disabled: {reason}",
                UserWarning,
                stacklevel=2,
            )
        return StreamingWriteWindowDecision(
            enabled=False,
            window_mb=0,
            hit_prop=CU_ACCESS_PROPERTY_NORMAL,
            miss_prop=CU_ACCESS_PROPERTY_NORMAL,
            safe_budget_mb=effective_safe_cap,
            reason=reason,
        )

    act_mb = int(active_persist_mb)
    if act_mb < 0:
        reason = f"invalid_active_persist_mb({act_mb})"
        if warn_on_reject:
            warnings.warn(
                f"l2_persist_k3: streaming-write RFO bypass disabled: {reason}",
                UserWarning,
                stacklevel=2,
            )
        return StreamingWriteWindowDecision(
            enabled=False,
            window_mb=0,
            hit_prop=CU_ACCESS_PROPERTY_NORMAL,
            miss_prop=CU_ACCESS_PROPERTY_NORMAL,
            safe_budget_mb=effective_safe_cap,
            reason=reason,
        )

    total_mb = act_mb + mb
    if total_mb > effective_safe_cap or (total_mb << 20) >= B300_L2_HALF_BYTES:
        reason = (
            f"exceeds_safe_l2_budget(active={act_mb}+window={mb}={total_mb}MiB > "
            f"safe_cap={effective_safe_cap}MiB, half_l2=63.25MiB)"
        )
        if warn_on_reject:
            warnings.warn(
                f"l2_persist_k3: streaming-write RFO bypass disabled: {reason}",
                UserWarning,
                stacklevel=2,
            )
        return StreamingWriteWindowDecision(
            enabled=False,
            window_mb=0,
            hit_prop=CU_ACCESS_PROPERTY_NORMAL,
            miss_prop=CU_ACCESS_PROPERTY_NORMAL,
            safe_budget_mb=effective_safe_cap,
            reason=reason,
        )

    return StreamingWriteWindowDecision(
        enabled=True,
        window_mb=mb,
        hit_prop=CU_ACCESS_PROPERTY_PERSISTING,
        miss_prop=CU_ACCESS_PROPERTY_STREAMING,
        safe_budget_mb=effective_safe_cap,
        reason=(
            f"ok_sm103a_rfo_bypass(window={mb}MiB, total={total_mb}MiB<={effective_safe_cap}MiB, "
            "missProp=CU_ACCESS_PROPERTY_STREAMING)"
        ),
    )


def configured_streaming_write_window_mb(
    *,
    device: int | None = None,
    compute_capability: tuple[int, int] | None = None,
    active_persist_mb: int = 0,
    safe_budget_mb: int = Q12_B300_SAFE_L2_PERSIST_MB,
    env: Mapping[str, str] | None = None,
) -> int:
    """Return validated streaming-write RFO-bypass window in MiB (`0` when disabled or rejected)."""
    return resolve_streaming_write_rfo_bypass(
        window_mb=None,
        device=device,
        compute_capability=compute_capability,
        active_persist_mb=active_persist_mb,
        safe_budget_mb=safe_budget_mb,
        env=env,
        warn_on_reject=False,
    ).window_mb


def apply_streaming_write_rfo_bypass(
    anchor_ptr: int,
    anchor_nbytes: int,
    *,
    window_mb: int | None = None,
    stream: torch.cuda.Stream | int | None = None,
    device: int | None = None,
    compute_capability: tuple[int, int] | None = None,
    active_persist_mb: int = 0,
    safe_budget_mb: int = Q12_B300_SAFE_L2_PERSIST_MB,
    hit_ratio: float = 1.0,
    warn_on_reject: bool = True,
) -> int:
    """Bind a small `4..20 MiB` persisting window with `missProp = CU_ACCESS_PROPERTY_STREAMING`.

    Fails closed (returns `0` with no driver calls) when disabled, outside `4..20 MiB`, on
    non-`sm_103a`, or when total persisting L2 budget would exceed `safe_budget_mb` (`<= 48 MiB`).
    """
    dev = _resolve_device_index(device)
    dec = resolve_streaming_write_rfo_bypass(
        window_mb=window_mb,
        device=dev,
        compute_capability=compute_capability,
        active_persist_mb=active_persist_mb,
        safe_budget_mb=safe_budget_mb,
        warn_on_reject=warn_on_reject,
    )
    if not dec.enabled or anchor_ptr == 0 or int(anchor_nbytes) <= 0:
        return 0

    caps = query_device_l2(dev)
    if caps["max_persisting_l2_bytes"] <= 0 or caps["max_window_bytes"] <= 0:
        return 0

    req_bytes = dec.window_mb << 20
    total_limit_bytes = (int(active_persist_mb) + dec.window_mb) << 20
    if (
        total_limit_bytes > caps["max_persisting_l2_bytes"]
        or req_bytes > caps["max_window_bytes"]
        or total_limit_bytes >= B300_L2_HALF_BYTES
    ):
        if warn_on_reject:
            warnings.warn(
                f"l2_persist_k3: streaming-write RFO bypass rejected by device caps "
                f"(total={total_limit_bytes}, max_persist={caps['max_persisting_l2_bytes']}).",
                UserWarning,
                stacklevel=2,
            )
        return 0

    st_h = _stream_handle(stream)
    if not is_stream_capturing(stream):
        set_persisting_l2_limit(total_limit_bytes, device=dev)

    win = min(int(anchor_nbytes), req_bytes, caps["max_window_bytes"])
    val = _CuStreamAttrValue()
    val.accessPolicyWindow.base_ptr = ctypes.c_void_p(int(anchor_ptr))
    val.accessPolicyWindow.num_bytes = ctypes.c_size_t(win)
    val.accessPolicyWindow.hitRatio = ctypes.c_float(max(0.0, min(1.0, float(hit_ratio))))
    val.accessPolicyWindow.hitProp = ctypes.c_int(dec.hit_prop)
    val.accessPolicyWindow.missProp = ctypes.c_int(dec.miss_prop)
    _chk(
        _driver().cuStreamSetAttribute(
            ctypes.c_void_p(st_h),
            ctypes.c_int(CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW),
            ctypes.byref(val),
        ),
        "cuStreamSetAttribute(streaming_write_rfo_bypass)",
    )
    return win


@contextlib.contextmanager
def k3_streaming_write_rfo_bypass_window(
    anchor_tensor: torch.Tensor | None = None,
    *,
    anchor_ptr: int | None = None,
    anchor_nbytes: int | None = None,
    window_mb: int | None = None,
    stream: torch.cuda.Stream | int | None = None,
    device: int | None = None,
    compute_capability: tuple[int, int] | None = None,
    active_persist_mb: int = 0,
    safe_budget_mb: int = Q12_B300_SAFE_L2_PERSIST_MB,
    hit_ratio: float = 1.0,
    clear_on_exit: bool = True,
) -> Iterator[int]:
    """Context manager enabling opt-in B300 streaming-write RFO bypass on `stream`.

    Accepts either a CUDA `anchor_tensor` (recommended) or raw `(anchor_ptr, anchor_nbytes)` for
    driver-API callers without PyTorch. No-op yielding `0` when disabled or rejected.
    """
    ptr = 0
    nbytes = 0
    dev = device
    if anchor_tensor is not None:
        if anchor_tensor.is_cuda and anchor_tensor.nbytes > 0:
            ptr = int(anchor_tensor.data_ptr())
            nbytes = int(anchor_tensor.nbytes)
            if dev is None and anchor_tensor.device.index is not None:
                dev = int(anchor_tensor.device.index)
    elif anchor_ptr is not None and anchor_nbytes is not None:
        ptr = int(anchor_ptr)
        nbytes = int(anchor_nbytes)

    applied = (
        apply_streaming_write_rfo_bypass(
            ptr,
            nbytes,
            window_mb=window_mb,
            stream=stream,
            device=dev,
            compute_capability=compute_capability,
            active_persist_mb=active_persist_mb,
            safe_budget_mb=safe_budget_mb,
            hit_ratio=hit_ratio,
        )
        if ptr != 0 and nbytes > 0
        else 0
    )
    try:
        yield applied
    finally:
        if applied > 0 and clear_on_exit:
            clear_window(stream=stream, reset_lines=False)


# ---------------------------------------------------------------------------
# Dynamic Per-Device `%smid -> die` Probing (No Hardcoded `%16` / `<74` Maps)
# ---------------------------------------------------------------------------

_SMID_PROBE_CU_SRC = r"""
#include <cuda_runtime.h>
#include <cstdint>

extern "C" {

__global__ void collect_active_smids_kernel(int* out_smids) {
    if (threadIdx.x != 0) return;
    uint32_t smid = 0;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    out_smids[blockIdx.x] = static_cast<int>(smid);
}

__global__ void sm_pingpong_probe_kernel(
    volatile int* flag,
    int smA,
    int smB,
    int iters,
    uint64_t* out_cyc,
    int* out_found
) {
    if (threadIdx.x != 0) return;
    uint32_t smid = 0;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    if (static_cast<int>(smid) != smA && static_cast<int>(smid) != smB) return;

    const uint64_t kMaxSpin = 50000000ULL;
    if (static_cast<int>(smid) == smA) {
        atomicOr(out_found, 1);
        int v = 0;
        uint64_t guard = 0;
        do {
            asm volatile("ld.global.acquire.gpu.b32 %0, [%1];" : "=r"(v) : "l"(flag));
            if (++guard > kMaxSpin) { out_cyc[0] = 0; return; }
        } while (v != 1);

        for (int r = 0; r < 16; ++r) {
            int send = 2 + r * 2;
            asm volatile("st.global.release.gpu.b32 [%0], %1;" :: "l"(flag), "r"(send));
            guard = 0;
            do {
                asm volatile("ld.global.acquire.gpu.b32 %0, [%1];" : "=r"(v) : "l"(flag));
                if (++guard > kMaxSpin) { out_cyc[0] = 0; return; }
            } while (v != send + 1);
        }
        uint64_t t0 = 0, t1 = 0;
        asm volatile("mov.u64 %0, %%clock64;" : "=l"(t0));
        for (int r = 16; r < 16 + iters; ++r) {
            int send = 2 + r * 2;
            asm volatile("st.global.release.gpu.b32 [%0], %1;" :: "l"(flag), "r"(send));
            guard = 0;
            do {
                asm volatile("ld.global.acquire.gpu.b32 %0, [%1];" : "=r"(v) : "l"(flag));
                if (++guard > kMaxSpin) { out_cyc[0] = 0; return; }
            } while (v != send + 1);
        }
        asm volatile("mov.u64 %0, %%clock64;" : "=l"(t1));
        out_cyc[0] = t1 - t0;
    } else if (static_cast<int>(smid) == smB) {
        atomicOr(out_found, 2);
        asm volatile("st.global.release.gpu.b32 [%0], 1;" :: "l"(flag));
        int v = 0;
        for (int r = 0; r < 16 + iters; ++r) {
            int want = 2 + r * 2;
            uint64_t guard = 0;
            do {
                asm volatile("ld.global.acquire.gpu.b32 %0, [%1];" : "=r"(v) : "l"(flag));
                if (++guard > kMaxSpin) return;
            } while (v != want);
            asm volatile("st.global.release.gpu.b32 [%0], %1;" :: "l"(flag), "r"(want + 1));
        }
    }
}

int b300_probe_smid_latencies(
    int device,
    int anchor_smid,
    int iters,
    int max_sms,
    int* out_smids,
    double* out_lats,
    int* out_count
) {
    if (cudaSetDevice(device) != cudaSuccess) return -1;
    cudaDeviceProp dp{};
    if (cudaGetDeviceProperties(&dp, device) != cudaSuccess) return -2;
    const int n_sms = dp.multiProcessorCount;
    if (n_sms <= 0 || n_sms > max_sms) return -3;

    // Force strictly 1 CTA per SM via dynamic SMEM > half sharedMemPerMultiprocessor so
    // every physical SM runs concurrently with zero co-scheduling deadlocks.
    size_t smem_bytes = (dp.sharedMemPerMultiprocessor / 2) + 4096;
    if (smem_bytes > dp.sharedMemPerBlockOptin) {
        smem_bytes = dp.sharedMemPerBlockOptin;
    }
    cudaFuncSetAttribute(
        collect_active_smids_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(smem_bytes)
    );
    cudaFuncSetAttribute(
        sm_pingpong_probe_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(smem_bytes)
    );

    int* d_smids = nullptr;
    int* d_flag = nullptr;
    int* d_found = nullptr;
    uint64_t* d_cyc = nullptr;
    if (cudaMalloc(&d_smids, static_cast<size_t>(n_sms) * sizeof(int)) != cudaSuccess) return -4;
    if (cudaMalloc(&d_flag, 64) != cudaSuccess) { cudaFree(d_smids); return -4; }
    if (cudaMalloc(&d_found, 16) != cudaSuccess) { cudaFree(d_smids); cudaFree(d_flag); return -4; }
    if (cudaMalloc(&d_cyc, 32) != cudaSuccess) { cudaFree(d_smids); cudaFree(d_flag); cudaFree(d_found); return -4; }

    collect_active_smids_kernel<<<n_sms, 32, smem_bytes>>>(d_smids);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        cudaFree(d_smids); cudaFree(d_flag); cudaFree(d_found); cudaFree(d_cyc);
        return -5;
    }
    cudaMemcpy(out_smids, d_smids, static_cast<size_t>(n_sms) * sizeof(int), cudaMemcpyDeviceToHost);

    // Deduplicate and sort observed physical SMIDs.
    int count = 0;
    for (int i = 0; i < n_sms; ++i) {
        int s = out_smids[i];
        bool seen = false;
        for (int j = 0; j < count; ++j) {
            if (out_smids[j] == s) { seen = true; break; }
        }
        if (!seen) out_smids[count++] = s;
    }
    for (int i = 0; i < count; ++i) {
        for (int j = i + 1; j < count; ++j) {
            if (out_smids[j] < out_smids[i]) {
                int tmp = out_smids[i]; out_smids[i] = out_smids[j]; out_smids[j] = tmp;
            }
        }
    }

    int eff_anchor = anchor_smid;
    bool anchor_present = false;
    for (int i = 0; i < count; ++i) {
        if (out_smids[i] == eff_anchor) { anchor_present = true; break; }
    }
    if (!anchor_present && count > 0) eff_anchor = out_smids[0];

    auto measure_pair = [&](int smA, int smB, int n_it) -> double {
        cudaMemset(d_flag, 0, 16);
        cudaMemset(d_found, 0, 16);
        cudaMemset(d_cyc, 0, 16);
        sm_pingpong_probe_kernel<<<n_sms, 32, smem_bytes>>>(d_flag, smA, smB, n_it, d_cyc, d_found);
        if (cudaDeviceSynchronize() != cudaSuccess) return -1.0;
        uint64_t cyc = 0;
        int fnd = 0;
        cudaMemcpy(&cyc, d_cyc, sizeof(uint64_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(&fnd, d_found, sizeof(int), cudaMemcpyDeviceToHost);
        return (fnd == 3 && cyc > 0)
            ? (static_cast<double>(cyc) / (2.0 * static_cast<double>(n_it)))
            : -1.0;
    };

    // Pass 1: sample up to 16 SMs from eff_anchor to locate an SM on d_flag's home L2 die.
    // Anchoring on d_flag's home die turns the cross-die NV-HBI cliff from ~75 cyc into ~660 cyc
    // (~800 cyc intra-die vs ~1460 cyc cross-die) for 100% deterministic bimodal separation.
    int home_anchor = eff_anchor;
    double best_sample_lat = 1e30;
    const int sample_step = (count > 16) ? (count / 16) : 1;
    for (int i = 0; i < count; i += sample_step) {
        int s = out_smids[i];
        if (s == eff_anchor) continue;
        double lat = measure_pair(eff_anchor, s, 64);
        if (lat > 0.0 && lat < best_sample_lat) {
            best_sample_lat = lat;
            home_anchor = s;
        }
    }
    // Check if eff_anchor itself is also fast to home_anchor (same die as d_flag)
    if (home_anchor != eff_anchor) {
        int alt = (count > 2 && out_smids[0] != home_anchor && out_smids[0] != eff_anchor)
            ? out_smids[0]
            : ((count > 1) ? out_smids[count - 1] : home_anchor);
        double lat_ha_ea = measure_pair(home_anchor, eff_anchor, 64);
        double lat_ha_alt = (alt != home_anchor) ? measure_pair(home_anchor, alt, 64) : lat_ha_ea;
        if (lat_ha_ea > 0.0 && lat_ha_ea <= lat_ha_alt && lat_ha_ea < best_sample_lat * 0.85) {
            home_anchor = eff_anchor;
        }
    }

    // Pass 2: measure median-of-3 ping-pong latency from home_anchor to every active SMID.
    for (int i = 0; i < count; ++i) {
        int s = out_smids[i];
        if (s == home_anchor) {
            out_lats[i] = 0.0;
            continue;
        }
        double t0 = measure_pair(home_anchor, s, iters);
        double t1 = measure_pair(home_anchor, s, iters);
        double t2 = measure_pair(home_anchor, s, iters);
        if (t0 > t1) { double tmp = t0; t0 = t1; t1 = tmp; }
        if (t1 > t2) { double tmp = t1; t1 = t2; t2 = tmp; }
        if (t0 > t1) { double tmp = t0; t0 = t1; t1 = tmp; }
        out_lats[i] = t1;
    }

    *out_count = count;
    cudaFree(d_smids);
    cudaFree(d_flag);
    cudaFree(d_found);
    cudaFree(d_cyc);
    return 0;
}

} // extern "C"
"""


def _find_nvcc_for_probe(nvcc_path: str | None = None) -> str:
    if nvcc_path:
        return nvcc_path
    for cand in (shutil.which("nvcc"), "/usr/local/cuda/bin/nvcc"):
        if cand and os.path.isfile(cand):
            return cand
    raise FileNotFoundError("l2_persist_k3: nvcc not found for dynamic smid-to-die probe")


def _build_or_load_smid_probe_lib(
    cc: tuple[int, int],
    *,
    cache_dir: Path | None = None,
    nvcc_path: str | None = None,
) -> ctypes.CDLL:
    arch = "sm_103a" if cc == B300_COMPUTE_CAPABILITY else f"sm_{cc[0]}{cc[1]}"
    digest = hashlib.sha256(f"{arch}:{_SMID_PROBE_CU_SRC}".encode("utf-8")).hexdigest()[:16]
    base_dir = (
        Path(cache_dir)
        if cache_dir is not None
        else Path(
            os.environ.get(
                "VLLM_MOET_K3_CACHE_DIR",
                str(Path.home() / ".cache" / "vllm_moet_b300_smid_probe"),
            )
        )
    )
    base_dir.mkdir(parents=True, exist_ok=True)
    so_path = base_dir / f"libb300_smid_die_probe_{arch}_{digest}.so"
    key = str(so_path)
    if key in _SMID_PROBE_LIB_CACHE and so_path.is_file():
        return _SMID_PROBE_LIB_CACHE[key]

    if not so_path.is_file():
        nvcc = _find_nvcc_for_probe(nvcc_path)
        cu_path = base_dir / f"b300_smid_die_probe_{arch}_{digest}.cu"
        cu_path.write_text(_SMID_PROBE_CU_SRC, encoding="utf-8")
        with tempfile.NamedTemporaryFile(
            dir=str(base_dir), prefix=".tmp_smid_", suffix=".so", delete=False
        ) as tf:
            tmp_so = Path(tf.name)
        compute = arch.replace("sm_", "compute_")
        cmd = [
            nvcc,
            "-gencode",
            f"arch={compute},code={arch}",
            "-O3",
            "-std=c++17",
            "--shared",
            "-Xcompiler",
            "-fPIC",
            str(cu_path),
            "-o",
            str(tmp_so),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            tmp_so.unlink(missing_ok=True)
            raise RuntimeError(f"l2_persist_k3: failed to compile smid-to-die probe:\n{proc.stderr}")
        os.replace(tmp_so, so_path)

    lib = ctypes.CDLL(str(so_path))
    lib.b300_probe_smid_latencies.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.b300_probe_smid_latencies.restype = ctypes.c_int
    _SMID_PROBE_LIB_CACHE[key] = lib
    return lib


def cluster_smid_latencies_to_dies(
    latencies_cycles: Mapping[int, float] | Sequence[float],
    *,
    device: int = 0,
    anchor_smid: int = 0,
    min_gap_cycles: float = 20.0,
) -> SmidDieMap:
    """Partition per-SMID one-way ping-pong latencies into Die 0 vs Die 1 dynamically.

    Uses the largest gap in sorted positive one-way sync latencies rather than any hardcoded
    `% 16` or `< 74` pattern, honoring per-card floorsweeping and binning across dual-die B300
    parts while gracefully reporting `dual_die_detected=False` on single-die GPUs.
    """
    if isinstance(latencies_cycles, Mapping):
        lat_map: dict[int, float] = {int(k): float(v) for k, v in sorted(latencies_cycles.items())}
    else:
        lat_map = {idx: float(v) for idx, v in enumerate(latencies_cycles)}

    if not lat_map:
        raise ValueError("l2_persist_k3: latencies_cycles must be non-empty")

    # Identify the probe anchor (latency == 0.0 if present, else requested anchor_smid or min SMID).
    zero_smids = [s for s, v in lat_map.items() if v == 0.0]
    if zero_smids:
        eff_anchor = zero_smids[0]
    else:
        eff_anchor = int(anchor_smid) if int(anchor_smid) in lat_map else min(lat_map)
    valid_vals = sorted(
        v for smid, v in lat_map.items() if smid != eff_anchor and v > 0.0
    )

    # Exact 1D 2-means (Otsu within-class SSE minimization) over sorted latencies, paired with
    # both the boundary gap and cluster-median separation for noise-resistant dual-die detection.
    best_gap = 0.0
    threshold = 0.0
    if len(valid_vals) >= 2:
        m = len(valid_vals)
        psum = [0.0] * (m + 1)
        psum2 = [0.0] * (m + 1)
        for i, v in enumerate(valid_vals):
            psum[i + 1] = psum[i] + v
            psum2[i + 1] = psum2[i] + v * v
        best_sse = float("inf")
        best_split = m // 2
        for s in range(1, m):
            n0 = float(s)
            n1 = float(m - s)
            mu0 = psum[s] / n0
            mu1 = (psum[m] - psum[s]) / n1
            sse0 = psum2[s] - n0 * mu0 * mu0
            sse1 = (psum2[m] - psum2[s]) - n1 * mu1 * mu1
            if sse0 + sse1 < best_sse:
                best_sse = sse0 + sse1
                best_split = s
        threshold = 0.5 * (valid_vals[best_split - 1] + valid_vals[best_split])
        best_gap = valid_vals[best_split] - valid_vals[best_split - 1]
        low_med = float(statistics.median(valid_vals[:best_split]))
        high_med = float(statistics.median(valid_vals[best_split:]))
        cluster_sep = high_med - low_med
    else:
        cluster_sep = 0.0

    smid_to_die: dict[int, int] = {}
    die0_list: list[int] = []
    die1_list: list[int] = []

    if valid_vals and (best_gap >= float(min_gap_cycles) or cluster_sep >= float(min_gap_cycles) * 2.0):
        for smid in sorted(lat_map):
            if smid == eff_anchor or lat_map[smid] <= threshold:
                smid_to_die[smid] = 0
                die0_list.append(smid)
            else:
                smid_to_die[smid] = 1
                die1_list.append(smid)
        dual_die = bool(die0_list and die1_list)
    else:
        for smid in sorted(lat_map):
            smid_to_die[smid] = 0
            die0_list.append(smid)
        dual_die = False

    d0_lats = [lat_map[s] for s in die0_list if s != eff_anchor and lat_map[s] > 0.0]
    d1_lats = [lat_map[s] for s in die1_list if lat_map[s] > 0.0]
    intra_med = float(statistics.median(d0_lats)) if d0_lats else 0.0
    cross_med = float(statistics.median(d1_lats)) if d1_lats else 0.0

    return SmidDieMap(
        device=int(device),
        sm_count=len(lat_map),
        anchor_smid=eff_anchor,
        smid_to_die=smid_to_die,
        die0_smids=tuple(die0_list),
        die1_smids=tuple(die1_list),
        threshold_cycles=float(threshold),
        gap_cycles=float(best_gap),
        intra_die_median_cycles=intra_med,
        cross_die_median_cycles=cross_med,
        dual_die_detected=dual_die,
        latencies_cycles=lat_map,
    )


def probe_smid_to_die_map(
    device: int | None = None,
    *,
    anchor_smid: int = 0,
    iters: int = 128,
    min_gap_cycles: float = 20.0,
    use_cache: bool = True,
    cache_dir: Path | None = None,
    nvcc_path: str | None = None,
    latencies_override: Mapping[int, float] | Sequence[float] | None = None,
) -> SmidDieMap:
    """Dynamically probe `%smid -> die` topology on `device` (never hardcodes `%16` / `<74`).

    Runs an acquire/release GPU ping-pong micro-probe from `anchor_smid` to every active physical
    SMID on `device` and clusters the resulting one-way cycle latencies by the largest latency
    cliff (NV-HBI adds ~75 cycles across dies on dual-die B300). Results are cached per
    `(device, anchor_smid)` for the lifetime of the process. Pass `latencies_override` to run the
    clustering logic directly on CPU in unit tests.
    """
    dev = _resolve_device_index(device)
    if latencies_override is not None:
        return cluster_smid_latencies_to_dies(
            latencies_override,
            device=dev,
            anchor_smid=anchor_smid,
            min_gap_cycles=min_gap_cycles,
        )

    cache_key = (dev, int(anchor_smid))
    if use_cache and cache_key in _SMID_DIE_MAP_CACHE:
        return _SMID_DIE_MAP_CACHE[cache_key]

    cc = _detect_compute_capability(dev)
    if cc is None:
        raise RuntimeError(
            f"l2_persist_k3: CUDA device {dev} unavailable for probe_smid_to_die_map()"
        )

    lib = _build_or_load_smid_probe_lib(cc, cache_dir=cache_dir, nvcc_path=nvcc_path)
    max_sms = 512
    c_smids = (ctypes.c_int * max_sms)()
    c_lats = (ctypes.c_double * max_sms)()
    c_count = ctypes.c_int(0)
    rc = lib.b300_probe_smid_latencies(
        ctypes.c_int(dev),
        ctypes.c_int(anchor_smid),
        ctypes.c_int(max(16, int(iters))),
        ctypes.c_int(max_sms),
        c_smids,
        c_lats,
        ctypes.byref(c_count),
    )
    if rc != 0 or c_count.value <= 0:
        raise RuntimeError(
            f"l2_persist_k3: b300_probe_smid_latencies failed (rc={rc}, count={c_count.value})"
        )

    lat_map = {int(c_smids[i]): float(c_lats[i]) for i in range(int(c_count.value))}
    result = cluster_smid_latencies_to_dies(
        lat_map,
        device=dev,
        anchor_smid=anchor_smid,
        min_gap_cycles=min_gap_cycles,
    )
    if use_cache:
        _SMID_DIE_MAP_CACHE[cache_key] = result
    return result
