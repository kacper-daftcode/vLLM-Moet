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
      * When `VLLM_MOET_B300_VMM_COMPRESS=1` (or explicit `q12_co_resident=True`) runs
        alongside heavy zero-padded MoE scratch writes (448 MiB/layer) on B300 (126.5 MiB L2),
        reserving 64 MiB (> 50% L2) triggers a +40.9% L2 write-partition cliff (+8.83% 12-layer
        prefill regression). Capping persisting L2 to <= 48 MiB eliminates the write cliff
        (+0.0%) while preserving the full -25.0% KDA re-read speedup on both decode and prefill.
      * Legacy default (`VLLM_MOET_B300_VMM_COMPRESS` unset / `0`) stays 100% untouched.
  - sm_120 (RTX PRO 6000 Blackwell Server, stock 610.43.02):
      * LIVE VERIFIED: 64 MiB KDA state pool under 128 MiB MoE FC1 weight streaming drops
        51.20 -> 18.43 us (-64.0%, 2.78x). Opt-in via VLLM_MOET_K3_L2_PERSIST_MB=<int>.
"""
from __future__ import annotations

import contextlib
import ctypes
from dataclasses import dataclass
import os
from typing import Iterator
import warnings

try:
    import torch
except ImportError:  # Allow policy/driver-API use in torch-free environments
    torch = None  # type: ignore[assignment]

CU_LIMIT_PERSISTING_L2_CACHE_SIZE = 0x06
CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW = 1
CU_ACCESS_PROPERTY_NORMAL = 0
CU_ACCESS_PROPERTY_PERSISTING = 2
CU_STREAM_CAPTURE_STATUS_NONE = 0
CU_STREAM_CAPTURE_STATUS_ACTIVE = 1
_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75
_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76

# Verified NVIDIA B300 SXM6 AC (sm_103a) hardware constants (OPT Q5 / Q7 / Q9 / Q12).
B300_COMPUTE_CAPABILITY: tuple[int, int] = (10, 3)
B300_SM_COUNT: int = 148
B300_L2_CACHE_BYTES: int = 132_644_864          # 126.5 MiB
B300_MAX_PERSISTING_L2_BYTES: int = 82_903_040  # 79.0625 MiB (79.06 MiB)
B300_MAX_WINDOW_BYTES: int = 134_217_728        # 128 MiB
B300_DEFAULT_PERSIST_MB: int = 64               # OPT Q5 frozen selection (64 MiB)
Q12_B300_SAFE_L2_PERSIST_MB: int = 48           # OPT Q12 co-resident cap (<= 48 MiB)

ENV_B300_VMM_COMPRESS: str = "VLLM_MOET_B300_VMM_COMPRESS"
ENV_B300_Q12_L2_PERSIST_MB: str = "VLLM_MOET_B300_Q12_L2_PERSIST_MB"

_CU: ctypes.CDLL | None = None
_LIMITS: dict[int, int] = {}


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

    @property
    def l2_cache_mib(self) -> float:
        return self.l2_cache_bytes / float(1 << 20)

    @property
    def max_persisting_l2_mib(self) -> float:
        return self.max_persisting_l2_bytes / float(1 << 20)

    @property
    def max_window_mib(self) -> float:
        return self.max_window_bytes / float(1 << 20)


B300_SM103A_HW_PROFILE = B300L2HardwareProfile()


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

    On B300 (sm_103a, 126.5 MiB L2), reserving 64 MiB (> 50% L2) alongside Q12 compressed
    zero-padded MoE scratch writes (448 MiB/layer) hits a +40.9% L2 write-partition cliff
    (+8.83% 12-layer prefill regression). Capping to 48 MiB avoids the cliff (+0.0%) while
    preserving the full -25.0% KDA re-read gain. Non-sm_103a devices and legacy default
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
