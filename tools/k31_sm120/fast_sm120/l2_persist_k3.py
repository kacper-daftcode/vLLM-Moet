"""Hardware L2 persisting window and cache-policy utility for Kimi K3 / K3.1 (sm_120 RTX PRO 6000 & sm_103a B300).

Ported and extended from `/opt/vLLM-Moet/tools/k3_b300/l2_persist_k3.py` (commits 6b08d5f & 9e9c337)
for Kimi-K3.1-Pro + DSpark on SM120 (RTX PRO 6000 Blackwell, 188 SMs, 128 MiB L2, 80 MiB max
persisting L2, 128 MiB max access-policy window) while preserving full B300 (sm_103a) parity.

Kimi K3.1-Pro runs 69 KDA layers + 24 Gated Sparse MLA layers + 92 MoE layers (896 experts, top-16)
and 180+ EXL3 linears per decode step. On TP8/DCP8 with RecoverSSM (`max_num_seqs=1`, `window=3`):
  - Active KDA KV cache state across 69 layers (Groups 0..5):
      69 x (786,432 B fp32 recurrent_state + 46,080 B bf16 conv_state) = 57,443,328 B = 54.78 MiB/GPU
  - Active KDA RecoverSSM verify records across 69 layers:
      69 x (18,432 B fp32 correction + 18,432 B bf16 key_gate)         =  2,543,616 B =  2.43 MiB/GPU
  - Combined KDA hot working set = 57.21 MiB/GPU -> fits 100% inside a 64 MiB persisting L2 partition!

Two-layer hardware L2 protection on SM120 BLHNC KV cache:
  1. Context persisting L2 partition (`cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, 64 MiB)`) +
     capture-baked `CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW` baked inside `torch.cuda.graph(...)`
     (OPT Q5 proved capture-baked recovers -27.7%..-64.0% vs -3.85% for replay-only).
  2. Instruction-level PTX `L2::evict_last` (`createpolicy.fractional.L2::evict_last.b64` ->
     `0x14f00000_00000000`) on KDA state loads/stores in `k31_kda_recoverssm_sm120.cu` (covers ALL
     6 scattered KDA BLHNC blocks even across a 5.81 GiB KV cache at 512K context!) paired with
     PTX `L2::evict_first` (`0x12f00000_00000000`) on MoE MXFP4 (`b12x_moe_fused_k31_sm120.cu`)
     and EXL3 trellis (`k31_exl3_linear_sm120.cu`) weight streams.

Environment variable control:
  VLLM_MOET_K3_L2_PERSIST_MB:
    - unset / "0" / "off" / "false" -> disabled on sm_120 (0 MiB); defaults to 64 MiB on sm_103a B300
    - "on" / "true" / "auto" / "yes" -> 64 MiB (default when enabled)
    - "<int>" (e.g. "64")           -> clamped to hardware max persisting L2 (80 MiB on sm_120)
"""
from __future__ import annotations

import contextlib
import ctypes
from dataclasses import dataclass
import os
from typing import Iterator
import warnings

import torch

CU_LIMIT_PERSISTING_L2_CACHE_SIZE = 0x06
CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW = 1
CU_ACCESS_PROPERTY_NORMAL = 0
CU_ACCESS_PROPERTY_STREAMING = 1
CU_ACCESS_PROPERTY_PERSISTING = 2
CU_STREAM_CAPTURE_STATUS_NONE = 0
CU_STREAM_CAPTURE_STATUS_ACTIVE = 1

# Verified NVIDIA B300 SXM6 AC (sm_103a) hardware constants (OPT Q5 / Q7 / Q9).
B300_COMPUTE_CAPABILITY: tuple[int, int] = (10, 3)
B300_SM_COUNT: int = 148
B300_L2_CACHE_BYTES: int = 132_644_864          # 126.5 MiB
B300_MAX_PERSISTING_L2_BYTES: int = 82_903_040  # 79.0625 MiB
B300_MAX_WINDOW_BYTES: int = 134_217_728        # 128 MiB
B300_DEFAULT_PERSIST_MB: int = 64               # OPT Q5 frozen selection (64 MiB)

# Verified NVIDIA RTX PRO 6000 Blackwell (sm_120) hardware constants.
SM120_COMPUTE_CAPABILITY: tuple[int, int] = (12, 0)
SM120_SM_COUNT: int = 188
SM120_L2_CACHE_BYTES: int = 134_217_728         # 128 MiB
SM120_MAX_PERSISTING_L2_BYTES: int = 83_886_080 # 80 MiB
SM120_MAX_WINDOW_BYTES: int = 134_217_728       # 128 MiB
SM120_DEFAULT_PERSIST_MB: int = 64              # Fits 54.78 MiB KDA state + 2.43 MiB records (57.21 MiB)

_CU: ctypes.CDLL | None = None
_LIMITS: dict[int, int] = {}


@dataclass(frozen=True)
class L2HardwareProfile:
    """Verified Blackwell L2 cache and persisting partition geometry."""

    compute_capability: tuple[int, int]
    sm_count: int
    l2_cache_bytes: int
    max_persisting_l2_bytes: int
    max_window_bytes: int
    default_persist_mb: int
    cctl_pf2_allowed: bool

    @property
    def l2_cache_mib(self) -> float:
        return self.l2_cache_bytes / float(1 << 20)

    @property
    def max_persisting_l2_mib(self) -> float:
        return self.max_persisting_l2_bytes / float(1 << 20)

    @property
    def max_window_mib(self) -> float:
        return self.max_window_bytes / float(1 << 20)


# Backward-compatible alias for upstream tests.
B300L2HardwareProfile = L2HardwareProfile

B300_SM103A_HW_PROFILE = L2HardwareProfile(
    compute_capability=B300_COMPUTE_CAPABILITY,
    sm_count=B300_SM_COUNT,
    l2_cache_bytes=B300_L2_CACHE_BYTES,
    max_persisting_l2_bytes=B300_MAX_PERSISTING_L2_BYTES,
    max_window_bytes=B300_MAX_WINDOW_BYTES,
    default_persist_mb=B300_DEFAULT_PERSIST_MB,
    cctl_pf2_allowed=False,
)

SM120_RTXPRO6000_HW_PROFILE = L2HardwareProfile(
    compute_capability=SM120_COMPUTE_CAPABILITY,
    sm_count=SM120_SM_COUNT,
    l2_cache_bytes=SM120_L2_CACHE_BYTES,
    max_persisting_l2_bytes=SM120_MAX_PERSISTING_L2_BYTES,
    max_window_bytes=SM120_MAX_WINDOW_BYTES,
    default_persist_mb=SM120_DEFAULT_PERSIST_MB,
    cctl_pf2_allowed=True,
)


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


def _detect_compute_capability(
    device: int | None = None,
    compute_capability: tuple[int, int] | None = None,
) -> tuple[int, int] | None:
    if compute_capability is not None:
        return (int(compute_capability[0]), int(compute_capability[1]))
    try:
        if not torch.cuda.is_available():
            return None
        dev = torch.cuda.current_device() if device is None else int(device)
        cc = torch.cuda.get_device_capability(dev)
        return (int(cc[0]), int(cc[1]))
    except Exception:
        return None


def is_sm103a(
    device: int | None = None,
    *,
    compute_capability: tuple[int, int] | None = None,
) -> bool:
    """Return True iff the target device is B300 (sm_103a / compute capability 10.3)."""
    return _detect_compute_capability(device, compute_capability) == B300_COMPUTE_CAPABILITY


def is_sm120(
    device: int | None = None,
    *,
    compute_capability: tuple[int, int] | None = None,
) -> bool:
    """Return True iff the target device is Blackwell sm_12x (e.g. RTX PRO 6000 sm_120)."""
    cc = _detect_compute_capability(device, compute_capability)
    return cc is not None and cc[0] == 12


def configured_persist_mb(
    device: int | None = None,
    *,
    compute_capability: tuple[int, int] | None = None,
) -> int:
    """Configured persisting L2 budget in MiB from VLLM_MOET_K3_L2_PERSIST_MB.

    - "0" / "off" / "false" / "no" -> 0 (explicitly disabled on all architectures).
    - "on" / "true" / "yes" / "auto" -> 64 MiB (default when enabled on sm_120 & sm_103a).
    - "<int>" -> max(0, int(val)).
    - Unset -> 64 MiB on sm_103a B300 (OPT Q5 frozen optimum), 0 (opt-in) on sm_120 & others.
    """
    raw = os.environ.get("VLLM_MOET_K3_L2_PERSIST_MB")
    if raw is not None and raw.strip() != "":
        s = raw.strip().lower()
        if s in ("0", "off", "false", "no", "none"):
            return 0
        if s in ("on", "true", "yes", "auto"):
            return SM120_DEFAULT_PERSIST_MB
        try:
            return max(0, int(s))
        except ValueError:
            return 0
    if is_sm103a(device, compute_capability=compute_capability):
        return B300_DEFAULT_PERSIST_MB
    return 0


def allow_cctl_pf2(
    compute_capability: tuple[int, int] | None = None,
    *,
    device: int | None = None,
    requested: bool = False,
    raise_on_sm103a: bool = False,
) -> bool:
    """Guardrail for CCTL.E.PF2 (`prefetch.global.L2`): disabled on sm_103a, allowed on sm_120."""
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
    """Per-shape LDG/LDGSTS L2::evict_first routing selector for Kimi K3.1 on sm_103a & sm_120."""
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
    if cc == B300_COMPUTE_CAPABILITY:
        if m == 1:
            return True
        if m == 4 and k == 7168:
            return True
        if m == 4 and k == 3584:
            return False
        return False
    if cc is not None and cc[0] == 12:
        # On SM120 GDDR7, streaming decode weights (M <= 16) benefit from L2::evict_first
        # across MoE (K=3584/384) and EXL3 (K=3584/7168/1536) to protect 54.78 MiB KDA state.
        return m <= 16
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
) -> K3B300MemoryPolicy:
    """Resolve the complete L2 persist + L2::evict_first + PF2 memory policy for sm_103a / sm_120."""
    cc = _detect_compute_capability(device, compute_capability)
    if cc is None and compute_capability is None:
        cc = B300_COMPUTE_CAPABILITY

    mb = (
        configured_persist_mb(device=device, compute_capability=cc)
        if persist_mb is None
        else max(0, int(persist_mb))
    )
    use_ef = select_ldg_ef(m, k, n, compute_capability=cc, device=device, env_override=ef_override)
    use_pf2 = allow_cctl_pf2(
        compute_capability=cc,
        device=device,
        requested=request_pf2,
        raise_on_sm103a=raise_on_sm103a_pf2,
    )

    if cc == B300_COMPUTE_CAPABILITY:
        if m == 1:
            ef_reason = "Q7 M=1 all-K EF ON (-5.9..-7.0% wall, -43% KDA)"
        elif m == 4 and k == 7168:
            ef_reason = "Q7 K=7168 M=4 EF ON (-9.09% wall, +15.6% solo BW)"
        elif m == 4 and k == 3584:
            ef_reason = "Q7 K=3584 M=4 EF OFF (normal LDG.E.128; avoids -3.8..-4.7% solo BW tax)"
        else:
            ef_reason = f"Q7 unverified shape (M={m}, K={k}) conservative EF OFF"
        reason = (
            f"sm_103a B300: persist={mb}MiB (capture-baked, cap=79.06MiB/126.5MiB L2), "
            f"{ef_reason}, CCTL.E.PF2=OFF"
        )
    elif cc is not None and cc[0] == 12:
        reason = (
            f"sm_120 RTX PRO 6000: persist={mb}MiB (cap=80MiB/128MiB L2, KDA=54.78MiB), "
            f"L2::evict_first={use_ef}, CCTL.E.PF2={use_pf2}"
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
    )


def is_stream_capturing(stream: torch.cuda.Stream | None = None) -> bool:
    """Return True if `stream` (or current CUDA stream) is actively capturing a CUDA Graph."""
    if not torch.cuda.is_available():
        return False
    if stream is None:
        return bool(torch.cuda.is_current_stream_capturing())
    status = ctypes.c_int(CU_STREAM_CAPTURE_STATUS_NONE)
    rc = _driver().cuStreamIsCapturing(
        ctypes.c_void_p(int(stream.cuda_stream)),
        ctypes.byref(status),
    )
    if rc != 0:
        return bool(torch.cuda.is_current_stream_capturing())
    return int(status.value) == CU_STREAM_CAPTURE_STATUS_ACTIVE


def query_device_l2(device: int | None = None) -> dict[str, int]:
    """Query L2 cache total, max persisting L2, and max access-policy window bytes."""
    cu = _driver()
    dev = torch.cuda.current_device() if device is None else int(device)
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
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "l2_persist_k3: set_persisting_l2_limit() cannot be called during CUDA Graph capture; "
            "call prepare_capture_persisting_l2() before entering capture."
        )
    dev = torch.cuda.current_device() if device is None else int(device)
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
) -> int:
    """Reserve persisting L2 cache limit BEFORE CUDA Graph capture begins."""
    capturing = is_stream_capturing(None) if is_capturing is None else bool(is_capturing)
    if capturing:
        raise RuntimeError(
            "l2_persist_k3: prepare_capture_persisting_l2() MUST be called BEFORE CUDA Graph "
            "capture begins (cuCtxSetLimit / cuCtxResetPersistingL2Cache cannot run inside capture)."
        )
    mb = (
        configured_persist_mb(device=device, compute_capability=compute_capability)
        if limit_mb is None
        else max(0, int(limit_mb))
    )
    if mb <= 0:
        return 0
    dev = torch.cuda.current_device() if device is None else int(device)
    caps = query_device_l2(dev)
    req_bytes = mb << 20
    if caps["max_persisting_l2_bytes"] > 0 and req_bytes > caps["max_persisting_l2_bytes"]:
        warnings.warn(
            f"l2_persist_k3: requested {mb} MiB exceeds device max persisting L2 "
            f"({caps['max_persisting_l2_bytes'] / float(1 << 20):.2f} MiB); clamping.",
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
    """Guard against the OPT Q5 replay-only persisting L2 trap on CUDA Graphs."""
    if is_capturing or graph_captured_with_persist:
        return True
    msg = (
        "l2_persist_k3: replay-only persisting L2 window detected! OPT Q5 proved replay-only "
        "recovers only -3.85% KDA re-read (vs -27.74%..-64.0% capture-baked). Bake the "
        "accessPolicyWindow inside CUDA Graph capture via k3_capture_baked_l2_persist_window()."
    )
    if strict:
        raise RuntimeError(msg)
    warnings.warn(msg, RuntimeWarning, stacklevel=2)
    return False


def pin_ptr_range(
    base_ptr: int,
    num_bytes: int,
    *,
    device: int | None = None,
    limit_mb: int | None = None,
    stream: torch.cuda.Stream | None = None,
    hit_ratio: float = 1.0,
    warn_if_exceeds_persist: bool = True,
) -> int:
    """Pin virtual address range `[base_ptr, base_ptr + win)` in persisting L2 on `stream`.

    Safe inside CUDA Graph capture (for extensible KV caches whose virtual address reservation
    is fixed across `extend_kv_cache`, hardware L2 window matching operates purely on virtual
    addresses without touching unmapped pages).
    """
    if base_ptr == 0 or num_bytes <= 0:
        return 0
    dev = torch.cuda.current_device() if device is None else int(device)
    mb = configured_persist_mb(device=dev) if limit_mb is None else int(limit_mb)
    if mb <= 0:
        return 0
    caps = query_device_l2(dev)
    if caps["max_persisting_l2_bytes"] <= 0 or caps["max_window_bytes"] <= 0:
        return 0
    req_bytes = mb << 20
    if warn_if_exceeds_persist and req_bytes > caps["max_persisting_l2_bytes"]:
        warnings.warn(
            f"l2_persist_k3: requested {mb} MiB exceeds max persisting L2 "
            f"({caps['max_persisting_l2_bytes'] / float(1 << 20):.2f} MiB); recommended is 64 MiB.",
            UserWarning,
            stacklevel=2,
        )
    st = torch.cuda.current_stream() if stream is None else stream
    if not is_stream_capturing(st):
        set_persisting_l2_limit(req_bytes, device=dev)
    # Allow window up to max_window_bytes (128 MiB on SM120) if hit_ratio < 1.0 covers more
    # BLHNC blocks, or clamp to req_bytes (64 MiB) when hit_ratio == 1.0.
    max_span = caps["max_window_bytes"] if hit_ratio < 0.999 else min(req_bytes, caps["max_window_bytes"])
    win = min(int(num_bytes), max_span)
    val = _CuStreamAttrValue()
    val.accessPolicyWindow.base_ptr = ctypes.c_void_p(int(base_ptr))
    val.accessPolicyWindow.num_bytes = ctypes.c_size_t(win)
    val.accessPolicyWindow.hitRatio = ctypes.c_float(max(0.0, min(1.0, float(hit_ratio))))
    val.accessPolicyWindow.hitProp = ctypes.c_int(CU_ACCESS_PROPERTY_PERSISTING)
    val.accessPolicyWindow.missProp = ctypes.c_int(CU_ACCESS_PROPERTY_NORMAL)
    _chk(
        _driver().cuStreamSetAttribute(
            ctypes.c_void_p(int(st.cuda_stream)),
            ctypes.c_int(CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW),
            ctypes.byref(val),
        ),
        "cuStreamSetAttribute",
    )
    return win


def pin_kda_or_kv(
    tensor: torch.Tensor,
    *,
    limit_mb: int | None = None,
    stream: torch.cuda.Stream | None = None,
    hit_ratio: float = 1.0,
    warn_if_exceeds_persist: bool = True,
) -> int:
    """Pin a KDA recurrent state cache, MLA KV cache, or shared-expert buffer in persisting L2."""
    if not tensor.is_cuda or tensor.nbytes == 0:
        return 0
    dev = tensor.device.index if tensor.device.index is not None else torch.cuda.current_device()
    return pin_ptr_range(
        int(tensor.data_ptr()),
        int(tensor.nbytes),
        device=dev,
        limit_mb=limit_mb,
        stream=stream,
        hit_ratio=hit_ratio,
        warn_if_exceeds_persist=warn_if_exceeds_persist,
    )


def clear_window(*, stream: torch.cuda.Stream | None = None, reset_lines: bool = False) -> None:
    """Clear the access-policy window on `stream` and optionally reset persisting lines."""
    st = torch.cuda.current_stream() if stream is None else stream
    val = _CuStreamAttrValue()
    val.accessPolicyWindow.num_bytes = 0
    _chk(
        _driver().cuStreamSetAttribute(
            ctypes.c_void_p(int(st.cuda_stream)),
            ctypes.c_int(CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW),
            ctypes.byref(val),
        ),
        "cuStreamSetAttribute(clear)",
    )
    if reset_lines:
        if is_stream_capturing(st):
            raise RuntimeError(
                "l2_persist_k3: clear_window(reset_lines=True) cannot call "
                "cuCtxResetPersistingL2Cache while stream is capturing."
            )
        reset_persisting_l2_cache()


def resolve_kv_backing_range(vllm_config: object, kv_cache_config: object | None = None) -> tuple[int, int]:
    """Find `(base_ptr, virtual_bytes)` of the active KV cache backing buffer for L2 pinning.

    Works for both ExtensibleKVCache (fixed virtual reservation across extend_kv_cache) and
    standard static KV allocations by inspecting `static_forward_context` KDA/MLA layers.
    """
    try:
        comp = getattr(vllm_config, "compilation_config", None)
        sfc = getattr(comp, "static_forward_context", None) if comp is not None else None
        if not isinstance(sfc, dict):
            return 0, 0
        min_ptr = 0
        max_end = 0
        for layer in sfc.values():
            kvc = getattr(layer, "kv_cache", None)
            if kvc is None:
                continue
            tensors = kvc if isinstance(kvc, (list, tuple)) else (kvc,)
            for t in tensors:
                if not isinstance(t, torch.Tensor) or not t.is_cuda:
                    continue
                st = t.untyped_storage()
                ptr = int(st.data_ptr())
                sz = int(st.nbytes())
                if ptr == 0 or sz <= 0:
                    continue
                if min_ptr == 0 or ptr < min_ptr:
                    min_ptr = ptr
                if ptr + sz > max_end:
                    max_end = ptr + sz
        if min_ptr > 0 and max_end > min_ptr:
            span = max_end - min_ptr
            # Under ExtensibleKVCache before extend_kv_cache, storage nbytes may cover the full
            # virtual reservation or only min_committed_blocks; check kv_cache_config for capacity.
            if kv_cache_config is not None:
                tensors_cfg = getattr(kv_cache_config, "kv_cache_tensors", None)
                if tensors_cfg:
                    cfg_size = max(int(getattr(tc, "size", 0)) for tc in tensors_cfg)
                    span = max(span, cfg_size)
            return min_ptr, span
    except Exception:
        return 0, 0
    return 0, 0


@contextlib.contextmanager
def k3_l2_persist_window(
    tensor: torch.Tensor | None,
    *,
    limit_mb: int | None = None,
    stream: torch.cuda.Stream | None = None,
    hit_ratio: float = 1.0,
    clear_on_exit: bool = True,
) -> Iterator[int]:
    """Context manager pinning a Kimi K3 KDA/MLA tensor in hardware persisting L2."""
    pinned = (
        pin_kda_or_kv(tensor, limit_mb=limit_mb, stream=stream, hit_ratio=hit_ratio)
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
    tensor: torch.Tensor | None = None,
    *,
    base_ptr: int = 0,
    num_bytes: int = 0,
    device: int | None = None,
    limit_mb: int | None = None,
    stream: torch.cuda.Stream | None = None,
    hit_ratio: float = 1.0,
    clear_on_exit: bool = True,
    require_capturing: bool = False,
    warn_on_non_capturing: bool = True,
    is_capturing: bool | None = None,
) -> Iterator[int]:
    """Capture-baked CUDA Graph persisting L2 context manager with replay-only guardrail.

    Call `prepare_capture_persisting_l2()` BEFORE `torch.cuda.graph(...)`, then enter this
    context INSIDE capture so the 64 MiB persisting window is baked into every captured node.
    Accepts either a `torch.Tensor` OR an explicit `(base_ptr, num_bytes)` virtual range.
    """
    capturing = is_stream_capturing(stream) if is_capturing is None else bool(is_capturing)
    if not capturing:
        msg = (
            "l2_persist_k3: k3_capture_baked_l2_persist_window() entered outside CUDA Graph "
            "capture. Using replay-only persisting windows recovers far less L2 residency than "
            "capture-baked windows."
        )
        if require_capturing:
            raise RuntimeError(msg)
        if warn_on_non_capturing:
            warnings.warn(msg, RuntimeWarning, stacklevel=2)

    if tensor is not None:
        pinned = pin_kda_or_kv(tensor, limit_mb=limit_mb, stream=stream, hit_ratio=hit_ratio)
    elif base_ptr > 0 and num_bytes > 0:
        pinned = pin_ptr_range(
            base_ptr,
            num_bytes,
            device=device,
            limit_mb=limit_mb,
            stream=stream,
            hit_ratio=hit_ratio,
        )
    else:
        pinned = 0
    try:
        yield pinned
    finally:
        if pinned > 0 and clear_on_exit:
            clear_window(stream=stream, reset_lines=False)
