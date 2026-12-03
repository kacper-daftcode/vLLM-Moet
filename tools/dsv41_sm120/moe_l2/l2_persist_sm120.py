"""Hardware L2 persisting window utility for Blackwell sm_120 (and sm_80+ / sm_103a).

Pins hot decode/prefill tensors (active KV cache, KDA recurrent state, router weights, shared
experts, MoE activations) in the hardware persisting L2 cache partition via the CUDA Driver API:
  - cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, bytes)
  - cuStreamSetAttribute(stream, CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, ...)

Measured on RTX PRO 6000 Blackwell Server Edition (sm_120, 128 MiB L2, max 80 MiB persisting):
  - 48 MiB resident KV under 192 MiB cold streaming: 43.01 -> 16.38 us (-61.9%, 2.63x) eager;
    40.96 -> 16.38 us (-60.0%, 2.50x) when baked into a captured CUDA graph.
  - 64 MiB resident KDA state under 128 MiB MoE FC1 stream: 51.20 -> 18.43 us (-64.0%, 2.78x).
  - 16-layer DS4.1 sparse_mla_ldg decode graph (55 MiB KV pool under 192 MiB stream):
    T=6 -2.41% (-4.1 us), T=32 -2.40% (-6.1 us), T=64 -1.85% (-8.2 us), bit-identical.

CUDA Graph rule (verified on stock 610.43.02):
  CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW is baked into captured graph kernel nodes at CAPTURE
  time (either set on the stream immediately before capture or inside the capture block).
  Changing the stream attribute only at replay time has 0% effect on already-captured nodes.

Opt-in runtime switch:
  VLLM_MOET_L2_PERSIST_MB=<int>   default 0 (off); set e.g. 32..80 to enable persisting L2 cache.
"""
from __future__ import annotations

import contextlib
import ctypes
import os
from typing import Iterator

import torch

CU_LIMIT_PERSISTING_L2_CACHE_SIZE = 0x06
CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW = 1
CU_ACCESS_PROPERTY_NORMAL = 0
CU_ACCESS_PROPERTY_STREAMING = 1
CU_ACCESS_PROPERTY_PERSISTING = 2

CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE = 38
CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE = 108
CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE = 109

_CU: ctypes.CDLL | None = None
_LIMIT_BYTES: dict[int, int] = {}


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
    return _CU


def _chk(rc: int, what: str) -> None:
    if rc != 0:
        raise RuntimeError(f"l2_persist_sm120: {what} failed with CUresult={rc}")


def default_persist_mb(env_var: str = "VLLM_MOET_L2_PERSIST_MB") -> int:
    """Configured persisting L2 budget in MiB (0 = off, default)."""
    try:
        return max(0, int(os.environ.get(env_var, "0")))
    except ValueError:
        return 0


def query_l2_caps(device: int | None = None) -> dict[str, int]:
    """Query hardware L2 total size, max persisting L2 size, and max access-policy window size."""
    cu = _driver()
    dev = torch.cuda.current_device() if device is None else int(device)
    out: dict[str, int] = {}
    for name, attr in (
        ("l2_cache_bytes", CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE),
        ("max_persisting_l2_bytes", CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE),
        ("max_window_bytes", CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE),
    ):
        val = ctypes.c_int(0)
        rc = cu.cuDeviceGetAttribute(ctypes.byref(val), ctypes.c_int(attr), ctypes.c_int(dev))
        out[name] = int(val.value) if rc == 0 else 0
    return out


def ensure_persisting_l2_limit(limit_bytes: int, device: int | None = None) -> int:
    """Reserve up to `limit_bytes` of hardware persisting L2 cache on the active CUDA context.

    Clamps to CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE (80 MiB on RTX PRO 6000 sm_120).
    Must be called outside CUDA graph capture; no-op if the current limit already matches.
    """
    dev = torch.cuda.current_device() if device is None else int(device)
    caps = query_l2_caps(dev)
    max_b = caps["max_persisting_l2_bytes"]
    target = min(max(0, int(limit_bytes)), max_b) if max_b > 0 else 0
    if _LIMIT_BYTES.get(dev) == target:
        return target
    if target == 0 and dev not in _LIMIT_BYTES:
        return 0
    cu = _driver()
    _chk(
        cu.cuCtxSetLimit(ctypes.c_int(CU_LIMIT_PERSISTING_L2_CACHE_SIZE), ctypes.c_size_t(target)),
        "cuCtxSetLimit(PERSISTING_L2)",
    )
    _LIMIT_BYTES[dev] = target
    return target


def set_access_policy_window(
    base_ptr: int,
    num_bytes: int,
    *,
    stream: torch.cuda.Stream | None = None,
    hit_ratio: float = 1.0,
    hit_prop: int = CU_ACCESS_PROPERTY_PERSISTING,
    miss_prop: int = CU_ACCESS_PROPERTY_NORMAL,
) -> int:
    """Attach an L2 access-policy window to `stream` (CUDA-graph capturable).

    Returns the clamped window size in bytes (0 if cleared/disabled).
    """
    cu = _driver()
    st = torch.cuda.current_stream() if stream is None else stream
    caps = query_l2_caps(st.device.index if st.device.index is not None else None)
    max_win = caps["max_window_bytes"]
    clamped = min(max(0, int(num_bytes)), max_win) if (base_ptr and num_bytes > 0 and max_win > 0) else 0
    val = _CuStreamAttrValue()
    if clamped > 0:
        val.accessPolicyWindow.base_ptr = ctypes.c_void_p(int(base_ptr))
        val.accessPolicyWindow.num_bytes = ctypes.c_size_t(clamped)
        val.accessPolicyWindow.hitRatio = ctypes.c_float(max(0.0, min(1.0, float(hit_ratio))))
        val.accessPolicyWindow.hitProp = ctypes.c_int(int(hit_prop))
        val.accessPolicyWindow.missProp = ctypes.c_int(int(miss_prop))
    else:
        val.accessPolicyWindow.num_bytes = 0
    _chk(
        cu.cuStreamSetAttribute(
            ctypes.c_void_p(int(st.cuda_stream)),
            ctypes.c_int(CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW),
            ctypes.byref(val),
        ),
        "cuStreamSetAttribute(ACCESS_POLICY_WINDOW)",
    )
    return clamped


def clear_access_policy_window(
    *, stream: torch.cuda.Stream | None = None, reset_persisting_lines: bool = False
) -> None:
    """Clear the stream's access-policy window and optionally demote persisting lines to normal."""
    set_access_policy_window(0, 0, stream=stream)
    if reset_persisting_lines:
        _chk(_driver().cuCtxResetPersistingL2Cache(), "cuCtxResetPersistingL2Cache")


def pin_tensor(
    tensor: torch.Tensor,
    *,
    limit_mb: int | None = None,
    stream: torch.cuda.Stream | None = None,
    hit_ratio: float = 1.0,
) -> int:
    """Pin `tensor`'s device memory range into the persisting L2 window on `stream`.

    Safe to call right before or inside CUDA graph capture; if called inside capture,
    ensure_persisting_l2_limit() must already have been called before capture began.
    """
    if not tensor.is_cuda or tensor.nbytes == 0:
        return 0
    mb = default_persist_mb() if limit_mb is None else int(limit_mb)
    if mb <= 0:
        return 0
    st = torch.cuda.current_stream() if stream is None else stream
    if not torch.cuda.is_current_stream_capturing():
        ensure_persisting_l2_limit(mb << 20, device=tensor.device.index)
    win_bytes = min(int(tensor.nbytes), mb << 20)
    return set_access_policy_window(
        int(tensor.data_ptr()),
        win_bytes,
        stream=st,
        hit_ratio=hit_ratio,
        hit_prop=CU_ACCESS_PROPERTY_PERSISTING,
        miss_prop=CU_ACCESS_PROPERTY_NORMAL,
    )


@contextlib.contextmanager
def l2_persist_window(
    tensor: torch.Tensor | None,
    *,
    limit_mb: int | None = None,
    stream: torch.cuda.Stream | None = None,
    hit_ratio: float = 1.0,
    clear_on_exit: bool = True,
) -> Iterator[int]:
    """Context manager pinning `tensor` in the persisting L2 window for the enclosed launches."""
    pinned = 0
    if tensor is not None:
        pinned = pin_tensor(tensor, limit_mb=limit_mb, stream=stream, hit_ratio=hit_ratio)
    try:
        yield pinned
    finally:
        if pinned > 0 and clear_on_exit:
            clear_access_policy_window(stream=stream, reset_persisting_lines=False)
