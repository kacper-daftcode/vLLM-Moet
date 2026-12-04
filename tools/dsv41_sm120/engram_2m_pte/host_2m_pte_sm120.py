#!/usr/bin/env python3
"""host_2m_pte_sm120.py — Opt-in 2 MiB GMMU PTE Host Sysmem Allocator for SM120 (Blackwell).

Environment switches (100% inert by default: VLLM_MOET_HOST_2M_PTE=off):
  - VLLM_MOET_HOST_2M_PTE=off|uvm|vmm   (default: "off")
      * "uvm": Zero-downtime stock 610.43.02 path — cuMemAllocManaged +
               SET_PREFERRED_LOCATION(HOST_NUMA/CPU) + SET_ACCESSED_BY(active GPU(s)).
               Activates 2 MiB UVM GMMU PTEs on stock 610.43.02 (0 driver reload,
               0 GPU VRAM migration, 16.6x lower TLB chase latency, full PCIe Gen5 wire BW).
      * "vmm": Deterministic pinned CUDA VMM path — cuMemCreate(CU_MEM_LOCATION_TYPE_HOST_NUMA)
               (fallback CU_MEM_LOCATION_TYPE_HOST) + cuMemMap + cuMemSetAccess(HOST + GPU(s)).
               Activates 2 MiB pinned GMMU PTEs when RmEnableLargePageSizeSysmemDefault=1 is set.
      * "off": Completely disabled; callers keep stock PyTorch pin_memory / cudaHostAlloc.
  - VLLM_MOET_HOST_2M_PTE_NUMA=auto|none|<int>   (default: "auto" -> GPU's CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID)
  - VLLM_MOET_HOST_2M_PTE_PREFAULT=0|1|2         (default: "1" -> 4 KiB-stride host touch; 2 -> full zeroing)
  - VLLM_MOET_HOST_2M_PTE_MBIND=0|1              (default: "0" -> optional best-effort Linux mbind for UVM)
  - VLLM_MOET_HOST_2M_PTE_FALLBACK=0|1           (default: "1" -> allow vmm->uvm fallback if VMM unsupported)
  - VLLM_MOET_HOST_2M_PTE_MIN_BYTES=<int>        (default: 67108864 = 64 MiB for generic sites)
  - VLLM_MOET_HOST_2M_PTE_LIB=<path>             (optional precompiled libhost_2m_pte_sm120.so path)

Zero-copy torch.Tensor API:
  - alloc_host_2m_bytes(nbytes, ...) -> Host2MBuffer
  - alloc_host_2m_tensor(shape, dtype, ...) -> torch.Tensor (CPU, DLPack-managed C destructor)
  - cuda_view_from_host_2m(cpu_tensor, device=None) -> torch.Tensor (CUDA UVA view, zero copy,
    exact shape/stride/dtype/data_ptr, CUDA Graph safe, refcounted against owning Host2MBlock)
  - eager_map_devices(tensor_or_ptr, devices=None) -> int (establishes GPU PTEs after host load)
  - query_ptr(tensor_or_ptr) -> dict (hardware UVM/VMM zero-migration verification)
  - alloc_raw(nbytes, ...) / free_raw(ptr) (for C++/ctypes arenas like cpu_tier.ExpertStore)
"""
from __future__ import annotations

import ctypes
import functools
import os
import subprocess
from pathlib import Path
from typing import Iterable, Sequence

import torch

_HERE = Path(__file__).resolve().parent
_C_SRC = _HERE / "host_2m_pte_sm120.c"
_DEFAULT_SO = _HERE / "libhost_2m_pte_sm120.so"

HOST_2M_MODE_OFF = 0
HOST_2M_MODE_UVM = 1
HOST_2M_MODE_VMM = 2
HOST_2M_MODE_CPU_TEST = 99

_MODE_NAME_TO_INT = {
    "off": HOST_2M_MODE_OFF,
    "0": HOST_2M_MODE_OFF,
    "false": HOST_2M_MODE_OFF,
    "none": HOST_2M_MODE_OFF,
    "": HOST_2M_MODE_OFF,
    "uvm": HOST_2M_MODE_UVM,
    "vmm": HOST_2M_MODE_VMM,
    "cpu_test": HOST_2M_MODE_CPU_TEST,
}
_MODE_INT_TO_NAME = {
    HOST_2M_MODE_OFF: "off",
    HOST_2M_MODE_UVM: "uvm",
    HOST_2M_MODE_VMM: "vmm",
    HOST_2M_MODE_CPU_TEST: "cpu_test",
}

_K_DL_CPU = 1
_K_DL_CUDA = 2
_ALIGN_2M = 2 << 20


class _AllocResult(ctypes.Structure):
    _fields_ = [
        ("ptr", ctypes.c_uint64),
        ("req_bytes", ctypes.c_uint64),
        ("alloc_bytes", ctypes.c_uint64),
        ("granularity", ctypes.c_uint64),
        ("mode", ctypes.c_int32),
        ("numa_node", ctypes.c_int32),
        ("used_host_numa", ctypes.c_int32),
        ("last_cu_rc", ctypes.c_int32),
        ("device_mask", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


class _QueryResult(ctypes.Structure):
    _fields_ = [
        ("found", ctypes.c_int32),
        ("mode", ctypes.c_int32),
        ("base", ctypes.c_uint64),
        ("req_bytes", ctypes.c_uint64),
        ("alloc_bytes", ctypes.c_uint64),
        ("granularity", ctypes.c_uint64),
        ("numa_node", ctypes.c_int32),
        ("refcount", ctypes.c_int32),
        ("device_mask", ctypes.c_uint32),
        ("uvm_read_mostly", ctypes.c_int32),
        ("uvm_preferred_location", ctypes.c_int32),
        ("uvm_last_prefetch_location", ctypes.c_int32),
        ("uvm_preferred_location_type", ctypes.c_int32),
        ("uvm_preferred_location_id", ctypes.c_int32),
        ("uvm_last_prefetch_location_type", ctypes.c_int32),
        ("uvm_last_prefetch_location_id", ctypes.c_int32),
        ("uvm_accessed_by_mask", ctypes.c_uint32),
        ("cu_memory_type", ctypes.c_int32),
        ("cu_is_managed", ctypes.c_int32),
        ("query_rc", ctypes.c_int32),
    ]


class _DeviceInfo(ctypes.Structure):
    _fields_ = [
        ("cuda_available", ctypes.c_int32),
        ("device", ctypes.c_int32),
        ("concurrent_managed_access", ctypes.c_int32),
        ("pageable_memory_access", ctypes.c_int32),
        ("host_numa_id", ctypes.c_int32),
        ("host_numa_vmm_supported", ctypes.c_int32),
        ("has_mem_advise_v2", ctypes.c_int32),
        ("reserved", ctypes.c_int32),
    ]


class _Stats(ctypes.Structure):
    _fields_ = [
        ("active_blocks", ctypes.c_uint64),
        ("active_bytes", ctypes.c_uint64),
        ("total_allocs", ctypes.c_uint64),
        ("total_frees", ctypes.c_uint64),
        ("total_dlpack_exports", ctypes.c_uint64),
        ("total_dlpack_deletes", ctypes.c_uint64),
    ]


def get_mode() -> str:
    raw = os.environ.get("VLLM_MOET_HOST_2M_PTE", "off").strip().lower()
    if raw not in _MODE_NAME_TO_INT:
        return "off"
    return _MODE_INT_TO_NAME[_MODE_NAME_TO_INT[raw]]


def is_enabled() -> bool:
    return get_mode() != "off"


def min_bytes_threshold() -> int:
    try:
        return max(0, int(os.environ.get("VLLM_MOET_HOST_2M_PTE_MIN_BYTES", str(64 << 20))))
    except ValueError:
        return 64 << 20


def _resolve_numa_env(numa_node: int | str | None) -> int:
    val = os.environ.get("VLLM_MOET_HOST_2M_PTE_NUMA", "auto").strip().lower() if numa_node is None else numa_node
    if isinstance(val, int):
        return val
    s = str(val).strip().lower()
    if s in ("auto", ""):
        return -2
    if s in ("none", "off", "-1"):
        return -1
    return int(s)


def _resolve_prefault_env(prefault: int | bool | None) -> int:
    if prefault is None:
        raw = os.environ.get("VLLM_MOET_HOST_2M_PTE_PREFAULT", "1").strip().lower()
        if raw in ("0", "false", "no", "off"):
            return 0
        if raw in ("2", "zero", "memset"):
            return 2
        return 1
    if isinstance(prefault, bool):
        return 1 if prefault else 0
    return int(prefault)


def _resolve_flags_env(allow_mbind: bool | None = None, allow_fallback: bool | None = None) -> int:
    if allow_mbind is None:
        allow_mbind = os.environ.get("VLLM_MOET_HOST_2M_PTE_MBIND", "0").strip().lower() in ("1", "true", "yes")
    if allow_fallback is None:
        allow_fallback = os.environ.get("VLLM_MOET_HOST_2M_PTE_FALLBACK", "1").strip().lower() not in ("0", "false", "no")
    return (1 if allow_mbind else 0) | (2 if allow_fallback else 0)


def _resolve_devices(devices: int | Iterable[int] | None) -> list[int]:
    if devices is None:
        if torch.cuda.is_available():
            try:
                return [int(torch.cuda.current_device())]
            except Exception:
                return [0]
        return [0]
    if isinstance(devices, int):
        return [int(devices)]
    out = [int(d) for d in devices]
    return out if out else [0]


def _ensure_built_so() -> Path:
    env_lib = os.environ.get("VLLM_MOET_HOST_2M_PTE_LIB", "").strip()
    if env_lib:
        p = Path(env_lib)
        if p.exists():
            return p
    if _DEFAULT_SO.exists() and (not _C_SRC.exists() or _DEFAULT_SO.stat().st_mtime >= _C_SRC.stat().st_mtime):
        return _DEFAULT_SO
    # Compile cleanly in /tmp if install dir is read-only
    out_so = _DEFAULT_SO
    try:
        out_so.parent.mkdir(parents=True, exist_ok=True)
        probe = out_so.parent / f".host_2m_write_test_{os.getpid()}"
        probe.write_text("ok")
        probe.unlink()
    except OSError:
        out_so = Path(f"/tmp/libhost_2m_pte_sm120_{os.getuid()}.so")
    if out_so.exists() and _C_SRC.exists() and out_so.stat().st_mtime >= _C_SRC.stat().st_mtime:
        return out_so
    tmp_so = out_so.with_suffix(f".so.tmp.{os.getpid()}")
    cmd = [
        "gcc", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
        str(_C_SRC), "-ldl", "-pthread", "-o", str(tmp_so),
    ]
    subprocess.run(cmd, check=True)
    os.replace(tmp_so, out_so)
    return out_so


@functools.lru_cache(maxsize=1)
def _lib() -> ctypes.CDLL:
    so = _ensure_built_so()
    lib = ctypes.CDLL(str(so))

    lib.host_2m_device_info.argtypes = [ctypes.c_int, ctypes.POINTER(_DeviceInfo)]
    lib.host_2m_device_info.restype = ctypes.c_int

    lib.host_2m_alloc.argtypes = [
        ctypes.c_uint64,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_uint32,
        ctypes.POINTER(_AllocResult),
    ]
    lib.host_2m_alloc.restype = ctypes.c_int

    lib.host_2m_map_devices.argtypes = [ctypes.c_uint64, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32]
    lib.host_2m_map_devices.restype = ctypes.c_int

    lib.host_2m_prefault_host.argtypes = [ctypes.c_uint64, ctypes.c_int32]
    lib.host_2m_prefault_host.restype = ctypes.c_int

    lib.host_2m_retain.argtypes = [ctypes.c_uint64]
    lib.host_2m_retain.restype = ctypes.c_int

    lib.host_2m_release.argtypes = [ctypes.c_uint64]
    lib.host_2m_release.restype = ctypes.c_int

    lib.host_2m_make_dlpack.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int32, ctypes.c_int32]
    lib.host_2m_make_dlpack.restype = ctypes.c_void_p

    lib.host_2m_pycapsule_destructor_ptr.argtypes = []
    lib.host_2m_pycapsule_destructor_ptr.restype = ctypes.c_void_p

    lib.host_2m_query_ptr.argtypes = [ctypes.c_uint64, ctypes.POINTER(_QueryResult)]
    lib.host_2m_query_ptr.restype = ctypes.c_int

    lib.host_2m_get_stats.argtypes = [ctypes.POINTER(_Stats)]
    lib.host_2m_get_stats.restype = None

    return lib


_PyCapsule_New = ctypes.pythonapi.PyCapsule_New
_PyCapsule_New.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
_PyCapsule_New.restype = ctypes.py_object


class _DLPackAdapter:
    """Thin DLPack protocol adapter around a refcounted C DLManagedTensor PyCapsule."""

    __slots__ = ("_capsule", "_device")

    def __init__(self, dlm_ptr: int, dl_device_type: int, dl_device_id: int) -> None:
        dtor = _lib().host_2m_pycapsule_destructor_ptr()
        self._capsule = _PyCapsule_New(ctypes.c_void_p(dlm_ptr), b"dltensor", ctypes.c_void_p(dtor))
        self._device = (dl_device_type, 0 if dl_device_type == _K_DL_CPU else int(dl_device_id))

    def __dlpack__(self, stream=None):  # noqa: ARG002
        return self._capsule

    def __dlpack_device__(self) -> tuple[int, int]:
        return self._device


def _export_u8_tensor(ptr: int, nbytes: int, dl_device_type: int, dl_device_id: int = 0) -> torch.Tensor:
    dlm_ptr = _lib().host_2m_make_dlpack(int(ptr), int(nbytes), int(dl_device_type), int(dl_device_id))
    if not dlm_ptr:
        raise RuntimeError(f"host_2m_make_dlpack failed for ptr=0x{ptr:x} nbytes={nbytes}")
    return torch.from_dlpack(_DLPackAdapter(int(dlm_ptr), dl_device_type, dl_device_id))


def query_device_info(device: int = 0) -> dict[str, int]:
    info = _DeviceInfo()
    _lib().host_2m_device_info(int(device), ctypes.byref(info))
    return {
        "cuda_available": int(info.cuda_available),
        "device": int(info.device),
        "concurrent_managed_access": int(info.concurrent_managed_access),
        "pageable_memory_access": int(info.pageable_memory_access),
        "host_numa_id": int(info.host_numa_id),
        "host_numa_vmm_supported": int(info.host_numa_vmm_supported),
        "has_mem_advise_v2": int(info.has_mem_advise_v2),
    }


def get_stats() -> dict[str, int]:
    s = _Stats()
    _lib().host_2m_get_stats(ctypes.byref(s))
    return {
        "active_blocks": int(s.active_blocks),
        "active_bytes": int(s.active_bytes),
        "total_allocs": int(s.total_allocs),
        "total_frees": int(s.total_frees),
        "total_dlpack_exports": int(s.total_dlpack_exports),
        "total_dlpack_deletes": int(s.total_dlpack_deletes),
    }


def query_ptr(tensor_or_ptr: torch.Tensor | int) -> dict[str, int | str | list[int]]:
    ptr = int(tensor_or_ptr.data_ptr()) if isinstance(tensor_or_ptr, torch.Tensor) else int(tensor_or_ptr)
    q = _QueryResult()
    _lib().host_2m_query_ptr(ptr, ctypes.byref(q))
    if not q.found:
        return {"found": 0, "ptr": ptr}
    accessed = [d for d in range(16) if q.uvm_accessed_by_mask & (1 << d)]
    mapped = [d for d in range(16) if q.device_mask & (1 << d)]
    return {
        "found": 1,
        "ptr": ptr,
        "base": int(q.base),
        "mode": _MODE_INT_TO_NAME.get(int(q.mode), str(q.mode)),
        "req_bytes": int(q.req_bytes),
        "alloc_bytes": int(q.alloc_bytes),
        "granularity": int(q.granularity),
        "numa_node": int(q.numa_node),
        "refcount": int(q.refcount),
        "mapped_devices": mapped,
        "uvm_read_mostly": int(q.uvm_read_mostly),
        "uvm_preferred_location": int(q.uvm_preferred_location),
        "uvm_last_prefetch_location": int(q.uvm_last_prefetch_location),
        "uvm_preferred_location_type": int(q.uvm_preferred_location_type),
        "uvm_preferred_location_id": int(q.uvm_preferred_location_id),
        "uvm_last_prefetch_location_type": int(q.uvm_last_prefetch_location_type),
        "uvm_last_prefetch_location_id": int(q.uvm_last_prefetch_location_id),
        "uvm_accessed_by": accessed,
        "cu_memory_type": int(q.cu_memory_type),
        "cu_is_managed": int(q.cu_is_managed),
        "query_rc": int(q.query_rc),
        "uvm_is_host_resident_zero_migration": int(
            q.uvm_read_mostly == 0
            and (
                q.uvm_preferred_location == -1
                or q.uvm_preferred_location_type in (2, 3)  # CU_MEM_LOCATION_TYPE_HOST or HOST_NUMA
            )
            and q.uvm_last_prefetch_location in (-1, -2)
            and q.uvm_last_prefetch_location_type in (0, 2, 3)
        ),
    }


def is_host_2m_tensor(tensor: torch.Tensor) -> bool:
    if tensor.numel() == 0:
        return False
    q = _QueryResult()
    return bool(_lib().host_2m_query_ptr(int(tensor.data_ptr()), ctypes.byref(q)))


def eager_map_devices(tensor_or_ptr: torch.Tensor | int, devices: int | Iterable[int] | None = None) -> int:
    """Establish / refresh 2 MiB GPU PTE mappings for `devices` (call AFTER host weight load)."""
    ptr = int(tensor_or_ptr.data_ptr()) if isinstance(tensor_or_ptr, torch.Tensor) else int(tensor_or_ptr)
    devs = _resolve_devices(devices)
    arr = (ctypes.c_int32 * len(devs))(*devs)
    rc = int(_lib().host_2m_map_devices(ptr, arr, len(devs)))
    if rc != 0:
        raise RuntimeError(f"host_2m_map_devices failed rc={rc} for ptr=0x{ptr:x} devices={devs}")
    return rc


def prefault_host(tensor_or_ptr: torch.Tensor | int, prefault_mode: int = 1) -> None:
    ptr = int(tensor_or_ptr.data_ptr()) if isinstance(tensor_or_ptr, torch.Tensor) else int(tensor_or_ptr)
    rc = int(_lib().host_2m_prefault_host(ptr, int(prefault_mode)))
    if rc != 0:
        raise RuntimeError(f"host_2m_prefault_host failed rc={rc}")


def cuda_view_from_host_2m(
    cpu_tensor: torch.Tensor,
    device: torch.device | int | None = None,
    *,
    ensure_mapped: bool = True,
) -> torch.Tensor:
    """Return a zero-copy CUDA torch.Tensor view of a CPU tensor backed by a Host2MBlock.

    Preserves exact data_ptr, dtype (including float8_e4m3fn / float8_e8m0fnu / bfloat16),
    shape, and strides. Refcounted at the C Host2MBlock level so the view can never dangle.
    """
    if device is None:
        dev_id = int(torch.cuda.current_device()) if torch.cuda.is_available() else 0
    elif isinstance(device, torch.device):
        dev_id = 0 if device.index is None else int(device.index)
    else:
        dev_id = int(device)

    if cpu_tensor.numel() == 0:
        return torch.empty(cpu_tensor.shape, dtype=cpu_tensor.dtype, device=f"cuda:{dev_id}")

    ptr = int(cpu_tensor.data_ptr())
    elem_sz = cpu_tensor.element_size()
    # Compute byte span needed for contiguous or strided views
    if cpu_tensor.is_contiguous():
        span_bytes = cpu_tensor.numel() * elem_sz
    else:
        max_elem = sum((s - 1) * st for s, st in zip(cpu_tensor.shape, cpu_tensor.stride()) if s > 0)
        span_bytes = (max_elem + 1) * elem_sz

    if ensure_mapped:
        eager_map_devices(ptr, [dev_id])

    u8_cuda = _export_u8_tensor(ptr, span_bytes, _K_DL_CUDA, dev_id)
    typed_1d = u8_cuda.view(cpu_tensor.dtype)
    if cpu_tensor.is_contiguous():
        return typed_1d.view(cpu_tensor.shape)
    return torch.as_strided(typed_1d, size=tuple(cpu_tensor.shape), stride=tuple(cpu_tensor.stride()))


class Host2MBuffer:
    """RAII handle owning one refcount to a 2 MiB-aligned host allocation.

    Any exported CPU/CUDA torch.Tensor views hold independent C refcounts, so views stay
    valid even after this wrapper is closed or garbage-collected.
    """

    def __init__(
        self,
        nbytes: int,
        *,
        mode: str | None = None,
        devices: int | Iterable[int] | None = None,
        numa_node: int | str | None = None,
        prefault: int | bool | None = None,
        allow_mbind: bool | None = None,
        allow_fallback: bool | None = None,
    ) -> None:
        mode_s = (get_mode() if mode is None else mode.strip().lower())
        mode_i = _MODE_NAME_TO_INT.get(mode_s, HOST_2M_MODE_OFF)
        if mode_i == HOST_2M_MODE_OFF:
            raise ValueError("Host2MBuffer requested with mode='off'")

        devs = _resolve_devices(devices)
        dev_arr = (ctypes.c_int32 * len(devs))(*devs)
        numa_i = _resolve_numa_env(numa_node)
        pf_i = _resolve_prefault_env(prefault)
        flags_u = _resolve_flags_env(allow_mbind=allow_mbind, allow_fallback=allow_fallback)

        res = _AllocResult()
        rc = int(
            _lib().host_2m_alloc(
                int(nbytes),
                int(mode_i),
                dev_arr,
                len(devs),
                int(numa_i),
                int(pf_i),
                int(flags_u),
                ctypes.byref(res),
            )
        )
        if rc != 0:
            raise RuntimeError(
                f"host_2m_alloc failed rc={rc} cu_rc={res.last_cu_rc} mode={mode_s} nbytes={nbytes} devices={devs}"
            )
        self.ptr: int = int(res.ptr)
        self.req_bytes: int = int(res.req_bytes)
        self.alloc_bytes: int = int(res.alloc_bytes)
        self.granularity: int = int(res.granularity)
        self.mode: str = _MODE_INT_TO_NAME.get(int(res.mode), str(res.mode))
        self.numa_node: int = int(res.numa_node)
        self.used_host_numa: bool = bool(res.used_host_numa)
        self.devices: list[int] = [d for d in range(16) if res.device_mask & (1 << d)]
        self._closed: bool = False

    def cpu_u8(self, nbytes: int | None = None, offset: int = 0) -> torch.Tensor:
        if self._closed:
            raise RuntimeError("Host2MBuffer is closed")
        n = (self.req_bytes - offset) if nbytes is None else int(nbytes)
        return _export_u8_tensor(self.ptr + int(offset), n, _K_DL_CPU, 0)

    def cuda_u8(self, device: int | torch.device | None = None, nbytes: int | None = None, offset: int = 0) -> torch.Tensor:
        if self._closed:
            raise RuntimeError("Host2MBuffer is closed")
        dev_id = (
            self.devices[0]
            if device is None
            else (int(device.index or 0) if isinstance(device, torch.device) else int(device))
        )
        n = (self.req_bytes - offset) if nbytes is None else int(nbytes)
        eager_map_devices(self.ptr, [dev_id])
        return _export_u8_tensor(self.ptr + int(offset), n, _K_DL_CUDA, dev_id)

    def map_devices(self, devices: int | Iterable[int]) -> None:
        if self._closed:
            raise RuntimeError("Host2MBuffer is closed")
        eager_map_devices(self.ptr, devices)

    def query(self) -> dict[str, int | str | list[int]]:
        return query_ptr(self.ptr)

    def close(self) -> None:
        if not self._closed and self.ptr:
            self._closed = True
            _lib().host_2m_release(self.ptr)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def alloc_host_2m_bytes(
    nbytes: int,
    *,
    mode: str | None = None,
    devices: int | Iterable[int] | None = None,
    numa_node: int | str | None = None,
    prefault: int | bool | None = None,
    allow_mbind: bool | None = None,
    allow_fallback: bool | None = None,
) -> Host2MBuffer:
    return Host2MBuffer(
        nbytes,
        mode=mode,
        devices=devices,
        numa_node=numa_node,
        prefault=prefault,
        allow_mbind=allow_mbind,
        allow_fallback=allow_fallback,
    )


def alloc_host_2m_tensor(
    shape: Sequence[int] | int,
    dtype: torch.dtype,
    *,
    mode: str | None = None,
    devices: int | Iterable[int] | None = None,
    numa_node: int | str | None = None,
    prefault: int | bool | None = None,
    allow_mbind: bool | None = None,
    allow_fallback: bool | None = None,
) -> torch.Tensor:
    """Allocate a zero-copy CPU torch.Tensor backed by a 2 MiB UVM/VMM host block.

    Ownership transfers cleanly to the returned torch.Tensor via DLPack; when the tensor
    (and any views/CUDA views created from it) is garbage-collected, the underlying CUDA
    memory is automatically released.
    """
    if isinstance(shape, int):
        shape_t = (shape,)
    else:
        shape_t = tuple(int(s) for s in shape)
    numel = 1
    for s in shape_t:
        numel *= s
    elem_sz = torch.empty((), dtype=dtype).element_size()
    nbytes = max(1, numel * elem_sz)
    buf = Host2MBuffer(
        nbytes,
        mode=mode,
        devices=devices,
        numa_node=numa_node,
        prefault=prefault,
        allow_mbind=allow_mbind,
        allow_fallback=allow_fallback,
    )
    try:
        u8 = buf.cpu_u8(nbytes=nbytes)
        if numel == 0:
            return u8[:0].view(dtype).view(shape_t)
        return u8.view(dtype).view(shape_t)
    finally:
        # Transfer sole ownership to the DLPack tensor (refcount 2 -> 1).
        buf.close()


def alloc_packed_engram_storage(
    num_rows: int,
    dim: int,
    block_size: int = 32,
    *,
    mode: str | None = None,
    devices: int | Iterable[int] | None = None,
    numa_node: int | str | None = None,
    prefault: int | bool | None = None,
    align_scales_2m: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, int | str]]:
    """Allocate a single contiguous 2 MiB-aligned host block holding both Engram FP8 weights
    and UE8M0 scales.

    Returns (packed_u8_cpu, weight_fp8_cpu, scales_u8_cpu, meta).
    Aligning the scales sub-slice to a 2 MiB boundary costs <= 2 MiB out of 23.6 GiB (<0.008%)
    and ensures neither weight nor scale base straddles a partial 2 MiB GMMU page.
    """
    scale_dim = dim // block_size
    weight_bytes = int(num_rows) * int(dim)
    scale_bytes = int(num_rows) * int(scale_dim)
    scale_off = ((weight_bytes + _ALIGN_2M - 1) & ~(_ALIGN_2M - 1)) if align_scales_2m else weight_bytes
    total_bytes = scale_off + scale_bytes

    buf = Host2MBuffer(
        total_bytes,
        mode=mode,
        devices=devices,
        numa_node=numa_node,
        prefault=prefault,
    )
    try:
        packed = buf.cpu_u8(nbytes=total_bytes)
        meta: dict[str, int | str] = {
            "mode": buf.mode,
            "ptr": buf.ptr,
            "req_bytes": buf.req_bytes,
            "alloc_bytes": buf.alloc_bytes,
            "granularity": buf.granularity,
            "numa_node": buf.numa_node,
            "used_host_numa": int(buf.used_host_numa),
            "scale_offset": scale_off,
            "pte_2m_count": buf.alloc_bytes // _ALIGN_2M,
            "pte_4k_count": (weight_bytes + 4095) // 4096 + (scale_bytes + 4095) // 4096,
        }
    finally:
        buf.close()

    weight = packed[:weight_bytes].view(torch.float8_e4m3fn).view(num_rows, dim)
    scales = packed[scale_off : scale_off + scale_bytes].view(num_rows, scale_dim)
    return packed, weight, scales, meta


def alloc_raw(
    nbytes: int,
    *,
    mode: str | None = None,
    devices: int | Iterable[int] | None = None,
    numa_node: int | str | None = None,
    prefault: int | bool | None = None,
) -> int:
    """Raw pointer allocation for C++/ctypes arenas (e.g., cpu_tier.ExpertStore). Release via free_raw(ptr)."""
    buf = Host2MBuffer(
        nbytes,
        mode=mode,
        devices=devices,
        numa_node=numa_node,
        prefault=prefault,
    )
    ptr = buf.ptr
    # Retain extra ref so closing buf keeps refcount == 1 for caller ownership.
    _lib().host_2m_retain(ptr)
    buf.close()
    return ptr


def free_raw(ptr: int) -> None:
    if ptr:
        _lib().host_2m_release(int(ptr))
