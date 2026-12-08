"""Blackwell sm_120 Hardware GDDR7 Lossless Compression utility & PyTorch MemPool (CUDA VMM API).

Uses official CUDA Virtual Memory Management (`cuMemCreate`) with
`CU_MEM_ALLOCATION_COMP_GENERIC = 0x1` (NOT 0 — `CU_MEM_ALLOCATION_COMP_NONE = 0x0`,
`cuda.h:4288-4289`) and validates actual hardware grant via
`cuMemGetAllocationPropertiesFromHandle`.

Architecture & Safety:
  - Device-private VMM allocations (`CU_MEM_HANDLE_TYPE_NONE`) exposed through an opt-in
    `torch.cuda.MemPool` (`CUDAPluggableAllocator` backed by `libvmm_comp_alloc_sm120.so`)
    plus low-level `alloc_compressible` handle API.
  - NEVER replaces PyTorch's global allocator: NCCL / P2P / `cudaIpcGetMemHandle` buffers
    stay on default `cuMemAlloc` with ZERO IPC/P2P breakage.
  - 100 % CUDA Graph capture & replay safe: per-device, per-(size, stream) free-list cache
    reuses VMM blocks in O(1) without synchronization, and pre-allocated tensors keep fixed VAs.
  - IMPORTANT: PCIe `cuMemcpyHtoD` (Copy Engine) barely activates GDDR7 compression (~1.125x).
    `to_compressible_d2d(src)` writes every byte through a GPU SM kernel (`torch.bitwise_or`)
    so the L2 ROP compressor engages at full hardware compression ratio while preserving 100 %
    of bits (all 256 byte values including NaNs / FP4 / FP8 / BF16 / UE8M0).

Opt-in runtime switch:
  VLLM_MOET_VMM_COMPRESS=1     default 0 (off).
  (Also honors legacy alias VLLM_MOET_GDDR7_COMPRESS=1.)
"""
from __future__ import annotations

import contextlib
import ctypes
import hashlib
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED = 102
CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED = 107

CU_MEM_ALLOCATION_TYPE_PINNED = 1
CU_MEM_HANDLE_TYPE_NONE = 0
CU_MEM_LOCATION_TYPE_DEVICE = 1
CU_MEM_ALLOC_GRANULARITY_MINIMUM = 0
CU_MEM_ALLOC_GRANULARITY_RECOMMENDED = 1
CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3

CU_MEM_ALLOCATION_COMP_NONE = 0x0
CU_MEM_ALLOCATION_COMP_GENERIC = 0x1

_HERE = Path(__file__).resolve().parent


class _CuMemLocation(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("id", ctypes.c_int),
    ]


class _CuMemAllocFlags(ctypes.Structure):
    _fields_ = [
        ("compressionType", ctypes.c_ubyte),
        ("gpuDirectRDMACapable", ctypes.c_ubyte),
        ("usage", ctypes.c_ushort),
        ("reserved", ctypes.c_uint * 4),
    ]


class _CuMemAllocationProp(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("requestedHandleTypes", ctypes.c_int),
        ("location", _CuMemLocation),
        ("win32HandleMetaData", ctypes.c_void_p),
        ("allocFlags", _CuMemAllocFlags),
    ]


class _CuMemAccessDesc(ctypes.Structure):
    _fields_ = [
        ("location", _CuMemLocation),
        ("flags", ctypes.c_int),
    ]


_CU: ctypes.CDLL | None = None
_ALLOC_SO_PATH: Path | None = None
_ALLOC_LIB: ctypes.CDLL | None = None
_POOLS: dict[tuple[int, bool], object] = {}


def _driver() -> ctypes.CDLL:
    global _CU
    if _CU is None:
        cu = ctypes.CDLL("libcuda.so.1")
        cu.cuInit.argtypes = [ctypes.c_uint]
        cu.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        cu.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
        cu.cuMemGetAllocationGranularity.argtypes = [
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(_CuMemAllocationProp),
            ctypes.c_int,
        ]
        cu.cuMemAddressReserve.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_uint64,
            ctypes.c_uint64,
        ]
        cu.cuMemCreate.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
            ctypes.POINTER(_CuMemAllocationProp),
            ctypes.c_uint64,
        ]
        cu.cuMemMap.argtypes = [
            ctypes.c_uint64,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_uint64,
            ctypes.c_uint64,
        ]
        cu.cuMemSetAccess.argtypes = [
            ctypes.c_uint64,
            ctypes.c_size_t,
            ctypes.POINTER(_CuMemAccessDesc),
            ctypes.c_size_t,
        ]
        cu.cuMemGetAllocationPropertiesFromHandle.argtypes = [
            ctypes.POINTER(_CuMemAllocationProp),
            ctypes.c_uint64,
        ]
        cu.cuMemUnmap.argtypes = [ctypes.c_uint64, ctypes.c_size_t]
        cu.cuMemRelease.argtypes = [ctypes.c_uint64]
        cu.cuMemAddressFree.argtypes = [ctypes.c_uint64, ctypes.c_size_t]
        _CU = cu
    return _CU


def _chk(rc: int, what: str) -> None:
    if rc != 0:
        raise RuntimeError(f"vmm_compress_sm120: {what} failed with CUresult={rc}")


def compression_enabled(env_var: str = "VLLM_MOET_VMM_COMPRESS") -> bool:
    for var in (env_var, "VLLM_MOET_GDDR7_COMPRESS"):
        v = os.environ.get(var, "").strip().lower()
        if v in ("1", "true", "yes", "on"):
            return True
        if v in ("0", "false", "no", "off"):
            return False
    return False


def query_compression_support(device: int = 0) -> dict[str, int]:
    """Query VMM and generic hardware GDDR7 compression support on logical `device`."""
    cu = _driver()
    _chk(cu.cuInit(0), "cuInit")
    dev = ctypes.c_int()
    _chk(cu.cuDeviceGet(ctypes.byref(dev), int(device)), "cuDeviceGet")
    vmm, comp = ctypes.c_int(), ctypes.c_int()
    _chk(
        cu.cuDeviceGetAttribute(ctypes.byref(vmm), CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev),
        "cuDeviceGetAttribute(VMM)",
    )
    _chk(
        cu.cuDeviceGetAttribute(ctypes.byref(comp), CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED, dev),
        "cuDeviceGetAttribute(COMP)",
    )
    return {"device": int(device), "vmm_supported": int(vmm.value), "generic_compression_supported": int(comp.value)}


@dataclass
class CompressibleAllocation:
    ptr: int
    handle: int
    requested_bytes: int
    allocated_bytes: int
    granularity_bytes: int
    requested_compression: int
    granted_compression: int
    device: int
    _freed: bool = False

    @property
    def is_compressed(self) -> bool:
        return self.granted_compression == CU_MEM_ALLOCATION_COMP_GENERIC

    def set_peer_access(self, peer_devices: tuple[int, ...] | list[int]) -> None:
        """Fail-closed P2P guard for SM120 `COMP_GENERIC=1` allocations.

        Silicon-verified on RTX PRO 6000 (sm_120): `cuMemSetAccess` with a remote PCIe
        peer on a `CU_MEM_ALLOCATION_COMP_GENERIC = 1` handle silently returns
        `CUDA_SUCCESS (0)`, and the first remote peer load triggers
        `CUDA_ERROR_ILLEGAL_ADDRESS (700)`, poisoning the peer CUDA context.
        """
        peers = [int(d) for d in peer_devices if int(d) != int(self.device)]
        if not peers:
            return
        if self.is_compressed or self.requested_compression == CU_MEM_ALLOCATION_COMP_GENERIC:
            raise RuntimeError(
                f"vmm_compress_sm120: REFUSING P2P peer mapping to devices {peers} on "
                f"COMP_GENERIC=1 allocation (owner dev={self.device}, ptr={self.ptr:#x}). "
                "PCIe P2P over COMP_GENERIC=1 passes cuMemSetAccess(rc=0) then hard-faults "
                "CUDA_ERROR_ILLEGAL_ADDRESS (700) on first remote load; keep COMP_GENERIC=1 "
                "buffers strictly local to a single GPU."
            )
        cu = _driver()
        descs = (_CuMemAccessDesc * (1 + len(peers)))()
        descs[0].location.type = CU_MEM_LOCATION_TYPE_DEVICE
        descs[0].location.id = int(self.device)
        descs[0].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        for idx, pd in enumerate(peers, start=1):
            descs[idx].location.type = CU_MEM_LOCATION_TYPE_DEVICE
            descs[idx].location.id = pd
            descs[idx].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        _chk(cu.cuMemSetAccess(self.ptr, self.allocated_bytes, descs, 1 + len(peers)), "cuMemSetAccess(peer)")

    def free(self) -> None:
        if self._freed or self.ptr == 0:
            return
        cu = _driver()
        cu.cuMemUnmap(self.ptr, self.allocated_bytes)
        cu.cuMemRelease(self.handle)
        cu.cuMemAddressFree(self.ptr, self.allocated_bytes)
        self._freed = True
        self.ptr = 0

    def __enter__(self) -> CompressibleAllocation:
        return self

    def __exit__(self, *exc) -> None:
        self.free()

    def __del__(self) -> None:
        try:
            self.free()
        except Exception:
            pass


def alloc_compressible(
    size_bytes: int,
    *,
    device: int = 0,
    compress: bool = True,
    require_grant: bool = False,
    peer_devices: tuple[int, ...] | list[int] | None = None,
) -> CompressibleAllocation:
    """Allocate device memory via CUDA VMM with explicit hardware compression control.

    Fail-closed P2P safety: requesting `peer_devices` containing any GPU other than `device`
    together with `compress=True` raises `RuntimeError` BEFORE calling `cuMemSetAccess`,
    preventing the SM120 PCIe P2P `CUDA_ERROR_ILLEGAL_ADDRESS (700)` silent context-poison trap.
    """
    if size_bytes <= 0:
        raise ValueError(f"size_bytes must be positive, got {size_bytes}")
    remote_peers = [int(d) for d in (peer_devices or ()) if int(d) != int(device)]
    if compress and remote_peers:
        raise RuntimeError(
            f"vmm_compress_sm120: cannot allocate COMP_GENERIC=1 memory on device {device} "
            f"with remote P2P peers {remote_peers} (SM120 PCIe P2P faults CUDA 700 on first peer read)"
        )
    cu = _driver()
    _chk(cu.cuInit(0), "cuInit")

    comp_type = CU_MEM_ALLOCATION_COMP_GENERIC if compress else CU_MEM_ALLOCATION_COMP_NONE
    prop = _CuMemAllocationProp()
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_NONE
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE
    prop.location.id = int(device)
    prop.allocFlags.compressionType = comp_type

    gran = ctypes.c_size_t()
    _chk(
        cu.cuMemGetAllocationGranularity(ctypes.byref(gran), ctypes.byref(prop), CU_MEM_ALLOC_GRANULARITY_MINIMUM),
        "cuMemGetAllocationGranularity",
    )
    g = int(gran.value)
    alloc_sz = ((int(size_bytes) + g - 1) // g) * g

    va = ctypes.c_uint64()
    _chk(cu.cuMemAddressReserve(ctypes.byref(va), alloc_sz, g, 0, 0), "cuMemAddressReserve")

    handle = ctypes.c_uint64()
    rc = cu.cuMemCreate(ctypes.byref(handle), alloc_sz, ctypes.byref(prop), 0)
    if rc != 0:
        cu.cuMemAddressFree(va, alloc_sz)
        _chk(rc, "cuMemCreate")

    rc = cu.cuMemMap(va, alloc_sz, 0, handle, 0)
    if rc != 0:
        cu.cuMemRelease(handle)
        cu.cuMemAddressFree(va, alloc_sz)
        _chk(rc, "cuMemMap")

    acc = _CuMemAccessDesc()
    acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE
    acc.location.id = int(device)
    acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    rc = cu.cuMemSetAccess(va, alloc_sz, ctypes.byref(acc), 1)
    if rc != 0:
        cu.cuMemUnmap(va, alloc_sz)
        cu.cuMemRelease(handle)
        cu.cuMemAddressFree(va, alloc_sz)
        _chk(rc, "cuMemSetAccess")

    ret_prop = _CuMemAllocationProp()
    _chk(
        cu.cuMemGetAllocationPropertiesFromHandle(ctypes.byref(ret_prop), handle),
        "cuMemGetAllocationPropertiesFromHandle",
    )
    granted = int(ret_prop.allocFlags.compressionType)
    alloc = CompressibleAllocation(
        ptr=int(va.value),
        handle=int(handle.value),
        requested_bytes=int(size_bytes),
        allocated_bytes=alloc_sz,
        granularity_bytes=g,
        requested_compression=comp_type,
        granted_compression=granted,
        device=int(device),
    )
    if require_grant and compress and not alloc.is_compressed:
        alloc.free()
        raise RuntimeError(
            f"vmm_compress_sm120: requested CU_MEM_ALLOCATION_COMP_GENERIC=1 but driver granted {granted}"
        )
    if remote_peers:
        alloc.set_peer_access(remote_peers)
    return alloc


def is_vmm_compressed_ptr(ptr: int) -> bool:
    """Return True if `ptr` (or any interior slice) belongs to a `GRANTED_COMP == 1` VMM block."""
    if not ptr:
        return False
    if _ALLOC_LIB is None and _ALLOC_SO_PATH is None:
        return False
    lib = _alloc_lib()
    granted = ctypes.c_int(0)
    alloc_bytes = ctypes.c_uint64(0)
    in_use = ctypes.c_int(0)
    found = lib.vmm_comp_query_ptr(
        ctypes.c_uint64(int(ptr)),
        ctypes.byref(granted),
        ctypes.byref(alloc_bytes),
        ctypes.byref(in_use),
    )
    return bool(found) and int(granted.value) == CU_MEM_ALLOCATION_COMP_GENERIC


def assert_not_vmm_compressed_for_p2p(tensor_or_ptr, context: str = "P2P") -> None:
    """Fail-closed guard preventing `COMP_GENERIC=1` VMM buffers from entering PCIe P2P/IPC paths."""
    ptr = int(tensor_or_ptr.data_ptr()) if hasattr(tensor_or_ptr, "data_ptr") else int(tensor_or_ptr)
    if is_vmm_compressed_ptr(ptr):
        raise RuntimeError(
            f"vmm_compress_sm120: REFUSING {context} on COMP_GENERIC=1 VMM pointer {ptr:#x}. "
            "SM120 PCIe P2P over COMP_GENERIC=1 silently passes cuMemSetAccess(rc=0) then triggers "
            "CUDA_ERROR_ILLEGAL_ADDRESS (700) on first remote peer read. Keep COMP_GENERIC=1 single-GPU only."
        )


# ── PyTorch CUDAPluggableAllocator / MemPool integration ──────────────────────────────────────

def _ensure_alloc_so() -> Path:
    """Locate or build `libvmm_comp_alloc_sm120.so` (pure C + libcuda.so.1, < 0.2 s build)."""
    global _ALLOC_SO_PATH
    if _ALLOC_SO_PATH is not None and _ALLOC_SO_PATH.exists():
        return _ALLOC_SO_PATH

    env_so = os.environ.get("VLLM_MOET_VMM_COMPRESS_SO", "").strip()
    if env_so and Path(env_so).exists():
        _ALLOC_SO_PATH = Path(env_so)
        return _ALLOC_SO_PATH

    prebuilt = _HERE / "libvmm_comp_alloc_sm120.so"
    src = _HERE / "vmm_comp_alloc_sm120.c"
    if prebuilt.exists() and (not src.exists() or prebuilt.stat().st_mtime >= src.stat().st_mtime):
        _ALLOC_SO_PATH = prebuilt
        return _ALLOC_SO_PATH

    if not src.exists():
        raise FileNotFoundError(f"vmm_compress_sm120: missing {src}")

    src_hash = hashlib.sha256(src.read_bytes()).hexdigest()[:12]
    cache_dir = Path(os.environ.get("VLLM_MOET_VMM_COMPRESS_CACHE", Path(tempfile.gettempdir()) / "vllm_moet_vmm_comp"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    so_path = cache_dir / f"libvmm_comp_alloc_sm120_{src_hash}.so"
    if not so_path.exists():
        tmp_so = cache_dir / f".tmp_{os.getpid()}_{src_hash}.so"
        cmd = ["gcc", "-O2", "-Wall", "-Wextra", "-shared", "-fPIC", str(src), "-ldl", "-pthread", "-o", str(tmp_so)]
        subprocess.run(cmd, check=True)
        os.replace(tmp_so, so_path)
    _ALLOC_SO_PATH = so_path
    return so_path


def _alloc_lib() -> ctypes.CDLL:
    global _ALLOC_LIB
    if _ALLOC_LIB is None:
        lib = ctypes.CDLL(str(_ensure_alloc_so()))
        lib.vmm_comp_query_ptr.argtypes = [
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.vmm_comp_query_ptr.restype = ctypes.c_int
        lib.vmm_comp_get_stats.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_uint64)]
        lib.vmm_comp_get_stats.restype = None
        lib.vmm_comp_empty_cache.argtypes = [ctypes.c_int]
        lib.vmm_comp_empty_cache.restype = ctypes.c_uint64
        lib.vmm_comp_mark_idle.argtypes = [ctypes.c_int]
        lib.vmm_comp_mark_idle.restype = ctypes.c_uint64
        _ALLOC_LIB = lib
    return _ALLOC_LIB


def get_compressible_mem_pool(device: int | None = None, *, compress: bool = True):
    """Return a cached `torch.cuda.MemPool` backed by CUDA VMM (`COMP_GENERIC=1` or `COMP_NONE=0`)."""
    import torch

    dev = torch.cuda.current_device() if device is None else int(device)
    key = (dev, bool(compress))
    pool = _POOLS.get(key)
    if pool is None:
        so_path = str(_ensure_alloc_so())
        alloc_fn = "vmm_comp_alloc" if compress else "vmm_nocomp_alloc"
        free_fn = "vmm_comp_free" if compress else "vmm_nocomp_free"
        pluggable = torch.cuda.memory.CUDAPluggableAllocator(so_path, alloc_fn, free_fn)
        with torch.cuda.device(dev):
            pool = torch.cuda.MemPool(pluggable.allocator())
        _POOLS[key] = pool
    return pool


@contextlib.contextmanager
def compressible_mem_pool(device: int | None = None, *, compress: bool = True) -> Iterator[object]:
    """Context manager routing all PyTorch CUDA allocations inside the block to VMM compression."""
    import torch

    pool = get_compressible_mem_pool(device, compress=compress)
    with torch.cuda.use_mem_pool(pool):
        yield pool


def alloc_compressible_tensor(
    shape: tuple[int, ...],
    dtype,
    device=None,
    *,
    compress: bool = True,
    zero: bool = False,
):
    """Allocate a native `torch.Tensor` backed by `CU_MEM_ALLOCATION_COMP_GENERIC = 1` VMM memory."""
    import torch

    dev_obj = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
    dev_idx = dev_obj.index if dev_obj.index is not None else torch.cuda.current_device()
    with compressible_mem_pool(dev_idx, compress=compress):
        t = torch.empty(shape, dtype=dtype, device=dev_obj)
    if zero:
        t.zero_()
    return t


def to_compressible_d2d(
    src,
    *,
    compress: bool = True,
    via_sm_kernel: bool = True,
    require_grant: bool = False,
):
    """Copy a contiguous CUDA tensor into a VMM `COMP_GENERIC=1` tensor through the GPU SM L2-ROP path.

    Using `torch.bitwise_or(src_u8, src_u8, out=dst_u8)` guarantees execution on GPU SMs (NEVER
    Copy Engine) so hardware GDDR7 compression engages at full strength while preserving 100 % of
    all 256 byte values (including NaNs, -0.0, FP4/FP8/BF16/UE8M0 bit patterns).
    """
    import torch

    assert src.is_cuda, "to_compressible_d2d requires a CUDA source tensor"
    src_c = src.contiguous()
    dev_idx = src_c.device.index if src_c.device.index is not None else torch.cuda.current_device()
    dst = alloc_compressible_tensor(tuple(src_c.shape), src_c.dtype, src_c.device, compress=compress)
    if require_grant and compress:
        info = verify_tensor_compressed(dst)
        if not info["found"] or info["granted_comp"] != CU_MEM_ALLOCATION_COMP_GENERIC:
            raise RuntimeError(f"vmm_compress_sm120: expected GRANTED_COMP=1, got {info}")
    if via_sm_kernel:
        s_u8 = src_c.view(torch.uint8).reshape(-1)
        d_u8 = dst.view(torch.uint8).reshape(-1)
        torch.bitwise_or(s_u8, s_u8, out=d_u8)
    else:
        dst.copy_(src_c)
    return dst


def verify_tensor_compressed(tensor) -> dict[str, int | bool]:
    """Query the VMM allocator table to confirm whether `tensor` has hardware `GRANTED_COMP == 1`."""
    lib = _alloc_lib()
    granted = ctypes.c_int(0)
    alloc_bytes = ctypes.c_uint64(0)
    in_use = ctypes.c_int(0)
    found = lib.vmm_comp_query_ptr(
        ctypes.c_uint64(int(tensor.data_ptr())),
        ctypes.byref(granted),
        ctypes.byref(alloc_bytes),
        ctypes.byref(in_use),
    )
    return {
        "found": bool(found),
        "granted_comp": int(granted.value),
        "alloc_bytes": int(alloc_bytes.value),
        "in_use": bool(in_use.value),
    }


def vmm_pool_stats(device: int = 0) -> dict[str, int]:
    lib = _alloc_lib()
    arr = (ctypes.c_uint64 * 6)()
    lib.vmm_comp_get_stats(int(device), arr)
    return {
        "active_bytes": int(arr[0]),
        "cached_bytes": int(arr[1]),
        "total_grants": int(arr[2]),
        "total_non_grants": int(arr[3]),
        "cache_hits": int(arr[4]),
        "cache_misses": int(arr[5]),
    }


def mark_vmm_cache_idle(device: int = 0) -> int:
    """After synchronizing `device`, mark cached VMM blocks reusable by any stream (e.g., CUDA graph capture)."""
    return int(_alloc_lib().vmm_comp_mark_idle(int(device)))


def empty_vmm_cache(device: int = 0, *, release_torch_cache: bool = True, drop_pools: bool = False) -> int:
    """Unmap and release cached VMM blocks on `device`. Set `drop_pools=True` to drop cached MemPools too."""
    if drop_pools:
        import gc
        for k in [k for k in list(_POOLS.keys()) if k[0] == int(device)]:
            _POOLS.pop(k, None)
        gc.collect()
    if release_torch_cache:
        try:
            import torch
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()
        except Exception:
            pass
    return int(_alloc_lib().vmm_comp_empty_cache(int(device)))


if __name__ == "__main__":
    caps = query_compression_support(0)
    print("caps:", caps)
    with alloc_compressible(16 * 1024 * 1024, device=0, compress=True, require_grant=True) as a:
        print(
            f"alloc OK: ptr=0x{a.ptr:x} alloc={a.allocated_bytes // (1024 * 1024)} MiB "
            f"gran={a.granularity_bytes // 1024} KiB granted_comp={a.granted_compression}"
        )
