# SPDX-License-Identifier: Apache-2.0
"""vLLM-Moet QSA 4-bit trellis-coded KV cache extension (head_dim=256, L=12, K=4, 132 B/vec).

Wraps `trellis_kv_qsa.cu` with cached per-device codebooks, engine decode LUTs,
CUDA-graph-safe scratch buffers, and an optional NUMA-local pinned Host RAM UVA
backing pool (`VLLM_QWEN4_TRELLIS_CPU_RAM=1`) using 2-stage dedup + uint4 burst-gather
for 1M+ context and high concurrency on 32 GB SM120 GPUs.
"""
from __future__ import annotations

import atexit
import gc
import logging
import mmap as _mmap
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

logger = logging.getLogger(__name__)

TRELLIS_HEAD_DIM = 256
TRELLIS_CACHE_BYTES = 132  # 128 symbol bytes + 4-byte side word [prefix, fp16_rms, pad]
TRELLIS_L = 12
_DIR = Path(__file__).resolve().parent

_EXT = None
_DEVICE_STATE: dict[torch.device, dict[str, torch.Tensor]] = {}
_UVA_SCRATCH: dict[tuple[torch.device, int, int], dict[str, torch.Tensor]] = {}

# Cold-RAM NUMA-local pinned UVA pool state (used when VLLM_QWEN4_TRELLIS_CPU_RAM=1)
_REGISTERED_COLD_LAYERS: list[str] = []
_COLD_RAM_POOLS: list["_TrellisColdRamPool"] = []
_SHARED_COLD_POOL_KEY: tuple[int, int, int, int] | None = None
_SHARED_COLD_POOL: "_TrellisColdRamPool | None" = None
_COLD_LAYER_VIEWS: dict[str, torch.Tensor] = {}
_EXACT_PINNED_ALLOCS: list[tuple[_mmap.mmap, np.ndarray, int]] = []
_HOST_2M_MOD = None  # None = unresolved, False = unavailable, else host_2m_pte_sm120 module
_ALIGN_2M = 2 << 20


def _host_2m_mode_env() -> str:
    raw = os.environ.get("VLLM_MOET_HOST_2M_PTE", "off").strip().lower()
    if raw in ("uvm", "vmm", "cpu_test"):
        return raw
    return "off"


def _load_host_2m_pte_mod():
    """Opt-in (`VLLM_MOET_HOST_2M_PTE=uvm|vmm`, default `off`): load SM120 2 MiB host PTE helper."""
    global _HOST_2M_MOD
    mode = _host_2m_mode_env()
    if mode == "off":
        return None
    if _HOST_2M_MOD is None:
        _HOST_2M_MOD = False
        candidates = [
            os.environ.get("VLLM_MOET_HOST_2M_PTE_DIR", ""),
            "/opt/vllm-moet/dsv41_sm120/engram_2m_pte",
            str(_DIR.parent.parent / "dsv41_sm120" / "engram_2m_pte"),
        ]
        for d in candidates:
            if d and os.path.isdir(d) and d not in sys.path:
                sys.path.insert(0, d)
        try:
            import host_2m_pte_sm120 as _h2m

            _HOST_2M_MOD = _h2m
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "VLLM_MOET_HOST_2M_PTE=%s requested but host_2m_pte_sm120 unavailable: %s",
                mode,
                exc,
            )
            _HOST_2M_MOD = False
    return _HOST_2M_MOD or None


def _resolve_dev_idx(device: torch.device | int | None) -> int:
    if isinstance(device, int):
        return device
    if device is not None and device.index is not None:
        return int(device.index)
    if torch.cuda.is_available():
        try:
            return int(torch.cuda.current_device())
        except Exception:
            return 0
    return 0


def trellis_kv_cache_full_dim(head_size: int = TRELLIS_HEAD_DIM) -> int:
    if head_size != TRELLIS_HEAD_DIM:
        raise NotImplementedError(f"trellis-kv requires head_dim={TRELLIS_HEAD_DIM}, got {head_size}")
    return TRELLIS_CACHE_BYTES


def is_cold_ram_enabled() -> bool:
    return os.environ.get("VLLM_QWEN4_TRELLIS_CPU_RAM", "0") == "1"


def is_uva_host_tma_enabled() -> bool:
    """Opt-in 1-thread/CTA SM120 Host-RAM TMA 1D gather for Cold-RAM UVA (default OFF)."""
    return os.environ.get("VLLM_QWEN4_TRELLIS_UVA_HOST_TMA", "0") == "1"


def load_codebook_np(path: str | os.PathLike | None = None) -> np.ndarray:
    if path is None:
        path = os.environ.get("VLLM_QWEN4_TRELLIS_CODEBOOK") or (_DIR / "lloyd_kv12a.f32")
    cb = np.fromfile(str(path), dtype="<f4")
    if cb.size != (1 << TRELLIS_L):
        raise ValueError(f"{path}: expected {1 << TRELLIS_L} fp32 entries, got {cb.size}")
    return np.ascontiguousarray(cb, dtype=np.float32)


def build_engine_table_np(cb: np.ndarray) -> np.ndarray:
    """Permuted fp16 LUT matching trellis_kv.reference.engine_table (nibble-reversed 12-bit state)."""
    e = np.arange(1 << TRELLIS_L, dtype=np.int32)
    rev = ((e & 15) << 8) | (e & 0xF0) | (e >> 8)
    return np.ascontiguousarray(cb[rev].astype(np.float16))


def _load_ext(verbose: bool = False):
    global _EXT
    if _EXT is not None:
        return _EXT
    import importlib.util

    build_dir = os.environ.get("VLLM_QWEN4_TRELLIS_BUILD_DIR") or str(_DIR / "build")
    prebuilt = os.path.join(build_dir, "vllm_moet_trellis_kv_qsa.so")
    if os.path.isfile(prebuilt) and os.environ.get("VLLM_QWEN4_TRELLIS_REBUILD", "0") != "1":
        spec = importlib.util.spec_from_file_location("vllm_moet_trellis_kv_qsa", prebuilt)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _EXT = mod
        return _EXT

    from torch.utils.cpp_extension import load

    os.makedirs(build_dir, exist_ok=True)
    os.environ["TORCH_CUDA_ARCH_LIST"] = os.environ.get("TORCH_CUDA_ARCH_LIST", "12.0")
    extra_inc = []
    for tma_inc in (
        os.environ.get("VLLM_MOET_SM120_PERF_DIR", ""),
        "/opt/vllm-moet/sm120_perf",
        str(_DIR.parent.parent / "sm120_perf"),
    ):
        if tma_inc and os.path.isdir(tma_inc) and tma_inc not in extra_inc:
            extra_inc.append(tma_inc)
    if not os.path.isfile("/usr/local/cuda/include/cuda_runtime.h"):
        for cand in (
            "/usr/local/lib/python3.14/dist-packages/nvidia/cu13/include",
            "/usr/local/lib/python3.12/dist-packages/nvidia/cu13/include",
        ):
            if os.path.isdir(cand):
                extra_inc.append(cand)
    extra_cuda = ["-O3", "-lineinfo", "-DKTC_MINB12=5"]
    _EXT = load(
        name="vllm_moet_trellis_kv_qsa",
        sources=[str(_DIR / "trellis_kv_qsa.cu")],
        build_directory=build_dir,
        extra_include_paths=extra_inc,
        extra_cuda_cflags=extra_cuda,
        verbose=verbose,
    )
    return _EXT


def _parse_cpulist(text: str) -> set[int]:
    cpus: set[int] = set()
    for part in text.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            cpus.update(range(int(lo), int(hi) + 1))
        else:
            cpus.add(int(part))
    return cpus


def _gpu_numa_node(device: torch.device | None = None) -> int | None:
    try:
        if not torch.cuda.is_available():
            return None
        dev_idx = device.index if (device is not None and device.index is not None) else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(dev_idx)
        bdf = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
        p = f"/sys/bus/pci/devices/{bdf}/numa_node"
        if os.path.exists(p):
            nn = int(Path(p).read_text().strip())
            return nn if nn >= 0 else None
    except Exception:
        pass
    return None


def _numa_node_cpus(node: int) -> set[int] | None:
    try:
        p = f"/sys/devices/system/node/node{node}/cpulist"
        if not os.path.exists(p):
            return None
        node_cpus = _parse_cpulist(Path(p).read_text())
        avail = os.sched_getaffinity(0)
        target = node_cpus & avail
        return target if target else None
    except Exception:
        return None


class _TrellisColdRamPool:
    """Single anonymous page-aligned mmap (or opt-in 2 MiB UVM/VMM host-PTE block via
    VLLM_MOET_HOST_2M_PTE=uvm|vmm) faulted on the GPU's local PCIe NUMA node for zero-copy UVA."""

    def __init__(
        self,
        num_layers: int,
        num_blocks: int,
        num_kv_heads: int,
        block_size: int,
        device: torch.device,
    ):
        ps = _mmap.PAGESIZE
        row_width = 2 * TRELLIS_CACHE_BYTES  # 264 B (K + V interleaved)
        layer_bytes = num_layers and (num_blocks * num_kv_heads * block_size * row_width)
        self.is_pinned = False
        self.numa_node: int | None = None
        self.host_2m_mode: str = "off"
        self.host_2m_query: dict | None = None
        self._h2m_buf = None
        self._mm: _mmap.mmap | None = None
        self._base: torch.Tensor | None = None
        self.views: list[torch.Tensor] = []

        h2m = _load_host_2m_pte_mod()
        align = _ALIGN_2M if h2m is not None else ps
        layer_stride_bytes = ((layer_bytes + align - 1) // align) * align if layer_bytes else 0
        total_bytes = num_layers * layer_stride_bytes
        self.total_bytes = total_bytes

        if total_bytes == 0:
            return

        t0 = time.monotonic()
        if h2m is not None:
            try:
                dev_idx = _resolve_dev_idx(device)
                buf = h2m.Host2MBuffer(
                    total_bytes,
                    mode=_host_2m_mode_env(),
                    devices=[dev_idx],
                    prefault=1,
                )
                self._h2m_buf = buf
                self._base = buf.cpu_u8(nbytes=total_bytes)
                self.is_pinned = True
                self.numa_node = buf.numa_node if buf.numa_node >= 0 else None
                self.host_2m_mode = buf.mode
                self.host_2m_query = buf.query()
                self.total_bytes = buf.alloc_bytes
                for idx in range(num_layers):
                    off = idx * layer_stride_bytes
                    v = self._base[off : off + layer_bytes].view(num_blocks, num_kv_heads, block_size, row_width)
                    self.views.append(v)
                dt = time.monotonic() - t0
                q = self.host_2m_query or {}
                msg = (
                    f"TRELLIS_COLD_RAM: allocated 2 MiB host-PTE UVA slab ({buf.mode}) "
                    f"{buf.alloc_bytes / (1024**3):.2f} GiB ({num_layers} layers, {num_blocks} blocks x "
                    f"{block_size} tok, pte_2m={buf.alloc_bytes // _ALIGN_2M}, "
                    f"zero_mig={bool(q.get('uvm_is_host_resident_zero_migration', 0))}, "
                    f"pref={q.get('uvm_preferred_location', -2)}, numa_node={self.numa_node}) in {dt:.2f}s"
                )
                logger.info(msg)
                print(msg, flush=True)
                return
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "TRELLIS_COLD_RAM: VLLM_MOET_HOST_2M_PTE=%s allocation failed (%s); "
                    "falling back to mmap + cudaHostRegisterMapped",
                    _host_2m_mode_env(),
                    exc,
                )
                self.cleanup()
                # Recompute 4 KiB-aligned stride for fallback mmap path
                layer_stride_bytes = ((layer_bytes + ps - 1) // ps) * ps
                total_bytes = num_layers * layer_stride_bytes
                self.total_bytes = total_bytes

        numa_bind = os.environ.get("VLLM_QWEN4_TRELLIS_NUMA_BIND", "1") != "0"
        target_node = _gpu_numa_node(device) if numa_bind else None
        target_cpus = _numa_node_cpus(target_node) if target_node is not None else None
        orig_aff: set[int] | None = None
        if target_cpus is not None:
            try:
                orig_aff = os.sched_getaffinity(0)
                os.sched_setaffinity(0, target_cpus)
                self.numa_node = target_node
            except OSError:
                orig_aff = None

        try:
            self._mm = _mmap.mmap(
                -1,
                total_bytes,
                flags=_mmap.MAP_PRIVATE | _mmap.MAP_ANONYMOUS,
                prot=_mmap.PROT_READ | _mmap.PROT_WRITE,
            )
            try:
                self._mm.madvise(getattr(_mmap, "MADV_POPULATE_WRITE", 23), 0, total_bytes)
            except OSError:
                mv = memoryview(self._mm)
                mv[::ps] = b"\x00" * (total_bytes // ps)
                mv.release()
            self._base = torch.frombuffer(memoryview(self._mm), dtype=torch.uint8)
            base_ptr = self._base.data_ptr()
            # cudaHostRegisterMapped = 0x02
            res = torch.cuda.cudart().cudaHostRegister(base_ptr, total_bytes, 0x02)
            code = getattr(res, "value", res)
            if code != 0:
                raise RuntimeError(
                    f"TRELLIS_COLD_RAM: cudaHostRegister failed for {total_bytes / (1024**3):.2f} GiB "
                    f"(code={code}); ensure container runs with --ulimit memlock=-1:-1"
                )
            self.is_pinned = True
        finally:
            if orig_aff is not None:
                try:
                    os.sched_setaffinity(0, orig_aff)
                except OSError:
                    pass

        for idx in range(num_layers):
            off = idx * layer_stride_bytes
            v = self._base[off : off + layer_bytes].view(num_blocks, num_kv_heads, block_size, row_width)
            self.views.append(v)

        dt = time.monotonic() - t0
        msg = (
            f"TRELLIS_COLD_RAM: allocated single NUMA-local UVA slab "
            f"{total_bytes / (1024**3):.2f} GiB ({num_layers} layers, {num_blocks} blocks x "
            f"{block_size} tok, pinned={self.is_pinned}, numa_node={self.numa_node}) in {dt:.2f}s"
        )
        logger.info(msg)
        print(msg, flush=True)

    def cleanup(self) -> None:
        if self._h2m_buf is not None:
            self.views.clear()
            self._base = None
            try:
                self._h2m_buf.close()
            except Exception:
                pass
            self._h2m_buf = None
            self.is_pinned = False
            self.host_2m_mode = "off"
            self.host_2m_query = None
            gc.collect()
            return
        if self.is_pinned and self._base is not None:
            try:
                torch.cuda.cudart().cudaHostUnregister(self._base.data_ptr())
            except Exception:
                pass
            self.is_pinned = False
        self.views.clear()
        self._base = None
        gc.collect()
        if self._mm is not None:
            try:
                self._mm.close()
            except BufferError:
                pass
            self._mm = None


def _cleanup_cold_ram_pools() -> None:
    global _SHARED_COLD_POOL, _SHARED_COLD_POOL_KEY
    _COLD_LAYER_VIEWS.clear()
    for pool in _COLD_RAM_POOLS:
        pool.cleanup()
    _COLD_RAM_POOLS.clear()
    _SHARED_COLD_POOL = None
    _SHARED_COLD_POOL_KEY = None


def _cleanup_exact_pinned_allocs() -> None:
    for mm, _owner, ptr in _EXACT_PINNED_ALLOCS:
        try:
            torch.cuda.cudart().cudaHostUnregister(ptr)
        except Exception:
            pass
        try:
            mm.close()
        except Exception:
            pass
    _EXACT_PINNED_ALLOCS.clear()


atexit.register(_cleanup_cold_ram_pools)
atexit.register(_cleanup_exact_pinned_allocs)


def is_host_2m_backed(tensor: torch.Tensor) -> bool:
    """Return True if `tensor` is backed by a `host_2m_pte_sm120` 2 MiB host block."""
    h2m = _load_host_2m_pte_mod()
    if h2m is None or not isinstance(tensor, torch.Tensor) or tensor.numel() == 0:
        return False
    return bool(h2m.is_host_2m_tensor(tensor))


def get_uva_view_for_host_tensor(
    cpu_tensor: torch.Tensor,
    device: torch.device | int | None = None,
) -> torch.Tensor:
    """Return a zero-copy CUDA UVA view for either a host_2m_pte_sm120 tensor or pinned CPU tensor."""
    h2m = _load_host_2m_pte_mod()
    if h2m is not None and h2m.is_host_2m_tensor(cpu_tensor):
        dev_idx = _resolve_dev_idx(device)
        return h2m.cuda_view_from_host_2m(cpu_tensor, device=dev_idx, ensure_mapped=True)
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    return get_accelerator_view_from_cpu_tensor(cpu_tensor)


def eager_map_host_2m_tensor(
    cpu_tensor: torch.Tensor,
    device: torch.device | int | None = None,
    tag: str = "HOST_2M",
) -> dict | None:
    """Re-assert 2 MiB GPU PTE mappings after host weight loading and log zero-migration telemetry."""
    h2m = _load_host_2m_pte_mod()
    if h2m is None or not isinstance(cpu_tensor, torch.Tensor) or cpu_tensor.numel() == 0:
        return None
    if not h2m.is_host_2m_tensor(cpu_tensor):
        return None
    dev_idx = _resolve_dev_idx(device)
    h2m.eager_map_devices(cpu_tensor, [dev_idx])
    q = h2m.query_ptr(cpu_tensor)
    msg = (
        f"{tag}: eager-mapped 2 MiB host PTE (dev={dev_idx}, mode={q.get('mode')}, "
        f"pte_2m={int(q.get('alloc_bytes', 0)) // _ALIGN_2M}, "
        f"zero_mig={bool(q.get('uvm_is_host_resident_zero_migration', 0))}, "
        f"pref={q.get('uvm_preferred_location', -2)}, accessed_by={q.get('uvm_accessed_by')})"
    )
    logger.info(msg)
    print(msg, flush=True)
    return q


def allocate_pinned_numa_tensor(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device | None = None,
    tag: str = "PINNED_MMAP",
    allow_host_2m: bool = False,
) -> torch.Tensor:
    """Allocate an exact page-aligned, NUMA-local anonymous mmap tensor registered with
    cudaHostRegister (avoiding PyTorch CachingHostAllocator power-of-two rounding, e.g.
    38.15 GiB BF16 PLE stays 38.15 GiB instead of rounding up to 64.00 GiB).

    When `allow_host_2m=True` (strictly for 100 % GPU zero-copy UVA `LDG` tables such as
    Qwen4ExpPLEPinnedHostEmbedding; NEVER for bulk Copy-Engine H2D DMA!) and
    `VLLM_MOET_HOST_2M_PTE=uvm|vmm`, allocates via `host_2m_pte_sm120` with exact 2 MiB
    granularity (keeping 38.15 GiB footprint while collapsing ~10M 4 KiB PTEs to ~19.5K 2 MiB PTEs).
    """
    n_elems = 1
    for d in shape:
        n_elems *= int(d)
    nbytes = n_elems * dtype.itemsize
    if nbytes == 0:
        return torch.empty(shape, dtype=dtype, device="cpu")

    if allow_host_2m:
        h2m = _load_host_2m_pte_mod()
        if h2m is not None:
            t0_2m = time.monotonic()
            try:
                dev_idx = _resolve_dev_idx(device)
                out = h2m.alloc_host_2m_tensor(
                    shape,
                    dtype,
                    mode=_host_2m_mode_env(),
                    devices=[dev_idx],
                    prefault=1,
                )
                q = h2m.query_ptr(out)
                dt = time.monotonic() - t0_2m
                msg = (
                    f"{tag}: allocated exact 2 MiB host-PTE ({q.get('mode')}) "
                    f"{int(q.get('alloc_bytes', nbytes)) / (1024**3):.2f} GiB "
                    f"(shape={tuple(shape)}, dtype={dtype}, "
                    f"pte_2m={int(q.get('alloc_bytes', 0)) // _ALIGN_2M}, "
                    f"zero_mig={bool(q.get('uvm_is_host_resident_zero_migration', 0))}, "
                    f"numa_node={q.get('numa_node', -1)}) in {dt:.2f}s"
                )
                logger.info(msg)
                print(msg, flush=True)
                return out
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "%s: VLLM_MOET_HOST_2M_PTE=%s allocation failed (%s); falling back to mmap + cudaHostRegister",
                    tag,
                    _host_2m_mode_env(),
                    exc,
                )

    ps = _mmap.PAGESIZE
    alloc_bytes = ((nbytes + ps - 1) // ps) * ps
    t0 = time.monotonic()

    numa_bind = os.environ.get("VLLM_QWEN4_TRELLIS_NUMA_BIND", "1") != "0"
    target_node = _gpu_numa_node(device) if numa_bind else None
    target_cpus = _numa_node_cpus(target_node) if target_node is not None else None
    orig_aff: set[int] | None = None
    bound_node: int | None = None
    if target_cpus is not None:
        try:
            orig_aff = os.sched_getaffinity(0)
            os.sched_setaffinity(0, target_cpus)
            bound_node = target_node
        except OSError:
            orig_aff = None

    mm: _mmap.mmap | None = None
    try:
        mm = _mmap.mmap(
            -1,
            alloc_bytes,
            flags=_mmap.MAP_PRIVATE | _mmap.MAP_ANONYMOUS,
            prot=_mmap.PROT_READ | _mmap.PROT_WRITE,
        )
        try:
            mm.madvise(getattr(_mmap, "MADV_POPULATE_WRITE", 23), 0, alloc_bytes)
        except OSError:
            mv = memoryview(mm)
            mv[::ps] = b"\x00" * (alloc_bytes // ps)
            mv.release()
        owner = np.frombuffer(mm, dtype=np.uint8)
        ptr = int(owner.ctypes.data)
        res = torch.cuda.cudart().cudaHostRegister(ptr, alloc_bytes, 0)
        code = getattr(res, "value", res)
        if code != 0:
            raise RuntimeError(
                f"{tag}: cudaHostRegister failed for {alloc_bytes / (1024**3):.2f} GiB (code={code})"
            )
        raw_t = torch.from_numpy(owner)
        if not raw_t.is_pinned():
            torch.cuda.cudart().cudaHostUnregister(ptr)
            raise RuntimeError(f"{tag}: cudaHostRegister did not mark tensor as pinned")
        _EXACT_PINNED_ALLOCS.append((mm, owner, ptr))
        out = raw_t[:nbytes].view(dtype).view(*shape)
    except Exception:
        if mm is not None:
            try:
                mm.close()
            except Exception:
                pass
        raise
    finally:
        if orig_aff is not None:
            try:
                os.sched_setaffinity(0, orig_aff)
            except OSError:
                pass

    dt = time.monotonic() - t0
    msg = (
        f"{tag}: allocated exact NUMA-local pinned mmap "
        f"{alloc_bytes / (1024**3):.2f} GiB (shape={tuple(shape)}, dtype={dtype}, "
        f"pinned={out.is_pinned()}, numa_node={bound_node}) in {dt:.2f}s"
    )
    logger.info(msg)
    print(msg, flush=True)
    return out


def register_cold_ram_layer(layer_name: str) -> None:
    """Register a QSA layer name so all QSA layers share one NUMA-local pinned mmap."""
    if layer_name not in _REGISTERED_COLD_LAYERS:
        _REGISTERED_COLD_LAYERS.append(layer_name)


def bind_cold_ram_layer(
    layer_name: str,
    num_blocks: int,
    num_kv_heads: int,
    block_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Return a NUMA-local pinned UVA `[num_blocks, num_kv_heads, block_size, 264]` uint8 view."""
    global _SHARED_COLD_POOL, _SHARED_COLD_POOL_KEY
    if layer_name not in _REGISTERED_COLD_LAYERS:
        _REGISTERED_COLD_LAYERS.append(layer_name)

    key = (len(_REGISTERED_COLD_LAYERS), num_blocks, num_kv_heads, block_size)
    if _SHARED_COLD_POOL is not None and _SHARED_COLD_POOL_KEY == key and layer_name in _COLD_LAYER_VIEWS:
        return _COLD_LAYER_VIEWS[layer_name]

    if _SHARED_COLD_POOL is None or _SHARED_COLD_POOL_KEY != key:
        _cleanup_cold_ram_pools()
        pool = _TrellisColdRamPool(
            num_layers=len(_REGISTERED_COLD_LAYERS),
            num_blocks=num_blocks,
            num_kv_heads=num_kv_heads,
            block_size=block_size,
            device=device,
        )
        _COLD_RAM_POOLS.append(pool)
        _SHARED_COLD_POOL = pool
        _SHARED_COLD_POOL_KEY = key
        for name, view in zip(_REGISTERED_COLD_LAYERS, pool.views):
            _COLD_LAYER_VIEWS[name] = view

    return _COLD_LAYER_VIEWS[layer_name]


def _device_state(device: torch.device) -> dict[str, torch.Tensor]:
    st = _DEVICE_STATE.get(device)
    if st is not None:
        return st
    cb_np = load_codebook_np()
    tbl_np = build_engine_table_np(cb_np)
    # Split-K scratch: 32 splits x 64 rows x 16 heads x 256 fp32 = 32 MiB
    # (k_store_fused_smem uses 36 KB on-chip SMEM only -> 0 global traceback scratch!)
    max_split_rows = int(os.environ.get("VLLM_QWEN4_TRELLIS_SPLIT_ROWS", "64"))
    max_splits = 32
    max_heads = 16
    empty_i32 = torch.empty((0,), dtype=torch.int32, device=device)
    empty_i16 = torch.empty((0,), dtype=torch.int16, device=device)
    st = {
        "cb": torch.from_numpy(cb_np).to(device=device, dtype=torch.float32).contiguous(),
        "table": torch.from_numpy(tbl_np).to(device=device, dtype=torch.float16).contiguous(),
        "tb": empty_i32,
        "best": empty_i32,
        "scale": empty_i16,
        "partial_o": torch.empty((max_splits, max_split_rows, max_heads, TRELLIS_HEAD_DIM),
                                 dtype=torch.float32, device=device),
        "partial_lse": torch.empty((max_splits, max_split_rows, max_heads),
                                   dtype=torch.float32, device=device),
    }
    _DEVICE_STATE[device] = st
    return st


def _uva_scratch_state(
    device: torch.device,
    num_kv_heads: int,
    compress_ratio: int,
    block_topk: int,
    pool_blocks: int | None = None,
) -> dict[str, torch.Tensor]:
    """Lazily allocate fixed, CUDA-graph-safe VRAM scratch for 2-stage UVA burst-gather (~34 MiB)."""
    if pool_blocks is None:
        pool_blocks = int(os.environ.get("VLLM_QWEN4_TRELLIS_UVA_POOL_BLOCKS", "16384"))
    key = (device, num_kv_heads, compress_ratio)
    st = _UVA_SCRATCH.get(key)
    max_rows = 64
    need_rbi = max_rows * max(block_topk, 512)
    if (
        st is not None
        and st["gather_phys_blk"].numel() == pool_blocks
        and st["remap_bi"].numel() >= need_rbi
    ):
        return st

    ht_size = 65536
    st = {
        "scratch_kv": torch.empty(
            (pool_blocks, num_kv_heads, compress_ratio, 2 * TRELLIS_CACHE_BYTES),
            dtype=torch.uint8,
            device=device,
        ),
        "ht_keys": torch.empty((ht_size,), dtype=torch.int32, device=device),
        "ht_vals": torch.empty((ht_size,), dtype=torch.int32, device=device),
        "gather_phys_blk": torch.empty((pool_blocks,), dtype=torch.int32, device=device),
        "total_slots": torch.empty((1,), dtype=torch.int32, device=device),
        "remap_bi": torch.empty((need_rbi,), dtype=torch.int32, device=device),
        "remap_tail": torch.empty((max_rows,), dtype=torch.int32, device=device),
    }
    _UVA_SCRATCH[key] = st
    return st


def qsa_store_trellis_cache(
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    rows: torch.Tensor,
    *,
    do_rotate: bool = True,
) -> None:
    """Encode post-RoPE K or V rows [T, H_kv, 256] into paged trellis-kv cache [B, page, H_kv, 132]."""
    if slot_mapping.numel() == 0:
        return
    ext = _load_ext()
    st = _device_state(rows.device)
    ext.store_trellis_cache(
        cache, slot_mapping, rows, st["cb"], st["tb"], st["best"], st["scale"], do_rotate
    )


def qsa_store_trellis_kv_cache(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_rows: torch.Tensor,
    v_rows: torch.Tensor,
    *,
    do_rotate: bool = True,
) -> None:
    """Single-launch fused SMEM K+V trellis-kv encode into paged caches (VRAM or NUMA-local UVA)."""
    if slot_mapping.numel() == 0:
        return
    ext = _load_ext()
    st = _device_state(k_rows.device)
    ext.store_trellis_kv_cache(k_cache, v_cache, slot_mapping, k_rows, v_rows, st["cb"], do_rotate)


def qsa_trellis_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_ids: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    positions: torch.Tensor,
    compress_ratio: int,
    is_prefill: bool,
    out: torch.Tensor,
    output_gate: torch.Tensor,
    *,
    sm_scale: float | None = None,
    num_splits: int | None = None,
    use_uva_gather: bool | None = None,
    uva_pool_blocks: int | None = None,
) -> None:
    """Run QSA sparse paged attention over trellis-kv with fused FWHT-256 + sigmoid output gate.

    When k_cache/v_cache reside in NUMA-local pinned Host RAM (UVA), automatically runs the
    2-stage dedup + uint4 burst-gather + L2-hot VRAM attention path (100% CUDA-graph safe).
    """
    num_rows = q.shape[0]
    if num_rows == 0:
        return
    ext = _load_ext()
    st = _device_state(q.device)
    scale = float(q.shape[-1] ** -0.5) if sm_scale is None else float(sm_scale)

    if num_splits is None:
        if is_prefill or num_rows > 64:
            splits = 1
        elif num_rows <= 16:
            splits = 16
        elif num_rows <= 32:
            splits = 8
        else:
            splits = 4
    else:
        splits = max(1, int(num_splits))

    if output_gate.ndim != 3:
        output_gate = output_gate.reshape_as(q)
    if out.ndim != 3:
        out = out.view_as(q)

    do_uva = (not k_cache.is_cuda) if use_uva_gather is None else bool(use_uva_gather)

    if not do_uva:
        if splits > 1 and (
            num_rows > st["partial_o"].shape[1]
            or q.shape[1] > st["partial_o"].shape[2]
            or splits > st["partial_o"].shape[0]
        ):
            partial_o = torch.empty((splits, num_rows, q.shape[1], TRELLIS_HEAD_DIM),
                                    dtype=torch.float32, device=q.device)
            partial_lse = torch.empty((splits, num_rows, q.shape[1]),
                                      dtype=torch.float32, device=q.device)
        else:
            partial_o = st["partial_o"]
            partial_lse = st["partial_lse"]
        ext.qsa_trellis_attention(
            q, k_cache, v_cache, block_ids, block_table, token_to_req, positions,
            st["table"], output_gate, out, partial_o, partial_lse,
            int(compress_ratio), scale, splits,
        )
        return

    # 2-Stage Dedup + uint4 Burst-Gather over Cold-RAM UVA:
    # Decode/MTP batches (num_rows <= 64) run in one CUDA-graph-safe shot.
    # Large prefill chunks (e.g. T=2048) run in 64-row sub-batches to maximize dedup & L2 residency.
    num_kv_heads = int(k_cache.shape[2])
    block_topk = int(block_ids.shape[1])
    ust = _uva_scratch_state(q.device, num_kv_heads, int(compress_ratio), block_topk, pool_blocks=uva_pool_blocks)
    sub_batch = 64
    use_host_tma = is_uva_host_tma_enabled()
    for r0 in range(0, num_rows, sub_batch):
        r1 = min(r0 + sub_batch, num_rows)
        sub_n = r1 - r0
        if splits > 1 and (
            sub_n > st["partial_o"].shape[1]
            or q.shape[1] > st["partial_o"].shape[2]
            or splits > st["partial_o"].shape[0]
        ):
            partial_o = torch.empty((splits, sub_n, q.shape[1], TRELLIS_HEAD_DIM),
                                    dtype=torch.float32, device=q.device)
            partial_lse = torch.empty((splits, sub_n, q.shape[1]),
                                      dtype=torch.float32, device=q.device)
        else:
            partial_o = st["partial_o"]
            partial_lse = st["partial_lse"]
        if use_host_tma:
            ext.qsa_trellis_attention_uva(
                q[r0:r1], k_cache, v_cache, block_ids[r0:r1], block_table,
                token_to_req[r0:r1], positions[r0:r1],
                st["table"], output_gate[r0:r1], out[r0:r1], partial_o, partial_lse,
                ust["scratch_kv"], ust["ht_keys"], ust["ht_vals"],
                ust["gather_phys_blk"], ust["total_slots"],
                ust["remap_bi"], ust["remap_tail"],
                int(compress_ratio), scale, splits, True,
            )
        else:
            ext.qsa_trellis_attention_uva(
                q[r0:r1], k_cache, v_cache, block_ids[r0:r1], block_table,
                token_to_req[r0:r1], positions[r0:r1],
                st["table"], output_gate[r0:r1], out[r0:r1], partial_o, partial_lse,
                ust["scratch_kv"], ust["ht_keys"], ust["ht_vals"],
                ust["gather_phys_blk"], ust["total_slots"],
                ust["remap_bi"], ust["remap_tail"],
                int(compress_ratio), scale, splits,
            )


def decode_trellis_rows(
    cache_rows: torch.Tensor,
    *,
    do_unrotate: bool = True,
    device: torch.device | None = None,
) -> torch.Tensor:
    ext = _load_ext()
    dev = cache_rows.device if cache_rows.is_cuda else (device or torch.device("cuda"))
    st = _device_state(dev)
    return ext.decode_trellis_rows(cache_rows.contiguous(), st["table"], do_unrotate)


__all__ = [
    "TRELLIS_CACHE_BYTES",
    "TRELLIS_HEAD_DIM",
    "TRELLIS_L",
    "allocate_pinned_numa_tensor",
    "bind_cold_ram_layer",
    "build_engine_table_np",
    "decode_trellis_rows",
    "eager_map_host_2m_tensor",
    "get_uva_view_for_host_tensor",
    "is_cold_ram_enabled",
    "is_host_2m_backed",
    "is_uva_host_tma_enabled",
    "load_codebook_np",
    "qsa_store_trellis_cache",
    "qsa_store_trellis_kv_cache",
    "qsa_trellis_paged_attention",
    "register_cold_ram_layer",
    "trellis_kv_cache_full_dim",
]
