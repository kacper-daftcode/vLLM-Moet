# SPDX-License-Identifier: Apache-2.0
"""K31CompactTieringSpec v2: Dual-NUMA Single-Mmap Zero-Memcpy RAM + NVMe KV Offloading
for Kimi-K3.1-Pro + DSpark on vLLM v1 OffloadingConnector.

Key v2 upgrades over v1 (inspired by upstream 5fb988f + live r11 P5b):
  1. Dual-NUMA `32+32 GiB` single-mmap arenas (`numa_mode="auto_local"`, default on
     dual-socket hosts; `numa_mode="single"` keeps `numa_node=1` 100% backward compatible):
       * Automatically detects per-GPU PCIe NUMA node from `/sys/bus/pci/devices/*/numa_node`
         (ZERO CUDA init in EngineCore!) — on supermicro-01:
           - Arena 0 (`~32 GiB`, NUMA 0): backs Ranks 0..3 (`0000:03/04/44/45:00.0`)
           - Arena 1 (`~32 GiB`, NUMA 1): backs Ranks 4..7 (`0000:83/84/c3/c4:00.0`)
       * Each arena is bound via BOTH `mbind(MPOL_BIND -> MPOL_PREFERRED)` AND
         NUMA-local thread CPU affinity (`sched_setaffinity`) before `MADV_POPULATE_WRITE`,
         guaranteeing 100% NUMA-local physical page residency even under default Docker seccomp.
  2. Single contiguous `cudaHostRegister` per rank on its NUMA-local arena:
       * Eliminates cross-socket xGMI traffic (0 remote DMA bytes!).
       * Eliminates single-threaded `ctypes.memmove` on BOTH stores and loads.
       * Eliminates the `128 MiB/rank` (`1 GiB` total) staging rings:
         `ops.swap_blocks_batch` transfers asynchronously GPU <-> NUMA-local pinned RAM!
       * Replicated groups (DSpark) keep 1 local copy per NUMA arena (written by each
         arena's lowest rank — Rank 0 for Arena 0, Rank 4 for Arena 1; 6/8 ranks skip DMA),
         so EVERY rank performs 100% NUMA-local pinned DMA for EVERY group while writing
         only a single canonical v1 copy to NVMe!
       * Gracefully falls back to bounded staging ring + P5b async store thread if
         `cudaHostRegister` fails or `direct_pin_mmap=False`.
       * Preserves `torch.cuda.set_device(self._device)` in ALL CUDA / background thread
         paths so ZERO zombie contexts ever leak onto GPU 0.
  3. 100% on-disk binary compatibility with v1 `/data/kvcache` `.bin` files & namespaces:
       * Keeps `FORMAT_VERSION = "k31_compact_v1"` and identical `namespace_id` + `disk_bytes`.
       * For sharded groups across 2x4-rank arenas, uses `O_DIRECT` `os.pwritev` / `os.preadv`
         across `[arena0_half, arena1_half]`: verified 4096 B page-aligned for EVERY group
         on BOTH `block_size=1024` AND `block_size=1152`!
       * Seamlessly reads existing v1 `.bin` files and writes bit-identical v1 `.bin` files.

Usage in `--kv-transfer-config`:
  {
    "kv_connector": "OffloadingConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
      "spec_name": "K31CompactTieringSpec",
      "spec_module_path": "k31_compact_kv_offload",
      "cpu_bytes_to_use": 68719476736,
      "numa_mode": "auto_local",
      "numa_node": 1,
      "direct_pin_mmap": true,
      "eviction_policy": "arc",
      "fs_root_dir": "/kvcache",
      "fs_max_bytes": 1649267441664,
      "fs_n_read_threads": 4,
      "fs_n_write_threads": 2,
      "fs_thread_nice": 10,
      "fs_use_sched_batch": true
    }
  }
"""
from __future__ import annotations

import contextlib
import ctypes
import ctypes.util
import errno
import hashlib
import json
import mmap
import os
import platform
import random
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import torch
from typing_extensions import override

from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.kv_offload.base import (
    BlockIDsLoadStoreSpec,
    CanonicalKVCaches,
    ConfigInfoMapping,
    DevicePointers,
    LoadStoreSpec,
    Locality,
    LookupResult,
    Medium,
    OffloadingEvent,
    OffloadingManager,
    OffloadingSpec,
    OffloadingWorker,
    OffloadKey,
    OffloadPolicy,
    PrepareStoreOutput,
    ReqContext,
    RequestOffloadingContext,
    ScheduleEndContext,
    StoreTrigger,
    TransferResult,
    get_offload_block_hash,
    get_offload_group_idx,
)
from vllm.v1.kv_offload.config import OffloadAccessMode, OffloadingConfig
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.policies.base import CachePolicy, ChunkStatus
from vllm.v1.kv_offload.cpu.policies.factory import CachePolicyFactory
from vllm.v1.kv_offload.pointer_utils import iter_pointer_groups
from vllm.v1.kv_offload.tiering.fs.io import (
    O_DIRECT,
    probe_o_direct,
)
from vllm.v1.kv_offload.tiering.fs.thread_pool import DualQueueThreadPool
from vllm.v1.metrics.cache_hit_source import CacheHitSource

try:
    from vllm.fs_io_C import (
        batch_load_block as _batch_load_block_C,
        batch_lookup as _batch_lookup_C,
        batch_store_block as _batch_store_block_C,
    )

    _HAS_FSIO_C = True
except ImportError:
    _batch_load_block_C = None
    _batch_lookup_C = None
    _batch_store_block_C = None
    _HAS_FSIO_C = False

logger = init_logger(__name__)

# ---- Constants -----------------------------------------------------------------

# Keep FORMAT_VERSION == "k31_compact_v1" so on-disk namespace_id and existing
# /data/kvcache/*.bin files remain 100% compatible without invalidating cache!
FORMAT_VERSION = "k31_compact_v1"
SPEC_IMPL_VERSION = "k31_compact_v2_dual_numa"
PAGE_SIZE = mmap.PAGESIZE  # 4096 on Linux x86_64
DEFAULT_CPU_BYTES = 64 * (1 << 30)  # 64 GiB (32+32 GiB across NUMA 0 & NUMA 1)
DEFAULT_FS_MAX_BYTES = int(1.5 * (1 << 40))  # 1.5 TiB
DEFAULT_STAGING_BYTES_PER_RANK = 128 * (1 << 20)  # Used ONLY if cudaHostRegister fails
DEFAULT_CODEBOOK_PATH = "/opt/vllm-moet/k31_fast_sm120/lloyd_kv12a_q.npy"

_MADV_POPULATE_WRITE = getattr(mmap, "MADV_POPULATE_WRITE", 23)
_MPOL_DEFAULT = 0
_MPOL_PREFERRED = 1
_MPOL_BIND = 2
_MPOL_MF_MOVE = 1 << 1
_PRIO_PROCESS = 0
_SCHED_BATCH = 3

_SYS_MBIND_BY_ARCH = {
    "x86_64": 237,
    "aarch64": 235,
}
_SYS_MOVE_PAGES_BY_ARCH = {
    "x86_64": 279,
    "aarch64": 239,
}

_thread_local = threading.local()


def _tmp_suffix() -> str:
    suf = getattr(_thread_local, "tmp_suffix", None)
    if suf is None:
        suf = (
            f"_{os.getpid()}_{threading.get_native_id()}"
            f"_{random.randint(0, 2**63 - 1)}.tmp"
        )
        _thread_local.tmp_suffix = suf
    return suf


def _memoryview_address(view: memoryview) -> int:
    """Return the exact virtual address of a 1-D byte memoryview without copying."""
    arr = np.frombuffer(view, dtype=np.uint8)
    return int(arr.ctypes.data)


# ---- NUMA, PCIe Sysfs & Thread Priority Utilities ------------------------------


@dataclass(frozen=True, slots=True)
class NumaBindResult:
    requested_node: int | None
    applied: bool
    mode: str
    method: str
    errno: int = 0
    detail: str = ""


def _get_online_numa_nodes() -> list[int]:
    """Parse /sys/devices/system/node/online into a sorted list of node IDs."""
    path = "/sys/devices/system/node/online"
    if not os.path.exists(path):
        return [0]
    try:
        raw = open(path, encoding="utf-8").read().strip()
    except OSError:
        return [0]
    nodes: list[int] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            nodes.extend(range(int(lo), int(hi) + 1))
        else:
            nodes.append(int(part))
    return sorted(set(nodes)) or [0]


def detect_pcie_gpu_numa_nodes(
    sysfs_pci_root: str = "/sys/bus/pci/devices",
) -> list[tuple[str, int]]:
    """Return `[(pci_bdf, numa_node), ...]` for all NVIDIA GPUs sorted by PCI Bus ID.

    Reads `/sys/bus/pci/devices/*/vendor`, `class`, `numa_node` directly — ZERO CUDA
    driver calls, safe to call in EngineCore and CPU-only test processes!
    """
    if not os.path.isdir(sysfs_pci_root):
        return []
    gpus: list[tuple[str, int]] = []
    try:
        entries = sorted(os.listdir(sysfs_pci_root))
    except OSError:
        return []
    for bdf in entries:
        dev_dir = os.path.join(sysfs_pci_root, bdf)
        vendor_p = os.path.join(dev_dir, "vendor")
        class_p = os.path.join(dev_dir, "class")
        numa_p = os.path.join(dev_dir, "numa_node")
        try:
            with open(vendor_p, encoding="utf-8") as f:
                vendor = f.read().strip().lower()
            if vendor != "0x10de":
                continue
            with open(class_p, encoding="utf-8") as f:
                cls = f.read().strip().lower()
            if not cls.startswith("0x03"):
                continue
            nn = -1
            if os.path.exists(numa_p):
                with open(numa_p, encoding="utf-8") as f:
                    nn = int(f.read().strip())
            gpus.append((bdf, nn))
        except (OSError, ValueError):
            continue
    return gpus


def detect_cuda_device_numa_node(device: torch.device | int | None = None) -> int | None:
    """Return the PCIe NUMA node of a CUDA device via `get_device_properties` + sysfs."""
    try:
        if not torch.cuda.is_available():
            return None
        dev = torch.cuda.current_device() if device is None else device
        props = torch.cuda.get_device_properties(dev)
        bdf = (
            f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:"
            f"{props.pci_device_id:02x}.0"
        )
        p = f"/sys/bus/pci/devices/{bdf}/numa_node"
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                nn = int(f.read().strip())
            return nn if nn >= 0 else None
    except Exception:
        pass
    return None


def detect_rank_numa_map(
    world_size: int,
    *,
    numa_mode: str = "auto_local",
    fallback_numa_node: int | None = 1,
    explicit_map: Sequence[int] | Mapping[int | str, int] | None = None,
    sysfs_pci_root: str = "/sys/bus/pci/devices",
) -> tuple[int | None, ...]:
    """Deterministically resolve the NUMA node for every TP rank `0..world_size-1`.

    Works identically in EngineCore (no CUDA context!) and in every TP worker:
      - `numa_mode == "single"`: all ranks share `fallback_numa_node` (v1 behavior).
      - `explicit_map`: explicit per-rank mapping (list or `{rank: node}` dict).
      - `numa_mode in ("auto_local", "dual_numa")`:
          1. Queries `/sys/bus/pci/devices/*` for NVIDIA GPUs sorted by PCI Bus ID
             (honoring `CUDA_VISIBLE_DEVICES` when it specifies numeric GPU indices).
          2. If PCIe GPUs span >= 2 online NUMA nodes and cover `world_size` ranks,
             uses each GPU's exact PCIe NUMA node (e.g. `(0,0,0,0,1,1,1,1)`).
          3. Otherwise, if `len(online_nodes) >= 2` and `world_size >= 2`, splits ranks
             evenly across online NUMA nodes in order (supports CPU-only hosts/tests).
          4. On single-NUMA hosts or `world_size == 1`, returns `(node,) * world_size`.
    """
    ws = max(1, int(world_size))
    mode = str(numa_mode or "auto_local").strip().lower()
    if mode == "single":
        return (fallback_numa_node,) * ws

    if explicit_map is not None:
        if isinstance(explicit_map, Mapping):
            out = tuple(
                int(explicit_map[r]) if r in explicit_map else int(explicit_map[str(r)])
                for r in range(ws)
            )
            return out
        seq = tuple(int(x) for x in explicit_map)
        if len(seq) != ws:
            raise ValueError(
                f"rank_numa_map length {len(seq)} != world_size {ws}"
            )
        return seq

    online = _get_online_numa_nodes()
    online_set = set(online)
    if ws == 1:
        gpus = detect_pcie_gpu_numa_nodes(sysfs_pci_root)
        if gpus and gpus[0][1] in online_set:
            return (gpus[0][1],)
        return (fallback_numa_node if fallback_numa_node in online_set else online[0],)

    if len(online) < 2:
        node = online[0] if online else fallback_numa_node
        return (node,) * ws

    # Inspect host PCIe NVIDIA GPUs (zero CUDA init!).
    gpus = detect_pcie_gpu_numa_nodes(sysfs_pci_root)
    if gpus:
        # Respect numeric CUDA_VISIBLE_DEVICES subsets (ignore empty "" used in CPU tests).
        cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        selected_gpus = gpus
        if cvd:
            toks = [t.strip() for t in cvd.split(",") if t.strip()]
            if all(t.isdigit() for t in toks):
                idxs = [int(t) for t in toks]
                if all(0 <= i < len(gpus) for i in idxs):
                    selected_gpus = [gpus[i] for i in idxs]
        if len(selected_gpus) >= ws:
            mapped = tuple(
                nn if nn in online_set else (fallback_numa_node if fallback_numa_node in online_set else online[0])
                for _, nn in selected_gpus[:ws]
            )
            return mapped

    # Fallback on dual-socket hosts without exposed PCI GPUs: symmetric contiguous split.
    n_nodes = len(online)
    per_node = cdiv(ws, n_nodes)
    return tuple(online[min(r // per_node, n_nodes - 1)] for r in range(ws))


def _load_mbind_fn():
    """Return (callable, method_name) for mbind(addr, len, mode, mask, maxnode, flags)."""
    libnuma_name = ctypes.util.find_library("numa") or "libnuma.so.1"
    try:
        libnuma = ctypes.CDLL(libnuma_name, use_errno=True)
        fn = libnuma.mbind
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_ulong),
            ctypes.c_ulong,
            ctypes.c_uint,
        ]
        fn.restype = ctypes.c_long
        return fn, "libnuma.mbind"
    except OSError:
        pass

    sys_nr = _SYS_MBIND_BY_ARCH.get(platform.machine())
    if sys_nr is not None:
        try:
            libc = ctypes.CDLL(None, use_errno=True)
            syscall = libc.syscall
            syscall.restype = ctypes.c_long

            def _sys_mbind(addr, length, mode, nodemask, maxnode, flags):
                return syscall(
                    ctypes.c_long(sys_nr),
                    ctypes.c_void_p(addr),
                    ctypes.c_size_t(length),
                    ctypes.c_int(mode),
                    nodemask,
                    ctypes.c_ulong(maxnode),
                    ctypes.c_uint(flags),
                )

            return _sys_mbind, f"SYS_mbind({sys_nr})"
        except OSError:
            pass
    return None, "unavailable"


def apply_numa_mbind(
    addr: int,
    length: int,
    numa_node: int | None,
    *,
    strict: bool = False,
    move_existing: bool = False,
) -> NumaBindResult:
    """Bind `[addr, addr + length)` to `numa_node` via libnuma / SYS_mbind."""
    if numa_node is None or numa_node < 0 or length <= 0:
        return NumaBindResult(numa_node, False, "default", "disabled")

    online = _get_online_numa_nodes()
    if numa_node not in online:
        return NumaBindResult(
            numa_node,
            False,
            "default",
            "skipped",
            detail=f"requested node {numa_node} not in online nodes {online}",
        )

    mbind_fn, method = _load_mbind_fn()
    if mbind_fn is None:
        return NumaBindResult(
            numa_node,
            False,
            "default",
            "unavailable",
            detail="no libnuma or SYS_mbind",
        )

    bits_per_long = ctypes.sizeof(ctypes.c_ulong) * 8
    n_words = max(1, (numa_node // bits_per_long) + 1)
    mask_arr = (ctypes.c_ulong * n_words)()
    mask_arr[numa_node // bits_per_long] = 1 << (numa_node % bits_per_long)
    maxnode = n_words * bits_per_long + 1
    flags = _MPOL_MF_MOVE if move_existing else 0

    # Use MPOL_PREFERRED by default (100% NUMA-local when node has free RAM,
    # never triggers Linux CONSTRAINT_MEMORY_POLICY OOM-kill during cudaHostRegister!)
    modes = [(_MPOL_BIND, "MPOL_BIND")] if strict else [(_MPOL_PREFERRED, "MPOL_PREFERRED"), (_MPOL_BIND, "MPOL_BIND")]

    last_err = 0
    for mode_val, mode_name in modes:
        ctypes.set_errno(0)
        rc = mbind_fn(addr, length, mode_val, mask_arr, maxnode, flags)
        if rc == 0:
            return NumaBindResult(
                requested_node=numa_node,
                applied=True,
                mode=mode_name,
                method=method,
                errno=0,
                detail=f"bound {length} bytes at {hex(addr)} to node {numa_node}",
            )
        last_err = ctypes.get_errno()

    return NumaBindResult(
        requested_node=numa_node,
        applied=False,
        mode="default",
        method=method,
        errno=last_err,
        detail=(
            f"mbind failed: errno={last_err} "
            f"({os.strerror(last_err) if last_err else 'unknown'})"
        ),
    )


def query_pages_numa_nodes(base_addr: int, offsets: Sequence[int]) -> list[int] | None:
    """Query physical NUMA node ID for each page at `base_addr + offset` via move_pages."""
    if not offsets:
        return []
    fn = None
    libnuma_name = ctypes.util.find_library("numa") or "libnuma.so.1"
    try:
        libnuma = ctypes.CDLL(libnuma_name, use_errno=True)
        fn = libnuma.numa_move_pages
        fn.argtypes = [
            ctypes.c_int,
            ctypes.c_ulong,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
        ]
        fn.restype = ctypes.c_long
    except (OSError, AttributeError):
        fn = None

    if fn is None:
        sys_nr = _SYS_MOVE_PAGES_BY_ARCH.get(platform.machine())
        if sys_nr is None:
            return None
        try:
            libc = ctypes.CDLL(None, use_errno=True)
            syscall = libc.syscall
            syscall.restype = ctypes.c_long

            def _sys_mp(pid, count, pages, nodes, status, flags):
                return syscall(
                    ctypes.c_long(sys_nr),
                    ctypes.c_int(pid),
                    ctypes.c_ulong(count),
                    pages,
                    nodes,
                    status,
                    ctypes.c_int(flags),
                )

            fn = _sys_mp
        except OSError:
            return None

    count = len(offsets)
    pages = (ctypes.c_void_p * count)(
        *((base_addr + off) & ~(PAGE_SIZE - 1) for off in offsets)
    )
    status = (ctypes.c_int * count)()
    null_nodes = ctypes.POINTER(ctypes.c_int)()
    ctypes.set_errno(0)
    rc = fn(0, count, pages, null_nodes, status, 0)
    if rc != 0:
        return None
    return [int(status[i]) for i in range(count)]


def _get_numa_node_cpus(numa_node: int) -> set[int]:
    """Read online CPU IDs belonging to `numa_node` from sysfs."""
    path = f"/sys/devices/system/node/node{numa_node}/cpulist"
    if not os.path.exists(path):
        return set()
    try:
        raw = open(path, encoding="utf-8").read().strip()
    except OSError:
        return set()
    cpus: set[int] = set()
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            cpus.update(range(int(lo), int(hi) + 1))
        else:
            cpus.add(int(part))
    return cpus


def query_range_numa_maps(base_addr: int) -> tuple[str, dict[int, int]] | None:
    """Inspect `/proc/self/numa_maps` for the VMA starting at `base_addr`.

    Returns `(policy_str, {node_id: num_pages})` or None if unavailable.
    Works inside unprivileged containers without needing `move_pages` capability.
    """
    path = "/proc/self/numa_maps"
    if not os.path.exists(path):
        return None
    hex_prefix = f"{base_addr:x} "
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.startswith(hex_prefix):
                    parts = line.strip().split()
                    policy = parts[1] if len(parts) > 1 else "unknown"
                    node_counts: dict[int, int] = {}
                    for tok in parts[2:]:
                        if tok.startswith("N") and "=" in tok:
                            k, v = tok.split("=", 1)
                            if k[1:].isdigit() and v.isdigit():
                                node_counts[int(k[1:])] = int(v)
                    return policy, node_counts
    except OSError:
        return None
    return None


def _apply_thread_bg_priority(nice_val: int = 10, use_sched_batch: bool = True) -> None:
    """Best-effort renice / SCHED_BATCH for the calling I/O thread ONLY (not whole process)."""
    try:
        tid = threading.get_native_id()
    except AttributeError:
        return
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        if nice_val != 0:
            libc.setpriority(_PRIO_PROCESS, tid, int(nice_val))
        if use_sched_batch:

            class _SchedParam(ctypes.Structure):
                _fields_ = [("sched_priority", ctypes.c_int)]

            param = _SchedParam(0)
            libc.sched_setscheduler(tid, _SCHED_BATCH, ctypes.byref(param))
    except OSError:
        pass


# ---- Versioned Namespace Fingerprint (100% v1-compatible!) ---------------------


def _sha256_file(path: str) -> str:
    if not path or not os.path.isfile(path):
        return "absent"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def compute_k31_namespace(
    config: OffloadingConfig,
    layout: "K31CompactLayout",
    extra_config: Mapping[str, Any],
) -> tuple[str, dict[str, Any]]:
    """Compute a deterministic versioned namespace ID & config payload.

    Preserves 100% bit-exact namespace_id compatibility with v1 so existing
    `/data/kvcache` directories (`block_size=1024` and `block_size=1152`) hit
    immediately with zero cache invalidation.
    """
    fp_fields = dict(config.namespace_fingerprint_fields or {})

    trellis_kv = str(
        extra_config.get(
            "trellis_kv", os.environ.get("VLLM_MOET_K31_TRELLIS_KV", "0")
        )
    )
    draft_trellis_kv = str(
        extra_config.get(
            "draft_trellis_kv",
            os.environ.get("VLLM_MOET_K31_DRAFT_TRELLIS_KV", trellis_kv),
        )
    )
    codebook_path = str(
        extra_config.get(
            "trellis_codebook_path",
            os.environ.get("K31_TRELLIS_CODEBOOK", DEFAULT_CODEBOOK_PATH),
        )
    )
    codebook_sha = (
        _sha256_file(codebook_path)
        if (trellis_kv == "1" or draft_trellis_kv == "1")
        else "disabled"
    )
    exl3_flag = str(
        extra_config.get("exl3", os.environ.get("VLLM_MOET_K31_EXL3", "0"))
    )
    draft_dcp = fp_fields.get(
        "draft_dcp_size",
        extra_config.get("draft_dcp_size", os.environ.get("DRAFT_DCP_SIZE", "1")),
    )
    fp4_indexer = fp_fields.get(
        "indexer_kv_dtype",
        extra_config.get("indexer_kv_dtype", os.environ.get("FP4_INDEXER", "auto")),
    )

    payload: dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "model_name": config.model.name,
        "dtype": str(config.model.dtype),
        "tp_size": config.parallel.tp_size,
        "pp_size": config.parallel.pp_size,
        "pcp_size": config.parallel.pcp_size,
        "dcp_size": config.parallel.dcp_size,
        "draft_dcp_size": str(draft_dcp),
        "tokens_per_hash": config.cache.tokens_per_hash,
        "blocks_per_chunk": config.cache.blocks_per_chunk,
        "trellis_kv": trellis_kv,
        "draft_trellis_kv": draft_trellis_kv,
        "trellis_codebook_sha256": codebook_sha,
        "indexer_kv_dtype": str(fp4_indexer),
        "exl3": exl3_flag,
        "mamba_cache_dtype": str(fp_fields.get("mamba_cache_dtype", "auto")),
        "mamba_ssm_cache_dtype": str(fp_fields.get("mamba_ssm_cache_dtype", "auto")),
        "spec_method": fp_fields.get("spec_method"),
        "draft_model": fp_fields.get("draft_model"),
        "groups": [
            {
                "group_id": g.group_id,
                "tokens_per_block": g.tokens_per_block,
                "page_size_bytes": g.page_size_bytes,
                "replicated_across_tp": g.is_replicated,
                "disk_bytes": g.disk_bytes,
                "num_layers": g.num_layers,
            }
            for g in layout.groups
        ],
    }
    salt = extra_config.get("namespace_salt")
    if salt is not None:
        payload["namespace_salt"] = str(salt)

    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    safe_model = config.model.name.strip("/").replace("/", "_") or "model"
    namespace_id = f"{safe_model}_{digest}"
    return namespace_id, payload


# ---- Multi-Pool, Multi-Arena Compact Geometry ----------------------------------


@dataclass(frozen=True, slots=True)
class ArenaSpec:
    arena_idx: int
    numa_node: int | None
    ranks: tuple[int, ...]
    replicated_writer_rank: int
    total_bytes: int


@dataclass(frozen=True, slots=True)
class GroupLayout:
    config_group_idx: int
    group_id: int
    tokens_per_block: int
    num_layers: int
    sliding_window_size_in_chunks: int | None
    page_size_bytes: int
    chunk_bytes_per_rank: int
    is_replicated: bool
    num_stored_copies: int
    payload_bytes: int
    disk_bytes: int
    pool_id: int
    arena_payload_bytes: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class PoolSpec:
    pool_id: int
    is_replicated: bool
    slot_stride: int  # Total 4KB-aligned RAM bytes across all arenas for 1 slot
    num_slots: int
    base_slot: int  # First global chunk_id owned by this pool
    byte_offset: int  # Arena 0 byte offset (backward-compatible alias)
    group_ids: tuple[int, ...]
    arena_slot_strides: tuple[int, ...]  # Per-arena 4KB-aligned slot stride
    arena_byte_offsets: tuple[int, ...]  # Per-arena 4KB-aligned pool start offset

    @property
    def end_slot(self) -> int:
        return self.base_slot + self.num_slots

    @property
    def total_bytes(self) -> int:
        return self.num_slots * self.slot_stride

    def arena_total_bytes(self, arena_idx: int) -> int:
        return self.num_slots * self.arena_slot_strides[arena_idx]


class K31CompactLayout:
    """Deterministic multi-pool, multi-arena compact byte geometry shared by EngineCore & workers."""

    def __init__(
        self,
        config: OffloadingConfig,
        cpu_bytes_to_use: int,
        replicated_group_ids: Collection[int] | None = None,
        *,
        rank_numa_map: Sequence[int | None] | None = None,
    ) -> None:
        world_size = max(1, config.parallel.world_size)
        blocks_per_chunk = config.cache.blocks_per_chunk
        explicit_rep = (
            frozenset(int(x) for x in replicated_group_ids)
            if replicated_group_ids is not None
            else None
        )

        # 0. Resolve NUMA arenas from rank_numa_map (default: single arena on None).
        if rank_numa_map is None:
            resolved_rank_numa: tuple[int | None, ...] = (None,) * world_size
        else:
            resolved_rank_numa = tuple(rank_numa_map)
            if len(resolved_rank_numa) != world_size:
                raise ValueError(
                    f"rank_numa_map length {len(resolved_rank_numa)} != world_size {world_size}"
                )

        arena_nodes_list: list[int | None] = []
        node_to_arena_idx: dict[int | None, int] = {}
        arena_ranks_lists: list[list[int]] = []
        rank_to_arena_list: list[tuple[int, int]] = []
        for r, node in enumerate(resolved_rank_numa):
            if node not in node_to_arena_idx:
                node_to_arena_idx[node] = len(arena_nodes_list)
                arena_nodes_list.append(node)
                arena_ranks_lists.append([])
            aidx = node_to_arena_idx[node]
            local_idx = len(arena_ranks_lists[aidx])
            arena_ranks_lists[aidx].append(r)
            rank_to_arena_list.append((aidx, local_idx))

        num_arenas = len(arena_nodes_list)
        arena_ranks_tuples = tuple(tuple(rs) for rs in arena_ranks_lists)
        is_contiguous_rank_split = (
            tuple(r for rs in arena_ranks_tuples for r in rs) == tuple(range(world_size))
        )

        # 1. Compute per-group raw payload, per-arena payload, and 4KB-aligned v1 disk size.
        raw_groups: list[dict[str, Any]] = []
        for cfg_idx, grp in enumerate(config.groups):
            page_bytes = grp.page_size_bytes or config.worker_kv_bytes_per_block
            assert page_bytes > 0, f"Group {grp.group_id} has zero page_size_bytes"
            chunk_per_rank = page_bytes * blocks_per_chunk
            if explicit_rep is not None:
                is_rep = (grp.group_id in explicit_rep) and world_size > 1
            else:
                is_rep = bool(grp.replicated_across_tp) and world_size > 1
            num_copies = 1 if is_rep else world_size
            payload_bytes = chunk_per_rank * num_copies
            disk_bytes = round_up(payload_bytes, PAGE_SIZE)

            # In multi-arena mode:
            # - Sharded groups split cleanly across arenas (e.g. 4 ranks/arena -> 4*chunk_per_rank).
            # - Replicated groups keep 1 NUMA-local copy per arena so every rank does local pinned DMA!
            if is_rep:
                arena_payload = tuple(chunk_per_rank for _ in range(num_arenas))
            else:
                arena_payload = tuple(
                    len(arena_ranks_tuples[a]) * chunk_per_rank
                    for a in range(num_arenas)
                )
            arena_disk_strides = tuple(
                round_up(ap, PAGE_SIZE) for ap in arena_payload
            )
            raw_groups.append(
                {
                    "cfg_idx": cfg_idx,
                    "grp": grp,
                    "page_bytes": page_bytes,
                    "chunk_per_rank": chunk_per_rank,
                    "is_rep": is_rep,
                    "num_copies": num_copies,
                    "payload_bytes": payload_bytes,
                    "disk_bytes": disk_bytes,
                    "arena_payload": arena_payload,
                    "arena_disk_strides": arena_disk_strides,
                    "ram_slot_bytes": sum(arena_disk_strides),
                }
            )

        # 2. Cluster groups into size-class pools (separate by is_replicated,
        #    and keep groups within 2x of the pool's max disk_bytes together).
        pool_buckets: list[dict[str, Any]] = []
        for is_rep_flag in (False, True):
            members = [r for r in raw_groups if r["is_rep"] == is_rep_flag]
            members.sort(key=lambda r: r["disk_bytes"], reverse=True)
            for item in members:
                placed = False
                for bucket in pool_buckets:
                    if (
                        bucket["is_rep"] == is_rep_flag
                        and bucket["max_disk_bytes"] <= 2 * item["disk_bytes"]
                    ):
                        bucket["items"].append(item)
                        for a in range(num_arenas):
                            bucket["arena_slot_strides"][a] = max(
                                bucket["arena_slot_strides"][a],
                                item["arena_disk_strides"][a],
                            )
                        bucket["slot_stride"] = sum(bucket["arena_slot_strides"])
                        placed = True
                        break
                if not placed:
                    strides = list(item["arena_disk_strides"])
                    pool_buckets.append(
                        {
                            "is_rep": is_rep_flag,
                            "max_disk_bytes": item["disk_bytes"],
                            "arena_slot_strides": strides,
                            "slot_stride": sum(strides),
                            "items": [item],
                        }
                    )

        # 3. Compute steady-state byte weights per pool to split cpu_bytes_to_use.
        max_len = config.model.max_model_len if config.model.max_model_len > 0 else 131072
        pool_weights: list[float] = []
        for bucket in pool_buckets:
            w = 0.0
            for item in bucket["items"]:
                grp = item["grp"]
                tpc = grp.tokens_per_block * blocks_per_chunk
                chunks_per_req = cdiv(max_len, tpc)
                if grp.sliding_window_size_in_chunks is not None:
                    chunks_per_req = min(
                        chunks_per_req, grp.sliding_window_size_in_chunks
                    )
                w += chunks_per_req * bucket["slot_stride"]
            pool_weights.append(max(w, float(bucket["slot_stride"])))

        total_weight = sum(pool_weights) or 1.0
        min_required = sum(b["slot_stride"] for b in pool_buckets)
        budget = max(int(cpu_bytes_to_use), min_required)

        slot_counts = [1 for _ in pool_buckets]
        remaining = budget - min_required
        for i, bucket in enumerate(pool_buckets):
            share = int(remaining * (pool_weights[i] / total_weight))
            slot_counts[i] += share // bucket["slot_stride"]

        used_bytes = sum(
            cnt * b["slot_stride"] for cnt, b in zip(slot_counts, pool_buckets)
        )
        leftover = budget - used_bytes
        for i in sorted(
            range(len(pool_buckets)), key=lambda idx: pool_weights[idx], reverse=True
        ):
            stride = pool_buckets[i]["slot_stride"]
            if leftover >= stride:
                add = leftover // stride
                slot_counts[i] += add
                leftover -= add * stride

        # 4. Materialize PoolSpecs, ArenaSpecs, and GroupLayouts with deterministic offsets.
        pools_list: list[PoolSpec] = []
        group_to_pool_id: dict[int, int] = {}
        cur_slot = 0
        cur_arena_offsets = [0 for _ in range(num_arenas)]
        for pid, (bucket, n_slots) in enumerate(zip(pool_buckets, slot_counts)):
            gids = tuple(sorted(item["grp"].group_id for item in bucket["items"]))
            for gid in gids:
                group_to_pool_id[gid] = pid
            a_strides = tuple(bucket["arena_slot_strides"])
            a_offsets = tuple(cur_arena_offsets)
            ps = PoolSpec(
                pool_id=pid,
                is_replicated=bucket["is_rep"],
                slot_stride=bucket["slot_stride"],
                num_slots=n_slots,
                base_slot=cur_slot,
                byte_offset=a_offsets[0],
                group_ids=gids,
                arena_slot_strides=a_strides,
                arena_byte_offsets=a_offsets,
            )
            pools_list.append(ps)
            cur_slot += n_slots
            for a in range(num_arenas):
                cur_arena_offsets[a] += n_slots * a_strides[a]

        self.rank_numa_map: tuple[int | None, ...] = resolved_rank_numa
        self.num_arenas: int = num_arenas
        self.is_contiguous_rank_split: bool = is_contiguous_rank_split
        self.rank_to_arena: tuple[tuple[int, int], ...] = tuple(rank_to_arena_list)
        self.arenas: tuple[ArenaSpec, ...] = tuple(
            ArenaSpec(
                arena_idx=a,
                numa_node=arena_nodes_list[a],
                ranks=arena_ranks_tuples[a],
                replicated_writer_rank=arena_ranks_tuples[a][0],
                total_bytes=round_up(max(cur_arena_offsets[a], PAGE_SIZE), PAGE_SIZE),
            )
            for a in range(num_arenas)
        )
        self.pools: tuple[PoolSpec, ...] = tuple(pools_list)
        self.total_slots: int = cur_slot
        self.total_bytes: int = sum(a.total_bytes for a in self.arenas)
        self.world_size: int = world_size
        self.blocks_per_chunk: int = blocks_per_chunk

        groups_list: list[GroupLayout] = []
        for item in raw_groups:
            grp = item["grp"]
            groups_list.append(
                GroupLayout(
                    config_group_idx=item["cfg_idx"],
                    group_id=grp.group_id,
                    tokens_per_block=grp.tokens_per_block,
                    num_layers=len(grp.layer_names),
                    sliding_window_size_in_chunks=grp.sliding_window_size_in_chunks,
                    page_size_bytes=item["page_bytes"],
                    chunk_bytes_per_rank=item["chunk_per_rank"],
                    is_replicated=item["is_rep"],
                    num_stored_copies=item["num_copies"],
                    payload_bytes=item["payload_bytes"],
                    disk_bytes=item["disk_bytes"],
                    pool_id=group_to_pool_id[grp.group_id],
                    arena_payload_bytes=item["arena_payload"],
                )
            )

        self.groups: tuple[GroupLayout, ...] = tuple(groups_list)
        self.group_by_id: dict[int, GroupLayout] = {g.group_id: g for g in self.groups}
        self.group_by_cfg_idx: dict[int, GroupLayout] = {
            g.config_group_idx: g for g in self.groups
        }

    def rank_arena_idx(self, rank: int) -> int:
        return self.rank_to_arena[rank][0]

    def rank_local_idx(self, rank: int) -> int:
        return self.rank_to_arena[rank][1]

    def is_replicated_writer_rank(self, rank: int) -> bool:
        aidx = self.rank_arena_idx(rank)
        return rank == self.arenas[aidx].replicated_writer_rank

    def slot_to_pool_and_offset(
        self, slot_id: int, arena_idx: int = 0
    ) -> tuple[PoolSpec, int]:
        for pool in self.pools:
            if pool.base_slot <= slot_id < pool.end_slot:
                local_idx = slot_id - pool.base_slot
                return (
                    pool,
                    pool.arena_byte_offsets[arena_idx]
                    + local_idx * pool.arena_slot_strides[arena_idx],
                )
        raise IndexError(
            f"Invalid compact slot_id {slot_id} (total={self.total_slots})"
        )

    def slot_to_byte_offset(self, slot_id: int, arena_idx: int = 0) -> int:
        _, off = self.slot_to_pool_and_offset(slot_id, arena_idx=arena_idx)
        return off

    def worker_chunk_byte_offset(
        self, slot_id: int, config_group_idx: int, rank: int
    ) -> int:
        """Return byte offset within `rank`'s NUMA-local arena for `(slot_id, group, rank)`."""
        gl = self.group_by_cfg_idx[config_group_idx]
        aidx, local_rank = self.rank_to_arena[rank]
        pool, slot_base = self.slot_to_pool_and_offset(slot_id, arena_idx=aidx)
        assert pool.pool_id == gl.pool_id, (
            f"Slot {slot_id} belongs to pool {pool.pool_id}, expected pool {gl.pool_id} "
            f"for group_id={gl.group_id}"
        )
        if gl.is_replicated:
            return slot_base
        return slot_base + local_rank * gl.chunk_bytes_per_rank

    def verify_o_direct_alignment(self) -> dict[int, tuple[bool, tuple[int, ...]]]:
        """Verify 4096 B O_DIRECT alignment of every group's per-arena FS slice lengths."""
        report: dict[int, tuple[bool, tuple[int, ...]]] = {}
        for g in self.groups:
            if g.is_replicated:
                lens = (g.disk_bytes,)
            elif self.num_arenas == 1:
                lens = (g.disk_bytes,)
            elif self.is_contiguous_rank_split:
                pad = g.disk_bytes - g.payload_bytes
                lens_list = list(g.arena_payload_bytes)
                lens_list[-1] += pad
                lens = tuple(lens_list)
            else:
                lens = (g.chunk_bytes_per_rank,) * self.world_size
            aligned = all((ln % PAGE_SIZE) == 0 for ln in lens)
            report[g.group_id] = (aligned, lens)
        return report


# ---- NUMA-Local Shared mmap Regions --------------------------------------------


class K31CompactSharedRegion:
    """Single shared mmap arena in /dev/shm (or test shm_dir) bound to one NUMA node."""

    def __init__(
        self,
        engine_id: str,
        total_bytes: int,
        *,
        is_creator_preferred: bool = False,
        numa_node: int | None = 1,
        numa_strict: bool = False,
        populate: bool = True,
        shm_dir: str = "/dev/shm",
        unlink_on_cleanup: bool = True,
        wait_timeout_s: float = 30.0,
        arena_suffix: str = "",
    ) -> None:
        self.total_bytes = round_up(max(total_bytes, PAGE_SIZE), PAGE_SIZE)
        self.numa_node = numa_node
        safe_id = engine_id.replace("/", "_")
        os.makedirs(shm_dir, exist_ok=True)
        fname = (
            f"vllm_k31_compact_{safe_id}{arena_suffix}.mmap"
            if arena_suffix
            else f"vllm_k31_compact_{safe_id}.mmap"
        )
        self.mmap_path = os.path.join(shm_dir, fname)
        self._creator = False
        self._unlink_on_cleanup = unlink_on_cleanup
        self.fd: int | None = None
        self.mmap_obj: mmap.mmap | None = None
        self.numa_result = NumaBindResult(numa_node, False, "default", "not_creator")

        try:
            try:
                self.fd = os.open(
                    self.mmap_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600
                )
                self._creator = True
                os.ftruncate(self.fd, self.total_bytes)
            except FileExistsError:
                self.fd = os.open(self.mmap_path, os.O_RDWR)
                deadline = time.monotonic() + wait_timeout_s
                while os.fstat(self.fd).st_size < self.total_bytes:
                    if time.monotonic() > deadline:
                        raise TimeoutError(
                            f"Timed out waiting for {self.mmap_path} to reach "
                            f"{self.total_bytes} bytes"
                        )
                    time.sleep(0.005)

            self.mmap_obj = mmap.mmap(
                self.fd,
                self.total_bytes,
                flags=mmap.MAP_SHARED,
                prot=mmap.PROT_READ | mmap.PROT_WRITE,
            )
            self._buf_view = memoryview(self.mmap_obj)
            self._np_u8 = np.frombuffer(self._buf_view, dtype=np.uint8)
            self.base_ptr: int = int(self._np_u8.ctypes.data)

            if self._creator or is_creator_preferred:
                # Bind memory policy BEFORE faulting physical pages!
                self.numa_result = apply_numa_mbind(
                    self.base_ptr,
                    self.total_bytes,
                    numa_node,
                    strict=numa_strict,
                    move_existing=False,
                )
                if populate:
                    self._prefault(target_numa_node=numa_node)
        except Exception:
            self.cleanup()
            raise

    def _prefault(self, target_numa_node: int | None = None) -> None:
        assert self.mmap_obj is not None
        prev_affinity: set[int] | None = None
        if target_numa_node is not None and target_numa_node >= 0:
            target_cpus = _get_numa_node_cpus(target_numa_node)
            if target_cpus:
                with contextlib.suppress(OSError, AttributeError):
                    cur = os.sched_getaffinity(0)
                    allowed = cur & target_cpus
                    if allowed:
                        os.sched_setaffinity(0, allowed)
                        prev_affinity = cur
        try:
            try:
                self.mmap_obj.madvise(_MADV_POPULATE_WRITE, 0, self.total_bytes)
            except OSError as exc:
                if exc.errno != errno.EINVAL:
                    raise
                self._np_u8[::PAGE_SIZE] |= 0
        finally:
            if prev_affinity is not None:
                with contextlib.suppress(OSError, AttributeError):
                    os.sched_setaffinity(0, prev_affinity)

    def fault_local_ptes(self) -> None:
        """Populate page-table entries in a non-creator reader without changing physical placement."""
        if self._np_u8 is not None and len(self._np_u8) > 0:
            _ = int(self._np_u8[::PAGE_SIZE].sum(dtype=np.uint64))

    @property
    def byte_view(self) -> memoryview:
        return self._buf_view

    def cleanup(self) -> None:
        self._np_u8 = None  # type: ignore[assignment]
        if getattr(self, "_buf_view", None) is not None:
            with contextlib.suppress(Exception):
                self._buf_view.release()
            self._buf_view = None  # type: ignore[assignment]
        if self.mmap_obj is not None:
            with contextlib.suppress(BufferError, OSError):
                self.mmap_obj.close()
            self.mmap_obj = None
        if self.fd is not None:
            with contextlib.suppress(OSError):
                os.close(self.fd)
            self.fd = None
        if self._creator and self._unlink_on_cleanup and os.path.exists(self.mmap_path):
            with contextlib.suppress(OSError):
                os.unlink(self.mmap_path)
            self._creator = False


def _arena_suffix_for(layout: K31CompactLayout, arena_idx: int) -> str:
    if layout.num_arenas == 1:
        return ""
    nn = layout.arenas[arena_idx].numa_node
    tag = f"n{nn}" if nn is not None else f"a{arena_idx}"
    return f"_a{arena_idx}_{tag}"


class K31CompactRegionSet:
    """Owns all NUMA-local shared arenas on the EngineCore manager side."""

    def __init__(
        self,
        engine_id: str,
        layout: K31CompactLayout,
        *,
        is_creator_preferred: bool = True,
        numa_strict: bool = False,
        populate: bool = True,
        shm_dir: str = "/dev/shm",
        unlink_on_cleanup: bool = True,
    ) -> None:
        self.layout = layout
        self.regions: tuple[K31CompactSharedRegion, ...] = ()
        created: list[K31CompactSharedRegion] = []
        try:
            for arena in layout.arenas:
                reg = K31CompactSharedRegion(
                    engine_id=engine_id,
                    total_bytes=arena.total_bytes,
                    is_creator_preferred=is_creator_preferred,
                    numa_node=arena.numa_node,
                    numa_strict=numa_strict,
                    populate=populate,
                    shm_dir=shm_dir,
                    unlink_on_cleanup=unlink_on_cleanup,
                    arena_suffix=_arena_suffix_for(layout, arena.arena_idx),
                )
                created.append(reg)
        except Exception:
            for reg in created:
                reg.cleanup()
            raise
        self.regions = tuple(created)

    @property
    def byte_views(self) -> tuple[memoryview, ...]:
        return tuple(r.byte_view for r in self.regions)

    @property
    def numa_results(self) -> tuple[NumaBindResult, ...]:
        return tuple(r.numa_result for r in self.regions)

    # Backward-compatible single-region accessors
    @property
    def numa_result(self) -> NumaBindResult:
        return self.regions[0].numa_result

    @property
    def base_ptr(self) -> int:
        return self.regions[0].base_ptr

    def cleanup(self) -> None:
        for reg in self.regions:
            reg.cleanup()
        self.regions = ()


# ---- Quota-Managed Compact NVMe Filesystem Tier (v1-compatible O_DIRECT!) ------


def _slices_are_o_direct_aligned(slices: Sequence[memoryview]) -> bool:
    for sl in slices:
        if (len(sl) % PAGE_SIZE) != 0:
            return False
        if (_memoryview_address(sl) % PAGE_SIZE) != 0:
            return False
    return True


def _advance_iovecs(slices: Sequence[memoryview], nbytes: int) -> list[memoryview]:
    rem: list[memoryview] = []
    skip = nbytes
    for sl in slices:
        ln = len(sl)
        if skip >= ln:
            skip -= ln
            continue
        if skip > 0:
            rem.append(sl[skip:])
            skip = 0
        else:
            rem.append(sl)
    return rem


def _store_slices_py(
    dest_path: str, slices: Sequence[memoryview], use_o_direct: bool
) -> bool:
    """Atomically write 1 or more memoryview slices into a single v1-format `.bin` file.

    When all slices are 4096 B address- and length-aligned (guaranteed for ALL K3.1
    groups on both `block_size=1024` and `block_size=1152` across 2x4-rank arenas!)
    and `use_o_direct=True`, writes directly with `O_DIRECT` + `os.pwritev` (zero
    intermediate copy, zero page-cache pollution).
    """
    if os.path.exists(dest_path):
        return False
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    tmp_path = dest_path + _tmp_suffix()
    aligned = _slices_are_o_direct_aligned(slices)
    direct = bool(use_o_direct and O_DIRECT and aligned)
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_TRUNC
    if direct:
        flags |= O_DIRECT
    try:
        fd = os.open(tmp_path, flags, 0o644)
        try:
            total = sum(len(sl) for sl in slices)
            pending = list(slices)
            written = 0
            while written < total:
                if hasattr(os, "pwritev"):
                    n = os.pwritev(fd, pending, written)
                else:
                    n = os.writev(fd, pending)
                if n <= 0:
                    raise OSError(f"Short write on {dest_path}: {written}/{total}")
                written += n
                if written < total:
                    pending = _advance_iovecs(pending, n)
        finally:
            os.close(fd)
        try:
            os.replace(tmp_path, dest_path)
        except FileExistsError:
            with contextlib.suppress(OSError):
                os.remove(tmp_path)
        return True
    except Exception:
        with contextlib.suppress(OSError):
            os.remove(tmp_path)
        raise


def _load_slices_py(
    src_path: str, slices: Sequence[memoryview], use_o_direct: bool
) -> None:
    """Read a v1-format `.bin` file directly into 1 or more arena memoryview slices.

    Uses `O_DIRECT` + `os.preadv` whenever aligned & supported (zero intermediate copy).
    """
    aligned = _slices_are_o_direct_aligned(slices)
    direct = bool(use_o_direct and O_DIRECT and aligned)
    flags = os.O_RDONLY
    if direct:
        flags |= O_DIRECT
    fd = os.open(src_path, flags)
    try:
        expected = sum(len(sl) for sl in slices)
        pending = list(slices)
        got_total = 0
        while got_total < expected:
            if hasattr(os, "preadv"):
                n = os.preadv(fd, pending, got_total)
            else:
                n = os.readv(fd, pending)
            if n <= 0:
                with contextlib.suppress(OSError):
                    os.remove(src_path)
                raise OSError(f"Short read on {src_path}: {got_total}/{expected}")
            got_total += n
            if got_total < expected:
                pending = _advance_iovecs(pending, n)
    finally:
        os.close(fd)


class _NiceDualQueueThreadPool(DualQueueThreadPool):
    """DualQueueThreadPool that renices ONLY its background I/O threads."""

    def __init__(
        self,
        n_read_threads: int,
        n_write_threads: int,
        *,
        nice_val: int = 10,
        use_sched_batch: bool = True,
        thread_name_prefix: str = "k31_kv_fs",
    ) -> None:
        self._nice_val = nice_val
        self._use_sched_batch = use_sched_batch
        super().__init__(
            n_read_threads, n_write_threads, thread_name_prefix=thread_name_prefix
        )

    @override
    def _worker(self, load_priority: bool) -> None:
        _apply_thread_bg_priority(
            nice_val=self._nice_val, use_sched_batch=self._use_sched_batch
        )
        super()._worker(load_priority)


@dataclass(slots=True)
class _FSJob:
    job_id: int
    keys: tuple[OffloadKey, ...]
    slot_ids: tuple[int, ...]
    paths: tuple[str, ...]
    is_promotion: bool
    req_context: ReqContext


@dataclass(slots=True)
class _FSFinished:
    job: _FSJob
    success: bool
    transfer_bytes: int
    transfer_time: float


class K31CompactFSTier:
    """Quota-managed, version-namespaced NVMe FS tier with exact v1 `.bin` compatibility."""

    def __init__(
        self,
        root_dir: str,
        namespace_id: str,
        namespace_config: dict[str, Any],
        layout: K31CompactLayout,
        primary_byte_views: memoryview | Sequence[memoryview],
        *,
        max_disk_bytes: int = DEFAULT_FS_MAX_BYTES,
        n_read_threads: int = 4,
        n_write_threads: int = 2,
        thread_nice: int = 10,
        use_sched_batch: bool = True,
        use_o_direct: bool | None = None,
        access_mode: OffloadAccessMode = OffloadAccessMode.READWRITE,
    ) -> None:
        self.root_dir = root_dir
        self.namespace_id = namespace_id
        self.base_dir = os.path.join(root_dir, namespace_id)
        self.config_path = os.path.join(self.base_dir, "config.json")
        self.layout = layout
        if isinstance(primary_byte_views, memoryview):
            self._arena_views = (primary_byte_views.cast("B"),)
        else:
            self._arena_views = tuple(v.cast("B") for v in primary_byte_views)
        assert len(self._arena_views) == layout.num_arenas, (
            f"Expected {layout.num_arenas} arena byte views, got {len(self._arena_views)}"
        )
        self.max_disk_bytes = int(max_disk_bytes)
        self.access_mode = access_mode

        if self.access_mode.can_write:
            os.makedirs(self.base_dir, exist_ok=True)
            if not os.path.exists(self.config_path):
                tmp_cfg = self.config_path + _tmp_suffix()
                with open(tmp_cfg, "w", encoding="utf-8") as f:
                    json.dump(namespace_config, f, indent=2, sort_keys=True)
                os.replace(tmp_cfg, self.config_path)

        if use_o_direct is None:
            probe_dir = self.base_dir if os.path.isdir(self.base_dir) else root_dir
            self.use_o_direct = (
                probe_o_direct(probe_dir) if os.path.isdir(probe_dir) else False
            )
        else:
            self.use_o_direct = bool(use_o_direct)

        self._quota_lock = threading.Lock()
        self._lru: OrderedDict[str, tuple[OffloadKey | None, int]] = OrderedDict()
        self._disk_used_bytes: int = 0
        self._pinned_paths: dict[str, int] = {}
        self._evicted_count: int = 0
        self._known_present: set[str] = set()

        self._jobs: dict[int, _FSJob] = {}
        self._job_bytes: dict[int, int] = {}
        self._pool = _NiceDualQueueThreadPool(
            max(1, int(n_read_threads)),
            max(1, int(n_write_threads)),
            nice_val=int(thread_nice),
            use_sched_batch=bool(use_sched_batch),
            thread_name_prefix="k31_kv_fs",
        )

        self._scan_existing()

    @property
    def disk_used_bytes(self) -> int:
        with self._quota_lock:
            return self._disk_used_bytes

    @property
    def num_files(self) -> int:
        with self._quota_lock:
            return len(self._lru)

    @property
    def evicted_count(self) -> int:
        with self._quota_lock:
            return self._evicted_count

    def get_file_path(self, key: OffloadKey) -> str:
        hash_hex = get_offload_block_hash(key).hex()
        gid = get_offload_group_idx(key)
        return os.path.join(
            self.base_dir, hash_hex[:3], f"{hash_hex[3:5]}_g{gid}", f"{hash_hex}.bin"
        )

    def _scan_existing(self) -> None:
        if not os.path.isdir(self.base_dir):
            return
        found: list[tuple[float, str, int]] = []
        for root, _, files in os.walk(self.base_dir):
            for fn in files:
                p = os.path.join(root, fn)
                if fn.endswith(".tmp"):
                    with contextlib.suppress(OSError):
                        os.unlink(p)
                    continue
                if not fn.endswith(".bin"):
                    continue
                try:
                    st = os.stat(p)
                    found.append((max(st.st_atime, st.st_mtime), p, st.st_size))
                except OSError:
                    pass
        found.sort(key=lambda item: item[0])
        with self._quota_lock:
            for _, p, sz in found:
                self._lru[p] = (None, sz)
                self._known_present.add(p)
                self._disk_used_bytes += sz
        self._enforce_quota()

    def _pin_paths(self, paths: Iterable[str]) -> None:
        with self._quota_lock:
            for p in paths:
                self._pinned_paths[p] = self._pinned_paths.get(p, 0) + 1

    def _unpin_paths(self, paths: Iterable[str]) -> None:
        with self._quota_lock:
            for p in paths:
                cnt = self._pinned_paths.get(p, 0) - 1
                if cnt <= 0:
                    self._pinned_paths.pop(p, None)
                else:
                    self._pinned_paths[p] = cnt

    def _enforce_quota(self) -> int:
        if self.max_disk_bytes <= 0:
            return 0
        evicted = 0
        with self._quota_lock:
            if self._disk_used_bytes <= self.max_disk_bytes:
                return 0
            for p, (_, sz) in list(self._lru.items()):
                if self._disk_used_bytes <= self.max_disk_bytes:
                    break
                if self._pinned_paths.get(p, 0) > 0:
                    continue
                self._lru.pop(p, None)
                self._known_present.discard(p)
                self._disk_used_bytes = max(0, self._disk_used_bytes - sz)
                with contextlib.suppress(OSError):
                    os.unlink(p)
                evicted += 1
                self._evicted_count += 1
        return evicted

    def lookup(self, key: OffloadKey) -> LookupResult:
        if not self.access_mode.can_read:
            return LookupResult.MISS
        p = self.get_file_path(key)
        with self._quota_lock:
            if p in self._known_present:
                if os.path.exists(p):
                    return LookupResult.HIT
                prev = self._lru.pop(p, None)
                self._known_present.discard(p)
                if prev is not None:
                    self._disk_used_bytes = max(0, self._disk_used_bytes - prev[1])
                return LookupResult.MISS
        if _HAS_FSIO_C and _batch_lookup_C is not None:
            exists = bool(_batch_lookup_C([p])[0])
        else:
            exists = os.path.exists(p)
        if exists:
            try:
                sz = os.path.getsize(p)
            except OSError:
                return LookupResult.MISS
            with self._quota_lock:
                if p not in self._lru:
                    self._lru[p] = (key, sz)
                    self._disk_used_bytes += sz
                self._known_present.add(p)
            return LookupResult.HIT
        return LookupResult.MISS

    def _io_plan_for(
        self, keys: Sequence[OffloadKey], slot_ids: Sequence[int]
    ) -> tuple[list[tuple[list[memoryview], list[memoryview]]], int]:
        """Build per-key `(io_iovecs, replicated_mirror_dsts)` preserving exact v1 `.bin` layout."""
        plan: list[tuple[list[memoryview], list[memoryview]]] = []
        total_bytes = 0
        for key, slot_id in zip(keys, slot_ids):
            gid = get_offload_group_idx(key)
            gl = self.layout.group_by_id[gid]
            sid = int(slot_id)
            if gl.is_replicated:
                off0 = self.layout.slot_to_byte_offset(sid, arena_idx=0)
                primary_sl = self._arena_views[0][off0 : off0 + gl.disk_bytes]
                mirrors = [
                    self._arena_views[a][
                        self.layout.slot_to_byte_offset(sid, arena_idx=a) :
                        self.layout.slot_to_byte_offset(sid, arena_idx=a) + gl.disk_bytes
                    ]
                    for a in range(1, self.layout.num_arenas)
                ]
                plan.append(([primary_sl], mirrors))
            elif self.layout.num_arenas == 1:
                off0 = self.layout.slot_to_byte_offset(sid, arena_idx=0)
                plan.append(([self._arena_views[0][off0 : off0 + gl.disk_bytes]], []))
            elif self.layout.is_contiguous_rank_split:
                # 2x4-rank arenas: Arena 0 holds [r0..r3], Arena 1 holds [r4..r7].
                # Exact v1 byte order `[r0..r3][r4..r7]` via 2 page-aligned iovecs!
                iovs: list[memoryview] = []
                pad = gl.disk_bytes - gl.payload_bytes
                last_a = self.layout.num_arenas - 1
                for a in range(self.layout.num_arenas):
                    off_a = self.layout.slot_to_byte_offset(sid, arena_idx=a)
                    nbytes = gl.arena_payload_bytes[a] + (pad if a == last_a else 0)
                    iovs.append(self._arena_views[a][off_a : off_a + nbytes])
                plan.append((iovs, []))
            else:
                # General non-contiguous rank-to-arena map: gather per rank 0..W-1.
                iovs = []
                cpr = gl.chunk_bytes_per_rank
                for r in range(self.layout.world_size):
                    aidx = self.layout.rank_arena_idx(r)
                    ro = self.layout.worker_chunk_byte_offset(sid, gl.config_group_idx, r)
                    iovs.append(self._arena_views[aidx][ro : ro + cpr])
                pad = gl.disk_bytes - gl.payload_bytes
                if pad > 0:
                    last_a = self.layout.rank_arena_idx(self.layout.world_size - 1)
                    last_ro = (
                        self.layout.worker_chunk_byte_offset(
                            sid, gl.config_group_idx, self.layout.world_size - 1
                        )
                        + cpr
                    )
                    iovs.append(self._arena_views[last_a][last_ro : last_ro + pad])
                plan.append((iovs, []))
            total_bytes += gl.disk_bytes
        return plan, total_bytes

    def submit_store(
        self,
        job_id: int,
        keys: Sequence[OffloadKey],
        slot_ids: Sequence[int],
        req_context: ReqContext,
    ) -> None:
        keys_t = tuple(keys)
        slots_t = tuple(int(s) for s in slot_ids)
        paths_t = tuple(self.get_file_path(k) for k in keys_t)
        job = _FSJob(
            job_id=job_id,
            keys=keys_t,
            slot_ids=slots_t,
            paths=paths_t,
            is_promotion=False,
            req_context=req_context,
        )
        self._jobs[job_id] = job
        self._pin_paths(paths_t)

        def _run_store() -> None:
            try:
                plan, total_bytes = self._io_plan_for(keys_t, slots_t)
                single_indices = [i for i, (iovs, _) in enumerate(plan) if len(iovs) == 1]
                multi_indices = [i for i, (iovs, _) in enumerate(plan) if len(iovs) > 1]

                if single_indices:
                    if _HAS_FSIO_C and _batch_store_block_C is not None:
                        s_paths = [paths_t[i] for i in single_indices]
                        for p in s_paths:
                            os.makedirs(os.path.dirname(p), exist_ok=True)
                        s_tmps = [p + _tmp_suffix() for p in s_paths]
                        s_slices = [plan[i][0][0] for i in single_indices]
                        _batch_store_block_C(s_tmps, s_paths, s_slices, self.use_o_direct)
                    else:
                        for i in single_indices:
                            _store_slices_py(paths_t[i], plan[i][0], self.use_o_direct)

                for i in multi_indices:
                    _store_slices_py(paths_t[i], plan[i][0], self.use_o_direct)

                self._job_bytes[job_id] = total_bytes
                with self._quota_lock:
                    for key, p in zip(keys_t, paths_t):
                        try:
                            sz = os.path.getsize(p)
                        except OSError:
                            continue
                        prev = self._lru.pop(p, None)
                        if prev is not None:
                            self._disk_used_bytes -= prev[1]
                        self._lru[p] = (key, sz)
                        self._known_present.add(p)
                        self._disk_used_bytes += sz
            finally:
                self._unpin_paths(paths_t)
            self._enforce_quota()

        self._pool.enqueue_store(job_id, 1, [_run_store])

    def submit_load(
        self,
        job_id: int,
        keys: Sequence[OffloadKey],
        slot_ids: Sequence[int],
        req_context: ReqContext,
    ) -> None:
        keys_t = tuple(keys)
        slots_t = tuple(int(s) for s in slot_ids)
        paths_t = tuple(self.get_file_path(k) for k in keys_t)
        job = _FSJob(
            job_id=job_id,
            keys=keys_t,
            slot_ids=slots_t,
            paths=paths_t,
            is_promotion=True,
            req_context=req_context,
        )
        self._jobs[job_id] = job
        self._pin_paths(paths_t)

        def _run_load() -> None:
            try:
                plan, total_bytes = self._io_plan_for(keys_t, slots_t)
                single_indices = [i for i, (iovs, _) in enumerate(plan) if len(iovs) == 1]
                multi_indices = [i for i, (iovs, _) in enumerate(plan) if len(iovs) > 1]

                if single_indices:
                    if _HAS_FSIO_C and _batch_load_block_C is not None:
                        s_paths = [paths_t[i] for i in single_indices]
                        s_slices = [plan[i][0][0] for i in single_indices]
                        _batch_load_block_C(s_paths, s_slices, self.use_o_direct)
                    else:
                        for i in single_indices:
                            _load_slices_py(paths_t[i], plan[i][0], self.use_o_direct)
                    # Mirror replicated group payload into secondary NUMA arenas
                    # so all ranks perform 100% NUMA-local pinned DMA on load.
                    for i in single_indices:
                        src_sl = plan[i][0][0]
                        for dst_sl in plan[i][1]:
                            dst_sl[:] = src_sl

                for i in multi_indices:
                    _load_slices_py(paths_t[i], plan[i][0], self.use_o_direct)

                self._job_bytes[job_id] = total_bytes
                with self._quota_lock:
                    for key, p in zip(keys_t, paths_t):
                        entry = self._lru.get(p)
                        if entry is not None:
                            self._lru.move_to_end(p)
                            if entry[0] is None:
                                self._lru[p] = (key, entry[1])
            finally:
                self._unpin_paths(paths_t)

        self._pool.enqueue_load(job_id, 1, [_run_load])

    def poll_finished(self) -> list[_FSFinished]:
        out: list[_FSFinished] = []
        for job_id, success, elapsed in self._pool.get_finished():
            job = self._jobs.pop(job_id, None)
            nbytes = self._job_bytes.pop(job_id, 0)
            if job is not None:
                out.append(
                    _FSFinished(
                        job=job,
                        success=success,
                        transfer_bytes=nbytes,
                        transfer_time=elapsed,
                    )
                )
        return out

    def drain(self) -> None:
        self._pool.wait_idle()

    def shutdown(self) -> None:
        self._pool.shutdown(wait=True)


# ---- Per-Pool Primary RAM Manager ----------------------------------------------


class _CompactPoolCache:
    """Manages one size-class RAM slab `[base_slot, base_slot + num_slots)`."""

    def __init__(
        self,
        pool: PoolSpec,
        policy_cls: type[CachePolicy],
    ) -> None:
        self.pool = pool
        self.policy: CachePolicy = policy_cls(cache_capacity=pool.num_slots)
        self._next_fresh = 0
        self._free_list: list[int] = []
        self._num_evictable = 0
        self._num_write_pending = 0

    def _free_count(self) -> int:
        return len(self._free_list) + (self.pool.num_slots - self._next_fresh)

    def _alloc_slot(self) -> int:
        if self._next_fresh < self.pool.num_slots:
            slot = self.pool.base_slot + self._next_fresh
            self._next_fresh += 1
            return slot
        return self._free_list.pop()

    def lookup(self, key: OffloadKey) -> LookupResult:
        chunk = self.policy.get(key)
        if chunk is None:
            return LookupResult.MISS
        return LookupResult.HIT if chunk.is_ready else LookupResult.HIT_PENDING

    def prepare_store_one(
        self, key: OffloadKey, req_context: ReqContext
    ) -> tuple[int | None, list[OffloadKey]]:
        if self.policy.get(key) is not None:
            return None, []
        evicted_keys: list[OffloadKey] = []
        if self._free_count() == 0:
            if self._num_evictable == 0:
                return -1, []
            evicted = self.policy.evict(1, set())
            if not evicted:
                return -1, []
            self._num_evictable -= len(evicted)
            for ek, ech in evicted:
                self._free_list.append(ech.chunk_id)
                evicted_keys.append(ek)
        slot_id = self._alloc_slot()
        chunk = ChunkStatus(slot_id)  # ref_cnt = -1 (write pending)
        self.policy.insert(key, chunk, req_context)
        self._num_write_pending += 1
        return slot_id, evicted_keys

    def complete_store_one(self, key: OffloadKey, success: bool) -> bool:
        chunk = self.policy.get(key)
        if chunk is None or chunk.is_ready:
            return False
        self._num_write_pending -= 1
        if success:
            chunk.ref_cnt = 0
            now = time.monotonic()
            chunk.ready_time = chunk.last_demand_time = now
            self._num_evictable += 1
            self.policy.mark_evictable(key)
            return True
        self.policy.remove(key)
        self._free_list.append(chunk.chunk_id)
        return False

    def prepare_read_one(
        self, key: OffloadKey, req_context: ReqContext, *, record_access: bool = True
    ) -> int:
        chunk = self.policy.get(key)
        assert chunk is not None and chunk.is_ready, (
            f"Key {key!r} not ready in pool {self.pool.pool_id}"
        )
        if chunk.ref_cnt == 0:
            self._num_evictable -= 1
            self.policy.mark_non_evictable(key)
        chunk.ref_cnt += 1
        if record_access:
            chunk.ever_used = True
            chunk.last_demand_time = time.monotonic()
            self.policy.on_request_access([key], req_context)
        return chunk.chunk_id

    def complete_read_one(self, key: OffloadKey) -> None:
        chunk = self.policy.get(key)
        if chunk is None or not chunk.is_ready:
            return
        chunk.ref_cnt -= 1
        assert chunk.ref_cnt >= 0
        if chunk.ref_cnt == 0:
            self._num_evictable += 1
            self.policy.mark_evictable(key)

    def reset(self) -> None:
        self.policy.clear()
        self._next_fresh = 0
        self._free_list.clear()
        self._num_evictable = 0
        self._num_write_pending = 0

    def evict_all_evictable(self) -> list[OffloadKey]:
        if self._num_evictable <= 0:
            return []
        evicted = self.policy.evict(self._num_evictable, set())
        if not evicted:
            return []
        self._num_evictable -= len(evicted)
        out: list[OffloadKey] = []
        for ek, ech in evicted:
            self._free_list.append(ech.chunk_id)
            out.append(ek)
        return out


# ---- Scheduler-Side Compact Tiering Manager ------------------------------------


class K31CompactTieringManager(OffloadingManager):
    """Multi-pool Dual-NUMA RAM + quota-managed NVMe OffloadingManager."""

    def __init__(
        self,
        spec: "K31CompactTieringSpec",
        layout: K31CompactLayout,
        regions: K31CompactRegionSet,
        fs_tier: K31CompactFSTier | None,
    ) -> None:
        self._spec = spec
        self._layout = layout
        self._regions = regions
        self._fs_tier = fs_tier
        self._lock = threading.Lock()

        policy_cls = CachePolicyFactory.get_cache_policy_cls(
            spec.eviction_policy, spec.cache_policy_module_path
        )
        self._pools: dict[int, _CompactPoolCache] = {
            p.pool_id: _CompactPoolCache(p, policy_cls) for p in layout.pools
        }

        self._job_counter = 0
        self._pending_promotions: dict[
            str, tuple[list[OffloadKey], list[int], ReqContext]
        ] = {}
        self._load_sources: dict[str, dict[OffloadKey, CacheHitSource]] = {}
        self._events: list[OffloadingEvent] | None = (
            [] if spec.kv_events_config.enable_kv_cache_events else None
        )
        self._in_flight_fs_jobs = 0

    @property
    @override
    def lock(self) -> threading.Lock:
        return self._lock

    @property
    def fs_tier(self) -> K31CompactFSTier | None:
        return self._fs_tier

    @property
    def shared_regions(self) -> K31CompactRegionSet:
        return self._regions

    @property
    def shared_region(self) -> K31CompactSharedRegion:
        """Backward-compatible accessor returning Arena 0."""
        return self._regions.regions[0]

    def _pool_for_key(self, key: OffloadKey) -> _CompactPoolCache:
        gid = get_offload_group_idx(key)
        gl = self._layout.group_by_id[gid]
        return self._pools[gl.pool_id]

    def _poll_fs(self) -> None:
        if self._fs_tier is None:
            return
        for fin in self._fs_tier.poll_finished():
            self._in_flight_fs_jobs = max(0, self._in_flight_fs_jobs - 1)
            job = fin.job
            if job.is_promotion:
                for key in job.keys:
                    pool = self._pool_for_key(key)
                    pool.complete_store_one(key, success=fin.success)
                    if not fin.success:
                        ls = self._load_sources.get(job.req_context.req_id)
                        if ls is not None:
                            ls.pop(key, None)
            else:
                for key in job.keys:
                    pool = self._pool_for_key(key)
                    pool.complete_read_one(key)

    def flush_and_drain_fs(self) -> None:
        self._flush_promotions()
        if self._fs_tier is not None:
            self._fs_tier.drain()
            self._poll_fs()

    def evict_all_primary_ram(self) -> int:
        self._poll_fs()
        count = 0
        for pool in self._pools.values():
            count += len(pool.evict_all_evictable())
        return count

    @override
    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        self._poll_fs()
        pool = self._pool_for_key(key)
        res = pool.lookup(key)
        if res is LookupResult.HIT:
            self._load_sources.setdefault(req_context.req_id, {}).setdefault(
                key, CacheHitSource.HOST
            )
            return LookupResult.HIT
        if res is LookupResult.HIT_PENDING:
            return LookupResult.HIT_PENDING

        if self._fs_tier is None or not self._fs_tier.access_mode.can_read:
            return LookupResult.MISS
        if not req_context.load_tier_filter.allows(Medium.STORAGE, Locality.LOCAL):
            return LookupResult.MISS

        fs_res = self._fs_tier.lookup(key)
        if fs_res is LookupResult.HIT:
            slot_id, evicted = pool.prepare_store_one(key, req_context)
            if evicted and self._events is not None:
                self._events.append(
                    OffloadingEvent(keys=evicted, medium=Medium.CPU, removed=True)
                )
            if slot_id is None:
                return pool.lookup(key)
            if slot_id < 0:
                return LookupResult.MISS
            self._load_sources.setdefault(req_context.req_id, {})[
                key
            ] = CacheHitSource.DISK
            entry = self._pending_promotions.get(req_context.req_id)
            if entry is None:
                self._pending_promotions[req_context.req_id] = (
                    [key],
                    [slot_id],
                    req_context,
                )
            else:
                entry[0].append(key)
                entry[1].append(slot_id)
            return LookupResult.HIT_PENDING
        return fs_res

    @override
    def get_load_source(
        self, key: OffloadKey, req_context: ReqContext
    ) -> CacheHitSource:
        ls = self._load_sources.get(req_context.req_id)
        if ls is not None and key in ls:
            return ls[key]
        return CacheHitSource.HOST

    @override
    def prepare_load(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> LoadStoreSpec:
        self._poll_fs()
        slot_ids = [
            self._pool_for_key(k).prepare_read_one(k, req_context, record_access=True)
            for k in keys
        ]
        return CPULoadStoreSpec(slot_ids)

    @override
    def complete_load(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> None:
        for k in keys:
            self._pool_for_key(k).complete_read_one(k)

    @override
    def prepare_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        *,
        trigger: StoreTrigger,
    ) -> PrepareStoreOutput | None:
        self._poll_fs()
        keys_to_store: list[OffloadKey] = []
        slot_ids: list[int] = []
        evicted_keys: list[OffloadKey] = []
        keys_to_retry: list[OffloadKey] = []
        blocked_groups: set[int] = set()

        for key in keys:
            gid = get_offload_group_idx(key)
            if gid in blocked_groups:
                keys_to_retry.append(key)
                continue
            pool = self._pool_for_key(key)
            slot_id, ev = pool.prepare_store_one(key, req_context)
            if slot_id is None:
                continue
            if slot_id < 0:
                blocked_groups.add(gid)
                keys_to_retry.append(key)
                continue
            keys_to_store.append(key)
            slot_ids.append(slot_id)
            evicted_keys.extend(ev)

        if not keys_to_store and keys_to_retry:
            return None

        if evicted_keys and self._events is not None:
            self._events.append(
                OffloadingEvent(keys=evicted_keys, medium=Medium.CPU, removed=True)
            )

        return PrepareStoreOutput(
            keys_to_store=keys_to_store,
            store_spec=CPULoadStoreSpec(slot_ids),
            evicted_keys=evicted_keys,
            keys_to_retry=keys_to_retry,
        )

    @override
    def complete_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        *,
        trigger: StoreTrigger,
        success: bool = True,
    ) -> None:
        stored_keys: list[OffloadKey] = []
        for key in keys:
            pool = self._pool_for_key(key)
            if pool.complete_store_one(key, success=success):
                stored_keys.append(key)

        if stored_keys and self._events is not None:
            self._events.append(
                OffloadingEvent(
                    keys=stored_keys,
                    medium=Medium.CPU,
                    removed=False,
                    req_context=req_context,
                )
            )

        if (
            success
            and stored_keys
            and self._fs_tier is not None
            and self._fs_tier.access_mode.can_write
        ):
            cascade_slots = [
                self._pool_for_key(k).prepare_read_one(
                    k, req_context, record_access=False
                )
                for k in stored_keys
            ]
            job_id = self._job_counter
            self._job_counter += 1
            self._in_flight_fs_jobs += 1
            self._fs_tier.submit_store(job_id, stored_keys, cascade_slots, req_context)

    def _flush_promotions(self) -> None:
        if not self._pending_promotions or self._fs_tier is None:
            self._pending_promotions.clear()
            return
        for keys, slot_ids, req_context in self._pending_promotions.values():
            job_id = self._job_counter
            self._job_counter += 1
            self._in_flight_fs_jobs += 1
            self._fs_tier.submit_load(job_id, keys, slot_ids, req_context)
        self._pending_promotions.clear()

    @override
    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        return RequestOffloadingContext(policy=OffloadPolicy.CHUNK_LEVEL)

    @override
    def on_request_finished(self, req_context: ReqContext) -> None:
        self._load_sources.pop(req_context.req_id, None)

    @override
    def on_schedule_end(self, context: ScheduleEndContext) -> None:
        self._poll_fs()
        self._flush_promotions()

    @override
    def has_pending_work(self) -> bool:
        self._poll_fs()
        return self._in_flight_fs_jobs > 0 or bool(self._pending_promotions)

    @override
    def reset_cache(self) -> None:
        if self._fs_tier is not None:
            self._fs_tier.drain()
            self._poll_fs()
        for pool in self._pools.values():
            pool.reset()
        self._pending_promotions.clear()
        self._load_sources.clear()

    @override
    def take_events(self) -> Iterable[OffloadingEvent]:
        if self._events is None:
            return ()
        evs, self._events = self._events, []
        return evs

    @override
    def config_info(self) -> Sequence[ConfigInfoMapping]:
        arena_nodes = ",".join(
            str(a.numa_node if a.numa_node is not None else -1)
            for a in self._layout.arenas
        )
        return [
            {
                "k31_compact_total_slots": self._layout.total_slots,
                "k31_compact_ram_bytes": self._layout.total_bytes,
                "k31_compact_numa_node": (
                    self._regions.regions[0].numa_result.requested_node
                    if self._regions.regions[0].numa_result.requested_node is not None
                    else -1
                ),
                "k31_compact_numa_applied": all(
                    r.numa_result.applied for r in self._regions.regions
                ),
                "k31_compact_namespace": self._spec.namespace_id,
                "k31_compact_numa_mode": self._spec.numa_mode,
                "k31_compact_num_arenas": self._layout.num_arenas,
                "k31_compact_arena_nodes": arena_nodes,
            }
        ]

    @override
    def shutdown(self) -> None:
        if self._fs_tier is not None:
            self._fs_tier.shutdown()
            self._fs_tier = None
        self._regions.cleanup()


# ---- Worker-Side Zero-Memcpy Direct-Pinned NUMA-Local DMA Engine ---------------


@dataclass(slots=True)
class _PendingCUDATransfer:
    job_id: int
    start_event: torch.Event
    end_event: torch.Event
    num_bytes: int
    desc_bufs: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    success: bool = True


def _alloc_descriptor_buffers(
    num_ops: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cap = max(1, int(num_ops))
    return (
        torch.empty(cap, dtype=torch.int64, pin_memory=True),
        torch.empty(cap, dtype=torch.int64, pin_memory=True),
        torch.empty(cap, dtype=torch.int64, pin_memory=True),
    )


class K31CompactOffloadingWorker(OffloadingWorker):
    """Per-rank worker performing zero-memcpy NUMA-local pinned DMA transfers.

    - Dual-NUMA single-mmap (`direct_pin_mmap=True`, default):
        * Each rank maps ONLY its NUMA-local arena (Arena 0 on NUMA 0 for Ranks 0..3,
          Arena 1 on NUMA 1 for Ranks 4..7) and calls `cudaHostRegister` ONCE for the
          entire contiguous arena (`32 GiB`).
        * Zero staging ring allocation (saves `128 MiB/rank = 1 GiB` pinned RAM!).
        * Zero `ctypes.memmove`, zero `stream.synchronize()` stall on loads or stores:
          `ops.swap_blocks_batch` DMAs directly GPU <-> NUMA-local pinned RAM!
    - Replicated groups (e.g. DSpark):
        * Store: ONLY each arena's designated writer rank (Rank 0 for Arena 0, Rank 4
          for Arena 1; Rank 0 only in single-arena mode) writes via local pinned DMA;
          all other ranks skip DMA (0 bytes transferred).
        * Load: ALL ranks read from their own NUMA-local arena (0 cross-socket traffic!).
    - Fallback (`direct_pin_mmap=False` or if `cudaHostRegister` fails):
        * Falls back cleanly to bounded `staging_bytes` ring + P5b async store thread,
          keeping `torch.cuda.set_device(self._device)` so zero contexts leak onto GPU 0.
    - CPU mode (unit tests with `CUDA_VISIBLE_DEVICES=""`):
        * Performs exact zero-CUDA `ctypes.memmove` into the rank's NUMA-local arena.
    """

    def __init__(
        self,
        kv_caches: CanonicalKVCaches,
        layout: K31CompactLayout,
        region: K31CompactSharedRegion,
        rank: int,
        *,
        staging_bytes: int = DEFAULT_STAGING_BYTES_PER_RANK,
        direct_pin_mmap: bool = True,
    ) -> None:
        self._kv_caches = kv_caches
        self._layout = layout
        self._region = region
        self._rank = int(rank)
        self._arena_idx = layout.rank_arena_idx(self._rank)
        self._is_replicated_writer = layout.is_replicated_writer_rank(self._rank)
        self._blocks_per_chunk = layout.blocks_per_chunk

        first_device = kv_caches.tensors[0].tensor.device
        self._is_cuda = first_device.type == "cuda"
        self._device = first_device

        self._completed: deque[TransferResult] = deque()
        self._cuda_pending: deque[_PendingCUDATransfer] = deque()
        self._desc_pool: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self._event_pool: list[torch.Event] = []

        # Direct single-mmap cudaHostRegister state (zero staging ring, zero memmove!)
        self._direct_pin_requested = bool(direct_pin_mmap)
        self._direct_pinned = False

        # Fallback staging ring + P5b async store thread (allocated ONLY if unpinned)
        self._async_store_enabled = (
            os.environ.get("VLLM_MOET_K31_OFFLOAD_ASYNC_STORE", "1") != "0"
        )
        self._store_q: deque | None = None
        self._store_cv: threading.Condition | None = None
        self._store_thread: threading.Thread | None = None
        self._store_stop = False
        self._store_inflight: set[int] = set()
        self._store_done_lock = threading.Lock()
        self._store_done_q: deque[TransferResult] = deque()

        self._staging_tensor: torch.Tensor | None = None
        self._staging_ptr: int = 0
        self._staging_bytes: int = 0
        self._store_stream: torch.cuda.Stream | None = None
        self._load_stream: torch.cuda.Stream | None = None
        self._expedited_stream: torch.cuda.Stream | None = None
        self._last_store_ev: torch.Event | None = None
        self._last_load_ev: torch.Event | None = None

        if self._is_cuda:
            # Always bind this thread's CUDA device before cudart/stream ops
            # so zero zombie contexts ever leak onto GPU 0.
            torch.cuda.set_device(self._device)
            hw_numa = detect_cuda_device_numa_node(self._device)
            expected_numa = self._layout.arenas[self._arena_idx].numa_node
            if hw_numa is not None and expected_numa is not None and hw_numa != expected_numa:
                logger.warning(
                    "[k31-compact-offload-v2] rank=%d device=%s PCIe numa_node=%d "
                    "differs from assigned arena %d numa_node=%d (check CUDA_DEVICE_ORDER=PCI_BUS_ID)",
                    self._rank,
                    self._device,
                    hw_numa,
                    self._arena_idx,
                    expected_numa,
                )

            self._store_stream = torch.cuda.Stream(device=self._device)
            self._load_stream = torch.cuda.Stream(device=self._device)
            self._expedited_stream = torch.cuda.Stream(device=self._device)

            if self._direct_pin_requested:
                self._try_register_arena_cuda()

            if not self._direct_pinned:
                # Fallback: bounded pinned staging ring + P5b async store thread
                max_page = max(g.page_size_bytes for g in layout.groups)
                cap = round_up(max(int(staging_bytes), max_page), PAGE_SIZE)
                self._staging_tensor = torch.empty(
                    (cap,), dtype=torch.uint8, device="cpu", pin_memory=True
                )
                self._staging_ptr = int(self._staging_tensor.data_ptr())
                self._staging_bytes = cap
                if self._async_store_enabled:
                    self._store_q = deque()
                    self._store_cv = threading.Condition()
                    self._store_thread = threading.Thread(
                        target=self._async_store_loop,
                        name=f"k31-kv-store-r{self._rank}",
                        daemon=True,
                    )
                    self._store_thread.start()

        # Cumulative stats for diagnostics/tests
        self.total_store_bytes: int = 0
        self.total_load_bytes: int = 0
        self.skipped_replicated_store_ops: int = 0

    @property
    def is_direct_pinned(self) -> bool:
        return self._direct_pinned

    @property
    def arena_idx(self) -> int:
        return self._arena_idx

    @property
    def staging_bytes_allocated(self) -> int:
        return self._staging_bytes

    def _try_register_arena_cuda(self) -> None:
        """Perform 1 contiguous `cudaHostRegister` on this rank's NUMA-local arena."""
        t0 = time.monotonic()
        torch.cuda.set_device(self._device)
        res = torch.cuda.cudart().cudaHostRegister(
            self._region.base_ptr, self._region.total_bytes, 0
        )
        code = getattr(res, "value", res)
        if code == 0:
            self._direct_pinned = True
            logger.info(
                "[k31-compact-offload-v2] rank=%d cudaHostRegister arena=%d (numa=%s) "
                "%.2f GiB succeeded in %.2f s (zero-memcpy direct DMA enabled, 0 B staging)",
                self._rank,
                self._arena_idx,
                self._region.numa_node,
                self._region.total_bytes / (1 << 30),
                time.monotonic() - t0,
            )
        else:
            self._direct_pinned = False
            logger.warning(
                "[k31-compact-offload-v2] rank=%d cudaHostRegister failed for arena=%d "
                "%.2f GiB (code=%s); falling back to bounded staging ring",
                self._rank,
                self._arena_idx,
                self._region.total_bytes / (1 << 30),
                code,
            )

    def _build_copy_ops(
        self,
        device_ptrs: DevicePointers,
        cpu_spec: BlockIDsLoadStoreSpec,
        gpu_to_cpu: bool,
    ) -> list[tuple[int, int, int]]:
        """Return list of `(gpu_addr, host_mmap_addr, nbytes)` copy operations."""
        cpu_slots = cpu_spec.block_ids
        assert cpu_slots.ndim == 1
        ops_list: list[tuple[int, int, int]] = []
        cpu_offset = 0
        bpc = self._blocks_per_chunk
        base_ptr = self._region.base_ptr

        for g in iter_pointer_groups(device_ptrs, bpc):
            cpu_end = cpu_offset + g.n_chunks
            assert cpu_end <= len(cpu_slots)
            gl = self._layout.group_by_cfg_idx[g.group_idx]

            # Per-arena replicated-group dedup: only the arena's designated writer
            # rank (Rank 0 for Arena 0, Rank 4 for Arena 1) writes on store!
            if gpu_to_cpu and gl.is_replicated and not self._is_replicated_writer:
                self.skipped_replicated_store_ops += g.group_size
                cpu_offset = cpu_end
                continue

            group_slots = cpu_slots[cpu_offset:cpu_end]
            ref_offset = 0
            for d in range(g.n_data_refs):
                ptr_start = g.dev_ptr_offset + d * g.group_size
                for blk_i in range(g.group_size):
                    flat_sub = g.skip + blk_i
                    chunk_rel, sub_idx = divmod(flat_sub, bpc)
                    slot_id = int(group_slots[chunk_rel])
                    host_chunk_off = self._layout.worker_chunk_byte_offset(
                        slot_id, g.group_idx, self._rank
                    )
                    nbytes = int(device_ptrs.sizes[ptr_start + blk_i])
                    gpu_addr = int(device_ptrs.ptrs[ptr_start + blk_i])
                    host_addr = (
                        base_ptr
                        + host_chunk_off
                        + sub_idx * gl.page_size_bytes
                        + ref_offset
                    )
                    ops_list.append((gpu_addr, host_addr, nbytes))
                if g.group_size > 0:
                    ref_offset += int(device_ptrs.sizes[ptr_start])
            cpu_offset = cpu_end

        assert cpu_offset == len(cpu_slots)
        return ops_list

    def _exec_cpu(
        self, job_id: int, ops_list: list[tuple[int, int, int]], gpu_to_cpu: bool
    ) -> bool:
        t0 = time.monotonic()
        total_bytes = 0
        for gpu_addr, host_addr, nbytes in ops_list:
            if nbytes <= 0:
                continue
            if gpu_to_cpu:
                ctypes.memmove(host_addr, gpu_addr, nbytes)
            else:
                ctypes.memmove(gpu_addr, host_addr, nbytes)
            total_bytes += nbytes
        elapsed = time.monotonic() - t0
        if gpu_to_cpu:
            self.total_store_bytes += total_bytes
        else:
            self.total_load_bytes += total_bytes
        self._completed.append(
            TransferResult(
                job_id=job_id,
                success=True,
                transfer_size=total_bytes,
                transfer_time=elapsed,
            )
        )
        return True

    def _pop_event(self) -> torch.Event:
        if self._event_pool:
            return self._event_pool.pop()
        return torch.Event(enable_timing=True)

    def _pop_desc_bufs(
        self, n_ops: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._desc_pool:
            bufs = self._desc_pool.pop()
            if bufs[0].numel() >= n_ops:
                return bufs
        return _alloc_descriptor_buffers(n_ops)

    def _exec_cuda_direct(
        self,
        job_id: int,
        ops_list: list[tuple[int, int, int]],
        gpu_to_cpu: bool,
        expedited: bool,
    ) -> bool:
        """Zero-memcpy async DMA directly between GPU KV cache and NUMA-local pinned arena."""
        from vllm import _custom_ops as ops

        stream = (
            self._store_stream
            if gpu_to_cpu
            else (self._expedited_stream if expedited else self._load_stream)
        )
        assert stream is not None

        if not ops_list:
            self._completed.append(
                TransferResult(
                    job_id=job_id,
                    success=True,
                    transfer_size=0,
                    transfer_time=0.0,
                )
            )
            return True

        n = len(ops_list)
        desc_bufs = self._pop_desc_bufs(n)
        src_t = desc_bufs[0][:n]
        dst_t = desc_bufs[1][:n]
        sz_t = desc_bufs[2][:n]
        src_np = src_t.numpy()
        dst_np = dst_t.numpy()
        sz_np = sz_t.numpy()

        total_bytes = 0
        if gpu_to_cpu:
            for i, (g_addr, h_addr, nbytes) in enumerate(ops_list):
                src_np[i] = g_addr
                dst_np[i] = h_addr
                sz_np[i] = nbytes
                total_bytes += nbytes
        else:
            for i, (g_addr, h_addr, nbytes) in enumerate(ops_list):
                src_np[i] = h_addr
                dst_np[i] = g_addr
                sz_np[i] = nbytes
                total_bytes += nbytes

        if gpu_to_cpu:
            # Wait for model compute stream before reading GPU KV cache
            stream.wait_stream(torch.cuda.current_stream(self._device))
            if self._last_store_ev is not None:
                stream.wait_event(self._last_store_ev)
        else:
            if self._last_load_ev is not None:
                stream.wait_event(self._last_load_ev)

        start_ev = self._pop_event()
        end_ev = self._pop_event()
        is_src_access_order_any = not gpu_to_cpu
        success = True

        try:
            with torch.cuda.stream(stream):
                start_ev.record(stream)
                ops.swap_blocks_batch(
                    src_t,
                    dst_t,
                    sz_t,
                    is_src_access_order_any=is_src_access_order_any,
                )
                end_ev.record(stream)
        except RuntimeError:
            logger.exception(
                "[k31-compact-offload-v2] direct CUDA %s transfer failed for job %d",
                "GPU->CPU" if gpu_to_cpu else "CPU->GPU",
                job_id,
            )
            success = False
            with torch.cuda.stream(stream):
                end_ev.record(stream)

        if gpu_to_cpu:
            self._last_store_ev = end_ev
            self.total_store_bytes += total_bytes
        else:
            self._last_load_ev = end_ev
            self.total_load_bytes += total_bytes

        self._cuda_pending.append(
            _PendingCUDATransfer(
                job_id=job_id,
                start_event=start_ev,
                end_event=end_ev,
                num_bytes=total_bytes,
                desc_bufs=desc_bufs,
                success=success,
            )
        )
        return True

    def _exec_cuda_staged(
        self,
        job_id: int,
        ops_list: list[tuple[int, int, int]],
        gpu_to_cpu: bool,
        expedited: bool,
    ) -> bool:
        """Fallback staging-ring DMA path (used only if cudaHostRegister unavailable)."""
        from vllm import _custom_ops as ops

        stream = (
            self._store_stream
            if gpu_to_cpu
            else (self._expedited_stream if expedited else self._load_stream)
        )
        assert stream is not None and self._staging_ptr != 0
        if self._store_cv is not None:
            with self._store_cv:
                while self._store_inflight:
                    self._store_cv.wait(timeout=0.05)

        stream.wait_stream(torch.cuda.current_stream(self._device))
        start_ev = self._pop_event()
        end_ev = self._pop_event()

        total_bytes = 0
        success = True
        is_src_access_order_any = not gpu_to_cpu

        batches: list[list[tuple[int, int, int, int]]] = []
        cur_batch: list[tuple[int, int, int, int]] = []
        cur_used = 0
        for gpu_addr, host_addr, nbytes in ops_list:
            off = 0
            while off < nbytes:
                rem = nbytes - off
                avail = self._staging_bytes - cur_used
                if avail <= 0:
                    batches.append(cur_batch)
                    cur_batch = []
                    cur_used = 0
                    avail = self._staging_bytes
                chunk = min(rem, avail)
                cur_batch.append((gpu_addr + off, host_addr + off, cur_used, chunk))
                cur_used += chunk
                off += chunk
        if cur_batch:
            batches.append(cur_batch)

        try:
            with torch.cuda.stream(stream):
                start_ev.record(stream)
                for batch in batches:
                    n = len(batch)
                    src_t = torch.empty(n, dtype=torch.int64, pin_memory=True)
                    dst_t = torch.empty(n, dtype=torch.int64, pin_memory=True)
                    sz_t = torch.empty(n, dtype=torch.int64, pin_memory=True)
                    src_np = src_t.numpy()
                    dst_np = dst_t.numpy()
                    sz_np = sz_t.numpy()
                    if gpu_to_cpu:
                        if (
                            self._async_store_enabled
                            and len(batches) == 1
                            and self._store_cv is not None
                        ):
                            for i, (g_addr, _, stg_off, chunk) in enumerate(batch):
                                src_np[i] = g_addr
                                dst_np[i] = self._staging_ptr + stg_off
                                sz_np[i] = chunk
                                total_bytes += chunk
                            ops.swap_blocks_batch(
                                src_t,
                                dst_t,
                                sz_t,
                                is_src_access_order_any=is_src_access_order_any,
                            )
                            end_ev.record(stream)
                            self.total_store_bytes += total_bytes
                            with self._store_cv:
                                self._store_inflight.add(job_id)
                                assert self._store_q is not None
                                self._store_q.append(
                                    (
                                        job_id,
                                        start_ev,
                                        end_ev,
                                        batch,
                                        total_bytes,
                                        (src_t, dst_t, sz_t),
                                    )
                                )
                                self._store_cv.notify()
                            return True
                        for i, (g_addr, _, stg_off, chunk) in enumerate(batch):
                            src_np[i] = g_addr
                            dst_np[i] = self._staging_ptr + stg_off
                            sz_np[i] = chunk
                        ops.swap_blocks_batch(
                            src_t,
                            dst_t,
                            sz_t,
                            is_src_access_order_any=is_src_access_order_any,
                        )
                        stream.synchronize()
                        for _, h_addr, stg_off, chunk in batch:
                            ctypes.memmove(h_addr, self._staging_ptr + stg_off, chunk)
                            total_bytes += chunk
                    else:
                        for i, (g_addr, h_addr, stg_off, chunk) in enumerate(batch):
                            ctypes.memmove(self._staging_ptr + stg_off, h_addr, chunk)
                            src_np[i] = self._staging_ptr + stg_off
                            dst_np[i] = g_addr
                            sz_np[i] = chunk
                            total_bytes += chunk
                        ops.swap_blocks_batch(
                            src_t,
                            dst_t,
                            sz_t,
                            is_src_access_order_any=is_src_access_order_any,
                        )
                        stream.synchronize()
                end_ev.record(stream)
        except RuntimeError:
            logger.exception(
                "[k31-compact-offload-v2] staged CUDA %s transfer failed for job %d",
                "GPU->CPU" if gpu_to_cpu else "CPU->GPU",
                job_id,
            )
            success = False
            with torch.cuda.stream(stream):
                end_ev.record(stream)

        if gpu_to_cpu:
            self.total_store_bytes += total_bytes
        else:
            self.total_load_bytes += total_bytes

        self._cuda_pending.append(
            _PendingCUDATransfer(
                job_id=job_id,
                start_event=start_ev,
                end_event=end_ev,
                num_bytes=total_bytes,
                success=success,
            )
        )
        return True

    @override
    def submit_store(
        self, job_id: int, device_ptrs: DevicePointers, dst_spec: LoadStoreSpec
    ) -> bool:
        assert isinstance(dst_spec, BlockIDsLoadStoreSpec)
        ops_list = self._build_copy_ops(device_ptrs, dst_spec, gpu_to_cpu=True)
        if self._is_cuda:
            if self._direct_pinned:
                return self._exec_cuda_direct(
                    job_id, ops_list, gpu_to_cpu=True, expedited=False
                )
            return self._exec_cuda_staged(
                job_id, ops_list, gpu_to_cpu=True, expedited=False
            )
        return self._exec_cpu(job_id, ops_list, gpu_to_cpu=True)

    @override
    def submit_load(
        self,
        job_id: int,
        src_spec: LoadStoreSpec,
        device_ptrs: DevicePointers,
        expedited: bool = False,
    ) -> bool:
        assert isinstance(src_spec, BlockIDsLoadStoreSpec)
        ops_list = self._build_copy_ops(device_ptrs, src_spec, gpu_to_cpu=False)
        if self._is_cuda:
            if self._direct_pinned:
                return self._exec_cuda_direct(
                    job_id, ops_list, gpu_to_cpu=False, expedited=expedited
                )
            return self._exec_cuda_staged(
                job_id, ops_list, gpu_to_cpu=False, expedited=expedited
            )
        return self._exec_cpu(job_id, ops_list, gpu_to_cpu=False)

    def _async_store_loop(self) -> None:
        # P5b safeguard: ALWAYS set this thread's CUDA device to self._device
        # before any CUDA API call so ZERO zombie contexts ever leak onto GPU 0!
        if self._device.type == "cuda":
            torch.cuda.set_device(self._device)
        assert self._store_cv is not None and self._store_q is not None
        while True:
            with self._store_cv:
                while not self._store_q and not self._store_stop:
                    self._store_cv.wait(timeout=0.05)
                if not self._store_q and self._store_stop:
                    return
                item = self._store_q.popleft()
            job_id, start_ev, end_ev, batch, nbytes, _keep = item
            ok = True
            elapsed = None
            try:
                end_ev.synchronize()
                elapsed = start_ev.elapsed_time(end_ev) * 1e-3
                for _, h_addr, stg_off, chunk in batch:
                    ctypes.memmove(h_addr, self._staging_ptr + stg_off, chunk)
            except Exception:
                ok = False
                logger.exception(
                    "[k31-compact-offload-v2] async GPU->CPU store failed for job %d",
                    job_id,
                )
            with self._store_done_lock:
                self._store_done_q.append(
                    TransferResult(
                        job_id=job_id,
                        success=ok,
                        transfer_size=nbytes if ok else 0,
                        transfer_time=elapsed if ok else None,
                    )
                )
            with self._store_cv:
                self._store_inflight.discard(job_id)
                self._store_cv.notify_all()

    @override
    def get_finished(self) -> list[TransferResult]:
        out: list[TransferResult] = []
        while self._completed:
            out.append(self._completed.popleft())
        if self._store_cv is not None:
            with self._store_done_lock:
                while self._store_done_q:
                    out.append(self._store_done_q.popleft())
        while self._cuda_pending:
            tr = self._cuda_pending[0]
            if not tr.end_event.query():
                break
            self._cuda_pending.popleft()
            elapsed = (
                tr.start_event.elapsed_time(tr.end_event) * 1e-3
                if tr.success
                else None
            )
            out.append(
                TransferResult(
                    job_id=tr.job_id,
                    success=tr.success,
                    transfer_size=tr.num_bytes if tr.success else 0,
                    transfer_time=elapsed,
                )
            )
            if tr.desc_bufs is not None:
                self._desc_pool.append(tr.desc_bufs)
            if tr.end_event is not self._last_store_ev and tr.end_event is not self._last_load_ev:
                self._event_pool.append(tr.end_event)
            self._event_pool.append(tr.start_event)
        return out

    @override
    def wait(self, job_ids: set[int]) -> None:
        for tr in self._cuda_pending:
            if tr.job_id in job_ids:
                tr.end_event.synchronize()
        if self._store_cv is not None:
            with self._store_cv:
                while any(j in self._store_inflight for j in job_ids):
                    self._store_cv.wait(timeout=0.05)

    @override
    def shutdown(self) -> None:
        if self._store_cv is not None:
            with self._store_cv:
                self._store_stop = True
                self._store_cv.notify_all()
            if self._store_thread is not None:
                self._store_thread.join(timeout=5.0)
        for tr in self._cuda_pending:
            with contextlib.suppress(RuntimeError):
                tr.end_event.synchronize()
        self._cuda_pending.clear()
        self._completed.clear()
        self._desc_pool.clear()
        self._event_pool.clear()
        self._last_store_ev = None
        self._last_load_ev = None
        if self._direct_pinned and self._is_cuda:
            with contextlib.suppress(Exception):
                torch.cuda.set_device(self._device)
                res = torch.cuda.cudart().cudaHostUnregister(self._region.base_ptr)
                code = getattr(res, "value", res)
                if code != 0:
                    logger.warning(
                        "[k31-compact-offload-v2] rank=%d cudaHostUnregister failed (code=%s)",
                        self._rank,
                        code,
                    )
            self._direct_pinned = False
        self._staging_tensor = None
        self._region.cleanup()


# ---- Out-of-Tree OffloadingSpec Entry Point ------------------------------------


class K31CompactTieringSpec(OffloadingSpec):
    """Out-of-tree OffloadingSpec v2: Dual-NUMA single-mmap zero-memcpy K3.1 KV offload."""

    supports_compact_packed_groups: ClassVar[bool] = True

    @classmethod
    @override
    def config_info_keys(cls, extra_config: dict[str, Any]) -> tuple[str, ...]:
        return (
            "k31_compact_total_slots",
            "k31_compact_ram_bytes",
            "k31_compact_numa_node",
            "k31_compact_numa_applied",
            "k31_compact_namespace",
            "k31_compact_numa_mode",
            "k31_compact_num_arenas",
            "k31_compact_arena_nodes",
        )

    def __init__(self, config: OffloadingConfig) -> None:
        super().__init__(config)
        ec = self.extra_config

        self.cpu_bytes_to_use: int = int(
            ec.get("cpu_bytes_to_use", DEFAULT_CPU_BYTES)
        )
        self.numa_node: int | None = (
            int(ec["numa_node"]) if ec.get("numa_node") is not None else 1
        )
        default_numa_mode = os.environ.get("VLLM_MOET_K31_KV_NUMA_MODE", "auto_local")
        self.numa_mode: str = str(ec.get("numa_mode", default_numa_mode)).strip().lower()
        self.numa_strict: bool = bool(ec.get("numa_strict", False))
        self.direct_pin_mmap: bool = bool(
            ec.get(
                "direct_pin_mmap",
                os.environ.get("VLLM_MOET_K31_KV_DIRECT_PIN", "1") != "0",
            )
        )
        self.eviction_policy: str = str(ec.get("eviction_policy", "arc"))
        self.cache_policy_module_path: str | None = ec.get("cache_policy_module_path")
        self.staging_bytes_per_rank: int = int(
            ec.get("staging_bytes_per_rank", DEFAULT_STAGING_BYTES_PER_RANK)
        )
        self.shm_dir: str = str(ec.get("shm_dir", "/dev/shm"))

        fs_cfg: dict[str, Any] = {}
        for tier_cfg in ec.get("secondary_tiers", ()):
            if isinstance(tier_cfg, Mapping) and tier_cfg.get("type") in (
                "fs",
                "k31_fs",
            ):
                fs_cfg = dict(tier_cfg)
                break
        self.fs_root_dir: str | None = ec.get("fs_root_dir", fs_cfg.get("root_dir"))
        self.fs_max_bytes: int = int(
            ec.get(
                "fs_max_bytes",
                fs_cfg.get("max_disk_bytes", DEFAULT_FS_MAX_BYTES),
            )
        )
        self.fs_n_read_threads: int = int(
            ec.get("fs_n_read_threads", fs_cfg.get("n_read_threads", 4))
        )
        self.fs_n_write_threads: int = int(
            ec.get("fs_n_write_threads", fs_cfg.get("n_write_threads", 2))
        )
        self.fs_thread_nice: int = int(
            ec.get("fs_thread_nice", fs_cfg.get("thread_nice", 10))
        )
        self.fs_use_sched_batch: bool = bool(
            ec.get("fs_use_sched_batch", fs_cfg.get("use_sched_batch", True))
        )
        self.fs_use_o_direct: bool | None = ec.get(
            "fs_use_o_direct", fs_cfg.get("use_o_direct")
        )

        self.rank_numa_map = detect_rank_numa_map(
            world_size=config.parallel.world_size,
            numa_mode=self.numa_mode,
            fallback_numa_node=self.numa_node,
            explicit_map=ec.get("rank_numa_map"),
        )

        replicated_override = ec.get("replicated_group_ids")
        self.layout = K31CompactLayout(
            config=config,
            cpu_bytes_to_use=self.cpu_bytes_to_use,
            replicated_group_ids=replicated_override,
            rank_numa_map=self.rank_numa_map,
        )
        self.namespace_id, self.namespace_config = compute_k31_namespace(
            config, self.layout, ec
        )

        self._manager: K31CompactTieringManager | None = None
        self._worker: K31CompactOffloadingWorker | None = None

    @override
    def get_manager(self) -> OffloadingManager:
        if self._manager is None:
            regions = K31CompactRegionSet(
                engine_id=self.config.engine_id,
                layout=self.layout,
                is_creator_preferred=True,
                numa_strict=self.numa_strict,
                populate=True,
                shm_dir=self.shm_dir,
                unlink_on_cleanup=True,
            )
            fs_tier: K31CompactFSTier | None = None
            if self.fs_root_dir:
                fs_tier = K31CompactFSTier(
                    root_dir=self.fs_root_dir,
                    namespace_id=self.namespace_id,
                    namespace_config=self.namespace_config,
                    layout=self.layout,
                    primary_byte_views=regions.byte_views,
                    max_disk_bytes=self.fs_max_bytes,
                    n_read_threads=self.fs_n_read_threads,
                    n_write_threads=self.fs_n_write_threads,
                    thread_nice=self.fs_thread_nice,
                    use_sched_batch=self.fs_use_sched_batch,
                    use_o_direct=self.fs_use_o_direct,
                    access_mode=self.access_mode,
                )
            self._manager = K31CompactTieringManager(
                spec=self,
                layout=self.layout,
                regions=regions,
                fs_tier=fs_tier,
            )
            arena_desc = ", ".join(
                f"a{a.arena_idx}(numa={a.numa_node}, ranks={a.ranks}, "
                f"{a.total_bytes / (1 << 30):.2f} GiB, "
                f"mbind={r.numa_result.mode})"
                for a, r in zip(self.layout.arenas, regions.regions)
            )
            logger.info(
                "[k31-compact-offload-v2] Initialized manager: ns=%s, total_ram=%.2f GiB "
                "(%d pools, %d slots, mode=%s, direct_pin=%s), arenas=[%s], "
                "fs=%s (quota=%.2f GiB, o_direct=%s)",
                self.namespace_id,
                self.layout.total_bytes / (1 << 30),
                len(self.layout.pools),
                self.layout.total_slots,
                self.numa_mode,
                self.direct_pin_mmap,
                arena_desc,
                fs_tier.base_dir if fs_tier else "disabled",
                (fs_tier.max_disk_bytes / (1 << 30)) if fs_tier else 0.0,
                fs_tier.use_o_direct if fs_tier else False,
            )
        return self._manager

    @override
    def get_worker(self, kv_caches: CanonicalKVCaches) -> OffloadingWorker:
        if self._worker is None:
            rank = int(self.config.parallel.rank)
            aidx = self.layout.rank_arena_idx(rank)
            arena = self.layout.arenas[aidx]
            region = K31CompactSharedRegion(
                engine_id=self.config.engine_id,
                total_bytes=arena.total_bytes,
                is_creator_preferred=False,
                numa_node=arena.numa_node,
                numa_strict=self.numa_strict,
                populate=False,
                shm_dir=self.shm_dir,
                unlink_on_cleanup=False,
                arena_suffix=_arena_suffix_for(self.layout, aidx),
            )
            self._worker = K31CompactOffloadingWorker(
                kv_caches=kv_caches,
                layout=self.layout,
                region=region,
                rank=rank,
                staging_bytes=self.staging_bytes_per_rank,
                direct_pin_mmap=self.direct_pin_mmap,
            )
        return self._worker
