# SPDX-License-Identifier: Apache-2.0
"""K31CompactTieringSpec: Compact, NUMA-1-biased, deduplicated RAM + NVMe KV offloading
for Kimi-K3.1-Pro + DSpark on vLLM v1 OffloadingConnector.

Eliminates the 6.16x-7.40x raw BLHNC offload bloat (45.9x on DSpark Group 7) via:
  1. Per-group compact byte slicing: transfers only exact useful `page_size_bytes`
     per KV cache group (KDA 9.99/9.16 MB, DSA 11.50 MB, DSpark 2.05 MB or 8.19 MB)
     rather than the full 11,750,400 B physical BLHNC stride.
  2. Single-copy replicated-group dedup: when a group is TP-replicated and unsharded
     across DCP (e.g. DSpark Group 7 with DRAFT_DCP_SIZE=1), ONLY rank 0 writes the
     canonical copy into RAM/NVMe while all 8 ranks read and restore from it.
  3. Multi-pool variable-size shared RAM slabs bound to NUMA node 1 via `libnuma` /
     Linux `SYS_mbind` (`MPOL_BIND` with graceful `MPOL_PREFERRED`/default fallback),
     preventing OOM pressure on NUMA node 0, plus a single bounded pinned DMA staging
     ring per rank on CUDA (eliminating fragmented `cudaHostRegister` calls).
  4. Quota-managed NVMe filesystem tier (`/data/kvcache`) with thread-safe LRU
     eviction capped at `fs_max_bytes` (default 1.5 TiB), atomic temp+`os.replace`,
     `nice +10` / `SCHED_BATCH` background I/O threads (default 4R / 2W), and native
     `vllm.fs_io_C` `O_DIRECT` when aligned & supported (buffered fallback otherwise).
  5. Versioned deterministic namespace hash over `(model, TP, DCP, DRAFT_DCP,
     TRELLIS_KV, DRAFT_TRELLIS_KV, codebook_sha256, FP4_INDEXER, EXL3, mamba_dtypes,
     per-group page_size_bytes & tokens_per_block)` so model/quant/codebook/block-size
     upgrades auto-namespace safely without reading incompatible KV files.

Usage in `--kv-transfer-config`:
  {
    "kv_connector": "OffloadingConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
      "spec_name": "K31CompactTieringSpec",
      "spec_module_path": "k31_compact_kv_offload",
      "cpu_bytes_to_use": 68719476736,
      "numa_node": 1,
      "eviction_policy": "arc",
      "fs_root_dir": "/kvcache",
      "fs_max_bytes": 1649267441664,
      "fs_n_read_threads": 4,
      "fs_n_write_threads": 2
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
from dataclasses import dataclass, field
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
    OffloadingMetricMetadata,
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

FORMAT_VERSION = "k31_compact_v1"
PAGE_SIZE = mmap.PAGESIZE  # 4096 on Linux x86_64
DEFAULT_CPU_BYTES = 64 * (1 << 30)  # 64 GiB (NUMA-1 biased)
DEFAULT_FS_MAX_BYTES = int(1.5 * (1 << 40))  # 1.5 TiB
DEFAULT_STAGING_BYTES_PER_RANK = 128 * (1 << 20)  # 128 MiB pinned staging ring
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
        suf = f"_{os.getpid()}_{threading.get_native_id()}_{random.randint(0, 2**63 - 1)}.tmp"
        _thread_local.tmp_suffix = suf
    return suf


# ---- NUMA & Thread Priority Utilities ------------------------------------------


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
    """Bind `[addr, addr + length)` to `numa_node` via libnuma / SYS_mbind.

    Must be called BEFORE pre-faulting pages (`MADV_POPULATE_WRITE`) so physical
    pages allocate directly on `numa_node`. Gracefully degrades from `MPOL_BIND`
    to `MPOL_PREFERRED` to OS default if the host is single-node or unprivileged.
    """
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
            numa_node, False, "default", "unavailable", detail="no libnuma or SYS_mbind"
        )

    # Bitmask of unsigned long words covering `numa_node`.
    bits_per_long = ctypes.sizeof(ctypes.c_ulong) * 8
    n_words = max(1, (numa_node // bits_per_long) + 1)
    mask_arr = (ctypes.c_ulong * n_words)()
    mask_arr[numa_node // bits_per_long] = 1 << (numa_node % bits_per_long)
    maxnode = n_words * bits_per_long + 1
    flags = _MPOL_MF_MOVE if move_existing else 0

    modes = [(_MPOL_BIND, "MPOL_BIND")]
    if not strict:
        modes.append((_MPOL_PREFERRED, "MPOL_PREFERRED"))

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
        detail=f"mbind failed: errno={last_err} ({os.strerror(last_err) if last_err else 'unknown'})",
    )


def query_pages_numa_nodes(base_addr: int, offsets: Sequence[int]) -> list[int] | None:
    """Query physical NUMA node ID for each page at `base_addr + offset` via move_pages(nodes=NULL).

    Returns list of node IDs (or negative errno per page), or None if unsupported.
    """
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


# ---- Versioned Namespace Fingerprint -------------------------------------------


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

    Changes to model, TP/DCP/DRAFT_DCP, Trellis-4 flags/codebook, MXFP4 indexer,
    EXL3, Mamba dtypes, or per-group page_size_bytes / block_size automatically
    produce a distinct directory hash so incompatible KV is never read.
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


# ---- Multi-Pool Compact Geometry -----------------------------------------------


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


@dataclass(frozen=True, slots=True)
class PoolSpec:
    pool_id: int
    is_replicated: bool
    slot_stride: int  # 4KB-aligned bytes per slot in shared mmap
    num_slots: int
    base_slot: int  # first global chunk_id owned by this pool
    byte_offset: int  # 4KB-aligned byte offset in shared mmap
    group_ids: tuple[int, ...]

    @property
    def end_slot(self) -> int:
        return self.base_slot + self.num_slots

    @property
    def total_bytes(self) -> int:
        return self.num_slots * self.slot_stride


class K31CompactLayout:
    """Deterministic multi-pool compact byte geometry shared by EngineCore & workers."""

    def __init__(
        self,
        config: OffloadingConfig,
        cpu_bytes_to_use: int,
        replicated_group_ids: Collection[int] | None = None,
    ) -> None:
        world_size = max(1, config.parallel.world_size)
        blocks_per_chunk = config.cache.blocks_per_chunk
        explicit_rep = (
            frozenset(int(x) for x in replicated_group_ids)
            if replicated_group_ids is not None
            else None
        )

        # 1. Compute per-group raw payload and 4KB-aligned disk size.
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
                        and bucket["slot_stride"] <= 2 * item["disk_bytes"]
                    ):
                        bucket["items"].append(item)
                        placed = True
                        break
                if not placed:
                    pool_buckets.append(
                        {
                            "is_rep": is_rep_flag,
                            "slot_stride": item["disk_bytes"],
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
                    chunks_per_req = min(chunks_per_req, grp.sliding_window_size_in_chunks)
                w += chunks_per_req * bucket["slot_stride"]
            pool_weights.append(max(w, float(bucket["slot_stride"])))

        total_weight = sum(pool_weights) or 1.0
        min_required = sum(b["slot_stride"] for b in pool_buckets)
        budget = max(int(cpu_bytes_to_use), min_required)

        # Guarantee at least 1 slot per pool, then distribute remainder proportionally.
        slot_counts = [1 for _ in pool_buckets]
        remaining = budget - min_required
        for i, bucket in enumerate(pool_buckets):
            share = int(remaining * (pool_weights[i] / total_weight))
            slot_counts[i] += share // bucket["slot_stride"]

        # Assign any leftover bytes to pools in descending weight order.
        used_bytes = sum(
            cnt * b["slot_stride"] for cnt, b in zip(slot_counts, pool_buckets)
        )
        leftover = budget - used_bytes
        for i in sorted(range(len(pool_buckets)), key=lambda idx: pool_weights[idx], reverse=True):
            stride = pool_buckets[i]["slot_stride"]
            if leftover >= stride:
                add = leftover // stride
                slot_counts[i] += add
                leftover -= add * stride

        # 4. Materialize PoolSpecs and GroupLayouts with deterministic offsets.
        self.pools: tuple[PoolSpec, ...] = ()
        pools_list: list[PoolSpec] = []
        group_to_pool_id: dict[int, int] = {}
        cur_slot = 0
        cur_byte_offset = 0
        for pid, (bucket, n_slots) in enumerate(zip(pool_buckets, slot_counts)):
            gids = tuple(sorted(item["grp"].group_id for item in bucket["items"]))
            for gid in gids:
                group_to_pool_id[gid] = pid
            ps = PoolSpec(
                pool_id=pid,
                is_replicated=bucket["is_rep"],
                slot_stride=bucket["slot_stride"],
                num_slots=n_slots,
                base_slot=cur_slot,
                byte_offset=cur_byte_offset,
                group_ids=gids,
            )
            pools_list.append(ps)
            cur_slot += n_slots
            cur_byte_offset += ps.total_bytes

        self.pools = tuple(pools_list)
        self.total_slots: int = cur_slot
        self.total_bytes: int = round_up(cur_byte_offset, PAGE_SIZE)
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
                )
            )

        self.groups: tuple[GroupLayout, ...] = tuple(groups_list)
        self.group_by_id: dict[int, GroupLayout] = {g.group_id: g for g in self.groups}
        self.group_by_cfg_idx: dict[int, GroupLayout] = {
            g.config_group_idx: g for g in self.groups
        }

    def slot_to_pool_and_offset(self, slot_id: int) -> tuple[PoolSpec, int]:
        for pool in self.pools:
            if pool.base_slot <= slot_id < pool.end_slot:
                local_idx = slot_id - pool.base_slot
                return pool, pool.byte_offset + local_idx * pool.slot_stride
        raise IndexError(f"Invalid compact slot_id {slot_id} (total={self.total_slots})")

    def slot_to_byte_offset(self, slot_id: int) -> int:
        _, off = self.slot_to_pool_and_offset(slot_id)
        return off

    def worker_chunk_byte_offset(
        self, slot_id: int, config_group_idx: int, rank: int
    ) -> int:
        gl = self.group_by_cfg_idx[config_group_idx]
        pool, slot_base = self.slot_to_pool_and_offset(slot_id)
        assert pool.pool_id == gl.pool_id, (
            f"Slot {slot_id} belongs to pool {pool.pool_id}, expected pool {gl.pool_id} "
            f"for group_id={gl.group_id}"
        )
        if gl.is_replicated:
            return slot_base
        return slot_base + rank * gl.chunk_bytes_per_rank


# ---- Shared NUMA-1-Biased mmap Region ------------------------------------------


class K31CompactSharedRegion:
    """Single shared mmap region in /dev/shm (or test shm_dir) with NUMA-1 mbind."""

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
    ) -> None:
        self.total_bytes = round_up(max(total_bytes, PAGE_SIZE), PAGE_SIZE)
        safe_id = engine_id.replace("/", "_")
        os.makedirs(shm_dir, exist_ok=True)
        self.mmap_path = os.path.join(shm_dir, f"vllm_k31_compact_{safe_id}.mmap")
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
                # Touch 1 byte per page (read-modify-write preserves existing bytes)
                self._np_u8[::PAGE_SIZE] |= 0
        finally:
            if prev_affinity is not None:
                with contextlib.suppress(OSError, AttributeError):
                    os.sched_setaffinity(0, prev_affinity)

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


# ---- Quota-Managed Compact NVMe Filesystem Tier --------------------------------


def _store_slice_py(
    dest_path: str, view_slice: memoryview, use_o_direct: bool
) -> bool:
    if os.path.exists(dest_path):
        return False
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    tmp_path = dest_path + _tmp_suffix()
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_TRUNC
    if use_o_direct and O_DIRECT:
        flags |= O_DIRECT
    try:
        fd = os.open(tmp_path, flags, 0o644)
        try:
            total = len(view_slice)
            written = 0
            while written < total:
                n = os.write(fd, view_slice[written:])
                if n <= 0:
                    raise OSError(f"Short write on {dest_path}: {written}/{total}")
                written += n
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


def _load_slice_py(
    src_path: str, view_slice: memoryview, use_o_direct: bool
) -> None:
    flags = os.O_RDONLY
    if use_o_direct and O_DIRECT:
        flags |= O_DIRECT
    fd = os.open(src_path, flags)
    try:
        expected = len(view_slice)
        got = os.readv(fd, [view_slice])
        if got < expected:
            with contextlib.suppress(OSError):
                os.remove(src_path)
            raise OSError(f"Short read on {src_path}: {got}/{expected}")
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
    """Quota-managed, version-namespaced NVMe FS tier with exact per-group file sizes."""

    def __init__(
        self,
        root_dir: str,
        namespace_id: str,
        namespace_config: dict[str, Any],
        layout: K31CompactLayout,
        primary_byte_view: memoryview,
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
        self._primary_view = primary_byte_view.cast("B")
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
            self.use_o_direct = probe_o_direct(probe_dir) if os.path.isdir(probe_dir) else False
        else:
            self.use_o_direct = bool(use_o_direct)

        self._quota_lock = threading.Lock()
        # path -> (key_or_none, size_bytes) in LRU order (oldest first)
        self._lru: OrderedDict[str, tuple[OffloadKey | None, int]] = OrderedDict()
        self._disk_used_bytes: int = 0
        self._pinned_paths: dict[str, int] = {}
        self._evicted_count: int = 0

        # Fast path-existence index (warmed by startup scan + updated on store/evict)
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
                # File disappeared externally; scrub stale metadata
                prev = self._lru.pop(p, None)
                self._known_present.discard(p)
                if prev is not None:
                    self._disk_used_bytes = max(0, self._disk_used_bytes - prev[1])
                return LookupResult.MISS
        # Fallback check for files written by another process sharing root_dir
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

    def _slices_for(
        self, keys: Sequence[OffloadKey], slot_ids: Sequence[int]
    ) -> tuple[list[memoryview], int]:
        slices: list[memoryview] = []
        total_bytes = 0
        for key, slot_id in zip(keys, slot_ids):
            gid = get_offload_group_idx(key)
            gl = self.layout.group_by_id[gid]
            off = self.layout.slot_to_byte_offset(int(slot_id))
            slices.append(self._primary_view[off : off + gl.disk_bytes])
            total_bytes += gl.disk_bytes
        return slices, total_bytes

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
                slices, total_bytes = self._slices_for(keys_t, slots_t)
                if _HAS_FSIO_C and _batch_store_block_C is not None:
                    for p in paths_t:
                        os.makedirs(os.path.dirname(p), exist_ok=True)
                    tmp_paths = [p + _tmp_suffix() for p in paths_t]
                    _batch_store_block_C(
                        tmp_paths, list(paths_t), slices, self.use_o_direct
                    )
                else:
                    for p, sl in zip(paths_t, slices):
                        _store_slice_py(p, sl, self.use_o_direct)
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
                slices, total_bytes = self._slices_for(keys_t, slots_t)
                if _HAS_FSIO_C and _batch_load_block_C is not None:
                    _batch_load_block_C(list(paths_t), slices, self.use_o_direct)
                else:
                    for p, sl in zip(paths_t, slices):
                        _load_slice_py(p, sl, self.use_o_direct)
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
        """Allocate a write-pending slot for `key` (returns `(None, [])` if already
        present, or `(slot_id, evicted)` if allocated, or `(-1, [])` if full)."""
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
        """Evict all currently unpinned (ref_cnt == 0) chunks from RAM (leaves FS intact)."""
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
    """Multi-pool NUMA-1 RAM + quota-managed NVMe OffloadingManager."""

    def __init__(
        self,
        spec: "K31CompactTieringSpec",
        layout: K31CompactLayout,
        region: K31CompactSharedRegion,
        fs_tier: K31CompactFSTier | None,
    ) -> None:
        self._spec = spec
        self._layout = layout
        self._region = region
        self._fs_tier = fs_tier
        self._lock = threading.Lock()

        policy_cls = CachePolicyFactory.get_cache_policy_cls(
            spec.eviction_policy, spec.cache_policy_module_path
        )
        self._pools: dict[int, _CompactPoolCache] = {
            p.pool_id: _CompactPoolCache(p, policy_cls) for p in layout.pools
        }

        self._job_counter = 0
        # req_id -> (keys, slot_ids, req_context) pending FS->RAM promotion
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
    def shared_region(self) -> K31CompactSharedRegion:
        return self._region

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
        """Flush queued promotions and block until all FS tasks finish (for tests/shutdown)."""
        self._flush_promotions()
        if self._fs_tier is not None:
            self._fs_tier.drain()
            self._poll_fs()

    def evict_all_primary_ram(self) -> int:
        """Evict all unpinned RAM slots while keeping NVMe FS files intact."""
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
                # Already cached or in-flight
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
        return [
            {
                "k31_compact_total_slots": self._layout.total_slots,
                "k31_compact_ram_bytes": self._layout.total_bytes,
                "k31_compact_numa_node": (
                    self._region.numa_result.requested_node
                    if self._region.numa_result.requested_node is not None
                    else -1
                ),
                "k31_compact_numa_applied": self._region.numa_result.applied,
                "k31_compact_namespace": self._spec.namespace_id,
            }
        ]

    @override
    def shutdown(self) -> None:
        if self._fs_tier is not None:
            self._fs_tier.shutdown()
            self._fs_tier = None
        self._region.cleanup()


# ---- Worker-Side Compact DMA Engine --------------------------------------------


@dataclass(slots=True)
class _PendingCUDATransfer:
    job_id: int
    start_event: torch.Event
    end_event: torch.Event
    num_bytes: int
    success: bool = True


class K31CompactOffloadingWorker(OffloadingWorker):
    """Per-rank worker performing compact sliced transfers with single-copy dedup.

    - Replicated groups (e.g. DSpark Group 7, `is_replicated=True`):
        * Store: ONLY rank 0 writes; ranks 1..TP-1 skip DMA (0 bytes transferred).
        * Load:  ALL ranks read from the single canonical slot at rank_offset=0.
    - Sharded groups (Groups 0..5 KDA, Group 6 DSA):
        * Store & Load: each rank transfers its exact `page_size_bytes` slice at
          `slot_base + rank * chunk_bytes_per_rank`.
    - On CUDA: uses a bounded contiguous pinned staging buffer (`staging_bytes_per_rank`)
      so the NUMA-1 mmap stays unpinned (zero `cudaHostRegister` fragmentation and
      zero NUMA-0 lock pressure).
    - On CPU (unit tests): performs exact zero-CUDA `ctypes.memmove` byte copies.
    """

    def __init__(
        self,
        kv_caches: CanonicalKVCaches,
        layout: K31CompactLayout,
        region: K31CompactSharedRegion,
        rank: int,
        *,
        staging_bytes: int = DEFAULT_STAGING_BYTES_PER_RANK,
    ) -> None:
        self._kv_caches = kv_caches
        self._layout = layout
        self._region = region
        self._rank = int(rank)
        self._blocks_per_chunk = layout.blocks_per_chunk

        first_device = kv_caches.tensors[0].tensor.device
        self._is_cuda = first_device.type == "cuda"
        self._device = first_device

        self._completed: deque[TransferResult] = deque()
        self._cuda_pending: deque[_PendingCUDATransfer] = deque()

        # Bounded pinned staging ring (allocated ONLY when running on CUDA!)
        self._staging_tensor: torch.Tensor | None = None
        self._staging_ptr: int = 0
        self._staging_bytes: int = 0
        self._store_stream: torch.cuda.Stream | None = None
        self._load_stream: torch.cuda.Stream | None = None
        self._expedited_stream: torch.cuda.Stream | None = None

        if self._is_cuda:
            max_page = max(g.page_size_bytes for g in layout.groups)
            cap = round_up(max(int(staging_bytes), max_page), PAGE_SIZE)
            self._staging_tensor = torch.empty(
                (cap,), dtype=torch.uint8, device="cpu", pin_memory=True
            )
            self._staging_ptr = int(self._staging_tensor.data_ptr())
            self._staging_bytes = cap
            self._store_stream = torch.cuda.Stream(device=self._device)
            self._load_stream = torch.cuda.Stream(device=self._device)
            self._expedited_stream = torch.cuda.Stream(device=self._device)

        # Cumulative stats for diagnostics/tests
        self.total_store_bytes: int = 0
        self.total_load_bytes: int = 0
        self.skipped_replicated_store_ops: int = 0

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

            # Single-copy replicated-group dedup: only rank 0 writes on store!
            if gpu_to_cpu and gl.is_replicated and self._rank != 0:
                self.skipped_replicated_store_ops += g.group_size
                cpu_offset = cpu_end
                continue

            group_slots = cpu_slots[cpu_offset:cpu_end]
            # For BLHNC packed layout, each group has 1 CanonicalKVCacheRef spanning
            # `[0, gl.page_size_bytes)`. Support >1 ref cleanly as sequential offsets.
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

    def _exec_cuda(
        self,
        job_id: int,
        ops_list: list[tuple[int, int, int]],
        gpu_to_cpu: bool,
        expedited: bool,
    ) -> bool:
        from vllm import _custom_ops as ops

        stream = (
            self._store_stream
            if gpu_to_cpu
            else (self._expedited_stream if expedited else self._load_stream)
        )
        assert stream is not None and self._staging_ptr != 0

        stream.wait_stream(torch.cuda.current_stream(self._device))
        start_ev = torch.Event(enable_timing=True)
        end_ev = torch.Event(enable_timing=True)

        total_bytes = 0
        success = True
        is_src_access_order_any = not gpu_to_cpu

        # Pack copy segments into bounded pinned staging batches <= _staging_bytes,
        # dispatching each batch through vLLM's native ops.swap_blocks_batch on `stream`.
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
                "[k31-compact-offload] CUDA %s transfer failed for job %d",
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
            return self._exec_cuda(job_id, ops_list, gpu_to_cpu=True, expedited=False)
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
            return self._exec_cuda(
                job_id, ops_list, gpu_to_cpu=False, expedited=expedited
            )
        return self._exec_cpu(job_id, ops_list, gpu_to_cpu=False)

    @override
    def get_finished(self) -> list[TransferResult]:
        out: list[TransferResult] = []
        while self._completed:
            out.append(self._completed.popleft())
        while self._cuda_pending:
            tr = self._cuda_pending[0]
            if not tr.end_event.query():
                break
            self._cuda_pending.popleft()
            elapsed = (
                tr.start_event.elapsed_time(tr.end_event) * 1e-3 if tr.success else None
            )
            out.append(
                TransferResult(
                    job_id=tr.job_id,
                    success=tr.success,
                    transfer_size=tr.num_bytes if tr.success else 0,
                    transfer_time=elapsed,
                )
            )
        return out

    @override
    def wait(self, job_ids: set[int]) -> None:
        for tr in self._cuda_pending:
            if tr.job_id in job_ids:
                tr.end_event.synchronize()

    @override
    def shutdown(self) -> None:
        for tr in self._cuda_pending:
            with contextlib.suppress(RuntimeError):
                tr.end_event.synchronize()
        self._cuda_pending.clear()
        self._completed.clear()
        self._staging_tensor = None
        self._region.cleanup()


# ---- Out-of-Tree OffloadingSpec Entry Point ------------------------------------


class K31CompactTieringSpec(OffloadingSpec):
    """Out-of-tree OffloadingSpec for compact, NUMA-1, deduplicated K3.1 KV offloading."""

    # Signals Phase-0 worker.py patch to register exact per-group compact slices.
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
        self.numa_strict: bool = bool(ec.get("numa_strict", False))
        self.eviction_policy: str = str(ec.get("eviction_policy", "arc"))
        self.cache_policy_module_path: str | None = ec.get("cache_policy_module_path")
        self.staging_bytes_per_rank: int = int(
            ec.get("staging_bytes_per_rank", DEFAULT_STAGING_BYTES_PER_RANK)
        )
        self.shm_dir: str = str(ec.get("shm_dir", "/dev/shm"))

        # Parse FS tier settings from top-level keys OR Tiering-style `secondary_tiers`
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

        replicated_override = ec.get("replicated_group_ids")
        self.layout = K31CompactLayout(
            config=config,
            cpu_bytes_to_use=self.cpu_bytes_to_use,
            replicated_group_ids=replicated_override,
        )
        self.namespace_id, self.namespace_config = compute_k31_namespace(
            config, self.layout, ec
        )

        self._manager: K31CompactTieringManager | None = None
        self._worker: K31CompactOffloadingWorker | None = None

    @override
    def get_manager(self) -> OffloadingManager:
        if self._manager is None:
            region = K31CompactSharedRegion(
                engine_id=self.config.engine_id,
                total_bytes=self.layout.total_bytes,
                is_creator_preferred=True,
                numa_node=self.numa_node,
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
                    primary_byte_view=region.byte_view,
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
                region=region,
                fs_tier=fs_tier,
            )
            logger.info(
                "[k31-compact-offload] Initialized manager: ns=%s, total_ram=%.2f GiB "
                "(%d pools, %d slots), numa=%s(%s), fs=%s (quota=%.2f GiB, o_direct=%s)",
                self.namespace_id,
                self.layout.total_bytes / (1 << 30),
                len(self.layout.pools),
                self.layout.total_slots,
                region.numa_result.requested_node,
                region.numa_result.mode,
                fs_tier.base_dir if fs_tier else "disabled",
                (fs_tier.max_disk_bytes / (1 << 30)) if fs_tier else 0.0,
                fs_tier.use_o_direct if fs_tier else False,
            )
        return self._manager

    @override
    def get_worker(self, kv_caches: CanonicalKVCaches) -> OffloadingWorker:
        if self._worker is None:
            region = K31CompactSharedRegion(
                engine_id=self.config.engine_id,
                total_bytes=self.layout.total_bytes,
                is_creator_preferred=False,
                numa_node=self.numa_node,
                numa_strict=self.numa_strict,
                populate=False,
                shm_dir=self.shm_dir,
                unlink_on_cleanup=False,
            )
            self._worker = K31CompactOffloadingWorker(
                kv_caches=kv_caches,
                layout=self.layout,
                region=region,
                rank=self.config.parallel.rank,
                staging_bytes=self.staging_bytes_per_rank,
            )
        return self._worker
