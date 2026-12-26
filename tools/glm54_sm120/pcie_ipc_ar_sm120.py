#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""vLLM communicator backend for SM120 PCIe Gen5 CUDA IPC AllReduce (TP4 & 2-level TP8).

Wraps `glm54_launch_pcie_ipc_allreduce_bf16_sm120` and the raw `cudaMalloc` IPC
lifecycle helpers compiled into `libglm54_loop_boundary_sm120.so`:
  - Strictly inbound-pull over PCIe Gen5 CUDA IPC peer pointers (zero outbound
    multi-peer writes, `.SYS` release/poll/pull, zero `CCTL.IVALL`, zero spills).
  - 2-level hierarchical NUMA topology for TP8 (`NUMA0 {0..3} <-> NUMA1 {4..7}`,
    cross-NUMA partner `rank ^ 4`) opening only 4 IPC handles per GPU (3 for TP4).
  - Per-CTA device-side `dev_gen_counter[cta_id]` enabling infinite zero-host-barrier
    CUDA Graph replays across dynamically interleaved batch sizes and eager calls.
  - Opt-in via `VLLM_MOET_GLM54_PCIE_IPC_AR=1`, with `VLLM_MOET_GLM54_PCIE_IPC_MAX_BYTES`
    defaulting to `3145728` (3 MiB = `T <= 256` at `H = 6144` BF16) so large prefill
    chunks fall through cleanly to `PYNCCL`.
"""
from __future__ import annotations

import ctypes
import logging
import os
import socket
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

ENV_ENABLE = "VLLM_MOET_GLM54_PCIE_IPC_AR"
ENV_MAX_BYTES = "VLLM_MOET_GLM54_PCIE_IPC_MAX_BYTES"
ENV_MAX_CTAS = "VLLM_MOET_GLM54_PCIE_IPC_MAX_CTAS"
ENV_MODE = "VLLM_MOET_GLM54_PCIE_IPC_MODE"
ENV_HRING_CTAS = "VLLM_MOET_GLM54_PCIE_IPC_HRING_CTAS"
ENV_FUSED_NORM = "VLLM_MOET_GLM54_HRING_FUSED_NORM"
ENV_BOUNDARY_SO = "VLLM_MOET_GLM54_BOUNDARY_SO"

SUPPORTED_WORLD_SIZES: tuple[int, ...] = (4, 8)
CHUNK_ELEMS: int = 6144
CHUNK_BYTES: int = CHUNK_ELEMS * 2  # 12,288 bytes (4 KiB-aligned)
ALIGN_BYTES: int = 4096
MAX_SAFE_CTAS_CAP: int = 128
HRING_MAX_CTAS_CAP: int = 64
DEFAULT_HRING_CTAS: int = 64
DEFAULT_MAX_BYTES: int = 3 * 1024 * 1024  # 3,145,728 bytes (256 * 6144 BF16)
IPC_HANDLE_BYTES: int = 64

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSY = frozenset({"0", "false", "no", "off"})

LAUNCH_ARGTYPES: tuple[Any, ...] = (
    ctypes.c_int,                    # tp_size
    ctypes.c_void_p,                 # input
    ctypes.c_void_p,                 # output
    ctypes.POINTER(ctypes.c_void_p), # island_data[4]
    ctypes.POINTER(ctypes.c_void_p), # island_flags[4]
    ctypes.c_void_p,                 # local_numa_buf
    ctypes.c_void_p,                 # local_numa_flag
    ctypes.c_void_p,                 # cross_numa_buf
    ctypes.c_void_p,                 # cross_numa_flag
    ctypes.c_int64,                  # slot_stride_bytes
    ctypes.c_int32,                  # rank
    ctypes.c_uint32,                 # gen
    ctypes.c_void_p,                 # dev_gen_counter
    ctypes.c_int32,                  # max_safe_ctas
    ctypes.c_int64,                  # numel
    ctypes.c_void_p,                 # stream
)

LAUNCH_HRING_ARGTYPES: tuple[Any, ...] = (
    ctypes.c_int,     # tp_size
    ctypes.c_void_p,  # input
    ctypes.c_void_p,  # output
    ctypes.c_void_p,  # next_ring_buf
    ctypes.c_void_p,  # next_ring_flags
    ctypes.c_void_p,  # partner_buf
    ctypes.c_void_p,  # partner_flags
    ctypes.c_void_p,  # my_ring_buf
    ctypes.c_void_p,  # my_ring_flags
    ctypes.c_void_p,  # my_partner_buf
    ctypes.c_void_p,  # my_partner_flags
    ctypes.c_void_p,  # local_bar_cnt
    ctypes.c_void_p,  # local_bar_sense
    ctypes.c_void_p,  # dev_gen
    ctypes.c_int64,   # step_bytes
    ctypes.c_int32,   # rank
    ctypes.c_int32,   # nctas
    ctypes.c_int64,   # numel
    ctypes.c_void_p,  # stream
)

LAUNCH_HRING_NORM_ARGTYPES: tuple[Any, ...] = (
    ctypes.c_int,     # tp_size
    ctypes.c_void_p,  # input
    ctypes.c_void_p,  # residual_in (nullable)
    ctypes.c_void_p,  # norm_weight
    ctypes.c_void_p,  # residual_out
    ctypes.c_void_p,  # normed_out
    ctypes.c_void_p,  # next_ring_buf
    ctypes.c_void_p,  # next_ring_flags
    ctypes.c_void_p,  # partner_buf
    ctypes.c_void_p,  # partner_flags
    ctypes.c_void_p,  # my_ring_buf
    ctypes.c_void_p,  # my_ring_flags
    ctypes.c_void_p,  # my_partner_buf
    ctypes.c_void_p,  # my_partner_flags
    ctypes.c_void_p,  # local_bar_cnt
    ctypes.c_void_p,  # local_bar_sense
    ctypes.c_void_p,  # dev_gen
    ctypes.c_int64,   # step_bytes
    ctypes.c_int32,   # rank
    ctypes.c_int32,   # max_nctas
    ctypes.c_float,   # rms_eps
    ctypes.c_int32,   # num_tokens
    ctypes.c_void_p,  # stream
)

ALLOC_ARENA_ARGTYPES: tuple[Any, ...] = (
    ctypes.c_int32,                   # device_id
    ctypes.c_size_t,                  # total_bytes
    ctypes.POINTER(ctypes.c_void_p),  # out_dev_ptr
    ctypes.POINTER(ctypes.c_uint8),   # out_ipc_handle_64[64]
)

OPEN_PEER_ARGTYPES: tuple[Any, ...] = (
    ctypes.c_int32,                   # local_device_id
    ctypes.c_int32,                   # peer_device_id
    ctypes.POINTER(ctypes.c_uint8),   # peer_ipc_handle_64[64]
    ctypes.POINTER(ctypes.c_void_p),  # out_peer_ptr
)

CLOSE_PEER_ARGTYPES: tuple[Any, ...] = (
    ctypes.c_int32,   # local_device_id
    ctypes.c_void_p,  # peer_ptr
)

FREE_ARENA_ARGTYPES: tuple[Any, ...] = (
    ctypes.c_int32,   # local_device_id
    ctypes.c_void_p,  # dev_ptr
)


def _align_up(n: int, align: int = ALIGN_BYTES) -> int:
    return ((n + align - 1) // align) * align


def is_pcie_ipc_ar_enabled(environ: Mapping[str, str] | None = None) -> bool:
    env = os.environ if environ is None else environ
    return env.get(ENV_ENABLE, "").strip().lower() in _TRUTHY


def parse_max_ipc_bytes(environ: Mapping[str, str] | None = None) -> int:
    env = os.environ if environ is None else environ
    raw = env.get(ENV_MAX_BYTES, "").strip()
    if not raw:
        return DEFAULT_MAX_BYTES
    val = int(raw)
    if val < 16:
        raise ValueError(f"{ENV_MAX_BYTES} must be >= 16 bytes, got {val}")
    return val


def parse_max_safe_ctas(environ: Mapping[str, str] | None = None) -> int:
    env = os.environ if environ is None else environ
    raw = env.get(ENV_MAX_CTAS, "").strip()
    if not raw:
        return MAX_SAFE_CTAS_CAP
    val = int(raw)
    if val < 1 or val > MAX_SAFE_CTAS_CAP:
        raise ValueError(
            f"{ENV_MAX_CTAS} must be in [1, {MAX_SAFE_CTAS_CAP}], got {val}"
        )
    return val


@dataclass(frozen=True)
class IpcArenaLayout:
    """Byte offsets inside each GPU's single contiguous `cudaMalloc` IPC arena."""

    tp_size: int
    max_safe_ctas: int
    slot_stride_bytes: int
    intra_data_off: int
    intra_flag_off: int
    numa_data_off: int | None
    numa_flag_off: int | None
    dev_gen_off: int
    total_bytes: int


def compute_ipc_arena_layout(
    tp_size: int,
    max_safe_ctas: int = MAX_SAFE_CTAS_CAP,
) -> IpcArenaLayout:
    if tp_size not in SUPPORTED_WORLD_SIZES:
        raise ValueError(
            f"Unsupported tp_size={tp_size}; expected one of {SUPPORTED_WORLD_SIZES}"
        )
    if max_safe_ctas < 1 or max_safe_ctas > MAX_SAFE_CTAS_CAP:
        raise ValueError(
            f"max_safe_ctas must be in [1, {MAX_SAFE_CTAS_CAP}], got {max_safe_ctas}"
        )
    slot_stride_bytes = max_safe_ctas * CHUNK_BYTES
    flag_region_bytes = _align_up(max_safe_ctas * 4, ALIGN_BYTES)
    intra_data_off = 0
    intra_flag_off = 2 * slot_stride_bytes
    if tp_size == 8:
        numa_data_off: int | None = intra_flag_off + flag_region_bytes
        numa_flag_off: int | None = numa_data_off + 2 * slot_stride_bytes
        dev_gen_off = numa_flag_off + flag_region_bytes
    else:
        numa_data_off = None
        numa_flag_off = None
        dev_gen_off = intra_flag_off + flag_region_bytes
    total_bytes = dev_gen_off + flag_region_bytes
    return IpcArenaLayout(
        tp_size=tp_size,
        max_safe_ctas=max_safe_ctas,
        slot_stride_bytes=slot_stride_bytes,
        intra_data_off=intra_data_off,
        intra_flag_off=intra_flag_off,
        numa_data_off=numa_data_off,
        numa_flag_off=numa_flag_off,
        dev_gen_off=dev_gen_off,
        total_bytes=total_bytes,
    )


def required_peer_ranks(
    rank: int,
    tp_size: int,
) -> tuple[tuple[int, int, int, int], tuple[int, ...], int | None, tuple[int, ...]]:
    """Return `(island_ranks, intra_peers, cross_peer, all_peers)` for `rank`.

    TP4 opens 3 intra-island peer handles; hierarchical TP8 opens 3 intra-NUMA
    peer handles plus 1 cross-NUMA partner handle (`rank ^ 4`) = 4 handles total.
    """
    if tp_size not in SUPPORTED_WORLD_SIZES:
        raise ValueError(
            f"Unsupported tp_size={tp_size}; expected one of {SUPPORTED_WORLD_SIZES}"
        )
    if rank < 0 or rank >= tp_size:
        raise ValueError(f"rank={rank} out of range [0, {tp_size})")
    island_base = (rank // 4) * 4
    island_ranks = (
        island_base,
        island_base + 1,
        island_base + 2,
        island_base + 3,
    )
    intra_peers = tuple(r for r in island_ranks if r != rank)
    cross_peer = (rank ^ 4) if tp_size == 8 else None
    all_peers = intra_peers + ((cross_peer,) if cross_peer is not None else ())
    return island_ranks, intra_peers, cross_peer, all_peers


@dataclass(frozen=True)
class HRingArenaLayout:
    """Byte offsets inside each GPU's single contiguous `cudaMalloc` HRing-1Ap arena."""

    tp_size: int
    nctas: int
    step_bytes: int
    ring_buf_off: int
    part_buf_off: int | None
    ring_flag_off: int
    part_flag_off: int | None
    bar_cnt_off: int
    bar_sense_off: int
    dev_gen_off: int
    total_bytes: int


def compute_hring_arena_layout(
    tp_size: int,
    max_bytes: int = DEFAULT_MAX_BYTES,
    nctas: int = DEFAULT_HRING_CTAS,
) -> HRingArenaLayout:
    if tp_size not in SUPPORTED_WORLD_SIZES:
        raise ValueError(
            f"Unsupported tp_size={tp_size}; expected one of {SUPPORTED_WORLD_SIZES}"
        )
    if nctas < 1 or nctas > HRING_MAX_CTAS_CAP:
        raise ValueError(f"hring nctas must be in [1, {HRING_MAX_CTAS_CAP}], got {nctas}")
    max_u4 = max(1, max_bytes // 16)
    chunk_u4 = (max_u4 + nctas - 1) // nctas
    slice_u4 = (chunk_u4 + 3) // 4
    step_u4 = nctas * ((slice_u4 + 7) & ~7)
    step_bytes = _align_up(step_u4 * 16, ALIGN_BYTES)
    ring_buf_off = 0
    cursor = 4 * 6 * step_bytes  # 4 slots x 6 ring steps
    if tp_size == 8:
        part_buf_off: int | None = cursor
        cursor += 4 * step_bytes  # 4 slots x 1 cross-NUMA step
    else:
        part_buf_off = None
    ring_flag_off = cursor
    cursor += _align_up(6 * HRING_MAX_CTAS_CAP * 4, ALIGN_BYTES)
    if tp_size == 8:
        part_flag_off: int | None = cursor
        cursor += _align_up(HRING_MAX_CTAS_CAP * 4, ALIGN_BYTES)
    else:
        part_flag_off = None
    bar_cnt_off = cursor
    bar_sense_off = cursor + 64
    cursor += ALIGN_BYTES
    dev_gen_off = cursor
    cursor += _align_up(HRING_MAX_CTAS_CAP * 4, ALIGN_BYTES)
    return HRingArenaLayout(
        tp_size=tp_size,
        nctas=nctas,
        step_bytes=step_bytes,
        ring_buf_off=ring_buf_off,
        part_buf_off=part_buf_off,
        ring_flag_off=ring_flag_off,
        part_flag_off=part_flag_off,
        bar_cnt_off=bar_cnt_off,
        bar_sense_off=bar_sense_off,
        dev_gen_off=dev_gen_off,
        total_bytes=cursor,
    )


@dataclass
class BoundBoundaryIpcLib:
    path: str
    cdll: Any
    launch_bf16: Any
    alloc_arena: Any
    open_peer: Any
    close_peer: Any
    free_arena: Any
    launch_hring_bf16: Any = None
    launch_hring_norm_bf16: Any = None


def _candidate_so_paths(explicit: str | Path | None = None) -> list[Path]:
    cands: list[Path] = []
    if explicit is not None:
        cands.append(Path(explicit))
    env_p = os.environ.get(ENV_BOUNDARY_SO, "").strip()
    if env_p:
        cands.append(Path(env_p))
    cands.append(Path("/opt/vllm-moet/glm54_sm120/lib/libglm54_loop_boundary_sm120.so"))
    cands.append(
        Path(__file__).resolve().parent
        / "kernels"
        / "build"
        / "libglm54_loop_boundary_sm120.so"
    )
    seen: set[str] = set()
    uniq: list[Path] = []
    for p in cands:
        key = str(p)
        if key not in seen:
            seen.add(key)
            uniq.append(p)
    return uniq


def load_boundary_ipc_lib(
    so_path: str | Path | None = None,
) -> BoundBoundaryIpcLib | None:
    for cand in _candidate_so_paths(so_path):
        if not cand.is_file():
            continue
        try:
            lib = ctypes.CDLL(str(cand))
            launch_bf16 = lib.glm54_launch_pcie_ipc_allreduce_bf16_sm120
            alloc_arena = lib.glm54_pcie_ipc_alloc_arena_sm120
            open_peer = lib.glm54_pcie_ipc_open_peer_sm120
            close_peer = lib.glm54_pcie_ipc_close_peer_sm120
            free_arena = lib.glm54_pcie_ipc_free_arena_sm120
        except (OSError, AttributeError) as exc:
            logger.warning(
                "Failed to load SM120 PCIe IPC symbols from %s: %s", cand, exc
            )
            continue

        launch_bf16.argtypes = list(LAUNCH_ARGTYPES)
        launch_bf16.restype = ctypes.c_int
        launch_hring_bf16 = getattr(lib, "glm54_launch_hring_allreduce_bf16_sm120", None)
        if launch_hring_bf16 is not None:
            launch_hring_bf16.argtypes = list(LAUNCH_HRING_ARGTYPES)
            launch_hring_bf16.restype = ctypes.c_int
        launch_hring_norm_bf16 = getattr(
            lib, "glm54_launch_hring_allreduce_norm_bf16_sm120", None
        )
        if launch_hring_norm_bf16 is not None:
            launch_hring_norm_bf16.argtypes = list(LAUNCH_HRING_NORM_ARGTYPES)
            launch_hring_norm_bf16.restype = ctypes.c_int
        alloc_arena.argtypes = list(ALLOC_ARENA_ARGTYPES)
        alloc_arena.restype = ctypes.c_int
        open_peer.argtypes = list(OPEN_PEER_ARGTYPES)
        open_peer.restype = ctypes.c_int
        close_peer.argtypes = list(CLOSE_PEER_ARGTYPES)
        close_peer.restype = ctypes.c_int
        free_arena.argtypes = list(FREE_ARENA_ARGTYPES)
        free_arena.restype = ctypes.c_int
        return BoundBoundaryIpcLib(
            path=str(cand),
            cdll=lib,
            launch_bf16=launch_bf16,
            alloc_arena=alloc_arena,
            open_peer=open_peer,
            close_peer=close_peer,
            free_arena=free_arena,
            launch_hring_bf16=launch_hring_bf16,
            launch_hring_norm_bf16=launch_hring_norm_bf16,
        )
    return None


def _is_ubatching_enabled() -> bool:
    try:
        from vllm.config import get_current_vllm_config_or_none

        cfg = get_current_vllm_config_or_none()
        if cfg is None:
            return False
        par = getattr(cfg, "parallel_config", None)
        return bool(getattr(par, "use_ubatching", False))
    except Exception:
        return False


def _check_same_node(group: Any, dist_mod: Any, world_size: int) -> bool:
    if dist_mod is dist:
        try:
            from vllm.distributed.parallel_state import in_the_same_node_as

            return all(in_the_same_node_as(group, source_rank=0))
        except Exception:
            pass
    hosts: list[Any] = [None] * world_size
    dist_mod.all_gather_object(hosts, socket.gethostname(), group=group)
    return len(set(hosts)) == 1


class Sm120PcieIpcAllReduce:
    """SM120 PCIe Gen5 inbound-pull CUDA IPC AllReduce communicator for TP4 / TP8.

    Initialization runs collective checks over `group` (vLLM's `cpu_group`) so
    any precondition, allocation, or P2P failure causes EVERY rank in the group
    to roll back cleanly and disable this backend in lockstep (falling through
    to `PYNCCL` with zero risk of asymmetric deadlock).
    """

    def __init__(
        self,
        group: Any,
        device: int | str | torch.device,
        *,
        max_bytes: int | None = None,
        max_safe_ctas: int | None = None,
        so_path: str | Path | None = None,
        _lib_override: BoundBoundaryIpcLib | None = None,
        _dist_module: Any | None = None,
        _allow_non_cuda_for_test: bool = False,
    ) -> None:
        self.disabled: bool = True
        self.group = group
        self._dist = dist if _dist_module is None else _dist_module
        self._allow_non_cuda_for_test = _allow_non_cuda_for_test
        if isinstance(device, int):
            self.device = torch.device(f"cuda:{device}")
        else:
            self.device = torch.device(device)
        if (
            not _allow_non_cuda_for_test
            and self.device.type == "cuda"
            and self.device.index is None
        ):
            self.device = torch.device(f"cuda:{torch.cuda.current_device()}")
        self.world_size: int = int(self._dist.get_world_size(group))
        self.rank: int = int(self._dist.get_rank(group))

        self._lib: BoundBoundaryIpcLib | None = None
        self._launch_fn: Any = None
        self._local_device_id: int = (
            int(self.device.index) if self.device.index is not None else -1
        )
        self._local_arena_ptr: int = 0
        self._opened_peer_ptrs: list[int] = []
        self._island_data_arr = (ctypes.c_void_p * 4)(0, 0, 0, 0)
        self._island_flag_arr = (ctypes.c_void_p * 4)(0, 0, 0, 0)
        self._local_numa_buf: int = 0
        self._local_numa_flag: int = 0
        self._cross_numa_buf: int = 0
        self._cross_numa_flag: int = 0
        self._dev_gen_ptr: int = 0
        self.layout: IpcArenaLayout | None = None
        self.hring_layout: HRingArenaLayout | None = None
        self._use_hring: bool = False
        self._use_hring_fused_norm: bool = False
        self._launch_hring_fn: Any = None
        self._launch_hring_norm_fn: Any = None
        self._hring_next_buf: int = 0
        self._hring_next_flags: int = 0
        self._hring_part_buf: int = 0
        self._hring_part_flags: int = 0
        self._hring_my_buf: int = 0
        self._hring_my_flags: int = 0
        self._hring_my_part_buf: int = 0
        self._hring_my_part_flags: int = 0
        self._hring_bar_cnt: int = 0
        self._hring_bar_sense: int = 0
        self.max_bytes: int = 0
        self.max_numel: int = 0

        # 1. Static local checks + collective validation (never asymmetric).
        local_reason = ""
        if self.world_size not in SUPPORTED_WORLD_SIZES:
            local_reason = (
                f"unsupported world_size={self.world_size} "
                f"(supported: {SUPPORTED_WORLD_SIZES})"
            )
        elif not _allow_non_cuda_for_test and (
            self.device.type != "cuda" or self.device.index is None
        ):
            local_reason = f"requires indexed CUDA device, got {self.device}"
        elif _is_ubatching_enabled():
            local_reason = "does not support DBO/use_ubatching"

        if not local_reason:
            try:
                resolved_max_bytes = (
                    parse_max_ipc_bytes() if max_bytes is None else int(max_bytes)
                )
                resolved_ctas = (
                    parse_max_safe_ctas()
                    if max_safe_ctas is None
                    else int(max_safe_ctas)
                )
                if resolved_max_bytes < 16:
                    raise ValueError(f"max_bytes must be >= 16, got {resolved_max_bytes}")
                self.layout = compute_ipc_arena_layout(self.world_size, resolved_ctas)
                self.max_bytes = resolved_max_bytes
                # Round down to a multiple of 8 BF16 elements (16 bytes).
                self.max_numel = (resolved_max_bytes // 2) & ~7
            except Exception as exc:
                local_reason = f"invalid IPC configuration: {exc}"

        if not local_reason:
            lib = (
                _lib_override
                if _lib_override is not None
                else load_boundary_ipc_lib(so_path)
            )
            if lib is None:
                local_reason = "libglm54_loop_boundary_sm120.so not found or missing IPC symbols"
            else:
                self._lib = lib
                mode_env = os.environ.get(ENV_MODE, "hring").strip().lower()
                if mode_env != "pull" and getattr(lib, "launch_hring_bf16", None) is not None:
                    hring_ctas_raw = os.environ.get(ENV_HRING_CTAS, "").strip()
                    hring_ctas = int(hring_ctas_raw) if hring_ctas_raw else DEFAULT_HRING_CTAS
                    self.hring_layout = compute_hring_arena_layout(
                        self.world_size, self.max_bytes, hring_ctas
                    )
                    self._use_hring = True

        # Collective precondition gate + single-node verification.
        pre_reasons: list[Any] = [None] * self.world_size
        self._dist.all_gather_object(pre_reasons, local_reason, group=group)
        if any(pre_reasons):
            first = next(r for r in pre_reasons if r)
            logger.warning(
                "SM120 PCIe IPC AllReduce disabled (falling back to PYNCCL): %s",
                first,
            )
            return

        if not _check_same_node(group, self._dist, self.world_size):
            logger.warning(
                "SM120 PCIe IPC AllReduce disabled: TP ranks span multiple nodes."
            )
            return

        assert self.layout is not None and self._lib is not None

        # 2. Allocate local zero-initialized contiguous cudaMalloc arena + export 64B IPC handle.
        dev_id = (
            self._local_device_id
            if self._local_device_id >= 0
            else self.rank
        )
        self._local_device_id = dev_id
        local_ptr_box = ctypes.c_void_p(0)
        handle_buf = (ctypes.c_uint8 * IPC_HANDLE_BYTES)()
        alloc_total_bytes = (
            self.hring_layout.total_bytes if self._use_hring and self.hring_layout is not None
            else self.layout.total_bytes
        )
        alloc_err = int(
            self._lib.alloc_arena(
                dev_id,
                alloc_total_bytes,
                ctypes.byref(local_ptr_box),
                handle_buf,
            )
        )
        if alloc_err == 0 and local_ptr_box.value:
            self._local_arena_ptr = int(local_ptr_box.value)
            local_alloc_payload: tuple[int, int, bytes] = (
                0,
                dev_id,
                bytes(handle_buf),
            )
        else:
            local_alloc_payload = (alloc_err if alloc_err != 0 else -1, dev_id, b"")

        # Collective handle exchange (also acts as host barrier after cudaMemset+cudaDeviceSynchronize).
        gathered: list[Any] = [None] * self.world_size
        self._dist.all_gather_object(gathered, local_alloc_payload, group=group)

        alloc_failed = any(item[0] != 0 or len(item[2]) != IPC_HANDLE_BYTES for item in gathered)
        peer_dev_ids = [int(item[1]) for item in gathered]
        distinct_devices = len(set(peer_dev_ids)) == self.world_size
        if alloc_failed or not distinct_devices:
            logger.warning(
                "SM120 PCIe IPC AllReduce disabled: arena allocation failed or "
                "non-distinct device IDs (%s); falling back to PYNCCL.",
                peer_dev_ids,
            )
            self.destroy()
            return

        # 3. Verify P2P + open ONLY the required peers (HRing: 1 for TP4, 2 for TP8; Pull: 3/4).
        island_ranks, _intra_peers, cross_peer, pull_peers = required_peer_ranks(
            self.rank, self.world_size
        )
        next_ring_peer = island_ranks[((self.rank & 3) + 1) & 3]
        if self._use_hring:
            all_peers: tuple[int, ...] = (
                (next_ring_peer, cross_peer) if cross_peer is not None else (next_ring_peer,)
            )
        else:
            all_peers = pull_peers
        base_ptrs: dict[int, int] = {self.rank: self._local_arena_ptr}
        open_err_msg = ""
        for peer_rank in all_peers:
            peer_handle_bytes: bytes = gathered[peer_rank][2]
            peer_handle_arr = (ctypes.c_uint8 * IPC_HANDLE_BYTES).from_buffer_copy(
                peer_handle_bytes
            )
            peer_ptr_box = ctypes.c_void_p(0)
            err = int(
                self._lib.open_peer(
                    dev_id,
                    peer_dev_ids[peer_rank],
                    peer_handle_arr,
                    ctypes.byref(peer_ptr_box),
                )
            )
            if err != 0 or not peer_ptr_box.value:
                open_err_msg = (
                    f"rank {self.rank} (dev {dev_id}) failed P2P/IPC open to "
                    f"peer rank {peer_rank} (dev {peer_dev_ids[peer_rank]}): cudaError_t={err}"
                )
                break
            p_val = int(peer_ptr_box.value)
            self._opened_peer_ptrs.append(p_val)
            base_ptrs[peer_rank] = p_val

        # Collective peer-open barrier + symmetric fail-closed rollback on any failure.
        open_results: list[Any] = [None] * self.world_size
        self._dist.all_gather_object(open_results, open_err_msg, group=group)
        if any(open_results):
            first_err = next(msg for msg in open_results if msg)
            logger.warning(
                "SM120 PCIe IPC AllReduce disabled (falling back to PYNCCL): %s",
                first_err,
            )
            self.destroy()
            return

        # 4. Precompute and cache constant kernel pointer arrays (zero per-call allocation).
        if self._use_hring and self.hring_layout is not None:
            hl = self.hring_layout
            nxt_base = base_ptrs[next_ring_peer]
            self._hring_next_buf = nxt_base + hl.ring_buf_off
            self._hring_next_flags = nxt_base + hl.ring_flag_off
            self._hring_my_buf = self._local_arena_ptr + hl.ring_buf_off
            self._hring_my_flags = self._local_arena_ptr + hl.ring_flag_off
            self._hring_bar_cnt = self._local_arena_ptr + hl.bar_cnt_off
            self._hring_bar_sense = self._local_arena_ptr + hl.bar_sense_off
            self._dev_gen_ptr = self._local_arena_ptr + hl.dev_gen_off
            if self.world_size == 8:
                assert (
                    hl.part_buf_off is not None
                    and hl.part_flag_off is not None
                    and cross_peer is not None
                )
                cross_base = base_ptrs[cross_peer]
                self._hring_part_buf = cross_base + hl.part_buf_off
                self._hring_part_flags = cross_base + hl.part_flag_off
                self._hring_my_part_buf = self._local_arena_ptr + hl.part_buf_off
                self._hring_my_part_flags = self._local_arena_ptr + hl.part_flag_off
            self._launch_hring_fn = self._lib.launch_hring_bf16
            self._launch_hring_norm_fn = getattr(
                self._lib, "launch_hring_norm_bf16", None
            )
            fused_norm_env = os.environ.get(ENV_FUSED_NORM, "1").strip().lower()
            self._use_hring_fused_norm = (
                self._launch_hring_norm_fn is not None
                and fused_norm_env not in _FALSY
            )
            self._launch_fn = self._lib.launch_bf16
            self.disabled = False
            if self.rank == 0:
                logger.info(
                    "Initialized SM120 PCIe IPC HRing-1Ap AllReduce: TP%d (%d peers/GPU, "
                    "arena=%.2f MiB/GPU, max_bytes=%d, max_numel=%d, nctas=%d, fused_norm=%s, lib=%s)",
                    self.world_size,
                    len(all_peers),
                    hl.total_bytes / (1024.0 * 1024.0),
                    self.max_bytes,
                    self.max_numel,
                    hl.nctas,
                    self._use_hring_fused_norm,
                    self._lib.path,
                )
            return

        for j, island_r in enumerate(island_ranks):
            b = base_ptrs[island_r]
            self._island_data_arr[j] = b + self.layout.intra_data_off
            self._island_flag_arr[j] = b + self.layout.intra_flag_off

        if self.world_size == 8:
            assert (
                self.layout.numa_data_off is not None
                and self.layout.numa_flag_off is not None
                and cross_peer is not None
            )
            self._local_numa_buf = self._local_arena_ptr + self.layout.numa_data_off
            self._local_numa_flag = self._local_arena_ptr + self.layout.numa_flag_off
            cross_base = base_ptrs[cross_peer]
            self._cross_numa_buf = cross_base + self.layout.numa_data_off
            self._cross_numa_flag = cross_base + self.layout.numa_flag_off
        else:
            self._local_numa_buf = 0
            self._local_numa_flag = 0
            self._cross_numa_buf = 0
            self._cross_numa_flag = 0

        self._dev_gen_ptr = self._local_arena_ptr + self.layout.dev_gen_off
        self._launch_fn = self._lib.launch_bf16
        self.disabled = False

        if self.rank == 0:
            logger.info(
                "Initialized SM120 PCIe IPC AllReduce: TP%d (%d peers/GPU, "
                "arena=%.2f MiB/GPU, max_bytes=%d, max_numel=%d, max_ctas=%d, lib=%s)",
                self.world_size,
                len(all_peers),
                self.layout.total_bytes / (1024.0 * 1024.0),
                self.max_bytes,
                self.max_numel,
                self.layout.max_safe_ctas,
                self._lib.path,
            )

    def should_use(self, input_: torch.Tensor) -> bool:
        """Deterministic predicate identical across all TP ranks."""
        if self.disabled:
            return False
        if input_.dtype is not torch.bfloat16:
            return False
        if not self._allow_non_cuda_for_test:
            if not input_.is_cuda or input_.device != self.device:
                return False
        if not input_.is_contiguous():
            return False
        numel = input_.numel()
        if numel <= 0 or numel > self.max_numel or (numel & 7) != 0:
            return False
        if (input_.data_ptr() & 15) != 0:
            return False
        return True

    def should_use_fused_norm(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        norm: Any,
    ) -> bool:
        """Deterministic predicate for fused HRing + ResidualAdd + RMSNorm (H=6144 BF16)."""
        if (
            self.disabled
            or not self._use_hring
            or not self._use_hring_fused_norm
            or self._launch_hring_norm_fn is None
            or self.hring_layout is None
        ):
            return False
        if hidden_states.dim() != 2 or hidden_states.shape[1] != CHUNK_ELEMS:
            return False
        if not self.should_use(hidden_states):
            return False
        if not getattr(norm, "has_weight", True):
            return False
        if getattr(norm, "variance_size_override", None) is not None:
            return False
        weight = getattr(norm, "weight", None)
        if (
            not isinstance(weight, torch.Tensor)
            or weight.dtype is not torch.bfloat16
            or weight.shape != (CHUNK_ELEMS,)
            or not weight.is_contiguous()
            or (weight.data_ptr() & 15) != 0
        ):
            return False
        if not self._allow_non_cuda_for_test:
            if not weight.is_cuda or weight.device != self.device:
                return False
        if getattr(norm, "variance_epsilon", None) is None:
            return False
        if residual is not None:
            if (
                residual.shape != hidden_states.shape
                or residual.dtype is not torch.bfloat16
                or not residual.is_contiguous()
                or (residual.data_ptr() & 15) != 0
            ):
                return False
            if not self._allow_non_cuda_for_test:
                if not residual.is_cuda or residual.device != self.device:
                    return False
        return True

    def all_reduce_rms_norm(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        norm: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Launch fused SM120 HRing + ResidualAdd + RMSNorm out-of-place (CUDA Graph safe)."""
        assert (
            not self.disabled
            and self._use_hring
            and self._launch_hring_norm_fn is not None
            and self.hring_layout is not None
        )
        hl = self.hring_layout
        residual_out = torch.empty_like(hidden_states)
        normed_out = torch.empty_like(hidden_states)
        stream_ptr = (
            0
            if self._allow_non_cuda_for_test
            else int(torch.cuda.current_stream(hidden_states.device).cuda_stream)
        )
        err = int(
            self._launch_hring_norm_fn(
                self.world_size,
                int(hidden_states.data_ptr()),
                int(residual.data_ptr()) if residual is not None else 0,
                int(norm.weight.data_ptr()),
                int(residual_out.data_ptr()),
                int(normed_out.data_ptr()),
                self._hring_next_buf,
                self._hring_next_flags,
                self._hring_part_buf,
                self._hring_part_flags,
                self._hring_my_buf,
                self._hring_my_flags,
                self._hring_my_part_buf,
                self._hring_my_part_flags,
                self._hring_bar_cnt,
                self._hring_bar_sense,
                self._dev_gen_ptr,
                hl.step_bytes,
                self.rank,
                hl.nctas,
                float(norm.variance_epsilon),
                int(hidden_states.shape[0]),
                stream_ptr,
            )
        )
        if err != 0:
            raise RuntimeError(
                f"glm54_launch_hring_allreduce_norm_bf16_sm120 failed with cudaError_t={err}"
            )
        return normed_out, residual_out

    def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
        """Launch SM120 PCIe IPC BF16 AllReduce out-of-place (CUDA Graph & eager safe)."""
        assert not self.disabled and self._launch_fn is not None and self.layout is not None
        out = torch.empty_like(input_)
        stream_ptr = (
            0
            if self._allow_non_cuda_for_test
            else int(torch.cuda.current_stream(input_.device).cuda_stream)
        )
        if self._use_hring and self._launch_hring_fn is not None and self.hring_layout is not None:
            hl = self.hring_layout
            err = int(
                self._launch_hring_fn(
                    self.world_size,
                    int(input_.data_ptr()),
                    int(out.data_ptr()),
                    self._hring_next_buf,
                    self._hring_next_flags,
                    self._hring_part_buf,
                    self._hring_part_flags,
                    self._hring_my_buf,
                    self._hring_my_flags,
                    self._hring_my_part_buf,
                    self._hring_my_part_flags,
                    self._hring_bar_cnt,
                    self._hring_bar_sense,
                    self._dev_gen_ptr,
                    hl.step_bytes,
                    self.rank,
                    hl.nctas,
                    int(input_.numel()),
                    stream_ptr,
                )
            )
            if err != 0:
                raise RuntimeError(
                    f"glm54_launch_hring_allreduce_bf16_sm120 failed with cudaError_t={err}"
                )
            return out
        err = int(
            self._launch_fn(
                self.world_size,
                int(input_.data_ptr()),
                int(out.data_ptr()),
                self._island_data_arr,
                self._island_flag_arr,
                self._local_numa_buf,
                self._local_numa_flag,
                self._cross_numa_buf,
                self._cross_numa_flag,
                self.layout.slot_stride_bytes,
                self.rank,
                0,
                self._dev_gen_ptr,
                self.layout.max_safe_ctas,
                int(input_.numel()),
                stream_ptr,
            )
        )
        if err != 0:
            raise RuntimeError(
                f"glm54_launch_pcie_ipc_allreduce_bf16_sm120 failed with cudaError_t={err}"
            )
        return out

    def destroy(self) -> None:
        self.disabled = True
        self._launch_fn = None
        if self._lib is None:
            self._opened_peer_ptrs.clear()
            self._local_arena_ptr = 0
            return

        if not self._allow_non_cuda_for_test and self.device.type == "cuda":
            try:
                torch.cuda.synchronize(self.device)
            except Exception:
                pass

        for peer_ptr in self._opened_peer_ptrs:
            try:
                self._lib.close_peer(self._local_device_id, peer_ptr)
            except Exception:
                pass
        self._opened_peer_ptrs.clear()

        if self._local_arena_ptr:
            try:
                self._lib.free_arena(self._local_device_id, self._local_arena_ptr)
            except Exception:
                pass
            self._local_arena_ptr = 0

    def __del__(self) -> None:
        try:
            self.destroy()
        except Exception:
            pass
