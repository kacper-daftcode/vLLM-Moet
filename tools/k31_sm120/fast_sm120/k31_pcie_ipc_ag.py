"""Unified 3-Stage 4+4 Recursive-Doubling PCIe IPC AllGather for Kimi-K3.1-Pro + DSpark r17.

Targets 8x RTX PRO 6000 Blackwell (sm_120) dual-socket PCIe Gen5 x16 4+4:
  PIX = (r ^ 1), PHB = (r ^ 2), SYS = (r ^ 4).

Replaces small-to-medium NCCL all_gather calls on BOTH TP (vocab dim=-1, [T, 20480] bf16 ->
[T, 163840] with 0 transpose copy) and DCP (DSA Indexer dim=0/dim=1, [T, 2048, 2] fp32) using
ONE shared ~8.05 MiB/GPU CUDA-IPC slab (when _DCP shares _TP's ranks).

Opt-in via environment variable:
  VLLM_MOET_K31_PCIE_IPC_AG=1        (default "0")
  VLLM_MOET_K31_PCIE_IPC_AG_MAX_KB   (default "512" -> 524,288 B max shard)
  VLLM_MOET_K31_PCIE_IPC_AG_BLOCKS   (optional override in [1..64])
"""
from __future__ import annotations

import ctypes
import functools
import importlib.util
import logging
import math
import os
import socket
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from torch.distributed import ProcessGroup

logger = logging.getLogger(__name__)

_HERE = Path(__file__).resolve().parent
_DEFAULT_PREBUILT_EXT_DIR = Path("/opt/vllm-moet/k31_fast_sm120/ext")
_EXT_DIR = Path(os.environ.get("K31_FAST_SM120_EXT_DIR", str(_HERE / "ext")))
_WORLD_SIZE = 8
_DEFAULT_MAX_KB = 512


def is_pcie_ipc_ag_enabled() -> bool:
    return os.environ.get("VLLM_MOET_K31_PCIE_IPC_AG", "0") == "1"


def default_max_shard_bytes() -> int:
    kb = int(os.environ.get("VLLM_MOET_K31_PCIE_IPC_AG_MAX_KB", str(_DEFAULT_MAX_KB)))
    raw = max(1, kb) * 1024
    return (raw + 15) & ~15


@functools.lru_cache(maxsize=1)
def ag_ext():
    name = "k31_pcie_ipc_ag_sm120"
    for cand_dir in (_EXT_DIR / name, _DEFAULT_PREBUILT_EXT_DIR / name):
        so_path = cand_dir / f"{name}.so"
        if so_path.is_file():
            spec = importlib.util.spec_from_file_location(name, str(so_path))
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return mod
    from torch.utils.cpp_extension import load

    build_dir = _EXT_DIR / name
    build_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0")
    return load(
        name=name,
        sources=[str(_HERE / f"{name}.cu")],
        extra_cuda_cflags=["-O3", "-std=c++20"],
        extra_cflags=["-O3", "-std=c++20"],
        build_directory=str(build_dir),
        verbose=False,
    )


# ---- torch.library custom op (torch.compile + CUDA Graph safe) ----

@torch.library.custom_op("k31_fast::pcie_ipc_all_gather", mutates_args=("out",))
def _op_pcie_ipc_all_gather(
    handle: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    row_packs: int,
    multi_row: bool,
) -> None:
    ag_ext().all_gather(int(handle), inp, out, int(row_packs), bool(multi_row))


@_op_pcie_ipc_all_gather.register_fake
def _op_pcie_ipc_all_gather_fake(
    handle: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    row_packs: int,
    multi_row: bool,
) -> None:
    return None


# ---- 4+4 PCIe topology validation ----

def _fallback_check_ordered_4plus4(group: "ProcessGroup", device: torch.device) -> tuple[bool, str]:
    """Graceful NVML fallback verifying logical ranks 0..3 and 4..7 form two 4+4 islands."""
    try:
        import pynvml
    except Exception as exc:
        return False, f"pynvml unavailable for fallback topology check: {exc}"

    rank = dist.get_rank(group=group)
    world_size = dist.get_world_size(group=group)
    if world_size != _WORLD_SIZE:
        return False, f"requires world_size=8, got {world_size}"

    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    props = torch.cuda.get_device_properties(dev_idx)
    uuid_obj = getattr(props, "uuid", None)
    if uuid_obj is None:
        return False, "CUDA device UUID unavailable"
    my_info = (rank, socket.gethostname(), f"GPU-{uuid_obj}")
    gathered: list[Any] = [None] * world_size
    dist.all_gather_object(gathered, my_info, group=group)

    hosts = {x[1] for x in gathered}
    if len(hosts) != 1:
        return False, "ranks do not share a single host"
    by_rank = {x[0]: x[2] for x in gathered}
    uuids = [by_rank[r] for r in range(_WORLD_SIZE)]
    if len(set(uuids)) != _WORLD_SIZE:
        return False, "rank GPU UUIDs are not unique"

    local_sys: dict[int, bool] = {}
    probe_err: str | None = None
    try:
        pynvml.nvmlInit()
        try:
            sys_lvl = pynvml.NVML_TOPOLOGY_SYSTEM
            src = pynvml.nvmlDeviceGetHandleByUUID(uuids[rank].encode())
            for peer in range(_WORLD_SIZE):
                if peer == rank:
                    continue
                dst = pynvml.nvmlDeviceGetHandleByUUID(uuids[peer].encode())
                anc = pynvml.nvmlDeviceGetTopologyCommonAncestor(src, dst)
                local_sys[peer] = bool(anc >= sys_lvl)
        finally:
            pynvml.nvmlShutdown()
    except Exception as exc:
        probe_err = str(exc)

    all_links: list[Any] = [None] * world_size
    dist.all_gather_object(all_links, (rank, local_sys, probe_err), group=group)
    for r, _links, err in all_links:
        if err:
            return False, f"NVML probe failed on rank {r}: {err}"
    links_by_rank = {r: lk for r, lk, _ in all_links}
    for i in range(_WORLD_SIZE):
        for j in range(i + 1, _WORLD_SIZE):
            fwd = links_by_rank[i].get(j)
            rev = links_by_rank[j].get(i)
            expected = (i < 4) != (j < 4)
            if fwd is None or rev is None or fwd != rev or fwd != expected:
                return False, f"rank pair ({i}, {j}) does not match ordered 4+4 islands"
    return True, "logical ranks 0..3 and 4..7 form two system-local islands (NVML fallback)"


def check_ordered_4plus4_topology(group: "ProcessGroup", device: torch.device) -> tuple[bool, str]:
    """Verify world_size==8 and ordered 4+4 PCIe topology via FlashInfer (with NVML fallback)."""
    world_size = dist.get_world_size(group=group)
    if world_size != _WORLD_SIZE:
        return False, f"requires world_size=8, got {world_size}"
    try:
        from flashinfer.comm.pcie_ipc_collectives._ag_rs_topology import (
            resolve_pcie_ipc_ag_rs_topology,
        )

        topo = resolve_pcie_ipc_ag_rs_topology(group, device)
        return bool(topo.ordered_4plus4), str(topo.reason)
    except Exception as exc:
        logger.debug("FlashInfer _ag_rs_topology probe failed (%s); trying NVML fallback.", exc)
        return _fallback_check_ordered_4plus4(group, device)


# ---- Public K31PcieIpcAllGather communicator ----

class K31PcieIpcAllGather:
    """Unified 3-stage 4+4 recursive-doubling PCIe IPC AllGather communicator.

    Allocates ONE ~8.05 MiB/GPU CUDA-IPC slab (default max_shard_bytes=524,288)
    and supports arbitrary `dim` with fused MultiRow output placement.
    Safe when aliased between `_TP` and `_DCP` (idempotent `destroy()`).
    """

    def __init__(
        self,
        group: "ProcessGroup",
        device: int | str | torch.device,
        max_shard_bytes: int | None = None,
        *,
        force_enable: bool = False,
        skip_topology_check: bool = False,
    ) -> None:
        self.group = group
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.world_size = dist.get_world_size(group=group)
        self.rank = dist.get_rank(group=group)
        self.max_shard_bytes = (
            default_max_shard_bytes()
            if max_shard_bytes is None
            else ((int(max_shard_bytes) + 15) & ~15)
        )
        self.disabled = True
        self._destroyed = False
        self._handle: int = 0
        self._peer_ptrs: list[int] | None = None
        self._slab_bytes: int = 0

        if not force_enable and not is_pcie_ipc_ag_enabled():
            return
        if self.device.type != "cuda" or not torch.cuda.is_available():
            logger.warning("K31PcieIpcAllGather requires CUDA; disabling.")
            return
        if self.world_size != _WORLD_SIZE:
            logger.warning(
                "K31PcieIpcAllGather requires world_size=8, got %d; disabling.",
                self.world_size,
            )
            return

        if not skip_topology_check:
            ok, reason = check_ordered_4plus4_topology(self.group, self.device)
            if not ok:
                logger.warning(
                    "K31PcieIpcAllGather disabled: topology check failed (%s).", reason
                )
                return

        ext = ag_ext()
        slab_bytes = int(ext.workspace_bytes(self.max_shard_bytes))

        from flashinfer.comm.cuda_ipc import create_shared_buffer, cudart

        torch.cuda.set_device(self.device)
        peer_ptrs = create_shared_buffer(slab_bytes, group=self.group)
        cudart.cudaMemset(ctypes.c_void_p(peer_ptrs[self.rank]), 0, slab_bytes)
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.group)

        handle = int(ext.init_workspace(self.rank, peer_ptrs, self.max_shard_bytes))
        self._peer_ptrs = peer_ptrs
        self._slab_bytes = slab_bytes
        self._handle = handle
        self.disabled = False
        if self.rank == 0:
            msg = (
                f"[k31-pcie-ipc-ag] initialized 3-stage 4+4 recursive-doubling AG "
                f"(world=8, max_shard={self.max_shard_bytes} B, slab={slab_bytes / (1024.0 * 1024.0):.2f} MiB/GPU)"
            )
            logger.info("%s", msg)
            print(msg, flush=True)

    @property
    def initialized(self) -> bool:
        return (not self.disabled) and (not self._destroyed) and self._handle != 0

    def should_use(self, input_: torch.Tensor, dim: int = -1) -> bool:
        """Deterministic eligibility gate (identical across all 8 ranks!)."""
        if self.disabled or self._destroyed or self._handle == 0:
            return False
        if not input_.is_cuda:
            return False
        ndim = input_.ndim
        if ndim < 1:
            return False
        if dim < 0:
            dim += ndim
        if dim < 0 or dim >= ndim:
            return False
        numel = input_.numel()
        if numel <= 0:
            return False
        elem_size = input_.element_size()
        shard_bytes = numel * elem_size
        if shard_bytes > self.max_shard_bytes:
            return False
        inner_elems = math.prod(input_.shape[dim:])
        inner_bytes = inner_elems * elem_size
        return (inner_bytes & 15) == 0

    def all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        """Execute fused arbitrary-dim 3-stage 4+4 PCIe IPC AllGather."""
        if not self.initialized:
            raise RuntimeError("K31PcieIpcAllGather is not initialized or already destroyed")
        ndim = input_.ndim
        if dim < 0:
            dim += ndim
        if dim < 0 or dim >= ndim:
            raise ValueError(f"Invalid dim={dim} for tensor with ndim={ndim}")

        if not input_.is_contiguous():
            input_ = input_.contiguous()
        if (input_.data_ptr() & 15) != 0:
            input_ = input_.clone()

        outer = math.prod(input_.shape[:dim]) if dim > 0 else 1
        inner_elems = math.prod(input_.shape[dim:])
        inner_bytes = inner_elems * input_.element_size()
        if (inner_bytes & 15) != 0:
            raise ValueError(f"inner_bytes={inner_bytes} must be 16-byte aligned")

        row_packs = inner_bytes // 16
        multi_row = outer > 1
        out_shape = (
            *input_.shape[:dim],
            input_.shape[dim] * _WORLD_SIZE,
            *input_.shape[dim + 1 :],
        )
        out = torch.empty(out_shape, dtype=input_.dtype, device=input_.device)
        torch.ops.k31_fast.pcie_ipc_all_gather(
            self._handle, input_, out, int(row_packs), bool(multi_row)
        )
        return out

    @contextmanager
    def capture(self):
        """CUDA-Graph capture guard: sync on enter/exit when outside capture."""
        if not self.initialized:
            yield
            return
        if not torch.cuda.is_current_stream_capturing():
            torch.cuda.synchronize(self.device)
        try:
            yield
        finally:
            if not torch.cuda.is_current_stream_capturing():
                torch.cuda.synchronize(self.device)

    def destroy(self) -> None:
        """Idempotent teardown (safe when `_DCP` aliases `_TP`'s communicator)."""
        if self._destroyed:
            return
        self._destroyed = True
        self.disabled = True
        handle = self._handle
        self._handle = 0
        ptrs = self._peer_ptrs
        self._peer_ptrs = None

        if handle != 0:
            try:
                if torch.cuda.is_available():
                    torch.cuda.synchronize(self.device)
            except Exception:
                pass
            try:
                ag_ext().destroy_workspace(handle)
            except Exception:
                pass

        if ptrs is not None:
            try:
                from flashinfer.comm.cuda_ipc import free_shared_buffer

                if dist.is_initialized():
                    free_shared_buffer(ptrs, group=self.group)
            except Exception as exc:
                logger.debug("K31PcieIpcAllGather free_shared_buffer ignored error: %s", exc)


def warmup_k31_pcie_ipc_ag(worker: Any) -> None:
    """Initialize K31PcieIpcAllGather on TP (and alias to DCP when ranks match) before CG capture."""
    if not is_pcie_ipc_ag_enabled():
        return
    if getattr(worker.vllm_config.parallel_config, "use_ubatching", False):
        logger.warning(
            "[k31-pcie-ipc-ag] Skipping initialization because use_ubatching is enabled."
        )
        return

    from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator
    from vllm.distributed.parallel_state import get_dcp_group, get_tp_group

    tp_group = get_tp_group()
    tp_comm = getattr(tp_group, "device_communicator", None)
    tp_ag: K31PcieIpcAllGather | None = None
    if isinstance(tp_comm, CudaCommunicator) and tp_group.world_size == _WORLD_SIZE:
        if getattr(tp_comm, "k31_pcie_ipc_ag_comm", None) is None:
            ag = K31PcieIpcAllGather(
                group=tp_group.device_group,
                device=tp_group.device,
            )
            if ag.initialized:
                tp_comm.k31_pcie_ipc_ag_comm = ag
                tp_ag = ag
        else:
            tp_ag = tp_comm.k31_pcie_ipc_ag_comm

    # Alias `_DCP` to `_TP`'s single ~8.05 MiB slab whenever ranks match (zero duplicate VRAM!).
    try:
        dcp_group = get_dcp_group()
    except Exception:
        dcp_group = None
    if dcp_group is not None and dcp_group.world_size == _WORLD_SIZE:
        dcp_comm = getattr(dcp_group, "device_communicator", None)
        if isinstance(dcp_comm, CudaCommunicator):
            if getattr(dcp_comm, "k31_pcie_ipc_ag_comm", None) is None:
                if tp_ag is not None and list(dcp_group.ranks) == list(tp_group.ranks):
                    dcp_comm.k31_pcie_ipc_ag_comm = tp_ag
                else:
                    ag_dcp = K31PcieIpcAllGather(
                        group=dcp_group.device_group,
                        device=dcp_group.device,
                    )
                    if ag_dcp.initialized:
                        dcp_comm.k31_pcie_ipc_ag_comm = ag_dcp
