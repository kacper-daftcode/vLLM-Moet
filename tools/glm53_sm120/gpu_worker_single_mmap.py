# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import functools
import mmap as _tq_mmap
import os as _tq_os
import sys as _tq_sys
import time
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch

from vllm import _custom_ops as ops
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, triton
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import PIN_MEMORY
from vllm.v1.kv_offload.base import (
    BlockIDsLoadStoreSpec,
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    GPULoadStoreSpec,
    LoadStoreSpec,
    OffloadingWorker,
    TransferResult,
)
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.kv_offload.cpu.swap_blocks_triton import (
    THRESHOLD_BYTES,
    swap_blocks_batch,
)

logger = init_logger(__name__)


def _select_swap_blocks_fn(
    kv_cache_groups_data_refs: list[list[CanonicalKVCacheRef]],
    gpu_to_cpu: bool,
):
    """Resolve the swap_blocks function for a handler at init time."""
    # GPU->CPU is bandwidth-bound; the dedicated copy engine beats Triton.
    if gpu_to_cpu:
        return ops.swap_blocks_batch
    # Fall back to the C++ DMA path on platforms where Triton isn't usable
    # (e.g. ROCm builds without Triton) or where GPU kernels cannot directly
    # dereference CPU pointers (XPU lacks CUDA's unified virtual address space,
    # so the Triton kernel's tl.load(cpu_ptr) is invalid on XPU).
    if not HAS_TRITON or current_platform.is_xpu():
        return ops.swap_blocks_batch
    page_sizes = [r.page_size_bytes for g in kv_cache_groups_data_refs for r in g]
    # Triton wins only on small, 8-byte-aligned payloads.
    if (
        not page_sizes
        or max(page_sizes) >= THRESHOLD_BYTES
        or any(s % 8 for s in page_sizes)
    ):
        return ops.swap_blocks_batch
    chunk = min(triton.next_power_of_2(max(page_sizes)), 8192)
    return functools.partial(swap_blocks_batch, bytes_per_chunk=chunk)


@dataclass
class Transfer:
    job_id: int
    stream: torch.cuda.Stream
    start_event: torch.Event
    end_event: torch.Event
    num_bytes: int
    batch_src: torch.Tensor
    batch_dst: torch.Tensor
    batch_sizes: torch.Tensor


def compute_sub_block_ptrs(
    block_ids: np.ndarray,
    block_size_factor: int,
    output: np.ndarray,
    tensor: torch.Tensor,
    skip_count: int = 0,
):
    """
    Compute byte pointers for sub-blocks of the given block IDs.

    Each block in block_ids contains block_size_factor sub-blocks.
    The pointer for sub-block j of block b is:
        base_ptr + b * row_stride + j * sub_block_size

    where sub_block_size = tensor.shape[1] // block_size_factor (gpu page size).

    This handles tensors where row_stride != block_size_factor * sub_block_size
    (e.g. non-contiguous CPU tensors).

    Args:
        block_ids: array of block IDs at the tensor's native granularity.
        block_size_factor: number of sub-blocks per block.
        output: pre-allocated pointer array to write pointers into.
        tensor: the source or destination tensor.
        skip_count: sub-blocks to skip in the first block.
    """
    assert skip_count < block_size_factor

    num_sub_blocks = len(output)
    base_ptr = tensor.data_ptr()
    row_stride = tensor.stride(0)

    if block_size_factor == 1:
        # Fast path: 1:1 mapping, no sub-block expansion needed.
        output[:] = base_ptr + block_ids.astype(np.uint64)[:num_sub_blocks] * row_stride
        return

    # Vectorized expansion for block_size_factor > 1.
    assert tensor.shape[1] % block_size_factor == 0
    sub_block_size = tensor.shape[1] // block_size_factor
    sub_offsets = np.arange(block_size_factor, dtype=np.uint64) * sub_block_size
    # (num_blocks, 1) + (1, block_size_factor) -> (num_blocks, block_size_factor)
    all_ptrs = (
        base_ptr + block_ids.astype(np.uint64)[:, np.newaxis] * row_stride
    ) + sub_offsets[np.newaxis, :]
    # Flatten and apply skip_count / truncation
    flat = all_ptrs.ravel()
    output[:] = flat[skip_count : skip_count + num_sub_blocks]


def pin_mmap_region(region: SharedOffloadRegion) -> None:
    """Register the entire mmap as CUDA pinned memory via cudaHostRegister."""
    if not current_platform.is_cuda_alike():
        logger.info(
            "Skipping mmap host registration on %s; cudaHostRegister is only "
            "available on CUDA/ROCm.",
            current_platform.device_name,
        )
        return

    rank = region.rank

    base_ptr = region._base.data_ptr()
    result = torch.cuda.cudart().cudaHostRegister(base_ptr, region.total_size_bytes, 0)
    if result.value != 0:
        logger.warning(
            "cudaHostRegister failed for rank=%d (code=%d) — "
            "transfers will still work but may be slower (unpinned DMA)",
            rank,
            result,
        )
    else:
        logger.debug(
            "cudaHostRegister rank=%d %.2f GB",
            rank,
            region.total_size_bytes / 1e9,
        )
        region.is_pinned = True


def _new_descriptor_buffers(
    num_copy_ops: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pin = PIN_MEMORY
    # CUDA cache_kernels.cu requires int64; XPU DMA engine requires uint64.
    ptr_dtype = torch.uint64 if current_platform.is_xpu() else torch.int64
    return (
        torch.empty(num_copy_ops, dtype=ptr_dtype, pin_memory=pin),
        torch.empty(num_copy_ops, dtype=ptr_dtype, pin_memory=pin),
        torch.empty(num_copy_ops, dtype=ptr_dtype, pin_memory=pin),
    )


class SingleDirectionOffloadingHandler:
    """
    Handles transfers for a single direction, either CPU->GPU or GPU->CPU.
    Transfers are guaranteed to be executed in order of their submission.
    Each transfer uses a unique CUDA stream, and its stream will start
    executing only after the streams of previous transfers have finished.
    """

    def __init__(
        self,
        gpu_tensors: list[torch.Tensor],
        cpu_tensors: list[torch.Tensor],
        block_size_factor: int,
        kv_cache_groups_data_refs: list[list[CanonicalKVCacheRef]],
        gpu_to_cpu: bool,
        mmap_region: SharedOffloadRegion | None = None,
    ):
        """
        Initialize a SingleDirectionOffloadingHandler.

        Args:
            gpu_tensors: list of GPU KV cache tensors.
                Each of shape (num_gpu_blocks, gpu_page_size_bytes) with dtype int8.
            cpu_tensors: list of CPU KV cache tensors.
                Each of shape (num_cpu_blocks, cpu_page_size_bytes) with dtype int8.
                Order should match gpu_tensors.
            kv_cache_groups_data_refs: list of CanonicalKVCacheRef per group.
            gpu_to_cpu: if True, transfer from GPU to CPU; otherwise CPU to GPU.
        """
        assert len(gpu_tensors) == len(cpu_tensors)
        assert len(gpu_tensors) > 0

        # assert input tensors are as expected
        for gpu_tensor, cpu_tensor in zip(gpu_tensors, cpu_tensors):
            assert gpu_tensor.dtype == torch.int8
            assert gpu_tensor.ndim == 2
            assert gpu_tensor.is_cuda or gpu_tensor.is_xpu
            assert cpu_tensor.dtype == torch.int8
            assert cpu_tensor.ndim == 2
            assert cpu_tensor.device.type == "cpu"
            _, gpu_page_size = gpu_tensor.shape
            _, cpu_page_size = cpu_tensor.shape
            assert cpu_page_size == gpu_page_size * block_size_factor

        self.src_tensors: list[torch.Tensor] = (
            gpu_tensors if gpu_to_cpu else cpu_tensors
        )
        self.dst_tensors: list[torch.Tensor] = (
            cpu_tensors if gpu_to_cpu else gpu_tensors
        )
        self.gpu_to_cpu: bool = gpu_to_cpu
        self.kv_cache_groups_data_refs = kv_cache_groups_data_refs
        self._swap_blocks_batch = _select_swap_blocks_fn(
            kv_cache_groups_data_refs, gpu_to_cpu
        )

        # GPU blocks may be smaller
        # cpu_page_size = gpu_page_size * block_size_factor.
        self.src_block_size_factor = 1 if self.gpu_to_cpu else block_size_factor
        self.dst_block_size_factor = block_size_factor if self.gpu_to_cpu else 1

        # mmap_region to clean up on shutdown (gpu_to_cpu handler owns it)
        self._mmap_region = mmap_region
        # job_id -> event
        self._transfer_events: dict[int, torch.Event] = {}
        # queue of transfers (job_id, stream, event)
        self._transfers: deque[Transfer] = deque()
        # list of CUDA streams available for re-use
        self._stream_pool: list[torch.cuda.Stream] = []
        # list of CUDA events available for re-use
        self._event_pool: list[torch.Event] = []
        # list of pinned descriptor buffer sets available for re-use
        self._buffer_pool: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def transfer_async(
        self, job_id: int, src_spec: LoadStoreSpec, dst_spec: LoadStoreSpec
    ) -> bool:
        assert isinstance(src_spec, BlockIDsLoadStoreSpec)
        assert isinstance(dst_spec, BlockIDsLoadStoreSpec)

        src_blocks = src_spec.block_ids
        dst_blocks = dst_spec.block_ids
        assert src_blocks.ndim == 1
        assert dst_blocks.ndim == 1

        num_src_blocks = len(src_blocks)
        num_dst_blocks = len(dst_blocks)

        # There are 2 types of transfers:
        # 1. GPU -> CPU
        # 2. CPU -> GPU
        #
        # transfers are also to CPU blocks, EXCEPT MAYBE for the first and last block.
        # i.e. the first and last CPU blocks in src_blocks can match against
        # a smaller (byte-wise) set of GPU blocks in dst_blocks.
        # In such cases, we may need to skip some gpu-sized sub-blocks,
        # and start reading/writing from the middle of the first CPU block.
        # If we have multiple KV cache groups (when using HMA with hybrid models),
        # we may have a partial first/last CPU block per each group.
        # The group_sizes parameter encodes the size of each group of blocks
        # in the GPU dst_blocks.
        # If group_sizes is None, we assume all blocks belong to a single group.
        # The logical_offset parameter maps each group of blocks to its logical
        # offset inside the request, counting in GPU blocks.
        # This allows us to find the correct starting position
        # in the matching first CPU block.

        # extract group_sizes from the GPU spec
        gpu_spec = src_spec if self.gpu_to_cpu else dst_spec
        assert isinstance(gpu_spec, GPULoadStoreSpec)
        group_sizes = gpu_spec.group_sizes
        assert len(group_sizes) == len(self.kv_cache_groups_data_refs)

        # extract block indices from the GPU spec
        block_indices = gpu_spec.block_indices
        assert len(block_indices) == len(self.kv_cache_groups_data_refs)

        num_copy_ops = 0
        for group_size, group_data_refs in zip(
            group_sizes, self.kv_cache_groups_data_refs
        ):
            num_copy_ops += group_size * len(group_data_refs)

        # reuse a pooled buffer set, growing it if this transfer needs more room
        batch_src, batch_dst, batch_sizes = (
            self._buffer_pool.pop()
            if self._buffer_pool
            else _new_descriptor_buffers(num_copy_ops)
        )
        if batch_src.numel() < num_copy_ops:
            batch_src, batch_dst, batch_sizes = _new_descriptor_buffers(num_copy_ops)

        src = batch_src[:num_copy_ops]
        dst = batch_dst[:num_copy_ops]
        sizes = batch_sizes[:num_copy_ops]
        all_src = src.numpy()
        all_dst = dst.numpy()
        all_sizes = sizes.numpy()

        src_offset = 0
        dst_offset = 0
        op_idx = 0
        # count total number of bytes copied
        num_transfer_bytes = 0
        for group_size, block_idx, group_data_refs in zip(
            group_sizes, block_indices, self.kv_cache_groups_data_refs
        ):
            if group_size == 0:
                continue

            src_logical_blocks_to_skip = block_idx % self.src_block_size_factor
            dst_logical_blocks_to_skip = block_idx % self.dst_block_size_factor
            src_logical_blocks_count = group_size + src_logical_blocks_to_skip
            dst_logical_blocks_count = group_size + dst_logical_blocks_to_skip

            dst_blocks_count = cdiv(
                dst_logical_blocks_count, self.dst_block_size_factor
            )
            dst_end_offset = dst_offset + dst_blocks_count
            assert dst_end_offset <= num_dst_blocks

            src_blocks_count = cdiv(
                src_logical_blocks_count, self.src_block_size_factor
            )
            src_end_offset = src_offset + src_blocks_count
            assert src_end_offset <= num_src_blocks

            group_src = src_blocks[src_offset:src_end_offset]
            group_dst = dst_blocks[dst_offset:dst_end_offset]

            for data_ref in group_data_refs:
                t_idx = data_ref.tensor_idx
                end_idx = op_idx + group_size

                compute_sub_block_ptrs(
                    group_src,
                    self.src_block_size_factor,
                    all_src[op_idx:end_idx],
                    self.src_tensors[t_idx],
                    skip_count=src_logical_blocks_to_skip,
                )
                compute_sub_block_ptrs(
                    group_dst,
                    self.dst_block_size_factor,
                    all_dst[op_idx:end_idx],
                    self.dst_tensors[t_idx],
                    skip_count=dst_logical_blocks_to_skip,
                )

                all_sizes[op_idx:end_idx] = data_ref.page_size_bytes
                num_transfer_bytes += group_size * data_ref.page_size_bytes
                op_idx = end_idx

            src_offset = src_end_offset
            dst_offset = dst_end_offset

        assert src_offset == num_src_blocks
        assert dst_offset == num_dst_blocks
        assert op_idx == num_copy_ops

        stream = (
            self._stream_pool.pop() if self._stream_pool else current_platform.Stream()
        )
        start_event = (
            self._event_pool.pop()
            if self._event_pool
            else torch.Event(enable_timing=True)
        )
        end_event = (
            self._event_pool.pop()
            if self._event_pool
            else torch.Event(enable_timing=True)
        )

        if self.gpu_to_cpu:
            # wait for model computation to finish before offloading
            stream.wait_stream(current_platform.current_stream())
        if self._transfers:
            last_transfer: Transfer = self._transfers[-1]
            last_event = last_transfer.end_event
            # assure job will start only after the previous one completes
            stream.wait_event(last_event)
        # CPU->GPU reads from host pinned memory, which is never written
        # by a concurrent GPU stream, so CU_MEMCPY_SRC_ACCESS_ORDER_ANY is
        # safe and lets the driver pipeline source reads. GPU->CPU reads
        # from the live GPU KV cache, which the compute stream keeps
        # writing; we must keep STREAM ordering so source reads are gated
        # by the transfer stream's wait_stream(compute) barrier.
        is_src_access_order_any = not self.gpu_to_cpu
        with current_platform.stream(stream):
            start_event.record(stream)
            if num_copy_ops > 0:
                self._swap_blocks_batch(
                    src,
                    dst,
                    sizes,
                    is_src_access_order_any=is_src_access_order_any,
                )
            end_event.record(stream)

        self._transfer_events[job_id] = end_event
        self._transfers.append(
            Transfer(
                job_id=job_id,
                stream=stream,
                start_event=start_event,
                end_event=end_event,
                num_bytes=num_transfer_bytes,
                batch_src=batch_src,
                batch_dst=batch_dst,
                batch_sizes=batch_sizes,
            )
        )

        # success
        return True

    def get_finished(self) -> list[TransferResult]:
        results: list[TransferResult] = []
        while self._transfers and self._transfers[0].end_event.query():
            transfer = self._transfers.popleft()
            transfer_time = (
                transfer.start_event.elapsed_time(transfer.end_event) * 1e-3
            )  # elapsed_time is in milliseconds
            result = TransferResult(
                job_id=transfer.job_id,
                success=True,
                transfer_size=transfer.num_bytes,
                transfer_time=transfer_time,
            )

            results.append(result)
            self._stream_pool.append(transfer.stream)
            self._event_pool.append(transfer.end_event)
            self._event_pool.append(transfer.start_event)
            self._buffer_pool.append(
                (transfer.batch_src, transfer.batch_dst, transfer.batch_sizes)
            )
            del self._transfer_events[transfer.job_id]
        return results

    def wait(self, job_ids: set[int]):
        for job_id in job_ids:
            event = self._transfer_events.get(job_id)
            if event is not None:
                event.synchronize()

    def shutdown(self) -> None:
        while self._transfers:
            transfer = self._transfers.popleft()
            transfer.end_event.synchronize()
        self._transfer_events.clear()
        self._stream_pool.clear()
        self._event_pool.clear()
        self._buffer_pool.clear()
        self.src_tensors.clear()
        self.dst_tensors.clear()
        if self._mmap_region is not None:
            self._mmap_region.cleanup()
            self._mmap_region = None


def _tq_parse_cpulist(text: str) -> set[int]:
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


def _tq_gpu_numa_node() -> int | None:
    """Return the PCIe NUMA node of the current CUDA device, or None if unavailable."""
    try:
        if not current_platform.is_cuda_alike() or not torch.cuda.is_available():
            return None
        dev = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(dev)
        bdf = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
        p = f"/sys/bus/pci/devices/{bdf}/numa_node"
        if _tq_os.path.exists(p):
            with open(p) as f:
                nn = int(f.read().strip())
            return nn if nn >= 0 else None
    except Exception:
        pass
    return None


def _tq_numa_node_cpus(node: int) -> set[int] | None:
    try:
        p = f"/sys/devices/system/node/node{node}/cpulist"
        if not _tq_os.path.exists(p):
            return None
        with open(p) as f:
            node_cpus = _tq_parse_cpulist(f.read())
        avail = _tq_os.sched_getaffinity(0)
        target = node_cpus & avail
        return target if target else None
    except Exception:
        return None


_TQ_HOST_2M_MOD = None  # None = unresolved, False = unavailable, else host_2m_pte_sm120 module
_TQ_HOST_2M_ALIGN = 2 << 20
_TQ_HOST_2M_UVM_REFUSAL_MSG = (
    "TQ_OFFLOAD: VLLM_MOET_HOST_2M_PTE=uvm is refused for bulk-DMA CPU KV offload "
    "(mode=uvm regresses Copy-Engine DMA 57.1 -> 35.6 GB/s); only mode=vmm is supported. "
    "Falling back to standard pinned anonymous mmap."
)


def _tq_resolve_host_2m_mode(raw_mode: str | None = None) -> tuple[str, str | None]:
    """Resolve opt-in VLLM_MOET_HOST_2M_PTE for bulk-DMA CPU KV offload (strictly mode=vmm only).

    Returns ``(effective_mode, refused_reason)``:
      - unset / "" / "off" / "0" / "false" / "no" / "none" -> ``("off", None)``
      - "vmm"                                               -> ``("vmm", None)``
      - "uvm"                                               -> ``("off", <refusal reason>)``
      - any other value                                     -> ``("off", <refusal reason>)``
    """
    raw = (
        _tq_os.environ.get("VLLM_MOET_HOST_2M_PTE", "off")
        if raw_mode is None
        else str(raw_mode)
    ).strip().lower()
    if raw in ("", "off", "0", "false", "no", "none"):
        return "off", None
    if raw == "vmm":
        return "vmm", None
    if raw == "uvm":
        return "off", _TQ_HOST_2M_UVM_REFUSAL_MSG
    return (
        "off",
        f"TQ_OFFLOAD: unsupported VLLM_MOET_HOST_2M_PTE={raw!r} for bulk-DMA CPU KV offload "
        "(only 'off' or 'vmm' is supported); falling back to standard pinned anonymous mmap.",
    )


def _tq_load_host_2m_pte_mod():
    """Load SM120 host_2m_pte_sm120 helper on demand (only when effective mode == 'vmm')."""
    global _TQ_HOST_2M_MOD
    if _TQ_HOST_2M_MOD is None:
        _TQ_HOST_2M_MOD = False
        here = _tq_os.path.dirname(_tq_os.path.abspath(__file__))
        candidates = [
            _tq_os.environ.get("VLLM_MOET_HOST_2M_PTE_DIR", ""),
            "/opt/vllm-moet/dsv41_sm120/engram_2m_pte",
            _tq_os.path.normpath(_tq_os.path.join(here, "..", "dsv41_sm120", "engram_2m_pte")),
        ]
        for d in candidates:
            if d and _tq_os.path.isdir(d) and d not in _tq_sys.path:
                _tq_sys.path.insert(0, d)
        try:
            import host_2m_pte_sm120 as _h2m

            _TQ_HOST_2M_MOD = _h2m
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "TQ_OFFLOAD: VLLM_MOET_HOST_2M_PTE=vmm requested but host_2m_pte_sm120 unavailable (%s); "
                "falling back to standard pinned anonymous mmap",
                exc,
            )
            _TQ_HOST_2M_MOD = False
    return _TQ_HOST_2M_MOD or None


def _tq_resolve_cuda_dev_idx(device: torch.device | int | None = None) -> int:
    if isinstance(device, int):
        return device
    if device is not None and getattr(device, "index", None) is not None:
        return int(device.index)
    if current_platform.is_cuda_alike() and torch.cuda.is_available():
        try:
            return int(torch.cuda.current_device())
        except Exception:
            return 0
    return 0


class _TqSingleMmapOffloadRegion:
    """Single anonymous page-aligned mmap (or opt-in CUDA VMM host buffer) per worker.

    Eliminates PyTorch CachingHostAllocator power-of-two rounding across 48-53 per-layer
    pinned tensors (~230 GiB wasted at 480 GiB on a 751 GiB host). Default uses anonymous
    private mmap (zero /dev/shm usage) faulted on the GPU's local PCIe NUMA node via temporary
    thread CPU affinity (works under default Docker seccomp where mbind is blocked) plus
    one cudaHostRegister call.

    Opt-in ``VLLM_MOET_HOST_2M_PTE=vmm`` (default ``off``) allocates the single buffer via
    ``host_2m_pte_sm120`` CUDA VMM (``CU_MEM_LOCATION_TYPE_HOST_NUMA`` / ``HOST``) with
    ``allow_fallback=False``, preserving full bulk Copy-Engine DMA bandwidth (57.7 GB/s),
    ~2.95x faster alloc/free, and 2 MiB host PTEs under ``RmEnableLargePageSizeSysmemDefault=1``.
    ``VLLM_MOET_HOST_2M_PTE=uvm`` is explicitly refused (fail-closed) because UVM regresses
    bulk Copy-Engine DMA (57.1 -> 35.6 GB/s).
    """

    def __init__(
        self,
        page_sizes: list[int],
        num_cpu_blocks: int,
        pin_memory: bool,
        *,
        device: torch.device | int | None = None,
    ):
        ps = _tq_mmap.PAGESIZE
        self._page_size = ps
        self._num_blocks = num_cpu_blocks
        offsets: list[tuple[int, int, int]] = []
        cur = 0
        for pbytes in page_sizes:
            nbytes = num_cpu_blocks * pbytes
            offsets.append((cur, nbytes, pbytes))
            cur += ((nbytes + ps - 1) // ps) * ps
        self.total_size_bytes = cur
        self.is_pinned = False
        self.numa_node: int | None = None
        self.host_2m_mode: str = "off"
        self.host_2m_alloc_bytes: int = 0
        self.host_2m_refused_reason: str | None = None
        self._h2m_buf = None
        self._views: list[torch.Tensor] = []
        self._base: torch.Tensor | None = None
        self._mm: _tq_mmap.mmap | None = None
        if cur == 0:
            return
        t0 = time.monotonic()

        req_mode, refused_reason = _tq_resolve_host_2m_mode()
        if refused_reason is not None:
            self.host_2m_refused_reason = refused_reason
            logger.warning("%s", refused_reason)

        if req_mode == "vmm" and pin_memory and current_platform.is_cuda_alike():
            h2m = _tq_load_host_2m_pte_mod()
            if h2m is not None:
                try:
                    numa_bind = _tq_os.environ.get("VLLM_TQ_OFFLOAD_NUMA_BIND", "1") != "0"
                    numa_arg = None if numa_bind else "none"
                    dev_idx = _tq_resolve_cuda_dev_idx(device)
                    # Strictly allow_fallback=False: NEVER allow host_2m_pte_sm120 to downgrade vmm -> uvm.
                    buf = h2m.Host2MBuffer(
                        cur,
                        mode="vmm",
                        devices=[dev_idx],
                        numa_node=numa_arg,
                        prefault=None,
                        allow_fallback=False,
                    )
                    # Defense-in-depth fail-closed guard against any non-VMM mode (especially UVM).
                    if getattr(buf, "mode", None) != "vmm":
                        got_mode = getattr(buf, "mode", None)
                        try:
                            buf.close()
                        except Exception:
                            pass
                        raise RuntimeError(
                            f"host_2m_pte_sm120 returned mode={got_mode!r} instead of 'vmm' "
                            "(refusing non-VMM bulk-DMA buffer)"
                        )
                    self._h2m_buf = buf
                    self._base = buf.cpu_u8(nbytes=cur).view(torch.int8)
                    self.is_pinned = True
                    self.host_2m_mode = "vmm"
                    self.host_2m_alloc_bytes = int(getattr(buf, "alloc_bytes", cur))
                    self.numa_node = buf.numa_node if getattr(buf, "numa_node", -1) >= 0 else None
                    for off, nbytes, pbytes in offsets:
                        v = self._base[off : off + nbytes].view(num_cpu_blocks, pbytes)
                        self._views.append(v)
                    logger.info(
                        "TQ_OFFLOAD: single CUDA VMM host buffer %.2f GiB (alloc=%.2f GiB, pte_2m=%d, "
                        "%d tensors, %d blocks, mode=vmm, numa_node=%s, used_host_numa=%s) in %.2f s",
                        cur / (1024**3),
                        self.host_2m_alloc_bytes / (1024**3),
                        self.host_2m_alloc_bytes // _TQ_HOST_2M_ALIGN,
                        len(self._views),
                        num_cpu_blocks,
                        self.numa_node,
                        bool(getattr(buf, "used_host_numa", False)),
                        time.monotonic() - t0,
                    )
                    return
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "TQ_OFFLOAD: VLLM_MOET_HOST_2M_PTE=vmm allocation failed (%s); "
                        "falling back to standard pinned anonymous mmap",
                        exc,
                    )
                    self.cleanup()

        numa_bind = _tq_os.environ.get("VLLM_TQ_OFFLOAD_NUMA_BIND", "1") != "0"
        target_node = _tq_gpu_numa_node() if numa_bind else None
        target_cpus = _tq_numa_node_cpus(target_node) if target_node is not None else None
        orig_affinity: set[int] | None = None
        if target_cpus is not None:
            try:
                orig_affinity = _tq_os.sched_getaffinity(0)
                _tq_os.sched_setaffinity(0, target_cpus)
                self.numa_node = target_node
            except OSError:
                orig_affinity = None

        try:
            self._mm = _tq_mmap.mmap(
                -1,
                cur,
                flags=_tq_mmap.MAP_PRIVATE | _tq_mmap.MAP_ANONYMOUS,
                prot=_tq_mmap.PROT_READ | _tq_mmap.PROT_WRITE,
            )
            # Pre-fault pages on this GPU's local NUMA node before host registration.
            try:
                self._mm.madvise(getattr(_tq_mmap, "MADV_POPULATE_WRITE", 23), 0, cur)
            except OSError:
                pass
            self._base = torch.frombuffer(memoryview(self._mm), dtype=torch.int8)
            if pin_memory and current_platform.is_cuda_alike():
                base_ptr = self._base.data_ptr()
                res = torch.cuda.cudart().cudaHostRegister(base_ptr, cur, 0)
                code = getattr(res, "value", res)
                if code != 0:
                    logger.warning(
                        "TQ_OFFLOAD: cudaHostRegister failed for %.2f GiB single buffer (code=%s); "
                        "continuing unpinned",
                        cur / (1024**3),
                        code,
                    )
                else:
                    self.is_pinned = True
        finally:
            if orig_affinity is not None:
                try:
                    _tq_os.sched_setaffinity(0, orig_affinity)
                except OSError:
                    pass

        for off, nbytes, pbytes in offsets:
            v = self._base[off : off + nbytes].view(num_cpu_blocks, pbytes)
            self._views.append(v)
        logger.info(
            "TQ_OFFLOAD: single anonymous mmap buffer %.2f GiB (%d tensors, %d blocks, pinned=%s, numa_node=%s) in %.2f s",
            cur / (1024**3),
            len(self._views),
            num_cpu_blocks,
            self.is_pinned,
            self.numa_node,
            time.monotonic() - t0,
        )

    @property
    def views(self) -> list[torch.Tensor]:
        return self._views

    def cleanup(self) -> None:
        if self._h2m_buf is not None:
            self._views.clear()
            self._base = None
            try:
                self._h2m_buf.close()
            except Exception:
                logger.warning("TQ_OFFLOAD: failed to close host_2m VMM buffer", exc_info=True)
            self._h2m_buf = None
            self.is_pinned = False
            self.host_2m_mode = "off"
            self.host_2m_alloc_bytes = 0
            return
        if self.is_pinned and self._base is not None and current_platform.is_cuda_alike():
            base_ptr = self._base.data_ptr()
            res = torch.cuda.cudart().cudaHostUnregister(base_ptr)
            code = getattr(res, "value", res)
            if code != 0:
                logger.warning("TQ_OFFLOAD: cudaHostUnregister failed (code=%s)", code)
            self.is_pinned = False
        self._views.clear()
        self._base = None
        if self._mm is not None:
            try:
                self._mm.close()
            except Exception:
                logger.warning("TQ_OFFLOAD: failed to close anonymous mmap", exc_info=True)
            self._mm = None


class CPUOffloadingWorker(OffloadingWorker):
    """OffloadingWorker for CPU offloading.

    Composes two SingleDirectionOffloadingHandler instances (one for each
    direction) and exposes them through the explicit submit_store /
    submit_load API.
    """

    def __init__(
        self,
        kv_caches: CanonicalKVCaches,
        block_size_factor: int,
        num_cpu_blocks: int,
        mmap_region: SharedOffloadRegion | None = None,
    ):
        pin_memory = PIN_MEMORY
        logger.info("Allocating %d CPU tensors...", len(kv_caches.tensors))
        if mmap_region is not None and pin_memory:
            pin_mmap_region(mmap_region)

        self._tq_single_mmap: _TqSingleMmapOffloadRegion | None = None
        use_single_mmap = (
            mmap_region is None
            and num_cpu_blocks > 0
            and len(kv_caches.tensors) > 0
            and _tq_os.environ.get("VLLM_TQ_OFFLOAD_SINGLE_BUF", "1") != "0"
        )
        gpu_tensors: list[torch.Tensor] = []
        cpu_tensors: list[torch.Tensor] = []
        if use_single_mmap:
            page_sizes: list[int] = []
            for kv_cache_tensor in kv_caches.tensors:
                gpu_page_size_bytes = kv_cache_tensor.page_size_bytes
                gpu_tensor = kv_cache_tensor.tensor.view(torch.int8).view(
                    (-1, gpu_page_size_bytes)
                )
                gpu_tensors.append(gpu_tensor)
                page_sizes.append(gpu_page_size_bytes * block_size_factor)
            gpu_dev = gpu_tensors[0].device if gpu_tensors and gpu_tensors[0].is_cuda else None
            self._tq_single_mmap = _TqSingleMmapOffloadRegion(
                page_sizes=page_sizes,
                num_cpu_blocks=num_cpu_blocks,
                pin_memory=pin_memory,
                device=gpu_dev,
            )
            cpu_tensors = list(self._tq_single_mmap.views)
        else:
            if mmap_region is None:
                _, _refused_reason = _tq_resolve_host_2m_mode()
                if _refused_reason is not None:
                    logger.warning("%s", _refused_reason)
            for kv_cache_tensor in kv_caches.tensors:
                gpu_page_size_bytes = kv_cache_tensor.page_size_bytes
                gpu_tensor = kv_cache_tensor.tensor.view(torch.int8).view(
                    (-1, gpu_page_size_bytes)
                )
                cpu_page_size_bytes = gpu_page_size_bytes * block_size_factor

                if mmap_region is not None:
                    cpu_tensor = mmap_region.create_next_view(cpu_page_size_bytes)
                else:
                    t0 = time.monotonic()
                    cpu_tensor = torch.zeros(
                        (num_cpu_blocks, cpu_page_size_bytes),
                        dtype=torch.int8,
                        device="cpu",
                        pin_memory=pin_memory,
                    )
                    logger.debug(
                        "torch.zeros pinned tensor %d×%d (%.2f GB): %.3f s",
                        num_cpu_blocks,
                        cpu_page_size_bytes,
                        num_cpu_blocks * cpu_page_size_bytes / 1e9,
                        time.monotonic() - t0,
                    )

                gpu_tensors.append(gpu_tensor)
                cpu_tensors.append(cpu_tensor)

        self._store_handler = SingleDirectionOffloadingHandler(
            gpu_tensors=gpu_tensors,
            cpu_tensors=cpu_tensors,
            block_size_factor=block_size_factor,
            kv_cache_groups_data_refs=kv_caches.group_data_refs,
            gpu_to_cpu=True,
            mmap_region=mmap_region,
        )

        self._load_handler = SingleDirectionOffloadingHandler(
            gpu_tensors=gpu_tensors,
            cpu_tensors=cpu_tensors,
            block_size_factor=block_size_factor,
            kv_cache_groups_data_refs=kv_caches.group_data_refs,
            gpu_to_cpu=False,
        )

    def submit_store(
        self, job_id: int, src_spec: GPULoadStoreSpec, dst_spec: LoadStoreSpec
    ) -> bool:
        """Async GPU -> CPU."""
        return self._store_handler.transfer_async(job_id, src_spec, dst_spec)

    def submit_load(
        self, job_id: int, src_spec: LoadStoreSpec, dst_spec: GPULoadStoreSpec
    ) -> bool:
        """Async CPU -> GPU."""
        return self._load_handler.transfer_async(job_id, src_spec, dst_spec)

    def get_finished(self) -> list[TransferResult]:
        return self._store_handler.get_finished() + self._load_handler.get_finished()

    def wait(self, job_ids: set[int]) -> None:
        self._store_handler.wait(job_ids)
        self._load_handler.wait(job_ids)

    def shutdown(self) -> None:
        self._store_handler.shutdown()
        self._load_handler.shutdown()
        if self._tq_single_mmap is not None:
            self._tq_single_mmap.cleanup()
            self._tq_single_mmap = None
