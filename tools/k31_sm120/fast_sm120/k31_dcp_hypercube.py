"""1-Launch 3-Level Hypercube PCIe IPC DCP LSE Reduce-Scatter for Kimi-K3.1-Pro + DSpark r17.

Targets 8x RTX PRO 6000 Blackwell (sm_120) dual-socket PCIe Gen5 x16 4+4:
  Stage 0: PIX (r ^ 1) — 4 slices
  Stage 1: PHB (r ^ 2) — 2 slices
  Stage 2: SYS (r ^ 4) — 1 slice (2x fewer cross-socket bytes + 1-to-1 permutation, FP32 intermediates)

Opt-in via environment variable:
  VLLM_MOET_K31_DCP_HYPERCUBE=1   (default "0")

Matches `DirectDCPA2AWorkspace.lse_reduce(...)` signature 100% identically for
`world_size == 8, T <= 8, heads_per_rank == 12, head_dim == 512, dtype == bfloat16`,
and cleanly falls back to the existing path for `T > 8` or other shapes.
"""
from __future__ import annotations

import ctypes
import functools
import importlib.util
import logging
import os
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
_MAX_NUM_TOKENS = 8
_HEADS_PER_RANK = 12
_TOTAL_HEADS = _WORLD_SIZE * _HEADS_PER_RANK
_HEAD_DIM = 512
_SUPPORTED_LSE_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


def is_dcp_hypercube_enabled() -> bool:
    return os.environ.get("VLLM_MOET_K31_DCP_HYPERCUBE", "0") == "1"


@functools.lru_cache(maxsize=1)
def dcp_hypercube_ext():
    name = "k31_dcp_hypercube_sm120"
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

@torch.library.custom_op("k31_fast::dcp_hypercube_lse_reduce", mutates_args=("out",))
def _op_dcp_hypercube_lse_reduce(
    handle: int,
    partial_out: torch.Tensor,
    partial_lse: torch.Tensor,
    out: torch.Tensor,
    is_base2: bool,
    seq_lens: torch.Tensor | None,
    query_start_loc: torch.Tensor | None,
) -> None:
    dcp_hypercube_ext().lse_reduce(
        int(handle),
        partial_out,
        partial_lse,
        out,
        bool(is_base2),
        seq_lens,
        query_start_loc,
    )


@_op_dcp_hypercube_lse_reduce.register_fake
def _op_dcp_hypercube_lse_reduce_fake(
    handle: int,
    partial_out: torch.Tensor,
    partial_lse: torch.Tensor,
    out: torch.Tensor,
    is_base2: bool,
    seq_lens: torch.Tensor | None,
    query_start_loc: torch.Tensor | None,
) -> None:
    return None


def _check_4plus4_topology(group: "ProcessGroup", device: torch.device) -> tuple[bool, str]:
    from k31_pcie_ipc_ag import check_ordered_4plus4_topology

    return check_ordered_4plus4_topology(group, device)


class K31DcpHypercubeWorkspace:
    """1-Launch 3-level hypercube PCIe IPC DCP LSE reduce-scatter workspace (~2.66 MiB/GPU).

    Exposes `lse_reduce(partial_output, partial_lse, is_lse_base_on_e, seq_lens, query_start_loc)`
    matching `DirectDCPA2AWorkspace.lse_reduce` 100% identically for:
      - `world_size == 8` (ordered 4+4 PCIe topology)
      - `1 <= T <= 8`
      - `heads_per_rank == 12`, `head_dim == 512`, `dtype == torch.bfloat16`
    """

    def __init__(
        self,
        group: "ProcessGroup",
        device: int | str | torch.device,
        heads_per_rank: int = _HEADS_PER_RANK,
        head_dim: int = _HEAD_DIM,
        dtype: torch.dtype = torch.bfloat16,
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
        self.max_num_tokens = _MAX_NUM_TOKENS
        self.heads_per_rank = int(heads_per_rank)
        self.head_dim = int(head_dim)
        self.dtype = dtype
        self.cutedsl_counters = None
        self.disabled = True
        self._destroyed = False
        self._handle: int = 0
        self._peer_ptrs: list[int] | None = None
        self._slab_bytes: int = 0

        if not force_enable and not is_dcp_hypercube_enabled():
            return
        if self.device.type != "cuda" or not torch.cuda.is_available():
            logger.warning("K31DcpHypercubeWorkspace requires CUDA; disabling.")
            return
        if (
            self.world_size != _WORLD_SIZE
            or self.heads_per_rank != _HEADS_PER_RANK
            or self.head_dim != _HEAD_DIM
            or self.dtype != torch.bfloat16
        ):
            logger.warning(
                "K31DcpHypercubeWorkspace requires world=8, heads_per_rank=12, head_dim=512, bf16; "
                "got world=%d, heads_per_rank=%d, head_dim=%d, dtype=%s; disabling.",
                self.world_size,
                self.heads_per_rank,
                self.head_dim,
                self.dtype,
            )
            return

        if not skip_topology_check:
            ok, reason = _check_4plus4_topology(self.group, self.device)
            if not ok:
                logger.warning(
                    "K31DcpHypercubeWorkspace disabled: topology check failed (%s).", reason
                )
                return

        ext = dcp_hypercube_ext()
        slab_bytes = int(ext.workspace_bytes())

        from flashinfer.comm.cuda_ipc import create_shared_buffer, cudart

        torch.cuda.set_device(self.device)
        peer_ptrs = create_shared_buffer(slab_bytes, group=self.group)
        cudart.cudaMemset(ctypes.c_void_p(peer_ptrs[self.rank]), 0, slab_bytes)
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.group)

        handle = int(ext.init_workspace(self.rank, peer_ptrs))
        self._peer_ptrs = peer_ptrs
        self._slab_bytes = slab_bytes
        self._handle = handle
        self.disabled = False
        if self.rank == 0:
            msg = (
                f"[k31-dcp-hypercube] initialized 1-launch 3-level PIX->PHB->SYS hypercube "
                f"(world=8, max_T={self.max_num_tokens}, H_per={self.heads_per_rank}, "
                f"D={self.head_dim}, slab={slab_bytes / (1024.0 * 1024.0):.2f} MiB/GPU)"
            )
            logger.info("%s", msg)
            print(msg, flush=True)

    @property
    def initialized(self) -> bool:
        return (not self.disabled) and (not self._destroyed) and self._handle != 0

    def supports(
        self,
        partial_output: torch.Tensor,
        partial_lse: torch.Tensor,
    ) -> bool:
        """Deterministic eligibility check (identical across all 8 ranks!)."""
        if not self.initialized:
            return False
        if not partial_output.is_cuda or not partial_lse.is_cuda:
            return False
        if partial_output.dtype != torch.bfloat16:
            return False
        if partial_lse.dtype not in _SUPPORTED_LSE_DTYPES:
            return False
        if partial_output.ndim != 3 or partial_lse.ndim != 2:
            return False
        T = int(partial_output.shape[0])
        if T < 1 or T > _MAX_NUM_TOKENS:
            return False
        if partial_output.shape[1] != _TOTAL_HEADS or partial_output.shape[2] != _HEAD_DIM:
            return False
        if partial_lse.shape[0] != T or partial_lse.shape[1] != _TOTAL_HEADS:
            return False
        if partial_output.stride(2) != 1 or partial_output.stride(1) != _HEAD_DIM:
            return False
        return (partial_output.stride(0) & 7) == 0

    def lse_reduce(
        self,
        partial_output: torch.Tensor,
        partial_lse: torch.Tensor,
        is_lse_base_on_e: bool,
        seq_lens: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Match `DirectDCPA2AWorkspace.lse_reduce(...)` signature 100% identically."""
        if not self.initialized:
            raise RuntimeError("K31DcpHypercubeWorkspace is not initialized or already destroyed")
        if (seq_lens is None) != (query_start_loc is None):
            raise ValueError("seq_lens and query_start_loc must be provided together")
        if seq_lens is not None and query_start_loc is not None:
            if not seq_lens.is_contiguous():
                seq_lens = seq_lens.contiguous()
            if not query_start_loc.is_contiguous():
                query_start_loc = query_start_loc.contiguous()
        if (
            partial_output.stride(2) != 1
            or partial_output.stride(1) != _HEAD_DIM
            or (partial_output.stride(0) & 7) != 0
            or (partial_output.data_ptr() & 7) != 0
        ):
            partial_output = partial_output.contiguous()
            if (partial_output.data_ptr() & 7) != 0:
                partial_output = partial_output.clone()

        num_tokens = int(partial_output.shape[0])
        output = partial_output.new_empty((num_tokens, _HEADS_PER_RANK, _HEAD_DIM))
        is_base2 = not bool(is_lse_base_on_e)
        torch.ops.k31_fast.dcp_hypercube_lse_reduce(
            self._handle,
            partial_output,
            partial_lse,
            output,
            is_base2,
            seq_lens,
            query_start_loc,
        )
        return output

    def destroy(self) -> None:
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
                dcp_hypercube_ext().destroy_workspace(handle)
            except Exception:
                pass

        if ptrs is not None:
            try:
                from flashinfer.comm.cuda_ipc import free_shared_buffer

                if dist.is_initialized():
                    free_shared_buffer(ptrs, group=self.group)
            except Exception as exc:
                logger.debug("K31DcpHypercubeWorkspace free_shared_buffer ignored error: %s", exc)


_WORKSPACE_CACHE: dict[tuple[Any, ...], K31DcpHypercubeWorkspace | None] = {}


def get_k31_dcp_hypercube_workspace(
    group: "ProcessGroup",
    device: int | str | torch.device,
    heads_per_rank: int = _HEADS_PER_RANK,
    head_dim: int = _HEAD_DIM,
    dtype: torch.dtype = torch.bfloat16,
) -> K31DcpHypercubeWorkspace | None:
    """Cached factory for K31DcpHypercubeWorkspace (returns None when disabled/unsupported)."""
    if not is_dcp_hypercube_enabled():
        return None
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
        dev = torch.device("cuda", torch.cuda.current_device())
    key = (id(group), str(dev), int(heads_per_rank), int(head_dim), dtype)
    if key in _WORKSPACE_CACHE:
        ws = _WORKSPACE_CACHE[key]
        if ws is not None and not ws._destroyed:
            return ws
    ws = K31DcpHypercubeWorkspace(
        group=group,
        device=dev,
        heads_per_rank=heads_per_rank,
        head_dim=head_dim,
        dtype=dtype,
    )
    res = ws if ws.initialized else None
    _WORKSPACE_CACHE[key] = res
    return res


def warmup_k31_dcp_hypercube(worker: Any = None) -> None:
    """Preload the SM120 extension module before CUDA graph capture when enabled."""
    if not is_dcp_hypercube_enabled():
        return
    dcp_hypercube_ext()
