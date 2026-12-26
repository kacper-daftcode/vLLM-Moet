#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Runtime buffers, 3-hop P2P transport, and 2-phase cyclic executor for GLM-5.4
Re-entrant Loop-PP2 (`cut=42`) in vLLM V1.

Execution layout across PP=2 (`rank 0 = Stage 0`, `rank 1 = Stage 1`):
  Stage 0 (physical L0..cut-1; slots 0..cut-1 and 54..54+cut-27):
    Phase A (Phase 0): embed + slots 0..cut-1 -> (h_p0, cycle0_input, beta0)
      Hop 1 (S0 -> S1): h_p0[:T], cycle0_input[:T], beta0[:T] (+ optional positions)
      Hop 2 (S1 -> S0): h_p2_in[:T]
    Phase B (Phase 2): slots 54..c1_cut-1 (re-entrant, reusing local L26..cut-1) -> h_p2_out
      Hop 3 (S0 -> S1): h_p2_out[:T]

  Stage 1 (physical Lcut..77; slots cut..53 and c1_cut..105 + DFlash2 / MTP):
      Hop 1 (S0 -> S1): recv (h_p1_in[:T], cycle0_in[:T], beta0_in[:T])
    Phase A (Phase 1): slots cut..53 + commit Cycle 0 + gate Cycle 1 -> (h_p1_out, beta1)
      Hop 2 (S1 -> S0): h_p1_out[:T]  (cycle1_input == h_p1_out stays local on S1!)
      Hop 3 (S0 -> S1): recv h_p3_in[:T]
    Phase B (Phase 3): slots c1_cut..81 + commit Cycle 1 + coda 82..105
                       + final norm + all 5 DFlash2 aux taps [82, 88, 94, 100, 106]

Key properties:
  - Both stages receive the exact same `SchedulerOutput` from EngineCore, so both
    know `num_tokens` deterministically with ZERO CPU/gloo metadata round-trips.
  - All 3 hops run directly on the active CUDA stream via `PyNcclCommunicator`
    (`ncclGroupStart/End` fused multi-tensor Hop 1; single send/recv Hop 2 & 3),
    with a fallback to `torch.distributed.send/recv` when PyNccl is disabled.
  - FULL CUDA Graphs capture Phase A (`cg_mgr.graphs[desc]`) and Phase B
    (`cg_mgr.graphs_phase_b[desc]`) independently against static GPU buffers with
    zero P2P during capture/profiling; PIECEWISE uses two `BreakableCUDAGraphWrapper`
    instances (`breakable_phase_a`, `breakable_phase_b`); long prefill runs Eager.
  - Under `batch_queue_size >= 2` (PP microbatching / async scheduling), Stage 0's
    Phase 0(step t+1) (42 layers) naturally overlaps Stage 1's Phase 3(step t)
    + LM head + DFlash2 draft (~42-layer equivalent) with strict FIFO hop ordering
    and zero deadlock or buffer aliasing.
"""
from __future__ import annotations

import logging
import os
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from typing import Any

import torch

from tools.glm54_sm120.reentrant_pp2 import (
    GLM54_HIDDEN_SIZE,
    plan_reentrant_pp2,
    verify_reentrant_pp2,
)

try:
    from vllm.logger import init_logger as _init_logger

    logger = _init_logger(__name__)
except Exception:
    logger = logging.getLogger(__name__)

ENV_REENTRANT_PP2 = "VLLM_MOET_GLM54_REENTRANT_PP2"
ENV_PP2_CUT = "VLLM_MOET_GLM54_PP2_CUT"

_TRUTHY = frozenset({"1", "true", "yes", "on"})


def is_reentrant_pp2_enabled(environ: Mapping[str, str] | None = None) -> bool:
    env = os.environ if environ is None else environ
    return env.get(ENV_REENTRANT_PP2, "").strip().lower() in _TRUTHY


def get_reentrant_pp2_cut(environ: Mapping[str, str] | None = None) -> int:
    env = os.environ if environ is None else environ
    raw = env.get(ENV_PP2_CUT, "").strip()
    if not raw:
        return 42
    cut = int(raw)
    plan = plan_reentrant_pp2(cut=cut)
    proof = verify_reentrant_pp2(plan)
    if not proof.valid:
        raise ValueError(f"Invalid Re-entrant PP2 cut={cut}: {proof}")
    return cut


def get_reentrant_pp2_decoder(model: Any) -> Any | None:
    """Return the inner `GlmLoopModel` decoder iff Re-entrant PP2 is active on it."""
    if model is None:
        return None
    inner = getattr(model, "language_model", model)
    decoder = getattr(inner, "model", inner)
    return decoder if getattr(decoder, "_reentrant_pp2", False) else None


class ReentrantPP2Buffers:
    """Persistent static GPU buffers for 4-phase Re-entrant Loop-PP2.

    Sized to `max_num_tokens` once at model load (~192 MiB/GPU at 4096 tokens,
    H=6144 BF16) so both FULL and PIECEWISE CUDA graphs capture fixed addresses.
    """

    def __init__(
        self,
        *,
        pp_rank: int,
        max_num_tokens: int,
        hidden_size: int = GLM54_HIDDEN_SIZE,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cuda",
        relay_positions: bool = False,
        mrope_num_dims: int = 3,
    ) -> None:
        if pp_rank not in (0, 1):
            raise ValueError(f"Re-entrant PP2 requires pp_rank in (0, 1), got {pp_rank}")
        self.pp_rank = pp_rank
        self.max_num_tokens = int(max_num_tokens)
        self.hidden_size = int(hidden_size)
        self.dtype = dtype
        self.device = torch.device(device)
        self.relay_positions = bool(relay_positions)
        self.mrope_num_dims = int(mrope_num_dims)

        if pp_rank == 0:
            self.p0_hidden = torch.zeros(
                (self.max_num_tokens, self.hidden_size), dtype=dtype, device=self.device
            )
            self.p0_c0_in = torch.zeros(
                (self.max_num_tokens, self.hidden_size), dtype=dtype, device=self.device
            )
            self.p0_beta0 = torch.zeros(
                (self.max_num_tokens, 1), dtype=dtype, device=self.device
            )
            self.p2_hidden_in = torch.zeros(
                (self.max_num_tokens, self.hidden_size), dtype=dtype, device=self.device
            )
            self.p2_hidden_out = torch.zeros(
                (self.max_num_tokens, self.hidden_size), dtype=dtype, device=self.device
            )
            self.p1_hidden_in: torch.Tensor | None = None
            self.p1_c0_in: torch.Tensor | None = None
            self.p1_beta0_in: torch.Tensor | None = None
            self.p1_hidden_out: torch.Tensor | None = None
            self.p1_beta1: torch.Tensor | None = None
            self.p3_hidden_in: torch.Tensor | None = None
        else:
            self.p0_hidden = None  # type: ignore[assignment]
            self.p0_c0_in = None  # type: ignore[assignment]
            self.p0_beta0 = None  # type: ignore[assignment]
            self.p2_hidden_in = None  # type: ignore[assignment]
            self.p2_hidden_out = None  # type: ignore[assignment]
            self.p1_hidden_in = torch.zeros(
                (self.max_num_tokens, self.hidden_size), dtype=dtype, device=self.device
            )
            self.p1_c0_in = torch.zeros(
                (self.max_num_tokens, self.hidden_size), dtype=dtype, device=self.device
            )
            self.p1_beta0_in = torch.zeros(
                (self.max_num_tokens, 1), dtype=dtype, device=self.device
            )
            # p1_hidden_out holds the committed Cycle-0 stream sent on Hop 2 AND
            # retained locally as cycle1_input for Phase 3 (read-only after Phase 1).
            self.p1_hidden_out = torch.zeros(
                (self.max_num_tokens, self.hidden_size), dtype=dtype, device=self.device
            )
            self.p1_beta1 = torch.zeros(
                (self.max_num_tokens, 1), dtype=dtype, device=self.device
            )
            self.p3_hidden_in = torch.zeros(
                (self.max_num_tokens, self.hidden_size), dtype=dtype, device=self.device
            )

        self.positions_buf: torch.Tensor | None = (
            torch.zeros(
                (self.max_num_tokens, self.mrope_num_dims),
                dtype=torch.int64,
                device=self.device,
            )
            if self.relay_positions
            else None
        )


class ReentrantPP2Transport:
    """Zero-metadata bidirectional P2P hop transport over vLLM's 2-rank PP group.

    Uses `pp_group.device_communicator.pynccl_comm` directly on the current CUDA
    stream (`ncclGroupStart/End` for fused Hop 1, single `ncclSend/ncclRecv` for
    Hop 2 and Hop 3), falling back to `torch.distributed` when PyNccl is absent.
    """

    def __init__(
        self,
        pp_group: Any,
        device: torch.device | str,
        *,
        warmup: bool = True,
    ) -> None:
        self.pp_group = pp_group
        self.device = torch.device(device)
        self.rank = int(pp_group.rank_in_group)
        self.world_size = int(pp_group.world_size)
        if self.world_size != 2:
            raise ValueError(
                f"Re-entrant Loop-PP2 requires pipeline_parallel_size=2, got {self.world_size}"
            )
        self.peer = 1 - self.rank
        dev_comm = getattr(pp_group, "device_communicator", None)
        pynccl = getattr(dev_comm, "pynccl_comm", None)
        if pynccl is not None and not getattr(pynccl, "disabled", False):
            self._pynccl = pynccl
        else:
            self._pynccl = None
        self._peer_global_rank = (
            int(pp_group.ranks[self.peer]) if hasattr(pp_group, "ranks") else self.peer
        )
        self._device_group = getattr(pp_group, "device_group", None)
        self._warmed_up = False
        if warmup:
            self.warmup_channels()

    def _current_stream(self) -> Any:
        if self.device.type == "cuda":
            return torch.cuda.current_stream(self.device)
        return None

    def warmup_channels(self) -> None:
        """Establish bidirectional NCCL P2P channels at init so step 0 has zero
        lazy-connect stalls."""
        if self._warmed_up:
            return
        self._warmed_up = True
        if self._pynccl is None:
            return
        buf = torch.zeros((1,), dtype=torch.bfloat16, device=self.device)
        stream = self._current_stream()
        # Establish S0 -> S1 then S1 -> S0 while both ranks are in lockstep init.
        if self.rank == 0:
            self._pynccl.send(buf, dst=1, stream=stream)
            self._pynccl.recv(buf, src=1, stream=stream)
        else:
            self._pynccl.recv(buf, src=0, stream=stream)
            self._pynccl.send(buf, dst=0, stream=stream)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        logger.info(
            "Re-entrant PP2 transport initialized (backend=pynccl, pp_rank=%d, peer=%d)",
            self.rank,
            self.peer,
        )

    def _send_list(self, tensors: list[torch.Tensor], dst: int) -> None:
        if self._pynccl is not None:
            stream = self._current_stream()
            if len(tensors) > 1:
                self._pynccl.group_start()
                for t in tensors:
                    self._pynccl.send(t, dst=dst, stream=stream)
                self._pynccl.group_end()
            else:
                self._pynccl.send(tensors[0], dst=dst, stream=stream)
            return
        import torch.distributed as dist

        dst_global = (
            int(self.pp_group.ranks[dst]) if hasattr(self.pp_group, "ranks") else dst
        )
        for t in tensors:
            dist.send(t, dst=dst_global, group=self._device_group)

    def _recv_list(self, tensors: list[torch.Tensor], src: int) -> None:
        if self._pynccl is not None:
            stream = self._current_stream()
            if len(tensors) > 1:
                self._pynccl.group_start()
                for t in tensors:
                    self._pynccl.recv(t, src=src, stream=stream)
                self._pynccl.group_end()
            else:
                self._pynccl.recv(tensors[0], src=src, stream=stream)
            return
        import torch.distributed as dist

        src_global = (
            int(self.pp_group.ranks[src]) if hasattr(self.pp_group, "ranks") else src
        )
        for t in tensors:
            dist.recv(t, src=src_global, group=self._device_group)

    def hop1_send(
        self,
        hidden: torch.Tensor,
        cycle0_input: torch.Tensor,
        beta0: torch.Tensor,
        positions: torch.Tensor | None = None,
    ) -> None:
        assert self.rank == 0
        items = [hidden.contiguous(), cycle0_input.contiguous(), beta0.contiguous()]
        if positions is not None:
            items.append(positions.contiguous())
        self._send_list(items, dst=1)

    def hop1_recv(
        self,
        hidden_buf: torch.Tensor,
        cycle0_buf: torch.Tensor,
        beta0_buf: torch.Tensor,
        positions_buf: torch.Tensor | None = None,
    ) -> None:
        assert self.rank == 1
        assert hidden_buf.is_contiguous() and cycle0_buf.is_contiguous() and beta0_buf.is_contiguous()
        items = [hidden_buf, cycle0_buf, beta0_buf]
        if positions_buf is not None:
            assert positions_buf.is_contiguous()
            items.append(positions_buf)
        self._recv_list(items, src=0)

    def hop2_send(self, hidden: torch.Tensor) -> None:
        assert self.rank == 1
        self._send_list([hidden.contiguous()], dst=0)

    def hop2_recv(self, hidden_buf: torch.Tensor) -> None:
        assert self.rank == 0
        assert hidden_buf.is_contiguous()
        self._recv_list([hidden_buf], src=1)

    def hop3_send(self, hidden: torch.Tensor) -> None:
        assert self.rank == 0
        self._send_list([hidden.contiguous()], dst=1)

    def hop3_recv(self, hidden_buf: torch.Tensor) -> None:
        assert self.rank == 1
        assert hidden_buf.is_contiguous()
        self._recv_list([hidden_buf], src=0)


class ReentrantPP2Runner:
    """Two-phase cyclic executor & CUDA graph coordinator for GLM-5.4 Re-entrant PP2."""

    def __init__(
        self,
        *,
        decoder: Any,
        vllm_config: Any,
        max_num_tokens: int,
        dtype: torch.dtype,
        device: torch.device | str,
        relay_positions: bool = False,
        mrope_num_dims: int = 3,
        pp_group: Any | None = None,
        transport: ReentrantPP2Transport | Any | None = None,
    ) -> None:
        if pp_group is None:
            from vllm.distributed.parallel_state import get_pp_group

            pp_group = get_pp_group()
        self.decoder = decoder
        self.vllm_config = vllm_config
        self.pp_rank = int(pp_group.rank_in_group)
        self.is_first_pp_rank = self.pp_rank == 0
        self.is_last_pp_rank = self.pp_rank == 1
        self.device = torch.device(device)
        self.dtype = dtype
        self.max_num_tokens = int(max_num_tokens)
        self.relay_positions = bool(relay_positions)
        hidden_size = int(decoder.config.hidden_size)
        self.buffers = ReentrantPP2Buffers(
            pp_rank=self.pp_rank,
            max_num_tokens=self.max_num_tokens,
            hidden_size=hidden_size,
            dtype=dtype,
            device=self.device,
            relay_positions=self.relay_positions,
            mrope_num_dims=mrope_num_dims,
        )
        self.transport = (
            transport
            if transport is not None
            else ReentrantPP2Transport(pp_group, self.device, warmup=True)
        )
        logger.info(
            "Re-entrant Loop-PP2 runner ready: cut=%d pp_rank=%d "
            "phase_a=%d..%d (%d slots) phase_b=%d..%d (%d slots) "
            "max_num_tokens=%d relay_positions=%s",
            getattr(decoder, "_pp2_cut", 42),
            self.pp_rank,
            decoder._pp2_phase_a_slots[0],
            decoder._pp2_phase_a_slots[-1],
            len(decoder._pp2_phase_a_slots),
            decoder._pp2_phase_b_slots[0],
            decoder._pp2_phase_b_slots[-1],
            len(decoder._pp2_phase_b_slots),
            self.max_num_tokens,
            self.relay_positions,
        )

    # ------------------------------------------------------------------
    # Persistent Phase A / Phase B callables for BreakableCUDAGraph & FULL
    # ------------------------------------------------------------------

    def _run_phase_a_into_bufs(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None,
        n: int,
    ) -> None:
        bufs = self.buffers
        if self.is_first_pp_rank:
            h_p0, c0_in, beta0 = self.decoder.forward_phase_a(
                input_ids=input_ids,
                positions=positions,
                intermediate_tensors=None,
                inputs_embeds=inputs_embeds,
            )
            bufs.p0_hidden[:n].copy_(h_p0)
            bufs.p0_c0_in[:n].copy_(c0_in)
            bufs.p0_beta0[:n].copy_(beta0)
        else:
            assert (
                bufs.p1_hidden_in is not None
                and bufs.p1_c0_in is not None
                and bufs.p1_beta0_in is not None
                and bufs.p1_hidden_out is not None
                and bufs.p1_beta1 is not None
            )
            h_p1, beta1 = self.decoder.forward_phase_a(
                input_ids=None,
                positions=positions,
                intermediate_tensors={
                    "hidden_states": bufs.p1_hidden_in[:n],
                    "cycle0_input": bufs.p1_c0_in[:n],
                    "beta0": bufs.p1_beta0_in[:n],
                },
                inputs_embeds=None,
            )
            bufs.p1_hidden_out[:n].copy_(h_p1)
            bufs.p1_beta1[:n].copy_(beta1)

    def _run_phase_b_into_bufs(
        self,
        positions: torch.Tensor,
        n: int,
        store_s1_output: Callable[[int, Any], None] | None = None,
    ) -> Any:
        bufs = self.buffers
        if self.is_first_pp_rank:
            h_p2 = self.decoder.forward_phase_b(
                positions=positions,
                intermediate_tensors={"hidden_states": bufs.p2_hidden_in[:n]},
            )
            bufs.p2_hidden_out[:n].copy_(h_p2)
            return None
        assert (
            bufs.p3_hidden_in is not None
            and bufs.p1_hidden_out is not None
            and bufs.p1_beta1 is not None
        )
        out = self.decoder.forward_phase_b(
            positions=positions,
            intermediate_tensors={
                "hidden_states": bufs.p3_hidden_in[:n],
                "cycle1_input": bufs.p1_hidden_out[:n],
                "beta1": bufs.p1_beta1[:n],
            },
        )
        if store_s1_output is not None:
            store_s1_output(n, out)
            return None
        return out

    def init_breakable_runners(self, cg_mgr: Any) -> None:
        """Create idempotent Phase A and Phase B BreakableCUDAGraphWrappers on `cg_mgr`."""
        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphWrapper
        from vllm.config.compilation import CUDAGraphMode

        if getattr(cg_mgr, "breakable_phase_a", None) is None:

            def _phase_a_runnable(
                input_ids: torch.Tensor | None,
                positions: torch.Tensor,
                inputs_embeds: torch.Tensor | None,
                p1_hidden_in: torch.Tensor | None,
                p1_c0_in: torch.Tensor | None,
                p1_beta0_in: torch.Tensor | None,
            ) -> None:
                n = int(positions.shape[-1])
                if self.is_first_pp_rank:
                    h_p0, c0_in, beta0 = self.decoder.forward_phase_a(
                        input_ids=input_ids,
                        positions=positions,
                        intermediate_tensors=None,
                        inputs_embeds=inputs_embeds,
                    )
                    self.buffers.p0_hidden[:n].copy_(h_p0)
                    self.buffers.p0_c0_in[:n].copy_(c0_in)
                    self.buffers.p0_beta0[:n].copy_(beta0)
                    return self.buffers.p0_hidden[:n]
                else:
                    assert (
                        p1_hidden_in is not None
                        and p1_c0_in is not None
                        and p1_beta0_in is not None
                        and self.buffers.p1_hidden_out is not None
                        and self.buffers.p1_beta1 is not None
                    )
                    h_p1, beta1 = self.decoder.forward_phase_a(
                        input_ids=None,
                        positions=positions,
                        intermediate_tensors={
                            "hidden_states": p1_hidden_in,
                            "cycle0_input": p1_c0_in,
                            "beta0": p1_beta0_in,
                        },
                        inputs_embeds=None,
                    )
                    self.buffers.p1_hidden_out[:n].copy_(h_p1)
                    self.buffers.p1_beta1[:n].copy_(beta1)
                    return self.buffers.p1_hidden_out[:n]

            cg_mgr.breakable_phase_a = BreakableCUDAGraphWrapper(
                _phase_a_runnable,
                cg_mgr.vllm_config,
                runtime_mode=CUDAGraphMode.PIECEWISE,
            )

        if getattr(cg_mgr, "breakable_phase_b", None) is None:

            def _phase_b_runnable(
                positions: torch.Tensor,
                in_hidden: torch.Tensor,
                c1_in: torch.Tensor | None,
                b1_in: torch.Tensor | None,
            ) -> Any:
                n = int(positions.shape[-1])
                if self.is_first_pp_rank:
                    h_p2 = self.decoder.forward_phase_b(
                        positions=positions,
                        intermediate_tensors={"hidden_states": in_hidden},
                    )
                    self.buffers.p2_hidden_out[:n].copy_(h_p2)
                    return self.buffers.p2_hidden_out[:n]
                assert c1_in is not None and b1_in is not None
                out = self.decoder.forward_phase_b(
                    positions=positions,
                    intermediate_tensors={
                        "hidden_states": in_hidden,
                        "cycle1_input": c1_in,
                        "beta1": b1_in,
                    },
                )
                return out

            cg_mgr.breakable_phase_b = BreakableCUDAGraphWrapper(
                _phase_b_runnable,
                cg_mgr.vllm_config,
                runtime_mode=CUDAGraphMode.PIECEWISE,
            )

    # ------------------------------------------------------------------
    # Two-phase CUDA Graph capture (FULL + PIECEWISE Breakable)
    # ------------------------------------------------------------------

    def capture_model_graphs(
        self,
        cg_mgr: Any,
        model: Any,
        model_state: Any,
        input_buffers: Any,
        block_tables: Any,
        attn_groups: Any,
        kv_cache_config: Any,
        *,
        pcp_manager: Any = None,
        use_aux_hidden_state_outputs: bool = False,
        lora_capture_hook: Callable[[int, int, int], None] | None = None,
        progress_bar_desc: str = "Capturing CUDA graphs (Re-entrant PP2)",
    ) -> None:
        """Capture Phase A and Phase B FULL & PIECEWISE CUDA graphs locally (zero P2P)."""
        from tqdm import tqdm

        from vllm.compilation.counter import compilation_counter
        from vllm.compilation.cudagraph_pool import capture_pool
        from vllm.config.compilation import CUDAGraphMode
        from vllm.distributed.parallel_state import graph_capture, is_global_first_rank
        from vllm.forward_context import BatchDescriptor, set_forward_context
        from vllm.model_executor.models.interfaces import requires_raw_input_tokens
        from vllm.model_executor.offloader.base import get_offloader
        from vllm.v1.worker.gpu.cudagraph_utils import (
            model_capture_stream,
            prepare_inputs_to_capture,
        )

        cg_mgr.use_aux_hidden_state_outputs = use_aux_hidden_state_outputs
        if cg_mgr.use_breakable_cg:
            self.init_breakable_runners(cg_mgr)

        if cg_mgr.cudagraph_mode.has_piecewise_cudagraphs() and not cg_mgr.use_breakable_cg:
            raise RuntimeError(
                "Re-entrant Loop-PP2 PIECEWISE CUDA graphs require "
                "VLLM_USE_BREAKABLE_CUDAGRAPH=1 (or cudagraph_mode=FULL/NONE)."
            )

        max_tokens = max(
            (d.num_tokens for descs in cg_mgr._capture_descs.values() for d in descs),
            default=0,
        )
        model_config = cg_mgr.vllm_config.model_config
        uses_inputs_embeds = (
            model_config.supports_multimodal_inputs or model_config.enable_prompt_embeds
        )

        def persistent_like(x: torch.Tensor) -> torch.Tensor:
            return x.new_empty((max(max_tokens, x.shape[0]), *x.shape[1:]))

        def store_s1_capture_output(num_tokens: int, model_output: Any) -> None:
            if isinstance(model_output, tuple):
                hidden_states, aux_hidden_states = model_output
            else:
                hidden_states = model_output
                aux_hidden_states = []
            if cg_mgr.hidden_states is None:
                cg_mgr.hidden_states = persistent_like(hidden_states)
            cg_mgr.hidden_states[:num_tokens].copy_(hidden_states)
            if cg_mgr.use_aux_hidden_state_outputs and not cg_mgr.aux_hidden_states:
                cg_mgr.aux_hidden_states = [
                    persistent_like(x) for x in aux_hidden_states
                ]
            for i, aux in enumerate(aux_hidden_states):
                cg_mgr.aux_hidden_states[i][:num_tokens].copy_(aux)

        cg_mgr.owner_stream = model_capture_stream(model)
        if not hasattr(cg_mgr, "graphs_phase_b"):
            cg_mgr.graphs_phase_b = {}

        with graph_capture(cg_mgr.device, cg_mgr.owner_stream) as context, ExitStack():
            cg_mgr.capture_stream = context.stream
            for mode in (CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL):
                if mode not in cg_mgr._capture_descs:
                    continue
                descs = cg_mgr._capture_descs[mode]
                if (
                    mode == CUDAGraphMode.FULL
                    and cg_mgr._max_full_descs_to_capture is not None
                ):
                    descs = descs[: cg_mgr._max_full_descs_to_capture]
                if is_global_first_rank():
                    descs = tqdm(descs, desc=f"{progress_bar_desc} ({mode.name})")

                for desc in descs:
                    num_tokens = desc.num_tokens
                    num_reqs = desc.num_reqs or min(num_tokens, cg_mgr.max_num_reqs)
                    if lora_capture_hook is not None:
                        lora_capture_hook(desc.num_active_loras, num_reqs, num_tokens)

                    num_tokens_across_dp = (
                        torch.full(
                            (cg_mgr.dp_size,),
                            num_tokens,
                            dtype=torch.int32,
                            device="cpu",
                        )
                        if cg_mgr.dp_size > 1
                        else None
                    )

                    input_ids: torch.Tensor | None = input_buffers.input_ids[:num_tokens]
                    inputs_embeds: torch.Tensor | None = None
                    if uses_inputs_embeds and self.is_first_pp_rank:
                        inputs_embeds = model_state.dummy_inputs_embeds(num_tokens)
                        if inputs_embeds is not None and not requires_raw_input_tokens(
                            model
                        ):
                            input_ids = None
                    if not self.is_first_pp_rank:
                        if not requires_raw_input_tokens(model):
                            input_ids = None
                        inputs_embeds = None

                    dummy_extra = model_state.prepare_dummy_inputs(num_reqs, num_tokens)
                    positions = dummy_extra.get(
                        "positions", input_buffers.positions[:num_tokens]
                    )

                    def _prep_attn():
                        am, sm = prepare_inputs_to_capture(
                            num_reqs,
                            num_tokens,
                            model_state,
                            input_buffers,
                            block_tables,
                            attn_groups,
                            kv_cache_config,
                            full_cudagraph=(desc.cg_mode == CUDAGraphMode.FULL),
                            max_query_len=desc.max_query_len
                            or desc.uniform_token_count,
                            pcp_manager=pcp_manager,
                        )
                        input_buffers.is_padding.fill_(True)
                        ip = input_buffers.is_padding[:num_tokens]
                        if pcp_manager is not None:
                            ip = pcp_manager.moe_is_padding(ip)
                        return am, sm, ip

                    # 1. Warmup both phases eagerly (zero P2P).
                    attn_metadata, slot_mappings, is_padding = _prep_attn()
                    with set_forward_context(
                        attn_metadata,
                        cg_mgr.vllm_config,
                        num_tokens=num_tokens,
                        cudagraph_runtime_mode=CUDAGraphMode.NONE,
                        num_tokens_across_dp=num_tokens_across_dp,
                        slot_mapping=slot_mappings,
                        batch_descriptor=None,
                        is_padding=is_padding,
                    ):
                        self._run_phase_a_into_bufs(
                            input_ids, positions, inputs_embeds, num_tokens
                        )
                    self.decoder.reset_step_cache()
                    with set_forward_context(
                        attn_metadata,
                        cg_mgr.vllm_config,
                        num_tokens=num_tokens,
                        cudagraph_runtime_mode=CUDAGraphMode.NONE,
                        num_tokens_across_dp=num_tokens_across_dp,
                        slot_mapping=slot_mappings,
                        batch_descriptor=None,
                        is_padding=is_padding,
                    ):
                        self._run_phase_b_into_bufs(
                            positions,
                            num_tokens,
                            store_s1_capture_output if self.is_last_pp_rank else None,
                        )

                    # 2. Capture fresh attention state.
                    attn_metadata, slot_mappings, is_padding = _prep_attn()
                    if desc.cg_mode == CUDAGraphMode.PIECEWISE:
                        batch_descriptor = BatchDescriptor(
                            num_tokens=num_tokens,
                            num_active_loras=desc.num_active_loras,
                        )
                        bufs = self.buffers
                        with set_forward_context(
                            attn_metadata,
                            cg_mgr.vllm_config,
                            num_tokens=num_tokens,
                            cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE,
                            num_tokens_across_dp=num_tokens_across_dp,
                            slot_mapping=slot_mappings,
                            batch_descriptor=batch_descriptor,
                            is_padding=is_padding,
                        ):
                            cg_mgr.breakable_phase_a(
                                input_ids,
                                positions,
                                inputs_embeds,
                                None if self.is_first_pp_rank else bufs.p1_hidden_in[:num_tokens],
                                None if self.is_first_pp_rank else bufs.p1_c0_in[:num_tokens],
                                None if self.is_first_pp_rank else bufs.p1_beta0_in[:num_tokens],
                            )
                        self.decoder.reset_step_cache()
                        with set_forward_context(
                            attn_metadata,
                            cg_mgr.vllm_config,
                            num_tokens=num_tokens,
                            cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE,
                            num_tokens_across_dp=num_tokens_across_dp,
                            slot_mapping=slot_mappings,
                            batch_descriptor=batch_descriptor,
                            is_padding=is_padding,
                        ):
                            cg_mgr.breakable_phase_b(
                                positions,
                                bufs.p2_hidden_in[:num_tokens]
                                if self.is_first_pp_rank
                                else bufs.p3_hidden_in[:num_tokens],
                                None if self.is_first_pp_rank else bufs.p1_hidden_out[:num_tokens],
                                None if self.is_first_pp_rank else bufs.p1_beta1[:num_tokens],
                            )
                        continue

                    # FULL mode: capture Phase A and Phase B as two dedicated graphs.
                    assert desc not in cg_mgr.graphs, f"Graph already captured for {desc}"
                    graph_a = torch.cuda.CUDAGraph(keep_graph=cg_mgr.keep_graphs)
                    graph_b = torch.cuda.CUDAGraph(keep_graph=cg_mgr.keep_graphs)
                    get_offloader().sync_prev_onload()
                    if cg_mgr._capture_mem_samples is not None:
                        torch.accelerator.synchronize()
                        free_before = torch.accelerator.get_memory_info()[0]

                    with (
                        capture_pool(cg_mgr.pool, cg_mgr.vllm_config) as pool,
                        torch.cuda.graph(
                            graph_a, pool, stream=cg_mgr._capture_stream(desc)
                        ),
                    ):
                        with set_forward_context(
                            attn_metadata,
                            cg_mgr.vllm_config,
                            num_tokens=num_tokens,
                            cudagraph_runtime_mode=CUDAGraphMode.FULL,
                            num_tokens_across_dp=num_tokens_across_dp,
                            slot_mapping=slot_mappings,
                            batch_descriptor=None,
                            is_padding=is_padding,
                        ):
                            self._run_phase_a_into_bufs(
                                input_ids, positions, inputs_embeds, num_tokens
                            )
                        get_offloader().join_after_forward()
                    if cg_mgr.keep_graphs:
                        graph_a.instantiate()

                    self.decoder.reset_step_cache()

                    with (
                        capture_pool(cg_mgr.pool, cg_mgr.vllm_config) as pool,
                        torch.cuda.graph(
                            graph_b, pool, stream=cg_mgr._capture_stream(desc)
                        ),
                    ):
                        with set_forward_context(
                            attn_metadata,
                            cg_mgr.vllm_config,
                            num_tokens=num_tokens,
                            cudagraph_runtime_mode=CUDAGraphMode.FULL,
                            num_tokens_across_dp=num_tokens_across_dp,
                            slot_mapping=slot_mappings,
                            batch_descriptor=None,
                            is_padding=is_padding,
                        ):
                            self._run_phase_b_into_bufs(
                                positions,
                                num_tokens,
                                store_s1_capture_output if self.is_last_pp_rank else None,
                            )
                        get_offloader().join_after_forward()
                    if cg_mgr.keep_graphs:
                        graph_b.instantiate()

                    if cg_mgr._capture_mem_samples is not None:
                        torch.accelerator.synchronize()
                        free_after = torch.accelerator.get_memory_info()[0]
                        cg_mgr._capture_mem_samples.append(free_before - free_after)

                    cg_mgr.graphs[desc] = graph_a
                    cg_mgr.graphs_phase_b[desc] = graph_b
                    compilation_counter.num_cudagraph_captured += 1

        cg_mgr._graphs_captured = True

    # ------------------------------------------------------------------
    # Runtime execution (FULL / PIECEWISE / Eager, dummy & live 3-hop)
    # ------------------------------------------------------------------

    def _replay_full_phase_a(self, cg_mgr: Any, batch_desc: Any) -> None:
        from vllm.model_executor.offloader.base import get_offloader

        cg_mgr._check_replay_stream()
        get_offloader().sync_prev_onload()
        cg_mgr.graphs[batch_desc].replay()

    def _replay_full_phase_b(self, cg_mgr: Any, batch_desc: Any) -> Any:
        from vllm.model_executor.offloader.base import get_offloader

        cg_mgr._check_replay_stream()
        get_offloader().sync_prev_onload()
        cg_mgr.graphs_phase_b[batch_desc].replay()
        if not self.is_last_pp_rank:
            return None
        assert cg_mgr.hidden_states is not None
        hidden_states = cg_mgr.hidden_states[: batch_desc.num_tokens]
        if not cg_mgr.use_aux_hidden_state_outputs:
            return hidden_states
        return hidden_states, [
            x[: batch_desc.num_tokens] for x in cg_mgr.aux_hidden_states
        ]

    def execute(
        self,
        *,
        cg_mgr: Any | None,
        batch_desc: Any,
        model_inputs: dict[str, Any],
        input_batch: Any,
        scheduler_output: Any,
        attn_metadata: Any,
        slot_mappings_by_layer: Any,
        dp_sync_state: Any,
        ubatch_slices: Any,
        skip_compiled: bool,
        kv_connector: Any,
        generic_kvp: Any,
        batch_req_state: Any,
        req_states: Any,
        dummy_run: bool,
    ) -> Any:
        """Execute one full 4-phase cyclic Re-entrant PP2 step (or local dummy run)."""
        from vllm.config.compilation import CUDAGraphMode
        from vllm.forward_context import BatchDescriptor, set_forward_context

        num_tokens = int(input_batch.num_tokens)
        n = int(input_batch.num_tokens_after_padding)
        positions = model_inputs["positions"]
        input_ids = model_inputs["input_ids"]
        inputs_embeds = model_inputs["inputs_embeds"]
        bufs = self.buffers
        is_full = batch_desc.cg_mode == CUDAGraphMode.FULL
        is_pw = batch_desc.cg_mode == CUDAGraphMode.PIECEWISE

        def _fwd_ctx(cg_mode: Any):
            bd = BatchDescriptor(
                num_tokens=n,
                num_active_loras=batch_desc.num_active_loras,
            )
            return set_forward_context(
                attn_metadata,
                self.vllm_config,
                num_tokens=n,
                cudagraph_runtime_mode=cg_mode,
                num_tokens_across_dp=dp_sync_state
                and dp_sync_state.num_tokens_across_dp,
                batch_descriptor=bd,
                ubatch_slices=ubatch_slices,
                slot_mapping=slot_mappings_by_layer,
                skip_compiled=skip_compiled,
                is_padding=input_batch.is_padding,
            )

        def _pre_forward() -> None:
            kv_connector.pre_forward(
                scheduler_output, input_batch, attn_metadata=attn_metadata
            )
            if not is_full and generic_kvp is not None:
                generic_kvp.prepare(
                    batch_req_state, req_states.num_computed_tokens_np
                )

        # ==================== STAGE 0 (PP rank 0) ====================
        if self.is_first_pp_rank:
            # --- Phase 0 (slots 0..cut-1) ---
            if is_full:
                assert cg_mgr is not None
                _pre_forward()
                self._replay_full_phase_a(cg_mgr, batch_desc)
                h_p0, c0_in, beta0 = (
                    bufs.p0_hidden[:num_tokens],
                    bufs.p0_c0_in[:num_tokens],
                    bufs.p0_beta0[:num_tokens],
                )
            elif is_pw:
                assert cg_mgr is not None
                with _fwd_ctx(CUDAGraphMode.PIECEWISE):
                    _pre_forward()
                    cg_mgr.breakable_phase_a(
                        input_ids, positions, inputs_embeds, None, None, None
                    )
                h_p0, c0_in, beta0 = (
                    bufs.p0_hidden[:num_tokens],
                    bufs.p0_c0_in[:num_tokens],
                    bufs.p0_beta0[:num_tokens],
                )
            else:
                with _fwd_ctx(CUDAGraphMode.NONE):
                    _pre_forward()
                    h_p0_full, c0_full, b0_full = self.decoder.forward_phase_a(
                        input_ids=input_ids,
                        positions=positions,
                        intermediate_tensors=None,
                        inputs_embeds=inputs_embeds,
                    )
                h_p0, c0_in, beta0 = (
                    h_p0_full[:num_tokens],
                    c0_full[:num_tokens],
                    b0_full[:num_tokens],
                )

            # --- Hop 1 (S0 -> S1) + Hop 2 (S1 -> S0) ---
            if not dummy_run:
                pos_send = None
                if self.relay_positions:
                    assert bufs.positions_buf is not None
                    pos_tm = positions[..., :num_tokens].movedim(-1, 0)
                    bufs.positions_buf[:num_tokens].copy_(pos_tm)
                    pos_send = bufs.positions_buf[:num_tokens]
                self.transport.hop1_send(h_p0, c0_in, beta0, positions=pos_send)
                self.transport.hop2_recv(bufs.p2_hidden_in[:num_tokens])

            # --- Phase 2 (slots 54..c1_cut-1, re-entrant) ---
            if is_full:
                assert cg_mgr is not None
                self._replay_full_phase_b(cg_mgr, batch_desc)
                h_p2 = bufs.p2_hidden_out[:num_tokens]
            elif is_pw:
                assert cg_mgr is not None
                self.decoder.reset_step_cache()
                with _fwd_ctx(CUDAGraphMode.PIECEWISE):
                    cg_mgr.breakable_phase_b(
                        positions, bufs.p2_hidden_in[:n], None, None
                    )
                h_p2 = bufs.p2_hidden_out[:num_tokens]
            else:
                self.decoder.reset_step_cache()
                with _fwd_ctx(CUDAGraphMode.NONE):
                    h_p2_full = self.decoder.forward_phase_b(
                        positions=positions,
                        intermediate_tensors={
                            "hidden_states": bufs.p2_hidden_in[:n]
                        },
                    )
                h_p2 = h_p2_full[:num_tokens]

            # --- Hop 3 (S0 -> S1) ---
            if not dummy_run:
                self.transport.hop3_send(h_p2)
            return None

        # ==================== STAGE 1 (PP rank 1) ====================
        assert (
            bufs.p1_hidden_in is not None
            and bufs.p1_c0_in is not None
            and bufs.p1_beta0_in is not None
            and bufs.p1_hidden_out is not None
            and bufs.p1_beta1 is not None
            and bufs.p3_hidden_in is not None
        )

        # --- Hop 1 recv (S0 -> S1) ---
        if not dummy_run:
            pos_recv = (
                bufs.positions_buf[:num_tokens]
                if self.relay_positions and bufs.positions_buf is not None
                else None
            )
            self.transport.hop1_recv(
                bufs.p1_hidden_in[:num_tokens],
                bufs.p1_c0_in[:num_tokens],
                bufs.p1_beta0_in[:num_tokens],
                positions_buf=pos_recv,
            )
            if pos_recv is not None:
                positions[..., :num_tokens].copy_(pos_recv.movedim(0, -1))

        # --- Phase 1 (slots cut..53 + commit C0 + gate C1) ---
        if is_full:
            assert cg_mgr is not None
            _pre_forward()
            self._replay_full_phase_a(cg_mgr, batch_desc)
            h_p1 = bufs.p1_hidden_out[:num_tokens]
            c1_in_full = bufs.p1_hidden_out[:n]
            b1_full = bufs.p1_beta1[:n]
        elif is_pw:
            assert cg_mgr is not None
            with _fwd_ctx(CUDAGraphMode.PIECEWISE):
                _pre_forward()
                cg_mgr.breakable_phase_a(
                    None,
                    positions,
                    None,
                    bufs.p1_hidden_in[:n],
                    bufs.p1_c0_in[:n],
                    bufs.p1_beta0_in[:n],
                )
            h_p1 = bufs.p1_hidden_out[:num_tokens]
            c1_in_full = bufs.p1_hidden_out[:n]
            b1_full = bufs.p1_beta1[:n]
        else:
            with _fwd_ctx(CUDAGraphMode.NONE):
                _pre_forward()
                c1_in_full, b1_full = self.decoder.forward_phase_a(
                    input_ids=None,
                    positions=positions,
                    intermediate_tensors={
                        "hidden_states": bufs.p1_hidden_in[:n],
                        "cycle0_input": bufs.p1_c0_in[:n],
                        "beta0": bufs.p1_beta0_in[:n],
                    },
                    inputs_embeds=None,
                )
            h_p1 = c1_in_full[:num_tokens]

        # --- Hop 2 send (S1 -> S0) + Hop 3 recv (S0 -> S1) ---
        if not dummy_run:
            self.transport.hop2_send(h_p1)
            self.transport.hop3_recv(bufs.p3_hidden_in[:num_tokens])

        # --- Phase 3 (slots c1_cut..81 + commit C1 + coda 82..105 + final norm + aux taps) ---
        if is_full:
            assert cg_mgr is not None
            return self._replay_full_phase_b(cg_mgr, batch_desc)
        if is_pw:
            assert cg_mgr is not None
            self.decoder.reset_step_cache()
            with _fwd_ctx(CUDAGraphMode.PIECEWISE):
                return cg_mgr.breakable_phase_b(
                    positions, bufs.p3_hidden_in[:n], c1_in_full, b1_full
                )
        self.decoder.reset_step_cache()
        with _fwd_ctx(CUDAGraphMode.NONE):
            return self.decoder.forward_phase_b(
                positions=positions,
                intermediate_tensors={
                    "hidden_states": bufs.p3_hidden_in[:n],
                    "cycle1_input": c1_in_full,
                    "beta1": b1_full,
                },
            )
