#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Anchored, idempotent M9 patcher: Re-entrant Loop-PP2 (`cut=42`) V1 Cyclic PP Runner Hook.

Wires `tools/glm54_sm120/reentrant_pp2.py` + `reentrant_pp2_runtime.py` cleanly into
vLLM V1 (`TP=4, PP=2` on 8x RTX PRO 6000 Blackwell):
  1. `models/glm_loop/nvidia/model.py`:
     - Mixes `EagleModelMixin` (`supports_aux_hidden_states_over_pp = True`) into
       `GlmLoopModel` so DFlash2 aux taps `[82, 88, 94, 100, 106]` work over PP=2
       with zero cross-stage aux relays.
     - Opt-in (`VLLM_MOET_GLM54_REENTRANT_PP2=1`, `VLLM_MOET_GLM54_PP2_CUT=42`)
       non-contiguous Re-entrant PP2 slot construction:
         Stage 0: physical L0..41  (slots 0..41 + re-entrant 54..69)
         Stage 1: physical L42..77 (slots 42..53 + re-entrant 70..81 + coda 82..105)
                  + shared `embed_tokens` on Stage 1 when speculative decoding is active
                  (so DFlash2/MTP shares target `embed_tokens` cleanly on Stage 1).
     - Zero duplicated physical layers (78 total, NOT 106), zero `PipelineCache`
       replicas, zero remote Top-K relays.
     - Phase-local `_bind_next_norms`, `PPMissingLayer`-safe `_enter_region`, and
       dedicated `forward_phase_a` / `forward_phase_b` + `reset_step_cache`.
  2. `v1/worker/gpu/model_runner.py`:
     - Initializes `self.reentrant_pp2 = ReentrantPP2Runner(...)` on `load_model()`
       when Re-entrant PP2 is active on `self.model`.
     - Attaches `self.cudagraph_manager.reentrant_pp2 = self.reentrant_pp2`.
     - Routes `execute_model()` through `self.reentrant_pp2.execute(...)` (FULL
       2-graph, PIECEWISE BreakableCG, Eager, and zero-P2P `dummy_run`).
  3. `v1/worker/gpu/cudagraph_utils.py`:
     - Adds `graphs_phase_b`, `breakable_phase_a`, `breakable_phase_b`, and
       `reentrant_pp2` hook to `ModelCudaGraphManager` (preserving profiling
       memory extrapolation and clean `release_graphs()` teardown).
  4. `v1/worker/gpu_worker.py`:
     - Bypasses stock unidirectional PP transport (`create_pp_transport` /
       `irecv_tensor_dict` / `isend_tensor_dict`) when `reentrant_pp2` is active.

Environment controls (100% opt-in; zero behavior change when unset):
  - `VLLM_MOET_GLM54_REENTRANT_PP2=1`
  - `VLLM_MOET_GLM54_PP2_CUT=42` (valid full indexer anchors in loop: 30, 34, 38, 42, 46, 50)
"""
from __future__ import annotations

import argparse
import ast
import dataclasses
import os
import pathlib
import sys

MARKER = "[vllm-moet-glm54-sm120]:m9-reentrant-pp2"


@dataclasses.dataclass(frozen=True)
class Hunk:
    name: str
    old: str
    new: str


@dataclasses.dataclass(frozen=True)
class FilePatch:
    rel_path: str
    hunks: tuple[Hunk, ...]


_GLM_LOOP_MODEL_METHODS = '''
    def aux_hidden_state_slot_keys(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        if getattr(self, "_reentrant_pp2", False):
            s1_slots = set(self._pp2_plan.stages[1].slots) | {
                self.loop_layout.effective_layers
            }
            missing = [t for t in self.aux_hidden_state_layers if t not in s1_slots]
            if missing:
                raise ValueError(
                    f"Re-entrant PP2 cut={self._pp2_cut} requires all aux hidden "
                    f"state taps on Stage 1, got {missing} outside Stage 1."
                )
            return (), ()
        return super().aux_hidden_state_slot_keys()

    def reset_step_cache(self) -> None:
        sc = getattr(self, "_step_cache", None)
        if sc is not None:
            sc._context = None
            sc._values = {}

    def _materialize_stream(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        mlp_reduced: bool,
    ) -> torch.Tensor:
        if residual is None:
            return hidden_states
        if _normed[0] is hidden_states:
            return residual
        if not mlp_reduced:
            hidden_states = tensor_model_parallel_all_reduce(hidden_states)
        return hidden_states + residual

    def _run_reentrant_slots(
        self,
        slots: tuple[int, ...],
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        attn_in: torch.Tensor | None,
        state: _GlmLoopState,
        aux_layers: tuple[int, ...],
        aux_hidden_states: list[torch.Tensor],
        num_tokens: int,
    ) -> tuple[torch.Tensor, torch.Tensor | None, bool]:
        layout = self.loop_layout
        mlp_reduced = False
        _normed[0] = None
        for slot in slots:
            if slot in layout.region_boundaries:
                hidden_states, residual, attn_in = self._enter_region(
                    slot, hidden_states, residual, state, mlp_reduced
                )
            layer = self.layers[slot]
            if slot in aux_layers:
                if (
                    not mlp_reduced
                    and residual is not None
                    and attn_in is None
                    and active() is None
                    and isinstance(hidden_states, torch.Tensor)
                ):
                    from vllm.models.common.ops.fused_allreduce_rms_norm import (
                        fused_allreduce_rms_norm as _moet_fused_ar_norm,
                    )

                    attn_in, _moet_stream = _moet_fused_ar_norm(
                        hidden_states, residual, layer.input_layernorm
                    )
                    aux_hidden_states.append(_moet_stream.clone())
                    hidden_states = _moet_stream
                    residual = None
                else:
                    aux_hidden_states.append(
                        self._tap(hidden_states, residual, mlp_reduced, False, num_tokens)
                    )
            hidden_states, residual = layer(positions, hidden_states, residual, attn_in)
            mlp_reduced = getattr(layer, "mlp_output_reduced", False)
            attn_in = None
        return hidden_states, residual, mlp_reduced

    def forward_phase_a(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: Any = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Re-entrant PP2 Phase A:
          Stage 0 -> Phase 0 (slots 0..cut-1) returning (h, cycle0_input, beta0)
          Stage 1 -> Phase 1 (slots cut..53 + commit C0 + gate C1) returning (h, beta1)
        """
        assert getattr(self, "_reentrant_pp2", False)
        if not getattr(self, "_next_norms_bound", False):
            self._bind_next_norms()
        if self.decode_boundaries is not None:
            self.decode_boundaries.build()
        num_tokens = int(positions.shape[-1])
        layout = self.loop_layout
        attn_in: torch.Tensor | None = None
        residual: torch.Tensor | None = None
        state = _GlmLoopState()

        if self.pp_first:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            elif self.replicated_embed:
                assert input_ids is not None
                first_layer = cast(DeepseekV32DecoderLayer, self.layers[0])
                hidden_states, attn_in = fused_embed_norm(
                    input_ids,
                    cast(torch.Tensor, self.embed_tokens.weight),
                    chain_weight=cast(torch.Tensor, first_layer.input_layernorm.weight),
                    eps=self.config.rms_norm_eps,
                )
            else:
                assert input_ids is not None
                hidden_states = self.embed_input_ids(input_ids)
            hidden_states, residual, mlp_reduced = self._run_reentrant_slots(
                self._pp2_phase_a_slots,
                positions,
                hidden_states,
                residual,
                attn_in,
                state,
                (),
                [],
                num_tokens,
            )
            h_out = self._materialize_stream(hidden_states, residual, mlp_reduced)
            assert state.cycle_input is not None and state.beta is not None
            return (
                h_out,
                state.cycle_input,
                state.beta.to(dtype=h_out.dtype),
            )

        assert intermediate_tensors is not None
        # Clone incoming static P2P buffer because first layer mutates residual in place.
        hidden_states = intermediate_tensors["hidden_states"].clone()
        state.cycle_input = intermediate_tensors["cycle0_input"]
        state.beta = intermediate_tensors["beta0"]
        hidden_states, residual, mlp_reduced = self._run_reentrant_slots(
            self._pp2_phase_a_slots,
            positions,
            hidden_states,
            residual,
            attn_in,
            state,
            (),
            [],
            num_tokens,
        )
        # Commit Cycle 0 and compute Cycle 1 gate locally on Stage 1 (boundary = slot 54).
        self._enter_region(
            layout.first_loop_end, hidden_states, residual, state, mlp_reduced
        )
        assert state.cycle_input is not None and state.beta is not None
        return (
            state.cycle_input,
            state.beta.to(dtype=state.cycle_input.dtype),
        )

    def forward_phase_b(
        self,
        positions: torch.Tensor,
        intermediate_tensors: Any,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """Re-entrant PP2 Phase B:
          Stage 0 -> Phase 2 (slots 54..c1_cut-1) returning h
          Stage 1 -> Phase 3 (slots c1_cut..105 + commit C1 + final norm + aux taps)
        """
        assert getattr(self, "_reentrant_pp2", False)
        if not getattr(self, "_next_norms_bound", False):
            self._bind_next_norms()
        if self.decode_boundaries is not None:
            self.decode_boundaries.build()
        num_tokens = int(positions.shape[-1])
        layout = self.loop_layout
        # Clone incoming static P2P buffer because first layer mutates residual in place.
        hidden_states = intermediate_tensors["hidden_states"].clone()
        residual: torch.Tensor | None = None
        state = _GlmLoopState()

        if self.pp_first:
            hidden_states, residual, mlp_reduced = self._run_reentrant_slots(
                self._pp2_phase_b_slots,
                positions,
                hidden_states,
                residual,
                None,
                state,
                (),
                [],
                num_tokens,
            )
            return self._materialize_stream(hidden_states, residual, mlp_reduced)

        state.cycle_input = intermediate_tensors["cycle1_input"]
        state.beta = intermediate_tensors["beta1"]
        aux_layers = self.aux_hidden_state_layers
        aux_hidden_states: list[torch.Tensor] = []
        hidden_states, residual, mlp_reduced = self._run_reentrant_slots(
            self._pp2_phase_b_slots,
            positions,
            hidden_states,
            residual,
            None,
            state,
            aux_layers,
            aux_hidden_states,
            num_tokens,
        )
        if layout.coda_layers == 0:
            hidden_states, residual, _ = self._enter_region(
                layout.first_coda_slot, hidden_states, residual, state, mlp_reduced
            )
        if (
            self.end_layer in aux_layers
            and not mlp_reduced
            and residual is not None
            and active() is None
            and isinstance(hidden_states, torch.Tensor)
        ):
            from vllm.models.common.ops.fused_allreduce_rms_norm import (
                fused_allreduce_rms_norm as _moet_fused_ar_norm,
            )

            out, _moet_stream = _moet_fused_ar_norm(
                hidden_states, residual, self.norm
            )
            aux_hidden_states.append(_moet_stream)
        else:
            if self.end_layer in aux_layers:
                aux_hidden_states.append(
                    self._tap(hidden_states, residual, mlp_reduced, False, num_tokens)
                )
            if residual is None:
                out = cast(torch.Tensor, self.norm(hidden_states))
            elif mlp_reduced:
                out = cast(torch.Tensor, self.norm(hidden_states, residual)[0])
            else:
                out = final_norm(hidden_states, residual, self.norm)
        if aux_hidden_states:
            return out, aux_hidden_states
        return out
'''


PATCH_GLM_LOOP_MODEL = FilePatch(
    rel_path="models/glm_loop/nvidia/model.py",
    hunks=(
        Hunk(
            name="import_eagle_model_mixin",
            old="from vllm.model_executor.models.interfaces import SupportsMRoPE\n",
            new=(
                f"# {MARKER}\n"
                "from vllm.model_executor.models.interfaces import (\n"
                "    EagleModelMixin,\n"
                "    SupportsMRoPE,\n"
                ")\n"
            ),
        ),
        Hunk(
            name="inherit_eagle_model_mixin_and_build_reentrant_pp2",
            old=(
                "class GlmLoopModel(DeepseekV32Model):\n"
                "    loop_damp_gates: nn.ModuleList\n"
            ),
            new=(
                "class GlmLoopModel(DeepseekV32Model, EagleModelMixin):\n"
                "    supports_aux_hidden_states_over_pp = True\n"
                "    loop_damp_gates: nn.ModuleList\n"
            ),
        ),
        Hunk(
            name="reentrant_pp2_embed_and_noncontiguous_layers",
            old=(
                "        if self.pp_first:\n"
                "            self.embed_tokens = make_input_embedding(\n"
                "                config.vocab_size,\n"
                "                config.hidden_size,\n"
                "                quant_config=vllm_config.quant_config,\n"
                '                prefix=f"{prefix}.embed_tokens",\n'
                '                tie_word_embeddings=getattr(config, "tie_word_embeddings", False),\n'
                "            )\n"
                "        else:\n"
                "            self.embed_tokens = PPMissingLayer()\n"
                "        self.replicated_embed = self.pp_first and has_full_vocab_on_rank(\n"
                "            self.embed_tokens\n"
                "        )\n"
                "\n"
                "        cuts: tuple[PipelineCut, ...] = ()\n"
                "        if pp.world_size > 1:\n"
                "            stage_ranges = [\n"
                "                get_pp_indices(config.num_hidden_layers, rank, pp.world_size)\n"
                "                for rank in range(pp.world_size)\n"
                "            ]\n"
                "            cuts = plan_pipeline_cuts(layout, config.index_topk_pattern, stage_ranges)\n"
                "        incoming = cuts[pp.rank_in_group - 1] if not self.pp_first else None\n"
                "        outgoing = cuts[pp.rank_in_group] if not self.pp_last else None\n"
                "\n"
                "        slot_builder = _GlmLoopSlotBuilder(\n"
                "            vllm_config, layout, self.topk_indices_buffer, index_group_builder\n"
                "        )\n"
                "        self.start_layer, self.end_layer, self.layers = make_layers(\n"
                '            config.num_hidden_layers, slot_builder.build, prefix=f"{prefix}.layers"\n'
                "        )\n"
            ),
            new=(
                "        from tools.glm54_sm120.reentrant_pp2 import (\n"
                "            plan_reentrant_pp2 as _moet_plan_pp2,\n"
                "            verify_reentrant_pp2 as _moet_verify_pp2,\n"
                "        )\n"
                "        from tools.glm54_sm120.reentrant_pp2_runtime import (\n"
                "            get_reentrant_pp2_cut as _moet_pp2_cut,\n"
                "            is_reentrant_pp2_enabled as _moet_pp2_enabled,\n"
                "        )\n"
                "\n"
                "        self._reentrant_pp2 = _moet_pp2_enabled() and pp.world_size > 1\n"
                "        self._pp2_cut = 0\n"
                "        self._pp2_plan = None\n"
                "        self._pp2_phase_a_slots: tuple[int, ...] = ()\n"
                "        self._pp2_phase_b_slots: tuple[int, ...] = ()\n"
                "\n"
                "        _need_embed = self.pp_first or (\n"
                "            self._reentrant_pp2\n"
                "            and self.pp_last\n"
                "            and vllm_config.speculative_config is not None\n"
                "        )\n"
                "        if _need_embed:\n"
                "            self.embed_tokens = make_input_embedding(\n"
                "                config.vocab_size,\n"
                "                config.hidden_size,\n"
                "                quant_config=vllm_config.quant_config,\n"
                '                prefix=f"{prefix}.embed_tokens",\n'
                '                tie_word_embeddings=getattr(config, "tie_word_embeddings", False),\n'
                "            )\n"
                "        else:\n"
                "            self.embed_tokens = PPMissingLayer()\n"
                "        self.replicated_embed = self.pp_first and has_full_vocab_on_rank(\n"
                "            self.embed_tokens\n"
                "        )\n"
                "\n"
                "        slot_builder = _GlmLoopSlotBuilder(\n"
                "            vllm_config, layout, self.topk_indices_buffer, index_group_builder\n"
                "        )\n"
                "        cuts: tuple[PipelineCut, ...] = ()\n"
                "        if self._reentrant_pp2:\n"
                "            if pp.world_size != 2:\n"
                "                raise ValueError(\n"
                '                    f"VLLM_MOET_GLM54_REENTRANT_PP2=1 requires pipeline_parallel_size=2, "\n'
                '                    f"got {pp.world_size}"\n'
                "                )\n"
                "            if layout.cycles != 2:\n"
                "                raise ValueError(\n"
                '                    f"Re-entrant Loop-PP2 requires loop_cycles=2, got {layout.cycles}"\n'
                "                )\n"
                "            self._pp2_cut = _moet_pp2_cut()\n"
                "            _phys_idx_types = tuple(\n"
                '                "full" if k == "F" else "shared"\n'
                "                for k in (\n"
                "                    config.index_topk_pattern[: layout.first_loop_end]\n"
                "                    + config.index_topk_pattern[layout.first_coda_slot :]\n"
                "                )\n"
                "            )\n"
                "            self._pp2_plan = _moet_plan_pp2(\n"
                "                cut=self._pp2_cut, indexer_types=_phys_idx_types\n"
                "            )\n"
                "            _proof = _moet_verify_pp2(self._pp2_plan)\n"
                "            if not _proof.valid:\n"
                "                raise ValueError(\n"
                '                    f"Re-entrant PP2 proof failed for cut={self._pp2_cut}: {_proof}"\n'
                "                )\n"
                "            if self.pp_first:\n"
                "                self._pp2_phase_a_slots = self._pp2_plan.phases[0].slots\n"
                "                self._pp2_phase_b_slots = self._pp2_plan.phases[2].slots\n"
                "                self.start_layer = self._pp2_phase_a_slots[0]\n"
                "                self.end_layer = self._pp2_phase_b_slots[-1] + 1\n"
                "            else:\n"
                "                self._pp2_phase_a_slots = self._pp2_plan.phases[1].slots\n"
                "                self._pp2_phase_b_slots = self._pp2_plan.phases[3].slots\n"
                "                self.start_layer = self._pp2_phase_a_slots[0]\n"
                "                self.end_layer = layout.effective_layers\n"
                "            incoming = None\n"
                "            outgoing = None\n"
                "            _owned = set(self._pp2_phase_a_slots) | set(self._pp2_phase_b_slots)\n"
                "            from vllm.model_executor.offloader import (\n"
                "                get_offloader as _moet_get_offloader,\n"
                "            )\n"
                "\n"
                "            _built_map = {\n"
                "                slot: mod\n"
                "                for slot, mod in zip(\n"
                "                    sorted(_owned),\n"
                "                    _moet_get_offloader().wrap_modules(\n"
                '                        slot_builder.build(prefix=f"{prefix}.layers.{slot}")\n'
                "                        for slot in sorted(_owned)\n"
                "                    ),\n"
                "                )\n"
                "            }\n"
                "            self.layers = nn.ModuleList(\n"
                "                [\n"
                "                    _built_map[slot] if slot in _built_map else PPMissingLayer()\n"
                "                    for slot in range(config.num_hidden_layers)\n"
                "                ]\n"
                "            )\n"
                "            assert not slot_builder.remote_sources, (\n"
                '                f"Re-entrant PP2 must have 0 duplicated remote layers, got {slot_builder.remote_sources}"\n'
                "            )\n"
                "            assert not slot_builder.received_topk, (\n"
                '                f"Re-entrant PP2 must have 0 cross-stage Top-K relays, got {list(slot_builder.received_topk)}"\n'
                "            )\n"
                "        else:\n"
                "            if pp.world_size > 1:\n"
                "                stage_ranges = [\n"
                "                    get_pp_indices(config.num_hidden_layers, rank, pp.world_size)\n"
                "                    for rank in range(pp.world_size)\n"
                "                ]\n"
                "                cuts = plan_pipeline_cuts(\n"
                "                    layout, config.index_topk_pattern, stage_ranges\n"
                "                )\n"
                "            incoming = cuts[pp.rank_in_group - 1] if not self.pp_first else None\n"
                "            outgoing = cuts[pp.rank_in_group] if not self.pp_last else None\n"
                "            self.start_layer, self.end_layer, self.layers = make_layers(\n"
                '                config.num_hidden_layers, slot_builder.build, prefix=f"{prefix}.layers"\n'
                "            )\n"
            ),
        ),
        Hunk(
            name="store_step_cache_reference",
            old="        step_cache = GlmLoopStepCache(_padded_query_buffer(vllm_config, config))\n",
            new=(
                "        step_cache = GlmLoopStepCache(_padded_query_buffer(vllm_config, config))\n"
                "        self._step_cache = step_cache\n"
            ),
        ),
        Hunk(
            name="phase_local_bind_next_norms_and_reentrant_methods",
            old=(
                "        layout = self.loop_layout\n"
                "        aux = set(self.aux_hidden_state_layers)\n"
                "        for slot in range(self.start_layer, self.end_layer - 1):\n"
                "            layer, nxt = self.layers[slot], self.layers[slot + 1]\n"
                "            if slot + 1 not in layout.region_boundaries:\n"
                "                layer._glm_loop_next_norm = (\n"
                "                    None if slot + 1 in aux else nxt.input_layernorm\n"
                "                )\n"
                '                nxt._prev_mlp_reduced = getattr(layer, "mlp_output_reduced", False)\n'
                "            else:\n"
                "                # Only the specialized decode's fused region entry.\n"
                "                layer._glm_loop_region_norm = nxt.input_layernorm\n"
                "        if layout.coda_layers and self.pp_last:\n"
                "            # Aux id `effective_layers` is the final norm's input.\n"
                "            self.layers[layout.effective_layers - 1]._glm_loop_region_norm = (\n"
                "                None if layout.effective_layers in aux else self.norm\n"
                "            )\n"
                "        self._next_norms_bound = True\n"
            ),
            new=(
                "        layout = self.loop_layout\n"
                "        aux = set(self.aux_hidden_state_layers)\n"
                "        if getattr(self, \"_reentrant_pp2\", False):\n"
                "            _phase_slot_lists = (\n"
                "                self._pp2_phase_a_slots,\n"
                "                self._pp2_phase_b_slots,\n"
                "            )\n"
                "        else:\n"
                "            _phase_slot_lists = (tuple(range(self.start_layer, self.end_layer)),)\n"
                "        for _phase_slots in _phase_slot_lists:\n"
                "            for slot, nxt_slot in zip(_phase_slots, _phase_slots[1:]):\n"
                "                layer, nxt = self.layers[slot], self.layers[nxt_slot]\n"
                "                if nxt_slot not in layout.region_boundaries:\n"
                "                    layer._glm_loop_next_norm = (\n"
                "                        None if nxt_slot in aux else nxt.input_layernorm\n"
                "                    )\n"
                '                    nxt._prev_mlp_reduced = getattr(layer, "mlp_output_reduced", False)\n'
                "                else:\n"
                "                    # Only the specialized decode's fused region entry.\n"
                "                    layer._glm_loop_region_norm = nxt.input_layernorm\n"
                "        if layout.coda_layers and self.pp_last:\n"
                "            # Aux id `effective_layers` is the final norm's input.\n"
                "            self.layers[layout.effective_layers - 1]._glm_loop_region_norm = (\n"
                "                None if layout.effective_layers in aux else self.norm\n"
                "            )\n"
                "        self._next_norms_bound = True\n"
                + _GLM_LOOP_MODEL_METHODS
            ),
        ),
        Hunk(
            name="guard_pp_missing_layer_in_enter_region",
            old="        norm = self.layers[slot].input_layernorm if slot < len(self.layers) else None\n",
            new=(
                "        _next_layer = self.layers[slot] if slot < len(self.layers) else None\n"
                "        norm = (\n"
                "            None\n"
                "            if _next_layer is None or isinstance(_next_layer, PPMissingLayer)\n"
                "            else _next_layer.input_layernorm\n"
                "        )\n"
            ),
        ),
        Hunk(
            name="wire_eagle_mixin_set_aux_hidden_state_layers",
            old=(
                "        super().set_aux_hidden_state_layers(layers)\n"
                "        # The MoEs before the taps finalize their outputs (`_bind_next_norms`).\n"
                "        cast(GlmLoopModel, self.model)._next_norms_bound = False\n"
            ),
            new=(
                "        cast(GlmLoopModel, self.model)._set_aux_hidden_state_layers(layers)\n"
                "        # The MoEs before the taps finalize their outputs (`_bind_next_norms`).\n"
                "        cast(GlmLoopModel, self.model)._next_norms_bound = False\n"
            ),
        ),
    ),
)


PATCH_MODEL_RUNNER = FilePatch(
    rel_path="v1/worker/gpu/model_runner.py",
    hunks=(
        Hunk(
            name="init_reentrant_pp2_attr",
            old=(
                "        # Persistent buffer for intermediate tensors (non-first PP ranks).\n"
                "        self.intermediate_tensors: IntermediateTensors | None = None\n"
            ),
            new=(
                f"        # {MARKER}\n"
                "        self.reentrant_pp2: Any = None\n"
                "        # Persistent buffer for intermediate tensors (non-first PP ranks).\n"
                "        self.intermediate_tensors: IntermediateTensors | None = None\n"
            ),
        ),
        Hunk(
            name="setup_reentrant_pp2_in_load_model",
            old=(
                "        if not self.is_first_pp_rank:\n"
                "            # For non-first PP ranks, create intermediate tensors sized\n"
                "            # for the max capture size so they can be sliced per batch.\n"
                "            # Save as persistent member so runtime can copy received data\n"
                "            # into the same addresses that the CUDA graphs captured.\n"
                "            self.intermediate_tensors = self.model.make_empty_intermediate_tensors(\n"
                "                batch_size=self.max_num_tokens,\n"
                "                dtype=self.model_config.dtype,\n"
                "                device=self.device,\n"
                "            )\n"
                "            assert self.pp_handler is not None\n"
                "            self.pp_handler.add_positions_buffer(\n"
                "                self.intermediate_tensors,\n"
                "                self.max_num_tokens,\n"
                "                self.model_config.mrope_num_dims,\n"
                "            )\n"
            ),
            new=(
                "        from tools.glm54_sm120.reentrant_pp2_runtime import (\n"
                "            ReentrantPP2Runner as _MoetReentrantPP2Runner,\n"
                "            get_reentrant_pp2_decoder as _moet_get_pp2_decoder,\n"
                "        )\n"
                "\n"
                "        _moet_pp2_dec = _moet_get_pp2_decoder(self.model)\n"
                "        if _moet_pp2_dec is not None:\n"
                "            self.reentrant_pp2 = _MoetReentrantPP2Runner(\n"
                "                decoder=_moet_pp2_dec,\n"
                "                vllm_config=self.vllm_config,\n"
                "                max_num_tokens=self.max_num_tokens,\n"
                "                dtype=self.model_config.dtype,\n"
                "                device=self.device,\n"
                "                relay_positions=(\n"
                "                    self.pp_handler.relay_positions\n"
                "                    if self.pp_handler is not None\n"
                "                    else False\n"
                "                ),\n"
                "                mrope_num_dims=self.model_config.mrope_num_dims,\n"
                "            )\n"
                "        elif not self.is_first_pp_rank:\n"
                "            # For non-first PP ranks, create intermediate tensors sized\n"
                "            # for the max capture size so they can be sliced per batch.\n"
                "            # Save as persistent member so runtime can copy received data\n"
                "            # into the same addresses that the CUDA graphs captured.\n"
                "            self.intermediate_tensors = self.model.make_empty_intermediate_tensors(\n"
                "                batch_size=self.max_num_tokens,\n"
                "                dtype=self.model_config.dtype,\n"
                "                device=self.device,\n"
                "            )\n"
                "            assert self.pp_handler is not None\n"
                "            self.pp_handler.add_positions_buffer(\n"
                "                self.intermediate_tensors,\n"
                "                self.max_num_tokens,\n"
                "                self.model_config.mrope_num_dims,\n"
                "            )\n"
            ),
        ),
        Hunk(
            name="attach_reentrant_pp2_to_cudagraph_manager",
            old=(
                "        self.cudagraph_manager = ModelCudaGraphManager(\n"
                "            self.vllm_config,\n"
                "            self.device,\n"
                "            cudagraph_mode,\n"
                "            decode_query_lens=self.vllm_config.get_decode_cudagraph_query_lens(\n"
                "                self.decode_query_len\n"
                "            ),\n"
                "            lora_capture_cases=self.lora_capture_cases,\n"
                "            varlen_decode=self.adaptive_verification is not None,\n"
                "            ubatch_runner=self.ubatch_runner,\n"
                "        )\n"
            ),
            new=(
                "        self.cudagraph_manager = ModelCudaGraphManager(\n"
                "            self.vllm_config,\n"
                "            self.device,\n"
                "            cudagraph_mode,\n"
                "            decode_query_lens=self.vllm_config.get_decode_cudagraph_query_lens(\n"
                "                self.decode_query_len\n"
                "            ),\n"
                "            lora_capture_cases=self.lora_capture_cases,\n"
                "            varlen_decode=self.adaptive_verification is not None,\n"
                "            ubatch_runner=self.ubatch_runner,\n"
                "        )\n"
                "        self.cudagraph_manager.reentrant_pp2 = self.reentrant_pp2\n"
            ),
        ),
        Hunk(
            name="skip_stock_intermediate_tensors_in_dummy_run",
            old=(
                "        intermediate_tensors = None\n"
                "        if not self.is_first_pp_rank:\n"
                "            assert self.intermediate_tensors is not None\n"
                "            intermediate_tensors = self.intermediate_tensors[:num_tokens]\n"
            ),
            new=(
                "        intermediate_tensors = None\n"
                "        if not self.is_first_pp_rank and self.reentrant_pp2 is None:\n"
                "            assert self.intermediate_tensors is not None\n"
                "            intermediate_tensors = self.intermediate_tensors[:num_tokens]\n"
            ),
        ),
        Hunk(
            name="dispatch_reentrant_pp2_in_execute_model",
            old=(
                "        if not self.is_first_pp_rank:\n"
                "            # Update for non-first PP ranks.\n"
                "            if not requires_raw_input_tokens(self.model):\n"
                '                model_inputs["input_ids"] = None\n'
                '            model_inputs["inputs_embeds"] = None\n'
                "\n"
                "            # Prepare the intermediate tensors. CUDA graph padding can differ\n"
                "            # between pipeline stages, so copy only the unpadded tokens.\n"
                "            assert intermediate_tensors is not None\n"
                "            assert self.intermediate_tensors is not None\n"
                "            if not dummy_run:\n"
                "                num_tokens = input_batch.num_tokens\n"
                "                received = intermediate_tensors.tensors\n"
                "                for k, v in self.intermediate_tensors.tensors.items():\n"
                "                    # Some PP transports receive into the persistent tensors.\n"
                "                    if received[k].data_ptr() != v.data_ptr():\n"
                "                        v[:num_tokens].copy_(received[k][:num_tokens])\n"
                "                assert self.pp_handler is not None\n"
                "                self.pp_handler.receive_positions(\n"
                '                    intermediate_tensors, model_inputs["positions"], num_tokens\n'
                "                )\n"
                "            n = input_batch.num_tokens_after_padding\n"
                '            model_inputs["intermediate_tensors"] = self.intermediate_tensors[:n]\n'
                "            del intermediate_tensors\n"
                "\n"
                "        # Update the EPLB meta.\n"
                "        ubatch_slices = ubatch_state.slices if ubatch_state is not None else None\n"
                "        self.eplb.prepare_forward(\n"
                "            self.model_config, input_batch.num_tokens, ubatch_slices\n"
                "        )\n"
                "\n"
                "        self.step_timing.record_batch(\n"
                "            input_batch, batch_desc.cg_mode == CUDAGraphMode.FULL\n"
                "        )\n"
                "        self.step_timing.forward_start()\n"
                "\n"
                "        # Run model.\n"
                "        if batch_desc.cg_mode == CUDAGraphMode.FULL:\n"
                "            # Use explicit cudagraph replay for FULL mode.\n"
                "            # NOTE(woosuk): Here, we don't need to pass the input tensors,\n"
                "            # because they are already copied to the CUDA graph input buffers.\n"
                "            assert self.cudagraph_manager is not None\n"
                "            self.kv_connector.pre_forward(\n"
                "                scheduler_output, input_batch, attn_metadata=attn_metadata\n"
                "            )\n"
                "            model_output = self.cudagraph_manager.run_fullgraph(batch_desc)\n"
                "        else:\n"
                "            # For piecewise and eager mode, just call model().\n"
                "            batch_descriptor = BatchDescriptor(\n"
                "                num_tokens=input_batch.num_tokens_after_padding,\n"
                "                num_active_loras=batch_desc.num_active_loras,\n"
                "            )\n"
                "\n"
                "            with set_forward_context(\n"
                "                attn_metadata,\n"
                "                self.vllm_config,\n"
                "                num_tokens=input_batch.num_tokens_after_padding,\n"
                "                cudagraph_runtime_mode=batch_desc.cg_mode,\n"
                "                num_tokens_across_dp=dp_sync_state\n"
                "                and dp_sync_state.num_tokens_across_dp,\n"
                "                batch_descriptor=batch_descriptor,\n"
                "                ubatch_slices=ubatch_slices,\n"
                "                slot_mapping=slot_mappings_by_layer,\n"
                "                skip_compiled=skip_compiled,\n"
                "                is_padding=input_batch.is_padding,\n"
                "            ):\n"
                "                self.kv_connector.pre_forward(\n"
                "                    scheduler_output, input_batch, attn_metadata=attn_metadata\n"
                "                )\n"
                "                if self.generic_kvp is not None:\n"
                "                    self.generic_kvp.prepare(\n"
                "                        batch_req_state, self.req_states.num_computed_tokens_np\n"
                "                    )\n"
                "                if ubatch_state is not None:\n"
                "                    assert self.ubatch_runner is not None\n"
                "                    model_output = self.ubatch_runner.run(\n"
                "                        self.model, model_inputs, ubatch_state\n"
                "                    )\n"
                "                elif batch_desc.cg_mode == CUDAGraphMode.PIECEWISE:\n"
                "                    # Run the PIECEWISE graph (compiled PW cudagraph or breakable\n"
                "                    # cudagraph, chosen inside run_pw_graph). cg_mode is only\n"
                "                    # PIECEWISE after the cudagraph manager exists.\n"
                "                    assert self.cudagraph_manager is not None\n"
                "                    model_output = self.cudagraph_manager.run_pw_graph(\n"
                "                        self.model, model_inputs\n"
                "                    )\n"
                "                else:\n"
                "                    # Eager (NONE): call the raw model directly.\n"
                "                    model_output = self.model(**model_inputs)\n"
                "\n"
                "        self.kv_connector.finish_forward()\n"
                "\n"
                "        if self.is_last_pp_rank:\n"
                "            if self.use_aux_hidden_state_outputs:\n"
                "                if self.pp_handler is not None:\n"
                "                    model_output = self.pp_handler.add_upstream_aux_hidden_states(\n"
                '                        model_inputs["intermediate_tensors"], model_output\n'
                "                    )\n"
                "                assert isinstance(model_output, tuple)\n"
                "                hidden_states, aux_hidden_states = model_output\n"
                "            else:\n"
                "                assert isinstance(model_output, torch.Tensor)\n"
                "                hidden_states = model_output\n"
                "                aux_hidden_states = None\n"
                "            output_intermediate_tensors = None\n"
                "        else:\n"
                "            assert isinstance(model_output, IntermediateTensors)\n"
                "            hidden_states = None\n"
                "            aux_hidden_states = None\n"
                "            output_intermediate_tensors = model_output\n"
                "\n"
                "        finished_req_ids = scheduler_output.finished_req_ids\n"
                "        # Propose no drafts (K=0) when no DP rank's scheduled requests can use them.\n"
                "        skip_drafts = (\n"
                "            dp_sync_state.skip_drafts\n"
                "            if dp_sync_state is not None\n"
                "            else scheduler_output.skip_drafts\n"
                "        )\n"
                "        self.execute_model_state = ExecuteModelState(\n"
                "            input_batch=input_batch,\n"
                "            attn_metadata=attn_metadata,\n"
                "            slot_mappings_by_layer=slot_mappings_by_layer,\n"
                "            hidden_states=hidden_states,\n"
                "            aux_hidden_states=aux_hidden_states,\n"
                "            dp_sync_state=dp_sync_state,\n"
                "            finished_req_ids=finished_req_ids,\n"
                "            ec_connector_output=ec_connector_output,\n"
                "            cudagraph_stats=cudagraph_stats,\n"
                "            num_spec_tokens_to_schedule=(\n"
                "                0 if skip_drafts else scheduler_output.num_spec_tokens_to_schedule\n"
                "            ),\n"
                "        )\n"
                "\n"
                "        if not self.is_last_pp_rank:\n"
            ),
            new=(
                "        if not self.is_first_pp_rank:\n"
                "            # Update for non-first PP ranks.\n"
                "            if not requires_raw_input_tokens(self.model):\n"
                '                model_inputs["input_ids"] = None\n'
                '            model_inputs["inputs_embeds"] = None\n'
                "\n"
                "            if self.reentrant_pp2 is None:\n"
                "                # Prepare the intermediate tensors. CUDA graph padding can differ\n"
                "                # between pipeline stages, so copy only the unpadded tokens.\n"
                "                assert intermediate_tensors is not None\n"
                "                assert self.intermediate_tensors is not None\n"
                "                if not dummy_run:\n"
                "                    num_tokens = input_batch.num_tokens\n"
                "                    received = intermediate_tensors.tensors\n"
                "                    for k, v in self.intermediate_tensors.tensors.items():\n"
                "                        # Some PP transports receive into the persistent tensors.\n"
                "                        if received[k].data_ptr() != v.data_ptr():\n"
                "                            v[:num_tokens].copy_(received[k][:num_tokens])\n"
                "                    assert self.pp_handler is not None\n"
                "                    self.pp_handler.receive_positions(\n"
                '                        intermediate_tensors, model_inputs["positions"], num_tokens\n'
                "                    )\n"
                "                n = input_batch.num_tokens_after_padding\n"
                '                model_inputs["intermediate_tensors"] = self.intermediate_tensors[:n]\n'
                "                del intermediate_tensors\n"
                "\n"
                "        # Update the EPLB meta.\n"
                "        ubatch_slices = ubatch_state.slices if ubatch_state is not None else None\n"
                "        self.eplb.prepare_forward(\n"
                "            self.model_config, input_batch.num_tokens, ubatch_slices\n"
                "        )\n"
                "\n"
                "        self.step_timing.record_batch(\n"
                "            input_batch, batch_desc.cg_mode == CUDAGraphMode.FULL\n"
                "        )\n"
                "        self.step_timing.forward_start()\n"
                "\n"
                "        # Run model.\n"
                "        if self.reentrant_pp2 is not None:\n"
                "            model_output = self.reentrant_pp2.execute(\n"
                "                cg_mgr=self.cudagraph_manager,\n"
                "                batch_desc=batch_desc,\n"
                "                model_inputs=model_inputs,\n"
                "                input_batch=input_batch,\n"
                "                scheduler_output=scheduler_output,\n"
                "                attn_metadata=attn_metadata,\n"
                "                slot_mappings_by_layer=slot_mappings_by_layer,\n"
                "                dp_sync_state=dp_sync_state,\n"
                "                ubatch_slices=ubatch_slices,\n"
                "                skip_compiled=skip_compiled,\n"
                "                kv_connector=self.kv_connector,\n"
                "                generic_kvp=self.generic_kvp,\n"
                "                batch_req_state=batch_req_state,\n"
                "                req_states=self.req_states,\n"
                "                dummy_run=dummy_run,\n"
                "            )\n"
                "        elif batch_desc.cg_mode == CUDAGraphMode.FULL:\n"
                "            # Use explicit cudagraph replay for FULL mode.\n"
                "            # NOTE(woosuk): Here, we don't need to pass the input tensors,\n"
                "            # because they are already copied to the CUDA graph input buffers.\n"
                "            assert self.cudagraph_manager is not None\n"
                "            self.kv_connector.pre_forward(\n"
                "                scheduler_output, input_batch, attn_metadata=attn_metadata\n"
                "            )\n"
                "            model_output = self.cudagraph_manager.run_fullgraph(batch_desc)\n"
                "        else:\n"
                "            # For piecewise and eager mode, just call model().\n"
                "            batch_descriptor = BatchDescriptor(\n"
                "                num_tokens=input_batch.num_tokens_after_padding,\n"
                "                num_active_loras=batch_desc.num_active_loras,\n"
                "            )\n"
                "\n"
                "            with set_forward_context(\n"
                "                attn_metadata,\n"
                "                self.vllm_config,\n"
                "                num_tokens=input_batch.num_tokens_after_padding,\n"
                "                cudagraph_runtime_mode=batch_desc.cg_mode,\n"
                "                num_tokens_across_dp=dp_sync_state\n"
                "                and dp_sync_state.num_tokens_across_dp,\n"
                "                batch_descriptor=batch_descriptor,\n"
                "                ubatch_slices=ubatch_slices,\n"
                "                slot_mapping=slot_mappings_by_layer,\n"
                "                skip_compiled=skip_compiled,\n"
                "                is_padding=input_batch.is_padding,\n"
                "            ):\n"
                "                self.kv_connector.pre_forward(\n"
                "                    scheduler_output, input_batch, attn_metadata=attn_metadata\n"
                "                )\n"
                "                if self.generic_kvp is not None:\n"
                "                    self.generic_kvp.prepare(\n"
                "                        batch_req_state, self.req_states.num_computed_tokens_np\n"
                "                    )\n"
                "                if ubatch_state is not None:\n"
                "                    assert self.ubatch_runner is not None\n"
                "                    model_output = self.ubatch_runner.run(\n"
                "                        self.model, model_inputs, ubatch_state\n"
                "                    )\n"
                "                elif batch_desc.cg_mode == CUDAGraphMode.PIECEWISE:\n"
                "                    # Run the PIECEWISE graph (compiled PW cudagraph or breakable\n"
                "                    # cudagraph, chosen inside run_pw_graph). cg_mode is only\n"
                "                    # PIECEWISE after the cudagraph manager exists.\n"
                "                    assert self.cudagraph_manager is not None\n"
                "                    model_output = self.cudagraph_manager.run_pw_graph(\n"
                "                        self.model, model_inputs\n"
                "                    )\n"
                "                else:\n"
                "                    # Eager (NONE): call the raw model directly.\n"
                "                    model_output = self.model(**model_inputs)\n"
                "\n"
                "        self.kv_connector.finish_forward()\n"
                "\n"
                "        if self.is_last_pp_rank:\n"
                "            if self.use_aux_hidden_state_outputs:\n"
                "                if self.pp_handler is not None:\n"
                "                    model_output = self.pp_handler.add_upstream_aux_hidden_states(\n"
                '                        model_inputs["intermediate_tensors"], model_output\n'
                "                    )\n"
                "                assert isinstance(model_output, tuple)\n"
                "                hidden_states, aux_hidden_states = model_output\n"
                "            else:\n"
                "                assert isinstance(model_output, torch.Tensor)\n"
                "                hidden_states = model_output\n"
                "                aux_hidden_states = None\n"
                "            output_intermediate_tensors = None\n"
                "        elif self.reentrant_pp2 is not None:\n"
                "            hidden_states = None\n"
                "            aux_hidden_states = None\n"
                "            output_intermediate_tensors = None\n"
                "        else:\n"
                "            assert isinstance(model_output, IntermediateTensors)\n"
                "            hidden_states = None\n"
                "            aux_hidden_states = None\n"
                "            output_intermediate_tensors = model_output\n"
                "\n"
                "        finished_req_ids = scheduler_output.finished_req_ids\n"
                "        # Propose no drafts (K=0) when no DP rank's scheduled requests can use them.\n"
                "        skip_drafts = (\n"
                "            dp_sync_state.skip_drafts\n"
                "            if dp_sync_state is not None\n"
                "            else scheduler_output.skip_drafts\n"
                "        )\n"
                "        self.execute_model_state = ExecuteModelState(\n"
                "            input_batch=input_batch,\n"
                "            attn_metadata=attn_metadata,\n"
                "            slot_mappings_by_layer=slot_mappings_by_layer,\n"
                "            hidden_states=hidden_states,\n"
                "            aux_hidden_states=aux_hidden_states,\n"
                "            dp_sync_state=dp_sync_state,\n"
                "            finished_req_ids=finished_req_ids,\n"
                "            ec_connector_output=ec_connector_output,\n"
                "            cudagraph_stats=cudagraph_stats,\n"
                "            num_spec_tokens_to_schedule=(\n"
                "                0 if skip_drafts else scheduler_output.num_spec_tokens_to_schedule\n"
                "            ),\n"
                "        )\n"
                "\n"
                "        if not self.is_last_pp_rank and self.reentrant_pp2 is None:\n"
            ),
        ),
    ),
)


PATCH_CUDAGRAPH_UTILS = FilePatch(
    rel_path="v1/worker/gpu/cudagraph_utils.py",
    hunks=(
        Hunk(
            name="release_reentrant_phase_b_graphs",
            old=(
                "        self.graphs.clear()\n"
                "        self._graphs_captured = False\n"
                "        if self.breakable_cg_runner is not None:\n"
                "            BreakableCUDAGraphWrapper.clear_all_graphs()\n"
            ),
            new=(
                f"        # {MARKER}\n"
                "        self.graphs.clear()\n"
                "        if hasattr(self, \"graphs_phase_b\"):\n"
                "            self.graphs_phase_b.clear()\n"
                "        self._graphs_captured = False\n"
                "        if (\n"
                "            self.breakable_cg_runner is not None\n"
                "            or getattr(self, \"breakable_phase_a\", None) is not None\n"
                "            or getattr(self, \"breakable_phase_b\", None) is not None\n"
                "        ):\n"
                "            BreakableCUDAGraphWrapper.clear_all_graphs()\n"
            ),
        ),
        Hunk(
            name="init_reentrant_breakable_runners",
            old=(
                "    def init_breakable_cg_runner(\n"
                "        self, model: nn.Module, key_fn: Callable[..., Hashable] | None = None\n"
                "    ) -> None:\n"
                "        if self.breakable_cg_runner is None:\n"
                "            self.breakable_cg_runner = BreakableCUDAGraphWrapper(\n"
                "                model,\n"
                "                self.vllm_config,\n"
                "                runtime_mode=CUDAGraphMode.PIECEWISE,\n"
                "                key_fn=key_fn,\n"
                "            )\n"
            ),
            new=(
                "    def init_breakable_cg_runner(\n"
                "        self, model: nn.Module, key_fn: Callable[..., Hashable] | None = None\n"
                "    ) -> None:\n"
                "        _reent = getattr(self, \"reentrant_pp2\", None)\n"
                "        if _reent is not None:\n"
                "            _reent.init_breakable_runners(self)\n"
                "            return\n"
                "        if self.breakable_cg_runner is None:\n"
                "            self.breakable_cg_runner = BreakableCUDAGraphWrapper(\n"
                "                model,\n"
                "                self.vllm_config,\n"
                "                runtime_mode=CUDAGraphMode.PIECEWISE,\n"
                "                key_fn=key_fn,\n"
                "            )\n"
            ),
        ),
        Hunk(
            name="add_reentrant_attrs_and_capture_dispatch",
            old=(
                "        # Owner stream of the model's single-stream buffers; graphs are\n"
                "        # captured on it and must be replayed on it.\n"
                "        self.owner_stream: torch.cuda.Stream | None = None\n"
                "\n"
                "    def capture(\n"
                "        self,\n"
                "        model: nn.Module,\n"
                "        model_state: ModelState,\n"
                "        input_buffers: InputBuffers,\n"
                "        intermediate_tensors: IntermediateTensors | None,\n"
                "        block_tables: BlockTables,\n"
                "        attn_groups: list[list[AttentionGroup]],\n"
                "        kv_cache_config: KVCacheConfig,\n"
                '        pcp_manager: "PCPManager | None" = None,\n'
                "        use_aux_hidden_state_outputs: bool = False,\n"
                "        lora_capture_hook: Callable[[int, int, int], None] | None = None,\n"
                '        progress_bar_desc: str = "Capturing CUDA graphs",\n'
                "    ) -> None:\n"
                '        """Capture CUDA graphs for model forward pass."""\n'
            ),
            new=(
                "        # Owner stream of the model's single-stream buffers; graphs are\n"
                "        # captured on it and must be replayed on it.\n"
                "        self.owner_stream: torch.cuda.Stream | None = None\n"
                "        self.reentrant_pp2: Any = None\n"
                "        self.graphs_phase_b: dict[BatchExecutionDescriptor, torch.cuda.CUDAGraph] = {}\n"
                "        self.breakable_phase_a: Any = None\n"
                "        self.breakable_phase_b: Any = None\n"
                "\n"
                "    def capture(\n"
                "        self,\n"
                "        model: nn.Module,\n"
                "        model_state: ModelState,\n"
                "        input_buffers: InputBuffers,\n"
                "        intermediate_tensors: IntermediateTensors | None,\n"
                "        block_tables: BlockTables,\n"
                "        attn_groups: list[list[AttentionGroup]],\n"
                "        kv_cache_config: KVCacheConfig,\n"
                '        pcp_manager: "PCPManager | None" = None,\n'
                "        use_aux_hidden_state_outputs: bool = False,\n"
                "        lora_capture_hook: Callable[[int, int, int], None] | None = None,\n"
                '        progress_bar_desc: str = "Capturing CUDA graphs",\n'
                "    ) -> None:\n"
                '        """Capture CUDA graphs for model forward pass."""\n'
                "        if self.reentrant_pp2 is not None:\n"
                "            self.reentrant_pp2.capture_model_graphs(\n"
                "                self,\n"
                "                model,\n"
                "                model_state,\n"
                "                input_buffers,\n"
                "                block_tables,\n"
                "                attn_groups,\n"
                "                kv_cache_config,\n"
                "                pcp_manager=pcp_manager,\n"
                "                use_aux_hidden_state_outputs=use_aux_hidden_state_outputs,\n"
                "                lora_capture_hook=lora_capture_hook,\n"
                "                progress_bar_desc=progress_bar_desc,\n"
                "            )\n"
                "            return\n"
            ),
        ),
    ),
)


PATCH_GPU_WORKER = FilePatch(
    rel_path="v1/worker/gpu_worker.py",
    hunks=(
        Hunk(
            name="skip_stock_pp_transport_creation_for_reentrant_pp2",
            old=(
                '        if envs.VLLM_PP_TRANSPORT != "nccl" and self._pp_transport is None:\n'
                "            # After init_device, so memory profiling counts its buffers.\n"
                "            from vllm.distributed.pp_transport import create_pp_transport\n"
                "\n"
                "            self._pp_transport = create_pp_transport(self.vllm_config, persistent)\n"
            ),
            new=(
                f"        # {MARKER}\n"
                '        if (\n'
                '            envs.VLLM_PP_TRANSPORT != "nccl"\n'
                "            and self._pp_transport is None\n"
                "            and getattr(self.model_runner, \"reentrant_pp2\", None) is None\n"
                "        ):\n"
                "            # After init_device, so memory profiling counts its buffers.\n"
                "            from vllm.distributed.pp_transport import create_pp_transport\n"
                "\n"
                "            self._pp_transport = create_pp_transport(self.vllm_config, persistent)\n"
            ),
        ),
        Hunk(
            name="skip_stock_pp_recv_for_reentrant_pp2",
            old=(
                "        intermediate_tensors = None\n"
                "        forward_pass = scheduler_output.total_num_scheduled_tokens > 0\n"
                "        if forward_pass and self._pp_transport and not get_pp_group().is_first_rank:\n"
                "            intermediate_tensors = self._pp_transport.recv(get_pp_group())\n"
                "        elif forward_pass and not get_pp_group().is_first_rank:\n"
            ),
            new=(
                "        intermediate_tensors = None\n"
                "        forward_pass = scheduler_output.total_num_scheduled_tokens > 0\n"
                "        _reentrant_pp2 = getattr(self.model_runner, \"reentrant_pp2\", None) is not None\n"
                "        if (\n"
                "            not _reentrant_pp2\n"
                "            and forward_pass\n"
                "            and self._pp_transport\n"
                "            and not get_pp_group().is_first_rank\n"
                "        ):\n"
                "            intermediate_tensors = self._pp_transport.recv(get_pp_group())\n"
                "        elif not _reentrant_pp2 and forward_pass and not get_pp_group().is_first_rank:\n"
            ),
        ),
    ),
)

ALL_PATCHES: tuple[FilePatch, ...] = (
    PATCH_GLM_LOOP_MODEL,
    PATCH_MODEL_RUNNER,
    PATCH_CUDAGRAPH_UTILS,
    PATCH_GPU_WORKER,
)


def discover_vllm_root(explicit: pathlib.Path | None = None) -> pathlib.Path:
    if explicit is not None:
        return explicit.resolve()
    env_root = os.environ.get("VLLM_ROOT") or os.environ.get("TQ_VLLM_ROOT")
    if env_root:
        return pathlib.Path(env_root).resolve()
    import vllm  # type: ignore[import-not-found]

    return pathlib.Path(vllm.__file__).resolve().parent


def apply_patch(root: pathlib.Path, *, apply: bool) -> dict[str, str]:
    results: dict[str, str] = {}
    for fp in ALL_PATCHES:
        path = root / fp.rel_path
        if not path.is_file():
            raise FileNotFoundError(f"Target vLLM file not found: {path}")
        src = path.read_text(encoding="utf-8")
        if MARKER in src:
            compile(ast.parse(src, filename=str(path)), str(path), "exec")
            results[fp.rel_path] = "already-patched"
            continue
        out = src
        for h in fp.hunks:
            cnt = out.count(h.old)
            if cnt != 1:
                raise AssertionError(
                    f"Anchor mismatch in {fp.rel_path} [{h.name}]: count={cnt}"
                )
            out = out.replace(h.old, h.new, 1)
        if MARKER not in out:
            raise AssertionError(f"Marker missing after patching {fp.rel_path}")
        compile(ast.parse(out, filename=str(path)), str(path), "exec")
        if apply:
            path.write_text(out, encoding="utf-8")
            results[fp.rel_path] = "patched"
        else:
            results[fp.rel_path] = "would-patch"
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Anchored, idempotent M9 patcher for GLM-5.4 Re-entrant Loop-PP2 (cut=42)."
    )
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--apply", action="store_true")
    ap.add_argument("--vllm-root", type=pathlib.Path, default=None)
    args = ap.parse_args(argv)

    root = discover_vllm_root(args.vllm_root)
    mode_tag = "apply" if args.apply else "check"
    results = apply_patch(root, apply=args.apply)
    for rel, status in results.items():
        print(f"[{mode_tag}] {rel}: {status}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
