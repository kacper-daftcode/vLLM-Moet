#!/usr/bin/env python3
"""Idempotent vLLM v0.35 patcher for Kimi-K3.1-Pro + DSpark Adaptive Speculation & SM120 Speedups.

Installs `k31_adaptive_dspark.py` and applies 4 opt-in, zero-regression patches (all default OFF
unless their env gates are set to `1`):

  1. Adaptive DSpark (`VLLM_MOET_K31_ADAPTIVE_SPEC=1`) + Suffix-Automaton Overlay
     (`VLLM_MOET_K31_SUFFIX_LOOKUP=1`):
       - `vllm/config/vllm.py`: registers uniform FULL CUDA graphs for `q in [1..decode_query_len]`
         so every `k_step in [min_k, max_k]` (`T_verify in [2..7]`) hits an exact 0-padding
         UNIFORM FULL CUDA graph without hitting SM120 varlen attention blockers.
       - `vllm/v1/worker/gpu/spec_decode/dspark/speculator.py`: enables DSpark's trained
         `confidence_head` (`model.confidence_head.proj`, float32) inside DSpark's FULL CUDA graph.
       - `vllm/v1/worker/gpu/model_runner.py`: wires `K31AdaptiveSpecController` into runner init,
         `add_requests`, `_remove_request`, `gather_batch_req_state`, `execute_model`, and `sample_tokens`.

  2. Fused Triton Markov Sampling with Confidence-Head Support (`VLLM_MOET_K31_FUSED_MARKOV=1`):
       - `vllm/models/kimi_k3/nvidia/dspark_mla.py`: wires `K3DSparkForCausalLM.sample_markov_chain`
         to K3.1's in-tree 2-launch-per-step Triton `FusedMarkov` (`vocab=163840`, `rank=512`, `bf16`)
         with exact `[anchor, draft_0, ..., draft_{k-2}]` Markov embedding reconstruction for
         `confidence_head`.

  3. Upstream Step 52 Port (`VLLM_MOET_FUSED_PREP=1`, `VLLM_MOET_FUSED_REJECT=1`, adapted to vLLM v0.35):
       - `vllm/v1/worker/gpu/input_batch.py` + `model_runner.py`: fuses `prepare_pos_seq_lens` and
         `combine_sampled_and_draft_tokens` into a single Triton launch (`_prepare_pos_and_combine_kernel`).
       - `vllm/v1/worker/gpu/spec_decode/rejection_sampler.py` + `rejection_sampler_utils.py`:
         stages UVA `temperature`/`seeds`/`prefill_len` into device buffers inside
         `_gather_draft_sampled_kernel` and fuses `_insert_resampled_kernel` +
         `get_num_sampled_and_rejected` into `_resample_kernel` (preserving v0.35's
         `draft_logits_row_mapping_ptr`, `SKIP_MASKED_BLOCKS`, and `r9`'s Trellis NaN `_d_ok` guard).

  4. Upstream Step 54 Port (`VLLM_MOET_CANDIDATE_MASK_BOUNDED=1`):
       - `vllm/model_executor/kernels/attention/dsa/candidate_blocks.py`: bounded 32-CTA persistent
         candidate-block masking over `[0, min(end, width))`.

Usage:
  python3 -B patch_adaptive_dspark.py [--vllm-dir /path/to/vllm] [--check]
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNTIME_MOD_SRC = HERE / "k31_adaptive_dspark.py"


def resolve_vllm_dir(cli_dir: str | None) -> Path:
    if cli_dir:
        p = Path(cli_dir)
        if not (p / "config/vllm.py").is_file():
            raise SystemExit(f"Invalid --vllm-dir '{p}': missing config/vllm.py")
        return p
    for cand in (
        Path("/usr/local/lib/python3.14/dist-packages/vllm"),
        Path("/usr/local/lib/python3.12/dist-packages/vllm"),
    ):
        if (cand / "config/vllm.py").is_file():
            return cand
    try:
        import vllm

        return Path(vllm.__file__).resolve().parent
    except Exception as exc:
        raise SystemExit(f"Could not locate vllm package directory: {exc}") from exc


# =============================================================================
# Edit Specifications (all idempotent, verified against live r9 vLLM v0.35)
# =============================================================================

VLLM_CONFIG_EDITS = [
    (
        """        if (
            speculative_config is None
            or not speculative_config.uses_dynamic_speculative_decoding()
            or num_new_sampled_tokens <= 0
        ):
            return {decode_query_len: max_num_seqs}""",
        """        # [vllm-moet] k31 adaptive DSpark: capture uniform FULL CGs for q in [1..decode_query_len]
        import os as _k31_os
        if (
            _k31_os.environ.get("VLLM_MOET_K31_ADAPTIVE_SPEC", "0") == "1"
            and speculative_config is not None
            and num_new_sampled_tokens > 0
            and decode_query_len > 1
        ):
            from k31_adaptive_dspark import get_adaptive_decode_query_lens

            return get_adaptive_decode_query_lens(decode_query_len, max_num_seqs)
        if (
            speculative_config is None
            or not speculative_config.uses_dynamic_speculative_decoding()
            or num_new_sampled_tokens <= 0
        ):
            return {decode_query_len: max_num_seqs}""",
        "vllm_config_adaptive_decode_query_lens",
    ),
]

DSPARK_SPEC_EDITS = [
    (
        """        self.use_confidence_head = (
            self.enable_adaptive_verification
            and model.model.confidence_head is not None
        )""",
        """        # [vllm-moet] k31 adaptive DSpark: enable trained confidence_head inside DSpark CG
        import os as _k31_os
        _k31_adapt = _k31_os.environ.get("VLLM_MOET_K31_ADAPTIVE_SPEC", "0") == "1"
        self.use_confidence_head = (
            (self.enable_adaptive_verification or _k31_adapt)
            and model.model.confidence_head is not None
        )""",
        "dspark_enable_confidence_head",
    ),
]

DSPARK_MLA_EDITS = [
    (
        """    def compute_confidence(
        self, head_hidden: torch.Tensor, markov_embed: torch.Tensor
    ) -> torch.Tensor:
        \"\"\"Per-position acceptance probability for each drafted token.\"\"\"
        assert self.model.confidence_head is not None
        return torch.sigmoid(self.model.confidence_head(head_hidden, markov_embed))""",
        """    def sample_markov_chain(
        self,
        speculator,
        base_logits: torch.Tensor,
        prev: torch.Tensor,
        idx_map: torch.Tensor,
        sample_pos: torch.Tensor,
        out_tokens: torch.Tensor,
        *,
        prev_indices: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        \"\"\"[vllm-moet] k31 fused Triton Markov chain with confidence_head embedding support.\"\"\"
        import os as _k31_os
        if _k31_os.environ.get("VLLM_MOET_K31_FUSED_MARKOV", "0") != "1":
            return None
        from k31_adaptive_dspark import k31_sample_markov_chain_fused

        return k31_sample_markov_chain_fused(
            self,
            speculator,
            base_logits,
            prev,
            idx_map,
            sample_pos,
            out_tokens,
            prev_indices=prev_indices,
        )

    def compute_confidence(
        self, head_hidden: torch.Tensor, markov_embed: torch.Tensor
    ) -> torch.Tensor:
        \"\"\"Per-position acceptance probability for each drafted token.\"\"\"
        assert self.model.confidence_head is not None
        return torch.sigmoid(self.model.confidence_head(head_hidden, markov_embed))""",
        "dspark_mla_fused_markov",
    ),
]

INPUT_BATCH_EDITS = [
    (
        """@triton.jit
def _expand_idx_mapping_kernel(
    idx_mapping_ptr,""",
        """# [vllm-moet] step 52: fused prepare_pos_seq_lens + combine_sampled_and_draft_tokens
@triton.jit
def _prepare_pos_and_combine_kernel(
    pos_ptr,
    seq_lens_ptr,
    idx_mapping_ptr,
    query_start_loc_ptr,
    num_computed_tokens_ptr,
    max_num_reqs,
    input_ids_ptr,
    last_sampled_tokens_ptr,
    prefill_len_ptr,
    draft_tokens_ptr,
    draft_tokens_stride,
    cu_num_logits_ptr,
    logits_indices_ptr,
    POS_BLOCK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NUM_NEW_SAMPLED_TOKENS: tl.constexpr = 1,
):
    batch_idx = tl.program_id(0)
    num_reqs = tl.num_programs(0) - 1
    if batch_idx == num_reqs:
        for i in tl.range(num_reqs, max_num_reqs, POS_BLOCK):
            block = i + tl.arange(0, POS_BLOCK)
            mask = block < max_num_reqs
            tl.store(seq_lens_ptr + block, 0, mask=mask)
        return

    req_state_idx = tl.load(idx_mapping_ptr + batch_idx)
    num_computed_tokens = tl.load(num_computed_tokens_ptr + req_state_idx)
    start = tl.load(query_start_loc_ptr + batch_idx)
    query_end = tl.load(query_start_loc_ptr + batch_idx + 1)
    query_len = query_end - start
    seq_len = num_computed_tokens + query_len
    tl.store(seq_lens_ptr + batch_idx, seq_len)
    for i in tl.range(0, query_len, POS_BLOCK):
        block = i + tl.arange(0, POS_BLOCK)
        mask = block < query_len
        tl.store(pos_ptr + start + block, num_computed_tokens + block, mask=mask)

    cu_num_logits_start = tl.load(cu_num_logits_ptr + batch_idx)
    cu_num_logits_end = tl.load(cu_num_logits_ptr + batch_idx + 1)
    num_logits = cu_num_logits_end - cu_num_logits_start
    num_draft_tokens = num_logits - NUM_NEW_SAMPLED_TOKENS
    block = tl.arange(0, BLOCK_SIZE)
    logits_start = query_end - num_logits
    tl.store(
        logits_indices_ptr + cu_num_logits_start + block,
        logits_start + block,
        mask=block < num_logits,
    )
    prefill_len = tl.load(prefill_len_ptr + req_state_idx)
    if seq_len <= prefill_len:
        return
    first_logit_seq_pos = seq_len - num_logits
    if NUM_NEW_SAMPLED_TOKENS > 0 and first_logit_seq_pos >= prefill_len:
        last_token_id = tl.load(last_sampled_tokens_ptr + req_state_idx)
        tl.store(input_ids_ptr + logits_start, last_token_id)
    if num_draft_tokens > 0:
        mask = block < num_draft_tokens
        draft_tokens = tl.load(
            draft_tokens_ptr + req_state_idx * draft_tokens_stride + block,
            mask=mask,
        )
        tl.store(
            input_ids_ptr + query_end - num_draft_tokens + block,
            draft_tokens,
            mask=mask,
        )


def prepare_pos_seq_lens_and_combine(
    idx_mapping: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_computed_tokens: torch.Tensor,
    pos: torch.Tensor,
    seq_lens: torch.Tensor,
    input_ids: torch.Tensor,
    last_sampled_tokens: torch.Tensor,
    prefill_len: torch.Tensor,
    draft_tokens: torch.Tensor,
    cu_num_logits: torch.Tensor,
    num_logits: int,
    num_new_sampled_tokens: int = 1,
) -> torch.Tensor:
    \"\"\"[vllm-moet] step 52: prepare_pos_seq_lens + combine_sampled_and_draft_tokens in one launch.\"\"\"
    assert num_new_sampled_tokens in (0, 1), num_new_sampled_tokens
    num_reqs = idx_mapping.shape[0]
    num_speculative_steps = draft_tokens.shape[-1]
    logits_indices = torch.empty(num_logits, dtype=torch.int64, device=input_ids.device)
    _prepare_pos_and_combine_kernel[(num_reqs + 1,)](
        pos,
        seq_lens,
        idx_mapping,
        query_start_loc,
        num_computed_tokens,
        seq_lens.shape[0],
        input_ids,
        last_sampled_tokens,
        prefill_len,
        draft_tokens,
        draft_tokens.stride(0),
        cu_num_logits,
        logits_indices,
        POS_BLOCK=1024,
        BLOCK_SIZE=triton.next_power_of_2(num_speculative_steps + num_new_sampled_tokens),
        NUM_NEW_SAMPLED_TOKENS=num_new_sampled_tokens,
    )
    return logits_indices


@triton.jit
def _expand_idx_mapping_kernel(
    idx_mapping_ptr,""",
        "input_batch_fused_prep",
    ),
]

MODEL_RUNNER_EDITS = [
    (
        """    prepare_pos_seq_lens,
    prepare_prefill_inputs,""",
        """    prepare_pos_seq_lens,
    prepare_pos_seq_lens_and_combine,  # [vllm-moet] step 52
    prepare_prefill_inputs,""",
        "runner_import_fused_prep",
    ),
    (
        """        self.step_timing = StepTimingCollector()
        self.adaptive_verification: AdaptiveVerificationManager | None = None""",
        """        self.step_timing = StepTimingCollector()
        self.adaptive_verification: AdaptiveVerificationManager | None = None
        self.k31_adaptive_spec: Any = None  # [vllm-moet] k31 adaptive DSpark + suffix controller""",
        "runner_init_attr",
    ),
    (
        """            additional_attn_cg_support=additional_attn_cg_support,
            copy_admitted_drafts_to_host=self.batch_sharder is not None,
        )""",
        """            additional_attn_cg_support=additional_attn_cg_support,
            copy_admitted_drafts_to_host=self.batch_sharder is not None,
        )
        # [vllm-moet] k31 adaptive DSpark + suffix-automaton controller (uniform FULL CG path)
        if (
            self.adaptive_verification is None
            and self.num_speculative_steps > 0
            and self.is_last_pp_rank
        ):
            import os as _k31_os
            if (
                _k31_os.environ.get("VLLM_MOET_K31_ADAPTIVE_SPEC", "0") == "1"
                or _k31_os.environ.get("VLLM_MOET_K31_SUFFIX_LOOKUP", "0") == "1"
            ):
                from k31_adaptive_dspark import K31AdaptiveSpecController

                self.k31_adaptive_spec = K31AdaptiveSpecController(
                    num_spec_steps=self.num_speculative_steps,
                    max_num_reqs=self.max_num_reqs,
                    device=self.device,
                )""",
        "runner_create_k31_adaptive",
    ),
    (
        """        self.lora_state.remove_request(req_id)
        return True""",
        """        if self.k31_adaptive_spec is not None:  # [vllm-moet] k31 adaptive DSpark
            self.k31_adaptive_spec.remove_request(req_id, req_idx)
        self.lora_state.remove_request(req_id)
        return True""",
        "runner_remove_request",
    ),
    (
        """            if self.adaptive_verification is not None:
                self.adaptive_verification.add_request(req_index)""",
        """            if self.adaptive_verification is not None:
                self.adaptive_verification.add_request(req_index)
            if self.k31_adaptive_spec is not None:  # [vllm-moet] k31 adaptive DSpark
                self.k31_adaptive_spec.add_request(
                    req_id, req_index, new_req_data.prefill_token_ids
                )""",
        "runner_add_request",
    ),
    (
        """        batch_state = BatchReqState(
            req_ids=req_ids,
            num_scheduled_tokens=num_scheduled_tokens,
            num_tokens=num_toks,
            num_draft_tokens_np=num_draft_tokens_np,
            idx_mapping_np=idx_mapping_np,
            prefill_len_np=prefill_len_np,
            num_computed_prefill_tokens_np=num_computed_prefill_tokens_np,
            is_prefilling_np=is_prefilling_np,
            has_prefill=has_prefill,
            prefill_runs_as_decode_np=prefill_runs_as_decode_np,
            decode_graph_eligible=decode_graph_eligible,
            max_seq_len_np=max_seq_len_np,
        )
        return batch_state, get_uniform_decode_token_count(
            num_reqs, num_toks, max_query_len, decode_graph_eligible
        )""",
        """        # [vllm-moet] k31 adaptive DSpark + suffix-automaton uniform batch trim
        if (
            self.k31_adaptive_spec is not None
            and not dummy_run
            and draft_tokens
            and num_draft_tokens_np is not None
            and not has_prefill
            and decode_graph_eligible
            and not scheduler_output.has_structured_output_requests
            and self.model_state.num_new_sampled_tokens_per_step == 1
            and int(num_draft_tokens_np.min()) == self.num_speculative_steps
            and int(num_draft_tokens_np.max()) == self.num_speculative_steps
            and bool(np.all(num_scheduled_tokens == 1 + self.num_speculative_steps))
        ):
            from vllm.distributed import get_tp_group as _get_tp_group
            _tp_group = _get_tp_group()
            _tp_bcast = (
                (lambda _k: _tp_group.broadcast_object(_k, src=0))
                if _tp_group.world_size > 1
                else None
            )
            _k_step = self.k31_adaptive_spec.select_and_overlay(
                req_ids=req_ids,
                idx_mapping_np=idx_mapping_np,
                req_draft_tokens_gpu=self.req_states.draft_tokens,
                draft_logits_cache=(
                    self.speculator.draft_logits if self.speculator is not None else None
                ),
                temperature_np=(
                    self.sampler.sampling_states.temperature.np
                    if self.sampler is not None
                    else None
                ),
                tp_broadcast_fn=_tp_bcast,
            )
            if _k_step < self.num_speculative_steps:
                num_draft_tokens_np = np.full(num_reqs, _k_step, dtype=np.int32)
                num_scheduled_tokens = np.full(num_reqs, 1 + _k_step, dtype=np.int32)
                num_toks = int(num_reqs * (1 + _k_step))
                max_query_len = 1 + _k_step

        batch_state = BatchReqState(
            req_ids=req_ids,
            num_scheduled_tokens=num_scheduled_tokens,
            num_tokens=num_toks,
            num_draft_tokens_np=num_draft_tokens_np,
            idx_mapping_np=idx_mapping_np,
            prefill_len_np=prefill_len_np,
            num_computed_prefill_tokens_np=num_computed_prefill_tokens_np,
            is_prefilling_np=is_prefilling_np,
            has_prefill=has_prefill,
            prefill_runs_as_decode_np=prefill_runs_as_decode_np,
            decode_graph_eligible=decode_graph_eligible,
            max_seq_len_np=max_seq_len_np,
        )
        return batch_state, get_uniform_decode_token_count(
            num_reqs, num_toks, max_query_len, decode_graph_eligible
        )""",
        "runner_gather_batch_trim",
    ),
    (
        """        # Prepare positions and seq_lens.
        prepare_pos_seq_lens(
            idx_mapping,
            query_start_loc,
            self.req_states.num_computed_tokens.gpu,
            self.input_buffers.positions,
            self.input_buffers.seq_lens,
        )
        seq_lens = self.input_buffers.seq_lens[:num_reqs_padded]

        # Some input token ids are directly read from the last sampled tokens
        # and draft tokens. Also, get the logits indices to sample tokens from.
        logits_indices = combine_sampled_and_draft_tokens(
            self.input_buffers.input_ids,
            idx_mapping,
            self.req_states.last_sampled_tokens,
            query_start_loc,
            seq_lens,
            self.req_states.prefill_len.gpu,
            self.req_states.draft_tokens,
            cu_num_logits,
            total_num_logits,
            self.model_state.num_new_sampled_tokens_per_step,
        )""",
        """        import os as _os_prep
        if _os_prep.environ.get("VLLM_MOET_FUSED_PREP", "0") == "1":
            logits_indices = prepare_pos_seq_lens_and_combine(
                idx_mapping,
                query_start_loc,
                self.req_states.num_computed_tokens.gpu,
                self.input_buffers.positions,
                self.input_buffers.seq_lens,
                self.input_buffers.input_ids,
                self.req_states.last_sampled_tokens,
                self.req_states.prefill_len.gpu,
                self.req_states.draft_tokens,
                cu_num_logits,
                total_num_logits,
                self.model_state.num_new_sampled_tokens_per_step,
            )
            seq_lens = self.input_buffers.seq_lens[:num_reqs_padded]
        else:
            # Prepare positions and seq_lens.
            prepare_pos_seq_lens(
                idx_mapping,
                query_start_loc,
                self.req_states.num_computed_tokens.gpu,
                self.input_buffers.positions,
                self.input_buffers.seq_lens,
            )
            seq_lens = self.input_buffers.seq_lens[:num_reqs_padded]

            # Some input token ids are directly read from the last sampled tokens
            # and draft tokens. Also, get the logits indices to sample tokens from.
            logits_indices = combine_sampled_and_draft_tokens(
                self.input_buffers.input_ids,
                idx_mapping,
                self.req_states.last_sampled_tokens,
                query_start_loc,
                seq_lens,
                self.req_states.prefill_len.gpu,
                self.req_states.draft_tokens,
                cu_num_logits,
                total_num_logits,
                self.model_state.num_new_sampled_tokens_per_step,
            )""",
        "runner_hook_fused_prep",
    ),
    (
        """        if batch_req_state is not None:
            num_toks = batch_req_state.num_tokens
            if not batch_req_state.decode_graph_eligible:
                # A query-length bound alone would admit a short prefill.
                max_query_len = None""",
        """        if batch_req_state is not None:
            num_toks = batch_req_state.num_tokens
            if not batch_req_state.decode_graph_eligible:
                # A query-length bound alone would admit a short prefill.
                max_query_len = None
            elif self.k31_adaptive_spec is not None and batch_req_state.num_scheduled_tokens.size > 0:
                max_query_len = int(batch_req_state.num_scheduled_tokens.max())""",
        "runner_execute_model_max_qlen",
    ),
    (
        """            uniform_decode=uniform_tok_count == self.decode_query_len,""",
        """            uniform_decode=(
                uniform_tok_count is not None
                if self.k31_adaptive_spec is not None
                else uniform_tok_count == self.decode_query_len
            ),""",
        "runner_execute_model_uniform_decode",
    ),
    (
        """            if self.adaptive_verification is not None:
                self.adaptive_verification.record_confidences(
                    self.speculator.draft_token_confidence_probs, input_batch
                )""",
        """            if self.adaptive_verification is not None:
                self.adaptive_verification.record_confidences(
                    self.speculator.draft_token_confidence_probs, input_batch
                )
            if self.k31_adaptive_spec is not None:  # [vllm-moet] k31 adaptive DSpark
                self.k31_adaptive_spec.record_step_outputs(
                    req_ids=input_batch.req_ids,
                    idx_mapping_np=input_batch.idx_mapping_np,
                    confidence_probs=(
                        self.speculator.draft_token_confidence_probs
                        if getattr(self.speculator, "use_confidence_head", False)
                        else None
                    ),
                    draft_tokens=draft_tokens,
                    sampled_tokens=sampler_output.sampled_token_ids,
                    num_sampled=num_sampled,
                )""",
        "runner_record_step_outputs",
    ),
]

REJECTION_SAMPLER_UTILS_EDITS = [
    (
        """    # [num_logits]
    fly_entropy_ptr,
    fly_entropy_threshold,
    vocab_num_blocks,""",
        """    # [num_logits]
    fly_entropy_ptr,
    fly_entropy_threshold,
    # [vllm-moet] step 52 arrival counter for fused _resample_kernel
    resample_counter_ptr,
    vocab_num_blocks,""",
        "rsu_rejection_kernel_sig",
    ),
    (
        """    FLY_WINDOW_SIZE: tl.constexpr,
):
    req_idx = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + req_idx).to(tl.int64)""",
        """    FLY_WINDOW_SIZE: tl.constexpr,
):
    req_idx = tl.program_id(0)
    if resample_counter_ptr is not None:  # [vllm-moet] step 52
        tl.store(resample_counter_ptr + req_idx, 0)
    req_state_idx = tl.load(idx_mapping_ptr + req_idx).to(tl.int64)""",
        "rsu_zero_resample_counter",
    ),
    (
        """@triton.jit(do_not_specialize=["watermark_key_0", "watermark_key_1"])
def _resample_kernel(
    # [num_reqs, num_blocks]
    resampled_local_argmax_ptr,
    resampled_local_argmax_stride,
    # [num_reqs, num_blocks]
    resampled_local_max_ptr,
    resampled_local_max_stride,
    # [num_logits, V]
    target_logits_ptr,
    target_logits_stride,
    # [num_reqs]
    target_rejected_logsumexp_ptr,
    # [max_num_reqs, num_speculative_steps, V]
    draft_logits_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    draft_logits_row_mapping_ptr,
    # [num_reqs]
    draft_rejected_logsumexp_ptr,
    # [num_reqs]
    rejected_step_ptr,
    # [num_reqs + 1]
    cu_num_logits_ptr,
    # [num_logits]
    expanded_idx_mapping_ptr,
    # [num_logits]
    draft_sampled_ptr,
    # [max_num_reqs]
    temp_ptr,
    # [max_num_reqs]
    seed_ptr,
    # [num_logits]
    pos_ptr,
    # [num_logits]
    cumulative_log_p_ptr,
    # [num_logits, CONTEXT_WIDTH]
    contexts_ptr,
    contexts_stride,
    # [max_num_reqs], uint8 view of a bool tensor
    watermarking_ptr,
    watermarking_skip_mask_ptr,
    watermark_key_0,
    watermark_key_1,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
    USE_FP64: tl.constexpr,
    USE_BLOCK_VERIFICATION: tl.constexpr,
    CONTEXT_WIDTH: tl.constexpr,
    WATERMARK: tl.constexpr,
    DEDUPLICATE_CONTEXTS: tl.constexpr,
    SKIP_MASKED_BLOCKS: tl.constexpr,
):
    req_idx = tl.program_id(0)
    resample_idx = tl.load(rejected_step_ptr + req_idx)
    start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1)
    resample_token_idx = start_idx + resample_idx
    req_state_idx = tl.load(expanded_idx_mapping_ptr + resample_token_idx).to(tl.int64)

    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
    is_bonus = resample_token_idx == end_idx - 1
    if temp == 0.0 and not is_bonus:
        # Greedy + non-bonus token. No resampling needed because
        # the target argmax is already in the sampled tensor.
        return""",
        """@triton.jit
def _resample_block(
    target_logits_ptr,
    target_logits_stride,
    target_rejected_logsumexp_ptr,
    draft_logits_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    draft_logits_row_mapping_ptr,
    draft_rejected_logsumexp_ptr,
    expanded_idx_mapping_ptr,
    draft_sampled_ptr,
    temp_ptr,
    seed_ptr,
    pos_ptr,
    cumulative_log_p_ptr,
    contexts_ptr,
    contexts_stride,
    watermarking_ptr,
    watermarking_skip_mask_ptr,
    watermark_key_0,
    watermark_key_1,
    resampled_local_argmax_ptr,
    resampled_local_argmax_stride,
    resampled_local_max_ptr,
    resampled_local_max_stride,
    req_idx,
    resample_idx,
    resample_token_idx,
    req_state_idx,
    temp,
    is_bonus,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
    USE_FP64: tl.constexpr,
    USE_BLOCK_VERIFICATION: tl.constexpr,
    CONTEXT_WIDTH: tl.constexpr,
    WATERMARK: tl.constexpr,
    DEDUPLICATE_CONTEXTS: tl.constexpr,
    SKIP_MASKED_BLOCKS: tl.constexpr,
):""",
        "rsu_factor_resample_block",
    ),
    (
        """@triton.jit
def _insert_resampled_kernel(""",
        """@triton.jit(do_not_specialize=["watermark_key_0", "watermark_key_1"])
def _resample_kernel(
    resampled_local_argmax_ptr,
    resampled_local_argmax_stride,
    resampled_local_max_ptr,
    resampled_local_max_stride,
    target_logits_ptr,
    target_logits_stride,
    target_rejected_logsumexp_ptr,
    draft_logits_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    draft_logits_row_mapping_ptr,
    draft_rejected_logsumexp_ptr,
    rejected_step_ptr,
    cu_num_logits_ptr,
    expanded_idx_mapping_ptr,
    draft_sampled_ptr,
    temp_ptr,
    seed_ptr,
    pos_ptr,
    cumulative_log_p_ptr,
    contexts_ptr,
    contexts_stride,
    watermarking_ptr,
    watermarking_skip_mask_ptr,
    watermark_key_0,
    watermark_key_1,
    resample_counter_ptr,
    sampled_ptr,
    sampled_stride,
    num_sampled_final_ptr,
    num_rejected_ptr,
    seq_lens_ptr,
    idx_mapping_ptr,
    prefill_len_ptr,
    resample_num_blocks,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
    USE_FP64: tl.constexpr,
    USE_BLOCK_VERIFICATION: tl.constexpr,
    CONTEXT_WIDTH: tl.constexpr,
    WATERMARK: tl.constexpr,
    DEDUPLICATE_CONTEXTS: tl.constexpr,
    SKIP_MASKED_BLOCKS: tl.constexpr,
    FUSE_INSERT: tl.constexpr,
    FUSE_NUM_REJECTED: tl.constexpr,
    PADDED_RESAMPLE_NUM_BLOCKS: tl.constexpr,
):
    req_idx = tl.program_id(0)
    resample_idx = tl.load(rejected_step_ptr + req_idx)
    start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1)
    resample_token_idx = start_idx + resample_idx
    req_state_idx = tl.load(expanded_idx_mapping_ptr + resample_token_idx).to(tl.int64)

    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
    is_bonus = resample_token_idx == end_idx - 1
    skip_resample = temp == 0.0 and not is_bonus
    if FUSE_INSERT:
        if not skip_resample:
            _resample_block(
                target_logits_ptr, target_logits_stride, target_rejected_logsumexp_ptr,
                draft_logits_ptr, draft_logits_stride_0, draft_logits_stride_1,
                draft_logits_row_mapping_ptr, draft_rejected_logsumexp_ptr,
                expanded_idx_mapping_ptr, draft_sampled_ptr,
                temp_ptr, seed_ptr, pos_ptr, cumulative_log_p_ptr, contexts_ptr,
                contexts_stride, watermarking_ptr, watermarking_skip_mask_ptr,
                watermark_key_0, watermark_key_1, resampled_local_argmax_ptr,
                resampled_local_argmax_stride, resampled_local_max_ptr,
                resampled_local_max_stride, req_idx, resample_idx, resample_token_idx,
                req_state_idx, temp, is_bonus, vocab_size, BLOCK_SIZE,
                HAS_DRAFT_LOGITS, USE_FP64, USE_BLOCK_VERIFICATION, CONTEXT_WIDTH,
                WATERMARK, DEDUPLICATE_CONTEXTS, SKIP_MASKED_BLOCKS,
            )
        if FUSE_NUM_REJECTED:
            batch_req_state_idx = tl.load(idx_mapping_ptr + req_idx)
            seq_len = tl.load(seq_lens_ptr + req_idx)
            prefill_len = tl.load(prefill_len_ptr + batch_req_state_idx)
        arrived = tl.atomic_add(
            resample_counter_ptr + req_idx, 1, sem="acq_rel", scope="gpu"
        )
        if arrived == resample_num_blocks - 1:
            num_sampled = resample_idx + 1
            tl.store(rejected_step_ptr + req_idx, num_sampled)
            if not skip_resample:
                block = tl.arange(0, PADDED_RESAMPLE_NUM_BLOCKS)
                mask = block < resample_num_blocks
                resampled_local_max = tl.load(
                    resampled_local_max_ptr + req_idx * resampled_local_max_stride + block,
                    mask=mask, other=float("-inf"), volatile=True,
                )
                resampled_local_max = tl.where(
                    resampled_local_max != resampled_local_max, float("-inf"), resampled_local_max,
                )
                resampled_max_block_idx = tl.argmax(resampled_local_max, axis=0)
                resampled = tl.load(
                    resampled_local_argmax_ptr + req_idx * resampled_local_argmax_stride + resampled_max_block_idx,
                    volatile=True,
                )
                tl.store(sampled_ptr + req_idx * sampled_stride + resample_idx, resampled)
            if FUSE_NUM_REJECTED:
                is_chunked_prefilling = seq_len < prefill_len
                num_sampled = tl.where(is_chunked_prefilling, 0, num_sampled)
                tl.store(num_sampled_final_ptr + req_idx, num_sampled)
                num_logits = end_idx - start_idx
                num_rejected = num_logits - num_sampled
                num_rejected = tl.where(is_chunked_prefilling, 0, num_rejected)
                tl.store(num_rejected_ptr + req_idx, num_rejected)
        return

    if skip_resample:
        return
    _resample_block(
        target_logits_ptr, target_logits_stride, target_rejected_logsumexp_ptr,
        draft_logits_ptr, draft_logits_stride_0, draft_logits_stride_1,
        draft_logits_row_mapping_ptr, draft_rejected_logsumexp_ptr,
        expanded_idx_mapping_ptr, draft_sampled_ptr,
        temp_ptr, seed_ptr, pos_ptr, cumulative_log_p_ptr, contexts_ptr,
        contexts_stride, watermarking_ptr, watermarking_skip_mask_ptr,
        watermark_key_0, watermark_key_1, resampled_local_argmax_ptr,
        resampled_local_argmax_stride, resampled_local_max_ptr,
        resampled_local_max_stride, req_idx, resample_idx, resample_token_idx,
        req_state_idx, temp, is_bonus, vocab_size, BLOCK_SIZE,
        HAS_DRAFT_LOGITS, USE_FP64, USE_BLOCK_VERIFICATION, CONTEXT_WIDTH,
        WATERMARK, DEDUPLICATE_CONTEXTS, SKIP_MASKED_BLOCKS,
    )


@triton.jit
def _insert_resampled_kernel(""",
        "rsu_fused_resample_kernel",
    ),
    (
        """    fly_window_size: int = 0,
    fly_entropy_threshold: float = 0.3,
    fly_entropy_top_k: int = 3,
    skip_masked_vocab_blocks: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert target_logits.ndim == 2 and target_logits.stride(-1) == 1""",
        """    fly_window_size: int = 0,
    fly_entropy_threshold: float = 0.3,
    fly_entropy_top_k: int = 3,
    skip_masked_vocab_blocks: bool = False,
    fuse_insert: bool = False,
    seq_lens: torch.Tensor | None = None,
    prefill_len: torch.Tensor | None = None,
    resample_counter: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    assert target_logits.ndim == 2 and target_logits.stride(-1) == 1
    fuse_num_rejected = seq_lens is not None
    if fuse_num_rejected:
        assert prefill_len is not None
        fuse_insert = True
    if fuse_insert and resample_counter is None:
        resample_counter = torch.empty(
            cu_num_logits.shape[0] - 1, dtype=torch.int32, device=target_logits.device
        )
    elif not fuse_insert:
        resample_counter = None""",
        "rsu_rejection_sample_sig",
    ),
    (
        """        fly_entropy,
        fly_entropy_threshold,
        vocab_num_blocks,
        PADDED_VOCAB_NUM_BLOCKS=padded_vocab_num_blocks,""",
        """        fly_entropy,
        fly_entropy_threshold,
        resample_counter,
        vocab_num_blocks,
        PADDED_VOCAB_NUM_BLOCKS=padded_vocab_num_blocks,""",
        "rsu_pass_resample_counter",
    ),
    (
        """    _resample_kernel[(num_reqs, resample_num_blocks)](
        resampled_local_argmax,
        resampled_local_argmax.stride(0),
        resampled_local_max,
        resampled_local_max.stride(0),
        target_logits,
        target_logits.stride(0),
        target_rejected_logsumexp,
        draft_logits,
        draft_logits_stride_0,
        draft_logits_stride_1,
        draft_logits_row_mapping,
        draft_rejected_logsumexp,
        num_sampled,
        cu_num_logits,
        expanded_idx_mapping,
        draft_sampled,
        temperature,
        seed,
        pos,
        cumulative_log_p,
        contexts,
        contexts_stride,
        watermarking_bytes,
        watermarking_skip_mask_bytes,
        watermark_key_0,
        watermark_key_1,
        vocab_size,
        BLOCK_SIZE=RESAMPLE_BLOCK_SIZE,
        HAS_DRAFT_LOGITS=has_draft_logits,
        USE_FP64=use_fp64,
        USE_BLOCK_VERIFICATION=use_block_verification,
        CONTEXT_WIDTH=context_width,
        WATERMARK=watermark,
        DEDUPLICATE_CONTEXTS=watermarking_skip_mask is not None,
        SKIP_MASKED_BLOCKS=skip_masked_vocab_blocks,
    )""",
        """    num_rejected = None
    num_sampled_final = None
    if fuse_num_rejected:
        num_rejected = torch.empty_like(num_sampled)
        num_sampled_final = torch.empty_like(num_sampled)
    _resample_kernel[(num_reqs, resample_num_blocks)](
        resampled_local_argmax,
        resampled_local_argmax.stride(0),
        resampled_local_max,
        resampled_local_max.stride(0),
        target_logits,
        target_logits.stride(0),
        target_rejected_logsumexp,
        draft_logits,
        draft_logits_stride_0,
        draft_logits_stride_1,
        draft_logits_row_mapping,
        draft_rejected_logsumexp,
        num_sampled,
        cu_num_logits,
        expanded_idx_mapping,
        draft_sampled,
        temperature,
        seed,
        pos,
        cumulative_log_p,
        contexts,
        contexts_stride,
        watermarking_bytes,
        watermarking_skip_mask_bytes,
        watermark_key_0,
        watermark_key_1,
        resample_counter,
        sampled,
        sampled.stride(0),
        num_sampled_final,
        num_rejected,
        seq_lens,
        idx_mapping,
        prefill_len,
        resample_num_blocks,
        vocab_size,
        BLOCK_SIZE=RESAMPLE_BLOCK_SIZE,
        HAS_DRAFT_LOGITS=has_draft_logits,
        USE_FP64=use_fp64,
        USE_BLOCK_VERIFICATION=use_block_verification,
        CONTEXT_WIDTH=context_width,
        WATERMARK=watermark,
        DEDUPLICATE_CONTEXTS=watermarking_skip_mask is not None,
        SKIP_MASKED_BLOCKS=skip_masked_vocab_blocks,
        FUSE_INSERT=fuse_insert,
        FUSE_NUM_REJECTED=fuse_num_rejected,
        PADDED_RESAMPLE_NUM_BLOCKS=padded_resample_num_blocks,
    )
    if fuse_insert:
        if fuse_num_rejected:
            return sampled, num_sampled, num_sampled_final, num_rejected
        return sampled, num_sampled""",
        "rsu_launch_fused_resample",
    ),
]

REJECTION_SAMPLER_EDITS = [
    (
        """    # [max_num_reqs]
    prefill_len_ptr,
    num_logits,
    BLOCK_SIZE: tl.constexpr,
):
    block = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block < num_logits
    token_idx = tl.load(logits_indices_ptr + block, mask=mask)
    token_id = tl.load(input_ids_ptr + token_idx, mask=mask)
    pos = tl.load(positions_ptr + token_idx, mask=mask)
    req_state_idx = tl.load(expanded_idx_mapping_ptr + block, mask=mask)
    local_pos = tl.load(expanded_local_pos_ptr + block, mask=mask)
    prefill_len = tl.load(prefill_len_ptr + req_state_idx, mask=mask)""",
        """    # [max_num_reqs]
    prefill_len_ptr,
    temperature_src_ptr,
    temperature_dst_ptr,
    seeds_src_ptr,
    seeds_dst_ptr,
    prefill_len_dst_ptr,
    num_temperature,
    num_seeds,
    num_prefill_len,
    num_logits,
    BLOCK_SIZE: tl.constexpr,
    STAGE_BLOCK: tl.constexpr,
):
    block = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block < num_logits
    token_idx = tl.load(logits_indices_ptr + block, mask=mask)
    token_id = tl.load(input_ids_ptr + token_idx, mask=mask)
    pos = tl.load(positions_ptr + token_idx, mask=mask)
    req_state_idx = tl.load(expanded_idx_mapping_ptr + block, mask=mask)
    local_pos = tl.load(expanded_local_pos_ptr + block, mask=mask)
    prefill_len = tl.load(prefill_len_ptr + req_state_idx, mask=mask)
    if temperature_dst_ptr is not None:
        if tl.program_id(0) == 0:
            max_num_reqs = tl.maximum(tl.maximum(num_temperature, num_seeds), num_prefill_len)
            if max_num_reqs <= STAGE_BLOCK:
                offs = tl.arange(0, STAGE_BLOCK)
                m_t = offs < num_temperature
                m_s = offs < num_seeds
                m_p = offs < num_prefill_len
                tl.store(temperature_dst_ptr + offs, tl.load(temperature_src_ptr + offs, mask=m_t), mask=m_t)
                tl.store(seeds_dst_ptr + offs, tl.load(seeds_src_ptr + offs, mask=m_s), mask=m_s)
                tl.store(prefill_len_dst_ptr + offs, tl.load(prefill_len_ptr + offs, mask=m_p), mask=m_p)
            else:
                for i in range(0, max_num_reqs, STAGE_BLOCK):
                    offs = i + tl.arange(0, STAGE_BLOCK)
                    m_t = offs < num_temperature
                    m_s = offs < num_seeds
                    m_p = offs < num_prefill_len
                    tl.store(temperature_dst_ptr + offs, tl.load(temperature_src_ptr + offs, mask=m_t), mask=m_t)
                    tl.store(seeds_dst_ptr + offs, tl.load(seeds_src_ptr + offs, mask=m_s), mask=m_s)
                    tl.store(prefill_len_dst_ptr + offs, tl.load(prefill_len_ptr + offs, mask=m_p), mask=m_p)""",
        "rs_gather_uva_staging",
    ),
    (
        """    expanded_idx_mapping: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    prefill_len: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    \"\"\"Gather the input token and position of each logits row.

    Draft rows of requests that have not yet sampled past their prefill are
    set to -1 so that the rejection kernels reject them.
    \"\"\"
    num_logits = logits_indices.shape[0]
    draft_sampled = input_ids.new_empty(num_logits)
    pos = positions.new_empty(num_logits)
    BLOCK_SIZE = 1024
    _gather_draft_sampled_kernel[(triton.cdiv(num_logits, BLOCK_SIZE),)](
        draft_sampled,
        pos,
        input_ids,
        positions,
        logits_indices,
        expanded_idx_mapping,
        expanded_local_pos,
        prefill_len,
        num_logits,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return draft_sampled, pos""",
        """    expanded_idx_mapping: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    prefill_len: torch.Tensor,
    staging: tuple[torch.Tensor, ...] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    \"\"\"Gather the input token and position of each logits row.\"\"\"
    num_logits = logits_indices.shape[0]
    draft_sampled = input_ids.new_empty(num_logits)
    pos = positions.new_empty(num_logits)
    BLOCK_SIZE = 1024
    if staging is None:
        staging = (None, None, None, None, None)
        lengths = (0, 0, 0)
    else:
        lengths = (staging[1].shape[0], staging[3].shape[0], staging[4].shape[0])
    _gather_draft_sampled_kernel[(triton.cdiv(num_logits, BLOCK_SIZE),)](
        draft_sampled,
        pos,
        input_ids,
        positions,
        logits_indices,
        expanded_idx_mapping,
        expanded_local_pos,
        prefill_len,
        *staging,
        *lengths,
        num_logits,
        BLOCK_SIZE=BLOCK_SIZE,
        STAGE_BLOCK=1024,
    )
    return draft_sampled, pos""",
        "rs_gather_staging_arg",
    ),
    (
        """        elif rejection_sample_method == "fly":
            assert spec_config.fly_window_size is not None
            self.fly_window_size = spec_config.fly_window_size""",
        """        elif rejection_sample_method == "fly":
            assert spec_config.fly_window_size is not None
            self.fly_window_size = spec_config.fly_window_size
        import os as _os
        self._moet_fused_reject = _os.environ.get("VLLM_MOET_FUSED_REJECT", "0") == "1"
        self.device = device
        self._dev_temperature: torch.Tensor | None = None
        self._dev_seeds: torch.Tensor | None = None
        self._dev_prefill_len: torch.Tensor | None = None
        self._resample_counter: torch.Tensor | None = None

    def _staging_buffers(self, temperature: torch.Tensor, seeds: torch.Tensor, prefill_len: torch.Tensor):
        if (
            self._dev_temperature is None
            or self._dev_temperature.shape[0] != temperature.shape[0]
            or self._dev_seeds is None
            or self._dev_seeds.shape[0] != seeds.shape[0]
            or self._dev_prefill_len is None
            or self._dev_prefill_len.shape[0] != prefill_len.shape[0]
        ):
            self._dev_temperature = torch.empty(temperature.shape[0], dtype=temperature.dtype, device=self.device)
            self._dev_seeds = torch.empty(seeds.shape[0], dtype=seeds.dtype, device=self.device)
            self._dev_prefill_len = torch.empty(prefill_len.shape[0], dtype=prefill_len.dtype, device=self.device)
            self._resample_counter = torch.empty(
                max(temperature.shape[0], seeds.shape[0], prefill_len.shape[0]),
                dtype=torch.int32, device=self.device,
            )
        return (temperature, self._dev_temperature, seeds, self._dev_seeds, self._dev_prefill_len)""",
        "rs_init_staging",
    ),
    (
        """        expanded_local_pos: torch.Tensor,
        seq_lens_upper_bound_np: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        processed_logits = self.sampler.apply_sampling_params(
            logits,
            expanded_idx_mapping,
            idx_mapping,
            idx_mapping_np,
            pos,
            draft_sampled,
            expanded_local_pos,
            seq_lens_upper_bound_np,
        )
        sampled, num_sampled = rejection_sample(
            processed_logits,
            draft_logits,
            draft_sampled,
            cu_num_logits,
            pos,
            idx_mapping,
            expanded_idx_mapping,
            expanded_local_pos,
            self.sampler.sampling_states.temperature.gpu,
            self.sampler.sampling_states.seeds.gpu,
            self.num_speculative_steps,
            self.synthetic_conditional_rates,
            use_fp64=self.sampler.use_fp64_gumbel,
            use_block_verification=self.use_block_verification,
            fly_window_size=self.fly_window_size,
            fly_entropy_threshold=self.fly_entropy_threshold,
            fly_entropy_top_k=self.fly_entropy_top_k,
            skip_masked_vocab_blocks=bool(
                np.any(self.sampler.may_mask_logits[idx_mapping_np])
            ),
            **self._watermarking_kwargs(
                draft_sampled, expanded_idx_mapping, expanded_local_pos
            ),
        )
        if self.sampler.trace_replay_state is not None:
            self.sampler.trace_replay_state.apply_trace_to_verified(
                sampled, num_sampled, draft_sampled, cu_num_logits, idx_mapping
            )
        return processed_logits, sampled, num_sampled""",
        """        expanded_local_pos: torch.Tensor,
        seq_lens_upper_bound_np: np.ndarray,
        seq_lens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        processed_logits = self.sampler.apply_sampling_params(
            logits,
            expanded_idx_mapping,
            idx_mapping,
            idx_mapping_np,
            pos,
            draft_sampled,
            expanded_local_pos,
            seq_lens_upper_bound_np,
        )
        num_reqs = idx_mapping.shape[0]
        use_fused = (
            self._moet_fused_reject
            and self._dev_temperature is not None
            and self.sampler.trace_replay_state is None
        )
        out = rejection_sample(
            processed_logits,
            draft_logits,
            draft_sampled,
            cu_num_logits,
            pos,
            idx_mapping,
            expanded_idx_mapping,
            expanded_local_pos,
            self._dev_temperature if use_fused else self.sampler.sampling_states.temperature.gpu,
            self._dev_seeds if use_fused else self.sampler.sampling_states.seeds.gpu,
            self.num_speculative_steps,
            self.synthetic_conditional_rates,
            use_fp64=self.sampler.use_fp64_gumbel,
            use_block_verification=self.use_block_verification,
            fly_window_size=self.fly_window_size,
            fly_entropy_threshold=self.fly_entropy_threshold,
            fly_entropy_top_k=self.fly_entropy_top_k,
            skip_masked_vocab_blocks=bool(
                np.any(self.sampler.may_mask_logits[idx_mapping_np])
            ),
            fuse_insert=use_fused,
            seq_lens=seq_lens if use_fused else None,
            prefill_len=self._dev_prefill_len if (use_fused and seq_lens is not None) else None,
            resample_counter=(
                self._resample_counter[:num_reqs]
                if (use_fused and self._resample_counter is not None and self._resample_counter.shape[0] >= num_reqs)
                else None
            ),
            **self._watermarking_kwargs(
                draft_sampled, expanded_idx_mapping, expanded_local_pos
            ),
        )
        sampled, num_sampled = out[0], out[1]
        finalized = (out[2], out[3]) if len(out) > 2 else None
        if self.sampler.trace_replay_state is not None:
            self.sampler.trace_replay_state.apply_trace_to_verified(
                sampled, num_sampled, draft_sampled, cu_num_logits, idx_mapping
            )
        return processed_logits, sampled, num_sampled, finalized""",
        "rs_verify_fused",
    ),
    (
        """        sampled_chunks: list[torch.Tensor] = []
        num_sampled_chunks: list[torch.Tensor] = []
        logprobs_chunks: list[LogprobsTensors] = []""",
        """        sampled_chunks: list[torch.Tensor] = []
        num_sampled_chunks: list[torch.Tensor] = []
        num_sampled_final_chunks: list[torch.Tensor] = []
        num_rejected_chunks: list[torch.Tensor] = []
        logprobs_chunks: list[LogprobsTensors] = []""",
        "rs_chunks_init",
    ),
    (
        """            processed_logits, sampled, num_sampled = self._verify(
                logits[lo:hi],
                draft_logits,
                draft_sampled[lo:hi],
                pos[lo:hi],
                chunk_cu_num_logits,
                input_batch.idx_mapping[start:end],
                input_batch.idx_mapping_np[start:end],
                input_batch.expanded_idx_mapping[lo:hi],
                input_batch.expanded_local_pos[lo:hi],
                input_batch.seq_lens_cpu_upper_bound.numpy()[start:end],
            )""",
        """            processed_logits, sampled, num_sampled, finalized = self._verify(
                logits[lo:hi],
                draft_logits,
                draft_sampled[lo:hi],
                pos[lo:hi],
                chunk_cu_num_logits,
                input_batch.idx_mapping[start:end],
                input_batch.idx_mapping_np[start:end],
                input_batch.expanded_idx_mapping[lo:hi],
                input_batch.expanded_local_pos[lo:hi],
                input_batch.seq_lens_cpu_upper_bound.numpy()[start:end],
                seq_lens=input_batch.seq_lens[start:end] if self._moet_fused_reject else None,
            )""",
        "rs_chunks_call",
    ),
    (
        """            del processed_logits
            sampled_chunks.append(sampled)
            num_sampled_chunks.append(num_sampled)

        if len(sampled_chunks) == 1:
            logprobs_tensors = logprobs_chunks[0] if logprobs_chunks else None
            sampling_mask_tensors = (
                sampling_mask_chunks[0] if sampling_mask_chunks else None
            )
            return (
                sampled_chunks[0],
                num_sampled_chunks[0],
                logprobs_tensors,
                sampling_mask_tensors,
            )""",
        """            del processed_logits
            sampled_chunks.append(sampled)
            num_sampled_chunks.append(num_sampled)
            if finalized is not None:
                num_sampled_final_chunks.append(finalized[0])
                num_rejected_chunks.append(finalized[1])

        if len(sampled_chunks) == 1:
            logprobs_tensors = logprobs_chunks[0] if logprobs_chunks else None
            sampling_mask_tensors = (
                sampling_mask_chunks[0] if sampling_mask_chunks else None
            )
            fin = (num_sampled_final_chunks[0], num_rejected_chunks[0]) if num_sampled_final_chunks else None
            return (
                sampled_chunks[0],
                num_sampled_chunks[0],
                logprobs_tensors,
                sampling_mask_tensors,
                fin,
            )""",
        "rs_chunks_single_ret",
    ),
    (
        """        return sampled, num_sampled, logprobs_tensors, sampling_mask_tensors""",
        """        fin = (
            (torch.cat(num_sampled_final_chunks), torch.cat(num_rejected_chunks))
            if len(num_sampled_final_chunks) == len(sampled_chunks)
            else None
        )
        return sampled, num_sampled, logprobs_tensors, sampling_mask_tensors, fin""",
        "rs_chunks_multi_ret",
    ),
    (
        """        draft_sampled, pos = gather_draft_sampled(
            input_batch.input_ids,
            input_batch.positions,
            input_batch.logits_indices,
            input_batch.expanded_idx_mapping,
            input_batch.expanded_local_pos,
            self.sampler.req_states.prefill_len.gpu,
        )""",
        """        staging = (
            self._staging_buffers(
                self.sampler.sampling_states.temperature.gpu,
                self.sampler.sampling_states.seeds.gpu,
                self.sampler.req_states.prefill_len.gpu,
            )
            if self._moet_fused_reject
            else None
        )
        draft_sampled, pos = gather_draft_sampled(
            input_batch.input_ids,
            input_batch.positions,
            input_batch.logits_indices,
            input_batch.expanded_idx_mapping,
            input_batch.expanded_local_pos,
            self.sampler.req_states.prefill_len.gpu,
            staging=staging,
        )""",
        "rs_call_gather_staging",
    ),
    (
        """        (
            sampled,
            num_sampled,
            logprobs_tensors,
            sampling_mask_tensors,
        ) = self._verify_in_chunks(
            logits,
            input_batch,
            draft_logits,
            draft_sampled,
            pos,
            chunk_logit_limit,
            logprobs_dims,
        )

        num_sampled, num_rejected = get_num_sampled_and_rejected(
            num_sampled,
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            self.sampler.req_states.prefill_len.gpu,
        )""",
        """        (
            sampled,
            num_sampled,
            logprobs_tensors,
            sampling_mask_tensors,
            finalized,
        ) = self._verify_in_chunks(
            logits,
            input_batch,
            draft_logits,
            draft_sampled,
            pos,
            chunk_logit_limit,
            logprobs_dims,
        )

        if finalized is not None:
            num_sampled, num_rejected = finalized
        else:
            num_sampled, num_rejected = get_num_sampled_and_rejected(
                num_sampled,
                input_batch.seq_lens,
                input_batch.cu_num_logits,
                input_batch.idx_mapping,
                self.sampler.req_states.prefill_len.gpu,
            )""",
        "rs_use_finalized",
    ),
]

CANDIDATE_BLOCKS_EDITS = [
    (
        """def apply_candidate_mask(
    logits: torch.Tensor,
    row_ks: torch.Tensor | None,
    row_ke: torch.Tensor,
    candidate_blocks: torch.Tensor,
    block_size: int,
    row_repeat: int = 1,
) -> None:
    \"\"\"Mask packed logits outside causal bounds and request-local candidates.\"\"\"
    assert logits.is_cuda
    rows, width = logits.shape
    if not rows or not width:
        return
    nblocks = triton.cdiv(width, block_size)
    flags = torch.empty((rows, nblocks + 1), device=logits.device, dtype=torch.uint8)
    start_stride = row_ks.stride(0) if row_ks is not None else 0
    _candidate_flags_kernel[(rows,)](
        candidate_blocks,
        row_ks,
        flags,
        *candidate_blocks.stride(),
        start_stride,
        width,
        nblocks,
        block_size,
        candidate_blocks.shape[1],
        row_ks is not None,
        row_repeat,
    )
    _mask_candidates_kernel[(rows, triton.cdiv(width, 1024))](
        logits,
        row_ks,
        row_ke,
        flags,
        *logits.stride(),
        start_stride,
        row_ke.stride(0),
        width,
        nblocks,
        block_size,
        row_ks is not None,
        row_repeat,
        1024,
    )""",
        """@triton.jit(do_not_specialize=["width", "nblocks"])
def _candidate_flags_kernel_bounded(
    candidates,
    starts,
    ends,
    flags,
    stride_row,
    stride_col,
    stride_start,
    stride_end,
    width,
    nblocks,
    BLOCK_SIZE: tl.constexpr,
    K: tl.constexpr,
    HAS_STARTS: tl.constexpr,
    ROW_REPEAT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    start = tl.load(starts + row // ROW_REPEAT * stride_start) if HAS_STARTS else 0
    end = tl.load(ends + row // ROW_REPEAT * stride_end)
    col_end = tl.minimum(end, width)
    num_valid = tl.cdiv(tl.maximum(col_end - start, 0), BLOCK_SIZE)
    offsets = tl.arange(0, 1024)
    for tile in range(tl.cdiv(num_valid, 1024)):
        slots = tile * 1024 + offsets
        tl.store(flags + row * (nblocks + 1) + slots, 0, slots < num_valid)
    tl.store(flags + row * (nblocks + 1) + nblocks, 0)
    cols = tl.arange(0, triton.next_power_of_2(K))
    block = tl.load(
        candidates + row * stride_row + cols * stride_col, cols < K, other=-1
    ).to(tl.int64)
    block = tl.where(start + block * BLOCK_SIZE >= width, nblocks, block)
    tl.debug_barrier()
    keep_slot = (cols < K) & (block >= 0) & ((block < num_valid) | (block == nblocks))
    tl.store(flags + row * (nblocks + 1) + block, 1, keep_slot)


@triton.jit(do_not_specialize=["width", "nblocks"])
def _mask_candidates_kernel_bounded(
    logits,
    starts,
    ends,
    flags,
    stride_row,
    stride_col,
    stride_start,
    stride_end,
    width,
    nblocks,
    BLOCK_SIZE: tl.constexpr,
    HAS_STARTS: tl.constexpr,
    ROW_REPEAT: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    start = tl.load(starts + row // ROW_REPEAT * stride_start) if HAS_STARTS else 0
    end = tl.load(ends + row // ROW_REPEAT * stride_end)
    col_end = tl.minimum(end, width)
    num_tiles = tl.cdiv(tl.maximum(col_end, 0), TILE)
    edge = tl.load(flags + row * (nblocks + 1) + nblocks)
    for tile_id in range(tl.program_id(1), num_tiles, tl.num_programs(1)):
        cols = tile_id * TILE + tl.arange(0, TILE)
        in_range = cols < col_end
        valid = (cols >= start) & in_range
        block = (cols - start) // BLOCK_SIZE
        keep = tl.load(flags + row * (nblocks + 1) + block, valid, other=0)
        keep = (keep != 0) | ((cols == width - 1) & (edge != 0))
        tl.store(
            logits + row * stride_row + cols * stride_col,
            -float("inf"),
            in_range & ~(valid & keep),
        )


# [vllm-moet] step 54 bounded candidate mask
_MOET_CANDIDATE_MASK_BOUNDED = None


def apply_candidate_mask(
    logits: torch.Tensor,
    row_ks: torch.Tensor | None,
    row_ke: torch.Tensor,
    candidate_blocks: torch.Tensor,
    block_size: int,
    row_repeat: int = 1,
) -> None:
    \"\"\"Mask packed logits outside causal bounds and request-local candidates.\"\"\"
    global _MOET_CANDIDATE_MASK_BOUNDED
    assert logits.is_cuda
    rows, width = logits.shape
    if not rows or not width:
        return
    if _MOET_CANDIDATE_MASK_BOUNDED is None:
        import os as _os
        _MOET_CANDIDATE_MASK_BOUNDED = _os.environ.get("VLLM_MOET_CANDIDATE_MASK_BOUNDED", "0") == "1"
    nblocks = triton.cdiv(width, block_size)
    flags = torch.empty((rows, nblocks + 1), device=logits.device, dtype=torch.uint8)
    start_stride = row_ks.stride(0) if row_ks is not None else 0
    if _MOET_CANDIDATE_MASK_BOUNDED:
        _candidate_flags_kernel_bounded[(rows,)](
            candidate_blocks,
            row_ks,
            row_ke,
            flags,
            *candidate_blocks.stride(),
            start_stride,
            row_ke.stride(0),
            width,
            nblocks,
            block_size,
            candidate_blocks.shape[1],
            row_ks is not None,
            row_repeat,
        )
        _mask_candidates_kernel_bounded[(rows, min(32, triton.cdiv(width, 1024)))](
            logits,
            row_ks,
            row_ke,
            flags,
            *logits.stride(),
            start_stride,
            row_ke.stride(0),
            width,
            nblocks,
            block_size,
            row_ks is not None,
            row_repeat,
            1024,
        )
        return
    _candidate_flags_kernel[(rows,)](
        candidate_blocks,
        row_ks,
        flags,
        *candidate_blocks.stride(),
        start_stride,
        width,
        nblocks,
        block_size,
        candidate_blocks.shape[1],
        row_ks is not None,
        row_repeat,
    )
    _mask_candidates_kernel[(rows, triton.cdiv(width, 1024))](
        logits,
        row_ks,
        row_ke,
        flags,
        *logits.stride(),
        start_stride,
        row_ke.stride(0),
        width,
        nblocks,
        block_size,
        row_ks is not None,
        row_repeat,
        1024,
    )""",
        "candidate_mask_bounded",
    ),
]


def apply_edits(path: Path, pairs: list[tuple[str, str, str]], check: bool) -> bool:
    src = path.read_text()
    out = src
    for old, new, label in pairs:
        if new in out:
            continue
        cnt = out.count(old)
        if cnt != 1:
            raise SystemExit(
                f"ERROR: {path}: anchor '{label}' found {cnt} times (expected 1)"
            )
        out = out.replace(old, new, 1)
    if check:
        if out != src:
            raise SystemExit(f"CHECK FAILED: {path}: not patched")
        return False
    if out != src:
        compile(out, str(path), "exec")
        path.write_text(out)
        return True
    return False


def install_runtime_module(dist_packages: Path, check: bool) -> bool:
    if not RUNTIME_MOD_SRC.is_file():
        raise SystemExit(f"ERROR: missing runtime module {RUNTIME_MOD_SRC}")
    dst = dist_packages / "k31_adaptive_dspark.py"
    src_text = RUNTIME_MOD_SRC.read_text()
    if check:
        if not dst.is_file() or dst.read_text() != src_text:
            raise SystemExit(f"CHECK FAILED: {dst}: missing or out of sync with {RUNTIME_MOD_SRC}")
        return False
    if dst.is_file() and dst.read_text() == src_text:
        return False
    compile(src_text, str(dst), "exec")
    shutil.copyfile(RUNTIME_MOD_SRC, dst)
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description="Patch vLLM v0.35 for K3.1 adaptive DSpark + SM120 speedups.")
    ap.add_argument("--vllm-dir", type=str, default=None, help="Path to vllm package directory")
    ap.add_argument("--check", action="store_true", help="Verify all patches are applied (exit non-zero if not)")
    args = ap.parse_args()

    vllm_dir = resolve_vllm_dir(args.vllm_dir)
    dist_packages = vllm_dir.parent

    targets: list[tuple[Path, list[tuple[str, str, str]]]] = [
        (vllm_dir / "config/vllm.py", VLLM_CONFIG_EDITS),
        (vllm_dir / "v1/worker/gpu/spec_decode/dspark/speculator.py", DSPARK_SPEC_EDITS),
        (vllm_dir / "models/kimi_k3/nvidia/dspark_mla.py", DSPARK_MLA_EDITS),
        (vllm_dir / "v1/worker/gpu/input_batch.py", INPUT_BATCH_EDITS),
        (vllm_dir / "v1/worker/gpu/model_runner.py", MODEL_RUNNER_EDITS),
        (vllm_dir / "v1/worker/gpu/spec_decode/rejection_sampler_utils.py", REJECTION_SAMPLER_UTILS_EDITS),
        (vllm_dir / "v1/worker/gpu/spec_decode/rejection_sampler.py", REJECTION_SAMPLER_EDITS),
        (vllm_dir / "model_executor/kernels/attention/dsa/candidate_blocks.py", CANDIDATE_BLOCKS_EDITS),
    ]

    mod_changed = install_runtime_module(dist_packages, args.check)
    changed_files = ["k31_adaptive_dspark.py"] if mod_changed else []
    for path, pairs in targets:
        if not path.is_file():
            raise SystemExit(f"ERROR: target file missing: {path}")
        if apply_edits(path, pairs, args.check):
            changed_files.append(str(path.relative_to(vllm_dir)))

    if args.check:
        print(f"k31 adaptive DSpark + SM120 speedups ({len(targets)} vLLM files + runtime module): OK")
    else:
        print(
            f"k31 adaptive DSpark + SM120 speedups: patched {len(changed_files)} file(s)"
            + (f" ({', '.join(changed_files)})" if changed_files else " (already up to date)")
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
