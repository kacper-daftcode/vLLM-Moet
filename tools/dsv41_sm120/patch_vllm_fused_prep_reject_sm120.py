#!/usr/bin/env python3
"""Step 52: Fused prepare_pos_seq_lens_and_combine and fused rejection_sampler with UVA->device param staging.

Switches (both default 0):
  - VLLM_MOET_FUSED_PREP=1: fuses prepare_pos_seq_lens + combine_sampled_and_draft_tokens into one Triton launch.
  - VLLM_MOET_FUSED_REJECT=1: stages UVA temperature/seeds/prefill_len into device memory inside
    _gather_draft_sampled_kernel and fuses _insert_resampled_kernel + get_num_sampled_and_rejected into
    _resample_kernel (100% bit-exact).

Usage: python3 patch_vllm_fused_prep_reject_sm120.py [--check]   (idempotent)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

VLLM = Path("/usr/local/lib/python3.12/dist-packages/vllm")
IB = VLLM / "v1/worker/gpu/input_batch.py"
MR = VLLM / "v1/worker/gpu/model_runner.py"
RS = VLLM / "v1/worker/gpu/spec_decode/rejection_sampler.py"
RSU = VLLM / "v1/worker/gpu/spec_decode/rejection_sampler_utils.py"

IB_ANCHOR = """@triton.jit
def _expand_idx_mapping_kernel(
    idx_mapping_ptr,"""

IB_NEW = """# [vllm-moet] step 52: fused prepare_pos_seq_lens + combine_sampled_and_draft_tokens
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


""" + IB_ANCHOR

EDITS: list[tuple[Path, list[tuple[str, str, str]]]] = [
    (IB, [(IB_ANCHOR, IB_NEW, "add_prepare_pos_seq_lens_and_combine")]),
    (
        MR,
        [
            (
                """    prepare_pos_seq_lens,
    prepare_prefill_inputs,""",
                """    prepare_pos_seq_lens,
    prepare_pos_seq_lens_and_combine,  # [vllm-moet] step 52
    prepare_prefill_inputs,""",
                "import_fused_prep",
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
                "hook_fused_prep",
            ),
        ],
    ),
    (
        RSU,
        [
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
                "rejection_kernel_sig",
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
                "zero_resample_counter",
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
):""",
                "factor_resample_block",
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
                draft_rejected_logsumexp_ptr, expanded_idx_mapping_ptr, draft_sampled_ptr,
                temp_ptr, seed_ptr, pos_ptr, cumulative_log_p_ptr, contexts_ptr,
                contexts_stride, watermarking_ptr, watermarking_skip_mask_ptr,
                watermark_key_0, watermark_key_1, resampled_local_argmax_ptr,
                resampled_local_argmax_stride, resampled_local_max_ptr,
                resampled_local_max_stride, req_idx, resample_idx, resample_token_idx,
                req_state_idx, temp, is_bonus, vocab_size, BLOCK_SIZE,
                HAS_DRAFT_LOGITS, USE_FP64, USE_BLOCK_VERIFICATION, CONTEXT_WIDTH,
                WATERMARK, DEDUPLICATE_CONTEXTS,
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
        draft_rejected_logsumexp_ptr, expanded_idx_mapping_ptr, draft_sampled_ptr,
        temp_ptr, seed_ptr, pos_ptr, cumulative_log_p_ptr, contexts_ptr,
        contexts_stride, watermarking_ptr, watermarking_skip_mask_ptr,
        watermark_key_0, watermark_key_1, resampled_local_argmax_ptr,
        resampled_local_argmax_stride, resampled_local_max_ptr,
        resampled_local_max_stride, req_idx, resample_idx, resample_token_idx,
        req_state_idx, temp, is_bonus, vocab_size, BLOCK_SIZE,
        HAS_DRAFT_LOGITS, USE_FP64, USE_BLOCK_VERIFICATION, CONTEXT_WIDTH,
        WATERMARK, DEDUPLICATE_CONTEXTS,
    )


@triton.jit
def _insert_resampled_kernel(""",
                "fused_resample_kernel",
            ),
            (
                """    fly_window_size: int = 0,
    fly_entropy_threshold: float = 0.3,
    fly_entropy_top_k: int = 3,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert target_logits.ndim == 2 and target_logits.stride(-1) == 1""",
                """    fly_window_size: int = 0,
    fly_entropy_threshold: float = 0.3,
    fly_entropy_top_k: int = 3,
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
                "rejection_sample_sig",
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
                "pass_resample_counter",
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
        FUSE_INSERT=fuse_insert,
        FUSE_NUM_REJECTED=fuse_num_rejected,
        PADDED_RESAMPLE_NUM_BLOCKS=padded_resample_num_blocks,
    )
    if fuse_insert:
        if fuse_num_rejected:
            return sampled, num_sampled, num_sampled_final, num_rejected
        return sampled, num_sampled""",
                "launch_fused_resample",
            ),
        ],
    ),
    (
        RS,
        [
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
                "gather_uva_staging",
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
                "gather_staging_arg",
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
                "rejection_sampler_init",
            ),
            (
                """        seq_lens_upper_bound_np: np.ndarray,
        verify_draft_sampled: torch.Tensor,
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
            verify_draft_sampled,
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
            **self._watermarking_kwargs(
                draft_sampled, expanded_idx_mapping, expanded_local_pos
            ),
        )
        return processed_logits, sampled, num_sampled""",
                """        seq_lens_upper_bound_np: np.ndarray,
        verify_draft_sampled: torch.Tensor,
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
        use_fused = self._moet_fused_reject and self._dev_temperature is not None
        out = rejection_sample(
            processed_logits,
            draft_logits,
            verify_draft_sampled,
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
        return processed_logits, sampled, num_sampled, finalized""",
                "verify_fused",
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
                "verify_chunks_init",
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
                verify_draft_sampled[lo:hi],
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
                verify_draft_sampled[lo:hi],
                seq_lens=input_batch.seq_lens[start:end] if self._moet_fused_reject else None,
            )""",
                "verify_chunks_call",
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
                "verify_chunks_single_ret",
            ),
            (
                """        return sampled, num_sampled, logprobs_tensors, sampling_mask_tensors""",
                """        fin = (
            (torch.cat(num_sampled_final_chunks), torch.cat(num_rejected_chunks))
            if len(num_sampled_final_chunks) == len(sampled_chunks)
            else None
        )
        return sampled, num_sampled, logprobs_tensors, sampling_mask_tensors, fin""",
                "verify_chunks_multi_ret",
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
                "call_gather_staging",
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
            max_num_logprobs,
            verify_draft_sampled,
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
            max_num_logprobs,
            verify_draft_sampled,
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
                "use_finalized",
            ),
        ],
    ),
]


def apply_one(path: Path, pairs: list[tuple[str, str, str]], check: bool) -> None:
    s = path.read_text()
    out = s
    for old, new, label in pairs:
        if new in out:
            continue
        if out.count(old) != 1:
            raise SystemExit(f"{path}: anchor '{label}' found {out.count(old)} times (expected 1)")
        out = out.replace(old, new, 1)
    if check:
        if out != s:
            raise SystemExit(f"{path}: not patched")
        return
    if out != s:
        compile(out, str(path), "exec")
        path.write_text(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    for path, pairs in EDITS:
        apply_one(path, pairs, a.check)
    print("step 52 fused prep + fused rejection sampler:", "OK" if a.check else "patched")
    return 0


if __name__ == "__main__":
    sys.exit(main())
