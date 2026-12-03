#!/usr/bin/env python3
"""Step 56: Parallel padding (PAD_BLOCK=1024) in _moet_prepare_dflash_inputs_groups_kernel (VLLM_MOET_DFLASH_PREP_PAR_PAD=1, default 0).

Eliminates the single-CTA serial padding loop over max_num_tokens (8192 elements at BLOCK_SIZE=16 -> 512 iterations)
by launching parallel padding CTAs of width 1024; 100% bit-exact.

Usage: python3 patch_vllm_dflash_prep_par_pad_sm120.py [--check]   (idempotent)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

DF = Path("/usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu/spec_decode/dflash/speculator.py")

EDITS = [
    (
        """    # Scalars
    parallel_drafting_token_id,
    num_query_per_req,
    num_speculative_steps,
    max_num_reqs,
    max_num_tokens,
    max_model_len,
    cp_rank,
    NUM_GROUPS: tl.constexpr,
    SAMPLE_FROM_ANCHOR: tl.constexpr,
    PAD_SLOT_ID: tl.constexpr,
    CP_SIZE: tl.constexpr,
    CP_INTERLEAVE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    req_idx = tl.program_id(0)
    block_idx = tl.program_id(1)
    num_reqs = tl.num_programs(0)
    req_state_idx = tl.load(idx_mapping_ptr + req_idx)""",
        """    # Scalars
    parallel_drafting_token_id,
    num_query_per_req,
    num_speculative_steps,
    max_num_reqs,
    max_num_tokens,
    max_model_len,
    cp_rank,
    num_reqs,
    NUM_GROUPS: tl.constexpr,
    SAMPLE_FROM_ANCHOR: tl.constexpr,
    PAD_SLOT_ID: tl.constexpr,
    CP_SIZE: tl.constexpr,
    CP_INTERLEAVE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    PAD_BLOCK: tl.constexpr,
    PAR_PAD: tl.constexpr,
):
    req_idx = tl.program_id(0)
    block_idx = tl.program_id(1)
    # [vllm-moet] step 56 parallel padding CTAs
    if PAR_PAD and req_idx >= num_reqs:
        if block_idx == 0:
            p_idx = req_idx - num_reqs
            q_pad_start = num_reqs * num_query_per_req
            block = q_pad_start + p_idx * PAD_BLOCK + tl.arange(0, PAD_BLOCK)
            mask = block < max_num_tokens
            tl.store(out_input_ids_ptr + block, 0, mask=mask)
            tl.store(out_query_positions_ptr + block, 0, mask=mask)
            tl.store(out_is_padding_ptr + block, True, mask=mask)
            tl.store(out_query_slot_mapping_ptr0 + block, PAD_SLOT_ID, mask=mask)
            if NUM_GROUPS > 1:
                tl.store(out_query_slot_mapping_ptr1 + block, PAD_SLOT_ID, mask=mask)
            if NUM_GROUPS > 2:
                tl.store(out_query_slot_mapping_ptr2 + block, PAD_SLOT_ID, mask=mask)
        return
    req_state_idx = tl.load(idx_mapping_ptr + req_idx)""",
        "kernel_sig_and_par_pad",
    ),
    (
        """            pad_end = max_num_reqs * num_speculative_steps
            for i in range(pad_start, pad_end, BLOCK_SIZE):
                block = i + tl.arange(0, BLOCK_SIZE)
                mask = block < pad_end
                tl.store(out_sample_indices_ptr + block, 0, mask=mask)
                tl.store(out_sample_pos_ptr + block, 0, mask=mask)
                tl.store(out_sample_idx_mapping_ptr + block, -1, mask=mask)
            q_pad_start = num_reqs * num_query_per_req
            for i in range(q_pad_start, max_num_tokens, BLOCK_SIZE):
                block = i + tl.arange(0, BLOCK_SIZE)
                mask = block < max_num_tokens
                tl.store(out_input_ids_ptr + block, 0, mask=mask)
                tl.store(out_query_positions_ptr + block, 0, mask=mask)
                tl.store(out_is_padding_ptr + block, True, mask=mask)
                tl.store(out_query_slot_mapping_ptr0 + block, PAD_SLOT_ID, mask=mask)
                if NUM_GROUPS > 1:
                    tl.store(out_query_slot_mapping_ptr1 + block, PAD_SLOT_ID, mask=mask)
                if NUM_GROUPS > 2:
                    tl.store(out_query_slot_mapping_ptr2 + block, PAD_SLOT_ID, mask=mask)""",
        """            pad_end = max_num_reqs * num_speculative_steps
            if PAR_PAD:
                for i in range(pad_start, pad_end, PAD_BLOCK):
                    block = i + tl.arange(0, PAD_BLOCK)
                    mask = block < pad_end
                    tl.store(out_sample_indices_ptr + block, 0, mask=mask)
                    tl.store(out_sample_pos_ptr + block, 0, mask=mask)
                    tl.store(out_sample_idx_mapping_ptr + block, -1, mask=mask)
            else:
                for i in range(pad_start, pad_end, BLOCK_SIZE):
                    block = i + tl.arange(0, BLOCK_SIZE)
                    mask = block < pad_end
                    tl.store(out_sample_indices_ptr + block, 0, mask=mask)
                    tl.store(out_sample_pos_ptr + block, 0, mask=mask)
                    tl.store(out_sample_idx_mapping_ptr + block, -1, mask=mask)
                q_pad_start = num_reqs * num_query_per_req
                for i in range(q_pad_start, max_num_tokens, BLOCK_SIZE):
                    block = i + tl.arange(0, BLOCK_SIZE)
                    mask = block < max_num_tokens
                    tl.store(out_input_ids_ptr + block, 0, mask=mask)
                    tl.store(out_query_positions_ptr + block, 0, mask=mask)
                    tl.store(out_is_padding_ptr + block, True, mask=mask)
                    tl.store(out_query_slot_mapping_ptr0 + block, PAD_SLOT_ID, mask=mask)
                    if NUM_GROUPS > 1:
                        tl.store(out_query_slot_mapping_ptr1 + block, PAD_SLOT_ID, mask=mask)
                    if NUM_GROUPS > 2:
                        tl.store(out_query_slot_mapping_ptr2 + block, PAD_SLOT_ID, mask=mask)""",
        "skip_serial_q_pad",
    ),
    (
        """    _moet_prepare_dflash_inputs_groups_kernel[(num_reqs, num_blocks)](
        spec.input_buffers.input_ids,
        spec.input_buffers.positions,
        spec.input_buffers.is_padding,
        spec.input_buffers.query_start_loc,
        spec.input_buffers.seq_lens,
        spec.context_positions,
        spec.sample_indices,
        spec.sample_pos,
        spec.sample_idx_mapping,
        spec.temperature,
        spec.seeds,
        *per_group,
        input_batch.positions,
        input_batch.query_start_loc,
        input_batch.idx_mapping,
        last_sampled,
        next_prefill_tokens,
        num_sampled,
        num_rejected,
        input_temperature,
        input_seeds,
        spec.parallel_drafting_token_id,
        spec.num_query_per_req,
        spec.num_speculative_steps,
        spec.max_num_reqs,
        spec.max_num_tokens,
        spec.max_model_len,
        bt.cp_rank,
        NUM_GROUPS=len(gids),
        SAMPLE_FROM_ANCHOR=spec.sample_from_anchor,
        PAD_SLOT_ID=PAD_SLOT_ID,
        CP_SIZE=spec.dcp_size,
        CP_INTERLEAVE=bt.cp_interleave,
        BLOCK_SIZE=BLOCK_SIZE,
    )""",
        """    import os as _os
    _par_pad = _os.environ.get("VLLM_MOET_DFLASH_PREP_PAR_PAD", "0") == "1"
    _pad_block = 1024
    _num_pad_ctas = (
        triton.cdiv(max(0, spec.max_num_tokens - num_reqs * spec.num_query_per_req), _pad_block)
        if _par_pad
        else 0
    )
    _moet_prepare_dflash_inputs_groups_kernel[(num_reqs + _num_pad_ctas, num_blocks)](
        spec.input_buffers.input_ids,
        spec.input_buffers.positions,
        spec.input_buffers.is_padding,
        spec.input_buffers.query_start_loc,
        spec.input_buffers.seq_lens,
        spec.context_positions,
        spec.sample_indices,
        spec.sample_pos,
        spec.sample_idx_mapping,
        spec.temperature,
        spec.seeds,
        *per_group,
        input_batch.positions,
        input_batch.query_start_loc,
        input_batch.idx_mapping,
        last_sampled,
        next_prefill_tokens,
        num_sampled,
        num_rejected,
        input_temperature,
        input_seeds,
        spec.parallel_drafting_token_id,
        spec.num_query_per_req,
        spec.num_speculative_steps,
        spec.max_num_reqs,
        spec.max_num_tokens,
        spec.max_model_len,
        bt.cp_rank,
        num_reqs,
        NUM_GROUPS=len(gids),
        SAMPLE_FROM_ANCHOR=spec.sample_from_anchor,
        PAD_SLOT_ID=PAD_SLOT_ID,
        CP_SIZE=spec.dcp_size,
        CP_INTERLEAVE=bt.cp_interleave,
        BLOCK_SIZE=BLOCK_SIZE,
        PAD_BLOCK=_pad_block,
        PAR_PAD=_par_pad,
    )""",
        "launch_par_pad",
    ),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    s = DF.read_text()
    out = s
    for old, new, label in EDITS:
        if new in out:
            continue
        if out.count(old) != 1:
            raise SystemExit(f"{DF}: anchor '{label}' found {out.count(old)} times (expected 1)")
        out = out.replace(old, new, 1)
    if a.check:
        if out != s:
            raise SystemExit(f"{DF}: not patched")
        print("step 56 dflash prep parallel pad: OK")
        return 0
    if out != s:
        compile(out, str(DF), "exec")
        DF.write_text(out)
    print("step 56 dflash prep parallel pad: patched")
    return 0


if __name__ == "__main__":
    sys.exit(main())
