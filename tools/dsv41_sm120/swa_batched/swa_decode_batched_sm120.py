"""vLLM-Moet sm_120: batched metadata-build Triton kernels (100% bit-exact):
  1. Target 8x causal SWA decode metadata build in 1 launch (VLLM_MOET_SWA_DECODE_BATCHED=1)
  2. Drafter 3x non-causal SWA metadata update + FlashInfer decode lens in 1 launch instead of 9
     (VLLM_MOET_SWA_DRAFT_BATCHED=1)
  3. Target 3x compressor _ring_slot_mapping in 1 launch (VLLM_MOET_EAGER_PREP_BATCHED=1)
"""
from __future__ import annotations

import os
import torch
from vllm.triton_utils import tl, triton

_DECODE_ENABLED = None
_DRAFT_ENABLED = None
_RING_ENABLED = None
_TABLE_CACHE: dict = {}
_DRAFT_TABLE_CACHE: dict = {}
_RING_TABLE_CACHE: dict = {}


def enabled() -> bool:
    global _DECODE_ENABLED
    if _DECODE_ENABLED is None:
        _DECODE_ENABLED = os.environ.get("VLLM_MOET_SWA_DECODE_BATCHED", "0") == "1"
    return _DECODE_ENABLED


def draft_enabled() -> bool:
    global _DRAFT_ENABLED
    if _DRAFT_ENABLED is None:
        _DRAFT_ENABLED = os.environ.get("VLLM_MOET_SWA_DRAFT_BATCHED", "0") == "1"
    return _DRAFT_ENABLED


def ring_enabled() -> bool:
    global _RING_ENABLED
    if _RING_ENABLED is None:
        _RING_ENABLED = os.environ.get("VLLM_MOET_EAGER_PREP_BATCHED", "0") == "1"
    return _RING_ENABLED


@triton.jit(
    do_not_specialize=[
        "num_decode_tokens",
        "num_slot_tokens",
        "num_lens",
        "num_groups",
    ]
)
def _moet_swa_decode_build_batched_kernel(
    slot_mapping_ptrs,
    is_valid_token_ptrs,
    swa_indices_ptrs,
    swa_indices_strides,
    swa_lens_ptrs,
    block_table_ptrs,
    block_table_strides,
    replay_start_ptrs,
    window_sizes,
    index_widths,
    block_sizes,
    query_start_loc_ptr,
    seq_lens_ptr,
    token_to_req_indices_ptr,
    num_decode_tokens,
    num_slot_tokens,
    num_lens,
    num_groups,
    TILE: tl.constexpr,
    TRITON_BLOCK_SIZE: tl.constexpr,
):
    g = tl.program_id(1)
    pid = tl.program_id(0)

    slot_mapping_ptr = tl.load(slot_mapping_ptrs + g).to(tl.pointer_type(tl.int64))
    is_valid_token_ptr = tl.load(is_valid_token_ptrs + g).to(tl.pointer_type(tl.int8))
    swa_indices_ptr = tl.load(swa_indices_ptrs + g).to(tl.pointer_type(tl.int32))
    swa_indices_stride = tl.load(swa_indices_strides + g)
    swa_lens_ptr = tl.load(swa_lens_ptrs + g).to(tl.pointer_type(tl.int32))
    block_table_ptr = tl.load(block_table_ptrs + g).to(tl.pointer_type(tl.int32))
    block_table_stride = tl.load(block_table_strides + g)
    replay_start_ptr = tl.load(replay_start_ptrs + g).to(tl.pointer_type(tl.int32))
    window_size = tl.load(window_sizes + g)
    index_width = tl.load(index_widths + g)
    block_size = tl.load(block_sizes + g)

    if pid >= num_decode_tokens:
        base = num_decode_tokens + (pid - num_decode_tokens) * TILE + tl.arange(0, TILE)
        sm_mask = base < num_slot_tokens
        sm = tl.load(slot_mapping_ptr + base, mask=sm_mask, other=-1)
        tl.store(is_valid_token_ptr + base, (sm >= 0).to(tl.int8), mask=sm_mask)
        tl.store(swa_lens_ptr + base, 0, mask=base < num_lens)
        return

    sm0 = tl.load(slot_mapping_ptr + pid)
    tl.store(is_valid_token_ptr + pid, (sm0 >= 0).to(tl.int8))

    req_idx = tl.load(token_to_req_indices_ptr + pid)
    req_start = tl.load(query_start_loc_ptr + req_idx)
    req_end = tl.load(query_start_loc_ptr + req_idx + 1)
    query_len = req_end - req_start
    seq_len = tl.load(seq_lens_ptr + req_idx)
    replay_start = tl.load(replay_start_ptr + req_idx)

    pos_in_query = pid - req_start
    token_pos = seq_len - query_len + pos_in_query
    end_pos = token_pos + 1

    start_pos = tl.maximum(0, end_pos - window_size)
    if replay_start >= 0:
        start_pos = tl.maximum(start_pos, replay_start)
    swa_len = tl.maximum(0, end_pos - start_pos)
    tl.store(swa_lens_ptr + pid, swa_len)

    for offset_base in range(0, index_width, TRITON_BLOCK_SIZE):
        offset = offset_base + tl.arange(0, TRITON_BLOCK_SIZE)
        pos_offset = start_pos + offset
        block_indices = pos_offset // block_size
        block_numbers = tl.load(
            block_table_ptr + req_idx * block_table_stride + block_indices,
            mask=pos_offset < end_pos,
        )
        block_offsets = pos_offset % block_size
        slot_ids = block_numbers * block_size + block_offsets
        slot_ids = tl.where(offset < swa_len, slot_ids, -1)
        tl.store(
            swa_indices_ptr + pid * swa_indices_stride + offset,
            slot_ids,
            mask=offset < index_width,
        )


def run_batched(items: list[tuple], query_start_loc, seq_lens, token_to_req_indices,
                num_decode_tokens: int, num_slot_tokens: int, num_lens: int) -> bool:
    if not items or num_decode_tokens <= 0:
        return False
    dev = query_start_loc.device
    key = tuple(
        (sm.data_ptr(), iv.data_ptr(), si.data_ptr(), si.stride(0), sl.data_ptr(),
         bt.data_ptr(), bt.stride(0), rs.data_ptr(), ws, iw, bs)
        for sm, iv, si, sl, bt, rs, ws, iw, bs in items
    )
    tbl = _TABLE_CACHE.get(key)
    if tbl is None:
        tbl = (
            torch.tensor([k[0] for k in key], dtype=torch.int64, device=dev),
            torch.tensor([k[1] for k in key], dtype=torch.int64, device=dev),
            torch.tensor([k[2] for k in key], dtype=torch.int64, device=dev),
            torch.tensor([k[3] for k in key], dtype=torch.int64, device=dev),
            torch.tensor([k[4] for k in key], dtype=torch.int64, device=dev),
            torch.tensor([k[5] for k in key], dtype=torch.int64, device=dev),
            torch.tensor([k[6] for k in key], dtype=torch.int64, device=dev),
            torch.tensor([k[7] for k in key], dtype=torch.int64, device=dev),
            torch.tensor([k[8] for k in key], dtype=torch.int32, device=dev),
            torch.tensor([k[9] for k in key], dtype=torch.int32, device=dev),
            torch.tensor([k[10] for k in key], dtype=torch.int32, device=dev),
        )
        if len(_TABLE_CACHE) > 64:
            _TABLE_CACHE.clear()
        _TABLE_CACHE[key] = tbl

    tail = max(num_slot_tokens, num_lens) - num_decode_tokens
    tail_programs = (tail + 1023) // 1024
    _moet_swa_decode_build_batched_kernel[(num_decode_tokens + tail_programs, len(items))](
        *tbl,
        query_start_loc,
        seq_lens,
        token_to_req_indices,
        num_decode_tokens,
        num_slot_tokens,
        num_lens,
        len(items),
        TILE=1024,
        TRITON_BLOCK_SIZE=1024,
    )
    return True


# ---- Batched 2..4x DSpark Drafter SWA metadata update (+ FlashInfer decode_topk_lens & decode_seq_lens) ----
# Direct tensor args (no GPU pointer-table allocation) -> 100% CUDA-graph capture-safe on first call!
@triton.jit
def _moet_swa_draft_group_body(
    slot_mapping_ptr,
    is_valid_token_ptr,
    token_to_req_ptr,
    swa_indices_ptr,
    swa_indices_stride,
    swa_lens_ptr,
    block_table_ptr,
    block_table_stride,
    fi_topk_lens_ptr,
    fi_seq_lens_ptr,
    window_size,
    index_width,
    block_size,
    query_start_loc_ptr,
    seq_lens_ptr,
    num_reqs,
    num_tokens,
    num_slot_tokens,
    pid,
    HAS_FI_LENS: tl.constexpr,
    TILE: tl.constexpr,
    TRITON_BLOCK_SIZE: tl.constexpr,
):
    if pid >= num_tokens:
        offs = num_tokens + (pid - num_tokens) * TILE + tl.arange(0, TILE)
        slots = tl.load(slot_mapping_ptr + offs, mask=offs < num_slot_tokens, other=-1)
        tl.store(is_valid_token_ptr + offs, slots >= 0, mask=offs < num_slot_tokens)
        return

    token_idx = pid
    is_valid = tl.load(slot_mapping_ptr + token_idx) >= 0
    tl.store(is_valid_token_ptr + token_idx, is_valid)

    lo = tl.full([1], 0, tl.int32)
    hi = tl.full([1], num_reqs, tl.int32)
    while tl.sum((lo < hi).to(tl.int32), 0) > 0:
        mid = (lo + hi) // 2
        end = tl.load(query_start_loc_ptr + mid + 1, mid < num_reqs, other=0x7FFFFFFF)
        right = (lo < hi) & (end <= token_idx)
        lo = tl.where(right, mid + 1, lo)
        hi = tl.where((lo < hi) & ~right, mid, hi)
    req_idx = tl.sum(tl.minimum(lo, num_reqs - 1), 0)
    tl.store(token_to_req_ptr + token_idx, req_idx)

    seq_len = tl.load(seq_lens_ptr + req_idx)
    if HAS_FI_LENS:
        tl.store(fi_seq_lens_ptr + token_idx, seq_len)

    if not is_valid:
        tl.store(swa_lens_ptr + pid, 0)
        if HAS_FI_LENS:
            tl.store(fi_topk_lens_ptr + pid, window_size)
        for i in range(0, index_width, TRITON_BLOCK_SIZE):
            offset = i + tl.arange(0, TRITON_BLOCK_SIZE)
            tl.store(
                swa_indices_ptr + pid * swa_indices_stride + offset,
                -1,
                mask=offset < index_width,
            )
        return

    query_start = tl.load(query_start_loc_ptr + req_idx)
    query_end = tl.load(query_start_loc_ptr + req_idx + 1)
    query_len = query_end - query_start
    prefix_len = seq_len - query_len
    start_pos = tl.maximum(prefix_len - window_size, 0)
    end_pos = seq_len
    swa_len = end_pos - start_pos
    tl.store(swa_lens_ptr + pid, swa_len)
    if HAS_FI_LENS:
        tl.store(fi_topk_lens_ptr + pid, tl.maximum(swa_len, window_size))

    for i in range(0, index_width, TRITON_BLOCK_SIZE):
        offset = i + tl.arange(0, TRITON_BLOCK_SIZE)
        pos_offset = start_pos + offset
        block_indices = pos_offset // block_size
        block_numbers = tl.load(
            block_table_ptr + req_idx * block_table_stride + block_indices,
            mask=pos_offset < end_pos,
        )
        block_offsets = pos_offset % block_size
        slot_ids = block_numbers * block_size + block_offsets
        slot_ids = tl.where(offset < swa_len, slot_ids, -1)
        tl.store(
            swa_indices_ptr + pid * swa_indices_stride + offset,
            slot_ids,
            mask=offset < index_width,
        )


@triton.jit(
    do_not_specialize=[
        "num_reqs",
        "num_tokens",
        "num_slot_tokens",
        "si_s0", "bt_s0", "ws0", "iw0", "bs0",
        "si_s1", "bt_s1", "ws1", "iw1", "bs1",
        "si_s2", "bt_s2", "ws2", "iw2", "bs2",
        "si_s3", "bt_s3", "ws3", "iw3", "bs3",
    ]
)
def _moet_swa_draft_build_batched_kernel(
    sm0, iv0, t2r0, si0, si_s0, sl0, bt0, bt_s0, fit0, fis0, ws0, iw0, bs0,
    sm1, iv1, t2r1, si1, si_s1, sl1, bt1, bt_s1, fit1, fis1, ws1, iw1, bs1,
    sm2, iv2, t2r2, si2, si_s2, sl2, bt2, bt_s2, fit2, fis2, ws2, iw2, bs2,
    sm3, iv3, t2r3, si3, si_s3, sl3, bt3, bt_s3, fit3, fis3, ws3, iw3, bs3,
    query_start_loc_ptr,
    seq_lens_ptr,
    num_reqs,
    num_tokens,
    num_slot_tokens,
    NUM_GROUPS: tl.constexpr,
    HAS_FI_LENS: tl.constexpr,
    TILE: tl.constexpr,
    TRITON_BLOCK_SIZE: tl.constexpr,
):
    g = tl.program_id(1)
    pid = tl.program_id(0)
    if g == 0:
        _moet_swa_draft_group_body(
            sm0, iv0, t2r0, si0, si_s0, sl0, bt0, bt_s0, fit0, fis0, ws0, iw0, bs0,
            query_start_loc_ptr, seq_lens_ptr, num_reqs, num_tokens, num_slot_tokens, pid,
            HAS_FI_LENS, TILE, TRITON_BLOCK_SIZE,
        )
    elif g == 1 and NUM_GROUPS > 1:
        _moet_swa_draft_group_body(
            sm1, iv1, t2r1, si1, si_s1, sl1, bt1, bt_s1, fit1, fis1, ws1, iw1, bs1,
            query_start_loc_ptr, seq_lens_ptr, num_reqs, num_tokens, num_slot_tokens, pid,
            HAS_FI_LENS, TILE, TRITON_BLOCK_SIZE,
        )
    elif g == 2 and NUM_GROUPS > 2:
        _moet_swa_draft_group_body(
            sm2, iv2, t2r2, si2, si_s2, sl2, bt2, bt_s2, fit2, fis2, ws2, iw2, bs2,
            query_start_loc_ptr, seq_lens_ptr, num_reqs, num_tokens, num_slot_tokens, pid,
            HAS_FI_LENS, TILE, TRITON_BLOCK_SIZE,
        )
    elif g == 3 and NUM_GROUPS > 3:
        _moet_swa_draft_group_body(
            sm3, iv3, t2r3, si3, si_s3, sl3, bt3, bt_s3, fit3, fis3, ws3, iw3, bs3,
            query_start_loc_ptr, seq_lens_ptr, num_reqs, num_tokens, num_slot_tokens, pid,
            HAS_FI_LENS, TILE, TRITON_BLOCK_SIZE,
        )


def run_draft_batched(items: list[tuple], query_start_loc, seq_lens,
                      num_reqs: int, num_tokens: int, num_slot_tokens: int) -> bool:
    """items: list of (slot_mapping, is_valid, token_to_req, swa_indices, swa_lens,
                       block_table, fi_topk_tensor_or_None, fi_seq_tensor_or_None,
                       window_size, index_width, block_size)"""
    ng = len(items)
    if not (2 <= ng <= 4) or num_tokens <= 0 or num_reqs < 1:
        return False
    has_fi = items[0][6] is not None and items[0][7] is not None
    if any((it[6] is not None and it[7] is not None) != has_fi for it in items):
        return False
    dummy = items[0][4]  # valid int32 tensor placeholder when HAS_FI_LENS=False
    padded = list(items)
    while len(padded) < 4:
        padded.append(padded[0])
    flat = []
    for sm, iv, t2r, si, sl, bt, fit, fis, ws, iw, bs in padded:
        flat.extend([
            sm, iv, t2r, si, si.stride(0), sl, bt, bt.stride(0),
            fit if has_fi else dummy, fis if has_fi else dummy,
            int(ws), int(iw), int(bs),
        ])
    tail_programs = (num_slot_tokens - num_tokens + 1023) // 1024
    _moet_swa_draft_build_batched_kernel[(num_tokens + tail_programs, ng)](
        *flat,
        query_start_loc,
        seq_lens,
        num_reqs,
        num_tokens,
        num_slot_tokens,
        NUM_GROUPS=ng,
        HAS_FI_LENS=has_fi,
        TILE=1024,
        TRITON_BLOCK_SIZE=1024,
    )
    return True


# ---- Batched 2..4x Compressor _ring_slot_mapping_kernel in 1 launch (capture-safe, zero-alloc) ----
@triton.jit
def _moet_ring_group_body(
    slot_mapping_ptr, block_table_ptr, block_table_stride, capacity,
    token_to_req_ptr, positions_ptr, num_actual_tokens, num_tokens, offsets,
):
    valid = offsets < num_actual_tokens
    req = tl.load(token_to_req_ptr + offsets, mask=valid, other=0).to(tl.int64)
    block = tl.load(block_table_ptr + req * block_table_stride, mask=valid, other=0)
    pos = tl.load(positions_ptr + offsets, mask=valid, other=0)
    slot = block.to(tl.int64) * capacity + pos % capacity
    tl.store(
        slot_mapping_ptr + offsets,
        tl.where(valid & (block != 0), slot, -1),
        mask=offsets < num_tokens,
    )


@triton.jit(
    do_not_specialize=[
        "num_actual_tokens", "num_tokens",
        "bt_s0", "cap0", "bt_s1", "cap1", "bt_s2", "cap2", "bt_s3", "cap3",
    ]
)
def _moet_ring_slot_mapping_batched_kernel(
    sm0, bt0, bt_s0, cap0,
    sm1, bt1, bt_s1, cap1,
    sm2, bt2, bt_s2, cap2,
    sm3, bt3, bt_s3, cap3,
    token_to_req_ptr,
    positions_ptr,
    num_actual_tokens,
    num_tokens,
    NUM_GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    g = tl.program_id(1)
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if g == 0:
        _moet_ring_group_body(sm0, bt0, bt_s0, cap0, token_to_req_ptr, positions_ptr, num_actual_tokens, num_tokens, offsets)
    elif g == 1 and NUM_GROUPS > 1:
        _moet_ring_group_body(sm1, bt1, bt_s1, cap1, token_to_req_ptr, positions_ptr, num_actual_tokens, num_tokens, offsets)
    elif g == 2 and NUM_GROUPS > 2:
        _moet_ring_group_body(sm2, bt2, bt_s2, cap2, token_to_req_ptr, positions_ptr, num_actual_tokens, num_tokens, offsets)
    elif g == 3 and NUM_GROUPS > 3:
        _moet_ring_group_body(sm3, bt3, bt_s3, cap3, token_to_req_ptr, positions_ptr, num_actual_tokens, num_tokens, offsets)


def run_ring_batched(items: list[tuple], token_to_req, positions,
                     num_actual_tokens: int, num_tokens: int) -> bool:
    """items: list of (slot_mapping, block_table, capacity)"""
    ng = len(items)
    if not (2 <= ng <= 4) or num_tokens <= 0:
        return False
    padded = list(items)
    while len(padded) < 4:
        padded.append(padded[0])
    flat = []
    for sm, bt, cap in padded:
        flat.extend([sm, bt, bt.stride(0), int(cap)])
    _moet_ring_slot_mapping_batched_kernel[(triton.cdiv(num_tokens, 256), ng)](
        *flat,
        token_to_req,
        positions,
        num_actual_tokens,
        num_tokens,
        NUM_GROUPS=ng,
        BLOCK=256,
    )
    return True
