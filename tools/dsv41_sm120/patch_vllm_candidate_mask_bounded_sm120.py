#!/usr/bin/env python3
"""Step 54: Bounded DSA candidate-block masking in candidate_blocks.py (VLLM_MOET_CANDIDATE_MASK_BOUNDED=1, default 0).

Restricts _candidate_flags_kernel zeroing and _mask_candidates_kernel masking to [0, min(end, width)) with a 32-CTA
persistent tile grid per row instead of sweeping the full max_model_len columns; bit-exact for every column read by
downstream top-k kernels.

Usage: python3 patch_vllm_candidate_mask_bounded_sm120.py [--check]   (idempotent)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

CB = Path("/usr/local/lib/python3.12/dist-packages/vllm/model_executor/kernels/attention/dsa/candidate_blocks.py")

OLD = """def apply_candidate_mask(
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
    )"""

NEW = """@triton.jit(do_not_specialize=["width", "nblocks"])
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
    )"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    s = CB.read_text()
    if NEW in s:
        print("step 54 bounded candidate mask: OK")
        return 0
    if a.check:
        raise SystemExit(f"{CB}: not patched")
    if s.count(OLD) != 1:
        raise SystemExit(f"{CB}: anchor found {s.count(OLD)} times (expected 1)")
    out = s.replace(OLD, NEW, 1)
    compile(out, str(CB), "exec")
    CB.write_text(out)
    print("step 54 bounded candidate mask: patched")
    return 0


if __name__ == "__main__":
    sys.exit(main())
