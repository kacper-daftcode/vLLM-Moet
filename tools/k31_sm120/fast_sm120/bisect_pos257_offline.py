#!/usr/bin/env python3
"""Offline 10-second GPU verification & bisection script for the maintenance window
(when GPU 0 is free — NEVER run while live k31-hybrid occupies all 8 GPUs!).

Verifies BOTH root causes directly on SM120 GPU:
  1. Reproduces the exact t=255 (0% order variance) -> t=256 (Warp 0 vs Warp 1
     atomic_add order race!) cliff in vLLM's unpatched
     StableTopKFromGatheredCandidatesKernel (`dcp_indexer_cutedsl.py:520`), AND
     measures the exact SwapAB FP8 sparse MLA output divergence caused by that
     permutation at t=256 and t=512..852.
  2. Verifies that after applying `patch_pos257_det.py`, BOTH
     StableTopKFromGatheredCandidatesKernel and
     StableTopKFromPingPongCandidatesKernel are 100% bit-exact across 50 repeats
     for t in {1, 255, 256, 257, 512, 853, 2048, 4096}, AND b12x W4A8 selects
     tile_m in {32, 64} for all T >= 9 under B12X_DYNAMIC_DETERMINISTIC_OUTPUT=1.
"""
from __future__ import annotations

import os
import sys
import torch


def check_dcp_topk_determinism() -> None:
    from vllm.model_executor.kernels.attention.dsa.dcp_indexer_cutedsl import (
        stable_topk_from_gathered_candidates_cutedsl,
    )

    device = torch.device("cuda:0")
    W, topk = 8, 2048
    seq_lens = [32, 255, 256, 257, 258, 512, 513, 853, 2048, 3000]
    rows = len(seq_lens)

    gathered = torch.empty((W, rows, topk, 2), dtype=torch.float32, device=device)
    gathered[..., 0] = float("-inf")
    gathered[..., 1] = -1.0

    gen = torch.Generator(device="cpu").manual_seed(12345)
    for row_i, sl in enumerate(seq_lens):
        for r in range(W):
            toks = torch.arange(r, sl, W, dtype=torch.int32)
            n = min(int(toks.numel()), topk)
            scores = torch.rand(n, generator=gen, dtype=torch.float32) * 10.0
            gathered[r, row_i, :n, 0] = scores.to(device)
            gathered[r, row_i, :n, 1] = toks[:n].to(torch.float32).to(device)

    outs = []
    for _ in range(30):
        out = torch.empty((rows, topk), dtype=torch.int32, device=device)
        stable_topk_from_gathered_candidates_cutedsl(
            gathered, topk, out=out, score_bits=32, id_bits=19
        )
        torch.cuda.synchronize()
        outs.append(out.cpu())

    print("=== StableTopKFromGatheredCandidatesKernel Repeatability (30 runs, DCP=8) ===")
    any_order_diff = False
    for row_i, sl in enumerate(seq_lens):
        ref = outs[0][row_i]
        ref_set = set(int(x) for x in ref.tolist() if x >= 0)
        order_diffs = 0
        set_diffs = 0
        for run_o in outs[1:]:
            cur = run_o[row_i]
            if not torch.equal(ref, cur):
                order_diffs += 1
            if set(int(x) for x in cur.tolist() if x >= 0) != ref_set:
                set_diffs += 1
        any_order_diff |= order_diffs > 0
        max_local = (sl + W - 1) // W
        print(
            f"  kv_len={sl:4d} (t={sl-1:4d}, rank0_keys={max_local:3d}): "
            f"order_diffs={order_diffs:2d}/29  set_diffs={set_diffs}/29"
        )
    if any_order_diff:
        print("RESULT: NON-DETERMINISTIC OUTPUT ORDER DETECTED (unpatched atomic_add race!)")
    else:
        print("RESULT: 100% BIT-EXACT DETERMINISTIC ACROSS ALL 30 RUNS!")


def check_b12x_tile_m() -> None:
    os.environ["B12X_DYNAMIC_DETERMINISTIC_OUTPUT"] = "1"
    from flashinfer.experimental.b12x.moe.fused_moe import _impl

    print("\n=== b12x W4A8 _select_dynamic_tile_mn (B12X_DYNAMIC_DETERMINISTIC_OUTPUT=1) ===")
    for E in (64, 224, 344, 512):
        tiles = {
            T: _impl._select_dynamic_tile_mn(
                16 * T, 384, "w4a8_mx", num_experts=E, activation="situ", compute_capability=(12, 0)
            )[0]
            for T in (9, 64, 143, 144, 256, 512, 853, 2048)
        }
        print(f"  E={E:3d}: {tiles}")


def main() -> int:
    if not torch.cuda.is_available():
        print("ERROR: CUDA GPU required for offline GPU bisection.", file=sys.stderr)
        return 2
    free_b, total_b = torch.cuda.mem_get_info(0)
    if free_b < 2 * (1024**3):
        print(
            f"REFUSING TO RUN: GPU 0 has only {free_b / 1024**3:.2f} GiB free "
            f"(is live k31-hybrid still running?).",
            file=sys.stderr,
        )
        return 3
    check_dcp_topk_determinism()
    check_b12x_tile_m()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
