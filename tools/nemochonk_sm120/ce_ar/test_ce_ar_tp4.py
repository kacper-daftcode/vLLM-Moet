#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Live 4-GPU head-to-head benchmark & exactness verification: ce_ar_sm120 vs PyNCCL on GPUs 4,5,6,7."""
from __future__ import annotations

import os
import statistics
import sys
from pathlib import Path

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ce_ar_sm120 as ce  # noqa: E402


def main():
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    cgrp = dist.new_group(backend="gloo")

    st = ce.init_tp4(dist.group.WORLD, cgrp)
    assert st is not None, "ce_ar init failed"
    if rank == 0:
        print(f"CE-AR initialized: mode={st['mode']} widths={st['widths']}, narrow={st['narrow']} wide={st['wide']}, K={ce.num_chunks()}")

    # 1. Exact correctness check vs NCCL (exact FP math + determinism across shapes)
    for M, H in [(2048, 5632), (4096, 5632), (8192, 5632), (8192, 1536)]:
        gen = torch.Generator(device=dev).manual_seed(100 + rank)
        x = torch.randn((M, H), dtype=torch.bfloat16, device=dev, generator=gen)
        # Exact reference: gather all 4 ranks and sum in exact (((r0+r1)+r2)+r3) bf16 order
        all_x = [torch.empty_like(x) for _ in range(4)]
        dist.all_gather(all_x, x)
        ref_exact = (((all_x[0] + all_x[1]) + all_x[2]) + all_x[3])

        got = ce.all_reduce(x, st)
        assert torch.equal(got, ref_exact), f"rank {rank} M={M} H={H}: BIT MISMATCH vs exact (((r0+r1)+r2)+r3)!"
        # Also verify determinism
        got2 = ce.all_reduce(x, st)
        assert torch.equal(got, got2), "NON-DETERMINISTIC!"

        # Warmup both NCCL and CE-AR
        for _ in range(3):
            y_nccl = x.clone()
            dist.all_reduce(y_nccl)
            _ = ce.all_reduce(x, st)
        torch.cuda.synchronize()
        dist.barrier()

        t_nccl, t_ce = [], []
        for _ in range(15):
            dist.barrier()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            y = x.clone()
            e0.record()
            dist.all_reduce(y)
            e1.record()
            torch.cuda.synchronize()
            t_nccl.append(e0.elapsed_time(e1))

            dist.barrier()
            e0.record()
            _ = ce.all_reduce(x, st)
            e1.record()
            torch.cuda.synchronize()
            t_ce.append(e0.elapsed_time(e1))

        if rank == 0:
            mn, mc = statistics.median(t_nccl), statistics.median(t_ce)
            mb = M * H * 2 / 1e6
            print(
                f"  [EXACT 4/4] ({M:4d} x {H:4d}, {mb:5.1f} MB): "
                f"NCCL={mn:6.3f} ms  ->  CE-AR({st['mode']}, K={ce.num_chunks()})={mc:6.3f} ms  ({mn/mc:.2f}x!)"
            )

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
