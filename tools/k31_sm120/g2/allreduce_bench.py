#!/usr/bin/env python3
"""The tensor-parallel all_reduce between the cards at prefill sizes: one process per visible card, NCCL through
torch.distributed, a [tokens, width] bf16 tensor per rank - what a served TP model does three times per layer.

    python3 allreduce_bench.py [--shapes 16384x7168,16384x3584,4096x7168,1x7168] [--reps 15] [--label TEXT]

NCCL reads its settings from the environment (NCCL_ALGO, NCCL_PROTO, NCCL_BUFFSIZE, NCCL_MIN_NCHANNELS,
NCCL_P2P_LEVEL, ...): run once per setting. Prints, per shape, the median and best time of one all_reduce on the
slowest rank, megabytes reduced per second and NCCL's bus bandwidth figure (size x 2(n-1)/n / time). Needs GPUs.
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def worker(rank: int, world: int, init: str, shapes: list, reps: int, queue) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=init, world_size=world, rank=rank)
    out = []
    for tokens, width in shapes:
        x = torch.randn((tokens, width), device="cuda", dtype=torch.bfloat16)
        for _ in range(3):
            dist.all_reduce(x)
        torch.cuda.synchronize()
        dist.barrier()
        times = []
        for _ in range(reps):
            x.normal_()
            torch.cuda.synchronize()
            dist.barrier()
            t0 = time.perf_counter()
            dist.all_reduce(x)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        out.append((sorted(times)[len(times) // 2], min(times), bool(torch.isfinite(x.float()).all())))
    queue.put((rank, out))
    dist.destroy_process_group()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default="16384x7168,16384x3584,4096x7168,1x7168")
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--label", default="")
    args = ap.parse_args()
    world = torch.cuda.device_count()
    if world < 2:
        print(f"{world} visible card(s): nothing to reduce between")
        return 2
    shapes = [tuple(int(v) for v in s.split("x")) for s in args.shapes.split(",") if s]
    init = "file://" + os.path.join(tempfile.mkdtemp(), "group")
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    procs = [ctx.Process(target=worker, args=(r, world, init, shapes, args.reps, queue)) for r in range(world)]
    for p in procs:
        p.start()
    results = dict(queue.get(timeout=600) for _ in procs)
    for p in procs:
        p.join(timeout=60)
    settings = " ".join(f"{k}={v}" for k, v in sorted(os.environ.items()) if k.startswith("NCCL_")) or "NCCL defaults"
    print(f"[{args.label or settings}] {world} cards; {settings}")
    for i, (tokens, width) in enumerate(shapes):
        med = max(results[r][i][0] for r in range(world))
        best = max(results[r][i][1] for r in range(world))
        ok = all(results[r][i][2] for r in range(world))
        mb = tokens * width * 2 / 1e6
        print(f"  [{tokens} x {width}] bf16 = {mb:7.1f} MB: {1e3 * med:7.2f} ms median, {1e3 * best:7.2f} ms best = "
              f"{mb / med / 1e3:5.1f} GB/s reduced, bus {mb * 2 * (world - 1) / world / med / 1e3:5.1f} GB/s; finite {ok}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
