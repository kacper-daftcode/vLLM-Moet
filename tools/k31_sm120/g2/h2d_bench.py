#!/usr/bin/env python3
"""Host-to-card throughput of streaming expert payloads: page-locked host memory -> one GPU, in pieces of the sizes
a streamed prefill moves (one expert's rank slice, a round of experts, a large block).

A prefill fragment of 4096 tokens routes to nearly every expert of a layer; the experts that are not resident on
the cards are copied from host memory into a working pool before the layer's second pass. What that costs per
gigabyte is a property of the link (PCIe width and generation), of the host's memory bandwidth and of the piece
size - this script measures it on the visible card:

    python3 h2d_bench.py [--gib 8] [--pieces 1548288,24772608,198180864,1073741824] [--reps 3] [--start-at EPOCH]

For each piece size: the pool of --gib GiB is copied piece by piece into one device buffer (non-blocking copies on
the default stream, one synchronize at the end); GB/s = bytes / wall time, best of --reps. --start-at puts every
piece size's measurement on a wall-clock schedule, so that processes on several cards measure at the same time.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time

import torch


def link(index: int) -> str:
    try:
        out = subprocess.run(["nvidia-smi", "-i", str(index), "--query-gpu=name,pci.bus_id,pcie.link.gen.current,pcie.link.width.current",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.strip()
        return out or "?"
    except Exception as ex:  # noqa: BLE001
        return f"? ({type(ex).__name__})"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gib", type=float, default=8.0)
    ap.add_argument("--pieces", default="1548288,24772608,198180864,1073741824",
                    help="bytes: one K=3 expert slice of a TP8 rank, 16 of them, 128 of them, 1 GiB")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--start-at", type=float, default=0.0)
    ap.add_argument("--slot-s", type=float, default=12.0, help="with --start-at: piece size k is measured from start + k slots")
    args = ap.parse_args()
    dev = torch.device("cuda")
    total = int(args.gib * (1 << 30))
    host = torch.empty(total, dtype=torch.uint8, pin_memory=True)
    host.random_(0, 256)                       # touches every page
    print(f"card: {link(0)} (link read idle, before the copies); pool {total / 2**30:.1f} GiB page-locked", flush=True)
    results = []
    for k, piece in enumerate(int(p) for p in args.pieces.split(",")):
        piece = min(piece, total)
        n = total // piece
        dst = torch.empty(piece, dtype=torch.uint8, device=dev)
        dst.copy_(host[:piece])
        torch.cuda.synchronize()
        if args.start_at:
            late = time.time() - (args.start_at + k * args.slot_s)
            if late > 0:
                print(f"  (this size started {late:.1f} s after its slot: not simultaneous with the other cards)", flush=True)
            time.sleep(max(0.0, -late))
        best = float("inf")
        for _ in range(args.reps):
            t0 = time.perf_counter()
            for i in range(n):
                dst.copy_(host[i * piece:(i + 1) * piece], non_blocking=True)
            torch.cuda.synchronize()
            best = min(best, time.perf_counter() - t0)
        rate = n * piece / best / 1e9
        results.append(rate)
        print(f"  pieces of {piece / 1e6:9.2f} MB x {n:6d}: {rate:6.2f} GB/s ({best / n * 1e6:9.1f} us per piece)", flush=True)
        del dst
    print(f"card after the copies: {link(0)}", flush=True)
    print(f"H2D best {max(results):.2f} GB/s, at one-expert pieces {results[0]:.2f} GB/s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
