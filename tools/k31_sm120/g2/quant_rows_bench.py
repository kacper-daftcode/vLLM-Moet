#!/usr/bin/env python3
"""The MXFP8 rows quantizer of b12x at decode sizes on one GPU: the device time and the wall time of one launch,
with the library as installed and, with --no-cluster, with the `cluster=(1, 1, 1)` argument removed from its launch
(the only launch-level difference to the neighbouring kernels of the decode chain, which take a fifth of its time
for comparable work).

    python3 quant_rows_bench.py [--no-cluster] [--tokens 1,8] [--launches 2000]

--no-cluster edits the installed mxfp8_rows.py of THIS container before importing it (run it in a throw-away
container) and must have a compile cache of its own (B12X_COMPILE_CACHE_DIR), or the cached program of the stock
launch is reused. Prints per token count the kernel's mean device time (torch.profiler) and the mean wall time of a
launch followed by a synchronisation, and checks the quantized bytes against a first run's.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time

import torch

HID = 3584


def patch_installed() -> str:
    import importlib.util

    spec = importlib.util.find_spec("flashinfer")
    path = spec.submodule_search_locations[0] + "/experimental/b12x/_lib/quant/mxfp8_rows.py"
    text = open(path).read()
    anchor = "            block=[self._threads, 1, 1],\n            cluster=(1, 1, 1),\n"
    if text.count(anchor) != 1:
        raise SystemExit(f"{path}: the launch's cluster argument was not found once ({text.count(anchor)})")
    open(path, "w").write(text.replace(anchor, "            block=[self._threads, 1, 1],\n"))
    return path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-cluster", action="store_true")
    ap.add_argument("--tokens", default="1,8")
    ap.add_argument("--launches", type=int, default=2000)
    args = ap.parse_args()
    if args.no_cluster:
        print(f"patched: {patch_installed()}", flush=True)
    import torch.profiler as TP
    from b12x._lib.quant.mxfp8_rows import quantize_mxfp8_rows_cute

    dev = torch.device("cuda", 0)
    g = torch.Generator(device="cpu").manual_seed(5)
    for T in [int(t) for t in args.tokens.split(",") if t]:
        a = (torch.randn((T, HID), generator=g) * 0.7).to(torch.bfloat16).to(dev)
        values = torch.zeros((T, HID), dtype=torch.uint8, device=dev)
        scale_rows = torch.zeros((T, HID // 32), dtype=torch.uint8, device=dev)
        scale_mma = torch.zeros((max(512, ((HID // 32 + 3) // 4) * 512),), dtype=torch.uint8, device=dev)
        run = lambda: quantize_mxfp8_rows_cute(a, values, scale_rows, scale_mma, expected_m=T)  # noqa: E731
        for _ in range(20):
            run()
        torch.cuda.synchronize()
        digest = hashlib.sha256(values.cpu().numpy().tobytes() + scale_rows.cpu().numpy().tobytes()).hexdigest()[:16]
        t0 = time.perf_counter()
        for _ in range(args.launches):
            run()
            torch.cuda.synchronize()
        wall = (time.perf_counter() - t0) / args.launches
        with TP.profile(activities=[TP.ProfilerActivity.CPU, TP.ProfilerActivity.CUDA]) as prof:
            for _ in range(args.launches):
                run()
            torch.cuda.synchronize()
        rows = [(e.key, e.count, getattr(e, "self_device_time_total", 0.0)) for e in prof.key_averages()
                if "cuda" in str(getattr(e, "device_type", "")).lower() and getattr(e, "self_device_time_total", 0.0) > 0]
        rows.sort(key=lambda r: -r[2])
        name, count, devt = rows[0] if rows else ("no kernel seen", 1, 0.0)
        print(f"[{'no cluster' if args.no_cluster else 'stock'}] {T} tokens x {HID}: kernel {devt / count:6.2f} us device time per launch "
              f"({count} launches of {name[:70]}), {1e6 * wall:6.2f} us wall per launch + synchronisation; bytes {digest}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
