"""The Kimi-K3.1-Pro CPU expert kernel on REAL expert slices: the cost of one expert of one token on one CCD.

    K31_MODEL_DIR=<checkpoint dir> python bench_real_records_k31.py [--tp 8] [--layer 1] [--rank 0] [--records 256]
        [--cpus 122-127] [--main-cpu 120] [--per-job 1,2] [--m 1,2] [--gap-us 0,300] [--secs 2] [--spin-hot 1]
        [--prefetch 1]

`--records` distinct expert slices of one layer and rank go into a THP-advised arena (the shape of the pinned
store) and are visited in a shuffled cycle, so that a slice is not in any cache when its turn comes (256 x 2.2 MB =
561 MB against 32 MB of L3 per CCD): the decode step's situation, where a missing expert comes from DRAM. A job =
`--per-job` experts with `--m` tokens each; `--gap-us` = a busy wait of the calling thread between jobs (the GPU's
work between two layers' requests; 0 = back to back). Per variant: us per job and per expert (wall, median / p10 /
p90), worker 0's time inside the kernel per expert and its split (prepare / FC1 / activation / FC2), the bytes per
second the pool streams, the FC2 general-path share. The pool's idle policy and prefetch are the DeepSeek-V4.1
kernel's knobs (MOE_B12X_POOL_SPIN_US / _SPIN_HOT / MOE_B12X_PREFETCH / _PREFETCH_HINT), set here per variant.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import k31_b12x as B  # noqa: E402
import k31_mxfp4 as K  # noqa: E402
from test_cpu_moe_k31 import hidden, parse_cpus  # noqa: E402


def tsc_ghz() -> float:
    if os.environ.get("K31_TSC_GHZ"):
        return float(os.environ["K31_TSC_GHZ"])
    with open("/proc/cpuinfo") as f:
        for line in f:
            if line.startswith("bogomips"):
                return float(line.split(":")[1]) / 2000.0
    return 3.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--records", type=int, default=256)
    ap.add_argument("--cpus", default="122-127")
    ap.add_argument("--main-cpu", type=int, default=120)
    ap.add_argument("--per-job", default="1,2")
    ap.add_argument("--m", default="1")
    ap.add_argument("--gap-us", default="0,300")
    ap.add_argument("--secs", type=float, default=2.0)
    ap.add_argument("--spin-hot", default="1", help="MOE_B12X_POOL_SPIN_HOT values to run (0 pause, 1 ALU spin, 2 + a DRAM stream)")
    ap.add_argument("--spin-us", type=int, default=5000)
    ap.add_argument("--prefetch", default="1", help="MOE_B12X_PREFETCH values to run (rows ahead; 0 = off)")
    ap.add_argument("--prefetch-hint", type=int, default=1)
    args = ap.parse_args()
    cpus = parse_cpus(args.cpus)
    os.sched_setaffinity(0, {args.main_cpu})
    L = B.load(args.tp)
    ghz = tsc_ghz()
    rng = np.random.default_rng(5)
    t0 = time.perf_counter()
    arena = B.RecordArena(L, args.records)
    for i in range(args.records):
        arena.slot(i)[:] = K.record_from_checkpoint(args.layer, i, args.rank, args.tp)
    T = 8
    aq, as_ = L.rows_quant(hidden(T, rng, "realistic"), zero_byte=0)
    print(f"TP{args.tp}: {args.records} real slices of layer {args.layer} rank {args.rank} ({arena.nbytes / 2**20:.0f} MiB, record "
          f"{L.RECORD_BYTES:,} B) loaded in {time.perf_counter() - t0:.1f} s; pool {len(cpus)} threads on CPUs {args.cpus}, main thread "
          f"on {args.main_cpu}; TSC {ghz:.3f} GHz", flush=True)
    out = np.zeros((64, L.N2), dtype=np.uint16)
    for prefetch in [int(x) for x in args.prefetch.split(",")]:
        for spin_hot in [int(x) for x in args.spin_hot.split(",")]:
            os.environ["MOE_B12X_PREFETCH"] = str(prefetch)
            os.environ["MOE_B12X_PREFETCH_HINT"] = str(args.prefetch_hint)
            os.environ["MOE_B12X_POOL_SPIN_US"] = str(args.spin_us)
            os.environ["MOE_B12X_POOL_SPIN_HOT"] = str(spin_hot)
            pool = B.Pool(L, cpus)
            for m in [int(x) for x in args.m.split(",")]:
                for per_job in [int(x) for x in args.per_job.split(",")]:
                    order = rng.permutation(args.records)
                    n_jobs = args.records // per_job
                    plans = []
                    for j in range(n_jobs):
                        slots = [int(s) for s in order[j * per_job:(j + 1) * per_job]]
                        tok = [int(t) for _ in slots for t in rng.permutation(T)[:m]]
                        plans.append(pool.plan([arena.ptr(s) for s in slots], [m] * per_job, tok, [0.1] * (m * per_job),
                                               list(range(m * per_job))))
                    for gap_us in [int(x) for x in args.gap_us.split(",")]:
                        gap_ns = gap_us * 1000
                        for p in plans[:8]:   # warm-up (threads awake, tables hot)
                            pool.run(p, aq, as_, out)
                        pool.stats(reset=True)
                        times = []
                        t_end = time.perf_counter() + args.secs
                        j = 0
                        while time.perf_counter() < t_end:
                            p = plans[j % n_jobs]
                            j += 1
                            a = time.perf_counter_ns()
                            pool.run(p, aq, as_, out)
                            b = time.perf_counter_ns()
                            times.append(b - a)
                            if gap_ns:
                                while time.perf_counter_ns() - b < gap_ns:
                                    pass
                        st = pool.stats(reset=True)
                        us = np.asarray(times, dtype=np.float64) / 1e3
                        n_exp = len(times) * per_job
                        cyc = np.array([st["cyc_prepare"], st["cyc_fc1"], st["cyc_act"], st["cyc_fc2"]], dtype=np.float64)
                        in_kernel = cyc.sum() / ghz / 1e3 / n_exp
                        med = float(np.median(us))
                        print(f"  prefetch {prefetch} spin-hot {spin_hot} m {m} per-job {per_job} gap {gap_us:4d} us: "
                              f"{med:6.1f} us per job (p10 {np.percentile(us, 10):.1f}, p90 {np.percentile(us, 90):.1f}, mean {us.mean():.1f}) = "
                              f"{med / per_job:6.1f} us per expert; in-kernel {in_kernel:5.1f} us per expert "
                              f"(prepare {100 * cyc[0] / cyc.sum():.0f} % FC1 {100 * cyc[1] / cyc.sum():.0f} % act {100 * cyc[2] / cyc.sum():.0f} % "
                              f"FC2 {100 * cyc[3] / cyc.sum():.0f} %); {L.RECORD_BYTES * per_job / med / 1e3:5.1f} GB/s; "
                              f"FC2 general {100.0 * st['fc2_general'] / max(1, st['fc2_blocks']):.1f} %; {len(times)} jobs", flush=True)
            pool.close()
    arena.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
