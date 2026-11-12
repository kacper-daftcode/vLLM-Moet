"""The decode step's request pattern through the host tier of the Kimi-K3.1-Pro hybrid, on real expert slices, for
several TP ranks at once. No GPU: the caller plays the publish and wait kernels (cpu_tier.HostTier).

    python bench_tier_pattern.py --store <store dir> --ranks 0,1,2,3 [--layer 1] [--records 256] [--tier-layers 92]
        [--hit 0.90] [--m 1,2,3] [--tokens 1] [--gap-us 300] [--secs 4] [--ccds-per-rank 2] [--pool-threads 14]
        [--t-gpu-moe 33] [--json out.json]

Every rank runs in its own process: its dispatcher and kernel pool on its CCDs (cpu_tier.rank_cpus), `--records`
real slices of one layer in an arena on its NUMA node, a tier of `--tier-layers` mailboxes (the dispatcher polls
all of them, as in serving). The processes start their measurement at the same instant. One "step" = one request
per tier layer; a request's distinct missing experts m come from Binomial(16, 1 - hit) (`--hit`) or cycle through
`--m`; each of them is computed for `--tokens` tokens. The experts are visited in a shuffled cycle through the
records, so a record is in no cache when its turn comes. Between a request's ack and the next request the caller
spins for `--gap-us` (the GPU's work between two layers).

Measured per request, from the mailbox's own timestamps (CLOCK_MONOTONIC on the host): poll = publish -> the
dispatcher sees it; serve = seen -> rows complete. Reported per rank and per m: the median, p10 and p90 of serve,
the median of poll, and a least-squares line serve = a + b * m (b = one expert, a = the request's fixed host cost).
`--t-gpu-moe` only labels a derived line: the sum over a step's layers of max(t_gpu_moe, poll + serve) - the model's
MoE time per step with this host-side measurement in it; the GPU's own part of the handshake is not in it.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "..", "cpu_moe"))


def child(args) -> int:
    import k31_mxfp4 as K
    from cpu_tier import ExpertStore, HostTier, host_lib, rank_cpus
    from test_cpu_moe_k31 import hidden

    rank = args.child
    H = host_lib(args.tp)
    cpus = rank_cpus(rank, args.ccds_per_rank, pool_threads=args.pool_threads, smt_offset=args.smt_offset)
    os.sched_setaffinity(0, {cpus["main_cpu"]})
    os.environ.setdefault("MOE_B12X_POOL_SPIN_US", str(args.spin_us))
    os.environ.setdefault("MOE_B12X_POOL_SPIN_HOT", str(args.spin_hot))
    node = H.lib.cpu_tier_node_of_cpu(cpus["pool"][0])
    n_exp, n_rec, TL = K.E_PER_LAYER, args.records, args.tier_layers
    mask = np.zeros((1, n_exp), dtype=np.uint8)
    mask[0, :n_rec] = 1
    store = ExpertStore(args.store, rank, [args.layer], n_experts=n_exp, mask=mask, nthreads=8, lib=H, cpus=cpus["pool"],
                        numa_node=node)
    tier = HostTier(H, TL, n_exp, **cpus)
    store.attach(tier, tier_layers=[0] * TL)
    rng = np.random.default_rng(100 + rank)
    T = max(1, args.tokens)
    aq, as_ = H.kernel.rows_quant(hidden(T, rng, "realistic"), zero_byte=0)
    tier.start()
    order = rng.permutation(n_rec)
    cursor = 0
    fixed_m = [int(x) for x in args.m.split(",")] if args.m else None
    p_miss = 1.0 - args.hit
    gap_ns = args.gap_us * 1000
    # warm-up: the pool awake, every layer's mailbox touched
    for l in range(TL):
        tier.request(l, [(0, int(order[l % n_rec]), 0.1)], aq, as_)
    tier.pool_stats(reset=True)
    while time.monotonic_ns() < args.start_at:
        pass
    t_end = time.monotonic_ns() + int(args.secs * 1e9)
    rows = []        # (m, poll ns, serve ns)
    step_sums = []   # per step: sum over the layers of poll + serve; and of max(t_gpu_moe, poll + serve)
    floor_ns = args.t_gpu_moe * 1000
    k = 0
    while time.monotonic_ns() < t_end:
        s_wait = s_model = 0
        for l in range(TL):
            if fixed_m is not None:
                m = fixed_m[k % len(fixed_m)]
                k += 1
            else:
                m = int(rng.binomial(K.TOPK, p_miss))
            if m == 0:
                s_model += floor_ns
                continue
            ex = [int(order[(cursor + i) % n_rec]) for i in range(m)]
            cursor = (cursor + m) % n_rec
            pairs = [(t, e, 0.1) for e in ex for t in range(T)]
            seq = tier.post(l, pairs, aq, as_)
            st = tier.wait(l, seq)
            assert st == 0, st
            R, A = tier.reqs[l], tier.acks[l]
            poll, serve = int(A.t_seen_ns) - int(R.t_publish_ns), int(A.t_done_ns) - int(A.t_seen_ns)
            rows.append((m, poll, serve))
            s_wait += poll + serve
            s_model += max(floor_ns, poll + serve)
            t_next = int(A.t_done_ns) + gap_ns
            while time.monotonic_ns() < t_next:
                pass
        step_sums.append((s_wait, s_model))
    st = tier.pool_stats(reset=True)
    tier.close()
    arr = np.array(rows, dtype=np.int64).reshape(-1, 3)
    per_m = {}
    for m in sorted(set(arr[:, 0].tolist())):
        sel = arr[arr[:, 0] == m]
        per_m[int(m)] = dict(n=int(len(sel)), serve_med=float(np.median(sel[:, 2])) / 1e3, serve_p10=float(np.percentile(sel[:, 2], 10)) / 1e3,
                             serve_p90=float(np.percentile(sel[:, 2], 90)) / 1e3, poll_med=float(np.median(sel[:, 1])) / 1e3,
                             poll_p90=float(np.percentile(sel[:, 1], 90)) / 1e3)
    fit = None
    if len(per_m) >= 2:
        b, a = np.polyfit(arr[:, 0].astype(np.float64), arr[:, 2].astype(np.float64) / 1e3, 1)
        fit = dict(a=float(a), b=float(b))
    ss = np.array(step_sums, dtype=np.float64).reshape(-1, 2) / 1e6
    cyc = np.array([st["cyc_prepare"], st["cyc_fc1"], st["cyc_act"], st["cyc_fc2"]], dtype=np.float64)
    out = dict(rank=rank, node=int(node), cpus=cpus, requests=int(len(arr)), steps=int(len(ss)), per_m=per_m, fit=fit,
               step_wait_ms=float(np.median(ss[:, 0])) if len(ss) else None,
               step_model_ms=float(np.median(ss[:, 1])) if len(ss) else None,
               misses_per_step=float(arr[:, 0].sum() / max(1, len(ss))),
               kernel_split=[float(x) for x in (cyc / max(1.0, cyc.sum()))],
               fc2_general=float(st["fc2_general"] / max(1, st["fc2_blocks"])))
    print("RESULT " + json.dumps(out), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--ranks", default="0")
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--layer", type=int, default=1, help="the model layer whose records are used")
    ap.add_argument("--records", type=int, default=256)
    ap.add_argument("--tier-layers", type=int, default=92)
    ap.add_argument("--hit", type=float, default=0.90)
    ap.add_argument("--m", default="", help="fixed misses per request, cycled (instead of --hit)")
    ap.add_argument("--tokens", type=int, default=1, help="tokens per missing expert")
    ap.add_argument("--gap-us", type=int, default=300)
    ap.add_argument("--secs", type=float, default=4.0)
    ap.add_argument("--ccds-per-rank", type=int, default=2)
    ap.add_argument("--pool-threads", type=int, default=None)
    ap.add_argument("--smt-offset", type=int, default=0)
    ap.add_argument("--spin-us", type=int, default=5000)
    ap.add_argument("--spin-hot", type=int, default=1)
    ap.add_argument("--t-gpu-moe", type=int, default=33, help="us; the floor of a layer in the derived model line")
    ap.add_argument("--json", default="")
    ap.add_argument("--child", type=int, default=-1, help=argparse.SUPPRESS)
    ap.add_argument("--start-at", type=int, default=0, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.child >= 0:
        return child(args)
    ranks = [int(x) for x in args.ranks.split(",")]
    start_at = time.monotonic_ns() + int((6.0 + 0.5 * len(ranks)) * 1e9)
    procs = []
    for r in ranks:
        cmd = [sys.executable, os.path.abspath(__file__)] + sys.argv[1:] + ["--child", str(r), "--start-at", str(start_at)]
        procs.append(subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
    results, failed = [], False
    for r, p in zip(ranks, procs):
        so, se = p.communicate()
        line = next((x for x in so.splitlines() if x.startswith("RESULT ")), None)
        if p.returncode != 0 or line is None:
            failed = True
            print(f"rank {r}: failed (rc {p.returncode})\n{se[-2000:]}", flush=True)
            continue
        results.append(json.loads(line[7:]))
    mode = f"m cycling {args.m}" if args.m else f"hit rate {args.hit:.2f}"
    print(f"TP{args.tp}, {len(ranks)} rank(s) at once, {args.ccds_per_rank} CCD(s) per rank, {args.tier_layers} tier layers, {args.records} "
          f"records of layer {args.layer} per rank, {mode}, {args.tokens} token(s) per expert, gap {args.gap_us} us, {args.secs:.0f} s")
    for R in results:
        c = R["cpus"]
        print(f"rank {R['rank']} (node {R['node']}, pool {len(c['pool'])} threads on CPUs {c['pool'][0]}-{c['pool'][-1]}, dispatcher "
              f"{c['dispatcher_cpu']}): {R['requests']} requests in {R['steps']} steps, {R['misses_per_step']:.0f} missing experts per step")
        for m, s in sorted(R["per_m"].items(), key=lambda kv: int(kv[0])):
            print(f"    m {int(m):2d}: serve {s['serve_med']:7.1f} us (p10 {s['serve_p10']:.1f}, p90 {s['serve_p90']:.1f}) = "
                  f"{s['serve_med'] / int(m):6.1f} us per expert; poll {s['poll_med']:.2f} us (p90 {s['poll_p90']:.2f}); n {s['n']}")
        if R["fit"]:
            print(f"    serve = {R['fit']['a']:.1f} + {R['fit']['b']:.1f} x m us (least squares over the requests)")
        if R["step_wait_ms"] is not None and not args.m:
            print(f"    per step: poll + serve summed over the layers {R['step_wait_ms']:.2f} ms; with a {args.t_gpu_moe} us floor per "
                  f"layer (the model's GPU MoE time) {R['step_model_ms']:.2f} ms")
        ks = R["kernel_split"]
        print(f"    kernel time of worker 0: prepare {100 * ks[0]:.0f} % FC1 {100 * ks[1]:.0f} % activation {100 * ks[2]:.0f} % FC2 "
              f"{100 * ks[3]:.0f} %; FC2 general path {100 * R['fc2_general']:.1f} %")
    if results and all(R["fit"] for R in results):
        worst = max(results, key=lambda R: R["fit"]["b"])
        print(f"slowest rank: {worst['rank']} at {worst['fit']['b']:.1f} us per expert + {worst['fit']['a']:.1f} us per request")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(dict(args=vars(args), results=results), f, indent=1)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
