"""Placement and promote-on-miss policies of a Kimi-K3.1-Pro hybrid on its routing traces (collect_routes.py's
routes.npz): pair hit rate, CPU experts per step, promotions per step and a decode-step estimate - for a slot budget
of `--static` frequency-placed experts plus `--spare` LRU slots per layer (896 experts, 92 MoE layers, top-16).

    python promo_sim.py --routes routes.npz [--static 100] [--spare 230,250] [--policies 0,1:12] [--caps 4]
                        [--streams 1] [--k 0] [--chunk 4096]
    python promo_sim.py --synthetic 12        # a made-up routing model: tests this tool, says nothing about the model

The simulation core is the DeepSeek-V4.1 hybrid's (tools/dsv41_5090/routing/promo_sim_core.c, geometry-free), run
one layer at a time so that the step estimate sees every layer's misses:

    step = t_gpu_other + sum over layers of max(t_gpu_moe, handshake + misses x t_expert + extra tokens x t_extra)

(a layer without a miss costs the GPU's own MoE time; one with misses waits for the CPU tier's slowest rank).
Defaults of the time terms, and what stands behind each:
  t_expert 42 us     measured through the host tier (cpu_tier/bench_tier_pattern.py: the decode pattern over 92
                     mailboxes, 14 pool threads on two CCDs of an EPYC 9555 per TP8 rank, four ranks at once on one
                     socket): a layer's request takes 10-11 + 38-42 us x its missing experts; the step waits for
                     the slowest rank. Not a quiet-host figure, and not yet with all eight ranks at once
  t_extra 30 us      measured for one rank alone in that layout: a further token of the same expert adds 25-32 us
  handshake 28 us    the fixed cost of a layer with a miss: 13 us MEASURED on the host (the request's fixed part
                     and the dispatcher's poll over 92 mailboxes) + 15 us ASSUMED for the GPU side (publish, the
                     wait kernel, the injection) - the DeepSeek-V4.1 hybrid's profile leaves about that much
  t_gpu_moe 33 us    after the DeepSeek-V4.1 hybrid's 31 us of GPU work between the router and the top-k sum; not
                     measured for Kimi-K3.1 (top-16, TP8)
  t_gpu_other 17 ms  an ASSUMPTION until a Kimi-K3.1 step is measured on the cards
The split of the sequences is the V4.1 tools': within each kind the even ones give the frequencies for the static
placement, the odd ones' decode positions are the test stream.
"""
from __future__ import annotations

import argparse
import ctypes
import os
import subprocess
import sys

import numpy as np

E, L, K = 896, 92, 16
EXPERT_MB = 17.547264          # one expert's MXFP4 bytes (all TP slices)
HERE = os.path.dirname(os.path.abspath(__file__))
CORE_SRC = os.path.join(HERE, "..", "..", "dsv41_5090", "routing", "promo_sim_core.c")


def load_core():
    so = os.path.join(HERE, "libpromo_sim_core.so")
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(CORE_SRC):
        subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-o", so, CORE_SRC])
    lib = ctypes.CDLL(so)
    lib.promo_sim.restype = ctypes.c_int
    lib.promo_sim.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                              ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    return lib


def synthetic_routes(n_seq: int, seed: int = 0) -> dict:
    """A made-up routing model (per-layer Zipf popularity x a per-sequence topic boost x per-token noise): only to
    exercise the tool end to end."""
    rng = np.random.default_rng(seed)
    base = np.log(1.0 / np.arange(1, E + 1) ** 0.7)
    perm = np.stack([rng.permutation(E) for _ in range(L)])
    R, kinds = {}, []
    for i in range(n_seq):
        T = int(rng.integers(600, 1400))
        P = int(rng.integers(40, 200))
        ids = np.empty((T, L, K), dtype=np.int16)
        for layer in range(L):
            score = base[np.argsort(perm[layer])][None, :] + 2.0 * (rng.random(E) < 0.08)[None, :]
            s = score + rng.gumbel(size=(T, E)) * 0.9
            ids[:, layer] = np.argpartition(-s, K, axis=1)[:, :K]
        R[f"ids_{i}"] = ids
        R[f"decode_{i}"] = np.arange(T) >= P
        kinds.append("synthetic")
    R["kinds"] = np.array(kinds)
    R["seq_index"] = np.arange(n_seq)
    return R


def split(R: dict):
    """(train sequences' ids, test sequences as (kind, ids, decode mask)): index parity within kind."""
    kinds = R["kinds"]
    index = R["seq_index"] if "seq_index" in R else np.arange(len(kinds))
    per_kind, train, test = {}, [], []
    for p, j in enumerate(index):
        kind = str(kinds[p])
        c = per_kind.get(kind, 0)
        per_kind[kind] = c + 1
        ids, mask = R[f"ids_{j}"], R[f"decode_{j}"].astype(bool)
        assert ids.shape[1:] == (L, K), ids.shape
        (train if c % 2 == 0 else test).append((kind, ids, mask))
    return train, test


def interleave(seqs: list, n: int) -> np.ndarray:
    """The decode stream of n concurrent sequences: a step = one position of each busy slot, padded with -1 rows."""
    nxt, cur, steps = 0, [], []
    for _ in range(min(n, len(seqs))):
        cur.append([nxt, 0])
        nxt += 1
    pad = np.full(seqs[0].shape[1:], -1, dtype=np.int16)
    while cur:
        rows = [seqs[s[0]][s[1]] for s in cur]
        for s in cur:
            s[1] += 1
            if s[1] >= len(seqs[s[0]]):
                if nxt < len(seqs):
                    s[0], s[1] = nxt, 0
                    nxt += 1
                else:
                    s[0] = -1
        cur = [s for s in cur if s[0] >= 0]
        rows += [pad] * (n - len(rows))
        steps.extend(rows)
    return np.stack(steps, axis=0)


def simulate(lib, stream: np.ndarray, init: np.ndarray, spare: int, cap: int, policy: int, window: int, group: int) -> np.ndarray:
    """-> int32 [L, S, 4]: per layer and step the pairs, hit pairs, distinct missing experts, promotions."""
    T = stream.shape[0]
    S = (T + group - 1) // group
    out = np.zeros((L, S, 4), dtype=np.int32)
    for layer in range(L):
        ids = np.ascontiguousarray(stream[:, layer:layer + 1, :])
        ini = np.ascontiguousarray(init[layer:layer + 1])
        rc = lib.promo_sim(ids.ctypes.data, T, 1, K, E, group, ini.ctypes.data, spare, cap, policy, window, out[layer].ctypes.data)
        assert rc == S, rc
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--routes", default="")
    ap.add_argument("--synthetic", type=int, default=0, help="N made-up sequences instead of --routes (a tool test)")
    ap.add_argument("--static", default="100", help="frequency-placed experts per layer (comma list)")
    ap.add_argument("--spare", default="230", help="LRU slots per layer on top of the static ones (comma list)")
    ap.add_argument("--policies", default="0,1:12", help="admission: 0 = every miss, 1:W = a second miss within W steps")
    ap.add_argument("--caps", default="4", help="promotions per layer per step")
    ap.add_argument("--streams", type=int, default=1, help="concurrent sequences per decode step")
    ap.add_argument("--k", type=int, default=0, help="draft tokens verified per step (0 = no speculative decoding)")
    ap.add_argument("--chunk", type=int, default=4096, help="prefill chunk (tokens) of the prefill picture")
    ap.add_argument("--t-expert", type=float, default=42.0, help="us per CPU expert of one token (the slowest rank)")
    ap.add_argument("--t-extra", type=float, default=30.0, help="us per further token of the same expert in a step")
    ap.add_argument("--handshake", type=float, default=28.0, help="us of exchange per layer with a miss")
    ap.add_argument("--t-gpu-moe", type=float, default=33.0, help="us of the GPU's resident-pair MoE per layer")
    ap.add_argument("--t-gpu-other", type=float, default=17.0, help="ms per step of everything on the GPU but the routed experts")
    args = ap.parse_args()
    if args.synthetic:
        R = synthetic_routes(args.synthetic)
        print("SYNTHETIC routing (a made-up model): the numbers below test the tool only")
    elif args.routes:
        R = dict(np.load(args.routes, allow_pickle=False))
    else:
        ap.error("--routes or --synthetic")
    lib = load_core()
    train, test = split(R)
    freq = np.zeros((L, E), dtype=np.int64)
    for _, ids, _ in train:
        for layer in range(L):
            freq[layer] += np.bincount(ids[:, layer].ravel().astype(np.int64), minlength=E)
    order = np.argsort(-freq, axis=1, kind="stable")
    seqs = [ids[mask].astype(np.int16) for _, ids, mask in test if mask.any()]
    kinds = sorted({k for k, _, _ in test})
    n_dec = sum(len(s) for s in seqs)
    stream = interleave(seqs, args.streams) if args.streams > 1 else np.concatenate(seqs, axis=0)
    group = args.streams * (1 + args.k)
    print(f"test stream: {n_dec:,} decode positions of {len(seqs)} sequences ({', '.join(kinds)}); train: {len(train)} sequences; "
          f"{args.streams} stream(s), {1 + args.k} position(s) per sequence and step")
    print(f"{'static':>6s} {'spare':>5s} {'slots %':>7s} {'policy':>8s} {'cap':>3s} | {'hit rate':>8s} {'CPU exp/step':>12s} {'p90':>5s} "
          f"{'layers w/ miss':>14s} {'tok/exp':>7s} {'promo/step':>10s} {'MB/step':>8s} | {'CPU ms':>6s} {'step ms':>7s} {'tok/s':>6s}")
    for n_static in [int(x) for x in args.static.split(",")]:
        init = np.zeros((L, E), dtype=np.uint8)
        for layer in range(L):
            init[layer, order[layer, :n_static]] = 1
        for spare in [int(x) for x in args.spare.split(",")]:
            for pol in args.policies.split(","):
                p, _, w = pol.partition(":")
                for cap in [int(c) for c in args.caps.split(",")]:
                    out = simulate(lib, stream, init, spare, cap, int(p), int(w or 0), group).astype(np.float64)
                    pairs, hits, misses, promos = (out[:, :, i] for i in range(4))
                    extra = np.maximum(0.0, (pairs - hits) - misses)
                    cpu_us = np.where(misses > 0, args.handshake + misses * args.t_expert + extra * args.t_extra, 0.0)
                    step_ms = args.t_gpu_other + np.maximum(args.t_gpu_moe, cpu_us).sum(axis=0) / 1e3
                    m_step = misses.sum(axis=0)
                    tokens_per_step = args.streams   # with --k > 0 the accepted length is not modelled: tok/s is per verify step
                    print(f"{n_static:6d} {spare:5d} {100.0 * (n_static + spare) / E:7.1f} {('p' + pol):>8s} {cap:3d} | "
                          f"{hits.sum() / max(1.0, pairs.sum()):8.3f} {m_step.mean():12.1f} {np.percentile(m_step, 90):5.0f} "
                          f"{(misses > 0).sum(axis=0).mean():14.1f} {(pairs - hits).sum() / max(1.0, misses.sum()):7.2f} "
                          f"{promos.sum(axis=0).mean():10.1f} {promos.sum(axis=0).mean() * EXPERT_MB:8.0f} | "
                          f"{cpu_us.sum(axis=0).mean() / 1e3:6.2f} {step_ms.mean():7.2f} {tokens_per_step * 1e3 / step_ms.mean():6.1f}")
    # the prefill picture: the experts a chunk of prompt positions touches per layer
    touched = []
    for _, ids, mask in train + test:
        pre = ids[~mask]
        for c0 in range(0, len(pre) - args.chunk + 1, args.chunk):
            chunk = pre[c0:c0 + args.chunk]
            touched.append(np.mean([len(np.unique(chunk[:, layer])) for layer in range(L)]))
    if touched:
        t = float(np.mean(touched))
        print(f"prefill: a {args.chunk}-token chunk touches {t:.0f} of {E} experts per layer on average ({100 * t / E:.0f} %, {len(touched)} chunks): "
              + ", ".join(f"{s} slots -> {max(0.0, t - s) * L * EXPERT_MB / 1024:.0f} GiB streamed per chunk" for s in (250, 330, 350)))
    else:
        print(f"prefill: no sequence has {args.chunk} prompt positions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
