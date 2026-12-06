"""The host tier of the Kimi-K3.1-Pro hybrid and its expert store's NVMe tail, without a GPU: the dispatcher with a
DRAM LRU of N records per layer, the cold records read from a store directory on a miss, every computed row compared
bit for bit with the scalar reference - the same rows whether the record came from DRAM or from NVMe.

    python test_store_tail.py --scratch <a directory on NVMe> [--store-file <store>/rank0/layer01.bin] [--tp 8]
        [--cpus 106-111] [--dispatcher-cpu 105] [--main-cpu 104] [--steps 40] [--experts 32] [--dram 12]

The store files need a real filesystem (O_DIRECT: not tmpfs) and the pool idle CPUs. Records: the first `--experts`
records of `--store-file` (real expert slices), or seeded random ones without it. Checks: rows == reference on every
pair (resident and fetched), the fetch / eviction / resident counters, record_acquire of a cold record (synchronous
read) and its bytes, pins against eviction, prefill_fetch (resident pinned in place, cold into the prefill arena) and
its bytes, the ack's status on a read past the file, the use / miss logs and the KPI ring, and where the arena's
pages live (the node of the loader's CPUs).
"""
from __future__ import annotations

import argparse
import ctypes
import os
import subprocess
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "..", "cpu_moe"))


def ensure_lib(tp: int, arch: str, rebuild: bool) -> None:
    out = os.path.join(_HERE, f"libcpu_tier_k31_tp{tp}.so")
    srcs = [os.path.join(_HERE, f) for f in ("cpu_tier.cpp", "cpu_tier_abi.h")] + [os.path.join(_HERE, "..", "cpu_moe", "cpu_moe_k31.cpp")]
    stale = not os.path.exists(out) or any(os.path.getmtime(f) > os.path.getmtime(out) for f in srcs)
    if stale or rebuild:
        subprocess.run(["bash", os.path.join(_HERE, "build.sh")], check=True, env=dict(os.environ, ARCH=arch, TP=str(tp)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", required=True, help="a directory on a real filesystem for the test's store files")
    ap.add_argument("--store-file", default="", help="a store file to take real records from (default: random records)")
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--cpus", default="106-111")
    ap.add_argument("--dispatcher-cpu", type=int, default=105)
    ap.add_argument("--main-cpu", type=int, default=104)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--experts", type=int, default=32)
    ap.add_argument("--dram", type=int, default=12, help="DRAM records per layer")
    ap.add_argument("--tokens", type=int, default=4)
    ap.add_argument("--arch", default="znver5")
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()
    ensure_lib(args.tp, args.arch, args.rebuild)
    import k31_mxfp4 as K
    from cpu_tier import ExpertStore, HostTier, host_lib
    from test_cpu_moe_k31 import hidden, parse_cpus

    os.sched_setaffinity(0, {args.main_cpu})
    H = host_lib(args.tp)
    REC, E, L, T, TOPK = H.RECORD_BYTES, args.experts, args.layers, args.tokens, K.TOPK
    assert TOPK <= E and T * TOPK <= H.MAX_PAIRS
    rng = np.random.default_rng(11)
    if args.store_file:
        records = np.fromfile(args.store_file, dtype=np.uint8, count=E * REC).reshape(E, REC)
        what = f"real records of {args.store_file}"
    else:
        records = np.stack([K.random_record(rng, args.tp) for _ in range(E)])
        what = "random records"
    # the store directory: layer l's expert e = record (e + l) % E (so the layers differ); the file numbers start at 1
    file_layers = list(range(1, L + 1))
    os.makedirs(os.path.join(args.scratch, "rank0"), exist_ok=True)
    rec_of = {}
    for l in range(L):
        path = os.path.join(args.scratch, "rank0", f"layer{file_layers[l]:02d}.bin")
        rec_of[l] = [(e + l) % E for e in range(E)]
        with open(path, "wb") as f:
            f.write(records[rec_of[l]].tobytes())
    print(f"store: {E} experts x {L} layers of {what} ({E * L * REC / 2**20:.0f} MiB, record {REC:,} B) in {args.scratch}", flush=True)

    cpus = parse_cpus(args.cpus)
    N = args.dram
    node = H.lib.cpu_tier_node_of_cpu(cpus[0])
    store = ExpertStore(args.scratch, 0, file_layers, n_experts=E, nthreads=4, lib=H, dram_records=N, spare_slots=4,
                        prefill_sets=2, prefill_slots=8, tail_qd=4, cpus=cpus, numa_node=node)
    tier = HostTier(H, L, E, pool=cpus, dispatcher_cpu=args.dispatcher_cpu, main_cpu=args.main_cpu)
    store.attach(tier)
    arena_node = H.lib.cpu_tier_node_of_addr(store.base)
    print(f"store tail: {store.n_records} warm records loaded ({N} per layer), {store.n_cold} cold, arena {store.n_slots} slots, "
          f"prefill arena {store.prefill_sets} x {store.prefill_slots}; the pool's CPUs are on node {node}, the arena's first page on "
          f"node {arena_node} (bind rc {store.arena.bound})", flush=True)
    ok0 = arena_node == node or arena_node < 0   # a negative value = the query is not permitted here (a container)
    st0 = tier.tail_stats()
    assert st0["resident"] == N * L and st0["spares"] == 4, st0
    tier.start()

    def reference(l: int, e: int, aq_t, as_t, w: float) -> np.ndarray:
        return H.kernel.reference_pair(records[rec_of[l][e]], aq_t, as_t, w)["out"]

    # 1. every pair is "missing" (the GPU holds nothing in this test): the request lists them all
    bad = pairs_checked = fetched_pairs = 0
    lat = []
    for it in range(args.steps):
        aq, as_ = H.kernel.rows_quant(hidden(T, rng, "realistic"), zero_byte=0)
        for l in range(L):
            ids = np.stack([rng.permutation(E)[:TOPK] for _ in range(T)])
            w = rng.uniform(0.1, 1.0, (T, TOPK)).astype(np.float32)
            states = {int(e): tier.record_state(l, int(e)) for e in np.unique(ids)}
            pairs = [(t, int(ids[t, k]), float(w[t, k])) for t in range(T) for k in range(TOPK)]
            t0 = tier.now_ns()
            rows = tier.request(l, pairs, aq, as_)
            lat.append((tier.now_ns() - t0) / 1e6)
            for i, (t, e, wt) in enumerate(pairs):
                d = int((rows[i] != reference(l, e, aq[t], as_[t], wt)).sum())
                pairs_checked += 1
                fetched_pairs += int(states[e] == 0)
                if d:
                    bad += 1
                    if bad <= 3:
                        print(f"  step {it} layer {l} pair {i} (token {t}, expert {e}, state before {states[e]}): {d} columns differ", flush=True)
    st = tier.tail_stats()
    lat = np.array(lat)
    print(f"1. {args.steps} steps x {L} layers: {pairs_checked} pairs checked ({fetched_pairs} on experts that were cold before their "
          f"request), {bad} rows differ from the reference; tail: fetches {st['fetches']} (mean "
          f"{st['fetch_ns'] / max(1, st['fetches']) / 1e3:.0f} us issue->landing per request), evictions {st['evictions']}, resident "
          f"serves {st['resident_serves']}, io errors {st['io_errors']}, resident {st['resident']} spares {st['spares']}; request "
          f"latency median {np.median(lat):.2f} ms max {lat.max():.2f} ms", flush=True)
    ok1 = (bad == 0 and st["fetches"] > 0 and st["evictions"] > 0 and st["io_errors"] == 0 and st["resident"] == N * L
           and st["spares"] == 4)

    # 2. record_acquire of a cold record: synchronous read, the bytes, the pin against eviction
    aq1, as1 = H.kernel.rows_quant(hidden(1, rng, "realistic"), zero_byte=0)
    cold = [e for e in range(E) if tier.record_state(0, e) == 0]
    assert cold, "no cold expert left in layer 0"
    e0 = cold[0]
    p = tier.record_acquire(0, e0)
    assert p, "acquire of a cold record returned 0"
    got = np.ctypeslib.as_array((ctypes.c_uint8 * REC).from_address(p))
    eq_first = bool(np.array_equal(got, records[rec_of[0][e0]]))
    ok2 = eq_first and tier.record_state(0, e0) == 1
    st2 = tier.tail_stats()
    others = [e for e in range(E) if e != e0]
    n_inserts = 0
    for rnd in range(3):   # more inserts into layer 0 than it has slots: e0 must survive (pinned)
        chosen = others[rnd * 10:(rnd + 1) * 10]
        n_inserts += sum(tier.record_state(0, e) == 0 for e in chosen)
        tier.request(0, [(0, e, 0.5) for e in chosen], aq1, as1)
    ok2 &= tier.record_state(0, e0) == 1
    still = bool(np.array_equal(got, records[rec_of[0][e0]]))
    tier.record_release(0, e0)
    print(f"2. acquire of cold expert {e0}: bytes == the file's record: {eq_first}, resident after: {tier.record_state(0, e0) == 1}, "
          f"sync fetches {st2['sync_fetches']}; survived {n_inserts} inserts while pinned: {still}", flush=True)
    ok2 &= still and st2["sync_fetches"] >= 1 and n_inserts > N

    # 3. prefill_fetch: a mix of resident and cold experts -> pointers; bytes; where they point; release
    res = [e for e in range(E) if tier.record_state(1, e) == 1][:3]
    cld = [e for e in range(E) if tier.record_state(1, e) == 0][:5]
    t0 = tier.now_ns()
    ptrs = tier.prefill_fetch(1, res + cld, 1, nthreads=4)
    dt = (tier.now_ns() - t0) / 1e9
    ok3 = tier.prefill_read == len(cld)
    pf_lo, pf_hi = store.prefill_base, store.prefill_base + store.prefill_sets * store.prefill_slots * REC
    for i, e in enumerate(res + cld):
        gotp = np.ctypeslib.as_array((ctypes.c_uint8 * REC).from_address(ptrs[i]))
        ok3 &= bool(np.array_equal(gotp, records[rec_of[1][e]])) and ((pf_lo <= ptrs[i] < pf_hi) == (i >= len(res)))
    tier.prefill_release(1, res + cld)
    st3 = tier.tail_stats()
    print(f"3. prefill_fetch of {len(res)} resident + {len(cld)} cold experts: {tier.prefill_read} read from NVMe in {dt * 1e3:.1f} ms "
          f"({len(cld) * REC / dt / 1e9:.1f} GB/s), bytes all equal and the cold ones in the prefill arena: {ok3}; prefill fetches "
          f"{st3['prefill_fetches']}", flush=True)

    # 4. a record read past the file: status 5 (fail closed), the tier keeps going. The file loses the last cold
    # expert's record and everything behind it (those are in DRAM), then gets them back.
    path = os.path.join(args.scratch, "rank0", f"layer{file_layers[2]:02d}.bin")
    ec = max(e for e in range(E) if tier.record_state(2, e) == 0)
    os.truncate(path, ec * REC)
    status = tier.wait(2, tier.post(2, [(0, ec, 0.5)], aq1, as1))
    with open(path, "ab") as f:
        f.write(records[rec_of[2][ec:]].tobytes())
    rows = tier.request(2, [(0, ec, 0.5)], aq1, as1)   # the file is whole again: served
    served = bool(np.array_equal(rows[0], reference(2, ec, aq1[0], as1[0], 0.5)))
    ok4 = status == 5 and served and os.path.getsize(path) == E * REC
    print(f"4. a record read past the file (expert {ec}): ack status {status} (5 = io error, fail closed), io errors "
          f"{tier.tail_stats()['io_errors']}; the same request after the file was restored: row == reference: {served}", flush=True)

    # 5. the logs: the last request's use entry (all the routed ids), its miss entries (one per distinct expert), its KPI
    tier.uses()
    tier.misses()
    ids5 = [int(e) for e in rng.permutation(E)[:TOPK]]
    pairs5 = [(t, e, 0.25) for t in range(2) for e in ids5]
    all_ids = [e for _, e, _ in pairs5]
    tier.request(1, pairs5, *H.kernel.rows_quant(hidden(2, rng, "realistic"), zero_byte=0), all_ids=all_ids)
    uses, misses, kpi = tier.uses(), tier.misses(), tier.kpis(1)
    ok5 = (len(uses) == 1 and uses[0][1] == 1 and list(uses[0][2]) == all_ids
           and sorted(misses[:, 2].tolist()) == sorted(ids5) and set(misses[:, 3].tolist()) == {2} and set(misses[:, 1].tolist()) == {1}
           and kpi.shape == (1, 8) and kpi[0, 1] == 1 and kpi[0, 2] == len(pairs5) and kpi[0, 3] == TOPK and kpi[0, 7] == 0
           and kpi[0, 6] >= kpi[0, 5])
    tot = tier.totals()
    print(f"5. logs of one request ({len(pairs5)} pairs, {TOPK} experts x 2 tokens): use entry ids match, {len(misses)} miss entries "
          f"(2 pairs each), KPI served in {(kpi[0, 6] - kpi[0, 5]) / 1e3:.0f} us: {ok5}; totals: layers {tot['layers']} pairs {tot['pairs']} "
          f"errors {tot['errors']} (1 = the io error of check 4)", flush=True)
    ok5 &= tot["errors"] == 1

    tier.close()
    store.close()
    passed = ok0 and ok1 and ok2 and ok3 and ok4 and ok5
    print("PASS" if passed else f"FAIL (arena node {ok0}, rows {ok1}, acquire {ok2}, prefill {ok3}, io error {ok4}, logs {ok5})")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
