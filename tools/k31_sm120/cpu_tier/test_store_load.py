"""The expert store loader of the Kimi-K3.1-Pro hybrid: one rank's records into a host arena, timing and checks. No GPU.

    python test_store_load.py --store <store dir> [--rank 0] [--layers 1] [--tp 8] [--ccds-per-rank 2] [--threads 16]
        [--resident-json <placement file>] [--experts 896] [--direct]

Loads every expert of the given model layers ("1", "1-92", "1,5,9"), or only the experts a placement file does not
keep on the GPU, into an anonymous arena through the library's pread loader, with the readers on the rank's CPUs
(rank_cpus) and the arena bound to their NUMA node. Reports the read rate, checks 16 random records against the
files and samples where the arena's pages live.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)


def parse_layers(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--layers", default="1")
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--experts", type=int, default=896)
    ap.add_argument("--ccds-per-rank", type=int, default=2)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--resident-json", default="", help='{"layers": [{"layer": L, "resident": [ids]}]}: load only the other experts')
    ap.add_argument("--direct", action="store_true", help="read the store files with O_DIRECT (no page cache copy)")
    args = ap.parse_args()
    from cpu_tier import Arena, ExpertStore, host_lib, rank_cpus

    H = host_lib(args.tp)
    REC = H.RECORD_BYTES
    layers = parse_layers(args.layers)
    cpus = rank_cpus(args.rank, args.ccds_per_rank)
    node = H.lib.cpu_tier_node_of_cpu(cpus["pool"][0])
    mask = None
    if args.resident_json:
        mask = np.ones((len(layers), args.experts), dtype=np.uint8)
        with open(args.resident_json) as f:
            placement = json.load(f)
        for entry in placement["layers"]:
            if entry["layer"] in layers:
                mask[layers.index(entry["layer"]), entry["resident"]] = 0
    os.sched_setaffinity(0, {cpus["main_cpu"]})
    t0 = time.perf_counter()
    store = ExpertStore(args.store, args.rank, layers, n_experts=args.experts, mask=mask, nthreads=args.threads, lib=H,
                        cpus=cpus["pool"], numa_node=node, direct=args.direct)
    t_all = time.perf_counter() - t0
    gb = store.nbytes / 1e9
    how = "O_DIRECT" if args.direct else "through the page cache"
    print(f"rank {args.rank} (TP{args.tp}): {store.n_records} records of {len(layers)} layers = {gb:.2f} GB; load {store.load_seconds:.2f} s "
          f"({gb / max(store.load_seconds, 1e-9):.1f} GB/s read {how}, {args.threads} readers on CPUs {cpus['pool'][0]}-{cpus['pool'][-1]}), "
          f"alloc + load {t_all:.2f} s", flush=True)
    rng = np.random.default_rng(0)
    bad = 0
    for _ in range(16):
        l = int(rng.integers(len(layers)))
        e = int(rng.choice(np.nonzero(store.slot_of[l] >= 0)[0]))
        with open(os.path.join(args.store, f"rank{args.rank}", f"layer{layers[l]:02d}.bin"), "rb") as f:
            f.seek(e * REC)
            ref = np.frombuffer(f.read(REC), dtype=np.uint8)
        bad += int(not np.array_equal(store.record(l, e), ref))
    print(f"spot check: {bad} of 16 records differ from the files")
    # where the arena lives: the node of 256 pages spread over it
    offs = np.linspace(0, store.nbytes - 4096, 256).astype(np.int64)
    nodes = np.array([H.lib.cpu_tier_node_of_addr(store.base + int(o)) for o in offs])
    on_node = int((nodes == node).sum())
    queried = int((nodes >= 0).sum())
    print(f"arena pages: {on_node} of {queried} sampled pages on node {node} (the rank's CPUs); bind rc {store.arena.bound}; "
          f"{256 - queried} not queryable")
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(("VmRSS", "RssAnon")):
                print("  " + " ".join(line.split()))
    with open("/proc/self/smaps_rollup") as f:   # how much of the arena the kernel backed with 2 MB pages
        for line in f:
            if line.startswith("AnonHugePages"):
                print("  " + " ".join(line.split()))
    ok = bad == 0 and (queried == 0 or on_node == queried)
    # the thread policy an allocation made inside a driver call (a pinned arena) relies on: memory touched under it
    # lands on the bound node, wherever the thread runs
    other = next((n for n in range(64) if n != node and os.path.isdir(f"/sys/devices/system/node/node{n}")), None)
    if other is not None:
        rc = H.lib.cpu_tier_set_thread_node(other)
        probe = Arena(1 << 21)
        probe.view[0] = 1
        got = H.lib.cpu_tier_node_of_addr(probe.base)
        H.lib.cpu_tier_set_thread_node(-1)
        probe.close()
        print(f"thread policy: bound to node {other} (rc {rc}) on a CPU of node {node}, a fresh page landed on node {got}")
        ok &= rc != 0 or got < 0 or got == other   # rc != 0 / got < 0: not permitted here (a container without CAP_SYS_NICE)
    store.close()
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
