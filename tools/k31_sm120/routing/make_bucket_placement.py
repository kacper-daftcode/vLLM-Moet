#!/usr/bin/env python3
"""Generate non-uniform bucketed per-layer placement.json for Kimi-K3.1-Pro hybrid at the EXACT same total VRAM budget.

    python3 make_bucket_placement.py --routes /data/cache/k31-routes/run1/routes \
        --avg-slots 312 --spare 8 --pinned 64 \
        --buckets 192,240,288,336,384,432,480 \
        --out /data/packs/k31-hybrid/placement-312-buckets.json

Why buckets?
  - Kimi-K3.1-Pro exhibits a strong per-layer routing entropy gradient across all domains (chat, code, math):
    early layers (L1-L25) have wide working sets and benefit strongly from 384-480 slots, while deeper layers
    (L51-L92) saturate around 192-288 slots.
  - Quantizing per-layer slot counts R_l into 5-7 buckets (all multiples of 16/48) keeps b12x JIT warmup fast
    (1 warmup unit per unique bucket size) while reallocating slots within the exact same total VRAM budget
    (sum_l R_l == 92 * avg_slots).
  - For each layer, writes `R_l - spare` resident expert IDs sorted by descending global frequency so the top
    `pinned` experts (STORE_PINNED=64) remain permanently pinned and the remaining `R_l - pinned` slots form the
    dynamic pool.
"""
from __future__ import annotations

import argparse
import base64
import glob
import io
import json
import os
import re
import sys

import numpy as np

L, K, E = 92, 16, 896


def load_sequences(routes_dir: str) -> list[tuple[int, int, np.ndarray]]:
    seqs = []
    for path in sorted(glob.glob(os.path.join(routes_dir, "seq_*.json"))):
        m = re.search(r"seq_(\d+)\.json$", path)
        if not m:
            continue
        i = int(m.group(1))
        with open(path) as f:
            d = json.load(f)
        blob = d["choices"][0].get("routed_experts")
        if not blob:
            continue
        ids = np.load(io.BytesIO(base64.b64decode(blob)))
        if ids.ndim == 3 and ids.shape[1] == L + 1 and not ids[:, 0, :].any():
            ids = ids[:, 1:, :]
        if ids.ndim != 3 or ids.shape[1:] != (L, K) or ids.size == 0:
            continue
        p_len = int(d["usage"]["prompt_tokens"])
        seqs.append((i, p_len, ids.astype(np.int32)))
    return seqs


def sim_layer_ewma(dec_l: np.ndarray, res_init: np.ndarray, Rl: int, pinned: int, spare: int,
                   group: int = 3, decay: float = 0.97, hyst: float = 1.8, cap: int = 3, cooldown: int = 2) -> tuple[int, int, int]:
    """Exact mirror of cpu_tier.cpp lockstep EWMA+hysteresis policy on one layer (lag=1)."""
    pin_l = min(pinned, max(0, Rl - spare))
    init_n = max(pin_l, Rl - spare)
    slot_of = np.full(E, -1, dtype=np.int32)
    exp_of = np.full(Rl, -1, dtype=np.int32)
    evictable = np.ones(E, dtype=bool)
    evictable[res_init[:pin_l]] = False
    last_used = np.full(Rl, -1, dtype=np.int64)
    promo_step = np.full(Rl, -10**9, dtype=np.int64)
    ewma = np.zeros(E, dtype=np.float32)
    ewma_step = np.zeros(E, dtype=np.int64)
    for s, e in enumerate(res_init[:init_n]):
        exp_of[s] = e
        slot_of[e] = s
        last_used[s] = 0
    dev_slot = slot_of.copy()
    pending: list[tuple[int, int]] = []
    hits = pairs = miss_exp = 0
    step = 0
    T = len(dec_l)
    decay_pow = np.power(np.float32(decay), np.arange(256, dtype=np.float32))
    for pos in range(0, T, group):
        step += 1
        chunk = dec_l[pos:pos + group].ravel()
        hm = dev_slot[chunk] >= 0
        pairs += len(chunk)
        hits += int(hm.sum())
        m_dev = chunk[~hm]
        if len(m_dev):
            miss_exp += len(np.unique(m_dev))
        for pe, ps in pending:
            dev_slot[pe] = ps
        pending = []
        ua, fa, ca = np.unique(chunk, return_index=True, return_counts=True)
        ord_a = np.argsort(fa)
        ua, ca = ua[ord_a], ca[ord_a]
        miss_e = []
        miss_sc = []
        for eu, cu in zip(ua, ca):
            eu = int(eu)
            dt = step - ewma_step[eu]
            f = float(decay_pow[dt]) if dt < 256 else float(decay ** dt)
            ewma[eu] = ewma[eu] * f + float(cu)
            ewma_step[eu] = step
            sh = int(slot_of[eu])
            if sh >= 0:
                last_used[sh] = step
            else:
                miss_e.append(eu)
                miss_sc.append(float(ewma[eu]))
        if not miss_e or cap <= 0:
            continue
        ord_m = sorted(range(len(miss_e)), key=lambda idx: (-miss_sc[idx], miss_e[idx]))
        pr = 0
        for idx_m in ord_m:
            if pr >= cap:
                break
            e = miss_e[idx_m]
            if slot_of[e] >= 0:
                continue
            empty = np.nonzero(exp_of < 0)[0]
            if len(empty):
                s = int(empty[0])
            else:
                ok = evictable[exp_of] & (last_used < step) & ((step - promo_step) >= cooldown)
                if not ok.any():
                    continue
                dt_arr = step - ewma_step[exp_of]
                dec_f = np.where(dt_arr < 256, decay_pow[np.minimum(dt_arr, 255)], np.power(decay, dt_arr))
                sc = np.where(ok, ewma[exp_of] * dec_f, np.float32(1e30))
                s = int(np.argmin(sc))
                if float(ewma[e]) <= float(sc[s]) * hyst:
                    continue
            vic = int(exp_of[s])
            if vic >= 0:
                slot_of[vic] = -1
                dev_slot[vic] = -1
            exp_of[s] = e
            slot_of[e] = s
            last_used[s] = step
            promo_step[s] = step
            pending.append((e, s))
            pr += 1
    return hits, pairs, miss_exp


def allocate_buckets(seqs: list[tuple[int, int, np.ndarray]], buckets: list[int], avg_slots: int,
                     spare: int, pinned: int, group: int, decay: float, hyst: float, cap: int) -> tuple[np.ndarray, np.ndarray]:
    c_all = np.zeros((L, E), dtype=np.int64)
    for _, _, ids in seqs:
        for l in range(L):
            c_all[l] += np.bincount(ids[:, l].ravel(), minlength=E)
    order = np.argsort(-c_all, axis=1, kind="stable")
    dec = np.concatenate([ids[p:] for _, p, ids in seqs], axis=0)

    miss_tbl = np.zeros((L, len(buckets)), dtype=np.float64)
    for l in range(L):
        for bi, B in enumerate(buckets):
            _, _, me = sim_layer_ewma(dec[:, l, :], order[l], B, pinned, spare, group, decay, hyst, cap)
            miss_tbl[l, bi] = me

    # Enforce convex/monotone marginal gain via upper convex hull on each layer? Greedy marginal gain works cleanly:
    cur_bi = np.zeros(L, dtype=int)
    budget = L * avg_slots
    used = int(sum(buckets[b] for b in cur_bi))
    assert used <= budget, f"minimum bucket sum {used} exceeds budget {budget}"
    while True:
        best_l, best_ratio = -1, -1.0
        for l in range(L):
            bi = cur_bi[l]
            if bi + 1 >= len(buckets):
                continue
            cost = buckets[bi + 1] - buckets[bi]
            if used + cost > budget:
                continue
            gain = miss_tbl[l, bi] - miss_tbl[l, bi + 1]
            ratio = gain / cost
            if ratio > best_ratio:
                best_ratio = ratio
                best_l = l
        if best_l < 0 or best_ratio <= 0:
            break
        used += buckets[cur_bi[best_l] + 1] - buckets[cur_bi[best_l]]
        cur_bi[best_l] += 1

    R_arr = np.array([buckets[b] for b in cur_bi], dtype=np.int32)
    return R_arr, order


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--routes", required=True)
    ap.add_argument("--avg-slots", type=int, default=312)
    ap.add_argument("--spare", type=int, default=8)
    ap.add_argument("--pinned", type=int, default=64)
    ap.add_argument("--buckets", default="192,240,288,336,384,432,480")
    ap.add_argument("--group", type=int, default=3)
    ap.add_argument("--decay", type=float, default=0.97)
    ap.add_argument("--hyst", type=float, default=1.8)
    ap.add_argument("--cap", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    buckets = sorted(int(x) for x in args.buckets.split(",") if x.strip())
    assert buckets[0] >= args.pinned + args.spare, "smallest bucket must be >= pinned + spare"
    seqs = load_sequences(args.routes)
    if not seqs:
        print(f"No routes found in {args.routes}", file=sys.stderr)
        return 1

    print(f"Loaded {len(seqs)} sequences ({sum(s[2].shape[0] for s in seqs)} total pos, "
          f"{sum(s[2].shape[0] - s[1] for s in seqs)} decode pos)")

    # Cross-validation check (even -> train, odd -> test)
    if len(seqs) >= 2:
        tr, te = seqs[0::2], seqs[1::2]
        R_cv, order_cv = allocate_buckets(tr, buckets, args.avg_slots, args.spare, args.pinned,
                                          args.group, args.decay, args.hyst, args.cap)
        te_dec = np.concatenate([ids[p:] for _, p, ids in te], axis=0)
        uh = up = um = bh = bp = bm = 0
        for l in range(L):
            h, p, m = sim_layer_ewma(te_dec[:, l, :], order_cv[l], args.avg_slots, args.pinned, args.spare,
                                     args.group, args.decay, args.hyst, args.cap)
            uh += h; up += p; um += m
            h, p, m = sim_layer_ewma(te_dec[:, l, :], order_cv[l], int(R_cv[l]), args.pinned, args.spare,
                                     args.group, args.decay, args.hyst, args.cap)
            bh += h; bp += p; bm += m
        print(f"CV (even->odd, EWMA d={args.decay} h={args.hyst} cap={args.cap} g={args.group}): "
              f"uniform R={args.avg_slots} hit={uh/up:.4f} -> bucketed hit={bh/bp:.4f} "
              f"({100*(bh/bp - uh/up):+.2f} pp, CPU exp {100*(bm-um)/um:+.1f}%)")

    # Fit final placement on ALL sequences
    R_final, order_final = allocate_buckets(seqs, buckets, args.avg_slots, args.spare, args.pinned,
                                            args.group, args.decay, args.hyst, args.cap)
    vals, cnts = np.unique(R_final, return_counts=True)
    print(f"Final allocation: total={int(R_final.sum())} / budget={L * args.avg_slots}, "
          f"buckets={dict(zip(vals.tolist(), cnts.tolist()))}")
    for a, b in ((0, 10), (10, 25), (25, 50), (50, 75), (75, 92)):
        print(f"  L{a+1:02d}-L{b:02d}: mean R = {R_final[a:b].mean():5.1f} (min={R_final[a:b].min()}, max={R_final[a:b].max()})")

    layers_obj = {}
    for l in range(L):
        n_res = int(R_final[l]) - args.spare
        layers_obj[str(l + 1)] = {
            "resident": [int(e) for e in order_final[l, :n_res]],
            "total_slots": int(R_final[l]),
        }
    out_obj = {
        "meta": {
            "avg_slots": args.avg_slots,
            "total_slots": int(R_final.sum()),
            "spare": args.spare,
            "pinned": args.pinned,
            "buckets": buckets,
            "policy": f"ewma(d={args.decay},h={args.hyst},cap={args.cap},g={args.group})",
            "n_sequences": len(seqs),
        },
        "layers": layers_obj,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out_obj, f)
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
