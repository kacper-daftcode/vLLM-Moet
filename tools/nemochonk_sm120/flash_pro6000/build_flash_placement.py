#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compute G0 optimal non-uniform per-layer resident GPU pool allocations + warm-start hot order
for NemoChonk-Flash-422B (37 MoE layers x 512 experts) across both:
  - 1x RTX PRO 6000 (96 GB): target avg SLOTS in {160, 172, 180, 188, 196}
  - 2x RTX PRO 6000 (192 GB): target avg SLOTS in {340, 368, 384, 400, 416}

Uses greedy marginal-hit-rate allocation maximizing total expected hit rate subject to per-layer
bounds [r_min, 512] rounded to multiples of 8 (matching hardware/pool alignment), then simulates
exact M=1 hit rate on the captured decode routing traces.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

N_LAYERS = 37
N_EXPERTS = 512


def optimize_allocation(
    freqs: np.ndarray,
    avg_target: int,
    step: int = 8,
    r_min: int = 64,
    r_max: int = 512,
) -> tuple[list[int], float, float]:
    """Greedy marginal-gain allocation maximizing sum_l sum_{i<R[l]} p[l, i]."""
    probs = freqs / np.maximum(freqs.sum(axis=1, keepdims=True), 1.0)
    sorted_p = np.sort(probs, axis=1)[:, ::-1]  # [37, 512] descending
    R = [max(r_min, min(r_max, (r_min // step) * step))] * N_LAYERS
    budget = avg_target * N_LAYERS

    while sum(R) + step <= budget:
        best_l = -1
        best_gain = -1.0
        for l in range(N_LAYERS):
            if R[l] + step <= r_max:
                gain = float(sorted_p[l, R[l] : R[l] + step].sum())
                if gain > best_gain:
                    best_gain = gain
                    best_l = l
        if best_l < 0 or best_gain <= 0.0:
            break
        R[best_l] += step

    hits = [float(sorted_p[l, : R[l]].sum()) for l in range(N_LAYERS)]
    return R, float(np.mean(hits)), float(np.min(hits))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", type=Path, required=True, help="Path to routing_traces.npz")
    ap.add_argument("--out", type=Path, required=True, help="Output placement_flash_pro6000.json")
    args = ap.parse_args()

    data = np.load(str(args.traces))
    hist_dec = data["hist_dec"].astype(np.float64)  # [37, 512]
    hist_pf = data["hist_pf"].astype(np.float64)    # [37, 512]

    # Combine 85% decode + 15% prefill (normalized per layer) so hot order covers both decode and prompt warmup
    dec_norm = hist_dec / np.maximum(hist_dec.sum(axis=1, keepdims=True), 1.0)
    pf_norm = hist_pf / np.maximum(hist_pf.sum(axis=1, keepdims=True), 1.0)
    comb = 0.85 * dec_norm + 0.15 * pf_norm

    hot_order = [np.argsort(-comb[l], kind="stable").astype(int).tolist() for l in range(N_LAYERS)]

    # Evaluate true M=1 decode hit rate using hist_dec along hot_order
    dec_p_ordered = np.zeros((N_LAYERS, N_EXPERTS), dtype=np.float64)
    for l in range(N_LAYERS):
        dec_p_ordered[l] = dec_norm[l, hot_order[l]]

    targets = [160, 172, 180, 188, 196, 340, 368, 384, 400, 416]
    allocs: dict[str, dict] = {}
    for tgt in targets:
        r_min = 96 if tgt <= 256 else 192
        R, avg_comb, min_comb = optimize_allocation(comb, tgt, step=8, r_min=r_min, r_max=512)
        dec_hits = [float(dec_p_ordered[l, : R[l]].sum()) for l in range(N_LAYERS)]
        sum_slots = int(sum(R))
        pool_gib_tp1 = sum_slots * 11698176 / 1024**3
        pool_gib_tp2 = pool_gib_tp1 / 2.0
        allocs[str(tgt)] = {
            "R": R,
            "sum_slots": sum_slots,
            "min_r": min(R),
            "max_r": max(R),
            "pool_gib_tp1": round(pool_gib_tp1, 2),
            "pool_gib_tp2_per_card": round(pool_gib_tp2, 2),
            "avg_hit_m1": round(float(np.mean(dec_hits)), 4),
            "min_hit_m1": round(float(np.min(dec_hits)), 4),
        }
        print(
            f"  SLOTS={tgt:3d} (sum={sum_slots:5d}, R=[{min(R):3d}..{max(R):3d}]): "
            f"TP1={pool_gib_tp1:5.2f} GiB | TP2={pool_gib_tp2:5.2f} GiB/card | "
            f"avg_hit_m1={allocs[str(tgt)]['avg_hit_m1']:.4f} min_hit_m1={allocs[str(tgt)]['min_hit_m1']:.4f}"
        )

    out_obj = {
        "model": "mistralai/NemoChonk-Flash-422B-A24B-Preview",
        "n_layers": N_LAYERS,
        "num_experts": N_EXPERTS,
        "dec_pairs_total": int(hist_dec.sum()),
        "pf_pairs_total": int(hist_pf.sum()),
        "allocs": allocs,
        "hot_order": hot_order,
    }
    args.out.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
