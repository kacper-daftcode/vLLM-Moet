#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Held-out KL divergence & top-1 agreement yardstick for NemoChonk-Flash-422B (EXL3 / trellis-kv vs BF16)."""
from __future__ import annotations

import argparse
import json
import math
import urllib.request
from pathlib import Path

EVAL_TEXTS = {
    "wiki_val": (
        "The discovery of high-temperature superconductivity in layered copper oxides in 1986 challenged the "
        "conventional Bardeen-Cooper-Schrieffer theory of phonon-mediated electron pairing. Unlike conventional "
        "superconductors whose critical temperatures rarely exceed thirty kelvin, cuprates exhibit superconducting "
        "transitions above the boiling point of liquid nitrogen, accompanied by a complex phase diagram featuring "
        "antiferromagnetic Mott insulating behavior, a pseudogap regime, and strange-metal linear-in-temperature "
        "resistivity. Understanding the interplay between strong electronic correlations, spin fluctuations, and "
        "charge-density waves remains one of the central unsolved problems in condensed matter physics."
    ),
    "code_val": (
        "def dijkstra(graph: dict[int, list[tuple[int, float]]], source: int) -> dict[int, float]:\n"
        "    import heapq\n"
        "    dist: dict[int, float] = {source: 0.0}\n"
        "    heap: list[tuple[float, int]] = [(0.0, source)]\n"
        "    while heap:\n"
        "        d, u = heapq.heappop(heap)\n"
        "        if d > dist.get(u, float('inf')):\n"
        "            continue\n"
        "        for v, w in graph.get(u, ()):\n"
        "            nd = d + w\n"
        "            if nd < dist.get(v, float('inf')):\n"
        "                dist[v] = nd\n"
        "                heapq.heappush(heap, (nd, v))\n"
        "    return dist\n"
    ),
    "math_val": (
        "Let G be a finite group acting transitively on a finite set X with at least two elements. By Burnside's "
        "lemma, the average number of fixed points over all elements g in G equals the number of orbits, which is 1. "
        "Since the identity element fixes all |X| >= 2 elements, there must exist at least one element g in G that "
        "fixes no element of X, i.e., a derangement. This classical theorem of Jordan has striking consequences in "
        "Galois theory and algebraic number theory via the Chebotarev density theorem."
    ),
    "systems_val": (
        "On PCIe Gen5 x16 peer-to-peer topologies without NVLink, tensor-parallel all-reduce latency for small decode "
        "batches is governed by round-trip PCIe switch traversal and memory-ordering fences rather than peak link "
        "bandwidth. Replacing system-acquire spin loops with relaxed polling plus a single post-loop acquire fence "
        "avoids repeated L1 cache invalidations, while fusing wide-residual accumulation and RMSNorm eliminates extra "
        "HBM traffic per layer."
    ),
}


def fetch_prompt_top_logprobs(url: str, model: str, text: str, top_k: int = 32) -> list[dict[str, float]]:
    payload = {
        "model": model,
        "prompt": text,
        "max_tokens": 1,
        "temperature": 0.0,
        "echo": True,
        "logprobs": top_k,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        resp = json.loads(r.read().decode("utf-8"))
    lp = resp["choices"][0]["logprobs"]["top_logprobs"]
    # Skip position 0 (None)
    return [d for d in lp if isinstance(d, dict) and len(d) > 0]


def kl_and_top1(ref_pos: list[dict[str, float]], cand_pos: list[dict[str, float]]) -> tuple[float, float, int]:
    n = min(len(ref_pos), len(cand_pos))
    kls = []
    top1_hits = 0
    for i in range(n):
        rp = ref_pos[i]
        cp = cand_pos[i]
        r_top = max(rp.items(), key=lambda kv: kv[1])[0]
        c_top = max(cp.items(), key=lambda kv: kv[1])[0]
        if r_top == c_top:
            top1_hits += 1
        c_floor = min(cp.values()) - 1.0
        kl = 0.0
        for tok, v_r in rp.items():
            p = math.exp(v_r)
            v_c = cp.get(tok, c_floor)
            kl += p * (v_r - v_c)
        p_sum = sum(math.exp(v) for v in rp.values())
        q_sum = sum(math.exp(cp[t]) for t in rp if t in cp)
        if p_sum < 1.0 - 1e-9 and q_sum < 1.0 - 1e-9:
            kl += (1.0 - p_sum) * math.log((1.0 - p_sum) / max(1e-12, 1.0 - q_sum))
        kls.append(max(0.0, kl))
    return (sum(kls) / max(1, len(kls))), (top1_hits / max(1, n)), n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default="mistralai/NemoChonk-Flash-422B-A24B-Preview")
    ap.add_argument("--save-ref", type=Path, default=None)
    ap.add_argument("--compare-ref", type=Path, default=None)
    ap.add_argument("--top-k", type=int, default=32)
    args = ap.parse_args()

    out = {}
    for name, txt in EVAL_TEXTS.items():
        out[name] = fetch_prompt_top_logprobs(args.url, args.model, txt, top_k=args.top_k)
        print(f"  collected {name}: {len(out[name])} positions", flush=True)

    if args.save_ref is not None:
        args.save_ref.write_text(json.dumps(out), encoding="utf-8")
        print(f"Saved reference logprobs -> {args.save_ref}")

    if args.compare_ref is not None:
        ref = json.loads(args.compare_ref.read_text(encoding="utf-8"))
        tot_n = 0
        w_kl = 0.0
        w_t1 = 0.0
        for name in EVAL_TEXTS:
            kl, t1, n = kl_and_top1(ref[name], out[name])
            print(f"  {name:14s}: n={n:4d} KL={kl:.5f} top1={t1*100:.2f}%")
            w_kl += kl * n
            w_t1 += t1 * n
            tot_n += n
        print(f"OVERALL ({tot_n} tokens): KL = {w_kl/max(1,tot_n):.5f}, top1 = {100.0*w_t1/max(1,tot_n):.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
