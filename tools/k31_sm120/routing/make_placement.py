#!/usr/bin/env python3
"""Residents for the hybrid from recorded routing: every MoE layer's most frequent experts.

    python make_placement.py --routes <dir> --resident 256 --out placement.json [--decode-only]

<dir> holds seq_<i>.json (raw chat completions of a server started with --enable-return-routed-experts, as
../g1/real_client.py keeps them: choices[0].routed_experts is a base64 .npy of [positions, 93, 16] expert ids, one
row per model layer, zeros for the dense layer 0) and / or collect_routes.py's seq_<i>.npy ([positions, 92, 16]). Writes the runtime's ..._PLACEMENT file,

    {"layers": {"<model layer 1..92>": {"resident": [expert ids, the most frequent first]}}}

and prints what share of the routed pairs those residents hold: on the routes themselves (the upper bound a static
placement of that size can reach on them) and, with two sequences or more, when the even sequences choose and the
odd ones are counted. --decode-only counts the generated positions only (needs the .json files: the prompt length).
numpy only.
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


def load(routes: str, decode_only: bool) -> list:
    seqs = {}
    for path in sorted(glob.glob(os.path.join(routes, "seq_*.json"))):
        i = int(re.search(r"seq_(\d+)\.json$", path).group(1))
        with open(path) as f:
            d = json.load(f)
        blob = d["choices"][0].get("routed_experts")
        if not blob:
            continue
        ids = np.load(io.BytesIO(base64.b64decode(blob)))
        if decode_only:
            ids = ids[int(d["usage"]["prompt_tokens"]):]
        seqs[i] = ids
    if not decode_only:
        for path in sorted(glob.glob(os.path.join(routes, "seq_*.npy"))):
            i = int(re.search(r"seq_(\d+)\.npy$", path).group(1))
            seqs.setdefault(i, np.load(path))
    out = []
    for i in sorted(seqs):
        ids = np.asarray(seqs[i])
        # the server returns one row per model layer: layer 0 is dense and its row is zeros
        if ids.ndim == 3 and ids.shape[1] == L + 1 and not ids[:, 0, :].any():
            ids = ids[:, 1:, :]
        if ids.ndim != 3 or ids.shape[1:] != (L, K) or ids.size == 0 or int(ids.max()) >= E or int(ids.min()) < 0:
            print(f"seq_{i}: shape {ids.shape} is not [positions, {L}, {K}] of ids below {E}: left out")
            continue
        out.append(ids.astype(np.int64))
    return out


def counts(seqs: list) -> np.ndarray:
    c = np.zeros((L, E), dtype=np.int64)
    for ids in seqs:
        for layer in range(L):
            c[layer] += np.bincount(ids[:, layer, :].reshape(-1), minlength=E)
    return c


def share(c: np.ndarray, top: np.ndarray) -> float:
    return float(np.take_along_axis(c, top, axis=1).sum() / max(1, c.sum()))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--routes", required=True)
    ap.add_argument("--resident", type=int, default=256)
    ap.add_argument("--out", required=True)
    ap.add_argument("--decode-only", action="store_true")
    args = ap.parse_args()
    seqs = load(args.routes, args.decode_only)
    if not seqs:
        print(f"no routes under {args.routes}")
        return 1
    c = counts(seqs)
    # stable: ties go to the lower expert id
    top = np.argsort(-c, axis=1, kind="stable")[:, :args.resident]
    with open(args.out, "w") as f:
        json.dump({"layers": {str(layer + 1): {"resident": [int(e) for e in top[layer]]} for layer in range(L)}}, f)
    positions = sum(int(s.shape[0]) for s in seqs)
    used = float((c > 0).sum(axis=1).mean())
    print(f"{len(seqs)} sequences, {positions} positions{' (generated only)' if args.decode_only else ''}: on average {used:.0f} of {E} experts "
          f"of a layer are routed at all; the {args.resident} most frequent hold {100 * share(c, top):.1f} % of the pairs "
          f"(the first {args.resident} ids: {100 * share(c, np.tile(np.arange(args.resident), (L, 1))):.1f} %)")
    if len(seqs) >= 2:
        chooser, test = counts(seqs[0::2]), counts(seqs[1::2])
        held = np.argsort(-chooser, axis=1, kind="stable")[:, :args.resident]
        print(f"chosen on the even sequences, counted on the odd ones: {100 * share(test, held):.1f} % of the pairs")
    per_layer = np.take_along_axis(c, top, axis=1).sum(axis=1) / np.maximum(1, c.sum(axis=1))
    print(f"per layer: lowest {100 * per_layer.min():.1f} % (layer {int(per_layer.argmin()) + 1}), median {100 * float(np.median(per_layer)):.1f} %, "
          f"highest {100 * per_layer.max():.1f} % (layer {int(per_layer.argmax()) + 1}); written: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
