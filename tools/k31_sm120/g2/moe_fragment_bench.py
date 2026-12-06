#!/usr/bin/env python3
"""The MoE part of one prefill fragment of Kimi-K3.1-Pro with trellis-coded experts and experts streamed to the
card, on one GPU (one tensor-parallel rank), with the routing the real model produced.

For every one of the 92 MoE layers of a fragment of --tokens tokens:

  1. a pass of b12x's trellis kernel on the layer's RESIDENT experts (the --slots most frequent ones of the layer in
     the routing traces; routes to other experts are skipped),
  2. for the experts the fragment routes to that are not resident, rounds of --round experts: their payload is
     copied from page-locked host memory into a working pool on the card, and one more pass runs on the pool with
     every other route skipped; the passes' outputs are added.

What is real: the kernels, the geometry (hidden 3584, 384 intermediate rows per rank at TP8, top-16 of 896), the
routes (the routers' expert ids of the served model: responses of a server started with
--enable-return-routed-experts, choices[0].routed_experts), the bytes moved per streamed expert, the number of
passes. What is not: the weights (random trellis payloads - kernel time does not depend on their values; one
resident layer and one pool serve all 92 layers) and everything else of a prefill (attention, the dense
projections, communication between the ranks).

    python3 moe_fragment_bench.py --routes DIR[,DIR...] [--recipes w4a8:lut:3:h,w4a16:mcg:3] [--slots 512,440]
        [--rounds 128,256] [--tokens 4096] [--windows 2] [--tp 8]

--routes: directories of seq_*.json responses. Prints, per configuration, seconds per fragment and tokens per
second of this part alone, the routed pairs on resident experts, the experts streamed per layer and the gigabytes
copied per fragment. Needs a GPU.
"""
from __future__ import annotations

import argparse
import base64
import glob
import io
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moe_trellis_bench as B  # noqa: E402

LAYERS = 92


def load_routes(dirs: list[str]) -> np.ndarray:
    """[positions, 92, 16] int32: the routed expert ids of every position of every response, layer row 0 dropped."""
    out = []
    for d in dirs:
        for path in sorted(glob.glob(os.path.join(d, "seq_*.json"))):
            raw = json.load(open(path))["choices"][0].get("routed_experts")
            if raw:
                ids = np.load(io.BytesIO(base64.b64decode(raw)))
                out.append(ids[:, -LAYERS:, :].astype(np.int32))
    if not out:
        raise SystemExit("no routed_experts in the given directories")
    return np.concatenate(out, axis=0)


class Side:
    """A prepared trellis layer of `experts` slots with its launch plan at the fragment's token count."""

    def __init__(self, recipe: str, codebook: str, bits: int, hadamard: bool, experts: int, n: int, tokens: int, device, seed: int):
        from b12x.moe import fused_moe

        layer = B.synthetic_layer(codebook, bits, hadamard, experts, n // 32, seed=seed)
        wp = B.weight_plan(recipe, codebook, bits, hadamard, experts, n)
        self.layer = B.Layer(recipe, wp, None, tokens, device)
        self.layer.prepared = fused_moe.prepare_weights(plan=wp, params_dtype=torch.bfloat16, exl3_layer=layer, exl3_device=device)
        self.layer.allocate()
        self.recipe, self.experts = recipe, experts
        self.w13, self.w2 = self.layer.prepared.w1_fp4, self.layer.prepared.w2_fp4
        self.bytes_per_expert = (self.w13.numel() * self.w13.element_size() + self.w2.numel() * self.w2.element_size()) // experts

    def run(self, x, ids, weights, table):
        """table: int32 [896] router id -> slot of this side, -1 elsewhere."""
        if self.recipe == "w4a16":
            return self.layer.run(x, ids, weights, table)
        return self.layer.run(x, table[ids.long()], weights)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--routes", required=True)
    ap.add_argument("--recipes", default="w4a8:lut:3:h,w4a16:mcg:3")
    ap.add_argument("--slots", default="512,440")
    ap.add_argument("--rounds", default="128,256")
    ap.add_argument("--tokens", type=int, default=4096)
    ap.add_argument("--windows", type=int, default=2)
    ap.add_argument("--tp", type=int, default=8)
    args = ap.parse_args()
    device = torch.device("cuda", 0)
    routes = load_routes(args.routes.split(","))
    P, T, n = routes.shape[0], args.tokens, B.INTER // args.tp
    if P < T:
        raise SystemExit(f"{P} positions of routes: fewer than one fragment of {T}")
    counts = np.stack([np.bincount(routes[:, l, :].reshape(-1), minlength=B.ROUTER_IDS) for l in range(LAYERS)])
    order = np.argsort(-counts, axis=1, kind="stable")
    windows = [routes[s:s + T] for s in np.linspace(0, P - T, args.windows).astype(int)]
    print(f"{P} positions of real routes, {LAYERS} layers; fragments of {T} tokens at offsets "
          f"{[int(s) for s in np.linspace(0, P - T, args.windows)]}; card {torch.cuda.get_device_name(0)}", flush=True)
    g = torch.Generator(device="cpu").manual_seed(3)
    x = (torch.randn((T, B.HID), generator=g) * 1e-2).to(torch.bfloat16).to(device)
    w = torch.softmax(torch.randn((T, B.TOPK), generator=g), dim=-1).float().to(device)
    acc = torch.zeros((T, B.HID), dtype=torch.float32, device=device)

    for recipe_s in [r for r in args.recipes.split(",") if r]:
        parts = recipe_s.split(":")
        recipe, codebook, bits, hadamard = parts[0], {"lut": "lut_e4m3", "mcg": "mcg"}[parts[1]], int(parts[2]), "h" in parts[3:]
        for slots in [int(s) for s in args.slots.split(",")]:
            resident = Side(recipe, codebook, bits, hadamard, slots, n, T, device, seed=11)
            tables = torch.full((LAYERS, B.ROUTER_IDS), -1, dtype=torch.int32)
            for l in range(LAYERS):
                tables[l, order[l, :slots]] = torch.arange(slots, dtype=torch.int32)
            tables = tables.to(device)
            for rnd in [int(r) for r in args.rounds.split(",")]:
                pool = Side(recipe, codebook, bits, hadamard, rnd, n, T, device, seed=13)
                flat13, flat2 = pool.w13.view(-1), pool.w2.view(-1)
                host13 = torch.empty(flat13.shape, dtype=flat13.dtype, pin_memory=True).copy_(flat13)
                host2 = torch.empty(flat2.shape, dtype=flat2.dtype, pin_memory=True).copy_(flat2)
                pool_table = torch.empty((B.ROUTER_IDS,), dtype=torch.int32, device=device)
                stats = []
                for win in windows:
                    ids_dev = torch.from_numpy(np.ascontiguousarray(win.transpose(1, 0, 2))).to(device)      # [92, T, 16]
                    missing = []
                    for l in range(LAYERS):
                        used = np.unique(win[:, l, :])
                        missing.append(np.setdiff1d(used, order[l, :slots]))
                    on_card = sum(int(np.isin(win[:, l, :], order[l, :slots]).sum()) for l in range(LAYERS))

                    def fragment():
                        copied = 0
                        for l in range(LAYERS):
                            acc.copy_(resident.run(x, ids_dev[l], w, tables[l]))
                            miss = missing[l]
                            for r0 in range(0, len(miss), rnd):
                                chunk = miss[r0:r0 + rnd]
                                k = len(chunk)
                                # the bytes of k experts, two contiguous pieces per round (the payloads are
                                # random: which bytes of the pool they land in does not change the kernel's time)
                                n13, n2 = flat13.numel() * k // rnd, flat2.numel() * k // rnd
                                flat13[:n13].copy_(host13[:n13], non_blocking=True)
                                flat2[:n2].copy_(host2[:n2], non_blocking=True)
                                copied += k
                                pool_table.fill_(-1)
                                pool_table[torch.from_numpy(chunk.astype(np.int64)).to(device)] = torch.arange(k, dtype=torch.int32, device=device)
                                acc.add_(pool.run(x, ids_dev[l], w, pool_table))
                        torch.cuda.synchronize()
                        return copied

                    fragment()
                    t0 = time.perf_counter()
                    copied = fragment()
                    secs = time.perf_counter() - t0
                    stats.append((secs, on_card / (T * B.TOPK * LAYERS), copied / LAYERS, copied * pool.bytes_per_expert / 1e9,
                                  sum(-(-len(m) // rnd) for m in missing) / LAYERS, bool(torch.isfinite(acc).all())))
                secs = float(np.mean([s[0] for s in stats]))
                print(f"[{recipe} {codebook} K{bits}{' +IH' if hadamard else ''}, {slots} resident slots, rounds of {rnd}] "
                      f"{secs:6.2f} s per fragment = {T / secs:7.0f} tokens/s for this part; pairs on resident experts "
                      f"{100 * np.mean([s[1] for s in stats]):4.1f} %; streamed per layer {np.mean([s[2] for s in stats]):5.1f} experts in "
                      f"{np.mean([s[4] for s in stats]):.1f} rounds; copied {np.mean([s[3] for s in stats]):5.1f} GB per fragment "
                      f"({pool.bytes_per_expert / 2**20:.3f} MiB per expert); finite {all(s[5] for s in stats)}", flush=True)
                del pool, host13, host2, flat13, flat2
                torch.cuda.empty_cache()
            del resident
            torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
