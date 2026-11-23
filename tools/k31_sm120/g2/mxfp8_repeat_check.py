#!/usr/bin/env python3
"""Does b12x's MXFP8 linear (the weight-only path vLLM takes for 1-8 tokens on sm_120) give the same bits every
time? One GPU, no model: the dense shapes of Kimi-K3.1-Pro at TP8, random weights quantized as vLLM's online
quantization does, the same input over and over.

    python3 mxfp8_repeat_check.py [--tokens 1,5] [--repeats 300] [--shapes 6288x7168,1536x128,...]

Three passes per token count:
  1. every shape alone, `--repeats` calls on one stream: all outputs must equal the first;
  2. the shapes one after another in a loop (the layers of a model: different shapes, and the same shape again,
     back to back on one stream), each output against its own first;
  3. two streams at once without any ordering between them, as a model's main and auxiliary stream: one runs the
     projections of the attention, the other those of the MoE block, each output against pass 1's.
Prints the number of calls whose output differs and, for the first difference, how many elements and how large.
"""
from __future__ import annotations

import argparse
import sys
import threading

import torch

SHAPES = "6288x7168,1536x128,7168x1536,1536x7168,7168x768,3584x7168"
MAIN = ("6288x7168", "1536x128", "7168x1536", "1536x7168")   # KDA in_proj, f_b_proj, o_proj, DSA g_proj
AUX = ("3584x7168", "1536x7168", "7168x768")                  # routed down projection, shared gate/up, shared down


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", default="1,5")
    ap.add_argument("--repeats", type=int, default=300)
    ap.add_argument("--shapes", default=SHAPES)
    args = ap.parse_args()
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import _mxfp8_e4m3_quantize_torch
    from vllm.utils.b12x import get_b12x_mxfp8_linear

    mxfp8 = get_b12x_mxfp8_linear()
    dev = torch.device("cuda", 0)
    g = torch.Generator(device="cpu").manual_seed(11)
    packed = {}
    for s in [x for x in args.shapes.split(",") if x]:
        n, k = (int(v) for v in s.split("x"))
        w = (torch.randn((n, k), generator=g) * 0.02).to(torch.bfloat16).to(dev)
        values, scales = _mxfp8_e4m3_quantize_torch(w)
        packed[s] = mxfp8.pack_weight(values, scales)
    bad_total = 0
    for T in [int(t) for t in args.tokens.split(",") if t]:
        xs = {s: (torch.randn((T, int(s.split("x")[1])), generator=g) * 0.5).to(torch.bfloat16).to(dev) for s in packed}
        run = lambda s: mxfp8.mm(xs[s], packed[s], expected_m=T)  # noqa: E731
        ref = {}
        for s in packed:                                           # pass 1
            ref[s] = run(s).clone()
            bad, first = 0, None
            for _ in range(args.repeats):
                out = run(s)
                if not torch.equal(out, ref[s]):
                    bad += 1
                    if first is None:
                        d = (out.float() - ref[s].float()).abs()
                        first = (int((d > 0).sum()), float(d.max()), float(ref[s].float().abs().max()))
            torch.cuda.synchronize()
            bad_total += bad
            print(f"[{T} tokens] {s:>10s} alone: {bad} of {args.repeats} calls differ from the first"
                  + ("" if first is None else f" (first: {first[0]} elements, largest {first[1]:.3e} at magnitude {first[2]:.3e})"), flush=True)
        bad = 0                                                    # pass 2
        for _ in range(args.repeats // 4):
            for s in list(packed) + list(packed)[::-1]:
                bad += int(not torch.equal(run(s), ref[s]))
        torch.cuda.synchronize()
        bad_total += bad
        print(f"[{T} tokens] the shapes in a loop on one stream: {bad} of {args.repeats // 4 * 2 * len(packed)} calls differ", flush=True)
        counts = {}                                                # pass 3

        def worker(names, key):
            stream = torch.cuda.Stream(device=dev)
            n_bad = n = 0
            with torch.cuda.stream(stream):
                for _ in range(args.repeats):
                    for s in names:
                        if s in packed:
                            out = run(s)
                            stream.synchronize()
                            n += 1
                            n_bad += int(not torch.equal(out, ref[s]))
            counts[key] = (n_bad, n)

        threads = [threading.Thread(target=worker, args=(MAIN, "attention")), threading.Thread(target=worker, args=(AUX, "MoE block"))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for key, (n_bad, n) in counts.items():
            bad_total += n_bad
            print(f"[{T} tokens] two streams at once, the {key} stream: {n_bad} of {n} calls differ", flush=True)
    print("PASS: every call gave the first call's bits" if bad_total == 0 else f"FAIL: {bad_total} calls gave other bits")
    return 0 if bad_total == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
