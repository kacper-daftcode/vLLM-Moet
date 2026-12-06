#!/usr/bin/env python3
"""The CPU expert kernel of the Kimi-K3.1-Pro hybrid against b12x's own oracle for W4A8-MX experts with SiTU
(b12x.moe._shared.kernels.reference.moe_reference_w4a8_mx), numerically. No GPU.

The kernel's bit-level model of b12x's compact path is otherwise checked against itself and, on a card, against the
GPU. The oracle shares no code with it: a float model of MXFP8 activations times FP4 weights that b12x's tests hold
their kernels to (cosine above 0.998). Agreement here says that the kernel reads a checkpoint-layout record the way
b12x reads the same tensors (gate rows first, nibble order, block scales), and applies SiTU with the model's
constants, the MXFP8 requantization of the intermediate and the route weights. It cannot say anything about bit
identity: the oracle keeps fp32 where the compact path rounds projections and route rows to bf16, and has exact
tanh and sigmoid where the kernel has tables.

    python3 compare_b12x_reference.py [--tp 8] [--experts 20] [--tokens 4] [--seed 5] [--store-file FILE] [--site DIR]

Random expert slices by default; `--store-file` takes the first --experts records of a store file (real weights).
Reported: the cosine and relative difference of the layer outputs (the top-16 sum per token) and the lowest cosine
of a single route row; as a control, the same with the oracle reading the two FC1 halves the other way round, which
must fail. Needs torch, FlashInfer's b12x (`--site`: the directory holding `flashinfer` when it is not installed)
and the host library (../cpu_tier/build.sh).
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "cpu_tier"))
sys.path.insert(0, os.path.join(_HERE, "..", "cpu_moe"))
THRESHOLD = 0.998   # b12x's own tolerance between its kernels and this oracle


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--experts", type=int, default=20)
    ap.add_argument("--tokens", type=int, default=4)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--store-file", default="")
    ap.add_argument("--site", default=None)
    args = ap.parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    if args.site:
        sys.path[:0] = [args.site, os.path.join(args.site, "flashinfer", "experimental", "b12x", "_compat")]
    import torch

    import k31_b12x as B
    import k31_mxfp4 as K
    from b12x.moe._shared.kernels.reference import moe_reference_w4a8_mx
    from cpu_tier import host_lib
    from test_cpu_moe_k31 import hidden

    k = host_lib(args.tp).kernel
    rng = np.random.default_rng(args.seed)
    E, T, topk, ir = args.experts, args.tokens, K.TOPK, K.inter_r(args.tp)
    assert E >= topk
    if args.store_file:
        records = np.fromfile(args.store_file, dtype=np.uint8, count=E * k.RECORD_BYTES).reshape(E, k.RECORD_BYTES)
        source = f"the first {E} records of {args.store_file}"
    else:
        records = np.stack([K.random_record(rng, args.tp) for _ in range(E)])
        source = f"{E} random slices"
    parts = [K.split_record(records[e], args.tp) for e in range(E)]
    w13 = torch.from_numpy(np.stack([np.concatenate([p["w1n"], p["w3n"]], axis=0) for p in parts]).copy())
    w13s = torch.from_numpy(np.stack([np.concatenate([p["w1s"], p["w3s"]], axis=0) for p in parts]).copy())
    w2 = torch.from_numpy(np.stack([p["w2n"] for p in parts]).copy())
    w2s = torch.from_numpy(np.stack([p["w2s"] for p in parts]).copy())
    ones = torch.ones(E, dtype=torch.float32)
    a_bits = hidden(T, rng, "realistic")
    ids = np.stack([rng.permutation(E)[:topk] for _ in range(T)]).astype(np.int32)
    weights = rng.uniform(0.02, 0.5, (T, topk)).astype(np.float32)
    x = torch.from_numpy(B.bf16_bits_to_f32(a_bits).copy())

    # the CPU kernel: its scalar reference per pair on its own rows quant, the route rows summed per token
    aq, as_ = k.rows_quant(a_bits, zero_byte=0)
    rows = np.zeros((T, topk, K.LATENT), dtype=np.float32)
    for t in range(T):
        for j in range(topk):
            rows[t, j] = B.bf16_bits_to_f32(k.reference_pair(records[ids[t, j]], aq[t], as_[t], float(weights[t, j]))["out"])
    cpu = torch.from_numpy(rows.sum(axis=1))

    def oracle(ids_t, weights_t, x_t, layout: str) -> torch.Tensor:
        return moe_reference_w4a8_mx(x_t, w13, w13s, None, ones, w2, w2s, None, ones, ids_t, weights_t, E, K.LATENT, ir,
                                     activation="situ", w13_layout=layout)

    def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
        return float(torch.nn.functional.cosine_similarity(a.flatten().double(), b.flatten().double(), dim=0))

    ids_t, weights_t = torch.from_numpy(ids), torch.from_numpy(weights)
    ref = oracle(ids_t, weights_t, x, "w31")
    cos = cosine(cpu, ref)
    rel = float((cpu.double() - ref.double()).norm() / ref.double().norm())
    # single route rows: the oracle on one pair at a time
    lowest = 1.0
    for t in range(T):
        for j in range(0, topk, 5):
            one = oracle(ids_t[t:t + 1, j:j + 1], weights_t[t:t + 1, j:j + 1], x[t:t + 1], "w31")
            lowest = min(lowest, cosine(torch.from_numpy(rows[t, j]), one[0]))
    swapped = cosine(cpu, oracle(ids_t, weights_t, x, "w13"))
    ok = cos > THRESHOLD and lowest > THRESHOLD and swapped < THRESHOLD
    print(f"TP{args.tp} ({ir} rows per rank), {source}, {T} tokens x top-{topk}: the CPU kernel's layer outputs against b12x's "
          f"oracle: cosine {cos:.6f}, relative difference {rel:.2e}; lowest cosine of a single route row ({T * len(range(0, topk, 5))} "
          f"checked) {lowest:.6f}; control, the oracle with the FC1 halves swapped: cosine {swapped:.4f}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
