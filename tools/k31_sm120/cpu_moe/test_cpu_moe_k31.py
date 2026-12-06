"""Exactness of the Kimi-K3.1-Pro CPU expert kernel (libcpu_moe_k31_tp{8,4}.so) against its scalar reference, plus
layout sanity against fp64 math. No GPU.

    [K31_MODEL_DIR=<checkpoint dir>] python test_cpu_moe_k31.py [--tp 8,4] [--cpus 120-127] [--layer 1]
        [--experts 0,1,2,3] [--seeds 4] [--quick]

  1. synthetic slices x synthetic MXFP8 tokens (realistic, wide-dynamic-range, tiny and big groups that reach the
     e4m3 subnormals and FC2's truncation paths): the kernel's projections, intermediate codes + scale bytes and
     output rows must equal the scalar reference bit for bit; m = 1..6 tokens per expert, several experts per job,
     permuted output rows, non-unit vs1 / vs2, pools of 1 / 6 / all given threads.
  2. with K31_MODEL_DIR: real expert slices from the checkpoint, the same identity, and the relative error / cosine
     against fp64 math on the dequantized operands - what catches a wrong record layout or gate / up order, which
     the identity (both sides read the same record) cannot.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import k31_b12x as B  # noqa: E402
import k31_mxfp4 as K  # noqa: E402


def parse_cpus(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def hidden(T: int, rng: np.random.Generator, flavor: str) -> np.ndarray:
    """bf16 bit patterns [T, 3584] of a synthetic expert input."""
    x = rng.standard_normal((T, K.LATENT)).astype(np.float32)
    if flavor == "realistic":
        heavy = rng.permutation(K.LATENT)[:48]
        x[:, heavy] *= 12.0
        x[:, heavy[:4]] *= 8.0
    elif flavor == "wide":
        # every 32-group gets a huge outlier and a tail of tiny values: subnormal e4m3 codes everywhere
        xg = x.reshape(T, -1, 32)
        xg[:, :, 0] *= 400.0
        xg[:, :, 1:8] *= 1e-3
        xg[:, :, 8:12] *= 1e-5
    elif flavor == "tiny":
        x *= 1e-6
        x[:, ::97] *= 3e5
    elif flavor == "big":
        x *= 3e3
    return B.f32_to_bf16_bits(x)


def run_job(L: B.Lib, pool: B.Pool, arena: B.RecordArena, plan_spec: list[tuple[int, list[int]]], aq, as_, weights,
            vs1: float, vs2: float, rng: np.random.Generator) -> tuple[int, int]:
    """plan_spec = [(arena slot, [token indices])]; returns (pairs checked, mismatching pairs)."""
    ptrs = [arena.ptr(s) for s, _ in plan_spec]
    ms = [len(t) for _, t in plan_spec]
    tok = [t for _, ts in plan_spec for t in ts]
    P = len(tok)
    rows = [int(r) for r in rng.permutation(P + 3)[:P]]
    out = np.zeros((P + 3, L.N2), dtype=np.uint16)
    dbg = pool.debug_buffers(P)
    pool.run(pool.plan(ptrs, ms, tok, [float(w) for w in weights[:P]], rows), aq, as_, out, vs1, vs2, dbg)
    bad, p = 0, 0
    for s, ts in plan_spec:
        for t in ts:
            ref = L.reference_pair(arena.slot(s), aq[t], as_[t], float(weights[p]), vs1, vs2)
            ok = (np.array_equal(ref["proj"], dbg["proj"][p]) and np.array_equal(ref["q"], dbg["q"][p])
                  and np.array_equal(ref["sbytes"], dbg["sbytes"][p]) and np.array_equal(ref["out"], out[rows[p]]))
            if not ok:
                bad += 1
                if bad <= 3:
                    print(f"    MISMATCH pair {p} (slot {s}, token {t}): proj {int((ref['proj'] != dbg['proj'][p]).sum())} "
                          f"q {int((ref['q'] != dbg['q'][p]).sum())} sbytes {int((ref['sbytes'] != dbg['sbytes'][p]).sum())} "
                          f"out {int((ref['out'] != out[rows[p]]).sum())} elements differ")
            p += 1
    return P, bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tp", default="8,4")
    ap.add_argument("--cpus", default="120-127", help="CPUs for the pools (one CCD)")
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--experts", default="0,1,2,3")
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    cpus = parse_cpus(args.cpus)
    os.sched_setaffinity(0, {cpus[0]})
    total = bad_total = 0
    for tp in [int(x) for x in args.tp.split(",")]:
        L = B.load(tp)
        print(f"TP{tp}: K1 {L.K1}, {L.INTER_R} intermediate rows per rank, record {L.RECORD_BYTES:,} B")
        thread_sets = [cpus[:1], cpus[2:8] if len(cpus) >= 8 else cpus, cpus]
        seeds = 1 if args.quick else args.seeds
        # 1. synthetic
        for seed in range(seeds):
            rng = np.random.default_rng(1000 * tp + seed)
            n_rec = 4
            arena = B.RecordArena(L, n_rec)
            lo, hi = [(118, 126), (100, 127), (120, 122), (112, 122)][seed % 4]
            for i in range(n_rec):
                arena.slot(i)[:] = K.random_record(rng, tp, lo, hi)
            for flavor in ("realistic", "wide", "tiny", "big"):
                T = 6
                aq, as_ = L.rows_quant(hidden(T, rng, flavor), zero_byte=0)
                weights = rng.uniform(0.02, 0.5, 64).astype(np.float32)
                specs = [[(0, [0])], [(1, [0, 1, 2, 3, 4, 5])], [(0, [2]), (1, [0, 5]), (2, [1, 3, 4]), (3, [0, 1, 2, 3, 4, 5])]]
                for ti, th in enumerate(thread_sets):
                    pool = B.Pool(L, th)
                    for spec in (specs if not args.quick else specs[-1:]):
                        for vs1, vs2 in ((1.0, 1.0), (0.75, 1.5)):
                            n, bad = run_job(L, pool, arena, spec, aq, as_, weights, vs1, vs2, rng)
                            total += n
                            bad_total += bad
                    st = pool.stats()
                    pool.close()
                    if ti == len(thread_sets) - 1:
                        gen = 100.0 * st["fc2_general"] / max(1, st["fc2_blocks"])
                        print(f"  synthetic seed {seed} {flavor:9s} scales {lo}..{hi}: FC2 general path {gen:.2f} % of the row-blocks")
            arena.close()
        # 2. real slices
        if K.MODEL_DIR:
            experts = [int(x) for x in args.experts.split(",")]
            rng = np.random.default_rng(77 + tp)
            arena = B.RecordArena(L, len(experts))
            ranks = [int(r) for r in rng.integers(0, tp, len(experts))]
            for i, e in enumerate(experts):
                arena.slot(i)[:] = K.record_from_checkpoint(args.layer, e, ranks[i], tp)
            pool = B.Pool(L, cpus[2:8] if len(cpus) >= 8 else cpus)
            for flavor in ("realistic", "wide", "tiny", "big"):
                T = 4
                aq, as_ = L.rows_quant(hidden(T, rng, flavor), zero_byte=0)
                weights = rng.uniform(0.02, 0.5, 64).astype(np.float32)
                spec = [(i, list(range(T))) for i in range(len(experts))]
                n, bad = run_job(L, pool, arena, spec, aq, as_, weights, 1.0, 1.0, rng)
                total += n
                bad_total += bad
            # layout sanity: the kernel against fp64 math, one expert at a time, unit weights
            T = 4
            aq, as_ = L.rows_quant(hidden(T, rng, "realistic"), zero_byte=0)
            worst_rel, worst_cos = 0.0, 1.0
            for i, e in enumerate(experts):
                out = np.zeros((T, L.N2), dtype=np.uint16)
                dbg = pool.debug_buffers(T)
                pool.run(pool.plan([arena.ptr(i)], [T], list(range(T)), [1.0] * T, list(range(T))), aq, as_, out, 1.0, 1.0, dbg)
                ref = B.approx_forward(arena.slot(i), tp, aq, as_, np.ones(T))
                got = B.bf16_bits_to_f32(out).astype(np.float64)
                proj = B.bf16_bits_to_f32(dbg["proj"]).astype(np.float64)
                rel_p = float(np.linalg.norm(proj - ref["proj"]) / np.linalg.norm(ref["proj"]))
                rel = float(np.linalg.norm(got - ref["out"]) / np.linalg.norm(ref["out"]))
                cos = float((got * ref["out"]).sum() / (np.linalg.norm(got) * np.linalg.norm(ref["out"])))
                worst_rel, worst_cos = max(worst_rel, rel), min(worst_cos, cos)
                print(f"  real layer {args.layer} expert {e} rank {ranks[i]}: projections rel err {rel_p:.2e}, output rel err {rel:.2e}, cosine {cos:.6f}")
            st = pool.stats()
            pool.close()
            arena.close()
            print(f"  real slices: FC2 general path {100.0 * st['fc2_general'] / max(1, st['fc2_blocks']):.3f} % of the row-blocks; "
                  f"worst output rel err {worst_rel:.2e}, worst cosine {worst_cos:.6f}")
            if worst_cos < 0.999 or worst_rel > 0.05:
                print("  LAYOUT SANITY FAILED")
                bad_total += 1
        else:
            print("  K31_MODEL_DIR not set: real slices skipped")
    print(f"{total} pairs against the scalar reference, {bad_total} failures: {'PASS' if bad_total == 0 else 'FAIL'}")
    return 0 if bad_total == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
