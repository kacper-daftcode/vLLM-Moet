"""The CPU expert kernel of the Kimi-K3.1-Pro hybrid against b12x's compact W4A8 path with SiTU, bit for bit, on
the dumps of test_compact_situ.py. No GPU.

    python compare_compact_situ.py --dir <dump dir> [--tp 8] [--model-tables] [--max-pairs N]
    python compare_compact_situ.py --self-test <scratch dir>

A dump directory holds (test_compact_situ.py writes it on a GPU):
    records.npy            uint8 [E, record bytes]: the expert slices in the checkpoint's layout (../cpu_moe/k31_mxfp4.py)
    tables/                k31_situ_gate.f32, k31_situ_up.f32 (65,536 fp32 by bf16 pattern), b12x_ue8m0_inv.f32 (256 fp32)
    case_*.npz             a_bits [T, 3584] uint16 (the tokens, bf16 patterns), a_values [T, 3584] uint8 and a_scales
                           [T, 112] uint8 (the GPU's MXFP8 rows quant of them), ids [T, 16] int32 (-1 = no route),
                           weights [T, 16] float32, and per pair p = t * 16 + k: proj [P, 2 I] uint16 (gate | up),
                           q [P, I] uint8, sbytes [P, I / 32] uint8, out [P, 3584] uint16 (the route rows)

Per case and per stage, the number of pairs whose bytes differ from the CPU kernel's scalar reference on the GPU's
own quantized tokens: projections (FC1), the requantized intermediate (activation + MXFP8), the route rows (FC2);
and the rows quant itself (CPU quant of a_bits against a_values / a_scales). `--model-tables` uses the fp64 model
of the SiTU tables instead of the dumped ones - how far the model is from the GPU.

`--self-test`: writes a dump with the CPU kernel playing the GPU (random slices, the model tables) and compares it:
checks this script and the dump format, nothing about a GPU.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "cpu_tier"))
sys.path.insert(0, os.path.join(_HERE, "..", "cpu_moe"))


def compare_case(H, records: np.ndarray, Z, max_pairs: int = 0) -> dict:
    k = H.kernel
    Z = dict(Z)   # an NpzFile reads an array again on every access
    a_bits, aq, as_ = Z["a_bits"], np.ascontiguousarray(Z["a_values"]), np.ascontiguousarray(Z["a_scales"])
    ids, weights = Z["ids"], Z["weights"]
    T, topk = ids.shape
    cq, cs = k.rows_quant(a_bits, zero_byte=0)
    out = dict(tokens=T, quant_rows_bad=int((cq != aq).any(axis=1).sum() + (cs != as_).any(axis=1).sum()), pairs=0, proj=0, q=0,
               sbytes=0, out=0, zero_rows_bad=0, first=None)
    for p in range(T * topk):
        if max_pairs and out["pairs"] >= max_pairs:
            break
        t, e = p // topk, int(ids[p // topk, p % topk])
        if e < 0:   # no route: the GPU writes a zero row
            out["zero_rows_bad"] += int(Z["out"][p].any())
            continue
        ref = k.reference_pair(records[e], aq[t], as_[t], float(weights[t, p % topk]))
        d = dict(proj=int((ref["proj"] != Z["proj"][p]).sum()), q=int((ref["q"] != Z["q"][p]).sum()),
                 sbytes=int((ref["sbytes"] != Z["sbytes"][p]).sum()), out=int((ref["out"] != Z["out"][p]).sum()))
        out["pairs"] += 1
        for name, n in d.items():
            out[name] += int(n > 0)
        if out["first"] is None and any(d.values()):
            out["first"] = dict(pair=p, token=t, expert=e, **d)
    return out


def run(dump_dir: str, tp: int, model_tables: bool, max_pairs: int) -> int:
    from cpu_tier import host_lib

    H = host_lib(tp)
    if not model_tables:
        H.init_tables(os.path.join(dump_dir, "tables"))
    records = np.load(os.path.join(dump_dir, "records.npy"), mmap_mode="r")
    assert records.shape[1] == H.RECORD_BYTES, (records.shape, H.RECORD_BYTES)
    cases = sorted(glob.glob(os.path.join(dump_dir, "case_*.npz")))
    assert cases, f"no case_*.npz in {dump_dir}"
    bad = 0
    print(f"{len(cases)} case(s), {records.shape[0]} expert slices (TP{tp}), tables: {'the fp64 model' if model_tables else 'the dump'}")
    for path in cases:
        r = compare_case(H, records, np.load(path), max_pairs)
        ok = not (r["proj"] or r["q"] or r["sbytes"] or r["out"] or r["zero_rows_bad"] or r["quant_rows_bad"])
        bad += int(not ok)
        print(f"  {os.path.basename(path)}: {r['tokens']} tokens, {r['pairs']} pairs; pairs that differ: projections {r['proj']}, "
              f"intermediate codes {r['q']}, intermediate scales {r['sbytes']}, route rows {r['out']}; nonzero no-route rows "
              f"{r['zero_rows_bad']}; token rows whose quant differs {r['quant_rows_bad']}: {'identical' if ok else 'DIFFERENT'}")
        if r["first"]:
            f = r["first"]
            print(f"    first differing pair {f['pair']} (token {f['token']}, expert {f['expert']}): {f['proj']} projection elements, "
                  f"{f['q']} codes, {f['sbytes']} scale bytes, {f['out']} output elements")
    print("PASS" if bad == 0 else f"FAIL ({bad} of {len(cases)} cases differ)")
    return 0 if bad == 0 else 1


def write_self_test(dump_dir: str, tp: int) -> None:
    """The dump test_compact_situ.py would write, with the CPU kernel's reference in the GPU's place."""
    import k31_b12x as B
    import k31_mxfp4 as K
    from cpu_tier import host_lib
    from test_cpu_moe_k31 import hidden

    H = host_lib(tp)
    k = H.kernel
    rng = np.random.default_rng(3)
    E, T, topk = 20, 3, K.TOPK
    records = np.stack([K.random_record(rng, tp) for _ in range(E)])
    os.makedirs(os.path.join(dump_dir, "tables"), exist_ok=True)
    np.save(os.path.join(dump_dir, "records.npy"), records)
    gate, up = B.situ_tables()
    gate.tofile(os.path.join(dump_dir, "tables", "k31_situ_gate.f32"))
    up.tofile(os.path.join(dump_dir, "tables", "k31_situ_up.f32"))
    B.inv_table().tofile(os.path.join(dump_dir, "tables", "b12x_ue8m0_inv.f32"))
    a_bits = hidden(T, rng, "realistic")
    aq, as_ = k.rows_quant(a_bits, zero_byte=0)
    ids = np.stack([rng.permutation(E)[:topk] for _ in range(T)]).astype(np.int32)
    ids[1, 5] = -1
    weights = rng.uniform(0.02, 0.5, (T, topk)).astype(np.float32)
    P = T * topk
    proj = np.zeros((P, k.N13), dtype=np.uint16)
    q = np.zeros((P, k.K2), dtype=np.uint8)
    sb = np.zeros((P, k.B2), dtype=np.uint8)
    out = np.zeros((P, k.N2), dtype=np.uint16)
    for p in range(P):
        t, e = p // topk, int(ids[p // topk, p % topk])
        if e < 0:
            continue
        ref = k.reference_pair(records[e], aq[t], as_[t], float(weights[t, p % topk]))
        proj[p], q[p], sb[p], out[p] = ref["proj"], ref["q"], ref["sbytes"], ref["out"]
    np.savez(os.path.join(dump_dir, f"case_m{T}.npz"), a_bits=a_bits, a_values=aq, a_scales=as_, ids=ids, weights=weights,
             proj=proj, q=q, sbytes=sb, out=out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="")
    ap.add_argument("--self-test", default="", help="a scratch directory: write a CPU-made dump there and compare it")
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--model-tables", action="store_true")
    ap.add_argument("--max-pairs", type=int, default=0, help="per case (0 = all)")
    args = ap.parse_args()
    if args.self_test:
        write_self_test(args.self_test, args.tp)
        rc = run(args.self_test, args.tp, False, args.max_pairs)
        # a corrupted dump must be reported: one projection element, one route-row element, one no-route row
        path = sorted(glob.glob(os.path.join(args.self_test, "case_*.npz")))[0]
        Z = dict(np.load(path))
        Z["proj"][0, 7] ^= 1
        Z["out"][2, 100] ^= 0x8000
        Z["out"][16 + 5, 0] = 1
        np.savez(path, **Z)
        from cpu_tier import host_lib
        r = compare_case(host_lib(args.tp), np.load(os.path.join(args.self_test, "records.npy")), np.load(path))
        caught = r["proj"] == 1 and r["out"] == 1 and r["zero_rows_bad"] == 1 and r["q"] == 0 and r["sbytes"] == 0
        print(f"corrupted dump: {r['proj']} projection pair, {r['out']} route-row pair, {r['zero_rows_bad']} no-route row reported: "
              f"{'as expected' if caught else 'WRONG'}")
        return 0 if rc == 0 and caught else 1
    if not args.dir:
        ap.error("--dir or --self-test")
    return run(args.dir, args.tp, args.model_tables, args.max_pairs)


if __name__ == "__main__":
    sys.exit(main())
