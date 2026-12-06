"""b12x's prepared W4A8 weight layout on a GPU against b12x_layout.py's tables, in the Kimi-K3.1-Pro slice geometry:
the permutations the hybrid's repack kernels use must be what b12x's own preparation produces for the weights vLLM
hands it (w4a8_mx, MXFP4 sources, SiTU, gate-first w13). Runs in the serving image on one sm_120 GPU:

    python3 b12x_layout_probe.py --out <tables dir> [--tp 8] [--device 0 | cpu] [--derive]

NOT YET RUN ON A GPU. `--device cpu` prepares host tensors through the same public calls (b12x has a CPU repack
path at these geometries) and runs step 3 with the extension's kernels built for the host (cuda_host_emu.py: the
kernels' logic, not the GPU's code). All three steps have run that way, against FlashInfer 0.7.3's b12x.

  1. Three sets of random expert slices (every FP4 code but -0, which vLLM turns into +0 before b12x sees the
     weights; scale bytes 100..140) are prepared by b12x; the prepared storages must equal the gather of the logical
     bytes through the formula tables, byte for byte. If they do, the tables are written to --out.
  2. If they do not (or with --derive): the layout is measured instead - bit-plane inputs (nibble / byte i = bit b of
     i) read the source index of every prepared element, two experts confirm the per-expert stride, the three random
     sets verify the result - and the measured tables are written, with a report of where they leave the formulas.
  3. Not with --no-repack: the hybrid's own repack kernels (cpu_tier_cuda.cu) with the written tables -
     the slices as checkpoint-layout records, with -0 codes put back in half of their zero codes (a checkpoint
     has them; the kernels must clear them as vLLM does) -
     the slices as checkpoint-layout records staged and repacked into pool slots (stage_records + repack_batch: the
     streamed prefill; promote_batch: a promotion with its slot-table entry) must equal b12x's prepared storages of
     the same slices, the other slots untouched.

Exit: 0 = tables written that reproduce b12x's preparation here (b12x_layout.json says which kind) and, on a GPU, the
repack kernels reproduce it through them; 1 otherwise.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import os
import sys
import time

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import b12x_layout as BL  # noqa: E402

E_PROBE = 2
ATTR = dict(w13="w13_rp", w13s="w13_sfb", w2="w2_rp", w2s="w2_sfb")


def shapes(ir: int) -> dict:
    return dict(w13=(E_PROBE, 2 * ir, BL.HID // 2), w13s=(E_PROBE, 2 * ir, BL.HID // 32), w2=(E_PROBE, BL.HID, ir // 2),
                w2s=(E_PROBE, BL.HID, ir // 32))


def prepared_bytes(logical: dict, ir: int, device) -> dict:
    """The logical slices (uint8 arrays in shapes()) through b12x's preparation -> the prepared storages as flat
    uint8 per expert. The calls of vLLM's B12xExperts._prepare_experts; the inputs are copies (the preparation
    reuses its inputs' storage, and a host tensor made from an array would share the array's)."""
    from b12x.moe import fused_moe

    t = {k: torch.tensor(np.ascontiguousarray(v), device=device) for k, v in logical.items()}
    ones = torch.ones(E_PROBE, dtype=torch.float32, device=device)
    plan = fused_moe.plan_weights(quant_modes="w4a8_mx", source_format="fp4_e8m0_k32", activation="situ",
                                  params_dtype=torch.bfloat16, num_experts=E_PROBE, hidden_size=BL.HID, intermediate_size=ir,
                                  w13_layout="w31")
    prepared = fused_moe.prepare_weights(plan=plan, w1_fp4=t["w13"], w1_blockscale=t["w13s"], w1_global_scale=ones, a1_gscale=ones,
                                         w2_fp4=t["w2"], w2_blockscale=t["w2s"], w2_global_scale=ones, a2_gscale=ones,
                                         params_dtype=torch.bfloat16)
    rep = prepared.representation_for("w4a8_mx")
    if rep is None or getattr(rep, "n64_repack", False):
        raise RuntimeError("b12x did not materialize the ordinary repacked W4A8 layout for this geometry")
    if device.type == "cuda":
        torch.cuda.synchronize()
    out = {}
    for name, attr in ATTR.items():
        v = getattr(rep, attr)
        out[name] = v.contiguous().view(torch.uint8).reshape(E_PROBE, -1).cpu().numpy().copy()
        out[name + "_meta"] = (tuple(v.shape), str(v.dtype))
    return out


def random_logical(rng: np.random.Generator, ir: int) -> dict:
    sh = shapes(ir)
    out = {}
    for name in ("w13", "w2"):
        nib = rng.integers(0, 16, size=int(np.prod(sh[name])) * 2).astype(np.uint8)
        nib[nib == 8] = 0   # -0 is canonicalized before b12x
        out[name] = BL.pack(nib).reshape(sh[name])
    for name in ("w13s", "w2s"):
        out[name] = rng.integers(100, 141, size=sh[name]).astype(np.uint8)
    return out


def mismatches(tab: dict, logical: dict, prepared: dict) -> dict:
    """Bytes of the prepared storages that differ from the gather of the logical bytes through `tab`, per storage."""
    bad = {name: 0 for name in BL.NAMES}
    for e in range(E_PROBE):
        want = BL.gather(tab, *(logical[name][e].reshape(-1) for name in BL.NAMES))
        for name in BL.NAMES:
            if want[name].size != prepared[name][e].size:
                bad[name] += max(want[name].size, prepared[name][e].size)
            else:
                bad[name] += int((want[name] != prepared[name][e]).sum())
    return bad


def derive(ir: int, device, t0: float) -> dict:
    """The layout measured through bit planes: element i of a logical input holds bit b of i in pass b."""
    sh = shapes(ir)
    n_in = dict(w13=2 * ir * BL.HID, w13s=2 * ir * (BL.HID // 32), w2=BL.HID * ir, w2s=BL.HID * (ir // 32))   # nibbles / bytes per expert
    bits = {k: int(np.ceil(np.log2(v))) for k, v in n_in.items()}
    planes = {k: [] for k in n_in}
    for b in range(max(bits.values())):
        logical = {}
        for name in BL.NAMES:
            per = ((np.arange(n_in[name], dtype=np.int64) >> b) & 1).astype(np.uint8) if b < bits[name] else np.zeros(n_in[name], np.uint8)
            if name in ("w13", "w2"):
                per = BL.pack(per)
            logical[name] = np.stack([per] * E_PROBE).reshape(sh[name])
        res = prepared_bytes(logical, ir, device)
        for name in BL.NAMES:
            if b < bits[name]:
                planes[name].append(np.stack([BL.nibbles(row) for row in res[name]]) if name in ("w13", "w2") else res[name])
        print(f"  bit {b} done ({time.perf_counter() - t0:.0f} s)", flush=True)
    tab = {}
    for name in BL.NAMES:
        pl = np.stack(planes[name]).astype(np.int64)   # [bits, experts, elements]
        full = (pl << np.arange(pl.shape[0])[:, None, None]).sum(axis=0)
        if full.shape[1] != n_in[name]:
            raise RuntimeError(f"{name}: {full.shape[1]} prepared elements per expert for {n_in[name]} logical ones (tail tiles?)")
        if not np.array_equal(full[0], full[1]):
            raise RuntimeError(f"{name}: the two experts have different maps")
        if not np.array_equal(np.sort(full[0]), np.arange(n_in[name])):
            raise RuntimeError(f"{name}: the measured map is not a permutation")
        tab[name] = full[0].astype(np.int32)
    return tab


def check_repack(tab: dict, tp: int, ir: int, device, logical: dict, prepared: dict) -> bool:
    """The extension's repack kernels through `tab` against b12x's prepared storages of the same slices."""
    from cpu_tier_gpu import tier_ext

    ext = tier_ext(device, tp)
    recs = np.stack([np.concatenate([logical["w13"][e, :ir].reshape(-1), logical["w13s"][e, :ir].reshape(-1),
                                     logical["w13"][e, ir:].reshape(-1), logical["w13s"][e, ir:].reshape(-1),
                                     logical["w2"][e].reshape(-1), logical["w2s"][e].reshape(-1)]) for e in range(E_PROBE)])
    rec_bytes = int(recs.shape[1])   # the record: w1 | w1 scales | w3 | w3 scales | w2 | w2 scales
    # a checkpoint's records hold -0 codes: half of the zero codes of the nibble sections become -0 (0x8)
    rng = np.random.default_rng(2)
    w1n, w1s, w2n = ir * (BL.HID // 2), ir * (BL.HID // 32), BL.HID * (ir // 2)
    n_neg = 0
    for a, b in ((0, w1n), (w1n + w1s, 2 * w1n + w1s), (2 * (w1n + w1s), 2 * (w1n + w1s) + w2n)):
        sec = recs[:, a:b]
        for shift in (0, 4):
            flip = (((sec >> shift) & 0xF) == 0) & (rng.random(sec.shape) < 0.5)
            sec[flip] |= np.uint8(0x8 << shift)
            n_neg += int(flip.sum())
    lay = [torch.from_numpy(tab[name]).to(device) for name in BL.NAMES]
    n_slots, n_experts = 5, 16
    pool = [torch.zeros(n_slots, prepared[name].shape[1] // 4, dtype=torch.int32, device=device) for name in BL.NAMES]
    ptrs = [int(recs[e].ctypes.data) for e in range(E_PROBE)]
    staging = torch.empty(E_PROBE, rec_bytes, dtype=torch.uint8, device=device)
    ext.stage_records(staging, ptrs)
    ext.repack_batch(staging, *lay, *pool, [3, 1])                        # slice 0 -> slot 3, slice 1 -> slot 1
    slot_table = torch.full((n_experts,), -1, dtype=torch.int32, device=device)
    one = torch.empty(rec_bytes, dtype=torch.uint8, device=device)
    ext.promote_batch(one, *lay, *pool, slot_table, [ptrs[0]], [7], [4])   # slice 0 as expert 7 -> slot 4
    if device.type == "cuda":
        torch.cuda.synchronize()
    bad, stray = {}, 0
    for name, p in zip(BL.NAMES, pool):
        got = p.view(torch.uint8).view(n_slots, -1).cpu().numpy()
        bad[name] = int((got[3] != prepared[name][0]).sum() + (got[1] != prepared[name][1]).sum() + (got[4] != prepared[name][0]).sum())
        stray += int(got[0].any()) + int(got[2].any())
    table = slot_table.cpu().numpy()
    table_ok = int(table[7]) == 4 and int((table >= 0).sum()) == 1
    ok = not any(bad.values()) and stray == 0 and table_ok
    how = "repack kernels" if device.type == "cuda" else "repack kernels, built for the host,"
    print(f"{how} (record {rec_bytes:,} B, {n_neg:,} of the records' zero codes as -0) against b12x's preparation: bytes "
          f"that differ in the three written slots "
          + ", ".join(f"{k} {v}" for k, v in bad.items()) + f"; untouched slots written: {stray}; the promotion's slot-table entry: "
          f"{'ok' if table_ok else 'WRONG'}: {'the kernels reproduce the preparation' if ok else 'MISMATCH'}", flush=True)
    return ok


def flashinfer_version() -> str:
    """The installed distribution's version if b12x is imported from it, else a source tree's b12x by its place."""
    import b12x

    root = os.path.dirname(os.path.abspath(b12x.__spec__.origin))
    try:
        dist = importlib.metadata.distribution("flashinfer-python")
    except importlib.metadata.PackageNotFoundError:
        return f"not installed (b12x from {root})"
    site = os.path.abspath(str(dist.locate_file("")))
    return dist.version if os.path.commonpath([root, site]) == site else f"a source tree (b12x from {root})"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--device", default="0", help="a CUDA device index, or cpu")
    ap.add_argument("--derive", action="store_true", help="measure the layout even if the formula tables pass")
    ap.add_argument("--no-repack", action="store_true", help="skip the check of the extension's repack kernels")
    args = ap.parse_args()
    if args.device == "cpu":
        device, where = torch.device("cpu"), "the host (b12x's CPU repack path, no GPU)"
    else:
        device = torch.device("cuda", int(args.device))
        torch.cuda.set_device(device)
        where = torch.cuda.get_device_name(device)
    ir = BL.INTER // args.tp
    t0 = time.perf_counter()
    fi_version = flashinfer_version()
    meta = dict(gpu=where, flashinfer=fi_version)
    formula = BL.tables(args.tp)
    rng = np.random.default_rng(1)
    trials = [random_logical(rng, ir) for _ in range(3)]
    prepared = [prepared_bytes(tr, ir, device) for tr in trials]
    print(f"TP{args.tp} ({ir} rows per rank) on {meta['gpu']}, FlashInfer {fi_version}; prepared storages of {E_PROBE} experts: "
          + ", ".join(f"{name} {prepared[0][name + '_meta'][0]} {prepared[0][name + '_meta'][1]}" for name in BL.NAMES), flush=True)
    bad = {name: sum(mismatches(formula, tr, pr)[name] for tr, pr in zip(trials, prepared)) for name in BL.NAMES}
    formula_ok = not any(bad.values())
    print("formula tables against b12x's preparation, 3 random sets: bytes that differ " + ", ".join(f"{k} {v}" for k, v in bad.items())
          + f": {'the tables are the layout b12x prepares here' if formula_ok else 'NOT the layout'}", flush=True)
    note = ""
    if formula_ok and not args.derive:
        tab = formula
        BL.save(tab, args.out, args.tp, origin="formulas, equal to b12x's preparation (3 random sets)", **meta)
    else:
        print("measuring the layout through bit planes", flush=True)
        try:
            tab = derive(ir, device, t0)
        except RuntimeError as ex:
            print(f"the layout could not be measured: {ex}\nFAIL")
            return 1
        bad_m = {name: sum(mismatches(tab, tr, pr)[name] for tr, pr in zip(trials, prepared)) for name in BL.NAMES}
        same = {name: bool(np.array_equal(tab[name], formula[name])) for name in BL.NAMES}
        print("measured tables against the 3 random sets: bytes that differ " + ", ".join(f"{k} {v}" for k, v in bad_m.items())
              + "; equal to the formula tables: " + ", ".join(f"{k} {v}" for k, v in same.items()), flush=True)
        if any(bad_m.values()):
            print("the measured tables do not reproduce the preparation either (not a pure permutation of the inputs?)\nFAIL")
            return 1
        BL.save(tab, args.out, args.tp, origin="measured through bit planes of b12x's preparation", equal_to_formulas=same, **meta)
        if not all(same.values()):
            note = " (the measured layout differs from b12x_layout.py's formulas: the formulas need a correction)"
    print(f"wrote {args.out}/b12x_layout_*.npy ({time.perf_counter() - t0:.0f} s)", flush=True)
    ok = True
    if not args.no_repack:
        ok = check_repack(tab, args.tp, ir, device, trials[0], prepared[0])
    print(("PASS" if ok else "FAIL") + note)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
