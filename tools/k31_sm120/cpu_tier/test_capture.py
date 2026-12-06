"""The calibration capture of the runtime (CAPTURE_DIR) on made-up calls. No GPU, no model.

    python test_capture.py
    python test_capture.py --check-dir DIR     the files a run of the runtime left in DIR (any run with the capture
                                               on): no error file; per layer the H, x and r files agree with each
                                               other

The capture adds, per hybrid layer, the Hessian of the experts' input of every call above 8 tokens and keeps a
strided sample of the input rows; a layer is written once it has seen CAPTURE_TOKENS tokens, and every layer when
the flush file appears. Checked here on host tensors:

  1. H of the written file equals the sum of x^T x over the calls it has seen, the count equals their rows;
  2. the kept rows are every CAPTURE_STRIDE-th row of the calls put end to end, capped at CAPTURE_ROWS;
  3. the file of a layer appears when its count reaches CAPTURE_TOKENS, not before;
  4. the flush file writes every layer with the calls seen before the flushing call and is renamed;
  5. with the router's ids and weights: the routes of the kept rows, and per expert the routed tokens, the sum of
     squared weights and the weighted first and second moments equal a pair-by-pair sum (a pair without a route,
     id -1, counts nowhere); rows far above their call's median norm are counted, their energy summed, the first
     ones kept; the sum of the rows;
  6. a layer named in CAPTURE_FULL keeps every row and its route;
  0. nothing is recorded before the begin file exists.
"""
from __future__ import annotations

import os
import sys
import tempfile

import torch



def check_dir(d: str) -> int:
    import glob
    err = os.path.join(d, "error")
    ok = not os.path.exists(err)
    print("error file:", "none" if ok else open(err).read().strip())
    hs = sorted(glob.glob(os.path.join(d, "H_layer*.pt")))
    for h in hs:
        nn = h[-5:-3]
        H = torch.load(h, weights_only=False)
        xp, rp = os.path.join(d, f"x_layer{nn}.pt"), os.path.join(d, f"r_layer{nn}.pt")
        if not (os.path.exists(xp) and os.path.exists(rp)):
            print(f"layer file {nn}: the x or the r file is missing")
            ok = False
            continue
        x, r = torch.load(xp, weights_only=False), torch.load(rp, weights_only=False)
        k, width = int(r["ids"].shape[1]), int(H["H"].shape[0])
        pairs = int(r["tokens"].sum())
        good = (r["count"] == H["count"] and r["ids"].shape[0] == x.shape[0] == r["w"].shape[0] and x.shape[1] == width
                and 0 < pairs <= H["count"] * k
                and abs(r["energy"] - float(H["H"].double().diagonal().sum())) <= 1e-4 * r["energy"]
                and tuple(r["m1"].shape) == (r["tokens"].numel(), width) == tuple(r["m2"].shape)
                and bool(torch.isfinite(r["m1"]).all()) and bool(torch.isfinite(r["m2"]).all()) and bool((r["m2"] >= 0).all())
                and bool(((r["tokens"] > 0) == (r["w2"] > 0)).all()) and tuple(r["s1"].shape) == (width,))
        ok &= bool(good)
        print(f"layer file {nn}: {H['count']} tokens, {x.shape[0]} rows, {r['tokens'].numel()} experts, top-{k}, {pairs} routed "
              f"pairs, {r['big_count']} big rows: {'OK' if good else 'BAD'}")
    print(f"{len(hs)} layers written -> {'PASS' if ok and hs else 'FAIL'}")
    return 0 if ok and hs else 1


if len(sys.argv) == 3 and sys.argv[1] == "--check-dir":
    sys.exit(check_dir(sys.argv[2]))

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
_DIR = tempfile.mkdtemp(prefix="k31-capture-test-")
os.environ["VLLM_MOET_K31_CPU_TIER_CAPTURE_DIR"] = _DIR
os.environ["VLLM_MOET_K31_CPU_TIER_CAPTURE_ROWS"] = "40"
os.environ["VLLM_MOET_K31_CPU_TIER_CAPTURE_STRIDE"] = "7"
os.environ["VLLM_MOET_K31_CPU_TIER_CAPTURE_TOKENS"] = "250"
os.environ["VLLM_MOET_K31_CPU_TIER_CAPTURE_FULL"] = "4,9"
import vllm_moet_k31_cpu_tier as R  # noqa: E402


def main() -> int:
    width, sizes = 48, (100, 33, 120, 64, 9)
    g = torch.Generator().manual_seed(5)
    calls = [(torch.randn(n, width, generator=g) * 3).to(torch.bfloat16) for n in sizes]
    ok = True
    # ---- before the begin file: calls leave no trace ----
    for li in (0, 1):
        R._capture(li, torch.ones(300, width))
    ok0 = not R.S.capture and not os.listdir(_DIR)
    print(f"0. calls before the begin file are not recorded: {ok0}")
    open(os.path.join(_DIR, "begin"), "w").close()
    # ---- layers 0 and 1 see the same calls; the files appear at the call that reaches 250 tokens ----
    seen = 0
    for i, x in enumerate(calls):
        for li in (0, 1):
            R._capture(li, x)
        seen += x.shape[0]
        have = os.path.exists(os.path.join(_DIR, "H_layer00.pt"))
        ok &= have == (seen >= 250 or have)
        if seen < 250:
            ok &= not have
        elif seen - x.shape[0] < 250:
            ok &= have and os.path.exists(os.path.join(_DIR, "H_layer01.pt"))
            at = i
    cap = torch.load(os.path.join(_DIR, "H_layer00.pt"), weights_only=False)
    xs = torch.load(os.path.join(_DIR, "x_layer00.pt"), weights_only=False)
    upto = torch.cat([c.float() for c in calls[:at + 1]])
    H = (upto.double().T @ upto.double())
    rel = float((cap["H"].double() - H).abs().max() / H.abs().max())
    ok1 = cap["count"] == upto.shape[0] and rel < 1e-5 and cap["H"].dtype == torch.float32
    rows = torch.cat([c for c in calls[:at + 1]])[::7][:40].to(torch.float16)
    ok2 = xs.dtype == torch.float16 and xs.shape == rows.shape and bool(torch.equal(xs, rows))
    print(f"1. H == sum x^T x of the {at + 1} calls seen (max rel diff {rel:.1e}), count {cap['count']}: {ok1}")
    print(f"2. kept rows == every 7th row across the calls, capped at 40 ({tuple(xs.shape)}): {ok2}")
    print(f"3. written at the call that reached 250 tokens (call {at}), not before: {ok}")
    # ---- flush: every layer, with the calls seen before the flushing call of layer 0 ----
    open(os.path.join(_DIR, "flush"), "w").close()
    extra = (torch.randn(20, width, generator=g)).to(torch.bfloat16)
    R._capture(0, extra)
    cap0 = torch.load(os.path.join(_DIR, "H_layer00.pt"), weights_only=False)
    cap1 = torch.load(os.path.join(_DIR, "H_layer01.pt"), weights_only=False)
    allx = torch.cat([c.float() for c in calls])
    Hall = allx.double().T @ allx.double()
    ok4 = (cap0["count"] == cap1["count"] == allx.shape[0]
           and float((cap0["H"].double() - Hall).abs().max() / Hall.abs().max()) < 1e-5
           and bool(torch.equal(cap0["H"], cap1["H"]))
           and os.path.exists(os.path.join(_DIR, "flushed")) and not os.path.exists(os.path.join(_DIR, "flush")))
    print(f"4. flush: both layers written with the {len(calls)} calls before the flushing one ({cap0['count']} tokens), "
          f"file renamed: {ok4}")
    # ---- routes: layer 2 with ids / weights over 12 experts, 3 per token, some pairs without a route, three big rows ----
    E, K = 12, 3
    rc = [(torch.randn(n, width, generator=g) * 2).to(torch.bfloat16) for n in (90, 41, 77)]
    rc[1][5] *= 9
    rc[1][17] *= 12
    rc[2][0] *= 7
    ri = [torch.rand(c.shape[0], E, generator=g).topk(K, dim=1).indices.to(torch.int32) for c in rc]
    rw = [torch.rand(c.shape[0], K, generator=g).to(torch.bfloat16) for c in rc]
    ri[0][3, 1] = -1
    ri[2][10, 0] = -1
    for x, i, w in zip(rc, ri, rw):
        R._capture(2, x, i, w, E)
    R._capture_write(2)
    r = torch.load(os.path.join(_DIR, "r_layer02.pt"), weights_only=False)
    xs2 = torch.load(os.path.join(_DIR, "x_layer02.pt"), weights_only=False)
    X, I = torch.cat([c.float() for c in rc]).double(), torch.cat(ri)
    W = torch.cat([w.float() for w in rw]).double()
    tokens, w2 = torch.zeros(E, dtype=torch.int64), torch.zeros(E, dtype=torch.float64)
    m1, m2 = torch.zeros(E, width, dtype=torch.float64), torch.zeros(E, width, dtype=torch.float64)
    for t in range(X.shape[0]):
        for k in range(K):
            e = int(I[t, k])
            if e < 0:
                continue
            tokens[e] += 1
            w2[e] += W[t, k] ** 2
            m1[e] += W[t, k] ** 2 * X[t]
            m2[e] += W[t, k] ** 2 * X[t] ** 2
    kept_w = (W * (I >= 0))[::7][:40].to(torch.float16)
    n2 = (X ** 2).sum(1)
    big_rows = torch.cat([c.float()[(c.float() ** 2).sum(1) > 16 * (c.float() ** 2).sum(1).median()] for c in rc])
    rel1 = float((r["m1"].double() - m1).abs().max() / m1.abs().max())
    rel2 = float((r["m2"].double() - m2).abs().max() / m2.abs().max())
    ok5 = (bool(torch.equal(r["tokens"], tokens)) and float((r["w2"] - w2).abs().max()) < 1e-5 and rel1 < 1e-5 and rel2 < 1e-5
           and r["ids"].dtype == torch.int16 and bool(torch.equal(r["ids"], I[::7][:40].to(torch.int16)))
           and bool(torch.equal(r["w"], kept_w)) and r["ids"].shape[0] == xs2.shape[0]
           and r["big_count"] == 3 == big_rows.shape[0] and bool(torch.equal(r["big"], big_rows))
           and abs(r["big_energy"] - float((big_rows.double() ** 2).sum())) < 1e-3 * r["big_energy"]
           and abs(r["energy"] - float(n2.sum())) < 1e-5 * r["energy"] and r["count"] == X.shape[0]
           and int(tokens.sum()) == X.shape[0] * K - 2
           and float((r["s1"] - X.sum(0)).abs().max()) < 1e-4 * float(X.sum(0).abs().max()))
    print(f"5. routes: {int(tokens.sum())} routed pairs of {X.shape[0]} tokens over {E} experts (2 pairs without a route); "
          f"tokens, w2, m1 (rel {rel1:.1e}), m2 (rel {rel2:.1e}), the kept rows' ids / weights, {r['big_count']} big rows "
          f"({100 * r['big_energy'] / r['energy']:.1f} % of the energy): {ok5}")
    # ---- CAPTURE_FULL: hybrid layer 3 is model layer 4 here; every row and route of its calls ----
    for x, i, w in zip(rc, ri, rw):
        R._capture(3, x, i, w, E)
    R._capture_write(3)
    xf3 = torch.load(os.path.join(_DIR, "x_layer03.pt"), weights_only=False)
    rf3 = torch.load(os.path.join(_DIR, "r_layer03.pt"), weights_only=False)
    ok6 = (bool(torch.equal(xf3, torch.cat(rc).to(torch.float16))) and bool(torch.equal(rf3["ids"], I.to(torch.int16)))
           and bool(torch.equal(rf3["w"], (W * (I >= 0)).to(torch.float16))) and bool(torch.equal(rf3["tokens"], tokens)))
    print(f"6. a layer of CAPTURE_FULL keeps every row with its route ({tuple(xf3.shape)} of {X.shape[0]} tokens): {ok6}")
    passed = bool(ok0 and ok and ok1 and ok2 and ok4 and ok5 and ok6)
    print("PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
