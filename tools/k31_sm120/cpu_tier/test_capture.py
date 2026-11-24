"""The calibration capture of the runtime (CAPTURE_DIR) on made-up calls. No GPU, no model.

    python test_capture.py

The capture adds, per hybrid layer, the Hessian of the experts' input of every call above 8 tokens and keeps a
strided sample of the input rows; a layer is written once it has seen CAPTURE_TOKENS tokens, and every layer when
the flush file appears. Checked here on host tensors:

  1. H of the written file equals the sum of x^T x over the calls it has seen, the count equals their rows;
  2. the kept rows are every CAPTURE_STRIDE-th row of the calls put end to end, capped at CAPTURE_ROWS;
  3. the file of a layer appears when its count reaches CAPTURE_TOKENS, not before;
  4. the flush file writes every layer with the calls seen before the flushing call and is renamed;
  0. nothing is recorded before the begin file exists.
"""
from __future__ import annotations

import os
import sys
import tempfile

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
_DIR = tempfile.mkdtemp(prefix="k31-capture-test-")
os.environ["VLLM_MOET_K31_CPU_TIER_CAPTURE_DIR"] = _DIR
os.environ["VLLM_MOET_K31_CPU_TIER_CAPTURE_ROWS"] = "40"
os.environ["VLLM_MOET_K31_CPU_TIER_CAPTURE_STRIDE"] = "7"
os.environ["VLLM_MOET_K31_CPU_TIER_CAPTURE_TOKENS"] = "250"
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
    passed = bool(ok0 and ok and ok1 and ok2 and ok4)
    print("PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
