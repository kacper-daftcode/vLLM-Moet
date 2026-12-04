#!/usr/bin/env python3
"""Make the SM120 SwapAB PV quantization scale and its reciprocal representable."""
import argparse
from pathlib import Path
import sysconfig


HEADER = "data/include/flashinfer/attention/sparse_mla_sm120/kernels/fp8_prefill/prefill_swapab.cuh"
OLD = """          const float pmax = smax[ih] * vsc_max;
          wsc[ih] = pmax * FP8_MAX_INV;
          si[ih] = pmax > 0.f ? (FP8_MAX / pmax) : 0.f;"""
NEW = """          // Keep the FP32 weight scale and its reciprocal normal under FTZ.
          // A finite but tiny tile can otherwise give 448/pmax == inf, then
          // 0*inf == NaN for masked or underflowed probabilities in the PV MMA.
          // 2^-117 / 448 exceeds FLT_MIN. Ordinary tile scales are unchanged.
          const float pmax = fmaxf(smax[ih] * vsc_max, 0x1p-117f);
          wsc[ih] = pmax * FP8_MAX_INV;
          si[ih] = FP8_MAX / pmax;"""
OLD_JIT = '''        "sparse_mla_sm120",
        [
            jit_env.FLASHINFER_CSRC_DIR / "sparse_mla_sm120/prefill_binding.cu",'''
NEW_JIT = OLD_JIT.replace('"sparse_mla_sm120"', '"sparse_mla_sm120_pvscale_v1"')


def patch(root, check=False):
    edits = []
    for path, before, after in ((root / HEADER, OLD, NEW), (root / "jit/mla.py", OLD_JIT, NEW_JIT)):
        text = path.read_text()
        if text.count(after) == 1 and before not in text:
            continue
        if text.count(before) != 1 or after in text:
            raise RuntimeError(f"Unrecognized FlashInfer source: {path}")
        edits.append((path, text.replace(before, after, 1)))
    if check and edits:
        raise RuntimeError(f"SM120 PV scale fix not applied: {[str(p) for p, _ in edits]}")
    for path, text in edits:
        path.write_text(text)
    print("SM120 SwapAB PV scale: " + ("patched" if edits else "verified"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(sysconfig.get_paths()["purelib"]) / "flashinfer")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    patch(args.root, args.check)
