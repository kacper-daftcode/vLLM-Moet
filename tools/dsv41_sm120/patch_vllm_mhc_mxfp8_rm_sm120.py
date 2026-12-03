#!/usr/bin/env python3
"""Zero-Quant Decode MoE (VLLM_MOET_MHC_MXFP8_RM=1): let b12x w4a8_compact_micro consume the
row-major MXFP8 (q_data, q_scale_rm) already computed by mhc_post_norm_kernel, skipping all 40
redundant MXFP8RowsQuantLaunch calls per decode step (100% bit-exact!)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

TARGET = Path("/usr/local/lib/python3.12/dist-packages/flashinfer/experimental/b12x/moe/_shared/kernels/w4a8_compact_micro.py")
MARKER = "# [vllm-moet] sm_120 mHC zero-quant decode MoE"

OLD = "    _moet_pre = _moet_prequant_take(a, cap, k) if _moet_fused else None\n"
NEW = (
    f"    {MARKER}: reuse mhc_post_norm's row-major MXFP8 copy directly (skips MXFP8RowsQuantLaunch)\n"
    "    _moet_pre = None\n"
    "    if _moet_fused:\n"
    "        import os as _moet_os\n"
    "        if _moet_os.environ.get('VLLM_MOET_MHC_MXFP8_RM', '0') == '1':\n"
    "            _rm = getattr(a, '_moet_mxfp8_rm', None)\n"
    "            if (\n"
    "                _rm is not None\n"
    "                and _rm[0].shape == (cap, k)\n"
    "                and _rm[1].shape == (cap, k // 32)\n"
    "                and _rm[0].is_contiguous()\n"
    "                and _rm[1].is_contiguous()\n"
    "            ):\n"
    "                _moet_pre = (_rm[0].view(torch.uint8), _rm[1])\n"
    "        if _moet_pre is None:\n"
    "            _moet_pre = _moet_prequant_take(a, cap, k)\n"
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", type=Path, default=TARGET)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    src = args.file.read_text()
    if MARKER in src:
        print(f"{args.file}: already patched")
        return 0
    if src.count(OLD) != 1:
        raise SystemExit(f"{args.file}: anchor found {src.count(OLD)} times (expected 1)")
    out = src.replace(OLD, NEW, 1)
    compile(out, str(args.file), "exec")
    if args.check:
        print(f"{args.file}: applies cleanly")
        return 0
    args.file.write_text(out)
    print(f"{args.file}: patched (mhc zero-quant decode MoE)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
