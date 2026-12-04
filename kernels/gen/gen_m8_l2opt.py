#!/usr/bin/env python3
"""Opt-in SM120 L2 streaming policy pass for exl3-wave-m8 SASS kernels (GLM-5.2/5.3).

Parallels kernels/gen/gen_m8_guard.py: reads an existing frozen exl3-wave-m8 `.sass` file
(NEVER overwriting any gate-pinned file under kernels/sass/) and writes a new opt-in `.sass`
variant whose one-shot trellis weight-plane loads (`LDG.E R<d>, desc[UR4][R12.64...]`) use
`LDG.E.EF` (default, or `LDG.E.NA.CONSTANT` with `--mode na`), leaving activation loads
(`desc[UR4][R14.64...]`), control words `[B..:R..:W..:S..]`, instruction count, and register
count (72 regs) 100% unchanged.

Measured on RTX PRO 6000 Blackwell (sm_120, uni_m8.sass, 252 MB cold weight planes, 72 regs,
100% bit-exact):
  - `ef` (LDG.E.EF): -4.62% kernel time under KV pressure (35.43 -> 33.79 us; -1.18% solo cold)
    and -54.64% resident 48 MB KV latency (45.15 -> 20.48 us, 2.20x faster!).
  - `CCTL.E.PF2` in uni_m8 regressed +0.58%..+1.05% (hand-scheduled ring-4 preload is already
    latency-hidden) -> intentionally omitted.

Usage:
  python3 kernels/gen/gen_m8_l2opt.py <src.sass> <dst.sass> [--mode ef|na]
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

WEIGHT_LDG_RE = re.compile(r"(\bLDG\.E)(\s+R\d+,\s*desc\[UR4\]\[R12\.64(?:\+0x[0-9a-fA-F]+)?\])")


def transform(src_text: str, mode: str) -> tuple[str, int]:
    if mode == "ef":
        repl_op = "LDG.E.EF"
    elif mode == "na":
        repl_op = "LDG.E.NA.CONSTANT"
    else:
        raise ValueError(f"unsupported mode: {mode}")

    src_lines = src_text.splitlines(keepends=True)
    out_lines: list[str] = []
    rewritten = 0
    for ln in src_lines:
        new_ln, n = WEIGHT_LDG_RE.subn(rf"{repl_op}\2", ln)
        rewritten += n
        out_lines.append(new_ln)

    assert len(out_lines) == len(src_lines), "line count changed"
    # Verify activation loads (R14.64) were never touched
    for orig, new in zip(src_lines, out_lines):
        if "R14.64" in orig:
            assert orig == new, f"activation load unexpectedly modified:\n  {orig}\n  {new}"
    if out_lines and out_lines[0].startswith("//"):
        out_lines[0] = out_lines[0].rstrip("\n") + f" + [MOET-L2] weight {repl_op}\n"
    return "".join(out_lines), rewritten


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--mode", choices=("ef", "na"), default="ef")
    args = ap.parse_args()

    if args.src.resolve() == args.dst.resolve():
        raise SystemExit("Refusing to overwrite source .sass in-place (keep gate-pinned files untouched)")
    src_text = args.src.read_text()
    out_text, count = transform(src_text, args.mode)
    if count == 0:
        raise SystemExit(f"No weight-plane LDG.E [R12.64] instructions found in {args.src}")
    args.dst.parent.mkdir(parents=True, exist_ok=True)
    args.dst.write_text(out_text)
    print(f"OK: {args.dst} ({count} weight loads rewritten to {args.mode}; activation loads & control words intact)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
