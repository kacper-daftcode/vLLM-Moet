#!/usr/bin/env python3
"""Opt-in SM120 L2::evict_first pass for GLM-5.3 EXL3 MUL1 TP4-sliced decode canons
(uk{3,4}_m8w_k6144_n512, dk{3,4}_m8g_k512_n6144).

Applies the verified SM120 `dn3_m8_l2ef` policy-descriptor pattern without increasing
register count (stays `.regcount 64`, 2/4 CTAs/SM):
  - Synthesizes SM120 `L2::evict_first` cache policy (`0x12f00000_00000000`) into unused
    `UR6:UR7` immediately after the post-guard `LDCU.64 UR4` (zero overhead on empty-expert
    CTAs exiting via `@P0 EXIT`).
  - Redirects ONLY streaming weight-plane `LDGSTS.E.64 [R10...], desc[UR4][(R12|R46|R48).64]`
    loads to `desc[UR6]`.
  - Preserves activation `LDGSTS.E [R14...], desc[UR4][R50.64...]` on normal `desc[UR4]`.
  - Preserves normal `@P1 STG.E.U16` (no `STG.E.EF.U16`, keeping `c_up`/`c_down` warm in L2
    for the immediately following `wide_act` and `wide_out` kernels).

Usage:
  python3 kernels/gen/gen_exl3_m8_l2ef.py <src.sass> <dst.sass>
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

WEIGHT_LDGSTS_RE = re.compile(
    r"LDGSTS\.E\.64 \[R10(?:\+0x[0-9a-fA-F]+)?\], desc\[UR4\]\[(R12|R46|R48)\.64\] ;"
)
ACT_LDGSTS_RE = re.compile(r"LDGSTS\.E \[R14(?:\+0x[0-9a-fA-F]+)?\], desc\[UR4\]\[R50\.64")


def transform(src_text: str) -> tuple[str, int, int]:
    if ".regcount 64" not in src_text:
        raise ValueError("expected .regcount 64 in guarded EXL3 MUL1 m8 SASS")
    if re.search(r"\bUR[67]\b", src_text):
        raise ValueError("UR6/UR7 unexpectedly in use")

    lines = src_text.splitlines(keepends=True)
    ldcu_hits = [
        i for i, ln in enumerate(lines)
        if not ln.lstrip().startswith("//") and "LDCU.64 UR4, c[0x0][0x358] ;" in ln
    ]
    if len(ldcu_hits) != 2:
        raise ValueError(f"expected 2 LDCU.64 UR4 anchors (guard + body), got {len(ldcu_hits)}")
    body_ldcu_idx = ldcu_hits[1]
    if "@P0 EXIT" not in lines[body_ldcu_idx - 1]:
        raise ValueError(f"expected @P0 EXIT directly before body LDCU: {lines[body_ldcu_idx - 1]!r}")

    out: list[str] = []
    w_rewritten = 0
    a_kept = 0
    stg_kept = 0
    for idx, ln in enumerate(lines):
        if idx == body_ldcu_idx:
            out.append(ln)
            out.append("    [B------:R-:W-:-:S01] UMOV UR6, URZ ;  // L2::evict_first policy lo\n")
            out.append("    [B------:R-:W-:-:S06] UMOV UR7, 0x12f00000 ;  // L2::evict_first policy hi\n")
            continue
        if not ln.lstrip().startswith("//") and WEIGHT_LDGSTS_RE.search(ln):
            out.append(ln.replace("desc[UR4]", "desc[UR6]", 1))
            w_rewritten += 1
            continue
        if not ln.lstrip().startswith("//") and ACT_LDGSTS_RE.search(ln):
            a_kept += 1
        if not ln.lstrip().startswith("//") and "STG.E.U16" in ln:
            stg_kept += 1
        out.append(ln)

    if w_rewritten == 0 or a_kept == 0 or stg_kept != 1:
        raise ValueError(f"anchor mismatch: weight={w_rewritten}, act={a_kept}, stg={stg_kept}")
    if out and out[0].startswith("//"):
        out[0] = (
            out[0].rstrip("\n")
            + " + [GLM-L2EF] UR6:UR7=0x12f00000 weight LDGSTS.E.64 (STG normal, regcount=64)\n"
        )
    return "".join(out), w_rewritten, a_kept


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    args = ap.parse_args()

    if args.src.resolve() == args.dst.resolve():
        raise SystemExit("Refusing to overwrite source .sass in-place")
    out_text, w_cnt, a_cnt = transform(args.src.read_text())
    args.dst.parent.mkdir(parents=True, exist_ok=True)
    args.dst.write_text(out_text)
    print(f"OK: {args.dst} ({w_cnt} weight LDGSTS.E.64 -> desc[UR6], {a_cnt} act LDGSTS.E kept on desc[UR4], STG normal, regcount=64)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
