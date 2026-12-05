#!/usr/bin/env python3
"""Opt-in SM120 LDCU.128 + UIMAD uniform constant hoisting pass for guarded EXL3 MUL1 down-proj
decode canons (`exl3-m8-l2ef`: `dk3_m8g_k512_n6144`, `dk4_m8g_k512_n6144`).

Replaces 2x LDCU.64 UR4 + 4x LDC.64 (d_rmap, d_tr, d_a, d_c) + 3x S2R SR_CTAID.X + 3x GMAGIC3
slot/group recomputes with:
  - 2x prologue LDCU.128 (`UR8..UR11 = d_tr, d_a`; `UR12..UR15 = d_c, d_rmap`, pinned W1, S02 last)
  - 1x S2UR UR16, SR_CTAID.X (pinned W0) + explicit `[B01----]` wait BEFORE any UR8..UR16 read
  - Single uniform GMAGIC3 slot/group & uniform `&d_rmap[slot]`, `&d_tr[slot]`, `d_c_base` precompute
  - Preserves exact `.regcount 64` (4 CTAs/SM), exact L2::evict_first `UR6:UR7=0x12f00000` weight
    LDGSTS policy, and the entire unrolled inner HMMA/LDGSTS body bit-for-bit.

Verified on RTX PRO 6000 Blackwell SE (`sm_120`, 40-pair AB/BA, 100% bit-exact, 0 new Xids):
  - `dk3_m8g_k512_n6144`: -0.84%..-1.18% (35/40..40/40 wins) across E=8/32 CUDA-graph decode
  - `dk4_m8g_k512_n6144`: -1.20%..-1.63% (40/40 wins) across E=8/32 CUDA-graph decode (-1.32% cold-L2 E=32 a50)

Usage:
  python3 kernels/gen/gen_exl3_m8_ldcu128.py <src_frozen.sass> <dst_hoist.sass>
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path


def _strip_ctrl(line: str) -> tuple[str, str, str]:
    m = re.match(r"^(\s*(?:L_[0-9a-fA-F]+:\s+)?)(\[[^\]]+\]\s*)(.*)$", line)
    if not m:
        return "", "", line.strip()
    return m.group(1), m.group(2), m.group(3).strip()


def _split_header_insns(text: str) -> tuple[list[str], list[str]]:
    hdr, insns = [], []
    for ln in text.splitlines():
        s = ln.strip()
        if not s or s.startswith("//") or s.startswith(".endentry"):
            continue
        if s.startswith("."):
            hdr.append(ln)
        else:
            insns.append(ln)
    return hdr, insns


def transform(src_text: str) -> str:
    if ".regcount 64" not in src_text:
        raise ValueError("expected .regcount 64 in guarded EXL3 m8 SASS")
    hdr, insns = _split_header_insns(src_text)
    body = [_strip_ctrl(l) for l in insns]

    if body[0][2] != "LDCU.64 UR4, c[0x0][0x358] ;" or body[2][2] != "LDC.64 R20, c[0x0][0x398] ;":
        raise ValueError("unexpected guard prologue anchor")
    idx_exit = next(i for i in range(5, 20) if body[i][2] == "@P0 EXIT ;")
    guard_sh = int(re.match(r"^SHF\.R\.U32\.HI R2, RZ, (0x[0-9a-fA-F]+), R2 ;", body[3][2]).group(1), 16)
    guard_magic3 = "0xaaab" in body[4][2]

    p0 = idx_exit + 1
    if body[p0][2] != "LDCU.64 UR4, c[0x0][0x358] ;" or body[p0 + 5][2] != "LDC.64 R12, c[0x0][0x380] ;":
        raise ValueError("unexpected post-guard prologue anchor")
    body_sh = int(re.match(r"^SHF\.R\.U32\.HI R3, RZ, (0x[0-9a-fA-F]+), R0 ;", body[p0 + 8][2]).group(1), 16)
    if "0xaaab" in body[p0 + 9][2]:
        body_magic3 = True
        body_neg_grp = int(re.match(r"^IMAD R8, R3, (-?0x[0-9a-fA-F]+), R0 ;", body[p0 + 11][2]).group(1), 16) & 0xFFFFFFFF
        body_mask = 0
        idx_tr_ldg = p0 + 14
    else:
        body_magic3 = False
        body_neg_grp = 0
        body_mask = int(re.match(r"^LOP3\.LUT R8, R0, (0x[0-9a-fA-F]+), RZ, 0xc0, !PT ;", body[p0 + 9][2]).group(1), 16)
        idx_tr_ldg = p0 + 12
    if body[idx_tr_ldg][2] != "LDG.E.64 R12, desc[UR4][R12.64] ;":
        raise ValueError("unexpected d_tr LDG anchor")

    idx_a = next(i for i, (_, _, s) in enumerate(body) if s == "LDC.64 R14, c[0x0][0x388] ;")
    idx_a_use = next(i for i in range(idx_a + 1, idx_a + 20) if "IMAD.WIDE.U32" in body[i][2] and ", R14 ;" in body[i][2])

    idx_epi_s2r = next(i for i, (_, _, s) in enumerate(body) if s == "S2R R18, SR_CTAID.X ;")
    idx_cslot = next(i for i in range(idx_epi_s2r + 2, idx_epi_s2r + 10) if re.match(r"^IMAD(?:\.SHL)? R0, R19, 0x", body[i][2]))
    c_slot_b = int(re.search(r"0x[0-9a-fA-F]+", body[idx_cslot][2]).group(0), 16)
    c_grp_b = int(re.search(r"0x[0-9a-fA-F]+", body[idx_cslot + 1][2]).group(0), 16)
    c_row_b = int(re.search(r"0x[0-9a-fA-F]+", body[idx_cslot + 3][2]).group(0), 16)
    idx_cimadw = idx_cslot + 7

    pro = [
        "L_0:  [B------:R-:W0:-:S01] S2UR UR16, SR_CTAID.X ;",
        "    [B------:R-:W1:-:S01] LDCU.64 UR4, c[0x0][0x358] ;",
        "    [B------:R-:W1:-:S01] LDCU.128 UR8, c[0x0][0x380] ;",
        "    [B------:R-:W1:-:S02] LDCU.128 UR12, c[0x0][0x390] ;",
        f"    [B01----:R-:W-:-:S13] USHF.R.U32.HI UR17, URZ, {guard_sh:#x}, UR16 ;",
    ]
    if guard_magic3:
        pro += [
            "    [B------:R-:W-:-:S13] UIMAD UR17, UR17, 0xaaab, URZ ;",
            "    [B------:R-:W-:-:S13] USHF.R.U32.HI UR17, URZ, 0x11, UR17 ;",
        ]
    pro += [
        "    [B------:R-:W-:-:S06] UIMAD.WIDE.U32 UR18, UR17, 0x20, UR14 ;",
        "    [B------:R-:W-:-:S06] MOV.64 R20, UR18 ;",
        "    [B------:R-:W2:-:S02] LDG.E.64 R24, desc[UR4][R20.64] ;",
        "    [B--2---:R-:W-:-:S06] IADD3 R24, PT, PT, R24, 0x1, RZ ;",
        "    [B------:R-:W-:-:S08] ISETP.EQ.AND P0, PT, R24, RZ, PT ;",
        "    [B------:R-:W-:-:S06] MOV R24, RZ ;",
        "    [B------:R-:W-:-:S06] MOV R24, RZ ;",
        "    [B------:R-:W-:-:S05] @P0 EXIT ;",
        "    [B------:R-:W5:-:S01] S2R R7, SR_TID.X ;",
        "    [B------:R-:W-:-:S01] UMOV UR6, URZ ;",
        "    [B------:R-:W-:-:S04] UMOV UR7, 0x12f00000 ;",
    ]
    slot_ur = 17 if (guard_sh == body_sh and guard_magic3 == body_magic3) else 20
    if slot_ur == 20:
        if body_magic3:
            pro += [
                f"    [B------:R-:W-:-:S13] USHF.R.U32.HI UR20, URZ, {body_sh:#x}, UR16 ;",
                "    [B------:R-:W-:-:S13] UIMAD UR20, UR20, 0xaaab, URZ ;",
                "    [B------:R-:W-:-:S13] USHF.R.U32.HI UR20, URZ, 0x11, UR20 ;",
            ]
        else:
            pro += [f"    [B------:R-:W-:-:S13] USHF.R.U32.HI UR20, URZ, {body_sh:#x}, UR16 ;"]
    if body_magic3:
        pro += [f"    [B------:R-:W-:-:S04] UIMAD UR21, UR{slot_ur}, {body_neg_grp:#x}, UR16 ;"]
    else:
        pro += [f"    [B------:R-:W-:-:S04] ULOP3.LUT UR21, UR16, {body_mask:#x}, URZ, 0xc0, !UPT ;"]
    pro += [
        f"    [B------:R-:W-:-:S04] UIMAD.WIDE.U32 UR22, UR{slot_ur}, 0x8, UR8 ;",
        f"    [B------:R-:W-:-:S04] UIMAD UR26, UR{slot_ur}, {c_slot_b:#x}, URZ ;",
        "    [B-----5:R-:W-:-:S01] SHF.R.U32.HI R5, RZ, 0x5, R7 ;",
        "    [B------:R-:W-:-:S01] LOP3.LUT R9, R7, 0x1f, RZ, 0xc0, !PT ;",
        f"    [B------:R-:W-:-:S01] MOV R3, UR{slot_ur} ;",
        "    [B------:R-:W-:-:S01] MOV R8, UR21 ;",
        f"    [B------:R-:W-:-:S04] UIMAD UR26, UR21, {c_grp_b:#x}, UR26 ;",
        "    [B------:R-:W-:-:S06] MOV.64 R12, UR22 ;",
        "    [B------:R-:W2:-:S02] LDG.E.64 R12, desc[UR4][R12.64] ;",
        "    [B------:R-:W-:-:S04] UIMAD.WIDE.U32 UR24, UR26, 0x1, UR12 ;",
    ]

    out_insns: list[str] = list(pro)
    i = idx_tr_ldg + 1
    while i < len(insns):
        lbl, ctrl, s = body[i]
        if i == idx_a:
            out_insns.append("    [B------:R-:W-:-:S06] MOV.64 R14, UR10 ;")
            i += 1
            continue
        if i == idx_a_use:
            out_insns.append(f"{lbl}{re.sub(r'\[B-1----:', '[B------:', ctrl)}{s}")
            i += 1
            continue
        if i == idx_epi_s2r:
            out_insns.extend([
                "    [B------:R-:W-:-:S01] MOV.64 R16, UR24 ;",
                "    [B------:R-:W-:-:S06] SHF.R.U32.HI R21, RZ, 0x5, R20 ;",
                f"    [B------:R-:W-:-:S01] IMAD R0, R21, {c_row_b:#x}, RZ ;",
                "    [B------:R-:W-:-:S06] LOP3.LUT R21, R20, 0x1f, RZ, 0xc0, !PT ;",
                "    [B------:R-:W-:-:S06] SHF.L.U32 R21, R21, 0x1, RZ ;",
                "    [B------:R-:W-:-:S06] IADD3 R0, PT, PT, R0, R21, RZ ;",
                "    [B------:R-:W-:-:S06] IMAD.WIDE.U32 R16, R0, 0x1, R16 ;",
            ])
            i = idx_cimadw + 1
            continue
        out_insns.append(insns[i])
        i += 1

    full = "\n".join(hdr) + "\n" + "\n".join(out_insns) + "\n.endentry\n"
    if "LDC " in full or "LDC." in full:
        raise ValueError("unexpected remaining LDC after hoisting")
    return full


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    args = ap.parse_args()
    if args.src.resolve() == args.dst.resolve():
        raise SystemExit("Refusing to overwrite source in-place")
    args.dst.parent.mkdir(parents=True, exist_ok=True)
    args.dst.write_text(transform(args.src.read_text(encoding="utf-8")), encoding="utf-8")
    print(f"OK: wrote {args.dst} (2x LDCU.128 + UIMAD hoisted, 0 LDCs, regcount=64)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
