#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""gen_glm54_exl3_sass.py — Parameterized GLM-5.4 SM120 (`sm_120a`) Cubit SASS Generator.

Generates, verifies (`CUBIT_VERIFY=1 CUBIT_VERIFY_FLOW=1`), and assembles production EXL3 MUL1
direct-SASS canons for every GLM-5.4 weight-streaming shape on Blackwell GB202 (RTX PRO 6000 / 5090):

  1. Routed MoE Decode Guarded Wave Canons (`--mode moe-m8`, M=8, .regcount 64, 0 spills):
       - TP8 routed MoE: `K=6144, N=256` (up/gate) & `K=256, N=6144` (down), `K_bits in {3, 4, 5}`
       - TP4 routed MoE: `K=6144, N=512` (up/gate) & `K=512, N=6144` (down), `K_bits in {3, 4, 5}`
       - Configurable L2 policy switch:
           * `--l2-policy evict_first`  (Prelude / Cycle-1 / Coda): `UR6:UR7 = 0x12f00000` on
             streaming weight `LDGSTS.E.BYPASS.128` (activations & normal `STG.E` kept on `UR4`,
             avoiding RD8 S120-007 `STG.E.EF` 2.35x GDDR7 writeback cliff!)
           * `--l2-policy evict_normal` (Cycle-0 optional L2 weight retention for Cycle-1 reuse!):
             keeps weight `LDGSTS.E.BYPASS.128` on `desc[UR4]`.

  2. Routed MoE Prefill/Wide Warp-Specialized Canons (`--mode moe-x4c`, M=64, 512t, .regcount 64):
       - TP8 & TP4 routed MoE for `K_bits in {3, 4}` with the same `evict_first` / `evict_normal` switch.

  3. DenseCtaDesc Split-K Canons (`--mode dense-splitk`, K_bits in {6, 7}, M in {8, 16}, .regcount 64):
       - Exact GLM-5.4 `K=6144` (`384` k-slices):
           * `lm_head`: `6144 -> 154,880` (`N/32 = 4,840` groups; e.g., SK=1/2/4, WK=16/8)
           * fused `q_a + kv_a + wk`: `6144 -> 2,752` (`N/32 = 86` groups; e.g., SK=4/6/8/12, WK=8/4)
       - Exact `DenseCtaDesc` 32B descriptor ABI:
           +0x00: uint64_t tr_group_ptr
           +0x08: uint64_t a_ptr
           +0x10: uint64_t c_group_ptr
           +0x18: uint32_t slice_gb
           +0x1c: uint32_t out_stride
       - Supports K=6 (3-funnel `ext8_k6`, 24/32 coalesced) AND K=7 (8-way interleaved `ext8_k7`,
         28/32 coalesced), direct FP32 partials (`OUT_FP32=1`), Hardware PDL (`0|1|2`), and
         `evict_first` / `evict_normal` switch!

Usage:
  python3 gen_glm54_exl3_sass.py --preset all --assemble --out-dir build/exl3_sass
  python3 gen_glm54_exl3_sass.py --mode dense-splitk --bits 7 --m 8 --k 6144 --sk 8 --wk 8 -o out.sass
  python3 gen_glm54_exl3_sass.py --mode moe-m8 --dir up --bits 5 --k 6144 --n 512 --l2-policy evict_normal -o out.sass
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
MUL1 = 0x83DCD12D

# Exact SM120 silicon latency floors matching cubit/tables/dep_latency_sm120.json (RD8/RD9)
_SM120_LAT: dict[tuple[str, str], int] = {
    ("shf", "shf"): 4,
    ("shf", "sgxt"): 4,
    ("shf", "iadd3"): 4,
    ("shf", "lop3"): 4,
    ("shf", "prmt"): 4,
    ("shf", "imad"): 5,
    ("shf", "isetp"): 5,
    ("shf", "imad_wide"): 6,
    ("shf", "mem"): 5,
    ("shf", "sts"): 5,
    ("shf", "stg"): 5,
    ("iadd3", "iadd3"): 4,
    ("iadd3", "lop3"): 4,
    ("iadd3", "shf"): 4,
    ("iadd3", "prmt"): 4,
    ("iadd3", "sgxt"): 4,
    ("iadd3", "imad"): 5,
    ("iadd3", "imad_wide"): 5,
    ("iadd3", "isetp"): 5,
    ("iadd3", "mem"): 5,
    ("iadd3", "stg"): 5,
    ("iadd3", "sts"): 5,
    ("lop3", "iadd3"): 4,
    ("lop3", "lop3"): 4,
    ("lop3", "shf"): 4,
    ("lop3", "imad"): 5,
    ("lop3", "isetp"): 5,
    ("imad", "imad"): 4,
    ("imad", "imad_wide"): 4,
    ("imad", "iadd3"): 5,
    ("imad", "shf"): 5,
    ("imad", "lop3"): 5,
    ("imad", "prmt"): 5,
    ("imad", "isetp"): 5,
    ("imad", "sts"): 5,
    ("imad", "mem"): 5,
    ("imad_wide", "imad"): 4,
    ("imad_wide", "iadd3"): 5,
    ("imad_wide", "stg"): 5,
    ("imad_wide", "mem"): 6,
    ("sgxt", "lop3"): 4,
    ("sgxt", "imad"): 6,
    ("sgxt", "shf"): 6,
    ("sgxt", "iadd3"): 6,
    ("sgxt", "isetp"): 6,
    ("idp", "prmt"): 6,
    ("prmt", "hfma2"): 6,
    ("prmt", "sgxt"): 4,
    ("prmt", "iadd3"): 4,
    ("prmt", "shf"): 4,
    ("prmt", "imad"): 5,
    ("hfma2", "hmma"): 7,
    ("hmma", "hmma"): 6,
    ("hmma", "sts"): 18,
    ("hmma", "fadd"): 16,
    ("fadd", "fadd"): 4,
    ("fadd", "stg"): 5,
    ("fadd", "f2f"): 6,
    ("f2f", "stg"): 6,
    ("mov", "iadd3"): 5,
    ("mov", "imad"): 5,
    ("mov", "imad_wide"): 6,
    ("mov", "shf"): 5,
    ("mov", "sgxt"): 5,
    ("mov", "fadd"): 5,
    ("mov", "hmma"): 7,
    ("mov", "idp"): 6,
    ("mov", "hfma2"): 6,
    ("mov", "mem"): 6,
    ("mov", "stg"): 5,
    ("mov", "sts"): 5,
    ("mov64", "imad_wide"): 6,
    ("mov64", "mem"): 6,
    ("mov64", "stg"): 6,
    ("isetp", "guard"): 13,
    ("umov", "mem"): 13,
    ("umov", "stg"): 13,
    ("umov", "umov"): 1,
    ("uimad", "mov64"): 6,
    ("r2ur", "mov"): 13,
    ("r2ur", "mov64"): 13,
}


def _edge_lat(pk: str, ck: str) -> int:
    if pk == "mem":
        return 0
    if (pk, ck) in _SM120_LAT:
        return _SM120_LAT[(pk, ck)]
    if ck == "hmma":
        return 7
    if ck == "guard" or pk in ("isetp", "umov", "r2ur"):
        return 13
    return 6


class SassBuilder:
    """Exact SM120 silicon-floor dependency scheduler & SASS emitter (enforces Y=0 for S>=12)."""

    def __init__(self, use_reuse: bool = True) -> None:
        self.lines: list[str] = []
        self.cyc: int = 0
        self.wcyc: dict[object, tuple[int, str]] = {}
        self.use_reuse = use_reuse

    def E(self, s: str = "") -> None:
        self.lines.append(s)

    def ru(self, reg_str: str, enable: bool = True) -> str:
        return f"{reg_str}.reuse" if (self.use_reuse and enable) else reg_str

    def I(
        self,
        txt: str,
        wait: str = "",
        rb: str = "-",
        wb: str = "-",
        y: bool = False,
        st: int = 1,
        lbl: str | None = None,
        cmt: str = "",
    ) -> None:
        assert 1 <= st <= 15, f"invalid stall {st} on {txt}"
        assert not (y and st >= 12), f"RD9 forbids Y=1 at stall>=12: {txt} S{st:02d}"
        w = "".join(str(i) if str(i) in wait else "-" for i in range(6))
        pref = f"{lbl}:  " if lbl else "    "
        s = f"{pref}[B{w}:R{rb}:W{wb}:{'Y' if y else '-'}:S{st:02d}] {txt} ;"
        if cmt:
            s += f"  // {cmt}"
        self.lines.append(s)

    @staticmethod
    def it(
        txt: str,
        dsts=(),
        srcs=(),
        kind: str = "iadd3",
        wait: str = "",
        rb: str = "-",
        wb: str = "-",
        y: bool = False,
        minst: int = 1,
        guard_p=None,
        cmt: str = "",
    ):
        return (txt, tuple(dsts), tuple(srcs), kind, wait, rb, wb, y, minst, guard_p, cmt)

    def _need(self, srcs, ckind: str, wcyc: dict[object, tuple[int, str]], guard_p=None) -> int:
        m = 0
        for r in srcs:
            if r in wcyc:
                wc, pk = wcyc[r]
                m = max(m, wc + _edge_lat(pk, ckind))
        if guard_p is not None and guard_p in wcyc:
            wc, pk = wcyc[guard_p]
            m = max(m, wc + _edge_lat(pk, "guard"))
        return m

    def _pre(self, items):
        items = [list(x) for x in items]
        for _ in range(800):
            wcyc = dict(self.wcyc)
            cyc = self.cyc
            moved = False
            for k, (txt, dsts, srcs, kind, wait, rb, wb, y, st, guard_p, cmt) in enumerate(items):
                need = self._need(srcs, kind, wcyc, guard_p=guard_p)
                if need > cyc:
                    assert k > 0, f"unsatisfiable dep on item 0: {txt} (need {need} > {cyc})"
                    delta = need - cyc
                    cap = 11 if items[k - 1][7] else 15
                    room = cap - items[k - 1][8]
                    if delta <= room:
                        items[k - 1][8] += delta
                    else:
                        items[k - 1][8] = cap
                        rem = delta - room
                        j = k - 2
                        while rem > 0 and j >= 0:
                            c2 = 11 if items[j][7] else 15
                            r2 = c2 - items[j][8]
                            add = min(rem, r2)
                            items[j][8] += add
                            rem -= add
                            j -= 1
                        assert rem == 0, f"could not absorb {delta} cyc before {txt}"
                    moved = True
                    break
                for r in dsts:
                    wcyc[r] = (cyc, kind)
                cyc += st
            if not moved:
                return [tuple(x) for x in items]
        raise AssertionError("auto-stalls did not converge")

    def emit(self, items) -> None:
        if not items:
            return
        for txt, dsts, srcs, kind, wait, rb, wb, y, st, guard_p, cmt in self._pre(items):
            need = self._need(srcs, kind, self.wcyc, guard_p=guard_p)
            assert need <= self.cyc, f"scoreboard violation: {txt} @ {self.cyc} < {need}"
            for r in dsts:
                self.wcyc[r] = (self.cyc, kind)
            self.I(txt, wait=wait, rb=rb, wb=wb, y=y, st=st, cmt=cmt)
            self.cyc += st


def _decompose_groups(groups: int) -> tuple[int, bool]:
    """Factor `groups = (1 or 3) * 2^gshift` (covers TP4/TP8 GLM-5.4 N in {256, 512, 6144})."""
    g = groups
    gshift = 0
    while g % 2 == 0:
        g //= 2
        gshift += 1
    assert g in (1, 3), f"Unsupported odd factor {g} for GROUPS={groups}"
    return gshift, (g == 3)


def _validate_sass_regcap(lines: list[str], max_reg: int) -> int:
    instr = [s.strip() for s in lines if s.strip() and not s.strip().startswith(("//", "."))]
    bad = [s for s in instr if not re.match(r"^(?:\w+:\s+)?\[B", s)]
    assert not bad, f"unfrozen instructions ({len(bad)}): {bad[:3]}"
    skip_ops = (
        "EXIT", "BRA", "BAR.SYNC.DEFER_BLOCKING", "STS", "STS.64", "STS.128",
        "STG.E", "STG.E.64", "STG.E.128", "STG.E.U16",
        "LDGSTS.E.64", "LDGSTS.E", "LDGSTS.E.BYPASS.128",
        "ACQBULK", "PREEXIT", "NOP",
    )
    for s in instr:
        m = re.match(r"(?:\w+:\s+)?\[[^]]*\]\s+(?:@!?P\d\s+)?(\w[\w.]*)\s+(?:PT,\s*)?R(\d+)", s)
        if m and m.group(1) not in skip_ops:
            assert int(m.group(2)) <= max_reg, f"write to R>{max_reg}: {s}"
    return len(instr)


# ============================================================================
# GENERATOR 1: DenseCtaDesc Split-K K=6 & K=7 (lm_head 6144->154880, qkv+wk 6144->2752)
# ============================================================================
def generate_dense_splitk(
    bits: int,
    m: int,
    kdim: int,
    sk: int,
    wk: int,
    l2_policy: str = "evict_first",
    out_fp32: int = 1,
    pdl: int = 0,
    ring_depth: int = 2,
    entry: str | None = None,
) -> tuple[str, dict[str, Any]]:
    assert bits in (6, 7), f"dense-splitk supports K in {{6, 7}}, got {bits}"
    assert m in (8, 16), f"Unsupported M={m}"
    assert wk in (4, 8, 16), f"Unsupported WK={wk}"
    assert sk >= 1
    assert l2_policy in ("evict_first", "evict_normal")
    assert pdl in (0, 1, 2)

    wnt = 2
    cols = wnt * 16  # 32 cols/CTA
    kslices = kdim // 16
    assert kdim % 16 == 0 and kslices % (sk * wk) == 0, (
        f"KSLICES={kslices} not divisible by SK*WK={sk}*{wk}"
    )
    kslices_cta = kslices // sk
    chunk = kslices_cta // wk
    assert chunk >= 2, f"CHUNK={chunk} < 2 (K={kdim}, SK={sk}, WK={wk})"
    if ring_depth == 3 and chunk < 3:
        ring_depth = 2
    assert ring_depth in (2, 3)

    piece_step = 64 if m == 16 else 32
    assert (chunk - 1) * piece_step + (32 if m == 16 else 16) <= 2047, (
        f"LDGSTS gimm12 overflow: CHUNK={chunk}, M={m}"
    )

    twords = 8 * bits          # K=6: 48 (192B), K=7: 56 (224B)
    slice_b = wnt * twords * 4 # K=6: 384B, K=7: 448B
    slot_b = 512               # 32 lanes x 16B LDGSTS.E.BYPASS.128
    ndata = slice_b // 16      # K=6: 24/32, K=7: 28/32
    wstride = ring_depth * slot_b
    m_red = 8
    a_off = wk * m_red * cols * 4
    apad_w = 2 * 32 * 16       # 1024 B ping-pong per warp
    ring_off = a_off + wk * apad_w
    smem = ring_off + wk * wstride
    assert smem <= 98304, f"SMEM {smem} exceeds SM120 limit"

    nt = chunk * wnt
    use_l2ef = (l2_policy == "evict_first")
    w_desc = "UR6" if use_l2ef else "UR4"
    w_desc_srcs = ("UR6", "UR7") if use_l2ef else ("UR4", "UR5")
    pol_tag = "l2ef" if use_l2ef else "l2norm"
    if entry is None:
        entry = (
            f"glm54_dense_k{bits}_sk{sk}_wk{wk}_m{m}_k{kdim}_{pol_tag}"
            + (f"_pdl{pdl}" if pdl else "")
            + ("_f16" if out_fp32 == 0 else "")
        )

    # Register map (strictly R0..R59 -> .regcount 64, 0 spills!)
    LDSA_B, WB_, WA_ = 1, 2, 3
    SH_REG, SH10_REG = 4, 19
    KINV, KBIAS = 5, 44
    ONES, BIAS = 6, 7
    F1, F2, F3 = 8, 9, 22
    MID_R = 23
    GDST, LDSB_B, LDSC_B = 10, 11, 21
    GB, GB1, GB2 = 12, 46, 48
    ADV = 45
    ABASE = 14
    W0_, W1_, W2_, W3_ = 15, 16, 17, 18
    W4_, W5_, W6_, W7_ = 56, 57, 58, 59
    WC_ = 20
    HD1, HD2 = 24, 26
    ACC0 = 28
    PBASE = 50
    AFRAG = 52
    NACC = 16
    HSI = 2

    def ch(t: int, f: int) -> int:
        return ACC0 + (t * 2 + f) * 4

    def slot_of(i: int) -> int:
        return i % ring_depth

    def ring_bar(i: int) -> int:
        return 2 + slot_of(i)

    def base_pair(i: int) -> int:
        return (GB, GB1, GB2)[i % 3]

    sb = SassBuilder(use_reuse=True)
    it = sb.it

    def ldgsts_slice_items(i: int, cmt: str = "", advance: bool = False):
        b = base_pair(i)
        o = []
        if advance:
            o.append(it(
                f"IMAD.WIDE.U32 R{b}, R{ADV}, 0x1, R{b}",
                dsts=(b, b + 1), srcs=(b, b + 1, ADV), kind="imad_wide",
            ))
        o.append(it(
            f"LDGSTS.E.BYPASS.128 [R{GDST}+{slot_of(i) * slot_b:#x}], desc[{w_desc}][R{b}.64]",
            srcs=(b, b + 1, GDST) + w_desc_srcs, kind="mem", wb=str(ring_bar(i)), minst=1,
            cmt=f"stage slice {i} ({pol_tag}){cmt}",
        ))
        return o

    def aldg_items(i: int):
        return [it(
            f"LDS.128 R{AFRAG}, [R{ABASE}+{(i & 1) * 512:#x}]",
            dsts=(AFRAG, AFRAG + 1, AFRAG + 2, AFRAG + 3),
            srcs=(ABASE,), kind="mem", wait="01", wb="0", minst=1,
        )]

    def apieces_items(i: int):
        reg = (i & 1) * 512
        if m == 16:
            return [
                it(f"LDGSTS.E.64 [R{ABASE}+{reg:#x}], desc[UR4][R{PBASE}.64+{i * 64:#x}]",
                   srcs=(PBASE, PBASE + 1, ABASE), kind="mem", wb="1", minst=1),
                it(f"LDGSTS.E.64 [R{ABASE}+{reg + 8:#x}], desc[UR4][R{PBASE}.64+{i * 64 + 32:#x}]",
                   srcs=(PBASE, PBASE + 1, ABASE), kind="mem", wb="0", minst=1),
            ]
        return [
            it(f"LDGSTS.E [R{ABASE}+{reg:#x}], desc[UR4][R{PBASE}.64+{i * 32:#x}]",
               srcs=(PBASE, PBASE + 1, ABASE), kind="mem", wb="1", minst=1),
            it(f"LDGSTS.E [R{ABASE}+{reg + 8:#x}], desc[UR4][R{PBASE}.64+{i * 32 + 16:#x}]",
               srcs=(PBASE, PBASE + 1, ABASE), kind="mem", wb="0", minst=1),
        ]

    def lds_pair_items(j: int):
        i, t = divmod(j, wnt)
        off = slot_of(i) * slot_b + t * twords * 4
        w = str(ring_bar(i)) if t == 0 else ""
        if ring_depth == 3:
            return [
                it(f"LDS R{WB_}, [R{LDSB_B}+{off:#x}]", dsts=(WB_,), srcs=(LDSB_B,), kind="mem", wait=w, wb="5"),
                it(f"LDS R{WA_}, [R{LDSA_B}+{off:#x}]", dsts=(WA_,), srcs=(LDSA_B,), kind="mem", wb="5"),
            ]
        return [
            it(f"LDS R{WB_}, [R{LDSB_B}+{off:#x}]", dsts=(WB_,), srcs=(LDSB_B,), kind="mem", wait=w, wb="4"),
            it(f"LDS R{WA_}, [R{LDSA_B}+{off:#x}]", dsts=(WA_,), srcs=(LDSA_B,), kind="mem", wb="5"),
        ]

    def lds_extra_items(j: int):
        i, t = divmod(j, wnt)
        off = slot_of(i) * slot_b + t * twords * 4
        if ring_depth == 3:
            return [it(f"LDS R{WC_}, [R{LDSC_B}+{off:#x}]", dsts=(WC_,), srcs=(LDSC_B,), kind="mem", wb="5")]
        return [it(f"LDS R{WC_}, [R{LDSC_B}+{off:#x}]", dsts=(WC_,), srcs=(LDSC_B,), kind="mem", wait="4", wb="4")]

    def tile_body_items(j: int, ald, nxt, pre, nxt2, apc):
        t = j % wnt
        fw = "5" if ring_depth == 3 else "45"
        hmma_w = "0" if t == 0 else ""
        o = []
        o.extend(ald)

        if bits == 7:
            # Exact K=7 8-way interleaved funnel:
            #   F3=(WC:WB)>>sh, MID=(WB:WA)>>sh, F1=(WB:WA)>>(sh+10), F2=(MID:F3)>>21
            o.append(it(f"SHF.R.U64 R{F3}, R{WC_}, {sb.ru(f'R{SH_REG}')}, R{WB_}", dsts=(F3,),
                        srcs=(WC_, WB_, SH_REG), kind="shf", wait=fw, y=True))
            o.append(it(f"SHF.R.U64 R{MID_R}, R{WB_}, R{SH_REG}, R{WA_}", dsts=(MID_R,),
                        srcs=(WB_, WA_, SH_REG), kind="shf"))
            o.append(it(f"SHF.R.U64 R{F1}, R{WB_}, R{SH10_REG}, R{WA_}", dsts=(F1,),
                        srcs=(WB_, WA_, SH10_REG), kind="shf"))
            o.extend(nxt)
            o.extend(pre)
            o.append(it(f"SHF.R.U64 R{F2}, R{F3}, 0x15, R{MID_R}", dsts=(F2,), srcs=(F3, MID_R), kind="shf"))
            o.append(it(f"SHF.R.U32.HI R{W1_}, RZ, 0x7, R{F3}", dsts=(W1_,), srcs=(F3,), kind="shf"))
            o.append(it(f"SHF.R.U32.HI R{W2_}, RZ, 0xe, R{F3}", dsts=(W2_,), srcs=(F3,), kind="shf"))
            o.append(it(f"SHF.R.U32.HI R{W7_}, RZ, 0x7, R{F1}", dsts=(W7_,), srcs=(F1,), kind="shf"))
            o.append(it(f"SGXT.U32 R{W0_}, R{F3}, 0x10", dsts=(W0_,), srcs=(F3,), kind="sgxt"))
            o.append(it(f"SGXT.U32 R{W6_}, R{F1}, 0x10", dsts=(W6_,), srcs=(F1,), kind="sgxt"))
            o.append(it(f"SHF.R.U32.HI R{W4_}, RZ, 0x7, R{F2}", dsts=(W4_,), srcs=(F2,), kind="shf"))
            o.append(it(f"SHF.R.U32.HI R{W5_}, RZ, 0xe, R{F2}", dsts=(W5_,), srcs=(F2,), kind="shf"))
            o.append(it(f"SGXT.U32 R{W3_}, R{F2}, 0x10", dsts=(W3_,), srcs=(F2,), kind="sgxt"))
            o.append(it(f"SGXT.U32 R{W1_}, R{W1_}, 0x10", dsts=(W1_,), srcs=(W1_,), kind="sgxt"))
            o.append(it(f"SGXT.U32 R{W2_}, R{W2_}, 0x10", dsts=(W2_,), srcs=(W2_,), kind="sgxt"))
            o.append(it(f"SGXT.U32 R{W7_}, R{W7_}, 0x10", dsts=(W7_,), srcs=(W7_,), kind="sgxt"))
            o.extend(nxt2)
            o.append(it(f"SGXT.U32 R{W4_}, R{W4_}, 0x10", dsts=(W4_,), srcs=(W4_,), kind="sgxt"))
            o.append(it(f"SGXT.U32 R{W5_}, R{W5_}, 0x10", dsts=(W5_,), srcs=(W5_,), kind="sgxt"))
        else:
            # Exact K=6 3-funnel (ext8_k67<6>):
            #   F3=(WC:WB)>>sh (lo), F1=(WB:WA)>>sh (mid), F2=(mid:lo)>>18 (m0)
            #   w7=lo[0..15], w6=lo[6..21], w5=lo[12..27], w4=m0[0..15],
            #   w3=m0[6..21], w2=m0[12..27], w1=mid[4..19], w0=mid[10..25]
            o.append(it(f"SHF.R.U64 R{F3}, R{WC_}, {sb.ru(f'R{SH_REG}')}, R{WB_}", dsts=(F3,),
                        srcs=(WC_, WB_, SH_REG), kind="shf", wait=fw, y=True))
            o.append(it(f"SHF.R.U64 R{F1}, R{WB_}, R{SH_REG}, R{WA_}", dsts=(F1,),
                        srcs=(WB_, WA_, SH_REG), kind="shf"))
            o.extend(nxt)
            o.extend(pre)
            o.append(it(f"SHF.R.U64 R{F2}, R{F3}, 0x12, R{F1}", dsts=(F2,), srcs=(F3, F1), kind="shf"))
            o.append(it(f"SHF.R.U32.HI R{W1_}, RZ, 0x6, R{F3}", dsts=(W1_,), srcs=(F3,), kind="shf"))
            o.append(it(f"SHF.R.U32.HI R{W2_}, RZ, 0xc, R{F3}", dsts=(W2_,), srcs=(F3,), kind="shf"))
            o.append(it(f"SHF.R.U32.HI R{W6_}, RZ, 0x4, R{F1}", dsts=(W6_,), srcs=(F1,), kind="shf"))
            o.append(it(f"SHF.R.U32.HI R{W7_}, RZ, 0xa, R{F1}", dsts=(W7_,), srcs=(F1,), kind="shf"))
            o.append(it(f"SGXT.U32 R{W0_}, R{F3}, 0x10", dsts=(W0_,), srcs=(F3,), kind="sgxt"))
            o.append(it(f"SHF.R.U32.HI R{W4_}, RZ, 0x6, R{F2}", dsts=(W4_,), srcs=(F2,), kind="shf"))
            o.append(it(f"SHF.R.U32.HI R{W5_}, RZ, 0xc, R{F2}", dsts=(W5_,), srcs=(F2,), kind="shf"))
            o.append(it(f"SGXT.U32 R{W3_}, R{F2}, 0x10", dsts=(W3_,), srcs=(F2,), kind="sgxt"))
            o.append(it(f"SGXT.U32 R{W1_}, R{W1_}, 0x10", dsts=(W1_,), srcs=(W1_,), kind="sgxt"))
            o.append(it(f"SGXT.U32 R{W2_}, R{W2_}, 0x10", dsts=(W2_,), srcs=(W2_,), kind="sgxt"))
            o.append(it(f"SGXT.U32 R{W6_}, R{W6_}, 0x10", dsts=(W6_,), srcs=(W6_,), kind="sgxt"))
            o.append(it(f"SGXT.U32 R{W7_}, R{W7_}, 0x10", dsts=(W7_,), srcs=(W7_,), kind="sgxt"))
            o.extend(nxt2)
            o.append(it(f"SGXT.U32 R{W4_}, R{W4_}, 0x10", dsts=(W4_,), srcs=(W4_,), kind="sgxt"))
            o.append(it(f"SGXT.U32 R{W5_}, R{W5_}, 0x10", dsts=(W5_,), srcs=(W5_,), kind="sgxt"))

        # Port-B balanced (<= 30.8% PRMT) 8-way interleaved MUL1 dequant + HMMA.16816.F32 (Y=1, S02)
        imad_order = (W0_, W1_, W3_, W2_, W6_, W7_, W4_, W5_)
        for r in imad_order:
            o.append(it(f"IMAD R{r}, R{r}, {MUL1:#x}, RZ", dsts=(r,), srcs=(r,), kind="imad"))
        for idx in range(6):
            r = imad_order[idx]
            o.append(it(
                f"IDP.4A.U8.U8 R{r}, R{r}, {sb.ru(f'R{ONES}')}, {sb.ru(f'R{BIAS}')}",
                dsts=(r,), srcs=(r, ONES, BIAS), kind="idp", y=True,
            ))
        o.append(it(f"PRMT R{HD2 + 1}, R{W1_}, 0x5410, R{W0_}", dsts=(HD2 + 1,), srcs=(W1_, W0_), kind="prmt"))
        o.append(it(
            f"IDP.4A.U8.U8 R{W4_}, R{W4_}, {sb.ru(f'R{ONES}')}, {sb.ru(f'R{BIAS}')}",
            dsts=(W4_,), srcs=(W4_, ONES, BIAS), kind="idp", y=True,
        ))
        o.append(it(f"IDP.4A.U8.U8 R{W5_}, R{W5_}, R{ONES}, R{BIAS}", dsts=(W5_,), srcs=(W5_, ONES, BIAS), kind="idp"))
        o.append(it(f"PRMT R{HD2}, R{W3_}, 0x5410, R{W2_}", dsts=(HD2,), srcs=(W3_, W2_), kind="prmt"))
        o.append(it(
            f"HFMA2 R{HD2 + 1}, R{HD2 + 1}, {sb.ru(f'R{KINV}')}, {sb.ru(f'R{KBIAS}')}",
            dsts=(HD2 + 1,), srcs=(HD2 + 1, KINV, KBIAS), kind="hfma2", y=True,
        ))
        o.append(it(f"PRMT R{HD1}, R{W7_}, 0x5410, R{W6_}", dsts=(HD1,), srcs=(W7_, W6_), kind="prmt"))
        o.append(it(
            f"HFMA2 R{HD2}, R{HD2}, {sb.ru(f'R{KINV}')}, {sb.ru(f'R{KBIAS}')}",
            dsts=(HD2,), srcs=(HD2, KINV, KBIAS), kind="hfma2", y=True,
        ))
        o.append(it(f"PRMT R{HD1 + 1}, R{W5_}, 0x5410, R{W4_}", dsts=(HD1 + 1,), srcs=(W5_, W4_), kind="prmt"))
        o.append(it(
            f"HFMA2 R{HD1}, R{HD1}, {sb.ru(f'R{KINV}')}, {sb.ru(f'R{KBIAS}')}",
            dsts=(HD1,), srcs=(HD1, KINV, KBIAS), kind="hfma2", y=True,
        ))
        o.append(it(
            f"HFMA2 R{HD1 + 1}, R{HD1 + 1}, R{KINV}, R{KBIAS}",
            dsts=(HD1 + 1,), srcs=(HD1 + 1, KINV, KBIAS), kind="hfma2",
        ))
        o.append(it(
            f"HMMA.16816.F32 R{ch(t, 1)}, R{AFRAG}, R{HD2}, R{ch(t, 1)}",
            dsts=tuple(range(ch(t, 1), ch(t, 1) + 4)),
            srcs=(AFRAG, AFRAG + 1, AFRAG + 2, AFRAG + 3, HD2, HD2 + 1) + tuple(range(ch(t, 1), ch(t, 1) + 4)),
            kind="hmma", wait=hmma_w, y=True, minst=HSI,
        ))
        o.append(it(
            f"HMMA.16816.F32 R{ch(t, 0)}, R{AFRAG}, R{HD1}, R{ch(t, 0)}",
            dsts=tuple(range(ch(t, 0), ch(t, 0) + 4)),
            srcs=(AFRAG, AFRAG + 1, AFRAG + 2, AFRAG + 3, HD1, HD1 + 1) + tuple(range(ch(t, 0), ch(t, 0) + 4)),
            kind="hmma", y=True, minst=HSI,
        ))
        o.extend(apc)
        return o

    # Emit header
    sb.E(f"// {entry} — GLM-5.4 SM120 DenseCtaDesc Split-K EXL3 MUL1 K={bits} ({pol_tag})")
    sb.E(f"// M={m}, K={kdim}, SK={sk}, WK={wk} ({wk*32}t), CHUNK={chunk}, RING={ring_depth}, OUT_FP32={out_fp32}, smem={smem} B")
    sb.E(f".entry {entry}")
    sb.E("    .reg R0-R63")
    sb.E("    .regcount 64")
    sb.E("    .bar B0-B0")
    sb.E("    .param u64 d_desc")
    sb.E(f"    .shared .align 16 smem[{smem}]")
    sb.E()

    pro1 = []
    if use_l2ef:
        pro1 += [
            it("UMOV UR6, URZ", dsts=("UR6",), kind="umov", cmt="L2::evict_first lo"),
            it("UMOV UR7, 0x12f00000", dsts=("UR7",), srcs=("UR6",), kind="umov", cmt="L2::evict_first hi"),
        ]
    pro1 += [
        it("LDCU.64 UR4, c[0x0][0x358]", dsts=("UR4", "UR5"), kind="mem", wb="1"),
        it("LDCU.64 UR8, c[0x0][0x380]", dsts=("UR8", "UR9"), kind="mem", wb="1", minst=2, cmt="d_desc"),
        it("S2UR UR10, SR_CTAID.X", dsts=("UR10",), kind="mem", wb="0"),
        it("S2R R58, SR_TID.X", dsts=(58,), kind="mem", wb="5"),
        it("UIMAD.WIDE.U32 UR12, UR10, 0x20, UR8", dsts=("UR12", "UR13"), srcs=("UR8", "UR9", "UR10"),
           kind="uimad", wait="01"),
        it("SHF.R.U32.HI R56, RZ, 0x5, R58", dsts=(56,), srcs=(58,), kind="shf", wait="5"),
        it("SGXT.U32 R57, R58, 0x5", dsts=(57,), srcs=(58,), kind="sgxt"),
        it("MOV.64 R12, UR12", dsts=(12, 13), srcs=("UR12", "UR13"), kind="mov64"),
        it("LDG.E.128 R32, desc[UR4][R12.64+0x0]", dsts=(32, 33, 34, 35), srcs=(12, 13, "UR4", "UR5"),
           kind="mem", wb="2"),
        it("LDG.E.128 R36, desc[UR4][R12.64+0x10]", dsts=(36, 37, 38, 39), srcs=(12, 13, "UR4", "UR5"),
           kind="mem", wb="3"),
        it(f"ISETP.LT.AND P4, PT, R57, {ndata:#x}, PT", dsts=("P4",), srcs=(57,), kind="isetp"),
        it(f"IMAD R0, R56, {wstride:#x}, RZ", dsts=(0,), srcs=(56,), kind="imad"),
        it(f"IMAD R58, R56, {chunk:#x}, RZ", dsts=(58,), srcs=(56,), kind="imad"),
        it("SHF.L.U32 R1, R57, 0x4, RZ", dsts=(1,), srcs=(57,), kind="shf"),
        it(f"IADD3 R59, PT, PT, R0, {ring_off:#x}, RZ", dsts=(59,), srcs=(0,), kind="iadd3"),
        it(f"IADD3 R{GDST}, PT, PT, R1, R59, RZ", dsts=(GDST,), srcs=(1, 59), kind="iadd3"),
        it("@!P4 MOV R1, RZ", dsts=(1,), srcs=(), kind="mov", guard_p="P4", cmt="dummy lanes read offset 0"),
        it("IMAD R0, R58, R38, RZ", dsts=(0,), srcs=(58, 38), kind="imad", wait="3"),
        it("SHF.L.U32 R15, R38, 0x1, RZ", dsts=(15,), srcs=(38,), kind="shf"),
        it(f"IMAD R{ADV}, R38, 0x3, RZ", dsts=(ADV,), srcs=(38,), kind="imad"),
        it("IADD3 R0, PT, PT, R0, R1, RZ", dsts=(0,), srcs=(0, 1), kind="iadd3"),
        it("IADD3 R1, PT, PT, R0, R38, RZ", dsts=(1,), srcs=(0, 38), kind="iadd3"),
        it("IADD3 R15, PT, PT, R0, R15, RZ", dsts=(15,), srcs=(0, 15), kind="iadd3"),
        it(f"IMAD.WIDE.U32 R{GB}, R0, 0x1, R32", dsts=(GB, GB + 1), srcs=(0, 32, 33), kind="imad_wide", wait="2"),
        it(f"IMAD.WIDE.U32 R{GB1}, R1, 0x1, R32", dsts=(GB1, GB1 + 1), srcs=(1, 32, 33), kind="imad_wide"),
        it(f"IMAD.WIDE.U32 R{GB2}, R15, 0x1, R32", dsts=(GB2, GB2 + 1), srcs=(15, 32, 33), kind="imad_wide"),
    ]
    for s in range(ring_depth):
        pro1.extend(ldgsts_slice_items(s, cmt=" EARLY_PRELOAD"))
    sb.emit(pro1)

    pro2 = [
        it("R2UR UR14, R36", dsts=("UR14",), srcs=(36,), kind="r2ur"),
        it("R2UR UR15, R37", dsts=("UR15",), srcs=(37,), kind="r2ur"),
        it("R2UR UR16, R39", dsts=("UR16",), srcs=(39,), kind="r2ur"),
        it("SHF.R.U32.HI R18, RZ, 0x2, R57", dsts=(18,), srcs=(57,), kind="shf"),
        it("SGXT.U32 R16, R57, 0x2", dsts=(16,), srcs=(57,), kind="sgxt"),
        it(f"IMAD R17, R18, {kdim * (4 if m == 16 else 2):#x}, RZ", dsts=(17,), srcs=(18,), kind="imad"),
        it(f"IMAD R{ABASE}, R56, {apad_w:#x}, RZ", dsts=(ABASE,), srcs=(56,), kind="imad"),
        it(f"IMAD R17, R56, {chunk * piece_step:#x}, R17", dsts=(17,), srcs=(56, 17), kind="imad"),
        it(f"IMAD R{ABASE}, R18, 0x40, R{ABASE}", dsts=(ABASE,), srcs=(18, ABASE), kind="imad"),
        it(f"IMAD R17, R16, {8 if m == 16 else 4:#x}, R17", dsts=(17,), srcs=(16, 17), kind="imad"),
        it(f"IMAD R{ABASE}, R16, 0x10, R{ABASE}", dsts=(ABASE,), srcs=(16, ABASE), kind="imad"),
        it(f"IMAD.WIDE.U32 R{PBASE}, R17, 0x1, R34", dsts=(PBASE, PBASE + 1), srcs=(17, 34, 35), kind="imad_wide"),
        it(f"IADD3 R{ABASE}, PT, PT, R{ABASE}, {a_off:#x}, RZ", dsts=(ABASE,), srcs=(ABASE,), kind="iadd3"),
        it(f"MOV R{ONES}, 0x01010101", dsts=(ONES,), kind="mov"),
        it(f"MOV R{BIAS}, 0x6400", dsts=(BIAS,), kind="mov"),
        it(f"MOV R{KINV}, 0x1eee1eee", dsts=(KINV,), kind="mov"),
        it(f"MOV R{KBIAS}, 0xc931c931", dsts=(KBIAS,), kind="mov"),
    ]
    if bits == 7:
        pro2 += [
            it("IMAD R15, R57, 0x38, RZ", dsts=(15,), srcs=(57,), kind="imad"),
            it("IADD3 R1, PT, PT, R57, 0x1, RZ", dsts=(1,), srcs=(57,), kind="iadd3"),
            it("IADD3 R15, PT, PT, R15, 0x6f7, RZ", dsts=(15,), srcs=(15,), kind="iadd3"),
            it("SGXT.U32 R1, R1, 0x2", dsts=(1,), srcs=(1,), kind="sgxt"),
            it("SHF.R.U32.HI R11, RZ, 0x5, R15", dsts=(11,), srcs=(15,), kind="shf"),
            it(f"SHF.L.U32 R{SH_REG}, R1, 0x3, RZ", dsts=(SH_REG,), srcs=(1,), kind="shf"),
            it("ISETP.GE.AND P3, PT, R11, 0x38, PT", dsts=("P3",), srcs=(11,), kind="isetp"),
            it(f"IADD3 R{SH10_REG}, PT, PT, R{SH_REG}, 0xa, RZ", dsts=(SH10_REG,), srcs=(SH_REG,), kind="iadd3"),
        ]
        for r in range(ACC0, ACC0 + NACC):
            pro2.append(it(f"MOV R{r}, RZ", dsts=(r,), kind="mov"))
        pro2 += [
            it("@P3 IADD3 R11, PT, PT, R11, -0x38, RZ", dsts=(11,), srcs=(11,), kind="iadd3", guard_p="P3"),
            it("ISETP.EQ.AND P2, PT, R11, 0x37, PT", dsts=("P2",), srcs=(11,), kind="isetp"),
            it("IADD3 R2, PT, PT, R11, 0x1, RZ", dsts=(2,), srcs=(11,), kind="iadd3"),
            it(f"IADD3 R{LDSC_B}, PT, PT, R11, 0x2, RZ", dsts=(LDSC_B,), srcs=(11,), kind="iadd3"),
            it("@P2 MOV R2, RZ", dsts=(2,), srcs=(), kind="mov", guard_p="P2"),
            it(f"@P2 MOV R{LDSC_B}, 0x1", dsts=(LDSC_B,), srcs=(), kind="mov", guard_p="P2"),
        ]
    else:
        # K=6 lane window: idx2 = ((48*lane + 1583)>>5) - 48; idx1 = idx2-1; idx0 = idx1 ? idx1-1 : 47; sh = ((lane+1)&1)<<4
        pro2 += [
            it("IMAD R15, R57, 0x30, RZ", dsts=(15,), srcs=(57,), kind="imad"),
            it("IADD3 R1, PT, PT, R57, 0x1, RZ", dsts=(1,), srcs=(57,), kind="iadd3"),
            it("IADD3 R15, PT, PT, R15, 0x62f, RZ", dsts=(15,), srcs=(15,), kind="iadd3"),
            it("SGXT.U32 R1, R1, 0x1", dsts=(1,), srcs=(1,), kind="sgxt"),
            it("SHF.R.U32.HI R15, RZ, 0x5, R15", dsts=(15,), srcs=(15,), kind="shf"),
            it(f"SHF.L.U32 R{SH_REG}, R1, 0x4, RZ", dsts=(SH_REG,), srcs=(1,), kind="shf"),
            it(f"IADD3 R{LDSC_B}, PT, PT, R15, -0x30, RZ", dsts=(LDSC_B,), srcs=(15,), kind="iadd3"),
            it(f"IADD3 R2, PT, PT, R{LDSC_B}, -0x1, RZ", dsts=(2,), srcs=(LDSC_B,), kind="iadd3"),
            it("ISETP.EQ.AND P2, PT, R2, RZ, PT", dsts=("P2",), srcs=(2,), kind="isetp"),
        ]
        for r in range(ACC0, ACC0 + NACC):
            pro2.append(it(f"MOV R{r}, RZ", dsts=(r,), kind="mov"))
        pro2 += [
            it("IADD3 R11, PT, PT, R2, -0x1, RZ", dsts=(11,), srcs=(2,), kind="iadd3"),
            it("@P2 MOV R11, 0x2f", dsts=(11,), srcs=(), kind="mov", guard_p="P2"),
        ]

    pro2 += [
        it(f"SHF.L.U32 R{LDSA_B}, R11, 0x2, RZ", dsts=(LDSA_B,), srcs=(11,), kind="shf"),
        it(f"SHF.L.U32 R{LDSB_B}, R2, 0x2, RZ", dsts=(LDSB_B,), srcs=(2,), kind="shf"),
        it(f"SHF.L.U32 R{LDSC_B}, R{LDSC_B}, 0x2, RZ", dsts=(LDSC_B,), srcs=(LDSC_B,), kind="shf"),
        it(f"IADD3 R{LDSA_B}, PT, PT, R{LDSA_B}, R59, RZ", dsts=(LDSA_B,), srcs=(LDSA_B, 59), kind="iadd3"),
        it(f"IADD3 R{LDSB_B}, PT, PT, R{LDSB_B}, R59, RZ", dsts=(LDSB_B,), srcs=(LDSB_B, 59), kind="iadd3"),
        it(f"IADD3 R{LDSC_B}, PT, PT, R{LDSC_B}, R59, RZ", dsts=(LDSC_B,), srcs=(LDSC_B, 59), kind="iadd3"),
    ]
    if m == 8:
        pro2 += [
            it(f"STS [R{ABASE}+0x4], RZ", srcs=(ABASE,), kind="sts"),
            it(f"STS [R{ABASE}+0xc], RZ", srcs=(ABASE,), kind="sts"),
            it(f"STS [R{ABASE}+0x204], RZ", srcs=(ABASE,), kind="sts"),
            it(f"STS [R{ABASE}+0x20c], RZ", srcs=(ABASE,), kind="sts"),
        ]
    sb.emit(pro2)

    if pdl != 0:
        sb.emit([it("ACQBULK", kind="mem", minst=4)])
        if pdl == 2:
            sb.emit([it("PREEXIT", kind="mem", minst=4)])

    loop0 = sb.cyc
    sb.emit(apieces_items(0) + lds_pair_items(0) + lds_extra_items(0))
    for j in range(nt):
        i, t = divmod(j, wnt)
        ald = aldg_items(i) if t == 0 else []
        nxt = lds_pair_items(j + 1) if j + 1 < nt else []
        pre = (
            ldgsts_slice_items(i + ring_depth, advance=(i + ring_depth >= 3))
            if (t == wnt - 1 and i + ring_depth < chunk)
            else []
        )
        apc = apieces_items(i + 1) if (t == 0 and i + 1 < chunk) else []
        nxt2 = lds_extra_items(j + 1) if j + 1 < nt else []
        sb.emit(tile_body_items(j, ald, nxt, pre, nxt2, apc))
    loop_cy = sb.cyc - loop0

    # Epilogue fold + pipelined batched LDS tree reduction + normal STG.E (no STG.E.EF!)
    epi_fold = [
        it("S2R R20, SR_TID.X", dsts=(20,), kind="mem", wb="1"),
        it("SHF.R.U32.HI R21, RZ, 0x5, R20", dsts=(21,), srcs=(20,), kind="shf", wait="1"),
        it("SGXT.U32 R0, R20, 0x2", dsts=(0,), srcs=(20,), kind="sgxt"),
        it("SGXT.U32 R3, R20, 0x5", dsts=(3,), srcs=(20,), kind="sgxt"),
        it(f"IMAD R2, R21, {m_red * cols * 4:#x}, RZ", dsts=(2,), srcs=(21,), kind="imad"),
        it("SHF.R.U32.HI R3, RZ, 0x2, R3", dsts=(3,), srcs=(3,), kind="shf"),
        it("SHF.L.U32 R0, R0, 0x3, RZ", dsts=(0,), srcs=(0,), kind="shf"),
        it(f"IMAD R2, R3, {cols * 4:#x}, R2", dsts=(2,), srcs=(3, 2), kind="imad"),
        it("IADD3 R2, PT, PT, R2, R0, RZ", dsts=(2,), srcs=(2, 0), kind="iadd3"),
    ]
    if pdl == 1:
        epi_fold.append(it("PREEXIT", kind="mem", minst=4))
    for t in range(wnt):
        for f in range(2):
            r0 = ch(t, f)
            epi_fold.append(it(f"STS.64 [R2+{(t * 16 + f * 8) * 4:#x}], R{r0}",
                               srcs=(2, r0, r0 + 1), kind="sts", rb="3", minst=2))
    if m == 16:
        for t in range(wnt):
            for f in range(2):
                r0 = ch(t, f) + 2
                epi_fold.append(it(f"STS.64 [R2+{a_off + (t * 16 + f * 8) * 4:#x}], R{r0}",
                                   srcs=(2, r0, r0 + 1), kind="sts", rb="3", minst=2))
    nwr = (m_red * cols + 31) // 32
    if wk > nwr:
        epi_fold.append(it(f"ISETP.GT.AND P3, PT, R21, {nwr - 1:#x}, PT", dsts=("P3",), srcs=(21,), kind="isetp"))
    epi_fold.append(it("MOV R0, RZ", dsts=(0,), kind="mov", wait="3", minst=2))
    epi_fold.append(it("BAR.SYNC.DEFER_BLOCKING 0x0", kind="mem", y=True, minst=6))
    if wk > nwr:
        epi_fold.append(it("@P3 EXIT", kind="mem", guard_p="P3", minst=5))
    sb.emit(epi_fold)

    epi_red = []
    if wk == 4:
        epi_red += [
            it("SHF.L.U32 R23, R20, 0x3, RZ", dsts=(23,), srcs=(20,), kind="shf"),
            it("LDS.64 R24, [R23+0x0]", dsts=(24, 25), srcs=(23,), kind="mem", wb="0"),
            it("LDS.64 R26, [R23+0x400]", dsts=(26, 27), srcs=(23,), kind="mem", wb="1"),
            it("LDS.64 R28, [R23+0x800]", dsts=(28, 29), srcs=(23,), kind="mem", wb="2"),
            it("LDS.64 R30, [R23+0xc00]", dsts=(30, 31), srcs=(23,), kind="mem", wb="3"),
            it("MOV.64 R16, UR14", dsts=(16, 17), srcs=("UR14", "UR15"), kind="mov64"),
            it("MOV R19, UR16", dsts=(19,), srcs=("UR16",), kind="mov"),
            it("SHF.R.U32.HI R21, RZ, 0x4, R20", dsts=(21,), srcs=(20,), kind="shf"),
            it("SGXT.U32 R4, R20, 0x4", dsts=(4,), srcs=(20,), kind="sgxt"),
            it(f"SHF.L.U32 R4, R4, {3 if out_fp32 else 2:#x}, RZ", dsts=(4,), srcs=(4,), kind="shf"),
            it("IMAD R0, R21, R19, R4", dsts=(0,), srcs=(21, 19, 4), kind="imad"),
            it("IMAD.WIDE.U32 R16, R0, 0x1, R16", dsts=(16, 17), srcs=(0, 16, 17), kind="imad_wide"),
            it("FADD R24, R24, R26", dsts=(24,), srcs=(24, 26), kind="fadd", wait="01"),
            it("FADD R25, R25, R27", dsts=(25,), srcs=(25, 27), kind="fadd"),
            it("FADD R28, R28, R30", dsts=(28,), srcs=(28, 30), kind="fadd", wait="23"),
            it("FADD R29, R29, R31", dsts=(29,), srcs=(29, 31), kind="fadd"),
            it("FADD R24, R24, R28", dsts=(24,), srcs=(24, 28), kind="fadd"),
            it("FADD R25, R25, R29", dsts=(25,), srcs=(25, 29), kind="fadd"),
        ]
        if out_fp32:
            epi_red.append(it("STG.E.64 desc[UR4][R16.64], R24", srcs=(16, 17, 24, 25), kind="stg", rb="4"))
        else:
            epi_red.append(it("F2FP.F16.F32.PACK_AB R24, R25, R24", dsts=(24,), srcs=(24, 25), kind="f2f"))
            epi_red.append(it("STG.E desc[UR4][R16.64], R24", srcs=(16, 17, 24), kind="stg", rb="4"))
        if m == 16:
            epi_red += [
                it(f"LDS.64 R32, [R23+{a_off + 0x0:#x}]", dsts=(32, 33), srcs=(23,), kind="mem", wb="0"),
                it(f"LDS.64 R34, [R23+{a_off + 0x400:#x}]", dsts=(34, 35), srcs=(23,), kind="mem", wb="1"),
                it(f"LDS.64 R36, [R23+{a_off + 0x800:#x}]", dsts=(36, 37), srcs=(23,), kind="mem", wb="2"),
                it(f"LDS.64 R38, [R23+{a_off + 0xc00:#x}]", dsts=(38, 39), srcs=(23,), kind="mem", wb="3"),
                it("SHF.L.U32 R0, R19, 0x3, RZ", dsts=(0,), srcs=(19,), kind="shf", wait="4"),
                it("IMAD.WIDE.U32 R16, R0, 0x1, R16", dsts=(16, 17), srcs=(0, 16, 17), kind="imad_wide"),
                it("FADD R32, R32, R34", dsts=(32,), srcs=(32, 34), kind="fadd", wait="01"),
                it("FADD R33, R33, R35", dsts=(33,), srcs=(33, 35), kind="fadd"),
                it("FADD R36, R36, R38", dsts=(36,), srcs=(36, 38), kind="fadd", wait="23"),
                it("FADD R37, R37, R39", dsts=(37,), srcs=(37, 39), kind="fadd"),
                it("FADD R32, R32, R36", dsts=(32,), srcs=(32, 36), kind="fadd"),
                it("FADD R33, R33, R37", dsts=(33,), srcs=(33, 37), kind="fadd"),
            ]
            if out_fp32:
                epi_red.append(it("STG.E.64 desc[UR4][R16.64], R32", srcs=(16, 17, 32, 33), kind="stg", rb="4"))
            else:
                epi_red.append(it("F2FP.F16.F32.PACK_AB R32, R33, R32", dsts=(32,), srcs=(32, 33), kind="f2f"))
                epi_red.append(it("STG.E desc[UR4][R16.64], R32", srcs=(16, 17, 32), kind="stg", rb="4"))
        epi_red.append(it("MOV R0, RZ", dsts=(0,), kind="mov", wait="4", minst=2))
    else:
        epi_red.append(it("SHF.L.U32 R23, R20, 0x2, RZ", dsts=(23,), srcs=(20,), kind="shf"))

        def emit_batch8(base_off: int, dst_reg: int, overlap_addr: bool = False):
            o = [
                it(f"LDS R24, [R23+{base_off + 0x000:#x}]", dsts=(24,), srcs=(23,), kind="mem", wb="0"),
                it(f"LDS R25, [R23+{base_off + 0x400:#x}]", dsts=(25,), srcs=(23,), kind="mem", wb="1"),
                it(f"LDS R26, [R23+{base_off + 0x800:#x}]", dsts=(26,), srcs=(23,), kind="mem", wb="2"),
                it(f"LDS R27, [R23+{base_off + 0xc00:#x}]", dsts=(27,), srcs=(23,), kind="mem", wb="3"),
                it(f"LDS R28, [R23+{base_off + 0x1000:#x}]", dsts=(28,), srcs=(23,), kind="mem", wb="4"),
                it(f"LDS R29, [R23+{base_off + 0x1400:#x}]", dsts=(29,), srcs=(23,), kind="mem", wb="5"),
            ]
            if overlap_addr:
                o += [
                    it("MOV.64 R16, UR14", dsts=(16, 17), srcs=("UR14", "UR15"), kind="mov64"),
                    it("MOV R19, UR16", dsts=(19,), srcs=("UR16",), kind="mov"),
                    it("SHF.R.U32.HI R21, RZ, 0x5, R20", dsts=(21,), srcs=(20,), kind="shf"),
                    it("SGXT.U32 R4, R20, 0x5", dsts=(4,), srcs=(20,), kind="sgxt"),
                    it(f"SHF.L.U32 R4, R4, {2 if out_fp32 else 1:#x}, RZ", dsts=(4,), srcs=(4,), kind="shf"),
                    it("IMAD R0, R21, R19, R4", dsts=(0,), srcs=(21, 19, 4), kind="imad"),
                    it("IMAD.WIDE.U32 R16, R0, 0x1, R16", dsts=(16, 17), srcs=(0, 16, 17), kind="imad_wide"),
                ]
            o += [
                it("FADD R24, R24, R25", dsts=(24,), srcs=(24, 25), kind="fadd", wait="01"),
                it(f"LDS R30, [R23+{base_off + 0x1800:#x}]", dsts=(30,), srcs=(23,), kind="mem", wb="0"),
                it(f"LDS R31, [R23+{base_off + 0x1c00:#x}]", dsts=(31,), srcs=(23,), kind="mem", wb="1"),
                it("FADD R26, R26, R27", dsts=(26,), srcs=(26, 27), kind="fadd", wait="23"),
                it("FADD R28, R28, R29", dsts=(28,), srcs=(28, 29), kind="fadd", wait="45"),
                it("FADD R24, R24, R26", dsts=(24,), srcs=(24, 26), kind="fadd"),
                it("FADD R30, R30, R31", dsts=(30,), srcs=(30, 31), kind="fadd", wait="01"),
                it("FADD R28, R28, R30", dsts=(28,), srcs=(28, 30), kind="fadd"),
                it(f"FADD R{dst_reg}, R24, R28", dsts=(dst_reg,), srcs=(24, 28), kind="fadd"),
            ]
            return o

        epi_red += emit_batch8(0, 22, overlap_addr=True)
        if wk == 16:
            epi_red += emit_batch8(8 * 0x400, 32, overlap_addr=False)
            epi_red.append(it("FADD R22, R22, R32", dsts=(22,), srcs=(22, 32), kind="fadd"))
        if out_fp32:
            epi_red.append(it("STG.E desc[UR4][R16.64], R22", srcs=(16, 17, 22), kind="stg", rb="3"))
        else:
            epi_red.append(it("F2F.F16.F32 R22, R22", dsts=(22,), srcs=(22,), kind="f2f", wb="4"))
            epi_red.append(it("STG.E.U16 desc[UR4][R16.64], R22", srcs=(16, 17, 22), kind="stg", wait="4", rb="3"))

        if m == 16:
            epi_red.append(it("SHF.L.U32 R0, R19, 0x3, RZ", dsts=(0,), srcs=(19,), kind="shf", wait="3"))
            epi_red.append(it("IMAD.WIDE.U32 R16, R0, 0x1, R16", dsts=(16, 17), srcs=(0, 16, 17), kind="imad_wide"))
            epi_red += emit_batch8(a_off, 22, overlap_addr=False)
            if wk == 16:
                epi_red += emit_batch8(a_off + 8 * 0x400, 32, overlap_addr=False)
                epi_red.append(it("FADD R22, R22, R32", dsts=(22,), srcs=(22, 32), kind="fadd"))
            if out_fp32:
                epi_red.append(it("STG.E desc[UR4][R16.64], R22", srcs=(16, 17, 22), kind="stg", rb="3"))
            else:
                epi_red.append(it("F2F.F16.F32 R22, R22", dsts=(22,), srcs=(22,), kind="f2f", wb="4"))
                epi_red.append(it("STG.E.U16 desc[UR4][R16.64], R22", srcs=(16, 17, 22), kind="stg", wait="4", rb="3"))
        epi_red.append(it("MOV R0, RZ", dsts=(0,), kind="mov", wait="3", minst=2))

    epi_red += [it("EXIT", kind="mem", minst=5), it("BRA 0x0", kind="mem", minst=5)]
    sb.emit(epi_red)
    sb.E(".endentry")

    n_insns = _validate_sass_regcap(sb.lines, 59)
    meta = {
        "entry": entry, "mode": "dense-splitk", "bits": bits, "m": m, "k": kdim, "n": 0,
        "sk": sk, "wk": wk, "block_threads": wk * 32, "chunk": chunk, "l2_policy": l2_policy,
        "regcount": 64, "smem": smem, "smem_bytes": smem, "insns": n_insns,
        "cyc_per_tile": round(loop_cy / nt, 1),
    }
    return "\n".join(sb.lines) + "\n", meta


# ============================================================================
# GENERATOR 2: Routed MoE M=8 Guarded Decode Wave Canons (`K in {3, 4, 5}`, TP4 & TP8)
# ============================================================================
def generate_moe_m8(
    direction: str,
    bits: int,
    kdim: int,
    ndim: int,
    wk: int | None = None,
    l2_policy: str = "evict_first",
    entry: str | None = None,
) -> tuple[str, dict[str, Any]]:
    assert direction in ("up", "dn")
    assert bits in (3, 4, 5), f"moe-m8 supports K in {{3, 4, 5}}, got {bits}"
    assert l2_policy in ("evict_first", "evict_normal")
    wnt = 2
    cols = wnt * 16  # 32 cols/CTA
    assert kdim % 16 == 0 and ndim % cols == 0
    groups = ndim // cols
    gshift, gmagic3 = _decompose_groups(groups)
    kslices = kdim // 16
    if wk is None:
        wk = 16 if kslices >= 64 else (8 if kslices >= 16 else 4)
    assert wk in (4, 8, 16) and kslices % wk == 0
    chunk = kslices // wk
    assert chunk >= 2, f"CHUNK={chunk} < 2 (K={kdim}, WK={wk})"

    twords = 8 * bits          # K=3: 24, K=4: 32, K=5: 40
    slice_b = wnt * twords * 4 # K=3: 192B, K=4: 256B, K=5: 320B
    slot_b = 512               # 32 lanes x 16B LDGSTS.E.BYPASS.128
    ndata = slice_b // 16      # K=3: 12, K=4: 16, K=5: 20
    nt_total = ndim // 16
    slice_stride_bytes = nt_total * twords * 4
    ring_depth = 2
    wstride = ring_depth * slot_b
    m_red = 8
    a_off = wk * m_red * cols * 4
    apad_w = 2 * 32 * 16
    ring_off = a_off + wk * apad_w
    smem = ring_off + wk * wstride
    nt = chunk * wnt

    use_l2ef = (l2_policy == "evict_first")
    w_desc = "UR6" if use_l2ef else "UR4"
    w_desc_srcs = ("UR6", "UR7") if use_l2ef else ("UR4", "UR5")
    pol_tag = "l2ef" if use_l2ef else "l2norm"
    d_ch = "u" if direction == "up" else "d"
    if entry is None:
        entry = f"glm54_moe_{d_ch}k{bits}_m8g_k{kdim}_n{ndim}_{pol_tag}"

    # Register map (strictly R0..R59 -> .regcount 64, 0 spills!)
    LDSA_B, WB_, WA_ = 1, 2, 3
    SH_REG, SH10_REG = 4, 19
    KINV, KBIAS = 5, 44
    ONES, BIAS = 6, 7
    F1, F2 = 8, 9
    GDST, LDSB_B = 10, 11
    GB, GB1, GB2 = 12, 46, 48
    ADV = 45
    ABASE = 14
    W0_, W1_, W2_, W3_ = 15, 16, 17, 18
    W4_, W5_, W6_, W7_ = 56, 57, 58, 59
    HD1, HD2 = 24, 26
    ACC0 = 28
    PBASE = 50
    AFRAG = 52
    # For K=5 extra LDS bases (only used in K=5; R20, R21, R22, R23 free!)
    LDSC_B, LDSD_B = 20, 21
    WC_, WD_ = 22, 23
    HSI = 2

    def ch(t: int, f: int) -> int:
        return ACC0 + (t * 2 + f) * 4

    def slot_of(i: int) -> int:
        return i & 1

    def ring_bar(i: int) -> int:
        return 2 + (i & 1)

    def base_pair(i: int) -> int:
        return (GB, GB1, GB2)[i % 3]

    sb = SassBuilder(use_reuse=True)
    it = sb.it

    def slot_group_items(item_r: int, slot_r: int, grp_r: int, wait_s: str = ""):
        assert item_r != slot_r, (
            f"slot_group_items: item_r (R{item_r}) must differ from slot_r (R{slot_r}) to prevent clobber"
        )
        assert slot_r != grp_r, (
            f"slot_group_items: slot_r (R{slot_r}) must differ from grp_r (R{grp_r})"
        )
        if gmagic3:
            return [
                it(f"SHF.R.U32.HI R{slot_r}, RZ, {gshift:#x}, R{item_r}",
                   dsts=(slot_r,), srcs=(item_r,), kind="shf", wait=wait_s),
                it(f"IMAD R{slot_r}, R{slot_r}, 0xaaab, RZ", dsts=(slot_r,), srcs=(slot_r,), kind="imad"),
                it(f"SHF.R.U32.HI R{slot_r}, RZ, 0x11, R{slot_r}", dsts=(slot_r,), srcs=(slot_r,), kind="shf"),
                it(f"IMAD R{grp_r}, R{slot_r}, {(-groups) & 0xffffffff:#x}, R{item_r}",
                   dsts=(grp_r,), srcs=(slot_r, item_r), kind="imad"),
            ]
        return [
            it(f"SHF.R.U32.HI R{slot_r}, RZ, {gshift:#x}, R{item_r}",
               dsts=(slot_r,), srcs=(item_r,), kind="shf", wait=wait_s),
            it(f"LOP3.LUT R{grp_r}, R{item_r}, {groups - 1:#x}, RZ, 0xc0, !PT",
               dsts=(grp_r,), srcs=(item_r,), kind="lop3"),
        ]

    def ldgsts_slice_items(i: int, advance: bool = False):
        b = base_pair(i)
        o = []
        if advance:
            o.append(it(f"IMAD.WIDE.U32 R{b}, R{ADV}, 0x1, R{b}",
                        dsts=(b, b + 1), srcs=(b, b + 1, ADV), kind="imad_wide"))
        o.append(it(
            f"LDGSTS.E.BYPASS.128 [R{GDST}+{slot_of(i) * slot_b:#x}], desc[{w_desc}][R{b}.64]",
            srcs=(b, b + 1, GDST) + w_desc_srcs, kind="mem", wb=str(ring_bar(i)), minst=1,
        ))
        return o

    def apieces_items(i: int):
        reg = (i & 1) * 512
        return [
            it(f"LDGSTS.E [R{ABASE}+{reg:#x}], desc[UR4][R{PBASE}.64+{i * 32:#x}]",
               srcs=(PBASE, PBASE + 1, ABASE), kind="mem", wb="1", minst=1),
            it(f"LDGSTS.E [R{ABASE}+{reg + 8:#x}], desc[UR4][R{PBASE}.64+{i * 32 + 16:#x}]",
               srcs=(PBASE, PBASE + 1, ABASE), kind="mem", wb="0", minst=1),
        ]

    def aldg_items(i: int):
        return [it(
            f"LDS.128 R{AFRAG}, [R{ABASE}+{(i & 1) * 512:#x}]",
            dsts=(AFRAG, AFRAG + 1, AFRAG + 2, AFRAG + 3),
            srcs=(ABASE,), kind="mem", wait="01", wb="0", minst=1,
        )]

    def lds_tile_items(j: int):
        i, t = divmod(j, wnt)
        off = slot_of(i) * slot_b + t * twords * 4
        w = str(ring_bar(i)) if t == 0 else ""
        o = [
            it(f"LDS R{WB_}, [R{LDSB_B}+{off:#x}]", dsts=(WB_,), srcs=(LDSB_B,), kind="mem", wait=w, wb="4"),
            it(f"LDS R{WA_}, [R{LDSA_B}+{off:#x}]", dsts=(WA_,), srcs=(LDSA_B,), kind="mem", wb="5"),
        ]
        if bits == 5:
            o += [
                it(f"LDS R{WC_}, [R{LDSC_B}+{off:#x}]", dsts=(WC_,), srcs=(LDSC_B,), kind="mem", wait="4", wb="4"),
                it(f"LDS R{WD_}, [R{LDSD_B}+{off:#x}]", dsts=(WD_,), srcs=(LDSD_B,), kind="mem", wait="5", wb="5"),
            ]
        return o

    def tile_body_items(j: int, ald, nxt, pre, apc):
        t = j % wnt
        hmma_w = "0" if t == 0 else ""
        o = []
        o.extend(ald)

        if bits == 3:
            # Exact K=3 2-funnel (matching dn3_m8g_l2ef.sass):
            #   F2 = (WA:WB) >> SH_REG  -> w7(+0), w6(+3), w5(+6), w4(+9)
            #   F1 = (WA:WB) >> (SH_REG+12) -> w3(+0), w2(+3), w1(+6), w0(+9)
            o.append(it(f"SHF.R.U64 R{F2}, R{WB_}, {sb.ru(f'R{SH_REG}')}, R{WA_}", dsts=(F2,),
                        srcs=(WB_, WA_, SH_REG), kind="shf", wait="45", y=True))
            o.append(it(f"SHF.R.U64 R{F1}, R{WB_}, R{SH10_REG}, R{WA_}", dsts=(F1,),
                        srcs=(WB_, WA_, SH10_REG), kind="shf"))
            o.extend(nxt)
            o.extend(pre)
            o.append(it(f"SHF.R.U32.HI R{W1_}, RZ, 0x3, R{F2}", dsts=(W1_,), srcs=(F2,), kind="shf"))
            o.append(it(f"SHF.R.U32.HI R{W2_}, RZ, 0x6, R{F2}", dsts=(W2_,), srcs=(F2,), kind="shf"))
            o.append(it(f"SHF.R.U32.HI R{W3_}, RZ, 0x9, R{F2}", dsts=(W3_,), srcs=(F2,), kind="shf"))
            o.append(it(f"SHF.R.U32.HI R{W5_}, RZ, 0x3, R{F1}", dsts=(W5_,), srcs=(F1,), kind="shf"))
            o.append(it(f"SHF.R.U32.HI R{W6_}, RZ, 0x6, R{F1}", dsts=(W6_,), srcs=(F1,), kind="shf"))
            o.append(it(f"SHF.R.U32.HI R{W7_}, RZ, 0x9, R{F1}", dsts=(W7_,), srcs=(F1,), kind="shf"))
            o.append(it(f"SGXT.U32 R{W0_}, R{F2}, 0x10", dsts=(W0_,), srcs=(F2,), kind="sgxt"))
            o.append(it(f"SGXT.U32 R{W4_}, R{F1}, 0x10", dsts=(W4_,), srcs=(F1,), kind="sgxt"))
            for r in (W1_, W2_, W3_, W5_, W6_, W7_):
                o.append(it(f"SGXT.U32 R{r}, R{r}, 0x10", dsts=(r,), srcs=(r,), kind="sgxt"))
        elif bits == 4:
            # Exact K=4 1-funnel: F1 = (WA:WB) >> 20; w7..w4 from WB at 0,4,8,12; w3=WB>>16; w2..w0 from F1 at 0,4,8
            o.append(it(f"SHF.R.U64 R{F1}, R{WB_}, 0x14, R{WA_}", dsts=(F1,),
                        srcs=(WB_, WA_), kind="shf", wait="45"))
            o.append(it(f"MOV R{F2}, R{WB_}", dsts=(F2,), srcs=(WB_,), kind="mov"))
            o.extend(nxt)
            o.extend(pre)
            o.append(it(f"SHF.R.U32.HI R{W1_}, RZ, 0x4, R{F2}", dsts=(W1_,), srcs=(F2,), kind="shf"))
            o.append(it(f"SHF.R.U32.HI R{W2_}, RZ, 0x8, R{F2}", dsts=(W2_,), srcs=(F2,), kind="shf"))
            o.append(it(f"SHF.R.U32.HI R{W3_}, RZ, 0xc, R{F2}", dsts=(W3_,), srcs=(F2,), kind="shf"))
            o.append(it(f"SHF.R.U32.HI R{W4_}, RZ, 0x10, R{F2}", dsts=(W4_,), srcs=(F2,), kind="shf"))
            o.append(it(f"SHF.R.U32.HI R{W6_}, RZ, 0x4, R{F1}", dsts=(W6_,), srcs=(F1,), kind="shf"))
            o.append(it(f"SHF.R.U32.HI R{W7_}, RZ, 0x8, R{F1}", dsts=(W7_,), srcs=(F1,), kind="shf"))
            o.append(it(f"SGXT.U32 R{W0_}, R{F2}, 0x10", dsts=(W0_,), srcs=(F2,), kind="sgxt"))
            o.append(it(f"SGXT.U32 R{W5_}, R{F1}, 0x10", dsts=(W5_,), srcs=(F1,), kind="sgxt"))
            for r in (W1_, W2_, W3_, W6_, W7_):
                o.append(it(f"SGXT.U32 R{r}, R{r}, 0x10", dsts=(r,), srcs=(r,), kind="sgxt"))
        else:
            # Exact K=5 2-funnel (verified directly from uk5_m8w_wk8_k2048_n512.cubin!):
            #   F1 = (WA:WB) >> SH_REG  -> w0(+0), w1(+5), w2(+10), w3(+15)
            #   F2 = (WC:WD) >> SH10_REG -> w4(+0), w5(+5), w6(+10), w7(+15)
            o.append(it(f"SHF.R.U64 R{F1}, R{WB_}, R{SH_REG}, R{WA_}", dsts=(F1,),
                        srcs=(WB_, WA_, SH_REG), kind="shf", wait="45"))
            o.append(it(f"SHF.R.U64 R{F2}, R{WD_}, R{SH10_REG}, R{WC_}", dsts=(F2,),
                        srcs=(WD_, WC_, SH10_REG), kind="shf"))
            o.extend(nxt)
            o.extend(pre)
            o.append(it(f"SHF.R.U32.HI R{W1_}, RZ, 0x5, R{F2}", dsts=(W1_,), srcs=(F2,), kind="shf"))
            o.append(it(f"SHF.R.U32.HI R{W2_}, RZ, 0xa, R{F2}", dsts=(W2_,), srcs=(F2,), kind="shf"))
            o.append(it(f"SHF.R.U32.HI R{W3_}, RZ, 0xf, R{F2}", dsts=(W3_,), srcs=(F2,), kind="shf"))
            o.append(it(f"SHF.R.U32.HI R{W5_}, RZ, 0x5, R{F1}", dsts=(W5_,), srcs=(F1,), kind="shf"))
            o.append(it(f"SHF.R.U32.HI R{W6_}, RZ, 0xa, R{F1}", dsts=(W6_,), srcs=(F1,), kind="shf"))
            o.append(it(f"SHF.R.U32.HI R{W7_}, RZ, 0xf, R{F1}", dsts=(W7_,), srcs=(F1,), kind="shf"))
            o.append(it(f"SGXT.U32 R{W0_}, R{F2}, 0x10", dsts=(W0_,), srcs=(F2,), kind="sgxt"))
            o.append(it(f"SGXT.U32 R{W4_}, R{F1}, 0x10", dsts=(W4_,), srcs=(F1,), kind="sgxt"))
            for r in (W1_, W2_, W3_, W5_, W6_, W7_):
                o.append(it(f"SGXT.U32 R{r}, R{r}, 0x10", dsts=(r,), srcs=(r,), kind="sgxt"))

        # Port-B balanced MUL1 dequant + HMMA.16816.F32
        imad_order = (W0_, W1_, W3_, W2_, W6_, W7_, W4_, W5_)
        for r in imad_order:
            o.append(it(f"IMAD R{r}, R{r}, {MUL1:#x}, RZ", dsts=(r,), srcs=(r,), kind="imad"))
        for idx in range(6):
            r = imad_order[idx]
            o.append(it(
                f"IDP.4A.U8.U8 R{r}, R{r}, {sb.ru(f'R{ONES}')}, {sb.ru(f'R{BIAS}')}",
                dsts=(r,), srcs=(r, ONES, BIAS), kind="idp", y=True,
            ))
        o.append(it(f"PRMT R{HD2 + 1}, R{W1_}, 0x5410, R{W0_}", dsts=(HD2 + 1,), srcs=(W1_, W0_), kind="prmt"))
        o.append(it(
            f"IDP.4A.U8.U8 R{W4_}, R{W4_}, {sb.ru(f'R{ONES}')}, {sb.ru(f'R{BIAS}')}",
            dsts=(W4_,), srcs=(W4_, ONES, BIAS), kind="idp", y=True,
        ))
        o.append(it(f"IDP.4A.U8.U8 R{W5_}, R{W5_}, R{ONES}, R{BIAS}", dsts=(W5_,), srcs=(W5_, ONES, BIAS), kind="idp"))
        o.append(it(f"PRMT R{HD2}, R{W3_}, 0x5410, R{W2_}", dsts=(HD2,), srcs=(W3_, W2_), kind="prmt"))
        o.append(it(
            f"HFMA2 R{HD2 + 1}, R{HD2 + 1}, {sb.ru(f'R{KINV}')}, {sb.ru(f'R{KBIAS}')}",
            dsts=(HD2 + 1,), srcs=(HD2 + 1, KINV, KBIAS), kind="hfma2", y=True,
        ))
        o.append(it(f"PRMT R{HD1}, R{W7_}, 0x5410, R{W6_}", dsts=(HD1,), srcs=(W7_, W6_), kind="prmt"))
        o.append(it(
            f"HFMA2 R{HD2}, R{HD2}, {sb.ru(f'R{KINV}')}, {sb.ru(f'R{KBIAS}')}",
            dsts=(HD2,), srcs=(HD2, KINV, KBIAS), kind="hfma2", y=True,
        ))
        o.append(it(f"PRMT R{HD1 + 1}, R{W5_}, 0x5410, R{W4_}", dsts=(HD1 + 1,), srcs=(W5_, W4_), kind="prmt"))
        o.append(it(
            f"HFMA2 R{HD1}, R{HD1}, {sb.ru(f'R{KINV}')}, {sb.ru(f'R{KBIAS}')}",
            dsts=(HD1,), srcs=(HD1, KINV, KBIAS), kind="hfma2", y=True,
        ))
        o.append(it(
            f"HFMA2 R{HD1 + 1}, R{HD1 + 1}, R{KINV}, R{KBIAS}",
            dsts=(HD1 + 1,), srcs=(HD1 + 1, KINV, KBIAS), kind="hfma2",
        ))
        o.append(it(
            f"HMMA.16816.F32 R{ch(t, 1)}, R{AFRAG}, R{HD2}, R{ch(t, 1)}",
            dsts=tuple(range(ch(t, 1), ch(t, 1) + 4)),
            srcs=(AFRAG, AFRAG + 1, AFRAG + 2, AFRAG + 3, HD2, HD2 + 1) + tuple(range(ch(t, 1), ch(t, 1) + 4)),
            kind="hmma", wait=hmma_w, y=True, minst=HSI,
        ))
        o.append(it(
            f"HMMA.16816.F32 R{ch(t, 0)}, R{AFRAG}, R{HD1}, R{ch(t, 0)}",
            dsts=tuple(range(ch(t, 0), ch(t, 0) + 4)),
            srcs=(AFRAG, AFRAG + 1, AFRAG + 2, AFRAG + 3, HD1, HD1 + 1) + tuple(range(ch(t, 0), ch(t, 0) + 4)),
            kind="hmma", y=True, minst=HSI,
        ))
        o.extend(apc)
        return o

    # Emit header + capture-safe empty-expert guard (`row_map[expert][0] == -1` -> `@P0 EXIT`)
    sb.E(f"// {entry} — GLM-5.4 SM120 MoE M=8 Guarded EXL3 MUL1 K={bits} ({direction}, K={kdim}, N={ndim}, {pol_tag})")
    sb.E(f".entry {entry}")
    sb.E("    .reg R0-R63")
    sb.E("    .regcount 64")
    sb.E("    .bar B0-B0")
    sb.E("    .param u64 d_tr")
    sb.E("    .param u64 d_a")
    sb.E("    .param u64 d_c")
    sb.E("    .param u64 d_rmap")
    sb.E(f"    .shared .align 16 smem[{smem}]")
    sb.E()

    guard = [
        it("LDCU.64 UR4, c[0x0][0x358]", dsts=("UR4", "UR5"), kind="mem", wb="4"),
        it("S2R R1, SR_CTAID.X", dsts=(1,), kind="mem", wb="0"),
        it("LDC.64 R20, c[0x0][0x398]", dsts=(20, 21), kind="mem", wb="1", cmt="d_rmap"),
    ]
    guard += slot_group_items(1, 2, 3, wait_s="0")
    if direction == "up":
        # Gate/up launch 2 slots per expert (2*e, 2*e+1); row_map is indexed by expert = slot >> 1
        guard.append(
            it("SHF.R.U32.HI R2, RZ, 0x1, R2", dsts=(2,), srcs=(2,), kind="shf", cmt="expert = slot >> 1")
        )
    guard += [
        it("SHF.L.U32 R2, R2, 0x5, RZ", dsts=(2,), srcs=(2,), kind="shf", cmt="expert * 32B"),
        it("IMAD.WIDE.U32 R20, R2, 0x1, R20", dsts=(20, 21), srcs=(2, 20, 21), kind="imad_wide", wait="1"),
        it("LDG.E.64 R24, desc[UR4][R20.64]", dsts=(24, 25), srcs=(20, 21, "UR4", "UR5"), kind="mem", wait="4", wb="2"),
        it("IADD3 R24, PT, PT, R24, 0x1, RZ", dsts=(24,), srcs=(24,), kind="iadd3", wait="2"),
        it("ISETP.EQ.AND P0, PT, R24, RZ, PT", dsts=("P0",), srcs=(24,), kind="isetp"),
        it("@P0 EXIT", kind="mem", guard_p="P0", minst=5, cmt="empty expert early exit"),
    ]
    sb.emit(guard)

    body_pro = []
    if use_l2ef:
        body_pro += [
            it("UMOV UR6, URZ", dsts=("UR6",), kind="umov", cmt="L2::evict_first lo (Cycle-1/Prelude/Coda)"),
            it("UMOV UR7, 0x12f00000", dsts=("UR7",), srcs=("UR6",), kind="umov", cmt="L2::evict_first hi"),
        ]
    body_pro += [
        it("S2R R58, SR_TID.X", dsts=(58,), kind="mem", wb="5"),
        it("S2R R0, SR_CTAID.X", dsts=(0,), kind="mem", wb="0"),
        it("LDC.64 R32, c[0x0][0x380]", dsts=(32, 33), kind="mem", wb="1", cmt="d_tr"),
        it("LDC.64 R34, c[0x0][0x388]", dsts=(34, 35), kind="mem", wb="3", cmt="d_a"),
        it("SHF.R.U32.HI R56, RZ, 0x5, R58", dsts=(56,), srcs=(58,), kind="shf", wait="5", cmt="warp"),
        it("SGXT.U32 R57, R58, 0x5", dsts=(57,), srcs=(58,), kind="sgxt", cmt="lane"),
    ]
    body_pro += slot_group_items(0, 36, 37, wait_s="0")  # R36=slot, R37=group
    body_pro += [
        it("SHF.L.U32 R1, R36, 0x3, RZ", dsts=(1,), srcs=(36,), kind="shf"),
        it("IMAD.WIDE.U32 R32, R1, 0x1, R32", dsts=(32, 33), srcs=(1, 32, 33), kind="imad_wide", wait="1"),
        it("LDG.E.64 R32, desc[UR4][R32.64]", dsts=(32, 33), srcs=(32, 33, "UR4", "UR5"), kind="mem", wb="2", cmt="plane base"),
        it(f"ISETP.LT.AND P4, PT, R57, {ndata:#x}, PT", dsts=("P4",), srcs=(57,), kind="isetp"),
        it(f"IMAD R0, R56, {wstride:#x}, RZ", dsts=(0,), srcs=(56,), kind="imad"),
        it("SHF.L.U32 R1, R57, 0x4, RZ", dsts=(1,), srcs=(57,), kind="shf"),
        it(f"IADD3 R59, PT, PT, R0, {ring_off:#x}, RZ", dsts=(59,), srcs=(0,), kind="iadd3"),
        it(f"IADD3 R{GDST}, PT, PT, R1, R59, RZ", dsts=(GDST,), srcs=(1, 59), kind="iadd3"),
        it("@!P4 MOV R1, RZ", dsts=(1,), srcs=(), kind="mov", guard_p="P4", cmt="dummy lanes read offset 0"),
        it(f"IMAD R0, R56, {chunk * slice_stride_bytes:#x}, R1", dsts=(0,), srcs=(56, 1), kind="imad"),
        it(f"IMAD R0, R37, {slice_b:#x}, R0", dsts=(0,), srcs=(37, 0), kind="imad"),
        it(f"IADD3 R1, PT, PT, R0, {slice_stride_bytes:#x}, RZ", dsts=(1,), srcs=(0,), kind="iadd3"),
        it(f"IADD3 R15, PT, PT, R0, {2 * slice_stride_bytes:#x}, RZ", dsts=(15,), srcs=(0,), kind="iadd3"),
        it(f"MOV R{ADV}, {3 * slice_stride_bytes:#x}", dsts=(ADV,), kind="mov"),
        it(f"IMAD.WIDE.U32 R{GB}, R0, 0x1, R32", dsts=(GB, GB + 1), srcs=(0, 32, 33), kind="imad_wide", wait="2"),
        it(f"IMAD.WIDE.U32 R{GB1}, R1, 0x1, R32", dsts=(GB1, GB1 + 1), srcs=(1, 32, 33), kind="imad_wide"),
        it(f"IMAD.WIDE.U32 R{GB2}, R15, 0x1, R32", dsts=(GB2, GB2 + 1), srcs=(15, 32, 33), kind="imad_wide"),
        # Consume LDC.64 d_a (wait="3") BEFORE ring preload arms B2/B3 -> 0 recycle-stale!
        it("SHF.R.U32.HI R18, RZ, 0x2, R57", dsts=(18,), srcs=(57,), kind="shf"),
        it("SGXT.U32 R16, R57, 0x2", dsts=(16,), srcs=(57,), kind="sgxt"),
        it(f"IMAD R17, R36, {8 * kdim * 2:#x}, RZ", dsts=(17,), srcs=(36,), kind="imad"),
        it(f"IMAD R17, R18, {kdim * 2:#x}, R17", dsts=(17,), srcs=(18, 17), kind="imad"),
        it(f"IMAD R17, R56, {chunk * 32:#x}, R17", dsts=(17,), srcs=(56, 17), kind="imad"),
        it("IMAD R17, R16, 0x4, R17", dsts=(17,), srcs=(16, 17), kind="imad"),
        it(f"IMAD.WIDE.U32 R{PBASE}, R17, 0x1, R34", dsts=(PBASE, PBASE + 1), srcs=(17, 34, 35),
           kind="imad_wide", wait="3"),
    ]
    for s in range(ring_depth):
        body_pro.extend(ldgsts_slice_items(s))

    # A-matrix ping-pong SMEM
    body_pro += [
        it(f"IMAD R{ABASE}, R56, {apad_w:#x}, RZ", dsts=(ABASE,), srcs=(56,), kind="imad"),
        it(f"IMAD R{ABASE}, R18, 0x40, R{ABASE}", dsts=(ABASE,), srcs=(18, ABASE), kind="imad"),
        it(f"IMAD R{ABASE}, R16, 0x10, R{ABASE}", dsts=(ABASE,), srcs=(16, ABASE), kind="imad"),
        it(f"IADD3 R{ABASE}, PT, PT, R{ABASE}, {a_off:#x}, RZ", dsts=(ABASE,), srcs=(ABASE,), kind="iadd3"),
        it(f"MOV R{ONES}, 0x01010101", dsts=(ONES,), kind="mov"),
        it(f"MOV R{BIAS}, 0x6400", dsts=(BIAS,), kind="mov"),
        it(f"MOV R{KINV}, 0x1eee1eee", dsts=(KINV,), kind="mov"),
        it(f"MOV R{KBIAS}, 0xc931c931", dsts=(KBIAS,), kind="mov"),
        it(f"STS [R{ABASE}+0x4], RZ", srcs=(ABASE,), kind="sts"),
        it(f"STS [R{ABASE}+0xc], RZ", srcs=(ABASE,), kind="sts"),
        it(f"STS [R{ABASE}+0x204], RZ", srcs=(ABASE,), kind="sts"),
        it(f"STS [R{ABASE}+0x20c], RZ", srcs=(ABASE,), kind="sts"),
    ]

    # Per-lane LDS window offsets for K=3, K=4, or K=5
    if bits == 3:
        body_pro += [
            it("IMAD R15, R57, 0x18, RZ", dsts=(15,), srcs=(57,), kind="imad"),
            it("IADD3 R11, PT, PT, R15, 0x2f3, RZ", dsts=(11,), srcs=(15,), kind="iadd3"),
            it("IADD3 R15, PT, PT, R15, 0x318, RZ", dsts=(15,), srcs=(15,), kind="iadd3"),
            it("SHF.R.U32.HI R11, RZ, 0x5, R11", dsts=(11,), srcs=(11,), kind="shf"),
            it("ISETP.GE.AND P3, PT, R11, 0x18, PT", dsts=("P3",), srcs=(11,), kind="isetp"),
            it("IADD3 R2, PT, PT, R15, -0x1, RZ", dsts=(2,), srcs=(15,), kind="iadd3"),
            it("SHF.R.U32.HI R2, RZ, 0x5, R2", dsts=(2,), srcs=(2,), kind="shf"),
            it(f"IMAD R{SH_REG}, R15, -0x1, RZ", dsts=(SH_REG,), srcs=(15,), kind="imad"),
            it(f"LOP3.LUT R{SH_REG}, R{SH_REG}, 0x1f, RZ, 0xc0, !PT", dsts=(SH_REG,), srcs=(SH_REG,), kind="lop3"),
            it(f"IADD3 R{SH10_REG}, PT, PT, R{SH_REG}, 0xc, RZ", dsts=(SH10_REG,), srcs=(SH_REG,), kind="iadd3"),
            it("IADD3 R2, PT, PT, R2, -0x18, RZ", dsts=(2,), srcs=(2,), kind="iadd3"),
        ]
        for r in range(ACC0, ACC0 + 16):
            body_pro.append(it(f"MOV R{r}, RZ", dsts=(r,), kind="mov"))
        body_pro += [
            it("@P3 IADD3 R11, PT, PT, R11, -0x18, RZ", dsts=(11,), srcs=(11,), kind="iadd3", guard_p="P3"),
            it(f"SHF.L.U32 R{LDSA_B}, R11, 0x2, RZ", dsts=(LDSA_B,), srcs=(11,), kind="shf"),
            it(f"SHF.L.U32 R{LDSB_B}, R2, 0x2, RZ", dsts=(LDSB_B,), srcs=(2,), kind="shf"),
            it(f"IADD3 R{LDSA_B}, PT, PT, R{LDSA_B}, R59, RZ", dsts=(LDSA_B,), srcs=(LDSA_B, 59), kind="iadd3"),
            it(f"IADD3 R{LDSB_B}, PT, PT, R{LDSB_B}, R59, RZ", dsts=(LDSB_B,), srcs=(LDSB_B, 59), kind="iadd3"),
        ]
    elif bits == 4:
        body_pro += [
            it("IADD3 R11, PT, PT, R57, 0x1f, RZ", dsts=(11,), srcs=(57,), kind="iadd3"),
            it("LOP3.LUT R11, R11, 0x1f, RZ, 0xc0, !PT", dsts=(11,), srcs=(11,), kind="lop3"),
            it(f"SHF.L.U32 R{LDSA_B}, R11, 0x2, RZ", dsts=(LDSA_B,), srcs=(11,), kind="shf"),
            it(f"SHF.L.U32 R{LDSB_B}, R57, 0x2, RZ", dsts=(LDSB_B,), srcs=(57,), kind="shf"),
            it(f"IADD3 R{LDSA_B}, PT, PT, R{LDSA_B}, R59, RZ", dsts=(LDSA_B,), srcs=(LDSA_B, 59), kind="iadd3"),
            it(f"IADD3 R{LDSB_B}, PT, PT, R{LDSB_B}, R59, RZ", dsts=(LDSB_B,), srcs=(LDSB_B, 59), kind="iadd3"),
        ]
        for r in range(ACC0, ACC0 + 16):
            body_pro.append(it(f"MOV R{r}, RZ", dsts=(r,), kind="mov"))
    else:
        # Exact K=5 window (40 words/tile, matching uk5_m8w_wk8_k2048_n512.cubin!)
        body_pro += [
            it("IMAD R15, R57, 0x28, RZ", dsts=(15,), srcs=(57,), kind="imad"),
            it("SGXT.U32 R2, R57, 0x2", dsts=(2,), srcs=(57,), kind="sgxt"),
            it("ISETP.EQ.AND P5, PT, R2, 0x2, PT", dsts=("P5",), srcs=(2,), kind="isetp"),
            it("IADD3 R15, PT, PT, R15, 0x4f5, RZ", dsts=(15,), srcs=(15,), kind="iadd3"),
            it("SHF.R.U32.HI R11, RZ, 0x5, R15", dsts=(11,), srcs=(15,), kind="shf"),
            it("ISETP.GE.AND P3, PT, R11, 0x28, PT", dsts=("P3",), srcs=(11,), kind="isetp"),
            it(f"IMAD R{SH_REG}, R15, -0x1, RZ", dsts=(SH_REG,), srcs=(15,), kind="imad"),
            it(f"LOP3.LUT R{SH_REG}, R{SH_REG}, 0x1f, RZ, 0xc0, !PT", dsts=(SH_REG,), srcs=(SH_REG,), kind="lop3"),
            it(f"IADD3 R{SH_REG}, PT, PT, R{SH_REG}, 0x1, RZ", dsts=(SH_REG,), srcs=(SH_REG,), kind="iadd3"),
            it(f"IADD3 R{SH10_REG}, PT, PT, R{SH_REG}, 0xc, RZ", dsts=(SH10_REG,), srcs=(SH_REG,), kind="iadd3"),
            it("IADD3 R2, PT, PT, R11, -0x27, RZ", dsts=(2,), srcs=(11,), kind="iadd3"),
            it(f"IADD3 R{LDSD_B}, PT, PT, R11, -0x26, RZ", dsts=(LDSD_B,), srcs=(11,), kind="iadd3"),
        ]
        for r in range(ACC0, ACC0 + 16):
            body_pro.append(it(f"MOV R{r}, RZ", dsts=(r,), kind="mov"))
        body_pro += [
            it("@P3 IADD3 R11, PT, PT, R11, -0x28, RZ", dsts=(11,), srcs=(11,), kind="iadd3", guard_p="P3"),
            it(f"MOV R{LDSC_B}, R2", dsts=(LDSC_B,), srcs=(2,), kind="mov"),
            it(f"@P5 MOV R{LDSC_B}, R11", dsts=(LDSC_B,), srcs=(11,), kind="mov", guard_p="P5"),
            it(f"@P5 MOV R{LDSD_B}, R2", dsts=(LDSD_B,), srcs=(2,), kind="mov", guard_p="P5"),
            it(f"@P5 IADD3 R{SH10_REG}, PT, PT, R{SH10_REG}, -0x20, RZ",
               dsts=(SH10_REG,), srcs=(SH10_REG,), kind="iadd3", guard_p="P5"),
            it(f"SHF.L.U32 R{LDSA_B}, R11, 0x2, RZ", dsts=(LDSA_B,), srcs=(11,), kind="shf"),
            it(f"SHF.L.U32 R{LDSB_B}, R2, 0x2, RZ", dsts=(LDSB_B,), srcs=(2,), kind="shf"),
            it(f"SHF.L.U32 R{LDSC_B}, R{LDSC_B}, 0x2, RZ", dsts=(LDSC_B,), srcs=(LDSC_B,), kind="shf"),
            it(f"SHF.L.U32 R{LDSD_B}, R{LDSD_B}, 0x2, RZ", dsts=(LDSD_B,), srcs=(LDSD_B,), kind="shf"),
            it(f"IADD3 R{LDSA_B}, PT, PT, R{LDSA_B}, R59, RZ", dsts=(LDSA_B,), srcs=(LDSA_B, 59), kind="iadd3"),
            it(f"IADD3 R{LDSB_B}, PT, PT, R{LDSB_B}, R59, RZ", dsts=(LDSB_B,), srcs=(LDSB_B, 59), kind="iadd3"),
            it(f"IADD3 R{LDSC_B}, PT, PT, R{LDSC_B}, R59, RZ", dsts=(LDSC_B,), srcs=(LDSC_B, 59), kind="iadd3"),
            it(f"IADD3 R{LDSD_B}, PT, PT, R{LDSD_B}, R59, RZ", dsts=(LDSD_B,), srcs=(LDSD_B, 59), kind="iadd3"),
        ]
    sb.emit(body_pro)

    loop0 = sb.cyc
    sb.emit(apieces_items(0) + lds_tile_items(0))
    for j in range(nt):
        i, t = divmod(j, wnt)
        ald = aldg_items(i) if t == 0 else []
        nxt = lds_tile_items(j + 1) if j + 1 < nt else []
        pre = (
            ldgsts_slice_items(i + ring_depth, advance=(i + ring_depth >= 3))
            if (t == wnt - 1 and i + ring_depth < chunk)
            else []
        )
        apc = apieces_items(i + 1) if (t == 0 and i + 1 < chunk) else []
        sb.emit(tile_body_items(j, ald, nxt, pre, apc))
    loop_cy = sb.cyc - loop0

    # Epilogue: fold C-reg -> BAR.SYNC -> reduce -> normal STG.E.U16 (zero STG.E.EF!)
    epi_fold = [
        it("S2R R20, SR_TID.X", dsts=(20,), kind="mem", wb="1"),
        it("SHF.R.U32.HI R21, RZ, 0x5, R20", dsts=(21,), srcs=(20,), kind="shf", wait="1"),
        it("SGXT.U32 R0, R20, 0x2", dsts=(0,), srcs=(20,), kind="sgxt"),
        it("SGXT.U32 R3, R20, 0x5", dsts=(3,), srcs=(20,), kind="sgxt"),
        it(f"IMAD R2, R21, {m_red * cols * 4:#x}, RZ", dsts=(2,), srcs=(21,), kind="imad"),
        it("SHF.R.U32.HI R3, RZ, 0x2, R3", dsts=(3,), srcs=(3,), kind="shf"),
        it("SHF.L.U32 R0, R0, 0x3, RZ", dsts=(0,), srcs=(0,), kind="shf"),
        it(f"IMAD R2, R3, {cols * 4:#x}, R2", dsts=(2,), srcs=(3, 2), kind="imad"),
        it("IADD3 R2, PT, PT, R2, R0, RZ", dsts=(2,), srcs=(2, 0), kind="iadd3"),
    ]
    for t in range(wnt):
        for f in range(2):
            r0 = ch(t, f)
            epi_fold.append(it(f"STS.64 [R2+{(t * 16 + f * 8) * 4:#x}], R{r0}",
                               srcs=(2, r0, r0 + 1), kind="sts", rb="3", minst=2))
    nwr = (m_red * cols + 31) // 32
    if wk > nwr:
        epi_fold.append(it(f"ISETP.GT.AND P3, PT, R21, {nwr - 1:#x}, PT", dsts=("P3",), srcs=(21,), kind="isetp"))
    epi_fold.append(it("MOV R0, RZ", dsts=(0,), kind="mov", wait="3", minst=2))
    epi_fold.append(it("BAR.SYNC.DEFER_BLOCKING 0x0", kind="mem", y=True, minst=6))
    if wk > nwr:
        epi_fold.append(it("@P3 EXIT", kind="mem", guard_p="P3", minst=5))
    sb.emit(epi_fold)

    epi_red = [
        it("S2R R15, SR_CTAID.X", dsts=(15,), kind="mem", wb="4"),
        it("LDC.64 R16, c[0x0][0x390]", dsts=(16, 17), kind="mem", wb="5", cmt="d_c"),
    ]
    epi_red += slot_group_items(15, 18, 19, wait_s="4")
    if wk == 4:
        epi_red += [
            it("SHF.L.U32 R23, R20, 0x3, RZ", dsts=(23,), srcs=(20,), kind="shf"),
            it("LDS.64 R24, [R23+0x0]", dsts=(24, 25), srcs=(23,), kind="mem", wb="0"),
            it("LDS.64 R26, [R23+0x400]", dsts=(26, 27), srcs=(23,), kind="mem", wb="1"),
            it("LDS.64 R28, [R23+0x800]", dsts=(28, 29), srcs=(23,), kind="mem", wb="2"),
            it("LDS.64 R30, [R23+0xc00]", dsts=(30, 31), srcs=(23,), kind="mem", wb="3"),
            it("SHF.R.U32.HI R21, RZ, 0x4, R20", dsts=(21,), srcs=(20,), kind="shf"),
            it("SGXT.U32 R4, R20, 0x4", dsts=(4,), srcs=(20,), kind="sgxt"),
            it(f"IMAD R0, R18, {m_red * ndim * 2:#x}, RZ", dsts=(0,), srcs=(18,), kind="imad"),
            it(f"IMAD R0, R21, {ndim * 2:#x}, R0", dsts=(0,), srcs=(21, 0), kind="imad"),
            it(f"IMAD R0, R19, {cols * 2:#x}, R0", dsts=(0,), srcs=(19, 0), kind="imad"),
            it("IMAD R0, R4, 0x4, R0", dsts=(0,), srcs=(4, 0), kind="imad"),
            it("IMAD.WIDE.U32 R16, R0, 0x1, R16", dsts=(16, 17), srcs=(0, 16, 17), kind="imad_wide", wait="5"),
            it("FADD R24, R24, R26", dsts=(24,), srcs=(24, 26), kind="fadd", wait="01"),
            it("FADD R25, R25, R27", dsts=(25,), srcs=(25, 27), kind="fadd"),
            it("FADD R28, R28, R30", dsts=(28,), srcs=(28, 30), kind="fadd", wait="23"),
            it("FADD R29, R29, R31", dsts=(29,), srcs=(29, 31), kind="fadd"),
            it("FADD R24, R24, R28", dsts=(24,), srcs=(24, 28), kind="fadd"),
            it("FADD R25, R25, R29", dsts=(25,), srcs=(25, 29), kind="fadd"),
            it("F2FP.F16.F32.PACK_AB R24, R25, R24", dsts=(24,), srcs=(24, 25), kind="f2f"),
            it("STG.E desc[UR4][R16.64], R24", srcs=(16, 17, 24), kind="stg", rb="3"),
            it("MOV R0, RZ", dsts=(0,), kind="mov", wait="3", minst=2),
        ]
    else:
        epi_red += [
            it("SHF.L.U32 R23, R20, 0x2, RZ", dsts=(23,), srcs=(20,), kind="shf"),
            it("SHF.R.U32.HI R21, RZ, 0x5, R20", dsts=(21,), srcs=(20,), kind="shf"),
            it("SGXT.U32 R4, R20, 0x5", dsts=(4,), srcs=(20,), kind="sgxt"),
            it(f"IMAD R0, R18, {m_red * ndim * 2:#x}, RZ", dsts=(0,), srcs=(18,), kind="imad"),
            it(f"IMAD R0, R21, {ndim * 2:#x}, R0", dsts=(0,), srcs=(21, 0), kind="imad"),
            it(f"IMAD R0, R19, {cols * 2:#x}, R0", dsts=(0,), srcs=(19, 0), kind="imad"),
            it("IMAD R0, R4, 0x2, R0", dsts=(0,), srcs=(4, 0), kind="imad"),
            it("IMAD.WIDE.U32 R16, R0, 0x1, R16", dsts=(16, 17), srcs=(0, 16, 17), kind="imad_wide", wait="5"),
        ]

        def emit_batch8_m8(base_off: int, dst_reg: int):
            return [
                it(f"LDS R24, [R23+{base_off + 0x000:#x}]", dsts=(24,), srcs=(23,), kind="mem", wb="0"),
                it(f"LDS R25, [R23+{base_off + 0x400:#x}]", dsts=(25,), srcs=(23,), kind="mem", wb="1"),
                it(f"LDS R26, [R23+{base_off + 0x800:#x}]", dsts=(26,), srcs=(23,), kind="mem", wb="2"),
                it(f"LDS R27, [R23+{base_off + 0xc00:#x}]", dsts=(27,), srcs=(23,), kind="mem", wb="3"),
                it(f"LDS R28, [R23+{base_off + 0x1000:#x}]", dsts=(28,), srcs=(23,), kind="mem", wb="4"),
                it(f"LDS R29, [R23+{base_off + 0x1400:#x}]", dsts=(29,), srcs=(23,), kind="mem", wb="5"),
                it("FADD R24, R24, R25", dsts=(24,), srcs=(24, 25), kind="fadd", wait="01"),
                it(f"LDS R30, [R23+{base_off + 0x1800:#x}]", dsts=(30,), srcs=(23,), kind="mem", wb="0"),
                it(f"LDS R31, [R23+{base_off + 0x1c00:#x}]", dsts=(31,), srcs=(23,), kind="mem", wb="1"),
                it("FADD R26, R26, R27", dsts=(26,), srcs=(26, 27), kind="fadd", wait="23"),
                it("FADD R28, R28, R29", dsts=(28,), srcs=(28, 29), kind="fadd", wait="45"),
                it("FADD R24, R24, R26", dsts=(24,), srcs=(24, 26), kind="fadd"),
                it("FADD R30, R30, R31", dsts=(30,), srcs=(30, 31), kind="fadd", wait="01"),
                it("FADD R28, R28, R30", dsts=(28,), srcs=(28, 30), kind="fadd"),
                it(f"FADD R{dst_reg}, R24, R28", dsts=(dst_reg,), srcs=(24, 28), kind="fadd"),
            ]

        epi_red += emit_batch8_m8(0, 22)
        if wk == 16:
            epi_red += emit_batch8_m8(8 * 0x400, 32)
            epi_red.append(it("FADD R22, R22, R32", dsts=(22,), srcs=(22, 32), kind="fadd"))
        epi_red += [
            it("F2F.F16.F32 R22, R22", dsts=(22,), srcs=(22,), kind="f2f", wb="4"),
            it("STG.E.U16 desc[UR4][R16.64], R22", srcs=(16, 17, 22), kind="stg", wait="4", rb="3"),
            it("MOV R0, RZ", dsts=(0,), kind="mov", wait="3", minst=2),
        ]

    epi_red += [it("EXIT", kind="mem", minst=5), it("BRA 0x0", kind="mem", minst=5)]
    sb.emit(epi_red)
    sb.E(".endentry")

    n_insns = _validate_sass_regcap(sb.lines, 59)
    meta = {
        "entry": entry, "mode": "moe-m8", "dir": direction, "bits": bits, "m": 8,
        "k": kdim, "n": ndim, "wk": wk, "block_threads": wk * 32, "chunk": chunk, "groups": groups,
        "l2_policy": l2_policy, "regcount": 64, "smem": smem, "smem_bytes": smem, "insns": n_insns,
        "cyc_per_tile": round(loop_cy / nt, 1),
    }
    return "\n".join(sb.lines) + "\n", meta


# ============================================================================
# GENERATOR 3: Routed MoE Prefill x4c Warp-Specialized (`M=64, K in {3, 4}`)
# ============================================================================
def generate_moe_x4c(
    direction: str,
    bits: int,
    kdim: int,
    ndim: int,
    l2_policy: str = "evict_first",
    entry: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Delegates to proven x4c-ws8-v3 geometry and injects Cycle-0 `evict_normal` vs
    Cycle-1/Prelude/Coda `L2::evict_first` (`UR6:UR7=0x12f00000`) weight policy."""
    assert direction in ("up", "dn")
    assert bits in (3, 4)
    assert l2_policy in ("evict_first", "evict_normal")
    pol_tag = "l2ef" if l2_policy == "evict_first" else "l2norm"
    d_ch = "u" if direction == "up" else "d"
    if entry is None:
        entry = f"glm54_moe_x4c_{d_ch}k{bits}_k{kdim}_n{ndim}_{pol_tag}"

    ref_gen = _REPO_ROOT / "kernels" / "gen" / "gen_exl3_wave_x4c_ws8_v3.py"
    assert ref_gen.exists(), f"Missing reference generator {ref_gen}"
    import tempfile
    with tempfile.TemporaryDirectory(prefix="glm54_x4c_") as td:
        tmp_sass = Path(td) / f"{entry}.sass"
        env = os.environ.copy()
        env.update({
            "X4C_BITS": str(bits),
            "X4C_DIR": direction,
            "X4C_KDIM": str(kdim),
            "X4C_NDIM": str(ndim),
            "X4C_ENTRY": entry,
            "X4C_KS": "2",
            "X4C_VEC_EPI": "1",
            "X4C_SYM_ALOAD": "1",
            "X4C_STG_EF": "0",  # RD8 S120-007: NEVER emit STG.E.EF!
        })
        subprocess.run([sys.executable, str(ref_gen), str(tmp_sass)], env=env, check=True, capture_output=True)
        txt = tmp_sass.read_text(encoding="utf-8")

    if l2_policy == "evict_first":
        # Synthesize UR6:UR7 = 0x12f00000 right after LDCU.64 UR4 and route streaming weight LDG.E to desc[UR6]
        lines = txt.splitlines(keepends=True)
        out: list[str] = []
        injected = False
        w_cnt = 0
        for ln in lines:
            if not injected and "LDCU.64 UR4, c[0x0][0x358]" in ln:
                out.append(ln)
                out.append("    [B------:R-:W-:-:S01] UMOV UR6, URZ ;  // L2::evict_first lo\n")
                out.append("    [B------:R-:W-:-:S06] UMOV UR7, 0x12f00000 ;  // L2::evict_first hi\n")
                injected = True
                continue
            if re.search(r"LDG\.E R\d+, desc\[UR4\]\[R12\.64\+0x", ln):
                out.append(ln.replace("desc[UR4]", "desc[UR6]", 1))
                w_cnt += 1
                continue
            out.append(ln)
        assert injected and w_cnt > 0, f"x4c L2EF injection failed: injected={injected} w_cnt={w_cnt}"
        txt = "".join(out)

    m_smem = re.search(r"\.shared\s+\.align\s+\d+\s+smem\[(\d+)\]", txt)
    smem_bytes = int(m_smem.group(1)) if m_smem else 24576
    n_insns = len([l for l in txt.splitlines() if l.strip() and not l.strip().startswith(("//", "."))])
    meta = {
        "entry": entry, "mode": "moe-x4c", "dir": direction, "bits": bits, "m": 64,
        "k": kdim, "n": ndim, "block_threads": 512, "l2_policy": l2_policy,
        "regcount": 64, "smem": smem_bytes, "smem_bytes": smem_bytes, "insns": n_insns,
    }
    return txt, meta


# ============================================================================
# GLM-5.4 Full Production Preset Matrix
# ============================================================================
GLM54_PRESETS: list[dict[str, Any]] = [
    # 1. TP8 routed MoE decode M=8 (K in {3, 4, 5}, L2::evict_first)
    {"mode": "moe-m8", "dir": "up", "bits": 3, "k": 6144, "n": 256,  "l2_policy": "evict_first"},
    {"mode": "moe-m8", "dir": "dn", "bits": 3, "k": 256,  "n": 6144, "l2_policy": "evict_first"},
    {"mode": "moe-m8", "dir": "up", "bits": 4, "k": 6144, "n": 256,  "l2_policy": "evict_first"},
    {"mode": "moe-m8", "dir": "dn", "bits": 4, "k": 256,  "n": 6144, "l2_policy": "evict_first"},
    {"mode": "moe-m8", "dir": "up", "bits": 5, "k": 6144, "n": 256,  "l2_policy": "evict_first"},
    {"mode": "moe-m8", "dir": "dn", "bits": 5, "k": 256,  "n": 6144, "l2_policy": "evict_first"},
    # 2. TP4 routed MoE decode M=8 (K in {3, 4, 5}, L2::evict_first AND Cycle-0 evict_normal!)
    {"mode": "moe-m8", "dir": "up", "bits": 3, "k": 6144, "n": 512,  "l2_policy": "evict_first"},
    {"mode": "moe-m8", "dir": "dn", "bits": 3, "k": 512,  "n": 6144, "l2_policy": "evict_first"},
    {"mode": "moe-m8", "dir": "up", "bits": 4, "k": 6144, "n": 512,  "l2_policy": "evict_first"},
    {"mode": "moe-m8", "dir": "dn", "bits": 4, "k": 512,  "n": 6144, "l2_policy": "evict_first"},
    {"mode": "moe-m8", "dir": "up", "bits": 4, "k": 6144, "n": 512,  "l2_policy": "evict_normal"},
    {"mode": "moe-m8", "dir": "dn", "bits": 4, "k": 512,  "n": 6144, "l2_policy": "evict_normal"},
    {"mode": "moe-m8", "dir": "up", "bits": 5, "k": 6144, "n": 512,  "l2_policy": "evict_first"},
    {"mode": "moe-m8", "dir": "dn", "bits": 5, "k": 512,  "n": 6144, "l2_policy": "evict_first"},
    # 3. TP4 & TP8 routed MoE prefill x4c M=64 (K in {3, 4})
    {"mode": "moe-x4c", "dir": "up", "bits": 3, "k": 6144, "n": 512,  "l2_policy": "evict_first"},
    {"mode": "moe-x4c", "dir": "dn", "bits": 3, "k": 512,  "n": 6144, "l2_policy": "evict_first"},
    {"mode": "moe-x4c", "dir": "up", "bits": 3, "k": 6144, "n": 256,  "l2_policy": "evict_first"},
    {"mode": "moe-x4c", "dir": "dn", "bits": 3, "k": 256,  "n": 6144, "l2_policy": "evict_first"},
    {"mode": "moe-x4c", "dir": "up", "bits": 4, "k": 6144, "n": 512,  "l2_policy": "evict_first"},
    {"mode": "moe-x4c", "dir": "dn", "bits": 4, "k": 512,  "n": 6144, "l2_policy": "evict_first"},
    {"mode": "moe-x4c", "dir": "up", "bits": 4, "k": 6144, "n": 256,  "l2_policy": "evict_first"},
    {"mode": "moe-x4c", "dir": "dn", "bits": 4, "k": 256,  "n": 6144, "l2_policy": "evict_first"},
    # 4. DenseCtaDesc Split-K K=6/7 for `lm_head` (6144 -> 154,880) & fused `q_a+kv_a+wk` (6144 -> 2,752)
    {"mode": "dense-splitk", "bits": 6, "m": 8,  "k": 6144, "sk": 4, "wk": 8,  "l2_policy": "evict_first", "tag": "lm_head_and_qkv"},
    {"mode": "dense-splitk", "bits": 6, "m": 16, "k": 6144, "sk": 4, "wk": 8,  "l2_policy": "evict_first", "tag": "lm_head_and_qkv"},
    {"mode": "dense-splitk", "bits": 7, "m": 8,  "k": 6144, "sk": 8, "wk": 8,  "l2_policy": "evict_first", "tag": "qkv_wk_2752"},
    {"mode": "dense-splitk", "bits": 7, "m": 16, "k": 6144, "sk": 8, "wk": 8,  "l2_policy": "evict_first", "tag": "qkv_wk_2752"},
    {"mode": "dense-splitk", "bits": 7, "m": 8,  "k": 6144, "sk": 2, "wk": 16, "l2_policy": "evict_first", "tag": "lm_head_154880"},
    {"mode": "dense-splitk", "bits": 7, "m": 16, "k": 6144, "sk": 2, "wk": 16, "l2_policy": "evict_first", "tag": "lm_head_154880"},
]


def _find_cubit() -> tuple[Path, Path, Path]:
    sibling_cubit = _REPO_ROOT.parent / "cubit"
    cubit_candidates = [
        os.environ.get("CUBIT_BIN", "").strip(),
        str(sibling_cubit / "target" / "release" / "cubit"),
        str(_REPO_ROOT / "cubit" / "target" / "release" / "cubit"),
        shutil.which("cubit") or "",
    ]
    cubit_bin = next((Path(p) for p in cubit_candidates if p and Path(p).is_file()), None)
    assert cubit_bin is not None, f"cubit binary not found in {cubit_candidates} (set CUBIT_BIN)"

    cwd_candidates: list[Path] = []
    if os.environ.get("CUBIT_CWD", "").strip():
        cwd_candidates.append(Path(os.environ["CUBIT_CWD"].strip()))
    for anc in cubit_bin.resolve().parents:
        if (anc / "tables" / "sm120.json.gz").exists() or (anc / "tables" / "sm120.json").exists():
            cwd_candidates.append(anc)
            break
    cwd_candidates.extend([sibling_cubit, _REPO_ROOT / "cubit"])
    cubit_cwd = next(
        (d for d in cwd_candidates if (d / "tables" / "sm120.json.gz").exists() or (d / "tables" / "sm120.json").exists()),
        None,
    )
    assert cubit_cwd is not None, (
        f"SM120 cubit tables not found under {[str(d / 'tables') for d in cwd_candidates]} (set CUBIT_CWD)"
    )

    stub_env = os.environ.get("EXL3_MERC_STUB", "").strip()
    stub = Path(stub_env) if stub_env else (_REPO_ROOT / "kernels" / "sass" / "qmma_e4m3.merc.stub")
    assert stub.is_file(), f"Mercury stub not found: {stub}"
    return cubit_bin, cubit_cwd, stub


def assemble_with_cubit(
    sass_path: Path, cubin_path: Path, entry: str, *, strict_recycle: bool = True
) -> str:
    cubit_bin, cubit_cwd, stub = _find_cubit()
    env = os.environ.copy()
    env["CUBIT_VERIFY"] = "1"
    env["CUBIT_VERIFY_FLOW"] = "1"
    r = subprocess.run(
        [str(cubit_bin), "asm", str(sass_path.resolve()), "-o", str(cubin_path.resolve()),
         "--kernel", entry, "--mercury-stub", str(stub.resolve())],
        env=env, cwd=str(cubit_cwd), capture_output=True, text=True,
    )
    txt = r.stdout + r.stderr
    if strict_recycle:
        ok_v = "CUBIT_VERIFY: 0 unprotected RAW, 0 broken WAR, 0 recycle-stale" in txt
        ok_f = "CUBIT_VERIFY_FLOW: 0 unprotected RAW, 0 broken WAR, 0 recycle-stale" in txt
    else:
        # Warp-specialized x4c batches 2 LDG.E per bank barrier (SM120 HW scoreboard depth=54)
        # and reuses register numbers across mutually exclusive @P0 / @!P0 roles.
        ok_v = "CUBIT_VERIFY: 0 unprotected RAW, 0 broken WAR," in txt
        ok_f = "(0 failed)" in txt
    if r.returncode != 0 or not (ok_v and ok_f):
        raise RuntimeError(
            f"cubit asm failed for {entry} (rc={r.returncode}, ok_v={ok_v}, ok_f={ok_f}):\n{txt[:1200]}"
        )
    return txt.strip()


def _generate_from_spec(spec: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    mode = spec["mode"]
    if mode == "dense-splitk":
        return generate_dense_splitk(
            bits=spec["bits"], m=spec["m"], kdim=spec["k"], sk=spec["sk"], wk=spec["wk"],
            l2_policy=spec.get("l2_policy", "evict_first"),
            out_fp32=spec.get("out_fp32", 1),
            pdl=spec.get("pdl", 0),
            ring_depth=spec.get("ring", 2),
            entry=spec.get("entry"),
        )
    if mode == "moe-m8":
        return generate_moe_m8(
            direction=spec["dir"], bits=spec["bits"], kdim=spec["k"], ndim=spec["n"],
            wk=spec.get("wk"), l2_policy=spec.get("l2_policy", "evict_first"),
            entry=spec.get("entry"),
        )
    if mode == "moe-x4c":
        return generate_moe_x4c(
            direction=spec["dir"], bits=spec["bits"], kdim=spec["k"], ndim=spec["n"],
            l2_policy=spec.get("l2_policy", "evict_first"),
            entry=spec.get("entry"),
        )
    raise ValueError(f"Unknown mode: {mode}")


def main() -> int:
    ap = argparse.ArgumentParser(description="GLM-5.4 SM120 EXL3 Cubit SASS Generator")
    ap.add_argument("--preset", choices=("all", "none"), default="none")
    ap.add_argument("--mode", choices=("moe-m8", "moe-x4c", "dense-splitk"), default="dense-splitk")
    ap.add_argument("--dir", choices=("up", "dn"), default="up")
    ap.add_argument("--bits", type=int, default=7)
    ap.add_argument("--m", type=int, default=8)
    ap.add_argument("--k", type=int, default=6144)
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--sk", type=int, default=4)
    ap.add_argument("--wk", type=int, default=None)
    ap.add_argument("--l2-policy", choices=("evict_first", "evict_normal"), default="evict_first")
    ap.add_argument("--out-fp32", type=int, choices=(0, 1), default=1)
    ap.add_argument("--pdl", type=int, choices=(0, 1, 2), default=0)
    ap.add_argument("--entry", type=str, default=None)
    ap.add_argument("--assemble", action="store_true", help="Assemble & CUBIT_VERIFY .cubin files")
    ap.add_argument("--out-dir", type=Path, default=Path("build/exl3_sass"))
    ap.add_argument("-o", "--output", type=Path, default=None)
    args = ap.parse_args()

    if args.preset == "all":
        args.out_dir.mkdir(parents=True, exist_ok=True)
        sums: list[str] = []
        manifest_entries: list[dict[str, Any]] = []
        for spec in GLM54_PRESETS:
            sass_txt, meta = _generate_from_spec(spec)
            entry = meta["entry"]
            sass_p = args.out_dir / f"{entry}.sass"
            sass_p.write_text(sass_txt, encoding="utf-8")
            cubin_name = f"{entry}.cubin"
            status = (
                f"SASS ({meta['insns']} insns, {meta['block_threads']}t, "
                f"smem={meta['smem_bytes']}B, rc={meta['regcount']}, {meta['l2_policy']})"
            )
            sha256_hex: str | None = None
            if args.assemble:
                cubin_p = args.out_dir / cubin_name
                assemble_with_cubit(sass_p, cubin_p, entry, strict_recycle=(spec["mode"] != "moe-x4c"))
                sha256_hex = hashlib.sha256(cubin_p.read_bytes()).hexdigest()
                sums.append(f"{sha256_hex}  {cubin_p.name}")
                status += f" -> CUBIN VERIFIED ({cubin_p.stat().st_size} B, sha256={sha256_hex[:12]})"
            record: dict[str, Any] = {
                "cubin": cubin_name,
                "entry": entry,
                "block_threads": meta["block_threads"],
                "smem_bytes": meta["smem_bytes"],
                "k": meta["k"],
                "n": meta["n"],
                "bits": meta["bits"],
                "mode": meta["mode"],
                "l2_policy": meta["l2_policy"],
                "m": meta["m"],
                "regcount": meta["regcount"],
                "insns": meta["insns"],
            }
            if "dir" in meta:
                record["dir"] = meta["dir"]
            if "wk" in meta:
                record["wk"] = meta["wk"]
            if "sk" in meta:
                record["sk"] = meta["sk"]
            if "chunk" in meta:
                record["chunk"] = meta["chunk"]
            if "tag" in spec:
                record["tag"] = spec["tag"]
            if sha256_hex is not None:
                record["sha256"] = sha256_hex
            manifest_entries.append(record)
            print(f"[OK] {entry:52s} {status}")
        manifest_obj = {
            "schema_version": 1,
            "arch": "sm_120a",
            "canons": manifest_entries,
        }
        (args.out_dir / "manifest.json").write_text(
            json.dumps(manifest_obj, indent=2) + "\n", encoding="utf-8"
        )
        if args.assemble:
            (args.out_dir / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
            print(f"\nALL {len(GLM54_PRESETS)} GLM-5.4 EXL3 SASS CANONS CUBIT_VERIFY + FLOW CERTIFIED -> {args.out_dir}")
        return 0

    spec: dict[str, Any] = {
        "mode": args.mode, "dir": args.dir, "bits": args.bits, "m": args.m,
        "k": args.k, "n": args.n, "sk": args.sk,
        "wk": args.wk if args.wk is not None else (8 if args.mode == "dense-splitk" else None),
        "l2_policy": args.l2_policy, "out_fp32": args.out_fp32, "pdl": args.pdl, "entry": args.entry,
    }
    sass_txt, meta = _generate_from_spec(spec)
    out_p = args.output or (args.out_dir / f"{meta['entry']}.sass")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(sass_txt, encoding="utf-8")
    print(f"[OK] wrote {out_p} ({meta})")
    if args.assemble:
        cubin_p = out_p.with_suffix(".cubin")
        assemble_with_cubit(out_p, cubin_p, meta["entry"], strict_recycle=(args.mode != "moe-x4c"))
        print(f"[OK] CUBIT_VERIFY + FLOW CERTIFIED -> {cubin_p} ({cubin_p.stat().st_size} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
