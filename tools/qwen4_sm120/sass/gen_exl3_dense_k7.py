#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate CUBIT_VERIFY=1 + CUBIT_VERIFY_FLOW=1 SM120 direct SASS L2::evict_first EXL3 MUL1
K=7 dense HMMA.16816 canons (M=8 and M=16, K=2048 / K=4096) for Qwen4-35B-A3B 5.75-d7.

Architecture:
  - 32-byte per-CTA descriptor (`DenseCtaDesc`) passed via `d_desc[ctaid]`:
      +0x00: uint64_t tr_group_ptr  (shard.trellis + local_group * 112 * 4)
      +0x08: uint64_t a_ptr         (a_had[shard], [M, K] fp16 or interleaved m16)
      +0x10: uint64_t c_group_ptr   (c_out + global_group * 32 * 2)
      +0x18: uint32_t slice_gb      ((shard.out_features / 16) * 56 * 4)
      +0x1c: uint32_t out_stride    (total_out * 2)
  - Allows ONE universal cubin per (M, K) to fuse ANY multi-shard dense Linear
    (e.g. GDN in_proj_qkvz = 384 CTAs, QSA qkv+idx = 308 CTAs, out_proj = 64 CTAs)
    in ONE launch with ZERO split-K atomics, .regcount 64, and UR6:UR7=0x12f00000
    (SM120 L2::evict_first) on streaming LDGSTS.E.BYPASS.128 weight loads (28/32 lanes = 448 B).
  - Exact 3-LDS + 4-SHF.R.U64 bit-extraction matching exl3_gemv_fp32.cu for all 32 lanes.
"""
from __future__ import annotations

import os
import re
import sys

BITS = 7
M = int(os.environ.get("K7_M", "8"))
assert M in (8, 16)
KDIM = int(os.environ.get("K7_KDIM", "2048"))
WK = int(os.environ.get("K7_WK", "8"))
assert WK in (8, 16)
THREADS = WK * 32
WNT = 2
COLS = WNT * 16                 # 32 output cols per CTA
KSLICES = KDIM // 16
CHUNK = KSLICES // WK           # k-slices per warp: 16 (K=2048,WK=8) or 16 (K=4096,WK=16)
assert KSLICES % WK == 0 and CHUNK >= 3
TWORDS = 8 * BITS               # 56 uint32/tile
SLICE_B = WNT * TWORDS * 4      # 448 B per warp per k-slice
SLOT_B = 512                    # ring slot = one LDGSTS.E.BYPASS.128 (32 lanes x 16 B)
NDATA = SLICE_B // 16           # 28 lanes out of 32 carry slice data (87.5% coalesced!)
DUPW = (32 - NDATA) * 4         # 16 words step-back for lanes 28..31 (in-bounds dups)
RING_DEPTH = 2
WSTRIDE = RING_DEPTH * SLOT_B   # 1024 B per warp
M_RED = 8
A_OFF = WK * M_RED * COLS * 4   # 8192 (WK=8) or 16384 (WK=16)
APAD_W = 2 * 32 * 16            # 1024 B ping-pong per warp
RING_OFF = A_OFF + WK * APAD_W
SMEM = RING_OFF + WK * WSTRIDE  # 24576 (WK=8 -> 4 CTA/SM) or 49152 (WK=16 -> 2 CTA/SM)
NT = CHUNK * WNT
MUL1 = 0x83DCD12D
U64LAT = int(os.environ.get("K7_U64LAT", "6"))
HS = os.environ.get("K7_HMMA_STALL", "04")
assert len(HS) == 2 and HS.isdigit()
HSI = int(HS, 10)
ENTRY = os.environ.get("K7_ENTRY", f"exl3_dense_k7_m{M}_k{KDIM}")
HOIST_UR = os.environ.get("K7_HOIST_UR", "0") == "1"

_PIECE_STEP = 64 if M == 16 else 32
assert (CHUNK - 1) * _PIECE_STEP + (32 if M == 16 else 16) <= 2047, "LDGSTS gimm12"

# Register map (strictly R0..R59; R60+ never written; .regcount 64)
LDSA_B, WB_, WA_ = 1, 2, 3
SH_REG, SH10_REG = 4, 19        # sh in {0,8,16,24}, sh+10 in {10,18,26,34}
KINV, KBIAS = 5, 44
ONES, BIAS = 6, 7
F1, F2, F3 = 8, 9, 43
MID_R = 42                      # extra scratch for mid = (a:b)>>sh (dead outside funnels)
GDST, LDSB_B = 10, 11
GB, GB1, GB2 = 12, 46, 48       # ring bases, slice mod 3 (64-bit pairs)
ADV = 45
ABASE = 14
W0_, W1_, W2_, W3_ = 15, 16, 17, 18
WC_, LDSC_B = 20, 21
HD1, HD2 = 24, 26
AFRAG = 32                      # 32..35
ACC0 = 36                       # 36..51 (16 regs: 2 tiles x 2 n-halves x 4)
# Wait: check ACC0 collision with 42..51!!
# In gen_exl3_wave_k56g.py, ACC0 = 28..43? Let's place registers with ZERO overlap!
# Let's assign clean disjoint slots across R0..R59:
#   R0      : scratch / zero
#   R1      : LDSA_B
#   R2      : WB_
#   R3      : WA_
#   R4      : SH_REG
#   R5      : KINV
#   R6      : ONES
#   R7      : BIAS
#   R8      : F1
#   R9      : F2
#   R10     : GDST
#   R11     : LDSB_B
#   R12:13  : GB (mod3=0)
#   R14     : ABASE
#   R15..18 : W0..W3
#   R19     : SH10_REG
#   R20     : WC_
#   R21     : LDSC_B
#   R22     : F3
#   R23     : MID_R
#   R24:25  : HD1
#   R26:27  : HD2
#   R28..43 : ACC (16 regs: t0n0=28..31, t0n1=32..35, t1n0=36..39, t1n1=40..43)
#   R44     : KBIAS
#   R45     : ADV (3 * slice_gb)
#   R46:47  : GB1 (mod3=1)
#   R48:49  : GB2 (mod3=2)
#   R50:51  : PBASE (A piece global base)
#   R52..55 : AFRAG (4 regs, aligned to 4 for LDS.128!)
#   R56..59 : FREE! (zero overlap with R60+!)
F3 = 22
MID_R = 23
ACC0 = 28
AFRAG = 52
PBASE = 50
_NACC = 16


def ch(t, f):
    return ACC0 + (t * 2 + f) * 4


# ---------------- emitter + dependency-driven stall solver ----------------
L: list[str] = []


def E(s=""):
    L.append(s)


def I(txt, wait="", rb="-", wb="-", y=False, st=1, cmt=""):
    w = "".join(str(i) if str(i) in wait else "-" for i in range(6))
    s = f"    [B{w}:R{rb}:W{wb}:{'Y' if y else '-'}:S{st:02d}] {txt} ;"
    if cmt:
        s += f"  // {cmt}"
    L.append(s)


_cyc = [0]
_wcyc: dict[int, tuple[int, str]] = {}
_LAT_ALU  = {"int": 6, "int8": U64LAT, "hadd": 6, "hmma": 16, "mem": 0}
_LAT_HMMA = {"int": 6, "int8": U64LAT, "hadd": 8, "hmma": 6,  "mem": 0}


def _need(srcs, ckind, wcyc):
    tbl = _LAT_HMMA if ckind == "hmma" else _LAT_ALU
    m = 0
    for r in srcs:
        if r in wcyc:
            wc, pk = wcyc[r]
            m = max(m, wc + tbl.get(pk, 6))
    return m


def _pre(items):
    items = [list(x) for x in items]
    for _ in range(100):
        wcyc = dict(_wcyc)
        cyc = _cyc[0]
        moved = False
        for k, (txt, dsts, srcs, kind, wait, rb, wb, st, cmt) in enumerate(items):
            need = _need(srcs, kind, wcyc)
            if need > cyc:
                assert k > 0, f"unsatisfiable dep on item 0: {txt} (need {need} > {cyc})"
                items[k - 1][7] += need - cyc
                moved = True
                break
            for r in dsts:
                wcyc[r] = (cyc, kind)
            cyc += st
        if not moved:
            return [tuple(x) for x in items]
    raise AssertionError("auto-stalls did not converge")


def emit(items):
    for txt, dsts, srcs, kind, wait, rb, wb, st, cmt in _pre(items):
        need = _need(srcs, kind, _wcyc)
        assert need <= _cyc[0], f"scoreboard: {txt} @ {_cyc[0]} < {need}"
        for r in dsts:
            _wcyc[r] = (_cyc[0], kind)
        I(txt, wait=wait, rb=rb, wb=wb, st=st, cmt=cmt)
        _cyc[0] += st


def it(txt, dsts=(), srcs=(), kind="int", wait="", rb="-", wb="-", minst=1, cmt=""):
    return (txt, tuple(dsts), tuple(srcs), kind, wait, rb, wb, minst, cmt)


def slot_of(i): return i % RING_DEPTH
def ring_bar(i): return 2 + slot_of(i)
def base_pair(i): return (GB, GB1, GB2)[i % 3]


def ldgsts_slice_items(i, cmt="", advance=False):
    b = base_pair(i)
    o = []
    if advance:
        o.append(it(f"IMAD.WIDE.U32 R{b}, R{ADV}, 0x1, R{b}",
                    dsts=(b, b + 1), srcs=(b, b + 1, ADV),
                    cmt=f"advance base mod3={i % 3} by 3 slices"))
    # Direct SM120 L2::evict_first policy on UR6:UR7=0x12f00000!
    o.append(it(f"LDGSTS.E.BYPASS.128 [R{GDST}+{slot_of(i) * SLOT_B:#x}], desc[UR6][R{b}.64]",
                srcs=(b, b + 1), kind="mem", wb=str(ring_bar(i)), minst=1,
                cmt=f"stage slice {i} -> slot {slot_of(i)} (L2EF UR6, W{ring_bar(i)}){cmt}"))
    return o


def aldg_items(i):
    return [it(f"LDS.128 R{AFRAG}, [R{ABASE}+{(i & 1) * 512:#x}]",
               kind="mem", wait="01", wb="0", minst=1,
               cmt=f"A-frag slice {i}: region {i & 1}")]


def apieces_items(i):
    reg = (i & 1) * 512
    if M == 16:
        return [
            it(f"LDGSTS.E.64 [R{ABASE}+{reg:#x}], desc[UR4][R{PBASE}.64+{i * 64:#x}]",
               srcs=(PBASE, PBASE + 1), kind="mem", wb="1", minst=1, cmt=f"piece0 slice {i}"),
            it(f"LDGSTS.E.64 [R{ABASE}+{reg + 8:#x}], desc[UR4][R{PBASE}.64+{i * 64 + 32:#x}]",
               srcs=(PBASE, PBASE + 1), kind="mem", wb="0", minst=1, cmt=f"piece1 slice {i}"),
        ]
    return [
        it(f"LDGSTS.E [R{ABASE}+{reg:#x}], desc[UR4][R{PBASE}.64+{i * 32:#x}]",
           srcs=(PBASE, PBASE + 1), kind="mem", wb="1", minst=1, cmt=f"a01 slice {i}"),
        it(f"LDGSTS.E [R{ABASE}+{reg + 8:#x}], desc[UR4][R{PBASE}.64+{i * 32 + 16:#x}]",
           srcs=(PBASE, PBASE + 1), kind="mem", wb="0", minst=1, cmt=f"a23 slice {i}"),
    ]


def lds_pair_items(j):
    i, t = divmod(j, WNT)
    off = slot_of(i) * SLOT_B + t * TWORDS * 4
    w = str(ring_bar(i)) if t == 0 else ""
    return [
        it(f"LDS R{WB_}, [R{LDSB_B}+{off:#x}]", kind="mem", wait=w, wb="4", minst=1, cmt=f"b j={j}"),
        it(f"LDS R{WA_}, [R{LDSA_B}+{off:#x}]", kind="mem", wb="5", minst=1, cmt=f"a j={j}"),
    ]


def lds_extra_items(j):
    i, t = divmod(j, WNT)
    off = slot_of(i) * SLOT_B + t * TWORDS * 4
    return [it(f"LDS R{WC_}, [R{LDSC_B}+{off:#x}]", kind="mem", wait="4", wb="4", minst=1, cmt=f"c j={j}")]


def funnel_items(j):
    # Exact K=7 4-funnel decode (0 branches, 0 predicates, bit-exact across all 32 lanes!):
    #   f3  = (b:c) >> sh        -> w7 (+0), w6 (+7), w5 (+14)
    #   mid = (a:b) >> sh
    #   f2  = (mid:f3) >> 21     -> w4 (+0), w3 (+7), w2 (+14)
    #   f1  = (a:b) >> (sh + 10) -> w1 (+0), w0 (+7)
    return [
        it(f"SHF.R.U64 R{F3}, R{WC_}, R{SH_REG}, R{WB_}", dsts=(F3,),
           srcs=(WC_, WB_, SH_REG), kind="int8", wait="45", cmt="f3 = (b:c)>>sh -> w7,w6,w5"),
        it(f"SHF.R.U64 R{MID_R}, R{WB_}, R{SH_REG}, R{WA_}", dsts=(MID_R,),
           srcs=(WB_, WA_, SH_REG), kind="int8", cmt="mid = (a:b)>>sh"),
        it(f"SHF.R.U64 R{F1}, R{WB_}, R{SH10_REG}, R{WA_}", dsts=(F1,),
           srcs=(WB_, WA_, SH10_REG), kind="int8", cmt="f1 = (a:b)>>(sh+10) -> w1,w0"),
        it(f"SHF.R.U64 R{F2}, R{F3}, 0x15, R{MID_R}", dsts=(F2,),
           srcs=(F3, MID_R), kind="int8", cmt="f2 = (mid:f3)>>21 -> w4,w3,w2"),
    ]


def ext_wave_items(wave):
    # wave 0 -> (W0..W3) = w7, w6, w5, w4; wave 1 -> w3, w2, w1, w0
    plan = (
        ((F3, 0, "w7"), (F3, 7, "w6"), (F3, 14, "w5"), (F2, 0, "w4")),
        ((F2, 7, "w3"), (F2, 14, "w2"), (F1, 0, "w1"), (F1, 7, "w0")),
    )[wave]
    regs = (W0_, W1_, W2_, W3_)
    o = []
    for r, (f, sh, nm) in zip(regs, plan):
        if sh:
            o.append(it(f"SHF.R.U32.HI R{r}, RZ, {sh:#x}, R{f}", dsts=(r,), srcs=(f,)))
    for r, (f, sh, nm) in zip(regs, plan):
        src = r if sh else f
        o.append(it(f"SGXT.U32 R{r}, R{src}, 0x10", dsts=(r,), srcs=(src,), cmt=nm))
    return o


def dec_wave_items(wave):
    regs = (W0_, W1_, W2_, W3_)
    o = [it(f"IMAD R{r}, R{r}, {MUL1:#x}, RZ", dsts=(r,), srcs=(r,)) for r in regs]
    o += [it(f"IDP.4A.U8.U8 R{r}, R{r}, R{ONES}, R{BIAS}", dsts=(r,), srcs=(r, ONES, BIAS)) for r in regs]
    return o


def pair_wave_items(wave):
    quads = (
        ((W1_, W0_, HD2 + 1), (W3_, W2_, HD2)),
        ((W1_, W0_, HD1 + 1), (W3_, W2_, HD1)),
    )[wave]
    o = [it(f"PRMT R{hd}, R{ev}, 0x5410, R{od}", dsts=(hd,), srcs=(ev, od)) for ev, od, hd in quads]
    o += [it(f"HFMA2 R{hd}, R{hd}, R{KINV}, R{KBIAS}", dsts=(hd,), srcs=(hd, KINV, KBIAS), kind="hadd")
          for _, _, hd in quads]
    return o


def stage_c_items(j):
    t = j % WNT
    fw = "0" if t == 0 else ""
    return [
        it(f"HMMA.16816.F32 R{ch(t, 1)}, R{AFRAG}, R{HD2}, R{ch(t, 1)}",
           dsts=tuple(range(ch(t, 1), ch(t, 1) + 4)),
           srcs=(HD2, HD2 + 1) + tuple(range(ch(t, 1), ch(t, 1) + 4)),
           kind="hmma", wait=fw, minst=HSI, cmt=f"HMMA n8-15 t={t}"),
        it(f"HMMA.16816.F32 R{ch(t, 0)}, R{AFRAG}, R{HD1}, R{ch(t, 0)}",
           dsts=tuple(range(ch(t, 0), ch(t, 0) + 4)),
           srcs=(HD1, HD1 + 1) + tuple(range(ch(t, 0), ch(t, 0) + 4)),
           kind="hmma", minst=HSI, cmt=f"HMMA n0-7 t={t}"),
    ]


# ---------------- emit kernel ----------------
E(f"// {ENTRY} — SM120 direct SASS L2::evict_first EXL3 MUL1 K=7 dense canon")
E(f"// M={M}, K={KDIM}, WK={WK} ({THREADS}t), CHUNK={CHUNK}, smem={SMEM} B, .regcount 64")
E(f".entry {ENTRY}")
E("    .reg R0-R63")
E("    .regcount 64")
E("    .bar B0-B0")
E("    .param u64 d_desc")
E(f"    .shared .align 16 smem[{SMEM}]")
E()
E("    // ---- prologue: load UR4 (normal), UR6 (L2::evict_first), 32-byte DenseCtaDesc[ctaid] ----")
if HOIST_UR:
    I("S2R R7, SR_TID.X", wb=5, st=1, cmt="tid")
    I("S2UR UR10, SR_CTAID.X", wb=0, st=1, cmt="ctaid uniform")
    I("LDCU.64 UR4, c[0x0][0x358]", wb=1, st=1)
    I("LDCU.64 UR8, c[0x0][0x380]", wb=1, st=2, cmt="d_desc uniform (W1 S02 arm)")
    I("UMOV UR6, URZ", st=1, cmt="L2::evict_first lo")
    I("UMOV UR7, 0x12f00000", st=4, cmt="L2::evict_first hi")
    I("SHF.R.U32.HI R5, RZ, 0x5, R7", wait="5", st=1, cmt="warp")
    I("LOP3.LUT R9, R7, 0x1f, RZ, 0xc0, !PT", st=1, cmt="lane")
    I("UIMAD.WIDE.U32 UR12, UR10, 0x20, UR8", wait="01", st=6, cmt="UR12:13 = &d_desc[ctaid] (B01)")
    I("MOV.64 R12, UR12", st=6, cmt="R12:13 = &d_desc[ctaid]")
    I("LDG.E.128 R32, desc[UR4][R12.64+0x0]", wb=2, st=1, cmt="tr_group_ptr, a_ptr")
    I("LDG.E.128 R36, desc[UR4][R12.64+0x10]", wb=3, st=1, cmt="c_group_ptr, slice_gb, out_stride")
else:
    I("LDCU.64 UR4, c[0x0][0x358]", wb=4, st=1)
    I("UMOV UR6, URZ", st=1, cmt="L2::evict_first lo")
    I("UMOV UR7, 0x12f00000", st=6, cmt="L2::evict_first hi")
    I("S2R R7, SR_TID.X", wb=5, st=1, cmt="tid")
    I("S2R R0, SR_CTAID.X", wb=0, st=1, cmt="ctaid")
    I("LDC.64 R12, c[0x0][0x380]", wb=1, st=1, cmt="d_desc")
    I("SHF.R.U32.HI R5, RZ, 0x5, R7", wait="5", st=6, cmt="warp")
    I("LOP3.LUT R9, R7, 0x1f, RZ, 0xc0, !PT", st=6, cmt="lane")
    I("SHF.L.U32 R1, R0, 0x5, RZ", wait="0", st=6, cmt="ctaid * 32")
    I("IMAD.WIDE.U32 R12, R1, 0x1, R12", wait="1", st=6, cmt="R12:13 = &d_desc[ctaid]")
    # Load 32-byte descriptor into R32..R39 (completely disjoint from R20..R27 / LDSC_B=21!):
    #   R32:33 = tr_group_ptr, R34:35 = a_ptr, R36:37 = c_group_ptr, R38 = slice_gb, R39 = out_stride
    I("LDG.E.128 R32, desc[UR4][R12.64+0x0]", wait="4", wb=2, st=1, cmt="tr_group_ptr, a_ptr")
    I("LDG.E.128 R36, desc[UR4][R12.64+0x10]", wb=3, st=1, cmt="c_group_ptr, slice_gb, out_stride")

E("    // ---- per-lane K=7 constants: i0=(56*L+1783)>>5 mod 56; idx1=(idx0+1)%56; idx2=(idx1+1)%56 ----")
I("IMAD R10, R9, 0x38, RZ", st=6, cmt="56*lane")
I(f"ISETP.LT.AND P4, PT, R9, {NDATA:#x}, PT", st=6, cmt=f"P4: lane<{NDATA} (28)")
I("IADD3 R10, PT, PT, R10, 0x6f7, RZ", st=6, cmt="56*lane + 1783")
I("SHF.R.U32.HI R11, RZ, 0x5, R10", st=6, cmt="i0 = (56*L+1783)>>5 in [55..110]")
I("ISETP.GE.AND P3, PT, R11, 0x38, PT", st=6, cmt="i0 >= 56?")
I("IADD3 R1, PT, PT, R9, 0x1, RZ", st=6, cmt="lane+1")
I("LOP3.LUT R1, R1, 0x3, RZ, 0xc0, !PT", st=6, cmt="(lane+1)&3")
I(f"SHF.L.U32 R{SH_REG}, R1, 0x3, RZ", st=6, cmt="sh = ((lane+1)&3)<<3 in {0,8,16,24}")
I(f"IADD3 R{SH10_REG}, PT, PT, R{SH_REG}, 0xa, RZ", st=6, cmt="sh + 10 in {10,18,26,34}")
I("@P3 IADD3 R11, PT, PT, R11, -0x38, RZ", st=6, cmt="idx0 = i0 mod 56")
# idx1 = (idx0 == 55) ? 0 : idx0 + 1; idx2 = (idx1 == 55) ? 0 : idx1 + 1
# Only lane 0 has idx0 == 55 -> (55, 0, 1); all lanes 1..31 have idx0 in 0..53 -> (idx0, idx0+1, idx0+2)!
I("ISETP.EQ.AND P2, PT, R11, 0x37, PT", st=8, cmt="idx0 == 55? (lane 0 only; dist to @P2 = 20 >= 13)")
I("IADD3 R2, PT, PT, R11, 0x1, RZ", st=6, cmt="idx1 = idx0 + 1")
I(f"IADD3 R{LDSC_B}, PT, PT, R11, 0x2, RZ", st=6, cmt="idx2 = idx0 + 2")
I("@P2 MOV R2, RZ", st=6, cmt="lane 0: idx1 = 0")
I(f"@P2 MOV R{LDSC_B}, 0x1", st=6, cmt="lane 0: idx2 = 1")

E("    // ---- global weight slice bases (using runtime slice_gb in R38 and tr_group_ptr in R32:33) ----")
I(f"IMAD R0, R5, {CHUNK:#x}, RZ", st=6, cmt=f"warp*{CHUNK}")
I("IMAD R0, R0, R38, RZ", wait="3", st=6, cmt="warp*CHUNK*slice_gb bytes (B3: desc2)")
I("SHF.L.U32 R1, R9, 0x4, RZ", st=6, cmt="lane*16 bytes")
I(f"@!P4 IADD3 R1, PT, PT, R1, {-DUPW * 4:#x}, RZ", st=6, cmt="lanes 28..31 step back 64 B")
I("IADD3 R0, PT, PT, R0, R1, RZ", st=6, cmt="byte offset of slice 0")
I("IADD3 R1, PT, PT, R0, R38, RZ", st=6, cmt="byte offset of slice 1")
I("SHF.L.U32 R15, R38, 0x1, RZ", st=6, cmt="2 * slice_gb")
I("IADD3 R15, PT, PT, R0, R15, RZ", st=6, cmt="byte offset of slice 2")
I(f"IMAD.WIDE.U32 R{GB1}, R1, 0x1, R32", wait="2", st=6, cmt="R46:47 = slice 1 (B2: tr_group_ptr)")
I(f"IMAD.WIDE.U32 R{GB2}, R15, 0x1, R32", st=6, cmt="R48:49 = slice 2")
I(f"IMAD.WIDE.U32 R{GB}, R0, 0x1, R32", st=6, cmt="R12:13 = slice 0")
I(f"IMAD R{ADV}, R38, 0x3, RZ", st=6, cmt="R45 = 3 * slice_gb")

E("    // ---- smem ring bases ----")
I(f"IMAD R0, R5, {WSTRIDE:#x}, RZ", st=6)
I(f"IADD3 R0, PT, PT, R0, {RING_OFF:#x}, RZ", st=6)
I(f"SHF.L.U32 R{LDSA_B}, R11, 0x2, RZ", st=6)
I(f"IADD3 R{LDSA_B}, PT, PT, R{LDSA_B}, R0, RZ", st=6, cmt="R1 = LDS-a")
I(f"SHF.L.U32 R{LDSB_B}, R2, 0x2, RZ", st=6)
I(f"IADD3 R{LDSB_B}, PT, PT, R{LDSB_B}, R0, RZ", st=6, cmt="R11 = LDS-b")
I(f"SHF.L.U32 R{LDSC_B}, R{LDSC_B}, 0x2, RZ", st=6)
I(f"IADD3 R{LDSC_B}, PT, PT, R{LDSC_B}, R0, RZ", st=6, cmt="R21 = LDS-c")
I(f"SHF.L.U32 R{GDST}, R9, 0x4, RZ", st=6)
I(f"IADD3 R{GDST}, PT, PT, R{GDST}, R0, RZ", st=6, cmt="R10 = LDGSTS dst")

E("    // ---- global A address (a_ptr in R34:35, already waited B2) ----")
I("SHF.R.U32.HI R18, RZ, 0x2, R9", st=6, cmt="r = lane>>2")
I("LOP3.LUT R16, R9, 0x3, RZ, 0xc0, !PT", st=6, cmt="cq = lane&3")
if M == 8:
    I(f"IMAD R17, R18, {KDIM * 2:#x}, RZ", st=6, cmt=f"r*{KDIM * 2}")
    I(f"IMAD R17, R5, {CHUNK * 32:#x}, R17", st=6, cmt=f"+ warp*{CHUNK * 32}")
    I("IMAD R17, R16, 0x4, R17", st=6, cmt="+ cq*4")
else:
    I(f"IMAD R17, R18, {KDIM * 4:#x}, RZ", st=6, cmt=f"r*{KDIM * 4}")
    I(f"IMAD R17, R5, {CHUNK * 64:#x}, R17", st=6, cmt=f"+ warp*{CHUNK * 64}")
    I("IMAD R17, R16, 0x8, R17", st=6, cmt="+ cq*8")
I(f"IMAD.WIDE.U32 R{PBASE}, R17, 0x1, R34", st=6, cmt="R50:51 = A piece base")

E("    // ---- ring preload (L2::evict_first on UR6) ----")
_pre_slices = [ldgsts_slice_items(s, cmt=" PRELOAD") for s in range(RING_DEPTH)]
emit([x for sub in _pre_slices for x in sub])

E("    // ---- A frag ping-pong smem base ----")
if M == 8:
    for r in (52, 53, 54, 55):
        I(f"MOV R{r}, RZ", st=2, cmt="zero quad for prezero" if r == 52 else "")
I(f"IMAD R{ABASE}, R5, {APAD_W:#x}, RZ", st=6)
I(f"IMAD R{ABASE}, R18, 0x40, R{ABASE}", st=6)
I(f"IMAD R{ABASE}, R16, 0x10, R{ABASE}", st=6)
I(f"IADD3 R{ABASE}, PT, PT, R{ABASE}, {A_OFF:#x}, RZ", st=6, cmt="R14 = A frag base")
if M == 8:
    I(f"STS.128 [R{ABASE}+0x0], R52", rb=3, st=1)
    I(f"STS.128 [R{ABASE}+0x200], R52", rb=3, st=1)
    I("MOV R17, RZ", wait="3", st=2)
    I(f"LDS R52, [R{ABASE}+0x0]", wb=1, st=1)
    I(f"LDS R54, [R{ABASE}+0x200]", wait="1", wb=1, st=1)
    I("MOV R17, RZ", wait="1", st=2)
emit(apieces_items(0))

E("    // ---- MUL1 constants + zero accumulators ----")
I(f"MOV R{ONES}, 0x01010101", st=2)
I(f"MOV R{BIAS}, 0x6400", st=2)
I(f"MOV R{KINV}, 0x1eee1eee", st=2)
I(f"MOV R{KBIAS}, 0xc931c931", st=2)
if HOIST_UR:
    I("R2UR UR14, R36", st=1, cmt="cache c_group_ptr lo across body (hidden behind LDGSTS)")
    I("R2UR UR15, R37", st=1, cmt="cache c_group_ptr hi across body")
    I("R2UR UR16, R39", st=1, cmt="cache out_stride across body")
for r in range(ACC0, ACC0 + _NACC):
    I(f"MOV R{r}, RZ", st=1)
E()

_loop0 = _cyc[0]
emit(lds_pair_items(0) + lds_extra_items(0))
E()

for j in range(NT):
    i, t = divmod(j, WNT)
    if t == 0:
        E(f"    // ======== k-slice i={i} ========")
    ald = aldg_items(i) if t == 0 else []
    nxt = lds_pair_items(j + 1) if j + 1 < NT else []
    pre = (ldgsts_slice_items(i + RING_DEPTH, advance=(i + RING_DEPTH >= 3))
           if (t == WNT - 1 and i + RING_DEPTH < CHUNK) else [])
    apc = apieces_items(i + 1) if (t == 0 and i + 1 < CHUNK) else []
    nxt2 = lds_extra_items(j + 1) if j + 1 < NT else []
    emit(ald + funnel_items(j) + nxt + pre +
         ext_wave_items(0) + nxt2 + dec_wave_items(0) + pair_wave_items(0) +
         ext_wave_items(1) + dec_wave_items(1) + pair_wave_items(1) +
         stage_c_items(j) + apc)
    if t == WNT - 1:
        E()

E("    // ======== fold C-reg (fp32) -> sh_red ========")
I("S2R R20, SR_TID.X", wb=1, st=1)
I("SHF.R.U32.HI R21, RZ, 0x5, R20", wait="1", st=6)
I("LOP3.LUT R0, R20, 0x3, RZ, 0xc0, !PT", st=6)
I(f"IMAD R2, R21, {M_RED * COLS * 4:#x}, RZ", st=6)
I("LOP3.LUT R3, R20, 0x1f, RZ, 0xc0, !PT", st=6)
I("SHF.R.U32.HI R3, RZ, 0x2, R3", st=6)
I(f"IMAD R2, R3, {COLS * 4:#x}, R2", st=6)
I("SHF.L.U32 R3, R0, 0x3, RZ", st=6)
I("IADD3 R2, PT, PT, R2, R3, RZ", st=6)
for t in range(WNT):
    for f in range(2):
        I(f"STS.64 [R2+{(t * 16 + f * 8) * 4:#x}], R{ch(t, f)}", rb=3, st=4)
if M == 16:
    for t in range(WNT):
        for f in range(2):
            I(f"STS.64 [R2+{A_OFF + (t * 16 + f * 8) * 4:#x}], R{ch(t, f) + 2}", rb=3, st=4)
_NWR = (M_RED * COLS + 31) // 32
I(f"ISETP.GT.AND P3, PT, R21, {_NWR - 1:#x}, PT", st=6)
I("MOV R0, RZ", wait="3", st=2)
I("BAR.SYNC.DEFER_BLOCKING 0x0", y=True, st=6)
I("@P3 EXIT", st=5)
E()

E("    // ======== reduction + store via c_group_ptr & out_stride from d_desc[ctaid] ========")
I(f"ISETP.LT.AND P1, PT, R20, {M_RED * COLS:#x}, PT", st=8)
I("SHF.L.U32 R23, R20, 0x2, RZ", st=6)
I("MOV R22, RZ", st=6)
for w in range(WK):
    I(f"@P1 LDS R24, [R23+{w * M_RED * COLS * 4:#x}]", wb=0, st=2)
    I("@P1 FADD R22, R22, R24", wait="0", st=4)

if HOIST_UR:
    # Read cached c_group_ptr (UR14:15) & out_stride (UR16) — ZERO epilogue LDC/S2R/LDG.E.128!
    I("MOV.64 R16, UR14", st=1, cmt="R16:17 = cached c_group_ptr")
    I("MOV R19, UR16", st=1, cmt="R19 = cached out_stride")
    I("SHF.R.U32.HI R21, RZ, 0x5, R20", st=6, cmt="r = tid>>5")
    I("LOP3.LUT R25, R20, 0x1f, RZ, 0xc0, !PT", st=6, cmt="c = tid&31")
    I("SHF.L.U32 R25, R25, 0x1, RZ", st=6, cmt="c*2")
    I("IMAD R0, R21, R19, R25", st=6, cmt="r*out_stride + c*2")
else:
    # Reload c_group_ptr (R16:17) & out_stride (R19) from d_desc[ctaid]+0x10
    I("S2R R18, SR_CTAID.X", wb=5, st=1)
    I("LDC.64 R12, c[0x0][0x380]", wb=4, st=1)
    I("SHF.L.U32 R18, R18, 0x5, RZ", wait="5", st=6)
    I("IMAD.WIDE.U32 R12, R18, 0x1, R12", wait="4", st=6)
    I("LDG.E.128 R16, desc[UR4][R12.64+0x10]", wb=4, st=1, cmt="R16:17=c_group_ptr, R19=out_stride")
    I("SHF.R.U32.HI R21, RZ, 0x5, R20", st=6, cmt="r = tid>>5")
    I("LOP3.LUT R25, R20, 0x1f, RZ, 0xc0, !PT", st=6, cmt="c = tid&31")
    I("SHF.L.U32 R25, R25, 0x1, RZ", st=6, cmt="c*2")
    I("IMAD R0, R21, R19, R25", wait="4", st=6, cmt="r*out_stride + c*2 (B4: desc)")
I("IMAD.WIDE.U32 R16, R0, 0x1, R16", st=6, cmt="R16:17 = &C[r, group*32 + c]")
I("F2F.F16.F32 R22, R22", wb=4, st=6)
I("@P1 STG.E.U16 desc[UR4][R16.64], R22", wait="4", rb=3, st=1)
I("MOV R0, RZ", wait="3", st=2)
if M == 16:
    I("MOV R22, RZ", st=6)
    for w in range(WK):
        I(f"@P1 LDS R24, [R23+{A_OFF + w * M_RED * COLS * 4:#x}]", wb=0, st=2)
        I("@P1 FADD R22, R22, R24", wait="0", st=(6 if w == WK - 1 else 4))
    I("SHF.L.U32 R0, R19, 0x3, RZ", st=6, cmt="8 * out_stride")
    I("IMAD.WIDE.U32 R16, R0, 0x1, R16", st=6)
    I("F2F.F16.F32 R22, R22", wb=4, st=6)
    I("@P1 STG.E.U16 desc[UR4][R16.64], R22", wait="4", rb=3, st=1)
    I("MOV R0, RZ", wait="3", st=2)
I("EXIT", st=5)
I("BRA 0x0", st=5)
E(".endentry")

instr = [s.strip() for s in L if s.strip() and not s.strip().startswith(("//", "."))]
bad = [s for s in instr if not re.match(r"^(?:\w+:\s+)?\[B", s)]
assert not bad, f"unfrozen instructions ({len(bad)}): {bad[:3]}"
for s in instr:
    m = re.match(r"(?:\w+:\s+)?\[[^]]*\]\s+(?:@!?P\d\s+)?(\w[\w.]*)\s+(?:PT,\s*)?R(\d+)", s)
    if m and m.group(1) not in ("EXIT", "BRA", "BAR.SYNC.DEFER_BLOCKING", "STS.64", "STS.128",
                                "STG.E.U16", "LDGSTS.E.64", "LDGSTS.E", "LDGSTS.E.BYPASS.128"):
        assert int(m.group(2)) < 60, f"write to R>=60: {s}"

path = sys.argv[1] if len(sys.argv) > 1 else f"/tmp/{ENTRY}.sass"
open(path, "w").write("\n".join(L) + "\n")
print(f"wrote {path} ({len(instr)} instr, K=7 L2EF, M={M}, K={KDIM}, WK={WK}, smem={SMEM}, "
      f"HS=S{HS}, U64LAT={U64LAT}, {(_cyc[0] - _loop0) / NT:.1f} cycles/tile)")
