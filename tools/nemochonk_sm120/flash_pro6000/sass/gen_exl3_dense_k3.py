#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate CUBIT_VERIFY=1 + CUBIT_VERIFY_FLOW=1 SM120 direct SASS L2::evict_first EXL3 MUL1
K=3 dense HMMA.16816 canons for NemoChonk-Flash-422B lossless MTP draft lm_head on RTX PRO 6000.

Architecture (carries ALL dense_k7_v2 / dense_k6 upgrades + K=3 2-funnel in-place decode & WNT=4!):
  - TWORDS = 24 u32/tile (96 B/tile):
      * WNT = 4 (64 cols/CTA, DEFAULT): SLICE_B = 384 B = 24/32 coalesced LDGSTS.E.BYPASS.128 (75%,
        matching K=6 WNT=2!), half A-frag overhead, fits .regcount 64 (even RING=3!).
      * WNT = 2 (32 cols/CTA): SLICE_B = 192 B = 12/32 LDGSTS.E.BYPASS.128, fits .regcount 48 (even RING=3!).
  - Exact K=3 2-funnel in-place ping-pong bit extraction matching dq8<3,cb,4> in exl3_dq.cuh:
      i1 = (24 * lane + 23) >> 5;  i0 = (i1 == 0) ? 23 : i1 - 1;  s0 = ((lane + 1) & 3) << 3;
      a = ptr[i0], b = ptr[i1];   // ONLY 2 LDS per tile (ping-ponged on B4 / B5)!
      t7 = (a:b) >> s0            // overwrites wb in-place! -> w7(+0), w6(+3), w5(+6), w4(+9)
      hi = a >> s0                // overwrites wa in-place!
      t3 = (hi:t7) >> 12          // overwrites wa in-place! -> w3(+0), w2(+3), w1(+6), w0(+9)
  - 6-scoreboard (B0..B5) pipelined LDS ring + binary-tree FADD epilogue reduction.
  - HMMA Y=1 yield polarization, exact SM120 latency floors, uniform UR17/UR18/UR19 offload.
  - Supports WNT in {2, 4}, WK in {8, 16}, M in {8, 16}, RING in {2, 3}, Hardware PDL (K3_PDL=0|1|2).
"""
from __future__ import annotations

import os
import re
import sys

BITS = 3
M = int(os.environ.get("K3_M", "8"))
assert M in (8, 16)
KDIM = int(os.environ.get("K3_KDIM", "5632"))
WNT = int(os.environ.get("K3_WNT", "4"))
assert WNT in (2, 4)
WK = int(os.environ.get("K3_WK", "16" if KDIM >= 1536 else "8"))
assert WK in (8, 16)
THREADS = WK * 32
COLS = WNT * 16                 # 32 (WNT=2) or 64 (WNT=4) output cols per CTA
KSLICES = KDIM // 16
CHUNK = KSLICES // WK
assert KSLICES % WK == 0 and CHUNK >= 3

TWORDS = 8 * BITS               # 24 uint32/tile (96 B)
SLICE_B = WNT * TWORDS * 4      # 192 B (WNT=2) or 384 B (WNT=4) per warp per k-slice
SLOT_B = 512                    # ring slot = one LDGSTS.E.BYPASS.128 (32 lanes x 16 B)
NDATA = SLICE_B // 16           # 12 (WNT=2) or 24 (WNT=4 = 75% coalesced!)

RING_DEPTH = int(os.environ.get("K3_RING", "2"))
assert RING_DEPTH in (2, 3)
if CHUNK <= RING_DEPTH:
    RING_DEPTH = min(RING_DEPTH, CHUNK - 1)
assert RING_DEPTH >= 2
OVERLAY = os.environ.get("K3_OVERLAY", "1" if WNT == 4 else "0") == "1"

WSTRIDE = RING_DEPTH * SLOT_B
M_RED = 8
APAD_W = 2 * 32 * 16            # 1024 B ping-pong per warp
RED_HALF_B = WK * M_RED * COLS * 4

if OVERLAY:
    A_OFF = 0
    RING_OFF = WK * APAD_W
    MAIN_SMEM = RING_OFF + WK * WSTRIDE
    RED_SMEM = RED_HALF_B * (2 if M == 16 else 1)
    SMEM = max(MAIN_SMEM, RED_SMEM)
    RED_BASE = 0
else:
    RED_BASE = 0
    A_OFF = RED_HALF_B
    RING_OFF = A_OFF + WK * APAD_W
    SMEM = RING_OFF + WK * WSTRIDE

NT = CHUNK * WNT
MUL1 = 0x83DCD12D

# SM120 silicon timing knobs
U64LAT = int(os.environ.get("K3_U64LAT", "4"))
ALULAT = int(os.environ.get("K3_ALULAT", "4"))
IMADLAT = int(os.environ.get("K3_IMADLAT", "5"))
IDPLAT = int(os.environ.get("K3_IDPLAT", "5"))
HADDLAT = int(os.environ.get("K3_HADDLAT", "6"))
HMMAIN = int(os.environ.get("K3_HMMAIN", "7"))
HS = os.environ.get("K3_HMMA_STALL", "02")
assert len(HS) == 2 and HS.isdigit()
HSI = int(HS, 10)
HMMA_Y = os.environ.get("K3_HMMA_Y", "1") == "1"
PDL = int(os.environ.get("K3_PDL", "0"))
_DEFAULT_RC = 64 if WNT == 4 else 48
REGCOUNT = int(os.environ.get("K3_REGCOUNT", str(_DEFAULT_RC)))
assert REGCOUNT in (48, 56, 64)
MAX_SAFE_R = REGCOUNT - 2 - (2 if REGCOUNT == 64 else 0)

ENTRY = os.environ.get("K3_ENTRY", f"exl3_dense_k3_m{M}_k{KDIM}")

_PBASE_CHUNK = 32 if M == 16 else 64

# Compact zero-TENSOR-HOLD ping-pong register map:
#   R0:1    : HD2 (aligned pair; HMMA B-frag)
#   R2, R3  : WB0, WA0 (even j ping-pong; overwritten in-place with T7, T3!)
#   R4, R5  : WB1, WA1 (odd  j ping-pong; overwritten in-place with T7, T3!)
#   R6      : BIAS (0x6400)
#   R7      : KBIAS (0xc931c931)
#   R8      : SH_REG (when RING==2 or WNT==2) OR GB2 lo (when WNT==4 & RING==3)
#   R9      : spare                           OR GB2 hi (when WNT==4 & RING==3)
#   R10     : GDST
#   R11     : LDSB_B
#   R12:13  : GB0
#   R14     : ABASE
#   R15     : LDSA_B
#   R16..19 : W0..W3 (HD1 = R16:17 -> 0 TENSOR HOLD!)
#   R20:21  : GB1
#   R22:23  : PBASE
#   R24..27 : AFRAG
#   R28..43 : ACC (WNT=2 -> 16 regs; GB2=R44:45 if RING=3 -> fits .regcount 48!)
#   R28..59 : ACC (WNT=4 -> 32 regs; SH_REG=R60 & GB2=R8:9 if RING=3 -> fits .regcount 64!)

HD2 = 0
WB0, WA0 = 2, 3
WB1, WA1 = 4, 5
BIAS, KBIAS = 6, 7
GDST, LDSB_B = 10, 11
GB0 = 12
ABASE, LDSA_B = 14, 15
HD1 = 16
GB1 = 20
PBASE = 22
AFRAG = 24
ACC0 = 28
_NACC = WNT * 8

if WNT == 2:
    SH_REG = 8
    GB2 = 44
else:
    if RING_DEPTH == 2:
        SH_REG = 8
        GB2 = 8  # unused
    else:
        GB2 = 8
        SH_REG = 60

GB_REGS = (GB0, GB1) if RING_DEPTH == 2 else (GB0, GB1, GB2)
assert max(GB_REGS) + 1 <= MAX_SAFE_R
assert ACC0 + _NACC - 1 <= MAX_SAFE_R
assert SH_REG <= MAX_SAFE_R

UR_ADV = 17
UR_ONES = 18
UR_KINV = 19


def ch(t, f):
    return ACC0 + (t * 2 + f) * 4


L: list[str] = []


def E(s=""):
    L.append(s)


def I(txt, wait="", rb="-", wb="-", y=False, st=1, cmt=""):
    w = "".join(str(i) if str(i) in wait else "-" for i in range(6))
    st_eff = max(st, 2 if y else 1)
    s = f"    [B{w}:R{rb}:W{wb}:{'Y' if y else '-'}:S{st_eff:02d}] {txt} ;"
    if cmt:
        s += f"  // {cmt}"
    L.append(s)


_cyc = [0]
_wcyc: dict[int, tuple[int, str]] = {}

_LAT_TBL = {
    "alu":   {"alu": ALULAT, "mov": 5, "imad": IMADLAT, "idp": IDPLAT, "shf64": U64LAT, "hfma": HADDLAT, "hmma": 28, "mem": 0, "pcarry": 4},
    "imad":  {"alu": IMADLAT, "mov": 5, "imad": 4,       "idp": IDPLAT, "shf64": max(U64LAT, 5), "hfma": HADDLAT, "hmma": 28, "mem": 0, "pcarry": 4},
    "idp":   {"alu": IMADLAT, "mov": 5, "imad": IMADLAT, "idp": IDPLAT, "shf64": max(U64LAT, 5), "hfma": HADDLAT, "hmma": 28, "mem": 0, "pcarry": 4},
    "shf64": {"alu": ALULAT, "mov": 5, "imad": IMADLAT, "idp": IDPLAT, "shf64": U64LAT, "hfma": HADDLAT, "hmma": 28, "mem": 0, "pcarry": 4},
    "hfma":  {"alu": max(ALULAT, 5), "mov": 5, "imad": IMADLAT, "idp": IDPLAT, "shf64": U64LAT, "hfma": HADDLAT, "hmma": 28, "mem": 0, "pcarry": 4},
    "hmma":  {"alu": HMMAIN, "mov": HMMAIN, "imad": HMMAIN, "idp": HMMAIN, "shf64": HMMAIN, "hfma": HMMAIN, "hmma": 6, "mem": 0, "pcarry": 4},
    "mem":   {"alu": ALULAT, "mov": 5, "imad": IMADLAT, "idp": IDPLAT, "shf64": U64LAT, "hfma": HADDLAT, "hmma": 28, "mem": 0, "pcarry": 4},
    "pcarry": {"alu": ALULAT, "mov": 5, "imad": IMADLAT, "idp": IDPLAT, "shf64": U64LAT, "hfma": HADDLAT, "hmma": 28, "mem": 0, "pcarry": 4},
    "pred":  {"alu": 5, "mov": 5, "imad": 5, "idp": 5, "shf64": max(U64LAT, 5), "hfma": HADDLAT, "hmma": 28, "mem": 0, "pcarry": 4},
}


def _bump_last_stall(extra: int) -> None:
    for idx in range(len(L) - 1, -1, -1):
        m = re.search(r":S(\d{2})\]", L[idx])
        if m:
            old = int(m.group(1), 10)
            new = old + extra
            assert new <= 15, f"cross-emit stall overflow ({old}+{extra}={new}) on: {L[idx]}"
            L[idx] = L[idx][:m.start(1)] + f"{new:02d}" + L[idx][m.end(1):]
            _cyc[0] += extra
            return
    raise AssertionError("no prior instruction to bump stall")


def _need(srcs, ckind, wcyc):
    tbl = _LAT_TBL.get(ckind, _LAT_TBL["alu"])
    m = 0
    for r in srcs:
        if r in wcyc:
            wc, pk = wcyc[r]
            if r < 0:
                lat = 13 if pk == "pred" else 4
            else:
                lat = tbl.get(pk, IMADLAT)
            m = max(m, wc + lat)
    return m


def _pre(items):
    items = [list(x) for x in items]
    for _ in range(200):
        wcyc = dict(_wcyc)
        cyc = _cyc[0]
        moved = False
        for k, (txt, dsts, srcs, kind, wait, rb, wb, y, st, cmt) in enumerate(items):
            need = _need(srcs, kind, wcyc)
            if need > cyc:
                if k == 0:
                    _bump_last_stall(need - cyc)
                    moved = True
                    break
                items[k - 1][8] += need - cyc
                moved = True
                break
            for r in dsts:
                wcyc[r] = (cyc, kind)
            st_eff = max(st, 2 if y else 1)
            cyc += st_eff
        if not moved:
            return [tuple(x) for x in items]
    raise AssertionError("auto-stalls did not converge")


def emit(items):
    for txt, dsts, srcs, kind, wait, rb, wb, y, st, cmt in _pre(items):
        need = _need(srcs, kind, _wcyc)
        assert need <= _cyc[0], f"scoreboard: {txt} @ {_cyc[0]} < {need}"
        for r in dsts:
            _wcyc[r] = (_cyc[0], kind)
        st_eff = max(st, 2 if y else 1)
        I(txt, wait=wait, rb=rb, wb=wb, y=y, st=st_eff, cmt=cmt)
        _cyc[0] += st_eff


def it(txt, dsts=(), srcs=(), kind="alu", wait="", rb="-", wb="-", y=False, minst=1, cmt=""):
    return (txt, tuple(dsts), tuple(srcs), kind, wait, rb, wb, y, minst, cmt)


def slot_of(i):
    return i % RING_DEPTH


def ring_bar(i):
    return 1 + (i % RING_DEPTH)


def base_pair(i):
    return GB_REGS[i % RING_DEPTH]


def pp_regs(j):
    return (WB0, WA0) if (j & 1) == 0 else (WB1, WA1)


def advance_gb_items(i):
    b = base_pair(i)
    return [
        it(f"IADD3 R{b}, P0, PT, R{b}, UR{UR_ADV}, RZ",
           dsts=(b, -100), srcs=(b,), kind="pcarry", minst=1,
           cmt=f"GB[{i % RING_DEPTH}] lo += {RING_DEPTH}*slice_gb"),
        it(f"IADD3.X R{b + 1}, PT, PT, R{b + 1}, RZ, RZ, P0, !PT",
           dsts=(b + 1,), srcs=(b + 1, -100), kind="alu", minst=1,
           cmt=f"GB[{i % RING_DEPTH}] hi += carry"),
    ]


def ldgsts_slice_items(i, cmt=""):
    b = base_pair(i)
    return [
        it(f"LDGSTS.E.BYPASS.128 [R{GDST}+{slot_of(i) * SLOT_B:#x}], desc[UR6][R{b}.64]",
           srcs=(b, b + 1, GDST), kind="mem", wb=str(ring_bar(i)), minst=1,
           cmt=f"stage slice {i} -> slot {slot_of(i)} (L2EF UR6, W{ring_bar(i)}){cmt}"),
    ]


def aldg_items(i):
    return [
        it(f"LDS.128 R{AFRAG}, [R{ABASE}+{(i & 1) * 512:#x}]",
           dsts=(AFRAG, AFRAG + 1, AFRAG + 2, AFRAG + 3),
           srcs=(ABASE,), kind="mem", wait="0", wb="0", minst=1,
           cmt=f"A-frag slice {i}: region {i & 1}"),
    ]


def apieces_items(i):
    reg = (i & 1) * 512
    sub_i = i % _PBASE_CHUNK
    if M == 16:
        return [
            it(f"LDGSTS.E.64 [R{ABASE}+{reg:#x}], desc[UR4][R{PBASE}.64+{sub_i * 64:#x}]",
               srcs=(PBASE, PBASE + 1, ABASE), kind="mem", wb="0", minst=1, cmt=f"piece0 slice {i}"),
            it(f"LDGSTS.E.64 [R{ABASE}+{reg + 8:#x}], desc[UR4][R{PBASE}.64+{sub_i * 64 + 32:#x}]",
               srcs=(PBASE, PBASE + 1, ABASE), kind="mem", wb="0", minst=1, cmt=f"piece1 slice {i}"),
        ]
    return [
        it(f"LDGSTS.E [R{ABASE}+{reg:#x}], desc[UR4][R{PBASE}.64+{sub_i * 32:#x}]",
           srcs=(PBASE, PBASE + 1, ABASE), kind="mem", wb="0", minst=1, cmt=f"a01 slice {i}"),
        it(f"LDGSTS.E [R{ABASE}+{reg + 8:#x}], desc[UR4][R{PBASE}.64+{sub_i * 32 + 16:#x}]",
           srcs=(PBASE, PBASE + 1, ABASE), kind="mem", wb="0", minst=1, cmt=f"a23 slice {i}"),
    ]


def advance_pbase_items():
    return [
        it(f"IADD3 R{PBASE}, P0, PT, R{PBASE}, 0x800, RZ",
           dsts=(PBASE, -100), srcs=(PBASE,), kind="pcarry", minst=1, cmt="PBASE lo += 2048"),
        it(f"IADD3.X R{PBASE + 1}, PT, PT, R{PBASE + 1}, RZ, RZ, P0, !PT",
           dsts=(PBASE + 1,), srcs=(PBASE + 1, -100), kind="alu", minst=1, cmt="PBASE hi += carry"),
    ]


def lds_pair_items(j):
    i, t = divmod(j, WNT)
    off = slot_of(i) * SLOT_B + t * TWORDS * 4
    w = str(ring_bar(i)) if t == 0 else ""
    wb_r, wa_r = pp_regs(j)
    return [
        it(f"LDS R{wb_r}, [R{LDSB_B}+{off:#x}]", dsts=(wb_r,), srcs=(LDSB_B,),
           kind="mem", wait=w, wb="4", minst=1, cmt=f"b=u[i1] j={j} (B4)"),
        it(f"LDS R{wa_r}, [R{LDSA_B}+{off:#x}]", dsts=(wa_r,), srcs=(LDSA_B,),
           kind="mem", wb="5", minst=1, cmt=f"a=u[i0] j={j} (B5)"),
    ]


def funnel_part1(j):
    wb_r, wa_r = pp_regs(j)
    return [
        it(f"SHF.R.U64 R{wb_r}, R{wb_r}, R{SH_REG}, R{wa_r}", dsts=(wb_r,),
           srcs=(wb_r, wa_r, SH_REG), kind="shf64", wait="45", cmt="t7 = (a:b)>>s0 (wait B45)"),
        it(f"SHF.R.U32.HI R{wa_r}, RZ, R{SH_REG}, R{wa_r}", dsts=(wa_r,),
           srcs=(wa_r, SH_REG), kind="alu", cmt="hi = a>>s0"),
    ]


def funnel_part2(j):
    wb_r, wa_r = pp_regs(j)
    return [
        it(f"SHF.R.U64 R{wa_r}, R{wb_r}, 0xc, R{wa_r}", dsts=(wa_r,),
           srcs=(wb_r, wa_r), kind="shf64", cmt="t3 = (hi:t7)>>12"),
    ]


def ext_wave_items(wave, wb_r, wa_r, mid_inject=()):
    if wave == 0:
        # w7=t7+0 -> R16, w5=t7+6 -> R17, w6=t7+3 -> R19, w4=t7+9 -> R18 (matches dec_wave (16,17,19,18) -> 0 COM-003!)
        o = [
            it(f"SHF.R.U32.HI R17, RZ, 0x6, R{wb_r}", dsts=(17,), srcs=(wb_r,), kind="alu", cmt="w5 sh"),
            it(f"SHF.R.U32.HI R19, RZ, 0x3, R{wb_r}", dsts=(19,), srcs=(wb_r,), kind="alu", cmt="w6 sh"),
            it(f"SHF.R.U32.HI R18, RZ, 0x9, R{wb_r}", dsts=(18,), srcs=(wb_r,), kind="alu", cmt="w4 sh"),
        ]
        o += list(mid_inject)
        o += [
            it(f"SGXT.U32 R16, R{wb_r}, 0x10", dsts=(16,), srcs=(wb_r,), kind="alu", cmt="w7"),
            it("SGXT.U32 R17, R17, 0x10", dsts=(17,), srcs=(17,), kind="alu", cmt="w5"),
            it("SGXT.U32 R19, R19, 0x10", dsts=(19,), srcs=(19,), kind="alu", cmt="w6"),
            it("SGXT.U32 R18, R18, 0x10", dsts=(18,), srcs=(18,), kind="alu", cmt="w4"),
        ]
        return o
    # wave 1: w3=t3+0 -> R16, w2=t3+3 -> R17, w1=t3+6 -> R18, w0=t3+9 -> R19
    return [
        it(f"SHF.R.U32.HI R17, RZ, 0x3, R{wa_r}", dsts=(17,), srcs=(wa_r,), kind="alu", cmt="w2 sh"),
        it(f"SHF.R.U32.HI R18, RZ, 0x6, R{wa_r}", dsts=(18,), srcs=(wa_r,), kind="alu", cmt="w1 sh"),
        it(f"SHF.R.U32.HI R19, RZ, 0x9, R{wa_r}", dsts=(19,), srcs=(wa_r,), kind="alu", cmt="w0 sh"),
        it(f"SGXT.U32 R16, R{wa_r}, 0x10", dsts=(16,), srcs=(wa_r,), kind="alu", cmt="w3"),
        it("SGXT.U32 R17, R17, 0x10", dsts=(17,), srcs=(17,), kind="alu", cmt="w2"),
        it("SGXT.U32 R18, R18, 0x10", dsts=(18,), srcs=(18,), kind="alu", cmt="w1"),
        it("SGXT.U32 R19, R19, 0x10", dsts=(19,), srcs=(19,), kind="alu", cmt="w0"),
    ]


def dec_wave_items(wave):
    regs = (16, 17, 19, 18) if wave == 0 else (16, 17, 18, 19)
    o = [it(f"IMAD R{r}, R{r}, {MUL1:#x}, RZ", dsts=(r,), srcs=(r,), kind="imad") for r in regs]
    o += [it(f"IDP.4A.U8.U8 R{r}, R{r}, UR{UR_ONES}, R{BIAS}", dsts=(r,), srcs=(r, BIAS), kind="idp") for r in regs]
    return o


def pair_wave_items(wave):
    if wave == 0:
        quads = ((19, 16, HD2 + 1), (18, 17, HD2))
    else:
        quads = ((17, 16, HD1 + 1), (19, 18, HD1))
    o = [
        it(f"PRMT R{hd}, R{ev}, 0x5410, R{od}", dsts=(hd,), srcs=(ev, od), kind="alu",
           minst=(4 if (wave == 1 and idx == 1) else 1))
        for idx, (ev, od, hd) in enumerate(quads)
    ]
    o += [it(f"HFMA2 R{hd}, R{hd}, UR{UR_KINV}, R{KBIAS}", dsts=(hd,), srcs=(hd, KBIAS), kind="hfma") for _, _, hd in quads]
    return o


def stage_c_items(j):
    t = j % WNT
    fw = "0" if t == 0 else ""
    return [
        it(f"HMMA.16816.F32 R{ch(t, 1)}, R{AFRAG}, R{HD2}, R{ch(t, 1)}",
           dsts=tuple(range(ch(t, 1), ch(t, 1) + 4)),
           srcs=(AFRAG, AFRAG + 1, AFRAG + 2, AFRAG + 3, HD2, HD2 + 1) + tuple(range(ch(t, 1), ch(t, 1) + 4)),
           kind="hmma", wait=fw, y=HMMA_Y, minst=HSI, cmt=f"HMMA n8-15 t={t}"),
        it(f"HMMA.16816.F32 R{ch(t, 0)}, R{AFRAG}, R{HD1}, R{ch(t, 0)}",
           dsts=tuple(range(ch(t, 0), ch(t, 0) + 4)),
           srcs=(AFRAG, AFRAG + 1, AFRAG + 2, AFRAG + 3, HD1, HD1 + 1) + tuple(range(ch(t, 0), ch(t, 0) + 4)),
           kind="hmma", y=HMMA_Y, minst=HSI, cmt=f"HMMA n0-7 t={t}"),
    ]


# ---------------- emit kernel ----------------
E(f"// {ENTRY} — SM120 direct SASS L2::evict_first EXL3 MUL1 K=3 dense canon")
E(f"// M={M}, K={KDIM}, WNT={WNT} (COLS={COLS}), WK={WK} ({THREADS}t), CHUNK={CHUNK}, RING={RING_DEPTH}, OVERLAY={int(OVERLAY)}, PDL={PDL}, smem={SMEM} B, .regcount {REGCOUNT}")
E(f".entry {ENTRY}")
E(f"    .reg R0-R{REGCOUNT - 1}")
E(f"    .regcount {REGCOUNT}")
E("    .bar B0-B0")
E("    .param u64 d_desc")
E(f"    .shared .align 16 smem[{SMEM}]")
E()

E("    // ---- prologue: uniform constants + 32-byte DenseCtaDesc[ctaid] ----")
I("S2R R7, SR_TID.X", wb=5, st=1, cmt="tid")
I("S2UR UR10, SR_CTAID.X", wb=0, st=1, cmt="ctaid uniform")
I("LDCU.64 UR4, c[0x0][0x358]", wb=1, st=1, cmt="normal L2 desc")
I("LDCU.64 UR8, c[0x0][0x380]", wb=1, st=2, cmt="d_desc uniform")
I("UMOV UR6, URZ", st=1, cmt="L2::evict_first lo")
I("UMOV UR7, 0x12f00000", st=1, cmt="L2::evict_first hi")
I(f"UMOV UR{UR_ONES}, 0x01010101", st=1, cmt="ONES uniform")
I(f"UMOV UR{UR_KINV}, 0x1eee1eee", st=1, cmt="KINV uniform")
I("SHF.R.U32.HI R5, RZ, 0x5, R7", wait="5", st=1, cmt="warp")
I("LOP3.LUT R9, R7, 0x1f, RZ, 0xc0, !PT", st=1, cmt="lane")
I("UIMAD.WIDE.U32 UR12, UR10, 0x20, UR8", wait="01", st=6, cmt="UR12:13 = &d_desc[ctaid]")
I("MOV.64 R12, UR12", st=6, cmt="R12:13 = &d_desc[ctaid]")
I("LDG.E.128 R32, desc[UR4][R12.64+0x0]", wb=2, st=1, cmt="tr_group_ptr, a_ptr")
I("LDG.E.128 R36, desc[UR4][R12.64+0x10]", wb=3, st=1, cmt="c_group_ptr, slice_gb, out_stride")

_cyc[0] = 0
_wcyc.clear()
_wcyc[5] = (-10, "alu")
_wcyc[9] = (-10, "alu")
_wcyc[7] = (-10, "alu")

E("    // ---- per-lane K=3 indices + smem bases + GB (interleaved for 0 COM-003 over-stalls!) ----")
pro = [
    it("IMAD R10, R9, 0x18, RZ", dsts=(10,), srcs=(9,), kind="imad", cmt="24*lane"),
    it(f"ISETP.LT.AND P4, PT, R9, {NDATA:#x}, PT", dsts=(-4,), srcs=(9,), kind="pred", cmt=f"P4: lane<{NDATA}"),
    it("IADD3 R1, PT, PT, R9, 0x1, RZ", dsts=(1,), srcs=(9,), kind="alu", cmt="lane+1"),
    it(f"IMAD R0, R5, {WSTRIDE:#x}, RZ", dsts=(0,), srcs=(5,), kind="imad", cmt="warp*WSTRIDE"),
    it("IADD3 R10, PT, PT, R10, 0x17, RZ", dsts=(10,), srcs=(10,), kind="alu", cmt="24*lane+23"),
    it("LOP3.LUT R1, R1, 0x3, RZ, 0xc0, !PT", dsts=(1,), srcs=(1,), kind="alu", cmt="(lane+1)&3"),
    it(f"IADD3 R0, PT, PT, R0, {RING_OFF:#x}, RZ", dsts=(0,), srcs=(0,), kind="alu", cmt="ring_base"),
    it(f"SHF.R.U32.HI R{LDSB_B}, RZ, 0x5, R10", dsts=(LDSB_B,), srcs=(10,), kind="alu", cmt="i1 in [0..23]"),
    it(f"SHF.L.U32 R{SH_REG}, R1, 0x3, RZ", dsts=(SH_REG,), srcs=(1,), kind="alu", cmt="s0 in {0,8,16,24}"),
    it("SHF.L.U32 R10, R9, 0x4, RZ", dsts=(10,), srcs=(9,), kind="alu", cmt="lane*16"),
    it("SHF.R.U32.HI R18, RZ, 0x2, R9", dsts=(18,), srcs=(9,), kind="alu", cmt="r = lane>>2"),
    it("LOP3.LUT R16, R9, 0x3, RZ, 0xc0, !PT", dsts=(16,), srcs=(9,), kind="alu", cmt="cq = lane&3"),
    it(f"IADD3 R{GDST}, PT, PT, R10, R0, RZ", dsts=(GDST,), srcs=(10, 0), kind="alu", cmt="R10 = GDST"),
    it(f"ISETP.EQ.AND P2, PT, R{LDSB_B}, RZ, PT", dsts=(-2,), srcs=(LDSB_B,), kind="pred", cmt="i1 == 0? (lane 0)"),
    it(f"IADD3 R{LDSA_B}, PT, PT, R{LDSB_B}, -0x1, RZ", dsts=(LDSA_B,), srcs=(LDSB_B,), kind="alu", cmt="i0 = i1 - 1"),
    # 13+ cycles of independent work between ISETP P2 and @P2 MOV!
    it(f"SHF.L.U32 R{LDSB_B}, R{LDSB_B}, 0x2, RZ", dsts=(LDSB_B,), srcs=(LDSB_B,), kind="alu"),
    it(f"IMAD R{ABASE}, R5, {APAD_W:#x}, RZ", dsts=(ABASE,), srcs=(5,), kind="imad"),
    it(f"IMAD R17, R18, {KDIM * (4 if M == 16 else 2):#x}, RZ", dsts=(17,), srcs=(18,), kind="imad"),
    it(f"IADD3 R{LDSB_B}, PT, PT, R{LDSB_B}, R0, RZ", dsts=(LDSB_B,), srcs=(LDSB_B, 0), kind="alu", cmt="R11=LDSB_B"),
    it(f"IMAD R{ABASE}, R18, 0x40, R{ABASE}", dsts=(ABASE,), srcs=(ABASE, 18), kind="imad"),
    it(f"IMAD R17, R5, {CHUNK * (64 if M == 16 else 32):#x}, R17", dsts=(17,), srcs=(5, 17), kind="imad"),
    it(f"IMAD R1, R5, {CHUNK:#x}, RZ", dsts=(1,), srcs=(5,), kind="imad", cmt="warp*CHUNK"),
    it("SHF.L.U32 R3, R9, 0x4, RZ", dsts=(3,), srcs=(9,), kind="alu", cmt="lane*16 (glob off)"),
    it(f"IMAD R{ABASE}, R16, 0x10, R{ABASE}", dsts=(ABASE,), srcs=(ABASE, 16), kind="imad"),
    it(f"IMAD R17, R16, {8 if M == 16 else 4:#x}, R17", dsts=(17,), srcs=(16, 17), kind="imad"),
    it(f"@!P4 IADD3 R3, PT, PT, R3, {-((32 - NDATA) * 16):#x}, RZ" if (32 - NDATA) <= NDATA else "@!P4 MOV R3, RZ",
       dsts=(3,), srcs=(3, -4) if (32 - NDATA) <= NDATA else (-4,),
       kind="alu" if (32 - NDATA) <= NDATA else "mov",
       cmt="lanes >= NDATA step back 128B in-bounds" if (32 - NDATA) <= NDATA else "lanes >= NDATA read byte 0 in-bounds"),
    it(f"@P2 MOV R{LDSA_B}, 0x17", dsts=(LDSA_B,), srcs=(-2,), kind="mov", cmt="lane 0: i0 = 23"),
    it("R2UR UR14, R36", srcs=(), kind="alu", wait="3", cmt="UR14 = c_group_ptr lo (B3)"),
    it("R2UR UR15, R37", srcs=(), kind="alu", cmt="UR15 = c_group_ptr hi"),
    it("R2UR UR16, R39", srcs=(), kind="alu", cmt="UR16 = out_stride"),
    it("IMAD R1, R1, R38, RZ", dsts=(1,), srcs=(1,), kind="imad", cmt="warp*CHUNK*slice_gb"),
    it(f"IMAD R2, R38, {RING_DEPTH:#x}, RZ", dsts=(2,), srcs=(), kind="imad", cmt=f"{RING_DEPTH}*slice_gb"),
    it(f"SHF.L.U32 R{LDSA_B}, R{LDSA_B}, 0x2, RZ", dsts=(LDSA_B,), srcs=(LDSA_B,), kind="alu"),
    it(f"IADD3 R{LDSA_B}, PT, PT, R{LDSA_B}, R0, RZ", dsts=(LDSA_B,), srcs=(LDSA_B, 0), kind="alu", cmt="R15=LDSA_B"),
    it("IADD3 R0, PT, PT, R1, R3, RZ", dsts=(0,), srcs=(1, 3), kind="alu", cmt="byte off slice 0"),
    it(f"R2UR UR{UR_ADV}, R2", srcs=(2,), kind="alu", cmt=f"UR17 = {RING_DEPTH}*slice_gb"),
    it("IADD3 R1, PT, PT, R0, R38, RZ", dsts=(1,), srcs=(0,), kind="alu", cmt="byte off slice 1"),
]
if RING_DEPTH == 3:
    pro += [
        it("SHF.L.U32 R3, R38, 0x1, RZ", dsts=(3,), srcs=(), kind="alu", cmt="2*slice_gb"),
        it("IADD3 R3, PT, PT, R0, R3, RZ", dsts=(3,), srcs=(0, 3), kind="alu", cmt="byte off slice 2"),
    ]
pro += [
    it(f"IMAD.WIDE.U32 R{PBASE}, R17, 0x1, R34", dsts=(PBASE, PBASE + 1), srcs=(17,), kind="imad", wait="2", cmt="PBASE (B2)"),
    it(f"IMAD.WIDE.U32 R{GB0}, R0, 0x1, R32", dsts=(GB0, GB0 + 1), srcs=(0,), kind="imad", cmt="GB0 = slice 0"),
    it(f"IMAD.WIDE.U32 R{GB1}, R1, 0x1, R32", dsts=(GB1, GB1 + 1), srcs=(1,), kind="imad", cmt="GB1 = slice 1"),
]
if RING_DEPTH == 3:
    pro += [it(f"IMAD.WIDE.U32 R{GB2}, R3, 0x1, R32", dsts=(GB2, GB2 + 1), srcs=(3,), kind="imad", cmt="GB2 = slice 2")]
if A_OFF != 0:
    pro.append(it(f"IADD3 R{ABASE}, PT, PT, R{ABASE}, {A_OFF:#x}, RZ", dsts=(ABASE,), srcs=(ABASE,), kind="alu"))
pro += [
    it(f"MOV R{BIAS}, 0x6400", dsts=(BIAS,), kind="mov"),
    it(f"MOV R{KBIAS}, 0xc931c931", dsts=(KBIAS,), kind="mov"),
]
emit(pro)

E("    // ---- weight ring PRELOAD (L2::evict_first on UR6; runs BEFORE ACQBULK in PDL!) ----")
emit([x for s in range(RING_DEPTH) for x in ldgsts_slice_items(s, cmt=" PRELOAD")])

E("    // ---- zero ACC (hidden behind weight PRELOAD!) ----")
emit([it(f"MOV R{r}, RZ", dsts=(r,), kind="mov") for r in range(ACC0, ACC0 + _NACC)])

if M == 8:
    E("    // ---- M=8 prezero A ping-pong smem (2 regions) ----")
    emit([it(f"MOV R{r}, RZ", dsts=(r,), kind="mov") for r in range(AFRAG, AFRAG + 4)] + [
        it(f"STS.128 [R{ABASE}+0x0], R{AFRAG}", srcs=(ABASE, AFRAG, AFRAG + 1, AFRAG + 2, AFRAG + 3), kind="mem", rb="0", minst=1),
        it(f"STS.128 [R{ABASE}+0x200], R{AFRAG}", srcs=(ABASE, AFRAG, AFRAG + 1, AFRAG + 2, AFRAG + 3), kind="mem", rb="0", minst=1),
        it("MOV R0, RZ", dsts=(0,), kind="mov", wait="0", minst=1),
        it(f"LDS R{AFRAG}, [R{ABASE}+0x0]", dsts=(AFRAG,), srcs=(ABASE,), kind="mem", wb="0", minst=1),
        it(f"LDS R{AFRAG + 2}, [R{ABASE}+0x200]", dsts=(AFRAG + 2,), srcs=(ABASE,), kind="mem", wait="0", wb="0", minst=1),
        it("MOV R0, RZ", dsts=(0,), kind="mov", wait="0", minst=1),
    ])

if PDL != 0:
    E("    // ---- Hardware PDL: wait for stage_in ----")
    I("ACQBULK", st=4, cmt="griddepcontrol.wait")
    _cyc[0] += 4

E("    // ---- A slice 0 preload + tile 0 LDS ----")
emit(apieces_items(0))
_loop0 = _cyc[0]
emit(lds_pair_items(0))
E()

for j in range(NT):
    i, t = divmod(j, WNT)
    wb_r, wa_r = pp_regs(j)
    if t == 0:
        E(f"    // ======== k-slice i={i} ========")
    ald = aldg_items(i) if t == 0 else []
    need_pre = (i + RING_DEPTH < CHUNK)
    adv_gb = advance_gb_items(i + RING_DEPTH) if (t == 0 and need_pre) else []
    adv_pb = advance_pbase_items() if (t == 0 and M == 16 and (i + 1) % _PBASE_CHUNK == 0 and (i + 1) < CHUNK) else []
    nxt = lds_pair_items(j + 1) if j + 1 < NT else []
    pre = ldgsts_slice_items(i + RING_DEPTH) if (t == WNT - 1 and need_pre) else []
    apc = apieces_items(i + 1) if (t == 0 and i + 1 < CHUNK) else []

    adv_lo = [adv_gb[0]] if adv_gb else []
    adv_hi = [adv_gb[1]] if adv_gb else []
    pb_lo = [adv_pb[0]] if adv_pb else []
    pb_hi = [adv_pb[1]] if adv_pb else []

    emit(
        ald
        + funnel_part1(j)
        + nxt
        + pre
        + adv_lo
        + pb_lo
        + funnel_part2(j)
        + ext_wave_items(0, wb_r, wa_r, mid_inject=adv_hi + pb_hi)
        + dec_wave_items(0)
        + pair_wave_items(0)
        + ext_wave_items(1, wb_r, wa_r)
        + dec_wave_items(1)
        + pair_wave_items(1)
        + stage_c_items(j)
        + apc
    )
    if t == WNT - 1:
        E()

_loop_end = _cyc[0]

E("    // ======== fold C-reg (fp32) -> sh_red ========")
if PDL == 1:
    I("PREEXIT", st=4, cmt="griddepcontrol.launch_dependents (after K-loop)")
    _cyc[0] += 4

N_ELEM = M_RED * COLS           # 256 (WNT=2) or 512 (WNT=4)
NEED_EXIT_PRED = THREADS > N_ELEM
PASSES_PER_HALF = max(1, N_ELEM // THREADS)

fold_items = [
    it("S2R R20, SR_TID.X", dsts=(20,), kind="mem", wb="1", minst=1, cmt="tid"),
    it("SHF.R.U32.HI R21, RZ, 0x5, R20", dsts=(21,), srcs=(20,), kind="alu", wait="1", cmt="warp"),
    it("LOP3.LUT R0, R20, 0x3, RZ, 0xc0, !PT", dsts=(0,), srcs=(20,), kind="alu", cmt="lane&3"),
    it("LOP3.LUT R3, R20, 0x1f, RZ, 0xc0, !PT", dsts=(3,), srcs=(20,), kind="alu", cmt="lane"),
    it(f"IMAD R2, R21, {M_RED * COLS * 4:#x}, RZ", dsts=(2,), srcs=(21,), kind="imad", cmt="warp*slice_red"),
    it("SHF.R.U32.HI R3, RZ, 0x2, R3", dsts=(3,), srcs=(3,), kind="alu", cmt="lane>>2"),
    it("SHF.L.U32 R0, R0, 0x3, RZ", dsts=(0,), srcs=(0,), kind="alu", cmt="(lane&3)*8"),
]
if NEED_EXIT_PRED:
    fold_items.append(
        it(f"ISETP.GT.AND P3, PT, R21, {(N_ELEM + 31) // 32 - 1:#x}, PT", dsts=(-3,), srcs=(21,), kind="pred", cmt="excess warps exit")
    )
fold_items += [
    it(f"IMAD R2, R3, {COLS * 4:#x}, R2", dsts=(2,), srcs=(3, 2), kind="imad", cmt="+ (lane>>2)*COLS*4"),
    it("IADD3 R2, PT, PT, R2, R0, RZ", dsts=(2,), srcs=(2, 0), kind="alu", cmt="STS offset"),
]
emit(fold_items)

if OVERLAY:
    I("BAR.SYNC.DEFER_BLOCKING 0x0", y=True, st=6, cmt="fence SMEM ring before sh_red overlay")
    _cyc[0] += 6

sts_order = [(t, f) for t in range(WNT) for f in ((0, 1) if t % 2 == 0 else (1, 0))]
sts_items = []
for t, f in sts_order:
    rbase = ch(t, f)
    sts_items.append(it(f"STS.64 [R2+{RED_BASE + (t * 16 + f * 8) * 4:#x}], R{rbase}",
                        srcs=(2, rbase, rbase + 1), kind="mem", rb="3", minst=1))
if M == 16:
    for t, f in sts_order:
        rbase = ch(t, f) + 2
        sts_items.append(it(f"STS.64 [R2+{RED_BASE + RED_HALF_B + (t * 16 + f * 8) * 4:#x}], R{rbase}",
                            srcs=(2, rbase, rbase + 1), kind="mem", rb="3", minst=1))
sts_items += [it("MOV R0, RZ", dsts=(0,), kind="mov", wait="3", minst=1)]
emit(sts_items)
I("BAR.SYNC.DEFER_BLOCKING 0x0", y=True, st=6)
_cyc[0] += 6
if NEED_EXIT_PRED:
    I("@P3 EXIT", st=5)
    _cyc[0] += 5
E()

E("    // ======== 6-SCOREBOARD (B0..B5) PIPELINED LDS RING + BINARY-TREE FADD ========")
emit([it("SHF.L.U32 R23, R20, 0x2, RZ", dsts=(23,), srcs=(20,), kind="alu", cmt="tid * 4")])

COL_SHIFT = 6 if COLS == 64 else 5
COL_MASK = COLS - 1


def emit_pipelined_tree_reduce(base_off: int, is_first: bool, row_step_shift: int = 3):
    regs = [24 + w for w in range(WK)]
    items = []
    init_n = min(6, WK)
    for w in range(init_n):
        items.append(it(f"LDS R{regs[w]}, [R23+{base_off + w * M_RED * COLS * 4:#x}]",
                        dsts=(regs[w],), srcs=(23,), kind="mem", wb=str(w), minst=1, cmt=f"red w={w} (B{w})"))
    if is_first:
        items += [
            it("MOV.64 R16, UR14", dsts=(16, 17), kind="mov", cmt="R16:17 = c_group_ptr"),
            it("MOV R19, UR16", dsts=(19,), kind="mov", cmt="R19 = out_stride"),
            it(f"SHF.R.U32.HI R21, RZ, {COL_SHIFT:#x}, R20", dsts=(21,), srcs=(20,), kind="alu", cmt="r = tid>>COL_SHIFT"),
            it(f"LOP3.LUT R18, R20, {COL_MASK:#x}, RZ, 0xc0, !PT", dsts=(18,), srcs=(20,), kind="alu", cmt="c = tid&COL_MASK"),
            it("SHF.L.U32 R18, R18, 0x1, RZ", dsts=(18,), srcs=(18,), kind="alu", cmt="c*2"),
            it("IMAD R0, R21, R19, R18", dsts=(0,), srcs=(21, 19, 18), kind="imad", cmt="r*out_stride + c*2"),
            it("IMAD.WIDE.U32 R16, R0, 0x1, R16", dsts=(16, 17), srcs=(0, 16, 17), kind="imad", cmt="&C[r, c]"),
        ]
    else:
        items += [
            it(f"SHF.L.U32 R0, R19, {row_step_shift:#x}, RZ", dsts=(0,), srcs=(19,), kind="alu", cmt=f"{1 << row_step_shift} * out_stride"),
            it("IMAD.WIDE.U32 R16, R0, 0x1, R16", dsts=(16, 17), srcs=(0, 16, 17), kind="imad", cmt="&C[r+step, c]"),
        ]
    next_w = init_n
    lvl1 = []
    for p in range(WK // 2):
        w0, w1 = 2 * p, 2 * p + 1
        b0, b1 = w0 % 6, w1 % 6
        r0, r1 = regs[w0], regs[w1]
        items.append(it(f"FADD R{r0}, R{r0}, R{r1}", dsts=(r0,), srcs=(r0, r1), kind="alu", wait=f"{b0}{b1}", cmt=f"tree L1 ({w0}+{w1})"))
        lvl1.append(r0)
        for b in (b0, b1):
            if next_w < WK:
                items.append(it(f"LDS R{regs[next_w]}, [R23+{base_off + next_w * M_RED * COLS * 4:#x}]",
                                dsts=(regs[next_w],), srcs=(23,), kind="mem", wb=str(b), minst=1, cmt=f"red w={next_w} (B{b})"))
                next_w += 1
    cur = lvl1
    lvl = 2
    while len(cur) > 1:
        nxt = []
        for k in range(0, len(cur), 2):
            a, b = cur[k], cur[k + 1]
            dst = 22 if len(cur) == 2 else a
            items.append(it(f"FADD R{dst}, R{a}, R{b}", dsts=(dst,), srcs=(a, b), kind="alu", cmt=f"tree L{lvl}"))
            nxt.append(dst)
        cur = nxt
        lvl += 1
    items += [
        it("F2F.F16.F32 R22, R22", dsts=(22,), srcs=(22,), kind="mem", wb="4", minst=1),
        it("STG.E.U16 desc[UR4][R16.64], R22", srcs=(16, 17, 22), kind="mem", wait="4", rb="3", minst=1),
    ]
    emit(items)


row_step_shift = 2 if PASSES_PER_HALF == 2 else 3
halves = (RED_BASE, RED_BASE + RED_HALF_B) if M == 16 else (RED_BASE,)
first_pass = True
for h_base in halves:
    for p_idx in range(PASSES_PER_HALF):
        if not first_pass:
            emit([it("MOV R0, RZ", dsts=(0,), kind="mov", wait="3", minst=1)])
        emit_pipelined_tree_reduce(h_base + p_idx * THREADS * 4, is_first=first_pass, row_step_shift=row_step_shift)
        first_pass = False

I("MOV R0, RZ", wait="3", st=1)
if PDL == 2:
    I("PREEXIT", st=4, cmt="griddepcontrol.launch_dependents (after stores)")
I("EXIT", st=5)
I("BRA 0x0", st=5)
E(".endentry")

instr = [s.strip() for s in L if s.strip() and not s.strip().startswith(("//", "."))]
bad = [s for s in instr if not re.match(r"^(?:\w+:\s+)?\[B", s)]
assert not bad, f"unfrozen instructions ({len(bad)}): {bad[:3]}"
for s in instr:
    m = re.match(r"(?:\w+:\s+)?\[[^]]*\]\s+(?:@!?P\d\s+)?(\w[\w.]*)\s+(?:PT,\s*)?R(\d+)", s)
    if m and m.group(1) not in (
        "EXIT", "BRA", "BAR.SYNC.DEFER_BLOCKING", "STS.64", "STS.128",
        "STG.E.U16", "LDGSTS.E.64", "LDGSTS.E", "LDGSTS.E.BYPASS.128", "ACQBULK", "PREEXIT",
    ):
        assert int(m.group(2)) <= MAX_SAFE_R, f"write to R>{MAX_SAFE_R} (rc={REGCOUNT}): {s}"

path = sys.argv[1] if len(sys.argv) > 1 else f"/tmp/{ENTRY}.sass"
open(path, "w").write("\n".join(L) + "\n")
print(
    f"wrote {path} ({len(instr)} instr, K=3 L2EF, WNT={WNT}, COLS={COLS}, M={M}, K={KDIM}, WK={WK}, RING={RING_DEPTH}, "
    f"OVL={int(OVERLAY)}, PDL={PDL}, rc={REGCOUNT}, smem={SMEM}, HS=S{HS}, U64={U64LAT}, "
    f"HY={int(HMMA_Y)}, {(_loop_end - _loop0) / NT:.1f} cyc/tile)"
)
