#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate CUBIT_VERIFY=1 + CUBIT_VERIFY_FLOW=1 SM120 direct SASS L2::evict_first EXL3 MUL1
K=7 Split-K dense HMMA.16816 canons (M in {8, 16}, WK in {4, 8, 16}, arbitrary SK >= 1).

Key SM120 architectural upgrades over baseline `gen_exl3_dense_k7.py`:
  1. Zero-atomic Split-K via `DenseCtaDesc[ctaid]` (grid_x = (N/32) * SK):
       +0x00: uint64_t tr_group_ptr  (shard.trellis + local_group*448 + sk*KSLICES_CTA*slice_gb)
       +0x08: uint64_t a_ptr         (a_had[shard] + sk*KSLICES_CTA*(32 if M==8 else 64))
       +0x10: uint64_t c_group_ptr   (c_buf + sk*M_PAD*tot_out*elemB + global_group*32*elemB)
       +0x18: uint32_t slice_gb      ((shard.out_features / 16) * 56 * 4)
       +0x1c: uint32_t out_stride    (tot_out * elemB)
     Preserves 28/32-lane (87.5%) coalesced `LDGSTS.E.BYPASS.128` on `UR6:UR7=0x12f00000`!
  2. 8-way interleaved MUL1 dequant (`W0..W7 = R15..18, R56..59`) + funnel-interleaved `LDS`:
     Eliminates almost all ALU RAW stall bubbles (drops from 92.5 cyc/tile -> ~57 cyc/tile!).
  3. Direct FP32 partial output (`OUT_FP32=1` default) into L2-hot `c_buf`:
     Eliminates `F2F.F16.F32` AND eliminates FP16 partial rounding loss across split-K slices.
  4. Early weight `LDGSTS.E.BYPASS.128` preload BEFORE `ACQBULK` (PDL) and BEFORE prologue
     index/A/ACC setup so cold GDDR7 latency overlaps both `stage_in` (under PDL) and prologue!
  5. Pipelined batched `LDS` (WK=8/16) and `LDS.64` + `STG.E.64` (WK=4) tree warp-reduction
     with global output address math overlapped inside the LDS shadow (~200-450 cycles saved!).
  6. SM120 silicon-law tuned:
       - Exact SM120 dep-latency scheduler (fixes COM-003 over-stalls)
       - `HMMA.16816.F32` `Y=1` polarization + `S02` pacing (fixes S120-004)
       - Strictly read-only RFC `.reuse` with `Y=1` on ONES/BIAS/KINV/KBIAS/SH_REG (fixes COM-004)
       - `SGXT.U32` bitmasks in epilogue (fixes S120-001 Port B overload)
       - Optional `RING_DEPTH=3` (2 weight slices in flight/warp) & `PDL` (`ACQBULK`/`PREEXIT`)
"""
from __future__ import annotations

import os
import re
import sys

BITS = 7
M = int(os.environ.get("K7_M", "8"))
assert M in (8, 16), f"Unsupported K7_M={M}"
KDIM = int(os.environ.get("K7_KDIM", "5632"))
SK = int(os.environ.get("K7_SK", "4"))
WK = int(os.environ.get("K7_WK", "8"))
assert WK in (4, 8, 16), f"Unsupported K7_WK={WK}"
assert SK >= 1
THREADS = WK * 32
WNT = 2
COLS = WNT * 16                 # 32 output cols per CTA
KSLICES = KDIM // 16
assert KDIM % 16 == 0 and KSLICES % (SK * WK) == 0, (
    f"KSLICES={KSLICES} not divisible by SK*WK={SK}*{WK}={SK*WK}"
)
KSLICES_CTA = KSLICES // SK
CHUNK = KSLICES_CTA // WK
assert CHUNK >= 2, f"CHUNK={CHUNK} < 2 (KDIM={KDIM}, SK={SK}, WK={WK})"

RING_DEPTH = int(os.environ.get("K7_RING", "2"))
assert RING_DEPTH in (2, 3), f"Unsupported K7_RING={RING_DEPTH}"
if RING_DEPTH == 3 and CHUNK < 3:
    RING_DEPTH = 2

OUT_FP32 = int(os.environ.get("K7_OUT_FP32", "1"))
assert OUT_FP32 in (0, 1)
PDL = int(os.environ.get("K7_PDL", "0"))
assert PDL in (0, 1, 2)  # 0=off, 1=ACQBULK+PREEXIT_after_K, 2=ACQBULK+early_PREEXIT
USE_REUSE = int(os.environ.get("K7_REUSE", "1")) == 1
HMMA_Y1 = int(os.environ.get("K7_HMMA_Y1", "1")) == 1
HS = os.environ.get("K7_HMMA_STALL", "02")
assert len(HS) == 2 and HS.isdigit()
HSI = int(HS, 10)
ENTRY = os.environ.get(
    "K7_ENTRY",
    f"exl3_dense_k7_sk{SK}_wk{WK}_m{M}_k{KDIM}"
    + (f"_r{RING_DEPTH}" if RING_DEPTH != 2 else "")
    + (f"_pdl{PDL}" if PDL else "")
    + ("_f16" if OUT_FP32 == 0 else ""),
)

TWORDS = 8 * BITS               # 56 uint32/tile
SLICE_B = WNT * TWORDS * 4      # 448 B per warp per k-slice
SLOT_B = 512                    # ring slot = one LDGSTS.E.BYPASS.128 (32 lanes x 16 B)
NDATA = SLICE_B // 16           # 28 lanes out of 32 carry slice data (87.5% coalesced!)
DUPW = (32 - NDATA) * 4         # 16 words step-back for lanes 28..31 (in-bounds dups)
WSTRIDE = RING_DEPTH * SLOT_B   # 1024 B (R=2) or 1536 B (R=3) per warp
M_RED = 8
A_OFF = WK * M_RED * COLS * 4   # 4096 (WK=4), 8192 (WK=8), 16384 (WK=16)
APAD_W = 2 * 32 * 16            # 1024 B ping-pong per warp
RING_OFF = A_OFF + WK * APAD_W
SMEM = RING_OFF + WK * WSTRIDE  # WK=4: 12KB(R2)/14KB(R3); WK=8: 24KB(R2)/28KB(R3); WK=16: 48KB(R2)
NT = CHUNK * WNT
MUL1 = 0x83DCD12D

_PIECE_STEP = 64 if M == 16 else 32
assert (CHUNK - 1) * _PIECE_STEP + (32 if M == 16 else 16) <= 2047, (
    f"LDGSTS gimm12 overflow: CHUNK={CHUNK}, M={M}"
)

# Register map (strictly R0..R59; R60+ never written; .regcount 64)
#   R0      : scratch / zero
#   R1      : LDSA_B
#   R2      : WB_
#   R3      : WA_
#   R4      : SH_REG (loop-invariant)
#   R5      : KINV (loop-invariant, bank 1)
#   R6      : ONES (loop-invariant, bank 2)
#   R7      : BIAS (loop-invariant, bank 3)
#   R8      : F1
#   R9      : F2
#   R10     : GDST
#   R11     : LDSB_B
#   R12:13  : GB (mod3=0)
#   R14     : ABASE
#   R15..18 : W0..W3 (w7, w6, w5, w4 -> HD2)
#   R19     : SH10_REG (loop-invariant)
#   R20     : WC_
#   R21     : LDSC_B
#   R22     : F3
#   R23     : MID_R
#   R24:25  : HD1
#   R26:27  : HD2
#   R28..43 : ACC (16 regs: t0n0=28..31, t0n1=32..35, t1n0=36..39, t1n1=40..43)
#   R44     : KBIAS (loop-invariant, bank 0)
#   R45     : ADV (3 * slice_gb)
#   R46:47  : GB1 (mod3=1)
#   R48:49  : GB2 (mod3=2)
#   R50:51  : PBASE (A piece global base)
#   R52..55 : AFRAG (4 regs, aligned to 4 for LDS.128!)
#   R56..59 : prologue scratch, THEN W4..W7 (w3, w2, w1, w0 -> HD1) in K-loop!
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
_NACC = 16


def ch(t: int, f: int) -> int:
    return ACC0 + (t * 2 + f) * 4


# ---------------- emitter + exact SM120 silicon-floor dependency solver ----------------
L: list[str] = []


def E(s: str = "") -> None:
    L.append(s)


def I(txt: str, wait: str = "", rb: str = "-", wb: str = "-", y: bool = False, st: int = 1, cmt: str = "") -> None:
    assert 1 <= st <= 15, f"invalid stall {st} on {txt}"
    assert not (y and st >= 12), f"SM120 forbids Y=1 at stall>=12: {txt} S{st:02d}"
    w = "".join(str(i) if str(i) in wait else "-" for i in range(6))
    s = f"    [B{w}:R{rb}:W{wb}:{'Y' if y else '-'}:S{st:02d}] {txt} ;"
    if cmt:
        s += f"  // {cmt}"
    L.append(s)


# Exact SM120 silicon latency floors matching cubit's dep_latency_sm120.json
_SM120_LAT: dict[tuple[str, str], int] = {
    ("shf", "shf"): 4,
    ("shf", "sgxt"): 4,
    ("shf", "iadd3"): 4,
    ("shf", "lop3"): 4,
    ("shf", "prmt"): 4,
    ("shf", "imad"): 5,
    ("shf", "isetp"): 5,
    ("shf", "imad_wide"): 6,
    ("iadd3", "iadd3"): 4,
    ("iadd3", "lop3"): 4,
    ("iadd3", "shf"): 4,
    ("iadd3", "prmt"): 4,
    ("iadd3", "imad"): 5,
    ("iadd3", "imad_wide"): 5,
    ("iadd3", "isetp"): 5,
    ("iadd3", "mem"): 5,
    ("iadd3", "stg"): 5,
    ("iadd3", "sts"): 5,
    ("imad", "imad"): 4,
    ("imad", "imad_wide"): 4,
    ("imad", "iadd3"): 5,
    ("imad", "shf"): 5,
    ("imad", "lop3"): 5,
    ("imad", "prmt"): 5,
    ("imad", "isetp"): 5,
    ("imad", "sts"): 5,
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


_cyc = [0]
_wcyc: dict[object, tuple[int, str]] = {}


def _need(srcs, ckind, wcyc, guard_p=None):
    m = 0
    for r in srcs:
        if r in wcyc:
            wc, pk = wcyc[r]
            m = max(m, wc + _edge_lat(pk, ckind))
    if guard_p is not None and guard_p in wcyc:
        wc, pk = wcyc[guard_p]
        m = max(m, wc + _edge_lat(pk, "guard"))
    return m


def _pre(items):
    items = [list(x) for x in items]
    for _ in range(500):
        wcyc = dict(_wcyc)
        cyc = _cyc[0]
        moved = False
        for k, (txt, dsts, srcs, kind, wait, rb, wb, y, st, guard_p, cmt) in enumerate(items):
            need = _need(srcs, kind, wcyc, guard_p=guard_p)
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


def emit(items) -> None:
    if not items:
        return
    for txt, dsts, srcs, kind, wait, rb, wb, y, st, guard_p, cmt in _pre(items):
        need = _need(srcs, kind, _wcyc, guard_p=guard_p)
        assert need <= _cyc[0], f"scoreboard: {txt} @ {_cyc[0]} < {need}"
        for r in dsts:
            _wcyc[r] = (_cyc[0], kind)
        I(txt, wait=wait, rb=rb, wb=wb, y=y, st=st, cmt=cmt)
        _cyc[0] += st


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


def ru(reg_str: str, enable: bool = True) -> str:
    return f"{reg_str}.reuse" if (USE_REUSE and enable) else reg_str


# ---------------- barrier & ring helpers ----------------
def slot_of(i: int) -> int:
    return i % RING_DEPTH


def ring_bar(i: int) -> int:
    return 2 + slot_of(i)  # R=2 -> B2,B3; R=3 -> B2,B3,B4


def base_pair(i: int) -> int:
    return (GB, GB1, GB2)[i % 3]


def ldgsts_slice_items(i: int, cmt: str = "", advance: bool = False):
    b = base_pair(i)
    o = []
    if advance:
        o.append(it(
            f"IMAD.WIDE.U32 R{b}, R{ADV}, 0x1, R{b}",
            dsts=(b, b + 1), srcs=(b, b + 1, ADV), kind="imad_wide",
            cmt=f"advance base mod3={i % 3} by 3 slices",
        ))
    o.append(it(
        f"LDGSTS.E.BYPASS.128 [R{GDST}+{slot_of(i) * SLOT_B:#x}], desc[UR6][R{b}.64]",
        srcs=(b, b + 1, GDST, "UR6", "UR7"), kind="mem", wb=str(ring_bar(i)), minst=1,
        cmt=f"stage slice {i} -> slot {slot_of(i)} (L2EF UR6, W{ring_bar(i)}){cmt}",
    ))
    return o


def aldg_items(i: int):
    # Wait on B0+B1 (piece1 + piece0 LDGSTS.E) and set B0 for HMMA — 0 recycle-stale!
    return [it(
        f"LDS.128 R{AFRAG}, [R{ABASE}+{(i & 1) * 512:#x}]",
        dsts=(AFRAG, AFRAG + 1, AFRAG + 2, AFRAG + 3),
        srcs=(ABASE,), kind="mem", wait="01", wb="0", minst=1,
        cmt=f"A-frag slice {i}: region {i & 1}",
    )]


def apieces_items(i: int):
    reg = (i & 1) * 512
    # Distinct barriers B1 (piece0) and B0 (piece1) — 0 recycle-stale!
    if M == 16:
        return [
            it(f"LDGSTS.E.64 [R{ABASE}+{reg:#x}], desc[UR4][R{PBASE}.64+{i * 64:#x}]",
               srcs=(PBASE, PBASE + 1, ABASE), kind="mem", wb="1", minst=1, cmt=f"piece0 slice {i}"),
            it(f"LDGSTS.E.64 [R{ABASE}+{reg + 8:#x}], desc[UR4][R{PBASE}.64+{i * 64 + 32:#x}]",
               srcs=(PBASE, PBASE + 1, ABASE), kind="mem", wb="0", minst=1, cmt=f"piece1 slice {i}"),
        ]
    return [
        it(f"LDGSTS.E [R{ABASE}+{reg:#x}], desc[UR4][R{PBASE}.64+{i * 32:#x}]",
           srcs=(PBASE, PBASE + 1, ABASE), kind="mem", wb="1", minst=1, cmt=f"a01 slice {i}"),
        it(f"LDGSTS.E [R{ABASE}+{reg + 8:#x}], desc[UR4][R{PBASE}.64+{i * 32 + 16:#x}]",
           srcs=(PBASE, PBASE + 1, ABASE), kind="mem", wb="0", minst=1, cmt=f"a23 slice {i}"),
    ]


def lds_pair_items(j: int):
    i, t = divmod(j, WNT)
    off = slot_of(i) * SLOT_B + t * TWORDS * 4
    w = str(ring_bar(i)) if t == 0 else ""
    if RING_DEPTH == 3:
        return [
            it(f"LDS R{WB_}, [R{LDSB_B}+{off:#x}]", dsts=(WB_,), srcs=(LDSB_B,),
               kind="mem", wait=w, wb="5", minst=1, cmt=f"b j={j}"),
            it(f"LDS R{WA_}, [R{LDSA_B}+{off:#x}]", dsts=(WA_,), srcs=(LDSA_B,),
               kind="mem", wb="5", minst=1, cmt=f"a j={j}"),
        ]
    return [
        it(f"LDS R{WB_}, [R{LDSB_B}+{off:#x}]", dsts=(WB_,), srcs=(LDSB_B,),
           kind="mem", wait=w, wb="4", minst=1, cmt=f"b j={j}"),
        it(f"LDS R{WA_}, [R{LDSA_B}+{off:#x}]", dsts=(WA_,), srcs=(LDSA_B,),
           kind="mem", wb="5", minst=1, cmt=f"a j={j}"),
    ]


def lds_extra_items(j: int):
    i, t = divmod(j, WNT)
    off = slot_of(i) * SLOT_B + t * TWORDS * 4
    if RING_DEPTH == 3:
        return [it(f"LDS R{WC_}, [R{LDSC_B}+{off:#x}]", dsts=(WC_,), srcs=(LDSC_B,),
                   kind="mem", wb="5", minst=1, cmt=f"c j={j}")]
    return [it(f"LDS R{WC_}, [R{LDSC_B}+{off:#x}]", dsts=(WC_,), srcs=(LDSC_B,),
               kind="mem", wait="4", wb="4", minst=1, cmt=f"c j={j}")]


def tile_body_items(j: int, ald, nxt, pre, nxt2, apc):
    """8-way interleaved K=7 MUL1 dequant + HMMA schedule (near-zero ALU RAW stalls!).

    Weight mapping:
      W0_=w7 (F3+0),  W1_=w6 (F3+7),  W2_=w5 (F3+14), W3_=w4 (F2+0)   -> HD2 = (w4:w5, w6:w7)
      W4_=w3 (F2+7),  W5_=w2 (F2+14), W6_=w1 (F1+0),  W7_=w0 (F1+7)   -> HD1 = (w0:w1, w2:w3)
    """
    t = j % WNT
    fw = "5" if RING_DEPTH == 3 else "45"
    hmma_w = "0" if t == 0 else ""
    o = []

    # 1. Load A-frag on t==0
    o.extend(ald)

    # 2. Funnel part 1 (consumes WA_, WB_, WC_ -> all 3 dead after f1!)
    #    Y=1 on f3 activates SH_REG.reuse in Blackwell RFC (Note #011)!
    o.append(it(f"SHF.R.U64 R{F3}, R{WC_}, {ru(f'R{SH_REG}')}, R{WB_}", dsts=(F3,),
                srcs=(WC_, WB_, SH_REG), kind="shf", wait=fw, y=USE_REUSE, cmt="f3 -> w7,w6,w5"))
    o.append(it(f"SHF.R.U64 R{MID_R}, R{WB_}, R{SH_REG}, R{WA_}", dsts=(MID_R,),
                srcs=(WB_, WA_, SH_REG), kind="shf", cmt="mid"))
    o.append(it(f"SHF.R.U64 R{F1}, R{WB_}, R{SH10_REG}, R{WA_}", dsts=(F1,),
                srcs=(WB_, WA_, SH10_REG), kind="shf", cmt="f1 -> w1,w0"))

    # 3. Interleave nxt (LDS WB, WA for j+1) and pre (LDGSTS slice i+R) RIGHT HERE!
    #    Hides 4-cycle MID_R -> f2 latency AND starts next tile's SMEM/GDDR loads earlier!
    o.extend(nxt)
    o.extend(pre)

    # 4. Funnel part 2: f2 = (mid:f3) >> 21 (MID_R and F3 are already ready!)
    o.append(it(f"SHF.R.U64 R{F2}, R{F3}, 0x15, R{MID_R}", dsts=(F2,),
                srcs=(F3, MID_R), kind="shf", cmt="f2 -> w4,w3,w2"))

    # 5. Extract shifts for F3 (ready!) and F1 (ready!), then F2 (ready after 4 ops = 4c!)
    o.append(it(f"SHF.R.U32.HI R{W1_}, RZ, 0x7, R{F3}", dsts=(W1_,), srcs=(F3,), kind="shf", cmt="w6 sh"))
    o.append(it(f"SHF.R.U32.HI R{W2_}, RZ, 0xe, R{F3}", dsts=(W2_,), srcs=(F3,), kind="shf", cmt="w5 sh"))
    o.append(it(f"SHF.R.U32.HI R{W7_}, RZ, 0x7, R{F1}", dsts=(W7_,), srcs=(F1,), kind="shf", cmt="w0 sh"))
    o.append(it(f"SGXT.U32 R{W0_}, R{F3}, 0x10", dsts=(W0_,), srcs=(F3,), kind="sgxt", cmt="w7"))
    o.append(it(f"SGXT.U32 R{W6_}, R{F1}, 0x10", dsts=(W6_,), srcs=(F1,), kind="sgxt", cmt="w1"))
    # F2 is now >= 4c past f2 -> shift w3, w2 and mask w4 with ZERO stalls!
    o.append(it(f"SHF.R.U32.HI R{W4_}, RZ, 0x7, R{F2}", dsts=(W4_,), srcs=(F2,), kind="shf", cmt="w3 sh"))
    o.append(it(f"SHF.R.U32.HI R{W5_}, RZ, 0xe, R{F2}", dsts=(W5_,), srcs=(F2,), kind="shf", cmt="w2 sh"))
    o.append(it(f"SGXT.U32 R{W3_}, R{F2}, 0x10", dsts=(W3_,), srcs=(F2,), kind="sgxt", cmt="w4"))
    # W1_, W2_, W7_ are now >= 4c past their SHF!
    o.append(it(f"SGXT.U32 R{W1_}, R{W1_}, 0x10", dsts=(W1_,), srcs=(W1_,), kind="sgxt", cmt="w6"))
    o.append(it(f"SGXT.U32 R{W2_}, R{W2_}, 0x10", dsts=(W2_,), srcs=(W2_,), kind="sgxt", cmt="w5"))
    o.append(it(f"SGXT.U32 R{W7_}, R{W7_}, 0x10", dsts=(W7_,), srcs=(W7_,), kind="sgxt", cmt="w0"))
    # Interleave nxt2 (LDS WC for j+1) while W4_/W5_ SHFs finish!
    o.extend(nxt2)
    o.append(it(f"SGXT.U32 R{W4_}, R{W4_}, 0x10", dsts=(W4_,), srcs=(W4_,), kind="sgxt", cmt="w3"))
    o.append(it(f"SGXT.U32 R{W5_}, R{W5_}, 0x10", dsts=(W5_,), srcs=(W5_,), kind="sgxt", cmt="w2"))

    # 6. Interleaved IMAD + IDP + PRMT + HFMA2 + HMMA:
    #    - Overlaps wave-0 (HD2: W0,W1,W3,W2) and wave-1 (HD1: W6,W7,W4,W5)
    #    - Keeps Port B (PRMT) <= 33% across ALL 8..32-op windows (0 S120-001!)
    #    - Keeps tile cycles ~58 cyc/tile (ZERO stalls on HD1/HMMA!)
    #    W0=w7, W1=w6, W2=w5, W3=w4 -> HD2+1=(w6,w7), HD2=(w4,w5)
    #    W4=w3, W5=w2, W6=w1, W7=w0 -> HD1+1=(w2,w3), HD1=(w0,w1)
    imad_order = (W0_, W1_, W3_, W2_, W6_, W7_, W4_, W5_)
    for r in imad_order:
        o.append(it(f"IMAD R{r}, R{r}, {MUL1:#x}, RZ", dsts=(r,), srcs=(r,), kind="imad"))

    # Emit IDPs 0..5 (W0,W1,W3,W2,W6,W7), then interleave PRMTs with 3+ non-Port-B ops between them:
    #   PRMT #1 (HD2+1) after IDP 5  -> +3 ops -> PRMT #2 (HD2) -> +3 ops -> PRMT #3 (HD1) -> +3 ops -> PRMT #4 (HD1+1)
    #   Span of 4 PRMTs >= 13 instructions -> max Port B share = 4/13 = 30.8% <= 33% (0 S120-001)!
    for idx in range(6):
        r = imad_order[idx]
        o.append(it(
            f"IDP.4A.U8.U8 R{r}, R{r}, {ru(f'R{ONES}', True)}, {ru(f'R{BIAS}', True)}",
            dsts=(r,), srcs=(r, ONES, BIAS), kind="idp", y=USE_REUSE,
        ))
    # PRMT #1: HD2+1 = (W1, W0) — W1 finished at IDP 1 (5 ops ago -> only 1c or 0c stall!)
    o.append(it(f"PRMT R{HD2 + 1}, R{W1_}, 0x5410, R{W0_}", dsts=(HD2 + 1,), srcs=(W1_, W0_), kind="prmt"))
    # IDP 6 (W4) and IDP 7 (W5) — last two IDPs
    o.append(it(
        f"IDP.4A.U8.U8 R{W4_}, R{W4_}, {ru(f'R{ONES}', True)}, {ru(f'R{BIAS}', True)}",
        dsts=(W4_,), srcs=(W4_, ONES, BIAS), kind="idp", y=USE_REUSE,
    ))
    o.append(it(
        f"IDP.4A.U8.U8 R{W5_}, R{W5_}, R{ONES}, R{BIAS}",
        dsts=(W5_,), srcs=(W5_, ONES, BIAS), kind="idp",
    ))
    # PRMT #2: HD2 = (W3, W2) — W2 finished at IDP 3 (>= 6c ago!)
    o.append(it(f"PRMT R{HD2}, R{W3_}, 0x5410, R{W2_}", dsts=(HD2,), srcs=(W3_, W2_), kind="prmt"))
    # HFMA2 HD2+1 (>= 6c after PRMT #1!)
    o.append(it(
        f"HFMA2 R{HD2 + 1}, R{HD2 + 1}, {ru(f'R{KINV}', True)}, {ru(f'R{KBIAS}', True)}",
        dsts=(HD2 + 1,), srcs=(HD2 + 1, KINV, KBIAS), kind="hfma2", y=USE_REUSE,
    ))
    # PRMT #3: HD1 = (W7, W6) — W7 finished at IDP 5 (>= 6c ago!)
    o.append(it(f"PRMT R{HD1}, R{W7_}, 0x5410, R{W6_}", dsts=(HD1,), srcs=(W7_, W6_), kind="prmt"))
    # HFMA2 HD2
    o.append(it(
        f"HFMA2 R{HD2}, R{HD2}, {ru(f'R{KINV}', True)}, {ru(f'R{KBIAS}', True)}",
        dsts=(HD2,), srcs=(HD2, KINV, KBIAS), kind="hfma2", y=USE_REUSE,
    ))
    # PRMT #4: HD1+1 = (W5, W4) — W5 finished at IDP 7 (>= 6c ago!)
    o.append(it(f"PRMT R{HD1 + 1}, R{W5_}, 0x5410, R{W4_}", dsts=(HD1 + 1,), srcs=(W5_, W4_), kind="prmt"))
    # HFMA2 HD1 + HFMA2 HD1+1
    o.append(it(
        f"HFMA2 R{HD1}, R{HD1}, {ru(f'R{KINV}', True)}, {ru(f'R{KBIAS}', True)}",
        dsts=(HD1,), srcs=(HD1, KINV, KBIAS), kind="hfma2", y=USE_REUSE,
    ))
    o.append(it(
        f"HFMA2 R{HD1 + 1}, R{HD1 + 1}, R{KINV}, R{KBIAS}",
        dsts=(HD1 + 1,), srcs=(HD1 + 1, KINV, KBIAS), kind="hfma2",
    ))
    # Both HMMA.16816.F32 (Y=1, S02); HMMA waits B0 BEFORE apc re-arms B1/B0 -> 0 recycle-stale!
    o.append(it(
        f"HMMA.16816.F32 R{ch(t, 1)}, R{AFRAG}, R{HD2}, R{ch(t, 1)}",
        dsts=tuple(range(ch(t, 1), ch(t, 1) + 4)),
        srcs=(AFRAG, AFRAG + 1, AFRAG + 2, AFRAG + 3, HD2, HD2 + 1) + tuple(range(ch(t, 1), ch(t, 1) + 4)),
        kind="hmma", wait=hmma_w, y=HMMA_Y1, minst=HSI, cmt=f"HMMA n8-15 t={t}",
    ))
    o.append(it(
        f"HMMA.16816.F32 R{ch(t, 0)}, R{AFRAG}, R{HD1}, R{ch(t, 0)}",
        dsts=tuple(range(ch(t, 0), ch(t, 0) + 4)),
        srcs=(AFRAG, AFRAG + 1, AFRAG + 2, AFRAG + 3, HD1, HD1 + 1) + tuple(range(ch(t, 0), ch(t, 0) + 4)),
        kind="hmma", y=HMMA_Y1, minst=HSI, cmt=f"HMMA n0-7 t={t}",
    ))
    o.extend(apc)
    return o


# ---------------- emit kernel ----------------
E(f"// {ENTRY} — SM120 direct SASS L2::evict_first EXL3 MUL1 K=7 Split-K canon (8-way interleaved)")
E(f"// M={M}, K={KDIM}, SK={SK}, WK={WK} ({THREADS}t), CHUNK={CHUNK}, RING={RING_DEPTH}, "
  f"OUT_FP32={OUT_FP32}, PDL={PDL}, smem={SMEM} B, .regcount 64")
E(f".entry {ENTRY}")
E("    .reg R0-R63")
E("    .regcount 64")
E("    .bar B0-B0")
E("    .param u64 d_desc")
E(f"    .shared .align 16 smem[{SMEM}]")
E()

E("    // ---- Phase 1 (Pre-ACQBULK): UR4/UR6(L2EF), d_desc[ctaid], early weight LDGSTS preload! ----")
pro1 = [
    it("UMOV UR6, URZ", dsts=("UR6",), kind="umov", cmt="L2::evict_first lo"),
    it("UMOV UR7, 0x12f00000", dsts=("UR7",), srcs=("UR6",), kind="umov", cmt="L2::evict_first hi"),
    it("LDCU.64 UR4, c[0x0][0x358]", dsts=("UR4", "UR5"), kind="mem", wb="1"),
    it("LDCU.64 UR8, c[0x0][0x380]", dsts=("UR8", "UR9"), kind="mem", wb="1", minst=2, cmt="d_desc uniform"),
    it("S2UR UR10, SR_CTAID.X", dsts=("UR10",), kind="mem", wb="0", cmt="ctaid uniform"),
    it("S2R R58, SR_TID.X", dsts=(58,), kind="mem", wb="5", cmt="tid"),
    it("UIMAD.WIDE.U32 UR12, UR10, 0x20, UR8", dsts=("UR12", "UR13"), srcs=("UR8", "UR9", "UR10"),
       kind="uimad", wait="01", cmt="UR12:13 = &d_desc[ctaid]"),
    it("SHF.R.U32.HI R56, RZ, 0x5, R58", dsts=(56,), srcs=(58,), kind="shf", wait="5", cmt="warp"),
    it("SGXT.U32 R57, R58, 0x5", dsts=(57,), srcs=(58,), kind="sgxt", cmt="lane = tid & 31"),
    it("MOV.64 R12, UR12", dsts=(12, 13), srcs=("UR12", "UR13"), kind="mov64", cmt="&d_desc[ctaid]"),
    it("LDG.E.128 R32, desc[UR4][R12.64+0x0]", dsts=(32, 33, 34, 35), srcs=(12, 13, "UR4", "UR5"),
       kind="mem", wb="2", cmt="R32:33=tr_group_ptr, R34:35=a_ptr"),
    it("LDG.E.128 R36, desc[UR4][R12.64+0x10]", dsts=(36, 37, 38, 39), srcs=(12, 13, "UR4", "UR5"),
       kind="mem", wb="3", cmt="R36:37=c_group_ptr, R38=slice_gb, R39=out_stride"),
    it(f"ISETP.LT.AND P4, PT, R57, {NDATA:#x}, PT", dsts=("P4",), srcs=(57,), kind="isetp", cmt=f"P4: lane<{NDATA}"),
    it(f"IMAD R0, R56, {WSTRIDE:#x}, RZ", dsts=(0,), srcs=(56,), kind="imad", cmt="warp*WSTRIDE"),
    it(f"IMAD R58, R56, {CHUNK:#x}, RZ", dsts=(58,), srcs=(56,), kind="imad", cmt=f"warp*{CHUNK}"),
    it("SHF.L.U32 R1, R57, 0x4, RZ", dsts=(1,), srcs=(57,), kind="shf", cmt="lane*16"),
    it(f"IADD3 R59, PT, PT, R0, {RING_OFF:#x}, RZ", dsts=(59,), srcs=(0,), kind="iadd3", cmt="R59 = warp ring base"),
    it(f"IADD3 R{GDST}, PT, PT, R1, R59, RZ", dsts=(GDST,), srcs=(1, 59), kind="iadd3", cmt="R10 = LDGSTS dst"),
    it(f"@!P4 IADD3 R1, PT, PT, R1, {-DUPW * 4:#x}, RZ", dsts=(1,), srcs=(1,), kind="iadd3",
       guard_p="P4", cmt="lanes 28..31 step back 64 B"),
    it("IMAD R0, R58, R38, RZ", dsts=(0,), srcs=(58, 38), kind="imad", wait="3", cmt="warp*CHUNK*slice_gb"),
    it("SHF.L.U32 R15, R38, 0x1, RZ", dsts=(15,), srcs=(38,), kind="shf", cmt="2 * slice_gb"),
    it(f"IMAD R{ADV}, R38, 0x3, RZ", dsts=(ADV,), srcs=(38,), kind="imad", cmt="R45 = 3 * slice_gb"),
    it("IADD3 R0, PT, PT, R0, R1, RZ", dsts=(0,), srcs=(0, 1), kind="iadd3", cmt="off slice 0"),
    it("IADD3 R1, PT, PT, R0, R38, RZ", dsts=(1,), srcs=(0, 38), kind="iadd3", cmt="off slice 1"),
    it("IADD3 R15, PT, PT, R0, R15, RZ", dsts=(15,), srcs=(0, 15), kind="iadd3", cmt="off slice 2"),
    it(f"IMAD.WIDE.U32 R{GB}, R0, 0x1, R32", dsts=(GB, GB + 1), srcs=(0, 32, 33),
       kind="imad_wide", wait="2", cmt="R12:13 = slice 0"),
    it(f"IMAD.WIDE.U32 R{GB1}, R1, 0x1, R32", dsts=(GB1, GB1 + 1), srcs=(1, 32, 33),
       kind="imad_wide", cmt="R46:47 = slice 1"),
    it(f"IMAD.WIDE.U32 R{GB2}, R15, 0x1, R32", dsts=(GB2, GB2 + 1), srcs=(15, 32, 33),
       kind="imad_wide", cmt="R48:49 = slice 2"),
]
for s in range(RING_DEPTH):
    pro1.extend(ldgsts_slice_items(s, cmt=" EARLY_PRELOAD"))
emit(pro1)

E("    // ---- Phase 2 (Still Pre-ACQBULK, hidden behind cold GDDR7 weight preload!): LDS/A/ACC setup ----")
pro2 = [
    it("R2UR UR14, R36", dsts=("UR14",), srcs=(36,), kind="r2ur", cmt="cache c_group_ptr lo"),
    it("R2UR UR15, R37", dsts=("UR15",), srcs=(37,), kind="r2ur", cmt="cache c_group_ptr hi"),
    it("R2UR UR16, R39", dsts=("UR16",), srcs=(39,), kind="r2ur", cmt="cache out_stride"),
    it("IMAD R15, R57, 0x38, RZ", dsts=(15,), srcs=(57,), kind="imad", cmt="56*lane"),
    it("IADD3 R1, PT, PT, R57, 0x1, RZ", dsts=(1,), srcs=(57,), kind="iadd3", cmt="lane+1"),
    it("SHF.R.U32.HI R18, RZ, 0x2, R57", dsts=(18,), srcs=(57,), kind="shf", cmt="r = lane>>2"),
    it("SGXT.U32 R16, R57, 0x2", dsts=(16,), srcs=(57,), kind="sgxt", cmt="cq = lane&3"),
    it("IADD3 R15, PT, PT, R15, 0x6f7, RZ", dsts=(15,), srcs=(15,), kind="iadd3", cmt="56*lane + 1783"),
    it("SGXT.U32 R1, R1, 0x2", dsts=(1,), srcs=(1,), kind="sgxt", cmt="(lane+1)&3"),
    it(f"IMAD R17, R18, {KDIM * (4 if M == 16 else 2):#x}, RZ", dsts=(17,), srcs=(18,), kind="imad"),
    it(f"IMAD R{ABASE}, R56, {APAD_W:#x}, RZ", dsts=(ABASE,), srcs=(56,), kind="imad"),
    it("SHF.R.U32.HI R11, RZ, 0x5, R15", dsts=(11,), srcs=(15,), kind="shf", cmt="i0"),
    it(f"IMAD R17, R56, {CHUNK * _PIECE_STEP:#x}, R17", dsts=(17,), srcs=(56, 17), kind="imad"),
    it(f"SHF.L.U32 R{SH_REG}, R1, 0x3, RZ", dsts=(SH_REG,), srcs=(1,), kind="shf", cmt="sh"),
    it(f"IMAD R{ABASE}, R18, 0x40, R{ABASE}", dsts=(ABASE,), srcs=(18, ABASE), kind="imad"),
    it("ISETP.GE.AND P3, PT, R11, 0x38, PT", dsts=("P3",), srcs=(11,), kind="isetp", cmt="i0 >= 56?"),
    it(f"IMAD R17, R16, {8 if M == 16 else 4:#x}, R17", dsts=(17,), srcs=(16, 17), kind="imad"),
    it(f"IMAD R{ABASE}, R16, 0x10, R{ABASE}", dsts=(ABASE,), srcs=(16, ABASE), kind="imad"),
    it(f"IADD3 R{SH10_REG}, PT, PT, R{SH_REG}, 0xa, RZ", dsts=(SH10_REG,), srcs=(SH_REG,), kind="iadd3", cmt="sh+10"),
    it(f"IMAD.WIDE.U32 R{PBASE}, R17, 0x1, R34", dsts=(PBASE, PBASE + 1), srcs=(17, 34, 35),
       kind="imad_wide", cmt="R50:51 = A piece base"),
    it(f"IADD3 R{ABASE}, PT, PT, R{ABASE}, {A_OFF:#x}, RZ", dsts=(ABASE,), srcs=(ABASE,), kind="iadd3", cmt="R14 = ABASE"),
    it(f"MOV R{ONES}, 0x01010101", dsts=(ONES,), kind="mov"),
    it(f"MOV R{BIAS}, 0x6400", dsts=(BIAS,), kind="mov"),
    it(f"MOV R{KINV}, 0x1eee1eee", dsts=(KINV,), kind="mov"),
    it(f"MOV R{KBIAS}, 0xc931c931", dsts=(KBIAS,), kind="mov"),
    it("@P3 IADD3 R11, PT, PT, R11, -0x38, RZ", dsts=(11,), srcs=(11,), kind="iadd3", guard_p="P3", cmt="idx0"),
    it("ISETP.EQ.AND P2, PT, R11, 0x37, PT", dsts=("P2",), srcs=(11,), kind="isetp", cmt="idx0 == 55?"),
]
# Zero accumulators R28..R43 right here while P2 resolves (16 ops > 13c guard latency!)
for r in range(ACC0, ACC0 + _NACC):
    pro2.append(it(f"MOV R{r}, RZ", dsts=(r,), kind="mov"))
pro2 += [
    it("IADD3 R2, PT, PT, R11, 0x1, RZ", dsts=(2,), srcs=(11,), kind="iadd3", cmt="idx1"),
    it(f"IADD3 R{LDSC_B}, PT, PT, R11, 0x2, RZ", dsts=(LDSC_B,), srcs=(11,), kind="iadd3", cmt="idx2"),
    it("@P2 MOV R2, RZ", dsts=(2,), srcs=(), kind="mov", guard_p="P2", cmt="lane 0: idx1=0"),
    it(f"@P2 MOV R{LDSC_B}, 0x1", dsts=(LDSC_B,), srcs=(), kind="mov", guard_p="P2", cmt="lane 0: idx2=1"),
    it(f"SHF.L.U32 R{LDSA_B}, R11, 0x2, RZ", dsts=(LDSA_B,), srcs=(11,), kind="shf"),
    it(f"SHF.L.U32 R{LDSB_B}, R2, 0x2, RZ", dsts=(LDSB_B,), srcs=(2,), kind="shf"),
    it(f"SHF.L.U32 R{LDSC_B}, R{LDSC_B}, 0x2, RZ", dsts=(LDSC_B,), srcs=(LDSC_B,), kind="shf"),
    it(f"IADD3 R{LDSA_B}, PT, PT, R{LDSA_B}, R59, RZ", dsts=(LDSA_B,), srcs=(LDSA_B, 59), kind="iadd3"),
    it(f"IADD3 R{LDSB_B}, PT, PT, R{LDSB_B}, R59, RZ", dsts=(LDSB_B,), srcs=(LDSB_B, 59), kind="iadd3"),
    it(f"IADD3 R{LDSC_B}, PT, PT, R{LDSC_B}, R59, RZ", dsts=(LDSC_B,), srcs=(LDSC_B, 59), kind="iadd3"),
]
if M == 8:
    # Fast disjoint 32-bit zeroing of unused upper-8-row slots (+0x4, +0xc, +0x204, +0x20c):
    # Never overlaps LDGSTS at +0x0/+0x8/+0x200/+0x208 -> eliminates 2x serial LDS drain (~60 cycles saved)!
    pro2.append(it(f"STS [R{ABASE}+0x4], RZ", srcs=(ABASE,), kind="sts"))
    pro2.append(it(f"STS [R{ABASE}+0xc], RZ", srcs=(ABASE,), kind="sts"))
    pro2.append(it(f"STS [R{ABASE}+0x204], RZ", srcs=(ABASE,), kind="sts"))
    pro2.append(it(f"STS [R{ABASE}+0x20c], RZ", srcs=(ABASE,), kind="sts"))
emit(pro2)

if PDL != 0:
    E()
    E(f"    // ---- PDL ACQBULK: wait for stage_in to finish writing a_had (PDL={PDL}) ----")
    emit([it("ACQBULK", kind="mem", minst=4, cmt="griddepcontrol.wait")])
    if PDL == 2:
        emit([it("PREEXIT", kind="mem", minst=4, cmt="griddepcontrol.launch_dependents (early)")])

E()
E("    // ---- Post-ACQBULK: load first A piece + first weight tile LDS ----")
_loop0 = _cyc[0]
emit(apieces_items(0) + lds_pair_items(0) + lds_extra_items(0))
E()

for j in range(NT):
    i, t = divmod(j, WNT)
    if t == 0:
        E(f"    // ======== k-slice i={i} ========")
    ald = aldg_items(i) if t == 0 else []
    nxt = lds_pair_items(j + 1) if j + 1 < NT else []
    pre = (
        ldgsts_slice_items(i + RING_DEPTH, advance=(i + RING_DEPTH >= 3))
        if (t == WNT - 1 and i + RING_DEPTH < CHUNK)
        else []
    )
    apc = apieces_items(i + 1) if (t == 0 and i + 1 < CHUNK) else []
    nxt2 = lds_extra_items(j + 1) if j + 1 < NT else []
    emit(tile_body_items(j, ald, nxt, pre, nxt2, apc))
    if t == WNT - 1:
        E()

_loop_cy = _cyc[0] - _loop0

# ---------------- Epilogue: fold -> BAR.SYNC -> pipelined batched LDS tree-reduce -> STG ----------------
E("    // ======== fold C-reg (fp32) -> sh_red ========")
epi_fold = [
    it("S2R R20, SR_TID.X", dsts=(20,), kind="mem", wb="1"),
    it("SHF.R.U32.HI R21, RZ, 0x5, R20", dsts=(21,), srcs=(20,), kind="shf", wait="1", cmt="warp"),
    it("SGXT.U32 R0, R20, 0x2", dsts=(0,), srcs=(20,), kind="sgxt", cmt="lane & 3"),
    it("SGXT.U32 R3, R20, 0x5", dsts=(3,), srcs=(20,), kind="sgxt", cmt="lane"),
    it(f"IMAD R2, R21, {M_RED * COLS * 4:#x}, RZ", dsts=(2,), srcs=(21,), kind="imad"),
    it("SHF.R.U32.HI R3, RZ, 0x2, R3", dsts=(3,), srcs=(3,), kind="shf", cmt="grp = lane>>2"),
    it("SHF.L.U32 R0, R0, 0x3, RZ", dsts=(0,), srcs=(0,), kind="shf", cmt="(lane&3)*8"),
    it(f"IMAD R2, R3, {COLS * 4:#x}, R2", dsts=(2,), srcs=(3, 2), kind="imad"),
    it("IADD3 R2, PT, PT, R2, R0, RZ", dsts=(2,), srcs=(2, 0), kind="iadd3"),
]
if PDL == 1:
    epi_fold.append(it("PREEXIT", kind="mem", minst=4, cmt="griddepcontrol.launch_dependents (after K-loop)"))

for t in range(WNT):
    for f in range(2):
        r0 = ch(t, f)
        epi_fold.append(it(
            f"STS.64 [R2+{(t * 16 + f * 8) * 4:#x}], R{r0}",
            srcs=(2, r0, r0 + 1), kind="sts", rb="3", minst=2,
        ))
if M == 16:
    for t in range(WNT):
        for f in range(2):
            r0 = ch(t, f) + 2
            epi_fold.append(it(
                f"STS.64 [R2+{A_OFF + (t * 16 + f * 8) * 4:#x}], R{r0}",
                srcs=(2, r0, r0 + 1), kind="sts", rb="3", minst=2,
            ))

_NWR = (M_RED * COLS + 31) // 32  # 8 warps for 256 elements
if WK > _NWR:
    epi_fold.append(it(f"ISETP.GT.AND P3, PT, R21, {_NWR - 1:#x}, PT", dsts=("P3",), srcs=(21,), kind="isetp"))
epi_fold.append(it("MOV R0, RZ", dsts=(0,), kind="mov", wait="3", minst=2))
epi_fold.append(it("BAR.SYNC.DEFER_BLOCKING 0x0", kind="mem", y=True, minst=6))
if WK > _NWR:
    epi_fold.append(it("@P3 EXIT", kind="mem", guard_p="P3", minst=5))
emit(epi_fold)
E()

E("    // ======== pipelined batched LDS tree-reduce + direct store to c_buf ========")
epi_red = []

if WK == 4:
    # 4 distinct barriers B0..B3 for 4x LDS.64 -> 100% pipelined, 0 RAW/WAR/recycle-stale!
    epi_red += [
        it("SHF.L.U32 R23, R20, 0x3, RZ", dsts=(23,), srcs=(20,), kind="shf", cmt="tid * 8 B"),
        it("LDS.64 R24, [R23+0x0]", dsts=(24, 25), srcs=(23,), kind="mem", wb="0"),
        it("LDS.64 R26, [R23+0x400]", dsts=(26, 27), srcs=(23,), kind="mem", wb="1"),
        it("LDS.64 R28, [R23+0x800]", dsts=(28, 29), srcs=(23,), kind="mem", wb="2"),
        it("LDS.64 R30, [R23+0xc00]", dsts=(30, 31), srcs=(23,), kind="mem", wb="3"),
        it("MOV.64 R16, UR14", dsts=(16, 17), srcs=("UR14", "UR15"), kind="mov64", cmt="c_group_ptr"),
        it("MOV R19, UR16", dsts=(19,), srcs=("UR16",), kind="mov", cmt="out_stride"),
        it("SHF.R.U32.HI R21, RZ, 0x4, R20", dsts=(21,), srcs=(20,), kind="shf", cmt="r = tid>>4 (0..7)"),
        it("SGXT.U32 R4, R20, 0x4", dsts=(4,), srcs=(20,), kind="sgxt", cmt="p = tid&15 (0..15)"),
        it(f"SHF.L.U32 R4, R4, {3 if OUT_FP32 else 2:#x}, RZ", dsts=(4,), srcs=(4,), kind="shf", cmt="p * 2 * elemB"),
        it("IMAD R0, R21, R19, R4", dsts=(0,), srcs=(21, 19, 4), kind="imad"),
        it("IMAD.WIDE.U32 R16, R0, 0x1, R16", dsts=(16, 17), srcs=(0, 16, 17), kind="imad_wide"),
        it("FADD R24, R24, R26", dsts=(24,), srcs=(24, 26), kind="fadd", wait="01"),
        it("FADD R25, R25, R27", dsts=(25,), srcs=(25, 27), kind="fadd"),
        it("FADD R28, R28, R30", dsts=(28,), srcs=(28, 30), kind="fadd", wait="23"),
        it("FADD R29, R29, R31", dsts=(29,), srcs=(29, 31), kind="fadd"),
        it("FADD R24, R24, R28", dsts=(24,), srcs=(24, 28), kind="fadd"),
        it("FADD R25, R25, R29", dsts=(25,), srcs=(25, 29), kind="fadd"),
    ]
    if OUT_FP32:
        epi_red.append(it("STG.E.64 desc[UR4][R16.64], R24", srcs=(16, 17, 24, 25), kind="stg", rb="4"))
    else:
        epi_red.append(it("F2FP.F16.F32.PACK_AB R24, R25, R24", dsts=(24,), srcs=(24, 25), kind="f2f"))
        epi_red.append(it("STG.E desc[UR4][R16.64], R24", srcs=(16, 17, 24), kind="stg", rb="4"))
    if M == 16:
        epi_red += [
            it(f"LDS.64 R32, [R23+{A_OFF + 0x0:#x}]", dsts=(32, 33), srcs=(23,), kind="mem", wb="0"),
            it(f"LDS.64 R34, [R23+{A_OFF + 0x400:#x}]", dsts=(34, 35), srcs=(23,), kind="mem", wb="1"),
            it(f"LDS.64 R36, [R23+{A_OFF + 0x800:#x}]", dsts=(36, 37), srcs=(23,), kind="mem", wb="2"),
            it(f"LDS.64 R38, [R23+{A_OFF + 0xc00:#x}]", dsts=(38, 39), srcs=(23,), kind="mem", wb="3"),
            it("SHF.L.U32 R0, R19, 0x3, RZ", dsts=(0,), srcs=(19,), kind="shf", wait="4", cmt="8 * out_stride"),
            it("IMAD.WIDE.U32 R16, R0, 0x1, R16", dsts=(16, 17), srcs=(0, 16, 17), kind="imad_wide"),
            it("FADD R32, R32, R34", dsts=(32,), srcs=(32, 34), kind="fadd", wait="01"),
            it("FADD R33, R33, R35", dsts=(33,), srcs=(33, 35), kind="fadd"),
            it("FADD R36, R36, R38", dsts=(36,), srcs=(36, 38), kind="fadd", wait="23"),
            it("FADD R37, R37, R39", dsts=(37,), srcs=(37, 39), kind="fadd"),
            it("FADD R32, R32, R36", dsts=(32,), srcs=(32, 36), kind="fadd"),
            it("FADD R33, R33, R37", dsts=(33,), srcs=(33, 37), kind="fadd"),
        ]
        if OUT_FP32:
            epi_red.append(it("STG.E.64 desc[UR4][R16.64], R32", srcs=(16, 17, 32, 33), kind="stg", rb="4"))
        else:
            epi_red.append(it("F2FP.F16.F32.PACK_AB R32, R33, R32", dsts=(32,), srcs=(32, 33), kind="f2f"))
            epi_red.append(it("STG.E desc[UR4][R16.64], R32", srcs=(16, 17, 32), kind="stg", rb="4"))
    epi_red.append(it("MOV R0, RZ", dsts=(0,), kind="mov", wait="4", minst=2))
else:
    epi_red.append(it("SHF.L.U32 R23, R20, 0x2, RZ", dsts=(23,), srcs=(20,), kind="shf", cmt="tid * 4 B"))

    def emit_batch8_reduce(base_off: int, dst_reg: int, overlap_addr: bool = False):
        # 6 distinct barriers B0..B5 for w=0..5, wait B0+B1, cleanly reuse B0+B1 for w=6..7 -> 0 recycle-stale!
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
                it("MOV.64 R16, UR14", dsts=(16, 17), srcs=("UR14", "UR15"), kind="mov64", cmt="c_group_ptr"),
                it("MOV R19, UR16", dsts=(19,), srcs=("UR16",), kind="mov", cmt="out_stride"),
                it("SHF.R.U32.HI R21, RZ, 0x5, R20", dsts=(21,), srcs=(20,), kind="shf", cmt="r = tid>>5"),
                it("SGXT.U32 R4, R20, 0x5", dsts=(4,), srcs=(20,), kind="sgxt", cmt="c = tid&31"),
                it(f"SHF.L.U32 R4, R4, {2 if OUT_FP32 else 1:#x}, RZ", dsts=(4,), srcs=(4,), kind="shf", cmt="c*elemB"),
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

    epi_red += emit_batch8_reduce(0, 22, overlap_addr=True)
    if WK == 16:
        epi_red += emit_batch8_reduce(8 * 0x400, 32, overlap_addr=False)
        epi_red.append(it("FADD R22, R22, R32", dsts=(22,), srcs=(22, 32), kind="fadd"))
    if OUT_FP32:
        epi_red.append(it("STG.E desc[UR4][R16.64], R22", srcs=(16, 17, 22), kind="stg", rb="3"))
    else:
        epi_red.append(it("F2F.F16.F32 R22, R22", dsts=(22,), srcs=(22,), kind="f2f", wb="4"))
        epi_red.append(it("STG.E.U16 desc[UR4][R16.64], R22", srcs=(16, 17, 22), kind="stg", wait="4", rb="3"))

    if M == 16:
        epi_red.append(it("SHF.L.U32 R0, R19, 0x3, RZ", dsts=(0,), srcs=(19,), kind="shf", wait="3", cmt="8*out_stride"))
        epi_red.append(it("IMAD.WIDE.U32 R16, R0, 0x1, R16", dsts=(16, 17), srcs=(0, 16, 17), kind="imad_wide"))
        epi_red += emit_batch8_reduce(A_OFF, 22, overlap_addr=False)
        if WK == 16:
            epi_red += emit_batch8_reduce(A_OFF + 8 * 0x400, 32, overlap_addr=False)
            epi_red.append(it("FADD R22, R22, R32", dsts=(22,), srcs=(22, 32), kind="fadd"))
        if OUT_FP32:
            epi_red.append(it("STG.E desc[UR4][R16.64], R22", srcs=(16, 17, 22), kind="stg", rb="3"))
        else:
            epi_red.append(it("F2F.F16.F32 R22, R22", dsts=(22,), srcs=(22,), kind="f2f", wb="4"))
            epi_red.append(it("STG.E.U16 desc[UR4][R16.64], R22", srcs=(16, 17, 22), kind="stg", wait="4", rb="3"))

    epi_red.append(it("MOV R0, RZ", dsts=(0,), kind="mov", wait="3", minst=2))

epi_red += [
    it("EXIT", kind="mem", minst=5),
    it("BRA 0x0", kind="mem", minst=5),
]
emit(epi_red)
E(".endentry")

instr = [s.strip() for s in L if s.strip() and not s.strip().startswith(("//", "."))]
bad = [s for s in instr if not re.match(r"^(?:\w+:\s+)?\[B", s)]
assert not bad, f"unfrozen instructions ({len(bad)}): {bad[:3]}"
for s in instr:
    m = re.match(r"(?:\w+:\s+)?\[[^]]*\]\s+(?:@!?P\d\s+)?(\w[\w.]*)\s+(?:PT,\s*)?R(\d+)", s)
    if m and m.group(1) not in (
        "EXIT", "BRA", "BAR.SYNC.DEFER_BLOCKING", "STS.64", "STS.128",
        "STG.E", "STG.E.64", "STG.E.U16", "LDGSTS.E.64", "LDGSTS.E", "LDGSTS.E.BYPASS.128",
        "ACQBULK", "PREEXIT",
    ):
        assert int(m.group(2)) < 60, f"write to R>=60: {s}"

path = sys.argv[1] if len(sys.argv) > 1 else f"/tmp/{ENTRY}.sass"
open(path, "w").write("\n".join(L) + "\n")
print(
    f"wrote {path} ({len(instr)} instr, K=7 SplitK-8w L2EF, M={M}, K={KDIM}, SK={SK}, WK={WK}, "
    f"CHUNK={CHUNK}, R={RING_DEPTH}, FP32={OUT_FP32}, PDL={PDL}, smem={SMEM}, "
    f"HS=S{HS}, Y1={int(HMMA_Y1)}, {_loop_cy / NT:.1f} cyc/tile)"
)
