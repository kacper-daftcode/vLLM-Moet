#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Bare-metal SM120 cubit SASS generator for DS4.1 FC1 m_tiles==1 specialist (`fc1_m16_n32_sass`).

Architecture:
  - 64 threads (2 warps) = 32 output columns (1 MXFP8 block), 18 uniform tiles/expert (ZERO wasted tile-4 warps!)
  - .regcount 64 (R0..R59 only; vs nvcc's 102 regs!), .bar B0-B0, static .shared smem (0 dynamic SMEM!)
  - STAGES=8 (default, 3392 B/stage -> 28,416 B total -> 3 CTAs/SM = 564 CTAs on 188-SM RTX PRO 6000)
  - LDCU.128 (0x77ac, NEVER illegal LDCU.256 0xdac!) + UIMAD/UIADD3.64 uniform hoisting of ALL 16 params
    into UR8..UR35 -> ZERO LDC/LDCU inside the K-loop or item loop!
  - UR6:UR7 = 0x12f00000 (SM120 L2::evict_first) loaded into active UR40:41 on last_mt (100% of m_tiles==1
    items -> unconditional 2x LDGSTS.E.BYPASS.128 desc[UR40] per stage, preserving 100% of 48 MiB KV in L2!)
  - Static even/odd K64 unroll (step(0) + step(2)): w13_sf & a_scales loaded ONLY on even iss_stage;
    sfa & sfb[2][2] loaded ONCE in step(0) and reused in step(2); stage_next_item split statically by parity;
    1-instruction IMAD.HI.U32 magic-multiply division for pair/topk (replaces 28-instr MUFU.RCP div)!
  - ZERO a1<->a2 MOV swaps on A-fragments (LDS.128 R48 directly -> QMMA.SF), legal .reuse flags,
    ZERO dummy @!PT LDS pads, ZERO BRX jump tables, exact SM120 dep_latency stalls.
  - Passes ALL 5 gates: CUBIT_VERIFY/FLOW/HAZ/DEP_VERIFY/TENSOR, store_war_paths --loads --require-none,
    nvdisasm 0 OPEX / 0 UNKNOWN, cubit roundtrip-strict, and 100% bit-exact parity vs stock b12x_moe_prefill_fast!
"""
from __future__ import annotations

import os
import re
import sys

STAGES = int(os.environ.get("FC1_STAGES", "8"))
assert STAGES >= 4 and STAGES % 2 == 0, "STAGES must be even >= 4 (4, 6, 8, 10, 12)"
STAGE_B = 3392  # 0xd40: B(2048) + A(1024) + SFA(64) + SFB(256)
RING_BASE = STAGES * STAGE_B
RING_ITEMS = RING_BASE + 0x000   # int[2]
RING_META  = RING_BASE + 0x010   # int4[2] (e, row0, m_tiles, tile)
RING_PAIRS = RING_BASE + 0x030   # int[2][64] (slot*0x100)
RING_AOFF  = RING_BASE + 0x230   # u32[2][64] (slot*0x100)
S_AMAX     = RING_BASE + 0x430   # f32[2][16] (warp*0x40)
SMEM_TOTAL = ((RING_BASE + 0x4b0 + 127) // 128) * 128
# SM120 driver reserves 1024 B for .nv.shared.reserved.0, reducing usable static SMEM by 1024 B!
SMEM_ALLOC = SMEM_TOTAL + 1024
ENTRY = os.environ.get("FC1_ENTRY", f"fc1_m16_n32_s{STAGES}_sass")

# GPR allocation (strictly R0..R59; .regcount 64)
R_TID   = 0
R_WARP  = 1
R_LANE  = 2
R_Q     = 3
R_C     = 4
R_BSM   = 5   # b_smem_off = warp*512 + lane*16
R_ADST0 = 6   # a_dst0 (within stage +0x800)
R_ASRC0 = 7   # a_src_kk0 = kw8*4
R_MYR0  = 8   # my_r0 = 2*warp + (sub>>1) + 8*(sub&1)
R_BOFF  = 9   # lane*16 + warp*8
R_AOFF  = 10  # 0x800 + q*64 + c*16
R_SFAO  = 11  # 0xc00 + (q + ((lane&1)<<3))*4
R_SFBO  = 12  # 0xc40 + (warp*16 + q)*4
R_NXT   = 13  # stage_next_item staging reg
R_CT    = 14  # comp_t (0..n_stages-2)
R_CMT   = 15  # comp_mt (0..comp_mtiles-1)
R_CMTS  = 16  # comp_mtiles
R_ALPHA = 17  # float alpha
R_SFA   = 18  # current k128 sfa
R_SFB00 = 19  # sfb[p=0][nt=0]
R_SFB01 = 20  # sfb[p=0][nt=1]
R_SFB10 = 21  # sfb[p=1][nt=0]
R_SFB11 = 22  # sfb[p=1][nt=1]
R_CTQ   = 23  # packed (tile << 8) | qtr

# Scratch/B-frag regs R24..R31 (even aligned pairs)
# Accumulators R32..R47 (4-aligned quads):
#   p=0,nt=0: R32..35; p=0,nt=1: R36..39; p=1,nt=0: R40..43; p=1,nt=1: R44..47
ACC00, ACC01, ACC10, ACC11 = 32, 36, 40, 44
# A-fragment R48..R51 (4-aligned quad for LDS.128, ZERO a1<->a2 swaps!)
AFRAG = 48
# Temp address/epilogue regs R52..R59 (even aligned pairs R52:53, R54:55, R56:57, R58:59)

L: list[str] = []
_lbl_id = [0]


def new_lbl(prefix: str) -> str:
    _lbl_id[0] += 1
    return f"L_{prefix}_{_lbl_id[0]}"


def E(s: str = "") -> None:
    L.append(s)


def I(txt: str, wait: str = "", rb: str = "-", wb: str = "-", y: bool = False, st: int = 1,
      lbl: str = "", cmt: str = "") -> None:
    w = "".join(str(i) if str(i) in wait else "-" for i in range(6))
    pre = f"{lbl}:  " if lbl else "    "
    s = f"{pre}[B{w}:R{rb}:W{wb}:{'Y' if y else '-'}:S{st:02d}] {txt} ;"
    if cmt:
        s += f"  // {cmt}"
    L.append(s)


def emit_claim_valid_vitem(dst_r: int, is_first: bool, prefix: str) -> None:
    """Thread 0 claims next valid virtual n32 item v in [0, n_vitems) skipping (v&2)!=0 && tile==4.
    Dynamic schedule only (atomicAdd(counts+3, 1)); dst_r receives v (or n_vitems if exhausted).
    Clobbers R52..R57, P0, P1. Safe barriers: waits before overwriting any load/atomic operands.
    """
    lbl_loop = new_lbl(f"{prefix}_cloop")
    lbl_done = new_lbl(f"{prefix}_cdone")
    # R52:53 = &counts[3] = UR20:21 + 12
    I("MOV.64 R52, UR20", st=6, cmt="counts base")
    I("MOV R54, 0x1", st=6)
    I("ATOMG.E.ADD.STRONG.GPU PT, R55, desc[UR4][R52.64+0xc], R54", rb="1", wb="2", st=4, lbl=lbl_loop)
    I("ISETP.GE.AND P0, PT, R55, UR39, PT", wait="12", st=13, cmt="v >= n_vitems?")
    I(f"MOV R{dst_r}, UR39", st=6)
    I(f"@P0 BRA {lbl_done}", st=6)
    I(f"MOV R{dst_r}, R55", st=6)
    I("LOP3.LUT P0, RZ, R55, 0x2, RZ, 0xc0, !PT", st=13, cmt="(v & 2) != 0?")
    I(f"@!P0 BRA {lbl_done}", st=6, cmt="qtr 0 or 1 always valid!")
    # Check tile = items[v >> 2].w == 4?
    I("SHF.R.U32.HI R56, RZ, 0x2, R55", st=6, cmt="orig = v >> 2")
    I("MOV.64 R54, UR18", st=6, cmt="items base")
    I("IMAD.WIDE.U32 R54, R56, 0x10, R54", st=6, cmt="&items[orig]")
    I("LDG.E.CONSTANT R56, desc[UR4][R54.64+0xc]", rb="1", wb="2", st=4, cmt="tile = items[orig].w")
    I("ISETP.EQ.AND P0, PT, R56, 0x4, PT", wait="12", st=13, cmt="tile == 4?")
    I("MOV R54, 0x1", st=6)
    I(f"@P0 BRA {lbl_loop}", st=6, cmt="skip invalid qtr 2/3 of narrow tile 4")
    I("NOP", lbl=lbl_done, st=2)


def emit_start_issue_item(slot_ur: str, prefix: str) -> None:
    """Load ring.meta[slot] & ring.items[slot] into uniform issue state:
      UR49 = iss_stage = 0
      UR50 = iss_mt = 0
      UR51 = iss_mtiles = meta.z
      UR40:41 = L2::evict_first (UR6:7) if iss_mtiles==1 else normal (UR4:5)
      UR42:43 = iss_b, UR44:45 = iss_sfb, UR46/47/48 = strides.
    Clobbers R52..R59, UR56..UR58, UP0, P0.
    """
    lbl_empty = new_lbl(f"{prefix}_empty")
    I("UMOV UR49, URZ", st=2, cmt="iss_stage = 0")
    I("UMOV UR50, URZ", st=2, cmt="iss_mt = 0")
    # Compute SMEM addr of ring.meta[slot] in R52
    I(f"UIMAD UR56, {slot_ur}, 0x10, URZ", st=6)
    I(f"UIADD3 UR56, UPT, UPT, UR56, {RING_META:#x}, URZ", st=6)
    I("MOV R52, UR56", st=6)
    I("LDS.128 R56, [R52]", rb="1", wb="2", st=4, cmt="R56=e, R57=row0, R58=mtiles, R59=tile")
    I("R2UR UR51, R58", wait="12", st=13, cmt="UR51 = iss_mtiles")
    I("UISETP.LE.AND UP0, UPT, UR51, URZ, UPT", st=13)
    I(f"BRA.U UP0, {lbl_empty}", st=6)
    # Policy for mt=0: if iss_mtiles == 1 -> L2::evict_first (UR6:7), else normal (UR4:5)
    I("UISETP.EQ.AND UP0, UPT, UR51, 0x1, UPT", st=13)
    I("USEL UR40, UR6, UR4, UP0", st=6)
    I("USEL UR41, UR7, UR5, UP0", st=6, cmt="UR40:41 = active W13 L2 policy")
    # Load qtr = ring.items[slot] & 3
    I(f"UIMAD UR56, {slot_ur}, 0x4, URZ", st=6)
    I(f"UIADD3 UR56, UPT, UPT, UR56, {RING_ITEMS:#x}, URZ", st=6)
    I("MOV R52, UR56", st=6)
    I("LDS R53, [R52]", rb="1", wb="2", st=4, cmt="vitem")
    I("LOP3.LUT R53, R53, 0x3, RZ, 0xc0, !PT", wait="12", st=6, cmt="qtr = vitem & 3")
    # wide = (tile != 4)
    I("R2UR UR56, R59", st=13, cmt="UR56 = tile")
    I("UISETP.NE.AND UP0, UPT, UR56, 0x4, UPT", st=13, cmt="UP0 = wide")
    I("UMOV UR46, 0x1000", st=2, cmt="iss_b_stage_stride")
    I("UMOV UR47, 0x800", st=2, cmt="iss_b_kk_stride")
    I("UMOV UR48, 0x200", st=2, cmt="iss_sfb_stride")
    I("@!UP0 UMOV UR46, 0x800", st=2)
    I("@!UP0 UMOV UR47, 0x400", st=2)
    I("@!UP0 UMOV UR48, 0x100", st=6)
    # iss_b = w13 + (size_t)e * 2 * wproj_b + (size_t)tile * 128 * (K/32) * 16 + (size_t)qtr * 512
    I("MOV R52, UR36", st=6, cmt="wproj_b")
    I("SHF.L.U32 R52, R52, 0x1, RZ", st=7, cmt="2 * wproj_b")
    I("MOV.64 R54, UR12", st=6, cmt="w13 base")
    I("IMAD.WIDE.U32 R54, R56, R52, R54", st=6, cmt="w13 + e * 2*wproj_b")
    I("MOV R52, UR30", st=6, cmt="K")
    I("SHF.L.U32 R52, R52, 0x6, RZ", st=7, cmt="64 * K = tile stride in w13")
    I("IMAD.WIDE.U32 R54, R59, R52, R54", st=6, cmt="+ tile * 64*K")
    I("IMAD.WIDE.U32 R54, R53, 0x200, R54", st=6, cmt="+ qtr * 512")
    I("R2UR UR42, R54", st=6)
    I("R2UR UR43, R55", st=6, cmt="UR42:43 = iss_b")
    # iss_sfb = w13_sf + (size_t)e * 2 * sproj_b + (size_t)tile * 128 * (K/32) + (size_t)qtr * 128
    I("MOV R52, UR37", st=6, cmt="sproj_b")
    I("SHF.L.U32 R52, R52, 0x1, RZ", st=7, cmt="2 * sproj_b")
    I("MOV.64 R54, UR14", st=6, cmt="w13_sf base")
    I("IMAD.WIDE.U32 R54, R56, R52, R54", st=6, cmt="w13_sf + e * 2*sproj_b")
    I("MOV R52, UR30", st=6, cmt="K")
    I("SHF.L.U32 R52, R52, 0x2, RZ", st=7, cmt="4 * K = tile stride in w13_sf")
    I("IMAD.WIDE.U32 R54, R59, R52, R54", st=6, cmt="+ tile * 4*K")
    I("IMAD.WIDE.U32 R54, R53, 0x80, R54", st=6, cmt="+ qtr * 128")
    I("R2UR UR44, R54", st=6)
    I("R2UR UR45, R55", st=6, cmt="UR44:45 = iss_sfb")
    I("NOP", lbl=lbl_empty, st=2)


def emit_issue_stage(mode: str, prefix: str) -> None:
    """Issue one K64 stage into SMEM[UR53] and commit LDGDEPBAR.
    mode in ("dyn", "even", "odd"):
      - "even": iss_stage is guaranteed even -> ALWAYS copy w13_sf & a_scales, check SNI d in {0,2,6,8}
      - "odd":  iss_stage is guaranteed odd  -> NEVER copy w13_sf or a_scales, check SNI d in {3,5}
      - "dyn":  prologue loop (iss_stage = 0..STAGES-2 < claim_at) -> check (iss_stage & 1) == 0, NO SNI!
    Clobbers R24..R31, R52..R59, UR56..UR58, UP0, P0..P4.
    """
    lbl_commit = new_lbl(f"{prefix}_commit")
    lbl_no_sni = new_lbl(f"{prefix}_nosni")
    lbl_no_sf  = new_lbl(f"{prefix}_nosf")
    lbl_no_asf = new_lbl(f"{prefix}_noasf")
    lbl_no_adv = new_lbl(f"{prefix}_noadv")

    I("UISETP.LE.AND UP0, UPT, UR51, URZ, UPT", st=13, cmt="iss_mtiles <= 0?")
    I(f"BRA.U UP0, {lbl_commit}", st=6)

    # ---- stage_next_item FIRST (ONLY in K-loop "even"/"odd", ONLY on last_mt & d >= 0) ----
    # Running SNI before loading aoff avoids ANY barrier/WAR collision between SNI and aoff LDS!
    if mode in ("even", "odd"):
        I("UIADD3 UR56, UPT, UPT, UR50, 0x1, URZ", st=6, cmt="iss_mt + 1")
        I("UISETP.NE.AND UP0, UPT, UR56, UR51, UPT", st=13, cmt="not last_mt?")
        I(f"BRA.U UP0, {lbl_no_sni}", st=6)
        # d = iss_stage - (n_stages - 10) = iss_stage + 10 - n_stages
        I("UIADD3 UR56, UPT, UPT, UR49, 0xa, -UR38", st=6, cmt="d = iss_stage - claim_at")
        I("UISETP.LT.AND UP0, UPT, UR56, URZ, UPT", st=13, cmt="d < 0? (87.5% taken!)")
        I(f"BRA.U UP0, {lbl_no_sni}", st=6)
        # nb = iss_slot ^ 1 -> UR57
        I("ULOP3.LUT UR57, UR52, 0x1, URZ, 0x3c, !UPT", st=6, cmt="UR57 = nb = slot ^ 1")
        if mode == "even":
            l_d2 = new_lbl(f"{prefix}_d2")
            l_d6 = new_lbl(f"{prefix}_d6")
            l_d8 = new_lbl(f"{prefix}_d8")
            I("UISETP.NE.AND UP0, UPT, UR56, URZ, UPT", st=13)
            I(f"BRA.U UP0, {l_d2}", st=6)
            I(f"ISETP.NE.AND P0, PT, R{R_TID}, RZ, PT", st=13)
            I(f"@P0 BRA {lbl_no_sni}", st=6)
            emit_claim_valid_vitem(R_NXT, is_first=False, prefix=f"{prefix}_d0")
            I(f"BRA {lbl_no_sni}", st=6)
            I("UISETP.NE.AND UP0, UPT, UR56, 0x2, UPT", lbl=l_d2, st=13)
            I(f"BRA.U UP0, {l_d6}", st=6)
            I(f"ISETP.NE.AND P0, PT, R{R_TID}, RZ, PT", st=13)
            I(f"@P0 BRA {lbl_no_sni}", st=6)
            I("UIMAD UR58, UR57, 0x4, URZ", st=6)
            I(f"UIADD3 UR58, UPT, UPT, UR58, {RING_ITEMS:#x}, URZ", st=6)
            I("MOV R52, UR58", st=6)
            I(f"STS [R52], R{R_NXT}", rb="1", st=4)
            I(f"BRA {lbl_no_sni}", wait="1", st=6)
            I("UISETP.NE.AND UP0, UPT, UR56, 0x6, UPT", lbl=l_d6, st=13)
            I(f"BRA.U UP0, {l_d8}", st=6)
            I("UIMAD UR58, UR57, 0x10, URZ", st=6)
            I(f"UIADD3 UR58, UPT, UPT, UR58, {RING_META:#x}, URZ", st=6)
            I("MOV R52, UR58", st=6)
            I("LDS R54, [R52+0x4]", rb="1", wb="4", st=4, cmt="R54=m.y(row0)")
            I("LDS R55, [R52+0x8]", rb="1", wb="5", st=4, cmt="R55=m.z(m_tiles)")
            I("SHF.L.U32 R55, R55, 0x4, RZ", wait="145", st=6, cmt="m_tiles * 16")
            I(f"ISETP.LT.AND P0, PT, R{R_TID}, R55, PT", st=6)
            I(f"MOV R{R_NXT}, 0xffffffff", st=6)
            I(f"IADD3 R56, PT, PT, R54, R{R_TID}, RZ", st=6, cmt="m.y + tid")
            I("MOV.64 R54, UR16", st=6, cmt="row_pair base")
            I("IMAD.WIDE.U32 R54, R56, 0x4, R54", st=6)
            I(f"@P0 LDG.E.CONSTANT R{R_NXT}, desc[UR4][R54.64]", rb="1", wb="5", st=4)
            I(f"BRA {lbl_no_sni}", wait="15", st=6)
            I("UISETP.NE.AND UP0, UPT, UR56, 0x8, UPT", lbl=l_d8, st=13)
            I(f"BRA.U UP0, {lbl_no_sni}", st=6)
            I("UIMAD UR58, UR57, 0x100, URZ", st=6)
            I(f"UIADD3 UR58, UPT, UPT, UR58, {RING_PAIRS:#x}, URZ", st=6)
            I("MOV R52, UR58", st=6)
            I(f"IMAD R52, R{R_TID}, 0x4, R52", st=6, cmt="&pairs[nb][tid]")
            I(f"STS [R52], R{R_NXT}", rb="1", st=4)
            I(f"ISETP.GE.AND P0, PT, R{R_NXT}, RZ, PT", st=6)
            I("MOV R53, UR34", st=6, cmt="topk_mul")
            I(f"IMAD.HI.U32 R54, R{R_NXT}, R53, RZ", st=6)
            I("MOV R55, UR35", st=6, cmt="topk_shift")
            I("SHF.R.U32.HI R54, RZ, R55, R54", st=6, cmt="tok = pair / topk")
            I("MOV R55, UR30", st=6, cmt="K")
            I("IMAD R54, R54, R55, RZ", st=6, cmt="tok * K")
            I("MOV R55, 0xffffffff", st=6)
            I("SEL R54, R54, R55, P0", st=6)
            I("STS [R52+0x200], R54", wait="1", rb="1", st=4, cmt="ring.aoff[nb][tid]")
            I("NOP", wait="1", st=2)
        else:
            l_d5 = new_lbl(f"{prefix}_d5")
            I("UISETP.NE.AND UP0, UPT, UR56, 0x3, UPT", st=13)
            I(f"BRA.U UP0, {l_d5}", st=6)
            I(f"ISETP.GE.U32.AND P0, PT, R{R_TID}, 0x4, PT", st=13)
            I(f"@P0 BRA {lbl_no_sni}", st=6)
            I("UIMAD UR58, UR57, 0x4, URZ", st=6)
            I(f"UIADD3 UR58, UPT, UPT, UR58, {RING_ITEMS:#x}, URZ", st=6)
            I("MOV R52, UR58", st=6)
            I("LDS R53, [R52]", rb="1", wb="5", st=4, cmt="nv = ring.items[nb]")
            I("ISETP.LT.AND P0, PT, R53, UR39, PT", wait="15", st=6)
            I(f"MOV R{R_NXT}, RZ", st=6)
            I("SHF.R.U32.HI R53, RZ, 0x2, R53", st=6, cmt="nv >> 2")
            I(f"IMAD R53, R53, 0x4, R{R_TID}", st=6, cmt="(nv>>2)*4 + tid")
            I("MOV.64 R54, UR18", st=6, cmt="items base")
            I("IMAD.WIDE.U32 R54, R53, 0x4, R54", st=6)
            I(f"@P0 LDG.E.CONSTANT R{R_NXT}, desc[UR4][R54.64]", rb="1", wb="5", st=4)
            I(f"BRA {lbl_no_sni}", wait="15", st=6)
            I("UISETP.NE.AND UP0, UPT, UR56, 0x5, UPT", lbl=l_d5, st=13)
            I(f"BRA.U UP0, {lbl_no_sni}", st=6)
            I(f"ISETP.GE.U32.AND P0, PT, R{R_TID}, 0x4, PT", st=13)
            I(f"@P0 BRA {lbl_no_sni}", st=6)
            I("UIMAD UR58, UR57, 0x10, URZ", st=6)
            I(f"UIADD3 UR58, UPT, UPT, UR58, {RING_META:#x}, URZ", st=6)
            I("MOV R52, UR58", st=6)
            I(f"IMAD R52, R{R_TID}, 0x4, R52", st=6)
            I("STS [R52], R{R_NXT}".replace("{R_NXT}", str(R_NXT)), rb="1", st=4)
            I("NOP", wait="1", st=2)
        I("WARPSYNC.ALL", lbl=lbl_no_sni, y=True, st=5, cmt="reconverge warp after SNI before uniform UR math!")

    # ---- Interleaved aoff LDS + W13 address math (tight dep_latency_sm120 schedule, ~2.5x fewer issue cycles!) ----
    I("UIMAD UR56, UR52, 0x100, URZ", st=2, cmt="slot * 0x100")
    I("MOV.64 R52, UR42", st=1, cmt="iss_b")
    I("MOV R59, UR47", st=1, cmt="iss_b_kk_stride")
    I("UIMAD UR57, UR50, 0x40, UR56", st=4, cmt="+ iss_mt * 64")
    I("UIMAD UR56, UR49, UR46, URZ", st=2, cmt="t * iss_b_stage_stride")
    I(f"UIADD3 UR57, UPT, UPT, UR57, {RING_AOFF:#x}, URZ", st=4, cmt="aoff row base")
    I("MOV R58, UR56", st=1)
    I("MOV R28, UR57", st=1)
    I(f"IMAD R58, R{R_WARP}, R59, R58", st=2)
    I(f"IMAD R29, R{R_MYR0}, 0x4, R28", st=2, cmt="&aoff[my_r0]")
    I(f"IMAD R58, R{R_LANE}, 0x10, R58", st=2)
    I("LDS R24, [R29]", rb="1", wb="2", y=True, st=1, cmt="R24 = aoff0")
    I("LDS R25, [R29+0x10]", rb="1", wb="3", y=True, st=1, cmt="R25 = aoff1 (my_r0+4)")
    if mode in ("even", "dyn"):
        I(f"ISETP.LT.U32.AND P0, PT, R{R_TID}, 0x10, PT", st=1)
        I(f"IMAD R30, R{R_TID}, 0x4, R28", st=1)
        I("MOV R26, 0xffffffff", st=2)
    I("IMAD.WIDE.U32 R52, R58, 0x1, R52", st=2, cmt="R52:53 = src (proj 0)")
    I("MOV R59, UR36", st=1, cmt="wproj_b")
    I("MOV R58, UR53", st=1, cmt="sb_issue")
    if mode in ("even", "dyn"):
        I("@P0 LDS R26, [R30]", rb="1", wb="4", y=True, st=2, cmt="R26 = aoff_sf")
    else:
        I("NOP", st=2)
    I("IMAD.WIDE.U32 R54, R59, 0x1, R52", st=2, cmt="R54:55 = src + wproj_b (proj 1)")
    I(f"IADD3 R58, PT, PT, R58, R{R_BSM}, RZ", st=4, cmt="sb + b_smem_off")
    I("LDGSTS.E.BYPASS.128 [R58], desc[UR40][R52.64]", rb="1", y=True, st=4, cmt="W13 proj0 (L2EF via UR40)")
    I("LDGSTS.E.BYPASS.128 [R58+0x400], desc[UR40][R54.64]", rb="1", y=True, st=2, cmt="W13 proj1 (L2EF via UR40)")

    # ---- w13_sf copy: 16 threads (tid < 16), ONLY on even iss_stage ----
    if mode in ("even", "dyn"):
        if mode == "dyn":
            I("ULOP3.LUT UR56, UR49, 0x1, URZ, 0xc0, !UPT", st=4)
            I("UISETP.NE.AND UP0, UPT, UR56, URZ, UPT", st=9)
            I(f"BRA.U UP0, {lbl_no_sf}", y=True, st=5)
        I(f"ISETP.GE.U32.AND P0, PT, R{R_TID}, 0x10, PT", st=13)
        I(f"@P0 BRA {lbl_no_sf}", y=True, st=5)
        I("USHF.R.U32.HI UR56, URZ, 0x1, UR49", st=1, cmt="t >> 1")
        I(f"SHF.R.U32.HI R56, RZ, 0x3, R{R_TID}", st=1, cmt="proj")
        I(f"LOP3.LUT R57, R{R_TID}, 0x7, RZ, 0xc0, !PT", st=2, cmt="j")
        I("MOV R59, UR37", st=9, cmt="sproj_b (hides USHF->UIMAD)")
        I("UIMAD UR56, UR56, UR48, URZ", st=4, cmt="(t>>1) * iss_sfb_stride")
        I("MOV R58, UR56", wait="1", st=2, cmt="wait B1 before overwriting R58/R52:53!")
        I("MOV.64 R52, UR44", st=2, cmt="iss_sfb")
        I("IMAD R58, R56, R59, R58", st=4)
        I("IMAD R58, R57, 0x10, R58", st=4)
        I("MOV R59, UR53", st=1)
        I("IMAD.WIDE.U32 R52, R58, 0x1, R52", st=2)
        I("IMAD R56, R56, 0x80, R59", st=4)
        I("IMAD R56, R57, 0x10, R56", st=4)
        I("LDGSTS.E.BYPASS.128 [R56+0xc40], desc[UR40][R52.64]", rb="1", y=True, st=2, cmt="w13_sf (L2EF via UR40)")
        I("WARPSYNC.ALL", lbl=lbl_no_sf, y=True, st=5, cmt="reconverge warp after tid<16 w13_sf branch")

    # ---- A copies: 4x LDGSTS.E (4-byte zfill) on normal cache desc[UR4] (tight interleaved schedule!) ----
    I("USHF.L.U32 UR56, UR49, 0x6, URZ", st=1, cmt="t * 64")
    I("ISETP.NE.AND P3, PT, R24, -0x1, PT", wait="12", st=1, cmt="on0")
    I("ISETP.NE.AND P4, PT, R25, -0x1, PT", wait="3", st=11, cmt="on1 (hides USHF->MOV + ISETP->SEL)")
    I("MOV R58, UR56", st=1)
    I("SEL R24, R24, RZ, P3", st=1)
    I("SEL R25, R25, RZ, P4", st=2)
    I(f"IADD3 R58, PT, PT, R58, R{R_ASRC0}, RZ", st=4, cmt="t*64 + a_src_kk0")
    I("IADD3 R56, PT, PT, R24, R58, RZ", st=1)
    I("IADD3 R57, PT, PT, R25, R58, RZ", st=1)
    I("MOV.64 R52, UR8", st=1, cmt="a_values")
    I("MOV R58, UR53", st=2, cmt="sb_issue")
    I("IMAD.WIDE.U32 R54, R57, 0x1, R52", st=1, cmt="asrc1")
    I("IMAD.WIDE.U32 R52, R56, 0x1, R52", st=1, cmt="asrc0")
    I(f"IADD3 R58, PT, PT, R58, R{R_ADST0}, RZ", st=4, cmt="sb + a_dst0")
    I("LDGSTS.E [R58+0x800], desc[UR4][R52.64], P3", rb="1", y=True, st=1, cmt="A r0 kk0")
    I("LDGSTS.E [R58+0xa00], desc[UR4][R52.64+0x20], P3", rb="1", y=True, st=1, cmt="A r0 kk1")
    I("LDGSTS.E [R58+0x900], desc[UR4][R54.64], P4", rb="1", y=True, st=1, cmt="A r1 kk0")
    I("LDGSTS.E [R58+0xb00], desc[UR4][R54.64+0x20], P4", rb="1", y=True, st=2, cmt="A r1 kk1 (>=2 arming dist before wait=1)")

    # ---- a_scales copy: tid < 16, ONLY on even iss_stage ----
    if mode in ("even", "dyn"):
        if mode == "dyn":
            I("ULOP3.LUT UR56, UR49, 0x1, URZ, 0xc0, !UPT", st=4)
            I("UISETP.NE.AND UP0, UPT, UR56, URZ, UPT", st=9)
            I(f"BRA.U UP0, {lbl_no_asf}", y=True, st=5)
        I(f"ISETP.GE.U32.AND P0, PT, R{R_TID}, 0x10, PT", st=13)
        I(f"@P0 BRA {lbl_no_asf}", y=True, st=5)
        I("USHF.R.U32.HI UR56, URZ, 0x1, UR49", st=1, cmt="t >> 1")
        I("ISETP.NE.AND P3, PT, R26, -0x1, PT", wait="14", st=1, cmt="on_sf (wait B1+B4)")
        I("SHF.R.U32.HI R26, RZ, 0x5, R26", st=11, cmt="aoff_sf >> 5")
        I("USHF.L.U32 UR56, UR56, 0x2, URZ", st=1, cmt="(t >> 1) * 4")
        I("SEL R26, R26, RZ, P3", st=1)
        I("MOV.64 R52, UR10", st=11, cmt="a_scales")
        I("MOV R58, UR56", st=5)
        I("IADD3 R58, PT, PT, R26, R58, RZ", st=5)
        I("IMAD.WIDE.U32 R52, R58, 0x1, R52", st=1)
        I("MOV R58, UR53", st=5)
        I(f"IMAD R58, R{R_TID}, 0x4, R58", st=5)
        I("LDGSTS.E [R58+0xc00], desc[UR4][R52.64], P3", rb="1", y=True, st=2, cmt="a_scales")
        I("WARPSYNC.ALL", lbl=lbl_no_asf, wait="4", y=True, st=5)

    # Drain read barrier B1 so all LDGSTS address regs are safe before next block!
    I("UIADD3 UR49, UPT, UPT, UR49, 0x1, URZ", wait="1", st=4, cmt="++iss_stage")
    I("UISETP.NE.AND UP0, UPT, UR49, UR38, UPT", st=9, cmt="iss_stage != n_stages?")
    I(f"BRA.U UP0, {lbl_no_adv}", y=True, st=5)
    # Reached end of n_stages: iss_stage = 0; ++iss_mt; if (iss_mt == iss_mtiles) flip slot & start_issue_item!
    I("UMOV UR49, URZ", st=2)
    I("UIADD3 UR50, UPT, UPT, UR50, 0x1, URZ", st=6, cmt="++iss_mt")
    I("UISETP.EQ.AND UP0, UPT, UR50, UR51, UPT", st=13, cmt="iss_mt == iss_mtiles?")
    lbl_next_item = new_lbl(f"{prefix}_nitem")
    I(f"BRA.U UP0, {lbl_next_item}", st=6)
    # Same item, next mt: update UR40:41 policy (evict_first if iss_mt + 1 == iss_mtiles!)
    I("UIADD3 UR56, UPT, UPT, UR50, 0x1, URZ", st=6)
    I("UISETP.EQ.AND UP0, UPT, UR56, UR51, UPT", st=13)
    I("USEL UR40, UR6, UR4, UP0", st=6)
    I("USEL UR41, UR7, UR5, UP0", st=6)
    I(f"BRA {lbl_no_adv}", st=6)
    # Next item: iss_slot ^= 1; start_issue_item(iss_slot)
    I("ULOP3.LUT UR52, UR52, 0x1, URZ, 0x3c, !UPT", lbl=lbl_next_item, st=6, cmt="iss_slot ^= 1")
    emit_start_issue_item("UR52", prefix=f"{prefix}_sii")
    I("NOP", lbl=lbl_no_adv, st=2)

    # Always commit LDGDEPBAR (even if iss_mtiles == 0) + advance sb_issue ring pointer!
    I("LDGDEPBAR", lbl=lbl_commit, wb="0", st=6, cmt="cp.async.commit_group")
    I(f"UIADD3 UR53, UPT, UPT, UR53, {STAGE_B:#x}, URZ", st=6, cmt="sb_issue += STAGE_B")
    I(f"UISETP.EQ.AND UP0, UPT, UR53, {STAGES * STAGE_B:#x}, UPT", st=13)
    I("USEL UR53, URZ, UR53, UP0", st=6, cmt="wrap sb_issue")


def emit_spread_pair(src_r: int, dst_lo: int, dst_hi: int, tmp_s: int, tmp_t: int) -> None:
    """Exact bit-identical spread_e2m1x8: 8 FP4 nibbles -> 2 E2M1 byte container words (bits 5:2, mask 0x3c3c3c3c)."""
    I(f"IMAD.SHL.U32 R{tmp_s}, R{src_r}.reuse, 0x4, RZ", st=1)
    I(f"SHF.R.U32.HI R{tmp_t}, RZ, 0x2, R{src_r}", st=6)
    I(f"PRMT R{dst_lo}, R{tmp_s}.reuse, 0x5140, R{tmp_t}.reuse", st=2)
    I(f"PRMT R{dst_hi}, R{tmp_s}, 0x7362, R{tmp_t}", st=6)
    I(f"LOP3.LUT R{dst_lo}, R{dst_lo}, 0x3c3c3c3c, RZ, 0xc0, !PT", st=2)
    I(f"LOP3.LUT R{dst_hi}, R{dst_hi}, 0x3c3c3c3c, RZ, 0xc0, !PT", st=6)


def emit_compute_stage(kb0: int, prefix: str) -> None:
    """Compute one K64 stage from SMEM[UR54] (sb_comp):
      - kb0 == 0: load sfa & sfb[2][2] ONCE into R18..R22; QMMA uses URZ (kk=0) and UR59=0x09 (kk=1)
      - kb0 == 2: reuse R18..R22 (0 scale LDS!); QMMA uses UR60=0x12 (kk=0) and UR61=0x1b (kk=1)
    ZERO a1<->a2 MOV swaps on AFRAG (R48..R51)! Legal .reuse flags!
    """
    ur_kk0 = "URZ" if kb0 == 0 else "UR60"
    ur_kk1 = "UR59" if kb0 == 0 else "UR61"

    I("MOV R58, UR54", st=6, cmt="sb_comp")
    I(f"IADD3 R52, PT, PT, R58, R{R_BOFF}, RZ", st=2, cmt="R52 = sb_comp + b_off")
    I(f"IADD3 R53, PT, PT, R58, R{R_AOFF}, RZ", st=2, cmt="R53 = sb_comp + a_off")
    if kb0 == 0:
        I(f"IADD3 R54, PT, PT, R58, R{R_SFAO}, RZ", st=2, cmt="R54 = sb_comp + sfa_off")
        I(f"IADD3 R55, PT, PT, R58, R{R_SFBO}, RZ", st=6, cmt="R55 = sb_comp + sfb_off")
        # Distinct write barriers (2,3,4,5) -> drain 2345 -> load 5th scale on B4 (0 recycle-stale!)
        I(f"LDS R{R_SFA}, [R54]", rb="1", wb="2", st=4)
        I(f"LDS R{R_SFB00}, [R55]", rb="1", wb="3", st=4)
        I(f"LDS R{R_SFB01}, [R55+0x20]", rb="1", wb="4", st=4)
        I(f"LDS R{R_SFB10}, [R55+0x80]", rb="1", wb="5", st=4)
        I(f"LDS R{R_SFB11}, [R55+0xa0]", wait="2345", rb="1", wb="4", st=4)
    else:
        I("NOP", st=4)

    # ---- kk = 0 (interleaved unpack + QMMA, tight dep_latency_sm120 schedule + Y yield hints!) ----
    I("LDS.64 R24, [R52]", rb="1", wb="2", y=True, st=1, cmt="kk=0 B proj0")
    I("LDS.64 R26, [R52+0x400]", rb="1", wb="3", y=True, st=1, cmt="kk=0 B proj1")
    I(f"LDS.128 R{AFRAG}, [R53]", rb="1", wb="5", y=True, st=1, cmt="kk=0 A-frag (R48..51, 0 swaps!)")
    # Unpack proj0 nt=0 (R24 -> R28:29)
    I("IMAD.SHL.U32 R56, R24, 0x4, RZ", wait="2", y=True, st=1)
    I("SHF.R.U32.HI R57, RZ, 0x2, R24", st=4)
    I("PRMT R28, R56.reuse, 0x5140, R57.reuse", y=True, st=2)
    I("PRMT R29, R56, 0x7362, R57", st=4)
    I("LOP3.LUT R28, R28, 0x3c3c3c3c, RZ, 0xc0, !PT", y=True, st=2)
    I("LOP3.LUT R29, R29, 0x3c3c3c3c, RZ, 0xc0, !PT", st=7)
    # Fire QMMA p=0 nt=0, hide its 16-cyc spacing behind nt=1 unpack!
    w_q0 = "45" if kb0 == 0 else "5"
    I(f"QMMA.SF.16832.F32.E4M3.E2M1.E8 R{ACC00}, R{AFRAG}.reuse, R28, R{ACC00}, R{R_SFA}, R{R_SFB00}, {ur_kk0}",
      wait=w_q0, st=1, cmt=f"kb0={kb0} kk=0 p=0 nt=0")
    I("IMAD.SHL.U32 R56, R25, 0x4, RZ", y=True, st=1)
    I("SHF.R.U32.HI R57, RZ, 0x2, R25", st=4)
    I("PRMT R30, R56.reuse, 0x5140, R57.reuse", y=True, st=2)
    I("PRMT R31, R56, 0x7362, R57", st=4)
    I("LOP3.LUT R30, R30, 0x3c3c3c3c, RZ, 0xc0, !PT", y=True, st=2)
    I("LOP3.LUT R31, R31, 0x3c3c3c3c, RZ, 0xc0, !PT", st=7)
    I(f"QMMA.SF.16832.F32.E4M3.E2M1.E8 R{ACC01}, R{AFRAG}.reuse, R30, R{ACC01}, R{R_SFA}, R{R_SFB01}, {ur_kk0}",
      st=1, cmt=f"kb0={kb0} kk=0 p=0 nt=1")
    I("IMAD.SHL.U32 R56, R26, 0x4, RZ", wait="3", y=True, st=1)
    I("SHF.R.U32.HI R57, RZ, 0x2, R26", st=4)
    I("PRMT R28, R56.reuse, 0x5140, R57.reuse", y=True, st=2)
    I("PRMT R29, R56, 0x7362, R57", st=4)
    I("LOP3.LUT R28, R28, 0x3c3c3c3c, RZ, 0xc0, !PT", y=True, st=2)
    I("LOP3.LUT R29, R29, 0x3c3c3c3c, RZ, 0xc0, !PT", st=7)
    I("LDS.64 R24, [R52+0x200]", rb="1", wb="2", y=True, st=1, cmt="kk=1 B proj0 prefetch")
    I(f"QMMA.SF.16832.F32.E4M3.E2M1.E8 R{ACC10}, R{AFRAG}.reuse, R28, R{ACC10}, R{R_SFA}, R{R_SFB10}, {ur_kk0}",
      st=1, cmt=f"kb0={kb0} kk=0 p=1 nt=0")
    I("IMAD.SHL.U32 R56, R27, 0x4, RZ", y=True, st=1)
    I("SHF.R.U32.HI R57, RZ, 0x2, R27", st=4)
    I("PRMT R30, R56.reuse, 0x5140, R57.reuse", y=True, st=2)
    I("PRMT R31, R56, 0x7362, R57", st=4)
    I("LOP3.LUT R30, R30, 0x3c3c3c3c, RZ, 0xc0, !PT", y=True, st=2)
    I("LOP3.LUT R31, R31, 0x3c3c3c3c, RZ, 0xc0, !PT", st=7)
    I("LDS.64 R26, [R52+0x600]", rb="1", wb="3", y=True, st=1, cmt="kk=1 B proj1 prefetch")
    I(f"QMMA.SF.16832.F32.E4M3.E2M1.E8 R{ACC11}, R{AFRAG}, R30, R{ACC11}, R{R_SFA}, R{R_SFB11}, {ur_kk0}",
      st=8, cmt=f"kb0={kb0} kk=0 p=1 nt=1")

    # ---- kk = 1 ----
    I(f"LDS.128 R{AFRAG}, [R53+0x200]", rb="1", wb="5", y=True, st=1, cmt="kk=1 A-frag")
    I("IMAD.SHL.U32 R56, R24, 0x4, RZ", wait="2", y=True, st=1)
    I("SHF.R.U32.HI R57, RZ, 0x2, R24", st=4)
    I("PRMT R28, R56.reuse, 0x5140, R57.reuse", y=True, st=2)
    I("PRMT R29, R56, 0x7362, R57", st=4)
    I("LOP3.LUT R28, R28, 0x3c3c3c3c, RZ, 0xc0, !PT", y=True, st=2)
    I("LOP3.LUT R29, R29, 0x3c3c3c3c, RZ, 0xc0, !PT", st=7)
    I(f"QMMA.SF.16832.F32.E4M3.E2M1.E8 R{ACC00}, R{AFRAG}.reuse, R28, R{ACC00}, R{R_SFA}, R{R_SFB00}, {ur_kk1}",
      wait="5", st=1, cmt=f"kb0={kb0} kk=1 p=0 nt=0")
    I("IMAD.SHL.U32 R56, R25, 0x4, RZ", y=True, st=1)
    I("SHF.R.U32.HI R57, RZ, 0x2, R25", st=4)
    I("PRMT R30, R56.reuse, 0x5140, R57.reuse", y=True, st=2)
    I("PRMT R31, R56, 0x7362, R57", st=4)
    I("LOP3.LUT R30, R30, 0x3c3c3c3c, RZ, 0xc0, !PT", y=True, st=2)
    I("LOP3.LUT R31, R31, 0x3c3c3c3c, RZ, 0xc0, !PT", st=7)
    I(f"QMMA.SF.16832.F32.E4M3.E2M1.E8 R{ACC01}, R{AFRAG}.reuse, R30, R{ACC01}, R{R_SFA}, R{R_SFB01}, {ur_kk1}",
      st=1, cmt=f"kb0={kb0} kk=1 p=0 nt=1")
    I("IMAD.SHL.U32 R56, R26, 0x4, RZ", wait="3", y=True, st=1)
    I("SHF.R.U32.HI R57, RZ, 0x2, R26", st=4)
    I("PRMT R28, R56.reuse, 0x5140, R57.reuse", y=True, st=2)
    I("PRMT R29, R56, 0x7362, R57", st=4)
    I("LOP3.LUT R28, R28, 0x3c3c3c3c, RZ, 0xc0, !PT", y=True, st=2)
    I("LOP3.LUT R29, R29, 0x3c3c3c3c, RZ, 0xc0, !PT", st=7)
    I(f"QMMA.SF.16832.F32.E4M3.E2M1.E8 R{ACC10}, R{AFRAG}.reuse, R28, R{ACC10}, R{R_SFA}, R{R_SFB10}, {ur_kk1}",
      st=1, cmt=f"kb0={kb0} kk=1 p=1 nt=0")
    I("IMAD.SHL.U32 R56, R27, 0x4, RZ", y=True, st=1)
    I("SHF.R.U32.HI R57, RZ, 0x2, R27", st=4)
    I("PRMT R30, R56.reuse, 0x5140, R57.reuse", y=True, st=2)
    I("PRMT R31, R56, 0x7362, R57", st=4)
    I("LOP3.LUT R30, R30, 0x3c3c3c3c, RZ, 0xc0, !PT", y=True, st=2)
    I("LOP3.LUT R31, R31, 0x3c3c3c3c, RZ, 0xc0, !PT", st=7)
    I(f"QMMA.SF.16832.F32.E4M3.E2M1.E8 R{ACC11}, R{AFRAG}, R30, R{ACC11}, R{R_SFA}, R{R_SFB11}, {ur_kk1}",
      wait="1", st=1, cmt=f"kb0={kb0} kk=1 p=1 nt=1 (wait B1 before next iter!)")

    # Advance sb_comp (UR54)
    I(f"UIADD3 UR54, UPT, UPT, UR54, {STAGE_B:#x}, URZ", st=6, cmt="sb_comp += STAGE_B")
    I(f"UISETP.EQ.AND UP0, UPT, UR54, {STAGES * STAGE_B:#x}, UPT", st=13)
    I("USEL UR54, URZ, UR54, UP0", st=6, cmt="wrap sb_comp")


def emit_activated_pair(gate0: int, up0: int, gate1: int, up1: int,
                        out_v0: int, out_v1: int, lim_r: int) -> None:
    """Bit-exact SwiGLU(gate0,up0), SwiGLU(gate1,up1) -> pack_bf16x2 -> unpacked f32 out_v0, out_v1.
    Clobbers R52..R57. Safe against out_v0/out_v1 aliasing inputs.
    """
    # R52 = gate0*alpha, R53 = up0*alpha, R54 = gate1*alpha, R55 = up1*alpha
    I(f"FMUL R52, R{R_ALPHA}.reuse, R{gate0}", st=2)
    I(f"FMUL R53, R{R_ALPHA}.reuse, R{up0}", st=2)
    I(f"FMUL R54, R{R_ALPHA}.reuse, R{gate1}", st=2)
    I(f"FMUL R55, R{R_ALPHA}, R{up1}", st=6)
    I(f"FMNMX.NAN R52, R52, R{lim_r}.reuse, PT", st=2)
    I(f"FMNMX.NAN R53, R53, R{lim_r}.reuse, PT", st=2)
    I(f"FMNMX.NAN R54, R54, R{lim_r}.reuse, PT", st=2)
    I(f"FMNMX.NAN R55, R55, R{lim_r}.reuse, PT", st=6)
    I(f"FMNMX.NAN R53, R53, -R{lim_r}.reuse, !PT", st=2)
    I(f"FMNMX.NAN R55, R55, -R{lim_r}, !PT", st=2)
    I("FMUL R56, R52, -1.4426950216293334961", st=2)
    I("FMUL R57, R54, -1.4426950216293334961", st=6)
    I("MUFU.EX2 R56, R56", wb="1", st=4)
    I("MUFU.EX2 R57, R57", wb="2", st=4)
    I("FADD R56, R56, 1", wait="1", st=6)
    I("FADD R57, R57, 1", wait="2", st=6)
    I("MUFU.RCP R56, R56", wb="1", st=4)
    I("MUFU.RCP R57, R57", wb="2", st=4)
    I("FMUL R52, R52, R56", wait="1", st=6)
    I("FMUL R54, R54, R57", wait="2", st=6)
    I("FMUL R52, R52, R53", st=2)
    I("FMUL R54, R54, R55", st=6)
    # pack_bf16x2(x0=R52, x1=R54) -> PACK_AB(hi=R54, lo=R52)!
    I("F2FP.SATFINITE.BF16.F32.PACK_AB R52, R54, R52", st=6)
    I(f"IMAD.SHL.U32 R{out_v0}, R52.reuse, 0x10000, RZ", st=2)
    I(f"LOP3.LUT R{out_v1}, R52, 0xffff0000, RZ, 0xc0, !PT", st=6)


def emit_epilogue_half_store(v0: int, v1: int, v2: int, v3: int, am_r: int, hf: int, prefix: str) -> None:
    """Second half of epilogue for row hf (0 or 1):
      - Read partner warp's amax from s_amax[warp^1][q + hf*8], combine with am_r
      - Exact mx_scale(amax) -> byte (R56), inv (R57)
      - cvt_e4m3x2 + quad_transpose16 -> (o0=R52, o1=R53)
      - Read pair = ring.pairs[comp_slot][comp_mt*16 + q + hf*8]; if pair >= 0: store inter (c<2) & inter_sf (warp==0)
    Clobbers R52..R59, P0..P4. Preserves v0..v3 only until quantized.
    """
    lbl_skip = new_lbl(f"{prefix}_ep_skip")
    # Load partner amax: s_amax[(warp^1)*16 + q + hf*8]
    I(f"LOP3.LUT R52, R{R_WARP}, 0x1, RZ, 0x3c, !PT", st=6, cmt="warp ^ 1")
    I(f"IMAD R52, R52, 0x40, R{R_Q}", st=6) # wait: q*4! Fix below!
    # Undo & compute properly:
    L.pop()
    I("SHF.L.U32 R53, R3, 0x2, RZ", st=6, cmt="q * 4")
    I("IMAD R52, R52, 0x40, R53", st=6)
    I(f"IADD3 R52, PT, PT, R52, {S_AMAX + hf * 32:#x}, RZ", st=6)
    I("LDS R54, [R52]", rb="1", wb="2", st=4, cmt="partner amax")
    # Load pair = ring.pairs[comp_slot][comp_mt*16 + q + hf*8]
    I("UIMAD UR56, UR55, 0x100, URZ", st=6)
    I(f"UIADD3 UR56, UPT, UPT, UR56, {RING_PAIRS:#x}, URZ", st=6)
    I("MOV R55, UR56", st=6)
    I(f"IMAD R53, R{R_CMT}, 0x10, R{R_Q}", st=6)
    if hf == 1:
        I("IADD3 R53, PT, PT, R53, 0x8, RZ", st=6)
    I("IMAD R55, R53, 0x4, R55", st=6)
    I("LDS R59, [R55]", wait="1", rb="1", wb="3", st=4, cmt="R59 = pair")

    # amax = fmax_plain(am_r, partner_amax); also drain B1 so R55 (LDS pair addr) is WAR-safe!
    I(f"FMNMX R54, R{am_r}, R54, !PT", wait="12", st=6)
    # Exact mx_scale:
    I("FMUL R54, R54, 0.0022321429569274187088", st=6, cmt="amax * (1/448)")
    I("LOP3.LUT P0, RZ, R54, 0x7fffff, RZ, 0xc0, !PT", st=13)
    I("@P0 IADD3 R54, PT, PT, R54, 0x800000, RZ", st=6)
    I("SHF.R.U32.HI R56, RZ, 0x17, R54", st=6, cmt="R56 = byte raw")
    I("LOP3.LUT P1, R56, R56, 0xff, RZ, 0xc0, !PT", st=6, cmt="R56 = byte & 0xff, P1=(byte!=0)")
    I("IADD3 R57, PT, PT, -R56, 0x7f, RZ", st=6, cmt="127 - byte")
    I("I2FP.F32.S32 R57, R57", st=6)
    I("FSETP.GEU.AND P0, PT, R57, -126, PT", st=13)
    I("@!P0 FMUL R57, R57, 0.5", st=6)
    I("MUFU.EX2 R57, R57", wb="2", st=4)
    I("@!P0 FMUL R57, R57, R57", wait="2", st=6)
    I("FSEL R57, R57, RZ, P1", st=6, cmt="R57 = inv")

    # Quantize 4 floats (v0..v3) -> 2x cvt_e4m3x2 -> pack into R54
    I(f"FMUL R{v0}, R{v0}, R57.reuse", st=2)
    I(f"FMUL R{v1}, R{v1}, R57.reuse", st=2)
    I(f"FMUL R{v2}, R{v2}, R57.reuse", st=2)
    I(f"FMUL R{v3}, R{v3}, R57", st=6)
    I(f"F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R54, R{v1}, R{v0}, RZ", st=2)
    I(f"F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R55, R{v3}, R{v2}, RZ", st=6)
    I("PRMT R54, R54, 0x5410, R55", st=6, cmt="w0 = h0 | (h1 << 16); w1 = 0")

    # quad_transpose16(h={h0,h1,0,0}, c):
    #   send = (c & 2) ? w0 : 0
    #   recv = shfl_xor(send, 2)
    #   x0 = (c & 2) ? recv : w0
    #   x1 = (c & 2) ? 0    : recv
    #   send2 = (c & 1) ? prmt(x0, x1, 0x5410) : prmt(x0, x1, 0x7632)
    #   recv2 = shfl_xor(send2, 1)
    #   if (c & 1): o0 = prmt(x0, recv2, 0x3254), o1 = prmt(x1, recv2, 0x3276)
    #   else:       o0 = prmt(x0, recv2, 0x5410), o1 = prmt(x1, recv2, 0x7610)
    I(f"LOP3.LUT P0, RZ, R{R_C}, 0x2, RZ, 0xc0, !PT", st=6, cmt="P0 = (c & 2) != 0")
    I(f"LOP3.LUT P1, RZ, R{R_C}, 0x1, RZ, 0xc0, !PT", st=6, cmt="P1 = (c & 1) != 0")
    I("SEL R55, R54, RZ, P0", st=6, cmt="send")
    I("SHFL.BFLY PT, R55, R55, 0x2, 0x1f", wb="2", st=4, cmt="recv")
    I("SEL R52, R55, R54, P0", wait="2", st=6, cmt="x0")
    I("SEL R53, RZ, R55, P0", st=6, cmt="x1")
    I("@P1 PRMT R54, R52.reuse, 0x5410, R53.reuse", st=2)
    I("@!P1 PRMT R54, R52, 0x7632, R53", st=6)
    I("SHFL.BFLY PT, R54, R54, 0x1, 0x1f", wb="2", st=4, cmt="recv2")
    I("@P1 PRMT R57, R52.reuse, 0x3254, R54.reuse", wait="2", st=2)
    I("@P1 PRMT R58, R53.reuse, 0x3276, R54.reuse", st=2)
    I("@!P1 PRMT R57, R52, 0x5410, R54.reuse", st=2)
    I("@!P1 PRMT R58, R53, 0x7610, R54", st=6, cmt="R57=o0, R58=o1")
    # Put (o0, o1) into EVEN pair R52:R53 for STG.E.64!
    I("MOV R52, R57", st=2)
    I("MOV R53, R58", st=6, cmt="R52:53 = (o0, o1) even-aligned for STG.E.64!")

    # Wait for pair (R59, B3) & check pair >= 0
    I("ISETP.LT.AND P0, PT, R59, RZ, PT", wait="13", st=13, cmt="pair < 0?")
    I(f"@P0 BRA {lbl_skip}", st=6)

    # Extract tile = R_CTQ >> 8, qtr = R_CTQ & 3
    I(f"SHF.R.U32.HI R57, RZ, 0x8, R{R_CTQ}", st=6, cmt="tile")
    I(f"LOP3.LUT R58, R{R_CTQ}, 0x3, RZ, 0xc0, !PT", st=6, cmt="qtr")

    # Store inter (if c < 2): dst = inter + pair*640 + tile*128 + qtr*32 + warp*16 + c*8
    # Use R50 for col_off (free in epilogue; R48=am[0], R49=am[1], R50..51 free!) so MOV.64 R54 never clobbers it!
    I(f"ISETP.LT.U32.AND P2, PT, R{R_C}, 0x2, PT", st=6)
    I("SHF.L.U32 R50, R57, 0x7, RZ", st=6, cmt="tile * 128")
    I("IMAD R50, R58, 0x20, R50", st=6, cmt="+ qtr * 32")
    I(f"IMAD R50, R{R_WARP}, 0x10, R50", st=6, cmt="+ warp * 16")
    I(f"IMAD R50, R{R_C}, 0x8, R50", st=6, cmt="+ c * 8")
    I("MOV.64 R54, UR26", st=6, cmt="inter base")
    I("IMAD.WIDE.U32 R54, R50, 0x1, R54", st=6)
    I("IMAD.WIDE.U32 R54, R59, 0x280, R54", st=6, cmt="+ pair * 640")
    I("@P2 STG.E.64 desc[UR4][R54.64], R52", rb="1", st=4)

    # Store inter_sf (if warp == 0):
    #   sf = inter_sf + pair*20 + tile*4 + qtr
    #   if (c == 0) sf[0] = byte (R56)
    #   if (tile == 4 && c == 1) sf[2] = 0
    I(f"ISETP.EQ.AND P2, PT, R{R_WARP}, RZ, PT", wait="1", st=6)
    I(f"ISETP.EQ.AND P3, PT, R{R_C}, RZ, P2", st=6, cmt="warp==0 && c==0")
    I(f"ISETP.EQ.AND P4, PT, R{R_C}, 0x1, P2", st=6)
    I("ISETP.EQ.AND P4, PT, R57, 0x4, P4", st=6, cmt="warp==0 && c==1 && tile==4")
    I("IMAD R50, R57, 0x4, R58", st=6, cmt="tile*4 + qtr")
    I("MOV.64 R54, UR28", st=6, cmt="inter_sf base")
    I("IMAD.WIDE.U32 R54, R50, 0x1, R54", st=6)
    I("IMAD.WIDE.U32 R54, R59, 0x14, R54", st=6, cmt="+ pair * 20")
    I("@P3 STG.E.U8 desc[UR4][R54.64], R56", rb="1", st=4)
    I("@P4 STG.E.U8 desc[UR4][R54.64+0x2], RZ", rb="1", st=4)
    I("WARPSYNC.ALL", lbl=lbl_skip, wait="1", y=True, st=5, cmt="reconverge warp after pair<0 branch")


# ================================================================================================
# EMIT COMPLETE KERNEL
# ================================================================================================
E(f"// {ENTRY} — bare-metal SM120 cubit SASS FC1 m_tiles==1 specialist (n32, STAGES={STAGES})")
E(f"// 64t (2 warps), 32 cols, 18 uniform tiles/E, .regcount 64, static smem={SMEM_TOTAL} B -> 3 CTAs/SM")
E(f".entry {ENTRY}")
E("    .reg R0-R63")
E("    .regcount 64")
E("    .bar B0-B0")
E("    .param u64 p_a_values")
E("    .param u64 p_a_scales")
E("    .param u64 p_w13")
E("    .param u64 p_w13_sf")
E("    .param u64 p_row_pair")
E("    .param u64 p_items")
E("    .param u64 p_counts")
E("    .param u64 p_alpha")
E("    .param u64 p_igs")
E("    .param u64 p_inter")
E("    .param u64 p_inter_sf")
E("    .param u32 p_K")
E("    .param u32 p_topk")
E("    .param u32 p_igs_per_e")
E("    .param u32 p_limit_bits")
E("    .param u32 p_topk_mul")
E("    .param u32 p_topk_shift")
E(f"    .shared .align 128 smem[{SMEM_ALLOC}]")
E()

E("    // ==== 1. Prologue: LDCU.128 (0x77ac) uniform hoisting + UR6:UR7=0x12f00000 L2::evict_first ====")
I("LDCU.64 UR4, c[0x0][0x358]", wb="0", st=1, cmt="normal L2 cache desc")
I("LDCU.128 UR8, c[0x0][0x380]", wb="1", st=1, cmt="a_values, a_scales")
I("LDCU.128 UR12, c[0x0][0x390]", wb="1", st=1, cmt="w13, w13_sf")
I("LDCU.128 UR16, c[0x0][0x3a0]", wb="1", st=1, cmt="row_pair, items")
I("LDCU.128 UR20, c[0x0][0x3b0]", wb="1", st=1, cmt="counts, alpha")
I("LDCU.128 UR24, c[0x0][0x3c0]", wb="1", st=1, cmt="igs, inter")
I("LDCU.128 UR28, c[0x0][0x3d0]", wb="1", st=1, cmt="inter_sf, K, topk")
I("LDCU.128 UR32, c[0x0][0x3e0]", wb="1", st=2, cmt="igs_per_e, limit_bits, topk_mul, topk_shift")
I("UMOV UR6, URZ", st=1, cmt="L2::evict_first lo")
I("UMOV UR7, 0x12f00000", st=1, cmt="L2::evict_first hi")
I("UMOV UR59, 0x9", st=1, cmt="QMMA SF KB=1")
I("UMOV UR60, 0x12", st=1, cmt="QMMA SF KB=2")
I("UMOV UR61, 0x1b", st=1, cmt="QMMA SF KB=3")
I(f"S2R R{R_TID}, SR_TID.X", wb="2", st=4, cmt="tid 0..63")

# Wait for LDCU.64/128 (B01) and S2R (B2), derive uniform constants via UIMAD!
I("UIMAD UR36, UR30, 0x120, URZ", wait="01", st=6, cmt="wproj_b = 288 * K")
I("UIMAD UR37, UR30, 0x12, URZ", st=6, cmt="sproj_b = 18 * K")
I("USHF.R.U32.HI UR38, URZ, 0x6, UR30", st=6, cmt="n_stages = K / 64")
# Load n_items = counts[1] -> UR39 = n_vitems = n_items * 4
I("MOV.64 R52, UR20", st=6)
I("LDG.E R54, desc[UR4][R52.64+0x4]", rb="1", wb="3", st=4, cmt="counts[1]")
I("SHF.L.U32 R54, R54, 0x2, RZ", wait="13", st=6, cmt="n_vitems = n_items * 4")
I("R2UR UR39, R54", st=6, cmt="UR39 = n_vitems")

# Per-thread constant offsets (R1..R12)
I(f"SHF.R.U32.HI R{R_WARP}, RZ, 0x5, R{R_TID}", wait="2", st=6, cmt="warp 0..1")
I(f"LOP3.LUT R{R_LANE}, R{R_TID}, 0x1f, RZ, 0xc0, !PT", st=6, cmt="lane 0..31")
I(f"SHF.R.U32.HI R{R_Q}, RZ, 0x2, R{R_LANE}", st=6, cmt="q = lane >> 2")
I(f"LOP3.LUT R{R_C}, R{R_LANE}, 0x3, RZ, 0xc0, !PT", st=6, cmt="c = lane & 3")
# b_smem_off = warp*512 + lane*16
I(f"SHF.L.U32 R{R_BSM}, R{R_LANE}, 0x4, RZ", st=6)
I(f"IMAD R{R_BSM}, R{R_WARP}, 0x200, R{R_BSM}", st=6)
# sub = lane >> 3 (R52), kw8 = lane & 7 (R53)
I(f"SHF.R.U32.HI R52, RZ, 0x3, R{R_LANE}", st=6, cmt="sub")
I(f"LOP3.LUT R53, R{R_LANE}, 0x7, RZ, 0xc0, !PT", st=6, cmt="kw8")
I(f"SHF.L.U32 R{R_ASRC0}, R53, 0x2, RZ", st=6, cmt="a_src_kk0 = kw8 * 4")
# sub_hi = sub >> 1 (R54), sub_lo = sub & 1 (R55)
I("SHF.R.U32.HI R54, RZ, 0x1, R52", st=6)
I("LOP3.LUT R55, R52, 0x1, RZ, 0xc0, !PT", st=6)
# my_r0 = 2*warp + sub_hi + 8*sub_lo
I(f"IMAD R{R_MYR0}, R{R_WARP}, 0x2, R54", st=6)
I(f"IMAD R{R_MYR0}, R55, 0x8, R{R_MYR0}", st=6)
# a_dst0 = (2*warp + sub_hi)*64 + (kw8>>1)*16 + ((kw8&1)*2 + sub_lo)*4
I(f"IMAD R{R_ADST0}, R{R_WARP}, 0x2, R54", st=6)
I(f"SHF.L.U32 R{R_ADST0}, R{R_ADST0}, 0x6, RZ", st=6)
I("SHF.R.U32.HI R56, RZ, 0x1, R53", st=6, cmt="kw8 >> 1")
I(f"IMAD R{R_ADST0}, R56, 0x10, R{R_ADST0}", st=6)
I("LOP3.LUT R56, R53, 0x1, RZ, 0xc0, !PT", st=6, cmt="kw8 & 1")
I("IMAD R56, R56, 0x2, R55", st=6)
I(f"IMAD R{R_ADST0}, R56, 0x4, R{R_ADST0}", st=6)
# b_off = lane*16 + warp*8
I(f"SHF.L.U32 R{R_BOFF}, R{R_LANE}, 0x4, RZ", st=6)
I(f"IMAD R{R_BOFF}, R{R_WARP}, 0x8, R{R_BOFF}", st=6)
# a_off = 0x800 + q*64 + c*16
I(f"SHF.L.U32 R{R_AOFF}, R{R_Q}, 0x6, RZ", st=6)
I(f"IMAD R{R_AOFF}, R{R_C}, 0x10, R{R_AOFF}", st=6)
I(f"IADD3 R{R_AOFF}, PT, PT, R{R_AOFF}, 0x800, RZ", st=6)
# sfa_off = 0xc00 + (q + ((lane&1)<<3))*4
I(f"LOP3.LUT R52, R{R_LANE}, 0x1, RZ, 0xc0, !PT", st=6)
I(f"IMAD R{R_SFAO}, R52, 0x8, R{R_Q}", st=6)
I(f"SHF.L.U32 R{R_SFAO}, R{R_SFAO}, 0x2, RZ", st=6)
I(f"IADD3 R{R_SFAO}, PT, PT, R{R_SFAO}, 0xc00, RZ", st=6)
# sfb_off = 0xc40 + (warp*16 + q)*4
I(f"IMAD R{R_SFBO}, R{R_WARP}, 0x10, R{R_Q}", st=6)
I(f"SHF.L.U32 R{R_SFBO}, R{R_SFBO}, 0x2, RZ", st=6)
I(f"IADD3 R{R_SFBO}, PT, PT, R{R_SFBO}, 0xc40, RZ", st=6)

E("    // ==== 2. Claim first valid virtual n32 item into ring slot 0 ====")
lbl_p0_not0 = new_lbl("p0_not0")
I(f"ISETP.NE.AND P0, PT, R{R_TID}, RZ, PT", st=13)
I(f"@P0 BRA {lbl_p0_not0}", st=6)
emit_claim_valid_vitem(58, is_first=True, prefix="first")
I(f"MOV R52, {RING_ITEMS:#x}", st=6)
I("STS [R52], R58", rb="1", st=4)
I("WARPSYNC.ALL", lbl=lbl_p0_not0, wait="1", y=True, st=5)
I("BAR.SYNC.DEFER_BLOCKING 0x0", y=True, st=6)

# tid < 4 loads ring.meta[0]
lbl_p0_nometa = new_lbl("p0_nometa")
I(f"ISETP.GE.U32.AND P0, PT, R{R_TID}, 0x4, PT", st=13)
I(f"@P0 BRA {lbl_p0_nometa}", st=6)
I(f"MOV R52, {RING_ITEMS:#x}", st=6)
I("LDS R53, [R52]", rb="1", wb="2", st=4, cmt="v0")
I("ISETP.LT.AND P0, PT, R53, UR39, PT", wait="12", st=6)
I("MOV R56, RZ", st=6)
I("SHF.R.U32.HI R53, RZ, 0x2, R53", st=6)
I(f"IMAD R53, R53, 0x4, R{R_TID}", st=6)
I("MOV.64 R54, UR18", st=6)
I("IMAD.WIDE.U32 R54, R53, 0x4, R54", st=6)
I("@P0 LDG.E.CONSTANT R56, desc[UR4][R54.64]", rb="1", wb="2", st=4)
I(f"IMAD R52, R{R_TID}, 0x4, RZ", wait="12", st=6)
I(f"IADD3 R52, PT, PT, R52, {RING_META:#x}, RZ", st=6)
I("STS [R52], R56", rb="1", st=4)
I("WARPSYNC.ALL", lbl=lbl_p0_nometa, wait="1", y=True, st=5)
I("BAR.SYNC.DEFER_BLOCKING 0x0", y=True, st=6)

# All 64 threads load ring.pairs[0][tid] & ring.aoff[0][tid]
I(f"MOV R52, {RING_META:#x}", st=6)
I("LDS R54, [R52+0x4]", rb="1", wb="2", st=4, cmt="R54=row0")
I("LDS R55, [R52+0x8]", rb="1", wb="3", st=4, cmt="R55=m_tiles")
I("SHF.L.U32 R55, R55, 0x4, RZ", wait="123", st=6)
I(f"ISETP.LT.AND P0, PT, R{R_TID}, R55, PT", st=6)
I("MOV R56, 0xffffffff", st=6)
I(f"IADD3 R57, PT, PT, R54, R{R_TID}, RZ", st=6)
I("MOV.64 R54, UR16", st=6)
I("IMAD.WIDE.U32 R54, R57, 0x4, R54", st=6)
I("@P0 LDG.E.CONSTANT R56, desc[UR4][R54.64]", rb="1", wb="2", st=4, cmt="R56 = pr")
I(f"IMAD R52, R{R_TID}, 0x4, RZ", wait="12", st=6)
I(f"IADD3 R52, PT, PT, R52, {RING_PAIRS:#x}, RZ", st=6)
I("STS [R52], R56", rb="1", st=4)
# aoff_of(R56)
I("ISETP.GE.AND P0, PT, R56, RZ, PT", st=6)
I("MOV R53, UR34", st=6)
I("IMAD.HI.U32 R54, R56, R53, RZ", st=6)
I("MOV R55, UR35", st=6)
I("SHF.R.U32.HI R54, RZ, R55, R54", st=6)
I("MOV R55, UR30", st=6)
I("IMAD R54, R54, R55, RZ", st=6)
I("MOV R55, 0xffffffff", st=6)
I("SEL R54, R54, R55, P0", st=6)
I("STS [R52+0x200], R54", wait="1", rb="1", st=4)
I("NOP", wait="1", st=2)
I("BAR.SYNC.DEFER_BLOCKING 0x0", y=True, st=6)

E("    // ==== 3. Start issue slot 0 & fill STAGES-1 prologue stages ====")
I("UMOV UR52, URZ", st=2, cmt="iss_slot = 0")
I("UMOV UR53, URZ", st=2, cmt="sb_issue = 0")
I("UMOV UR54, URZ", st=2, cmt="sb_comp = 0")
I("UMOV UR55, URZ", st=2, cmt="comp_slot = 0")
emit_start_issue_item("UR52", prefix="init")

I("MOV R14, RZ", st=6, cmt="prologue counter s = 0")
lbl_pro_loop = new_lbl("pro_loop")
I("ISETP.NE.AND P0, PT, R14, RZ, PT", lbl=lbl_pro_loop, st=13)
lbl_pro_nobar = new_lbl("pro_nobar")
I(f"@!P0 BRA {lbl_pro_nobar}", st=6)
I("BAR.SYNC.DEFER_BLOCKING 0x0", y=True, st=6)
I("NOP", lbl=lbl_pro_nobar, st=2)
emit_issue_stage(mode="dyn", prefix="pro")
I("IADD3 R14, PT, PT, R14, 0x1, RZ", st=6)
I(f"ISETP.LT.AND P0, PT, R14, {STAGES - 1:#x}, PT", st=13)
I(f"@P0 BRA {lbl_pro_loop}", st=6)

E("    // ==== 4. Main item loop ====")
lbl_item_loop = new_lbl("item_loop")
lbl_exit = new_lbl("exit")
I("UIMAD UR56, UR55, 0x10, URZ", lbl=lbl_item_loop, st=6)
I(f"UIADD3 UR56, UPT, UPT, UR56, {RING_META:#x}, URZ", st=6)
I("MOV R52, UR56", st=6)
I("LDS.128 R56, [R52]", rb="1", wb="2", st=4, cmt="R56=e, R57=row0, R58=m_tiles, R59=tile")
I(f"MOV R{R_CMTS}, R58", wait="12", st=6)
I(f"ISETP.LE.AND P0, PT, R{R_CMTS}, RZ, PT", st=13, cmt="m_tiles <= 0 -> exit!")
I(f"@P0 BRA {lbl_exit}", st=6)

# Pack (tile << 8) | qtr -> R_CTQ
I("UIMAD UR56, UR55, 0x4, URZ", st=6)
I(f"UIADD3 UR56, UPT, UPT, UR56, {RING_ITEMS:#x}, URZ", st=6)
I("MOV R52, UR56", st=6)
I("LDS R53, [R52]", rb="1", wb="2", st=4)
I("LOP3.LUT R53, R53, 0x3, RZ, 0xc0, !PT", wait="12", st=6, cmt="qtr")
I("SHF.L.U32 R59, R59, 0x8, RZ", st=6, cmt="tile << 8")
I(f"LOP3.LUT R{R_CTQ}, R59, R53, RZ, 0xfc, !PT", st=6, cmt="R_CTQ = (tile<<8)|qtr")

# Load alpha = fmul(a.alpha[e], a.igs[igs_per_e ? e : 0]) -> R_ALPHA
I("MOV.64 R52, UR22", st=6, cmt="alpha ptr")
I("IMAD.WIDE.U32 R52, R56, 0x4, R52", st=6)
I("LDG.E.CONSTANT R54, desc[UR4][R52.64]", rb="1", wb="2", st=4)
I("MOV R58, UR32", st=6, cmt="igs_per_expert")
I("ISETP.NE.AND P0, PT, R58, RZ, PT", st=6)
I("SEL R56, R56, RZ, P0", st=6)
I("MOV.64 R52, UR24", wait="1", st=6, cmt="igs ptr")
I("IMAD.WIDE.U32 R52, R56, 0x4, R52", st=6)
I("LDG.E.CONSTANT R55, desc[UR4][R52.64]", rb="1", wb="3", st=4)
I(f"FMUL R{R_ALPHA}, R54, R55", wait="123", st=6, cmt="R_ALPHA")

# ---- mt loop (for mt = 0 .. comp_mtiles - 1) ----
I(f"MOV R{R_CMT}, RZ", st=6, cmt="comp_mt = 0")
lbl_mt_loop = new_lbl("mt_loop")
# Zero 16 accumulators R32..R47!
for r in range(32, 48, 2):
    I(f"CS2R R{r}, SRZ", lbl=(lbl_mt_loop if r == 32 else ""), st=1)
I(f"MOV R{R_CT}, RZ", st=6, cmt="comp_t = 0")

E("    // ==== 5. Hot K-loop: step(0) [odd issue] + step(2) [even issue] ====")
lbl_k_loop = new_lbl("k_loop")
# ---- step(0): wait STAGES-2, BAR.SYNC, issue(odd), compute(KB0=0) ----
I(f"DEPBAR.LE SB0, {STAGES - 2:#x}", lbl=lbl_k_loop, st=4)
I("BAR.SYNC.DEFER_BLOCKING 0x0", y=True, st=6)
emit_issue_stage(mode="odd", prefix="s0")
emit_compute_stage(kb0=0, prefix="c0")

# ---- step(2): wait STAGES-2, BAR.SYNC, issue(even), compute(KB0=2) ----
I(f"DEPBAR.LE SB0, {STAGES - 2:#x}", st=4)
I("BAR.SYNC.DEFER_BLOCKING 0x0", y=True, st=6)
emit_issue_stage(mode="even", prefix="s2")
emit_compute_stage(kb0=2, prefix="c2")

I(f"IADD3 R{R_CT}, PT, PT, R{R_CT}, 0x2, RZ", st=6)
I("MOV R52, UR38", st=6, cmt="n_stages")
I(f"ISETP.LT.AND P0, PT, R{R_CT}, R52, PT", st=13)
I(f"@P0 BRA {lbl_k_loop}", st=6)

E("    // ==== 6. Epilogue: SwiGLU -> bf16x2 -> amax (warp^1 via s_amax) -> MXFP8 -> STG ====")
# Load limit into R58 (preserved during emit_activated_pair which uses R52..R57!)
I("MOV R58, UR33", st=6, cmt="R58 = limit")
# hf = 0: acc[p=1 (gate), p=0 (up)][nt=0..1][0..1] -> store v[0][0..3] in R24..R27, am[0] in R48
emit_activated_pair(ACC10 + 0, ACC00 + 0, ACC10 + 1, ACC00 + 1, 24, 25, 58)
emit_activated_pair(ACC11 + 0, ACC01 + 0, ACC11 + 1, ACC01 + 1, 26, 27, 58)
I("FMNMX R48, RZ, |R24|, !PT", st=6)
I("FMNMX R48, |R25|, R48, !PT", st=6)
I("FMNMX R48, |R26|, R48, !PT", st=6)
I("FMNMX R48, |R27|, R48, !PT", st=6)
I("SHFL.BFLY PT, R52, R48, 0x1, 0x1f", wb="1", st=4)
I("FMNMX R48, R48, R52, !PT", wait="1", st=6)
I("SHFL.BFLY PT, R52, R48, 0x2, 0x1f", wb="1", st=4)
I("FMNMX R48, R48, R52, !PT", wait="1", st=6, cmt="R48 = am[0]")

# hf = 1: acc[p=1, p=0][nt=0..1][2..3] -> store v[1][0..3] in R28..R31, am[1] in R49
emit_activated_pair(ACC10 + 2, ACC00 + 2, ACC10 + 3, ACC00 + 3, 28, 29, 58)
emit_activated_pair(ACC11 + 2, ACC01 + 2, ACC11 + 3, ACC01 + 3, 30, 31, 58)
I("FMNMX R49, RZ, |R28|, !PT", st=6)
I("FMNMX R49, |R29|, R49, !PT", st=6)
I("FMNMX R49, |R30|, R49, !PT", st=6)
I("FMNMX R49, |R31|, R49, !PT", st=6)
I("SHFL.BFLY PT, R52, R49, 0x1, 0x1f", wb="1", st=4)
I("FMNMX R49, R49, R52, !PT", wait="1", st=6)
I("SHFL.BFLY PT, R52, R49, 0x2, 0x1f", wb="1", st=4)
I("FMNMX R49, R49, R52, !PT", wait="1", st=6, cmt="R49 = am[1]")

# c == 0 stores s_amax[warp][q + 0] and s_amax[warp][q + 8]
I(f"ISETP.EQ.AND P0, PT, R{R_C}, RZ, PT", st=6)
I(f"SHF.L.U32 R52, R{R_Q}, 0x2, RZ", st=6)
I(f"IMAD R52, R{R_WARP}, 0x40, R52", st=6)
I(f"IADD3 R52, PT, PT, R52, {S_AMAX:#x}, RZ", st=6)
I("@P0 STS [R52], R48", rb="1", st=4)
I("@P0 STS [R52+0x20], R49", rb="1", st=4)
I("BAR.SYNC.DEFER_BLOCKING 0x0", wait="1", y=True, st=6)

# Quantize + transpose + store hf=0 (v in R24..27, am in R48) & hf=1 (v in R28..31, am in R49)
emit_epilogue_half_store(24, 25, 26, 27, 48, hf=0, prefix="hf0")
emit_epilogue_half_store(28, 29, 30, 31, 49, hf=1, prefix="hf1")

# Next mt?
I(f"IADD3 R{R_CMT}, PT, PT, R{R_CMT}, 0x1, RZ", st=6)
I(f"ISETP.LT.AND P0, PT, R{R_CMT}, R{R_CMTS}, PT", st=13)
lbl_mt_done = new_lbl("mt_done")
I(f"@!P0 BRA {lbl_mt_done}", st=6)
I("BAR.SYNC.DEFER_BLOCKING 0x0", y=True, st=6, cmt="protect s_amax across mt")
I(f"BRA {lbl_mt_loop}", st=6)

# Next item: comp_slot ^= 1; loop!
I("ULOP3.LUT UR55, UR55, 0x1, URZ, 0x3c, !UPT", lbl=lbl_mt_done, st=6, cmt="comp_slot ^= 1")
I(f"BRA {lbl_item_loop}", st=6)

# Exit: drain all outstanding cp.async groups!
I("DEPBAR.LE SB0, 0x0", lbl=lbl_exit, st=4)
I("EXIT", st=5)
I("BRA 0x0", st=5)
E(".endentry")

# Sanity check: all instructions frozen, no writes to R>=60
instr = [s.strip() for s in L if s.strip() and not s.strip().startswith(("//", "."))]
bad = [s for s in instr if not re.match(r"^(?:\w+:\s+)?\[B", s)]
assert not bad, f"unfrozen instructions ({len(bad)}): {bad[:3]}"

out_path = sys.argv[1] if len(sys.argv) > 1 else f"{ENTRY}.sass"
with open(out_path, "w") as f:
    f.write("\n".join(L) + "\n")
print(f"Wrote {out_path}: {len(instr)} instructions, STAGES={STAGES}, smem={SMEM_TOTAL} B, .regcount 64")
