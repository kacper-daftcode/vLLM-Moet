#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate bare-metal SM120 cubit SASS `mxfp8_gemv_v4b` (optimized v4):
  1. Zero-padding XOR swizzle (1024 B/slot instead of 1280 B/slot, STILL 0 SMEM bank
     conflicts on both LDGSTS.128 write and LDS.64 read!) + `s_red` overlaid at SMEM 0x0:
       - w8r2 ldgsts: 32 KB (3 CTA/SM) -> 24 KB (4 CTA/SM MAX occupancy!)
       - w8r3 ldgsts: 42 KB (2 CTA/SM) -> 32 KB (3 CTA/SM!)
       - w8r4 ldgsts: 52 KB (1 CTA/SM) -> 40 KB (2 CTA/SM!)
       - w10r4 ldgsts: 66 KB (1 CTA/SM) -> 50 KB (2 CTA/SM!)
       - w4r2 ldgsts: 12 KB (8 CTA/SM!)
  2. Native SM120 `QMMA.SF.16832.F32.E4M3.E4M3.E8` (0x47a) with hardware UR byte selectors
     (URZ=0x00, UR8=0x09, UR9=0x12, UR10=0x1b), dual FP32 accumulators (R40..43, R44..47)
     at exact 16-cycle MMA spacing.
  3. Direct `LDGSTS.E.BYPASS.128` on `UR6:UR7 = 0x12f00000` (L2::evict_first) for B.
  4. Overlapped A prefetch: unit u+1's A LDGSTS.E.128 launches inside unit u's kb=3 window!
  5. Tight interleaved prologue (0 DEP_VERIFY / 0 HAZ / 0 VERIFY / 0 FLOW / 0 TENSOR / 0 SWAR).
"""
from __future__ import annotations

import argparse
import re


def gen_v4b_sass(
    K: int,
    wk: int = 8,
    ring_depth: int = 2,
    pdl: int = 1,
    pre_units: int = 0,
    entry: str | None = None,
    a_mode: str = "ldgsts",
    b_sf_hint: str = "LDG.E.EF",
    stg_hint: str = "STG.E",
) -> str:
    assert K % 128 == 0
    units = K // 128
    assert units % wk == 0, f"units={units} must be divisible by wk={wk}"
    nu = units // wk
    assert 1 <= nu <= 6, f"nu={nu} supported in [1..6]"
    ring = min(ring_depth, nu)
    assert 1 <= ring <= 4
    assert wk * 128 <= 2047, f"wk*128={wk * 128} exceeds LDGSTS signed 12-bit imm"
    assert pdl in (0, 1, 2, 3)
    assert a_mode in ("ldgsts", "ldg64")
    if a_mode == "ldg64":
        assert ring <= 2, "ldg64 uses B0/B1/B4/B5 for A+LDS, so ring <= 2"
    pre = ring if pre_units <= 0 else min(pre_units, ring)
    assert 1 <= pre <= ring
    if entry is None:
        psuf = f"_pre{pre}" if pre != ring else ""
        entry = f"mxfp8_gemv_v4b_{a_mode}_k{K}_w{wk}_r{ring}{psuf}_p{pdl}"

    # Zero-padding XOR swizzle: 1024 B/slot (0x400), 0 bank conflicts on write & read!
    SLOT_B = 1024
    SLOTS_PER_WARP = ring + (1 if a_mode == "ldgsts" else 0)
    WSTRIDE = SLOTS_PER_WARP * SLOT_B
    RED_B = wk * 32 * 8
    SMEM = max(wk * WSTRIDE, RED_B)
    A_SLOT_OFF = ring * SLOT_B  # immediately after B slots in the SAME warp SMEM slice!
    UNIT_STEP_B = wk * 128
    SF_STEP_B = wk * 512

    L: list[str] = []

    def E(s: str = "") -> None:
        L.append(s)

    def I(txt: str, wait: str = "", rb: str = "-", wb: str = "-", y: bool = False, st: int = 1, cmt: str = "") -> None:
        w = "".join(str(i) if str(i) in wait else "-" for i in range(6))
        s = f"    [B{w}:R{rb}:W{wb}:{'Y' if y else '-'}:S{st:02d}] {txt} ;"
        if cmt:
            s += f"  // {cmt}"
        L.append(s)

    # Register map (strictly R0..R59 -> .regcount 64!):
    #   R0..R3   : scratch
    #   R4       : R_gdst (XOR-swizzled LDGSTS dst for rows 0..3; rows 4..7 is +0x200; A is +A_SLOT_OFF)
    #   R5,R57,R58,R59 : R_lds_kb[0..3] (XOR-swizzled LDS.64 src for kb=0..3; B slot s is +s*0x400, A is +A_SLOT_OFF)
    #   R6:R7    : R_bsf  (B_sf base for unit 0)
    #   R8:R9    : R_asf  (A_sf base for unit 0)
    #   R10:R11  : R_b0_lo (B rows 0..3 base for units 0..2)
    #   R12:R13  : R_b1_lo (B rows 4..7 base for units 0..2)
    #   --- ldgsts A-mode ---
    #   R14:R15  : R_a0_lo (A rows 0..3 base for units 0..2)
    #   R16:R17  : R_a1_lo (A rows 4..7 base for units 0..2)
    #   R18:R19  : R_a0_hi (if nu > 3)
    #   R20:R21  : R_a1_hi (if nu > 3)
    #   R22:R23  : A LDS.64 temp pair
    #   --- ldg64 A-mode ---
    #   R14:R15  : R_aptr (A direct ptr for unit 0)
    #   R16..R23 : A_buf (4 x uint2)
    #   --- shared ---
    #   R24..R27 : Ra_even (R25=0, R27=0)
    #   R28..R31 : Ra_odd  (R29=0, R31=0)
    #   R32..R33 : Rb_even
    #   R34..R35 : Rb_odd
    #   R36..R39 : R_sfb[0..3]
    #   R40..R43 : AccA (kb 0, 2)
    #   R44..R47 : AccB (kb 1, 3)
    #   R48:R49  : R_b0_hi (if nu > 3)
    #   R50:R51  : R_b1_hi (if nu > 3)
    #   R52      : R_sfa
    #   R53      : R_warp
    #   R54      : R_lane
    #   R55      : R_g
    #   R56      : R_tig

    LDS_REGS = (5, 57, 58, 59)

    def slot_of(u: int) -> int:
        return u % ring

    def bar_of(u: int) -> int:
        return 2 + (u % ring)

    def sfb_reg(u: int) -> int:
        return 36 + (u % 4)

    use_bias = nu >= 3

    def pair_and_off(u: int, lo0: int, lo1: int, hi0: int, hi1: int) -> tuple[int, int, int]:
        if u < 3:
            off = (u - 1) * UNIT_STEP_B if use_bias else u * UNIT_STEP_B
            return lo0, lo1, off
        off = (u - 4) * UNIT_STEP_B
        assert -2048 <= off <= 2047
        return hi0, hi1, off

    def fmt_off(off: int) -> str:
        if off == 0:
            return ""
        return f"+{off:#x}" if off > 0 else f"-{(-off):#x}"

    def emit_b_unit(u: int, cmt: str = "") -> None:
        sl = slot_of(u)
        wb = str(bar_of(u))
        b0, b1, goff = pair_and_off(u, 10, 12, 48, 50)
        soff0 = sl * SLOT_B
        soff1 = soff0 + 512  # rows 4..7 have IDENTICAL XOR mask (r&3)<<1!
        sf_off = u * SF_STEP_B
        I(f"LDGSTS.E.BYPASS.128 [R4+{soff0:#x}], desc[UR6][R{b0}.64{fmt_off(goff)}]",
          wb=wb, st=4, cmt=f"B u={u} rows0-3 -> slot {sl} (W{wb}){cmt}")
        I(f"LDGSTS.E.BYPASS.128 [R4+{soff1:#x}], desc[UR6][R{b1}.64{fmt_off(goff)}]",
          wb=wb, st=4, cmt=f"B u={u} rows4-7 -> slot {sl} (W{wb})")
        I(f"@P1 {b_sf_hint} R{sfb_reg(u)}, desc[UR4][R6.64{fmt_off(sf_off)}]",
          wb=wb, st=4, cmt=f"B_sf u={u} -> R{sfb_reg(u)} (W{wb})")

    def emit_a_ldgsts_data(u: int, cmt: str = "") -> None:
        a0, a1, goff = pair_and_off(u, 14, 16, 18, 20)
        I(f"LDGSTS.E.128 [R4+{A_SLOT_OFF:#x}], desc[UR4][R{a0}.64{fmt_off(goff)}]",
          wb="0", st=4, cmt=f"A u={u} rows0-3 -> smem (W0){cmt}")
        I(f"@P5 LDGSTS.E.128 [R4+{A_SLOT_OFF + 512:#x}], desc[UR4][R{a1}.64{fmt_off(goff)}]",
          wb="0", st=4, cmt=f"A u={u} rows4-7 if M>4 (W0)")

    def emit_a_ldgsts_sf(u: int) -> None:
        sf_off = u * SF_STEP_B
        I(f"@P2 LDG.E R52, desc[UR4][R8.64{fmt_off(sf_off)}]",
          wb="0", st=4, cmt=f"A_sf u={u} -> R52 (W0)")

    def emit_a_unit_ldg64(u: int, cmt: str = "") -> None:
        base_off = u * UNIT_STEP_B
        sf_off = u * SF_STEP_B
        I(f"@P0 LDG.E.64 R16, desc[UR4][R14.64{fmt_off(base_off)}]",
          wb="0", st=4, cmt=f"A u={u} kb=0 (W0){cmt}")
        I(f"@P0 LDG.E.64 R18, desc[UR4][R14.64{fmt_off(base_off + 32)}]",
          wb="1", st=4, cmt=f"A u={u} kb=1 (W1)")
        I(f"@P0 LDG.E.64 R20, desc[UR4][R14.64{fmt_off(base_off + 64)}]",
          wb="4", st=4, cmt=f"A u={u} kb=2 (W4)")
        I(f"@P2 LDG.E R52, desc[UR4][R8.64{fmt_off(sf_off)}]",
          wb="5", st=4, cmt=f"A_sf u={u} -> R52 (W5)")

    E(f"// {entry} — SM120 bare-metal cubit SASS QMMA.SF + LDGSTS.E.BYPASS.128 + XOR swizzle")
    E(f"// K={K}, WK={wk} ({wk * 32}t), NU={nu}, RING={ring}, PRE={pre}, PDL={pdl}, A={a_mode}, SMEM={SMEM} B, .regcount 64")
    E(f".entry {entry}")
    E("    .reg R0-R59")
    E("    .regcount 64")
    E("    .bar B0-B0")
    E("    .param u64 p_A")
    E("    .param u64 p_A_sf")
    E("    .param u64 p_B")
    E("    .param u64 p_B_sf")
    E("    .param u64 p_C")
    E("    .param u32 p_M")
    E("    .param u32 p_N")
    E("    .param u32 p_K")
    E("    .param u32 p_nkt")
    E("    .param u32 p_ldc")
    E(f"    .shared .align 16 smem[{SMEM}]")
    E()

    E("    // ---- fast interleaved prologue (distinct LDCU barriers, UR chains hidden behind GPR work) ----")
    I("S2R R0, SR_TID.X", wb="0", st=1, cmt="tid (W0)")
    I("S2UR UR28, SR_CTAID.X", wb="1", st=1, cmt="bx (W1)")
    I("LDCU.64 UR4, c[0x0][0x358]", wb="2", st=1, cmt="default desc (W2)")
    I("LDCU.128 UR12, c[0x0][0x380]", wb="3", st=1, cmt="A, A_sf (W3)")
    I("LDCU.128 UR16, c[0x0][0x390]", wb="4", st=1, cmt="B, B_sf (W4)")
    I("LDCU.128 UR20, c[0x0][0x3a0]", wb="5", st=2, cmt="C, M, N (W5)")
    I("UMOV UR6, URZ", st=1, cmt="L2EF lo")
    I("UMOV UR7, 0x12f00000", st=1, cmt="L2EF hi")
    I("UMOV UR8, 0x9", st=1, cmt="kb=1")
    I("UMOV UR9, 0x12", st=1, cmt="kb=2")
    I("UMOV UR10, 0x1b", st=2, cmt="kb=3")

    # Decode tid (wait B0), immediately issue 5th LDCU.128 on W0
    I("SHF.R.U32.HI R53, RZ, 0x5, R0", wait="0", st=1, cmt="warp = tid >> 5")
    I("LDCU.128 UR24, c[0x0][0x3b0]", wb="0", st=1, cmt="K, nkt, ldc (W0)")
    I("LOP3.LUT R54, R0, 0x1f, RZ, 0xc0, !PT", st=6, cmt="lane = tid & 31")
    I("SHF.R.U32.HI R55, RZ, 0x2, R54", st=1, cmt="g = lane >> 2")
    I("LOP3.LUT R56, R54, 0x3, RZ, 0xc0, !PT", st=1, cmt="tig = lane & 3")
    I("SHF.R.U32.HI R0, RZ, 0x3, R54", st=1, cmt="lr0 = lane >> 3 (0..3)")
    I("LOP3.LUT R1, R54, 0x7, RZ, 0xc0, !PT", st=3, cmt="c = lane & 7")

    # Start uniform CTA math (wait B012345), interleaved with XOR-swizzled R4 & R_lds_kb[0..3]!
    I("USHF.L.U32 UR34, UR28, 0x3, URZ", wait="012345", st=1, cmt="n0 = bx * 8")
    I("USHF.R.U32.HI UR29, URZ, 0x4, UR28", st=1, cmt="mt = bx >> 4")
    I("USHF.R.U32.HI UR30, URZ, 0x2, UR28", st=1, cmt="bx >> 2")
    I("ULOP3.LUT UR31, UR28, 0x3, URZ, 0xc0, !UPT", st=1, cmt="bx & 3")
    # Interleave GPR XOR-swizzled R4 = warp*WSTRIDE + lr0*128 + ((c ^ (lr0<<1)) << 4) (>=13 cyc for URs!)
    I("SHF.L.U32 R2, R0, 0x1, RZ", st=2, cmt="lr0 << 1")
    I(f"IMAD R4, R53, {WSTRIDE:#x}, RZ", st=2, cmt="warp * WSTRIDE")
    I("SHF.L.U32 R3, R0, 0x7, RZ", st=4, cmt="lr0 * 128")
    I("LOP3.LUT R2, R1, R2, RZ, 0x3c, !PT", st=2, cmt="c_swiz = c ^ (lr0<<1)  [0x3c = A^B]")
    I("IADD3 R4, PT, PT, R4, R3, RZ", st=4, cmt="warp*WSTRIDE + lr0*128")
    I("SHF.L.U32 R2, R2, 0x4, RZ", st=6, cmt="c_swiz * 16")
    I("IADD3 R4, PT, PT, R4, R2, RZ", st=1, cmt="R4 = XOR-swizzled LDGSTS dst!")
    # Now >= 19 cyc past UR29/30/31/34! Next uniform stage:
    I("UIMAD UR29, UR29, UR25, URZ", st=1, cmt="mt * nkt")
    I("ULOP3.LUT UR30, UR30, 0x3, URZ, 0xc0, !UPT", st=1, cmt="a = (bx >> 2) & 3")
    I("USHF.L.U32 UR31, UR31, 0x3, URZ", st=1, cmt="b_base = (bx & 3) * 8")
    I("UIMAD.WIDE.U32 UR32, UR34, UR24, UR16", st=1, cmt="UR32:33 = B + n0 * K")
    # Interleave GPR: compute lo = c*16 in R1, base_lds = warp*WSTRIDE + g*128 + tig*8, g0 = g&3!
    I("SHF.L.U32 R1, R1, 0x4, RZ", st=2, cmt="lo = (lane & 7) * 16")
    I(f"IMAD R2, R53, {WSTRIDE:#x}, RZ", st=2, cmt="warp * WSTRIDE")
    I("SHF.L.U32 R3, R55, 0x7, RZ", st=4, cmt="g * 128")
    I("LOP3.LUT R36, R55, 0x3, RZ, 0xc0, !PT", st=2, cmt="g0 = g & 3")
    I("IADD3 R2, PT, PT, R2, R3, RZ", st=5, cmt="warp*WSTRIDE + g*128")
    I("IMAD R2, R56, 0x8, R2", st=6, cmt="base_lds = warp*WSTRIDE + g*128 + tig*8")
    # Now >= 16 cyc past UR29! Stage 3 of uniform B_sf:
    I("USHF.L.U32 UR29, UR29, 0x9, URZ", st=1, cmt="mt * nkt * 512")
    # Interleave R_lds_kb[0..3] = base_lds + (kb ^ g0) * 32 into R5, R57, R58, R59!
    I("SHF.L.U32 R3, R36, 0x5, RZ", st=2, cmt="(0 ^ g0) * 32")
    I("LOP3.LUT R37, R36, 0x1, RZ, 0x3c, !PT", st=2, cmt="1 ^ g0")
    I("LOP3.LUT R38, R36, 0x2, RZ, 0x3c, !PT", st=2, cmt="2 ^ g0")
    I("LOP3.LUT R39, R36, 0x3, RZ, 0x3c, !PT", st=2, cmt="3 ^ g0")
    I("IADD3 R5, PT, PT, R2, R3, RZ", st=2, cmt="R5 = lds_kb0")
    I("IMAD R57, R37, 0x20, R2", st=2, cmt="R57 = lds_kb1")
    I("IMAD R58, R38, 0x20, R2", st=2, cmt="R58 = lds_kb2")
    I("IMAD R59, R39, 0x20, R2", st=1, cmt="R59 = lds_kb3")
    # Now >= 15 cyc past UR29! Stage 4 of uniform B_sf:
    I("UIMAD UR29, UR31, 0x10, UR29", st=1, cmt="+ b_base * 16")
    # Interleave predicates + max_r = N - 1 - n0 + lr1 = lr0 + 4!
    I("MOV R22, UR22", st=1, cmt="M")
    I("MOV R2, UR23", st=1, cmt="N")
    I("MOV R3, UR34", st=2, cmt="n0")
    I("ISETP.EQ.AND P1, PT, R56, RZ, PT", st=2, cmt="P1_tmp: tig == 0")
    I("ISETP.LT.AND P0, PT, R55, R22, PT", st=2, cmt="P0: g < M")
    if a_mode == "ldgsts":
        I("ISETP.GT.AND P5, PT, R22, 0x4, PT", st=2, cmt="P5: M > 4")
    I("IADD3 R23, PT, PT, R2, -0x1, RZ", st=4, cmt="N - 1")
    # Now >= 14 cyc past UR29! Stage 5 of uniform B_sf:
    I("UIMAD UR29, UR30, 0x4, UR29", st=1, cmt="+ a * 4")
    # Interleave GPR clamp + B_sf/A_sf thread offsets!
    I("IADD3 R23, PT, PT, R23, -R3, RZ", st=2, cmt="max_r = N - 1 - n0")
    I("IADD3 R36, PT, PT, R3, R55, RZ", st=2, cmt="n0 + g")
    I("IADD3 R3, PT, PT, R0, 0x4, RZ", st=2, cmt="lr1 = lr0 + 4")
    I("ISETP.LT.AND P2, PT, R55, R22, P1", st=2, cmt="P2: tig==0 && g < M (>=14 cyc past P1_tmp)")
    I("ISETP.LT.AND P1, PT, R36, R2, P1", st=2, cmt="P1: tig==0 && n0+g < N")
    I("ISETP.LT.AND P3, PT, R0, R23, PT", st=2, cmt="P3: lr0 < max_r")
    I("ISETP.LT.AND P4, PT, R3, R23, PT", st=2, cmt="P4: lr1 < max_r")
    # Now >= 14 cyc past UR29! Final uniform B_sf base:
    I("UIMAD.WIDE.U32 UR30, UR29, 0x1, UR18", st=1, cmt="UR30:31 = B_sf_cta")
    # Interleave warp*512 + g*16 & warp*128 + lo (+bias) & B_cta copy! (>=13 cyc for P3/P4 & UR30!)
    I("SHF.L.U32 R38, R53, 0x7, RZ", st=2, cmt="warp * 128")
    I("SHF.L.U32 R2, R53, 0x9, RZ", st=2, cmt="warp * 512")
    I("MOV.64 R10, UR32", st=2, cmt="B_cta")
    I("MOV.64 R12, UR32", st=2, cmt="B_cta")
    I("IMAD R2, R55, 0x10, R2", st=2, cmt="warp * 512 + g * 16")
    I("IADD3 R39, PT, PT, R1, R38, RZ", st=2, cmt="lo + warp * 128")
    I("MOV R36, UR24", st=2, cmt="K")
    # Now >= 14 cyc past P3, P4, AND UR30!
    I("SEL R37, R0, R23, P3", st=2, cmt="lr0_c = min(lr0, max_r)")
    I("SEL R23, R3, R23, P4", st=2, cmt="lr1_c = min(lr1, max_r)")
    I("MOV.64 R6, UR30", st=2, cmt="B_sf_cta")
    I("MOV.64 R8, UR14", st=2 if use_bias else 4, cmt="A_sf")
    if use_bias:
        I(f"IADD3 R39, PT, PT, R39, {UNIT_STEP_B:#x}, RZ", st=4, cmt="+ UNIT_STEP_B bias")
    I("IMAD.WIDE.U32 R6, R2, 0x1, R6", st=4, cmt="R6:7 = B_sf[n0+g, warp]")
    I("IMAD.WIDE.U32 R8, R2, 0x1, R8", st=4, cmt="R8:9 = A_sf[g, warp]")
    I("IMAD.WIDE.U32 R10, R37, R36, R10", st=4, cmt="+ lr0_c * K")
    I("IMAD.WIDE.U32 R12, R23, R36, R12", st=4, cmt="+ lr1_c * K")
    I("IMAD.WIDE.U32 R10, R39, 0x1, R10", st=4, cmt="R10:11 = b_row0 (u=0..2)")
    I("IMAD.WIDE.U32 R12, R39, 0x1, R12", st=4, cmt="R12:13 = b_row1 (u=0..2)")
    if nu > 3:
        hi_step = 3 * UNIT_STEP_B
        I(f"MOV R2, {hi_step:#x}", st=6)
        I("IMAD.WIDE.U32 R48, R2, 0x1, R10", st=4, cmt="R48:49 = b_row0 + 3*step")
        I("IMAD.WIDE.U32 R50, R2, 0x1, R12", st=4, cmt="R50:51 = b_row1 + 3*step")

    # Save R38 (warp*128) -> R2, R39 (lo+warp*128+bias) -> R23, K (R36) -> R24 (temp), M is in R22!
    I("MOV R2, R36", st=1, cmt="K in R2")
    I("MOV R23, R39", st=1, cmt="lo+warp*128(+bias) in R23")
    I("MOV R32, R38", st=1, cmt="warp*128 in R32 (temp)")
    for r in range(36, 40):
        I(f"MOV R{r}, RZ", st=1)
    I("MOV R52, RZ", st=2, cmt="zero A_sf")

    E()
    E(f"    // ---- PRELOAD {pre} weight unit(s) BEFORE ACQBULK (PDL={pdl}) ----")
    for u in range(pre):
        emit_b_unit(u, cmt=" PRELOAD")

    # Compute A pointers & zero Ra/Acc WHILE preloaded B LDGSTS are in flight!
    if a_mode == "ldgsts":
        I("IADD3 R22, PT, PT, R22, -0x1, RZ", st=6, cmt="M - 1")
        I("ISETP.LT.AND P3, PT, R0, R22, PT", st=2)
        I("ISETP.LT.AND P4, PT, R3, R22, PT", st=2)
        # Zero Ra/Acc (16 MOVs = 16 cycles >= 13 cyc past P3/P4!)
        for r in list(range(24, 32)) + list(range(40, 48)):
            I(f"MOV R{r}, RZ", st=1)
        I("SEL R0, R0, R22, P3", st=2, cmt="a_lr0 = min(lr0, M-1)")
        I("SEL R3, R3, R22, P4", st=2, cmt="a_lr1 = min(lr1, M-1)")
        I("MOV.64 R14, UR12", st=2, cmt="A")
        I("MOV.64 R16, UR12", st=4, cmt="A")
        I("IMAD.WIDE.U32 R14, R0, R2, R14", st=4, cmt="+ a_lr0 * K")
        I("IMAD.WIDE.U32 R16, R3, R2, R16", st=4, cmt="+ a_lr1 * K")
        I("IMAD.WIDE.U32 R14, R23, 0x1, R14", st=4, cmt="R14:15 = a_row0 (u=0..2)")
        I("IMAD.WIDE.U32 R16, R23, 0x1, R16", st=4, cmt="R16:17 = a_row1 (u=0..2)")
        if nu > 3:
            hi_step = 3 * UNIT_STEP_B
            I(f"MOV R0, {hi_step:#x}", st=6)
            I("IMAD.WIDE.U32 R18, R0, 0x1, R14", st=4, cmt="R18:19 = a_row0 + 3*step")
            I("IMAD.WIDE.U32 R20, R0, 0x1, R16", st=4, cmt="R20:21 = a_row1 + 3*step")
    else:
        I("SHF.L.U32 R0, R56, 0x3, RZ", st=6, cmt="tig * 8")
        I("IADD3 R0, PT, PT, R0, R32, RZ", st=6, cmt="warp * 128 + tig * 8")
        I("MOV.64 R14, UR12", st=6, cmt="A")
        I("IMAD.WIDE.U32 R14, R55, R2, R14", st=4, cmt="+ g * K")
        I("IMAD.WIDE.U32 R14, R0, 0x1, R14", st=4, cmt="R14:15 = A[g, warp*128 + tig*8]")
        for r in list(range(16, 24)) + list(range(24, 32)) + list(range(40, 48)):
            I(f"MOV R{r}, RZ", st=1)

    if pdl != 0:
        E()
        E(f"    // ---- PDL wait (ACQBULK) + optional early launch_dependents (PDL={pdl}) ----")
        I("ACQBULK", st=4, cmt="griddepcontrol.wait")
        if pdl == 1:
            I("PREEXIT", st=4, cmt="griddepcontrol.launch_dependents (early)")

    # Issue any remaining ring preload units (if pre < ring) AFTER ACQBULK/PREEXIT!
    for u in range(pre, ring):
        emit_b_unit(u, cmt=" POST-PDL PRELOAD")

    # For ldgsts A-mode: immediately launch A unit 0 right after ACQBULK/PREEXIT!
    if a_mode == "ldgsts":
        emit_a_ldgsts_data(0, cmt=" PREFETCH u=0")
        emit_a_ldgsts_sf(0)

    E()
    E("    // ---- main K-unit unrolled body ----")
    for u in range(nu):
        sl = slot_of(u)
        b_bar = str(bar_of(u))
        sfb = sfb_reg(u)
        slot_off = sl * SLOT_B
        r_kb0, r_kb1, r_kb2, r_kb3 = LDS_REGS
        E(f"    // ======== unit u={u} (slot={sl}, B_bar=B{b_bar}, sfb=R{sfb}) ========")

        if a_mode == "ldgsts":
            # A unit u is ALREADY in flight on W0 (from post-ACQBULK for u=0, or from u-1's kb=3 window!)
            # Wait B slot + A slot -> load kb=0
            I(f"LDS.64 R32, [R{r_kb0}+{slot_off:#x}]", wait=b_bar, wb="1", st=4, cmt=f"B u={u} kb=0 (W1)")
            I(f"LDS.64 R22, [R{r_kb0}+{A_SLOT_OFF:#x}]", wait="0", wb="0", st=4, cmt=f"A u={u} kb=0 (W0)")
            I("MOV R24, R22", wait="0", st=1, cmt="a0 kb=0")
            I("MOV R26, R23", st=4, cmt="a2 kb=0")
            I(f"LDS.64 R34, [R{r_kb1}+{slot_off:#x}]", wait="1", wb="1", st=4, cmt=f"B u={u} kb=1 (W1)")
            # kb = 0 -> AccA
            I(f"QMMA.SF.16832.F32.E4M3.E4M3.E8 R40, R24, R32, R40, R52, R{sfb}, URZ",
              st=4, cmt=f"u={u} kb=0 -> AccA")
            I(f"LDS.64 R22, [R{r_kb1}+{A_SLOT_OFF:#x}]", wb="0", st=4, cmt=f"A u={u} kb=1 (W0)")
            I("MOV R28, R22", wait="0", st=1, cmt="a0 kb=1")
            I("MOV R30, R23", st=7, cmt="a2 kb=1 (16 cyc since kb=0)")

            # kb = 1 -> AccB
            I(f"QMMA.SF.16832.F32.E4M3.E4M3.E8 R44, R28, R34, R44, R52, R{sfb}, UR8",
              wait="1", st=2, cmt=f"u={u} kb=1 -> AccB")
            I(f"LDS.64 R32, [R{r_kb2}+{slot_off:#x}]", wb="1", st=4, cmt=f"B u={u} kb=2 (W1)")
            I(f"LDS.64 R22, [R{r_kb2}+{A_SLOT_OFF:#x}]", wb="0", st=2, cmt=f"A u={u} kb=2 (W0)")
            I("MOV R24, R22", wait="0", st=1, cmt="a0 kb=2")
            I("MOV R26, R23", st=7, cmt="a2 kb=2 (16 cyc since kb=1)")

            # kb = 2 -> AccA
            I(f"QMMA.SF.16832.F32.E4M3.E4M3.E8 R40, R24, R32, R40, R52, R{sfb}, UR9",
              wait="1", st=2, cmt=f"u={u} kb=2 -> AccA")
            I(f"LDS.64 R34, [R{r_kb3}+{slot_off:#x}]", wb="1", st=4, cmt=f"B u={u} kb=3 (W1)")
            I(f"LDS.64 R22, [R{r_kb3}+{A_SLOT_OFF:#x}]", wb="0", st=2, cmt=f"A u={u} kb=3 (W0)")
            I("MOV R28, R22", wait="0", st=1, cmt="a0 kb=3 (A SMEM now 100% free!)")
            I("MOV R30, R23", st=7, cmt="a2 kb=3 (16 cyc since kb=2)")

            # kb = 3 -> AccB (wait B1 guarantees B SMEM slot is now 100% free too!)
            if u + 1 < nu:
                # OVERLAP A(u+1) LDGSTS.E.128 right after kb=3! (Does NOT overwrite R52!)
                # Wait >= 8 cyc after kb=3 before touching R52 (A_sf) or R_sfb!
                I(f"QMMA.SF.16832.F32.E4M3.E4M3.E8 R44, R28, R34, R44, R52, R{sfb}, UR10",
                  wait="1", st=2, cmt=f"u={u} kb=3 -> AccB")
                emit_a_ldgsts_data(u + 1, cmt=f" OVERLAP u={u + 1}")  # 2 * S04 = 8 cyc -> total 10 >= 8 past kb=3!
                emit_a_ldgsts_sf(u + 1)
                if u + ring < nu:
                    emit_b_unit(u + ring, cmt=" REFILL")
            else:
                I(f"QMMA.SF.16832.F32.E4M3.E4M3.E8 R44, R28, R34, R44, R52, R{sfb}, UR10",
                  wait="1", st=10, cmt=f"u={u} kb=3 (LAST) -> AccB")
        else:
            emit_a_unit_ldg64(u)
            base_off = u * UNIT_STEP_B
            I("MOV R24, R16", wait="0", st=1, cmt="a0 kb=0")
            I("MOV R26, R17", st=3, cmt="a2 kb=0")
            I(f"LDS.64 R32, [R{r_kb0}+{slot_off:#x}]", wait=b_bar + "5", wb="5", st=4, cmt=f"B u={u} kb=0 (W5)")
            I(f"@P0 LDG.E.64 R22, desc[UR4][R14.64{fmt_off(base_off + 96)}]", wb="0", st=4, cmt=f"A u={u} kb=3 (W0)")
            I(f"QMMA.SF.16832.F32.E4M3.E4M3.E8 R40, R24, R32, R40, R52, R{sfb}, URZ",
              wait="5", st=4, cmt=f"u={u} kb=0 -> AccA")
            I(f"LDS.64 R34, [R{r_kb1}+{slot_off:#x}]", wb="5", st=4, cmt=f"B u={u} kb=1 (W5)")
            I("MOV R28, R18", wait="1", st=1, cmt="a0 kb=1")
            I("MOV R30, R19", st=7, cmt="a2 kb=1 (16 cyc since kb=0)")

            I(f"QMMA.SF.16832.F32.E4M3.E4M3.E8 R44, R28, R34, R44, R52, R{sfb}, UR8",
              wait="5", st=4, cmt=f"u={u} kb=1 -> AccB")
            I(f"LDS.64 R32, [R{r_kb2}+{slot_off:#x}]", wb="5", st=4, cmt=f"B u={u} kb=2 (W5)")
            I("MOV R24, R20", wait="4", st=1, cmt="a0 kb=2")
            I("MOV R26, R21", st=7, cmt="a2 kb=2 (16 cyc since kb=1)")

            I(f"QMMA.SF.16832.F32.E4M3.E4M3.E8 R40, R24, R32, R40, R52, R{sfb}, UR9",
              wait="5", st=4, cmt=f"u={u} kb=2 -> AccA")
            I(f"LDS.64 R34, [R{r_kb3}+{slot_off:#x}]", wb="5", st=4, cmt=f"B u={u} kb=3 (W5)")
            I("MOV R28, R22", wait="0", st=1, cmt="a0 kb=3")
            I("MOV R30, R23", st=7, cmt="a2 kb=3 (16 cyc since kb=2)")

            I(f"QMMA.SF.16832.F32.E4M3.E4M3.E8 R44, R28, R34, R44, R52, R{sfb}, UR10",
              wait="5", st=10, cmt=f"u={u} kb=3 -> AccB (S10 >= 8 hold)")
            if u + ring < nu:
                emit_b_unit(u + ring, cmt=" REFILL")

    E()
    E("    // ---- epilogue: BAR.SYNC (overlay s_red @ 0x0) -> STS.64 -> warp-0 reduce -> BF16x2 STG.E ----")
    # Overlap epilogue addr/pred prep with the 18 remaining cycles of QMMA to_data drain (>=28)!
    I("SHF.L.U32 R0, R53, 0x8, RZ", st=6, cmt="warp * 256 (drains tensor pipe: 10+6=16)")
    I("IMAD R0, R54, 0x8, R0", st=6, cmt="+ lane * 8 (16+6=22)")
    I("ISETP.NE.AND P3, PT, R53, RZ, PT", st=6, cmt="P3: warp != 0 (22+6=28 >= to_data!)")
    if pdl == 3:
        I("PREEXIT", st=4, cmt="griddepcontrol.launch_dependents (after K-loop)")
    # BAR.SYNC #1 ensures all warps finished reading SMEM ring before s_red overwrites offset 0x0!
    I("FADD R40, R40, R44", st=2, cmt="acc0 = AccA0 + AccB0")
    I("FADD R41, R41, R45", st=6, cmt="acc1 = AccA1 + AccB1")
    I("BAR.SYNC.DEFER_BLOCKING 0x0", y=True, st=6, cmt="fence SMEM ring before s_red overlay")
    I("STS.64 [R0], R40", rb="3", st=4, cmt="s_red[warp][lane] = (acc0, acc1)")
    I("MOV R1, RZ", wait="3", st=4, cmt="wait STS.64 read barrier before BAR #2")
    I("BAR.SYNC.DEFER_BLOCKING 0x0", y=True, st=6, cmt="s_red ready for warp 0")
    I("@P3 EXIT", st=5, cmt="warps 1..WK-1 exit")

    # Warp 0 reduces s_red[0..WK-1][lane]
    I("LDS.64 R40, [R0]", wb="0", st=4, cmt="w=0")
    for w in range(1, wk):
        I(f"LDS.64 R42, [R0+{w * 256:#x}]", wait="0" if w == 1 else "", wb="1", st=4, cmt=f"w={w}")
        I("FADD R40, R40, R42", wait="1", st=4)
        I("FADD R41, R41, R43", st=6 if w == wk - 1 else 4)

    I("F2FP.BF16.F32.PACK_AB R42, R41, R40", st=2, cmt="bf16x2(c0, c1)")
    I("MOV R1, UR23", st=2, cmt="N")
    I("MOV R2, UR34", st=2, cmt="n0")
    I("MOV R57, UR26", st=4, cmt="ldc")
    I("IMAD R2, R56, 0x2, R2", st=6, cmt="c0 = n0 + tig * 2")
    I("IADD3 R3, PT, PT, R2, 0x1, RZ", st=6, cmt="c1 = c0 + 1")
    I("ISETP.LT.AND P4, PT, R3, R1, P0", st=2, cmt="P4: g < M && c1 < N")
    I("ISETP.LT.AND P5, PT, R2, R1, P0", st=2, cmt="P5_tmp: g < M && c0 < N")
    I("MOV R58, UR34", st=5, cmt="n0")
    I("IMAD R58, R55, R57, R58", st=5, cmt="g * ldc + n0")
    I("IMAD R58, R56, 0x2, R58", st=5, cmt="+ tig * 2")
    I("SHF.L.U32 R58, R58, 0x1, RZ", st=5, cmt="* 2 bytes")
    I("MOV.64 R16, UR20", st=6, cmt="C")
    I("IMAD.WIDE.U32 R16, R58, 0x1, R16", st=4, cmt="R16:17 = &C[g, n0 + tig*2]")
    I("ISETP.GE.AND P5, PT, R3, R1, P5", st=13, cmt="P5: odd-N tail")
    I(f"@P4 {stg_hint} desc[UR4][R16.64], R42", rb="3", st=4, cmt="store bf16x2")
    I("@P5 STG.E.U16 desc[UR4][R16.64], R42", rb="3", st=4, cmt="odd-N tail store")
    I("MOV R0, RZ", wait="3", st=2, cmt="drain STG read barrier")
    if pdl == 2:
        I("PREEXIT", st=4, cmt="griddepcontrol.launch_dependents (after stores)")
    I("EXIT", st=5)
    I("BRA 0x0", st=5)
    E(".endentry")

    instr = [s.strip() for s in L if s.strip() and not s.strip().startswith(("//", "."))]
    for s in instr:
        m = re.match(r"\[[^]]*\]\s+(?:@!?P\d\s+)?(\w[\w.]*)\s+(?:PT,\s*)?R(\d+)", s)
        if m and m.group(1) not in (
            "EXIT", "BRA", "BAR.SYNC.DEFER_BLOCKING", "STS.64", "STG.E", "STG.E.EF",
            "STG.E.U16", "LDGSTS.E.BYPASS.128", "LDGSTS.E.128", "ACQBULK", "PREEXIT", "NOP",
        ):
            assert int(m.group(2)) < 60, f"write to R>=60: {s}"

    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-K", type=int, required=True)
    ap.add_argument("--wk", type=int, default=8)
    ap.add_argument("--ring", type=int, default=2)
    ap.add_argument("--pre", type=int, default=0)
    ap.add_argument("--pdl", type=int, default=1)
    ap.add_argument("--a-mode", choices=["ldgsts", "ldg64"], default="ldgsts")
    ap.add_argument("--entry", type=str, default=None)
    ap.add_argument("--bsf-hint", type=str, default="LDG.E.EF")
    ap.add_argument("--stg-hint", type=str, default="STG.E")
    ap.add_argument("-o", type=str, required=True)
    args = ap.parse_args()
    txt = gen_v4b_sass(
        K=args.K, wk=args.wk, ring_depth=args.ring, pre_units=args.pre, pdl=args.pdl,
        entry=args.entry, a_mode=args.a_mode, b_sf_hint=args.bsf_hint, stg_hint=args.stg_hint,
    )
    with open(args.o, "w") as f:
        f.write(txt)
    n_ins = sum(1 for l in txt.splitlines() if l.strip().startswith("[B"))
    print(f"wrote {args.o} ({n_ins} insns, K={args.K}, WK={args.wk}, RING={args.ring}, PRE={args.pre}, PDL={args.pdl}, A={args.a_mode})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
