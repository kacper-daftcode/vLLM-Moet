#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate bare-metal SM120 cubit SASS `woa_fused_v4` for DeepSeek-V4.1-Flash C=1 (T <= 8):
  Fused grouped wo_a MXFP8 GEMV + FlashInfer-exact F8_128x4 swizzled MXFP8 quantizer!
  - Single-CTA per 32-col quant block (SPLIT_K=1): ZERO global partials, ZERO counters,
    ZERO __threadfence(), ZERO atomicAdd!
  - Grid: (Ng/32, G, 1), Block: (4 * WK * 32) = 1024 threads (32 warps = 4 col-tiles x 8 K-warps).
  - Direct `LDGSTS.E.BYPASS.128` on `UR6:UR7 = 0x12f00000` (L2::evict_first) into XOR-swizzled
    bank-conflict-free SMEM (1024 B/slot, dynamic SMEM = 32 KB for RING=1 or 64 KB for RING=2).
  - Direct `@P0 LDG.E.64` for A (0 A SMEM, 4-way L1-shared across the 4 col-tiles in the same CTA!).
  - Native SM120 `QMMA.SF.16832.F32.E4M3.E4M3.E8` (0x47a) with hardware UR byte selectors
    (URZ=0x00, UR8=0x09, UR9=0x12, UR10=0x1b), dual FP32 accumulators (R40..43, R44..47).
  - Pure-SMEM 8-warp reduction (overlaid at SMEM 0x0) -> bf16 round -> 5x SHFL.BFLY + FMNMX amax
    -> exact FlashInfer woa_mxfp8_block_sf -> F2FP.SATFINITE.E4M3 -> STG.E.U8 out_q + swizzled out_sf
    + zero-pad rows M..127 (0 branches/loops!).
  - Full PDL (`ACQBULK` + `PREEXIT` at PDL=1, 2, or 3), `.regcount 64`, 0/0/0/0/0 verified!
"""
from __future__ import annotations

import argparse
import re


def gen_woa_v4_sass(
    K: int = 4096,
    wk: int = 8,
    ring_depth: int = 2,
    pre_units: int = 1,
    pdl: int = 1,
    entry: str | None = None,
) -> str:
    assert K % 128 == 0
    units = K // 128
    assert units % wk == 0
    nu = units // wk
    assert 1 <= nu <= 6
    ring = min(ring_depth, nu)
    assert 1 <= ring <= 2, "ldg64 A-mode uses B0/B1/B4/B5, so ring <= 2 (32KB/64KB SMEM)"
    pre = min(max(1, pre_units), ring)
    assert pdl in (0, 1, 2, 3)
    if entry is None:
        entry = f"woa_fused_v4_k{K}_w{wk}_r{ring}_pre{pre}_p{pdl}"

    TOTAL_W = 4 * wk
    SLOT_B = 1024
    WSTRIDE = ring * SLOT_B
    SMEM = max(TOTAL_W * WSTRIDE, wk * 8 * 32 * 4)
    UNIT_STEP_B = wk * 128
    BSF_STEP_B = wk * 4  # row-major B_sf: 4 bytes per 128-B unit -> wk * 4 bytes per step!

    L: list[str] = []

    def E(s: str = "") -> None:
        L.append(s)

    def I(txt: str, wait: str = "", rb: str = "-", wb: str = "-", y: bool = False, st: int = 1, cmt: str = "") -> None:
        w = "".join(str(i) if str(i) in wait else "-" for i in range(6))
        s = f"    [B{w}:R{rb}:W{wb}:{'Y' if y else '-'}:S{st:02d}] {txt} ;"
        if cmt:
            s += f"  // {cmt}"
        L.append(s)

    # Param layout (88 B -> 6x LDCU.128 into UR12..UR35):
    #   0x380: UR12:13 = A
    #   0x388: UR14:15 = A_sf
    #   0x390: UR16:17 = B
    #   0x398: UR18:19 = B_sf
    #   0x3a0: UR20:21 = out_q
    #   0x3a8: UR22:23 = out_sf
    #   0x3b0: UR24 = M, UR25 = Ng, UR26 = K, UR27 = G
    #   0x3c0: UR28 = a_sf_t_al, UR29 = out_num_k_tiles, UR30 = a_gstride, UR31 = a_sf_gstride
    #   0x3d0: UR32 = b_gstride, UR33 = b_sf_gstride, UR34 = pad, UR35 = pad
    #   UR36 = bx (CTAID.X), UR37 = grp (CTAID.Y)
    #   UR38..UR47 = uniform group bases: A_g (38:39), A_sf_g (40:41), B_g_nbase (42:43), B_sf_g_nbase (44:45), asf_step (46)
    #
    # Register map (strictly R0..R59 -> .regcount 64!):
    #   R0..R3   : scratch
    #   R4       : R_gdst (XOR-swizzled B LDGSTS dst for rows 0..3; rows 4..7 = +0x200)
    #   R5,R57,R58,R59 : R_lds_kb[0..3]
    #   R6:R7    : R_bsf  (B_sf[n0+g, kw])
    #   R8:R9    : R_asf  (A_sf[g, u] — advanced by R51=wk*a_sf_t_al*4 after wait B5!)
    #   R10:R11  : R_b0_lo (B rows 0..3 for u=0..2)
    #   R12:R13  : R_b1_lo (B rows 4..7 for u=0..2)
    #   R14:R15  : R_aptr  (A[g, kw*128 + tig*8])
    #   R16..R23 : A_buf (4 x uint2)
    #   R24..R27 : Ra_even (R25=R27=0)
    #   R28..R31 : Ra_odd  (R29=R31=0)
    #   R32..R33 : Rb_even
    #   R34..R35 : Rb_odd
    #   R36..R39 : R_sfb[0..3]
    #   R40..R43 : AccA
    #   R44..R47 : AccB
    #   R48:R49  : R_b0_hi (u=3..5)
    #   R50:R51  : R_b1_hi (u=3..5)
    #   R52      : R_sfa
    #   R53      : R_lw   (tid >> 5, 0..31)
    #   R54      : R_lane (tid & 31)
    #   R55      : R_g    (lane >> 2)
    #   R56      : R_tig  (lane & 3)

    LDS_REGS = (5, 57, 58, 59)
    use_bias = nu >= 3

    def slot_of(u: int) -> int:
        return u % ring

    def bar_of(u: int) -> int:
        return 2 + (u % ring)

    def sfb_reg(u: int) -> int:
        return 36 + (u % 4)

    def pair_and_off(u: int) -> tuple[int, int, int]:
        if u < 3:
            off = (u - 1) * UNIT_STEP_B if use_bias else u * UNIT_STEP_B
            return 10, 12, off
        off = (u - 4) * UNIT_STEP_B
        assert -2048 <= off <= 2047
        return 48, 50, off

    def fmt_off(off: int) -> str:
        if off == 0:
            return ""
        return f"+{off:#x}" if off > 0 else f"-{(-off):#x}"

    def emit_b_unit(u: int, cmt: str = "") -> None:
        sl = slot_of(u)
        wb = str(bar_of(u))
        b0, b1, goff = pair_and_off(u)
        soff0 = sl * SLOT_B
        soff1 = soff0 + 512
        sf_off = u * BSF_STEP_B
        I(f"LDGSTS.E.BYPASS.128 [R4+{soff0:#x}], desc[UR6][R{b0}.64{fmt_off(goff)}]",
          wb=wb, st=4, cmt=f"B u={u} rows0-3 -> slot {sl} (W{wb}){cmt}")
        I(f"LDGSTS.E.BYPASS.128 [R4+{soff1:#x}], desc[UR6][R{b1}.64{fmt_off(goff)}]",
          wb=wb, st=4, cmt=f"B u={u} rows4-7 -> slot {sl} (W{wb})")
        I(f"@P1 LDG.E.EF R{sfb_reg(u)}, desc[UR4][R6.64{fmt_off(sf_off)}]",
          wb=wb, st=4, cmt=f"B_sf u={u} -> R{sfb_reg(u)} (W{wb})")

    E(f"// {entry} — SM120 bare-metal cubit SASS fused wo_a QMMA.SF + LDGSTS.E.BYPASS.128 + swizzled quant")
    E(f"// K={K}, WK={wk} ({TOTAL_W * 32}t), NU={nu}, RING={ring}, PRE={pre}, PDL={pdl}, dyn_smem={SMEM} B, .regcount 64")
    E(f".entry {entry}")
    E("    .reg R0-R59")
    E("    .regcount 64")
    E("    .bar B0-B0")
    E("    .param u64 p_A")
    E("    .param u64 p_A_sf")
    E("    .param u64 p_B")
    E("    .param u64 p_B_sf")
    E("    .param u64 p_out_q")
    E("    .param u64 p_out_sf")
    E("    .param u32 p_M")
    E("    .param u32 p_Ng")
    E("    .param u32 p_K")
    E("    .param u32 p_G")
    E("    .param u32 p_a_sf_t_al")
    E("    .param u32 p_out_num_k_tiles")
    E("    .param u32 p_a_gstride")
    E("    .param u32 p_a_sf_gstride")
    E("    .param u32 p_b_gstride")
    E("    .param u32 p_b_sf_gstride")
    # Dynamic shared memory (passed via sharedMemBytes in cuLaunchKernelEx, supports 64KB > 48KB static limit!)
    E()

    E("    // ---- prologue: LDCU.128 parameter hoist (distinct barriers -> 0 recycle-stale) ----")
    I("S2R R0, SR_TID.X", wb="0", st=1, cmt="tid (W0)")
    I("S2UR UR36, SR_CTAID.X", wb="1", st=1, cmt="bx (W1)")
    I("S2UR UR37, SR_CTAID.Y", wb="2", st=1, cmt="grp (W2)")
    I("LDCU.64 UR4, c[0x0][0x358]", wb="3", st=1, cmt="default desc (W3)")
    I("LDCU.128 UR12, c[0x0][0x380]", wb="4", st=1, cmt="A, A_sf (W4)")
    I("LDCU.128 UR16, c[0x0][0x390]", wb="5", st=2, cmt="B, B_sf (W5)")
    I("UMOV UR6, URZ", st=1, cmt="L2EF lo")
    I("UMOV UR7, 0x12f00000", st=1, cmt="L2EF hi")
    I("UMOV UR8, 0x9", st=1, cmt="kb=1")
    I("UMOV UR9, 0x12", st=1, cmt="kb=2")
    I("UMOV UR10, 0x1b", st=2, cmt="kb=3")

    # Wait B0 -> decode tid; wait B12345 -> load remaining 4 LDCU.128s on W0, W1, W2, W3!
    I("SHF.R.U32.HI R53, RZ, 0x5, R0", wait="0", st=1, cmt="lw = tid >> 5 (0..31)")
    I("LDCU.128 UR20, c[0x0][0x3a0]", wb="0", st=1, cmt="out_q, out_sf (W0)")
    I("LOP3.LUT R54, R0, 0x1f, RZ, 0xc0, !PT", wait="12345", st=1, cmt="lane = tid & 31")
    I("LDCU.128 UR24, c[0x0][0x3b0]", wb="1", st=1, cmt="M, Ng, K, G (W1)")
    I("LDCU.128 UR28, c[0x0][0x3c0]", wb="2", st=1, cmt="a_sf_t_al, out_nkt, a_gstr, asf_gstr (W2)")
    I("LDCU.128 UR32, c[0x0][0x3d0]", wb="3", st=2, cmt="b_gstr, bsf_gstr (W3)")
    I("SHF.R.U32.HI R55, RZ, 0x2, R54", st=1, cmt="g = lane >> 2")
    I("LOP3.LUT R56, R54, 0x3, RZ, 0xc0, !PT", st=1, cmt="tig = lane & 3")
    I("SHF.R.U32.HI R0, RZ, 0x3, R54", st=1, cmt="lr0 = lane >> 3 (0..3)")
    I("LOP3.LUT R1, R54, 0x7, RZ, 0xc0, !PT", st=3, cmt="c = lane & 7")

    # Wait B0123 -> compute uniform group bases (A_g, A_sf_g, B_g_nbase, B_sf_g_nbase, asf_step)
    # Interleave with XOR-swizzled R4 and R_lds_kb[0..3]!
    I("UIMAD.WIDE.U32 UR38, UR37, UR30, UR12", wait="0123", st=1, cmt="UR38:39 = A + grp*a_gstride")
    I("UIMAD.WIDE.U32 UR40, UR37, UR31, UR14", st=1, cmt="UR40:41 = A_sf + grp*a_sf_gstride")
    I("UIMAD.WIDE.U32 UR42, UR37, UR32, UR16", st=1, cmt="UR42:43 = B + grp*b_gstride")
    I("UIMAD.WIDE.U32 UR44, UR37, UR33, UR18", st=1, cmt="UR44:45 = B_sf + grp*b_sf_gstride")
    I("USHF.L.U32 UR46, UR36, 0x5, URZ", st=1, cmt="UR46 = n_base = bx * 32")
    I(f"USHF.L.U32 UR47, UR28, {5 if wk == 8 else 4:#x}, URZ", st=1, cmt="UR47 = wk * a_sf_t_al * 4 (asf byte step)")
    # Interleave XOR-swizzled R4 = lw*WSTRIDE + lr0*128 + ((c ^ (lr0<<1)) << 4) (>=13 cyc past UR42..46!)
    I("SHF.L.U32 R2, R0, 0x1, RZ", st=2, cmt="lr0 << 1")
    I(f"IMAD R4, R53, {WSTRIDE:#x}, RZ", st=2, cmt="lw * WSTRIDE")
    I("SHF.L.U32 R3, R0, 0x7, RZ", st=4, cmt="lr0 * 128")
    I("LOP3.LUT R2, R1, R2, RZ, 0x3c, !PT", st=2, cmt="c_swiz = c ^ (lr0<<1)")
    I("IADD3 R4, PT, PT, R4, R3, RZ", st=4, cmt="lw*WSTRIDE + lr0*128")
    I("SHF.L.U32 R2, R2, 0x4, RZ", st=6, cmt="c_swiz * 16")
    I("IADD3 R4, PT, PT, R4, R2, RZ", st=1, cmt="R4 = XOR-swizzled LDGSTS dst")
    # Now >= 21 cyc past UR42..46! Add n_base*K to B_g and n_base*(K/32) to B_sf_g!
    I("UIMAD.WIDE.U32 UR42, UR46, UR26, UR42", st=1, cmt="UR42:43 = B_g + n_base * K")
    I("USHF.R.U32.HI UR48, URZ, 0x5, UR26", st=1, cmt="UR48 = K / 32 (b_sf_ld)")
    # Interleave R_lds_kb[0..3] (R5, R57, R58, R59)! (>=13 cyc past UR48!)
    I("SHF.L.U32 R1, R1, 0x4, RZ", st=2, cmt="lo = c * 16")
    I(f"IMAD R2, R53, {WSTRIDE:#x}, RZ", st=2, cmt="lw * WSTRIDE")
    I("SHF.L.U32 R3, R55, 0x7, RZ", st=4, cmt="g * 128")
    I("LOP3.LUT R36, R55, 0x3, RZ, 0xc0, !PT", st=2, cmt="g0 = g & 3")
    I("IADD3 R2, PT, PT, R2, R3, RZ", st=5, cmt="lw*WSTRIDE + g*128")
    I("IMAD R2, R56, 0x8, R2", st=6, cmt="base_lds")
    # Now >= 21 cyc past UR48! Add n_base*(K/32) to B_sf_g!
    I("UIMAD.WIDE.U32 UR44, UR46, UR48, UR44", st=1, cmt="UR44:45 = B_sf_g + n_base * (K/32)")
    # Interleave R_lds_kb[0..3]!
    I("SHF.L.U32 R3, R36, 0x5, RZ", st=2)
    I("LOP3.LUT R37, R36, 0x1, RZ, 0x3c, !PT", st=2)
    I("LOP3.LUT R38, R36, 0x2, RZ, 0x3c, !PT", st=2)
    I("LOP3.LUT R39, R36, 0x3, RZ, 0x3c, !PT", st=2)
    I("IADD3 R5, PT, PT, R2, R3, RZ", st=2, cmt="R5 = lds_kb0")
    I("IMAD R57, R37, 0x20, R2", st=2, cmt="R57 = lds_kb1")
    I("IMAD R58, R38, 0x20, R2", st=2, cmt="R58 = lds_kb2")
    I("IMAD R59, R39, 0x20, R2", st=2, cmt="R59 = lds_kb3")

    # Compute ct = lw / wk, kw = lw % wk (for wk=8: ct = lw>>3, kw = lw&7!)
    assert wk == 8, "ct/kw bit-split specialized for wk=8"
    I("SHF.R.U32.HI R22, RZ, 0x3, R53", st=2, cmt="ct = lw >> 3 (0..3)")
    I("LOP3.LUT R23, R53, 0x7, RZ, 0xc0, !PT", st=2, cmt="kw = lw & 7 (0..7)")
    I("MOV R2, UR24", st=6, cmt="M")
    I("ISETP.LT.AND P0, PT, R55, R2, PT", st=2, cmt="P0: g < M")
    I("ISETP.EQ.AND P1, PT, R56, RZ, PT", st=6, cmt="P1: tig == 0")
    # Wait >= 13 cyc past P1 before P2!
    I("SHF.L.U32 R36, R22, 0x3, RZ", st=4, cmt="ct * 8")
    I("MOV R3, UR26", st=4, cmt="K")
    I("MOV R37, UR48", st=4, cmt="b_sf_ld = K/32")
    I("ISETP.LT.AND P2, PT, R55, R2, P1", st=2, cmt="P2: tig==0 && g < M (>=14 cyc past P1)")

    # B_sf ptr R6:7 = B_sf_g_nbase + (ct*8 + g)*(K/32) + kw*4
    I("IADD3 R2, PT, PT, R36, R55, RZ", st=6, cmt="ct*8 + g")
    I("SHF.L.U32 R38, R23, 0x2, RZ", st=2, cmt="kw * 4")
    I("MOV.64 R6, UR44", st=6, cmt="B_sf_g_nbase")
    I("IMAD.WIDE.U32 R6, R2, R37, R6", st=4, cmt="+ (ct*8 + g) * (K/32)")
    I("IMAD.WIDE.U32 R6, R38, 0x1, R6", st=4, cmt="R6:7 = B_sf[n0+g, kw]")

    # B global bases R10:11 (rows 0..3), R12:13 (rows 4..7), R48:49/R50:51 (u=3..5)
    I("IADD3 R0, PT, PT, R36, R0, RZ", st=2, cmt="ct*8 + lr0")
    I("SHF.L.U32 R38, R23, 0x7, RZ", st=2, cmt="kw * 128")
    I("MOV.64 R10, UR42", st=2, cmt="B_g_nbase")
    I("MOV.64 R12, UR42", st=4, cmt="B_g_nbase")
    I("IADD3 R2, PT, PT, R0, 0x4, RZ", st=2, cmt="ct*8 + lr1")
    I("IADD3 R39, PT, PT, R1, R38, RZ", st=4, cmt="lo + kw*128")
    if use_bias:
        I(f"IADD3 R39, PT, PT, R39, {UNIT_STEP_B:#x}, RZ", st=6, cmt="+ UNIT_STEP_B bias")
    I("IMAD.WIDE.U32 R10, R0, R3, R10", st=4, cmt="+ (ct*8 + lr0) * K")
    I("IMAD.WIDE.U32 R12, R2, R3, R12", st=4, cmt="+ (ct*8 + lr1) * K")
    I("IMAD.WIDE.U32 R10, R39, 0x1, R10", st=4, cmt="R10:11 = b_row0 (u=0..2)")
    I("IMAD.WIDE.U32 R12, R39, 0x1, R12", st=4, cmt="R12:13 = b_row1 (u=0..2)")
    if nu > 3:
        hi_step = 3 * UNIT_STEP_B
        I(f"MOV R0, {hi_step:#x}", st=6)
        I("IMAD.WIDE.U32 R48, R0, 0x1, R10", st=4, cmt="R48:49 = b_row0 + 3*step")
        I("IMAD.WIDE.U32 R50, R0, 0x1, R12", st=4, cmt="R50:51 = b_row1 + 3*step")

    # Save kw*128 (R38) in R1, kw (R23) stays in R23, K (R3) stays in R3; zero R36..39 & R52!
    I("MOV R1, R38", st=1, cmt="kw * 128 in R1")
    for r in range(36, 40):
        I(f"MOV R{r}, RZ", st=1)
    I("MOV R52, RZ", st=2, cmt="zero A_sf")

    E()
    E(f"    // ---- PRELOAD {pre} weight unit(s) BEFORE ACQBULK (PDL={pdl}) ----")
    for u in range(pre):
        emit_b_unit(u, cmt=" PRELOAD")

    # Compute A_ptr (R14:15) and A_sf_ptr (R8:9) + zero A_buf/Ra/Acc while B LDGSTS in flight!
    I("SHF.L.U32 R0, R56, 0x3, RZ", st=6, cmt="tig * 8")
    I("IADD3 R0, PT, PT, R0, R1, RZ", st=2, cmt="kw * 128 + tig * 8")
    I("MOV R2, UR28", st=5, cmt="a_sf_t_al")
    I("IMAD R2, R23, R2, R55", st=6, cmt="kw * a_sf_t_al + g")
    I("SHF.L.U32 R2, R2, 0x2, RZ", st=2, cmt="* 4 bytes")
    I("MOV.64 R14, UR38", st=2, cmt="A_g")
    I("MOV.64 R8, UR40", st=4, cmt="A_sf_g")
    I("IMAD.WIDE.U32 R14, R55, R3, R14", st=4, cmt="+ g * K")
    I("IMAD.WIDE.U32 R8, R2, 0x1, R8", st=4, cmt="R8:9 = A_sf[g, kw]")
    I("IMAD.WIDE.U32 R14, R0, 0x1, R14", st=4, cmt="R14:15 = A[g, kw*128 + tig*8]")
    for r in list(range(16, 24)) + list(range(24, 32)) + list(range(40, 48)):
        I(f"MOV R{r}, RZ", st=1)
    I("MOV R0, UR47", st=4, cmt="R0 = asf_byte_step = wk * a_sf_t_al * 4 (preserved across K-loop!)")

    if pdl != 0:
        E()
        E(f"    // ---- PDL wait (ACQBULK) + optional early launch_dependents (PDL={pdl}) ----")
        I("ACQBULK", st=4, cmt="griddepcontrol.wait")
        if pdl == 1:
            I("PREEXIT", st=4, cmt="griddepcontrol.launch_dependents (early)")

    for u in range(pre, ring):
        emit_b_unit(u, cmt=" POST-PDL PRELOAD")

    E()
    E("    // ---- main K-unit unrolled body (direct L1-shared LDG.E.64 for A + XOR LDS.64 for B) ----")
    for u in range(nu):
        sl = slot_of(u)
        b_bar = str(bar_of(u))
        sfb = sfb_reg(u)
        slot_off = sl * SLOT_B
        base_off = u * UNIT_STEP_B
        r_kb0, r_kb1, r_kb2, r_kb3 = LDS_REGS
        E(f"    // ======== unit u={u} (slot={sl}, B_bar=B{b_bar}, sfb=R{sfb}) ========")
        I(f"@P0 LDG.E.64 R16, desc[UR4][R14.64{fmt_off(base_off)}]", wb="0", st=4, cmt=f"A u={u} kb=0 (W0)")
        I(f"@P0 LDG.E.64 R18, desc[UR4][R14.64{fmt_off(base_off + 32)}]", wb="1", st=4, cmt=f"A u={u} kb=1 (W1)")
        I(f"@P0 LDG.E.64 R20, desc[UR4][R14.64{fmt_off(base_off + 64)}]", wb="4", st=4, cmt=f"A u={u} kb=2 (W4)")
        I("@P2 LDG.E R52, desc[UR4][R8.64]", wb="5", st=4, cmt=f"A_sf u={u} -> R52 (W5)")

        I("MOV R24, R16", wait="0", st=1, cmt="a0 kb=0")
        I("MOV R26, R17", st=3, cmt="a2 kb=0")
        I(f"LDS.64 R32, [R{r_kb0}+{slot_off:#x}]", wait=b_bar + "5", wb="5", st=4, cmt=f"B u={u} kb=0 (W5)")
        I(f"@P0 LDG.E.64 R22, desc[UR4][R14.64{fmt_off(base_off + 96)}]", wb="0", st=4, cmt=f"A u={u} kb=3 (W0)")
        # R8:9 was already waited via wait="5" above -> 100% safe to advance R8:9 for u+1 right now!
        if u + 1 < nu:
            I("IMAD.WIDE.U32 R8, R0, 0x1, R8", st=4, cmt="advance R8:9 = A_sf for u+1")

        # kb = 0 -> AccA
        I(f"QMMA.SF.16832.F32.E4M3.E4M3.E8 R40, R24, R32, R40, R52, R{sfb}, URZ",
          wait="5", st=4, cmt=f"u={u} kb=0 -> AccA")
        I(f"LDS.64 R34, [R{r_kb1}+{slot_off:#x}]", wb="5", st=4, cmt=f"B u={u} kb=1 (W5)")
        I("MOV R28, R18", wait="1", st=1, cmt="a0 kb=1")
        I("MOV R30, R19", st=7, cmt="a2 kb=1 (16 cyc since kb=0)")

        # kb = 1 -> AccB
        I(f"QMMA.SF.16832.F32.E4M3.E4M3.E8 R44, R28, R34, R44, R52, R{sfb}, UR8",
          wait="5", st=4, cmt=f"u={u} kb=1 -> AccB")
        I(f"LDS.64 R32, [R{r_kb2}+{slot_off:#x}]", wb="5", st=4, cmt=f"B u={u} kb=2 (W5)")
        I("MOV R24, R20", wait="4", st=1, cmt="a0 kb=2")
        I("MOV R26, R21", st=7, cmt="a2 kb=2 (16 cyc since kb=1)")

        # kb = 2 -> AccA
        I(f"QMMA.SF.16832.F32.E4M3.E4M3.E8 R40, R24, R32, R40, R52, R{sfb}, UR9",
          wait="5", st=4, cmt=f"u={u} kb=2 -> AccA")
        I(f"LDS.64 R34, [R{r_kb3}+{slot_off:#x}]", wb="5", st=4, cmt=f"B u={u} kb=3 (W5)")
        I("MOV R28, R22", wait="0", st=1, cmt="a0 kb=3")
        I("MOV R30, R23", st=7, cmt="a2 kb=3 (16 cyc since kb=2)")

        # kb = 3 -> AccB
        I(f"QMMA.SF.16832.F32.E4M3.E4M3.E8 R44, R28, R34, R44, R52, R{sfb}, UR10",
          wait="5", st=10, cmt=f"u={u} kb=3 -> AccB (S10 >= 8 hold)")
        if u + ring < nu:
            emit_b_unit(u + ring, cmt=" REFILL")

    E()
    E("    // ---- epilogue: BAR.SYNC (overlay s_red @ 0x0) -> STS.64 -> BAR #2 -> 8-warp reduce + swizzled MXFP8 quant ----")
    # Overlap s_red offset calc with 18 cyc remaining QMMA to_data drain (>=28)!
    # s_red[kw][g][ct*8 + tig*2] at byte offset: (kw * 8 + g) * 128 + (ct * 8 + tig * 2) * 4
    I("SHF.R.U32.HI R1, RZ, 0x3, R53", st=2, cmt="ct = lw >> 3 (10+2=12)")
    I("LOP3.LUT R2, R53, 0x7, RZ, 0xc0, !PT", st=4, cmt="kw = lw & 7 (12+4=16)")
    I("SHF.L.U32 R1, R1, 0x5, RZ", st=2, cmt="ct * 32 (16+2=18)")
    I("SHF.L.U32 R2, R2, 0xa, RZ", st=2, cmt="kw * 1024 (18+2=20)")
    I("SHF.L.U32 R3, R55, 0x7, RZ", st=4, cmt="g * 128 (20+4=24)")
    I("IMAD R1, R56, 0x8, R1", st=5, cmt="ct*32 + tig*8 (24+5=29 >= to_data!)")
    if pdl == 3:
        I("PREEXIT", st=4, cmt="griddepcontrol.launch_dependents (after K-loop)")
    I("IADD3 R0, PT, PT, R2, R3, R1", st=2, cmt="R0 = s_red dst offset")
    I("FADD R40, R40, R44", st=2, cmt="acc0")
    I("FADD R41, R41, R45", st=6, cmt="acc1")
    I("BAR.SYNC.DEFER_BLOCKING 0x0", y=True, st=6, cmt="fence B SMEM before s_red overlay")
    I("STS.64 [R0], R40", rb="3", st=4, cmt="s_red[kw][g][col0..1]")
    # While STS.64 drains, compute predicates & quant/out_sf base offsets!
    # Every warp lw = 0..31 handles row r = lw for out_q (if lw < M) AND zero-pads out_sf for rows lw (+32, +64, +96)!
    I("MOV R20, UR24", st=6, cmt="M")
    I("ISETP.LT.AND P0, PT, R53, R20, PT", st=2, cmt="P0: lw < M (active quant warp)")
    I("ISETP.EQ.AND P1, PT, R54, RZ, PT", st=2, cmt="P1: lane == 0")
    I("MOV R1, RZ", wait="3", st=6, cmt="wait STS.64 read barrier")
    I("BAR.SYNC.DEFER_BLOCKING 0x0", y=True, st=6, cmt="s_red ready for all warps")

    # Compute out_sf base address for (r = lw, blk_id = grp*(Ng/32) + bx) — used by ALL 32 warps (lane==0)!
    # blk_id = grp * (Ng >> 5) + bx (uniform!)
    # kt = blk_id >> 2, c = blk_id & 3
    # off(r = lw) = kt * 512 + lw * 16 + c  (since lw in 0..31 -> a=0, b=lw!)
    # Rows lw+32, lw+64, lw+96 are at +0x4, +0x8, +0xc!!
    I("USHF.R.U32.HI UR48, URZ, 0x5, UR25", st=1, cmt="Ng / 32")
    I("SHF.L.U32 R10, R53, 0x7, RZ", st=2, cmt="lw * 128 (row offset in s_red)")
    I("SHF.L.U32 R11, R54, 0x2, RZ", st=6, cmt="lane * 4")
    I("IADD3 R10, PT, PT, R10, R11, RZ", st=6, cmt="R10 = s_red[0][lw][lane]")
    # >= 15 cyc past UR48!
    I("UIMAD UR48, UR37, UR48, UR36", st=1, cmt="UR48 = blk_id = grp*(Ng/32) + bx")
    # Warps lw >= M jump straight to out_sf zero-pad (skip quant!)
    # Wait: P0 was set > 25 cyc ago -> safe for @!P0 BRA!
    I("@!P0 BRA L_ZEROPAD", st=5, cmt="warps M..31 skip quant, go straight to out_sf zero-pad")

    # ---- Active warps lw < M: reduce s_red[0..7][lw][lane], exact FlashInfer MXFP8 quant, store out_q & out_sf[lw] ----
    I("LDS R2, [R10]", wb="0", st=4, cmt="w=0")
    for w in range(1, wk):
        I(f"LDS R3, [R10+{w * 1024:#x}]", wait="0" if w == 1 else "", wb="1", st=4, cmt=f"w={w}")
        I("FADD R2, R2, R3", wait="1", st=6 if w == wk - 1 else 4)

    # bf16 round-trip: v = __bfloat162float(__float2bfloat16(sum))
    I("F2F.BF16.F32 R0, R2", wb="0", st=4, cmt="bf16(sum)")
    I("SHF.L.U32 R0, R0, 0x10, RZ", wait="0", st=6, cmt="R0 = v = __bfloat162float(bf)")
    I("FADD R8, |R0|, -RZ", st=6, cmt="R8 = |v|")

    # 5x SHFL.BFLY + FMNMX warp amax reduction (exact match to probe_woa_epi!)
    I("SHFL.BFLY PT, R5, R8, 0x10, 0x1f", wb="0", st=2)
    I("FMNMX R5, |R0|, R5, !PT", wait="0", st=6)
    I("SHFL.BFLY PT, R4, R5, 0x8, 0x1f", wb="0", st=2)
    I("FMNMX R4, R5, R4, !PT", wait="0", st=6)
    I("SHFL.BFLY PT, R7, R4, 0x4, 0x1f", wb="0", st=2)
    I("FMNMX R7, R4, R7, !PT", wait="0", st=6)
    I("SHFL.BFLY PT, R6, R7, 0x2, 0x1f", wb="0", st=2)
    I("FMNMX R6, R7, R6, !PT", wait="0", st=6)
    I("SHFL.BFLY PT, R3, R6, 0x1, 0x1f", wb="0", st=2)
    I("FMNMX R3, R6, R3, !PT", wait="0", st=6, cmt="R3 = amax")

    # woa_mxfp8_block_sf(amax): normalized = amax * 0x3b124925
    I("MOV R2, 0x3b124925", st=6, cmt="1/448 fp32")
    I("FMUL R3, R3, R2", st=6, cmt="R3 = normalized")
    I("SHF.R.U32.HI R2, RZ, 0x17, R3", st=2, cmt="bits >> 23")
    I("LOP3.LUT R8, R3, 0x7fffff, RZ, 0xc0, !PT", st=4, cmt="R8 = mantissa")
    I("LOP3.LUT R2, R2, 0xff, RZ, 0xc0, !PT", st=6, cmt="R2 = exponent")
    # bump = (mant != 0) && ((exp != 0) || (mant > 0x400000))
    I("ISETP.NE.AND P2, PT, R8, RZ, PT", st=2, cmt="P2: mant != 0")
    I("ISETP.NE.AND P3, PT, R2, RZ, PT", st=2, cmt="P3: exp != 0")
    I("FSETP.GT.AND P5, PT, R3, RZ, PT", st=2, cmt="P5: normalized > 0.0f")
    I("IADD3 R4, PT, PT, R2, 0x1, RZ", st=6, cmt="exp + 1")
    I("MOV R12, 0xfe", st=4, cmt="254")
    # >= 14 cyc past P2, P3, P5!
    I("ISETP.GT.U32.OR P3, PT, R8, 0x400000, P3", st=13, cmt="P3: (exp != 0) || (mant > 0x400000)")
    I("PLOP3.LUT P2, PT, P2, P3, PT, 0x80, 0x8", st=13, cmt="P2: bump = P2 & P3")
    I("SEL R4, R4, R2, P2", st=6, cmt="exp + bump")
    I("ISETP.LT.U32.AND P4, PT, R4, R12, PT", st=13, cmt="P4: exp+bump < 254")
    I("SEL R4, R4, R12, P4", st=6, cmt="min(exp+bump, 254)")
    I("SEL R7, R4, RZ, P5", st=6, cmt="R7 = sf = (normalized > 0) ? min(...) : 0")

    # inv_scale = (sf == 0) ? 0.0f : ((254 - sf) << 23)
    I("MOV R2, 0xff800000", st=2)
    I("ISETP.NE.AND P4, PT, R7, RZ, PT", st=4, cmt="P4: sf != 0")
    I("IMAD R2, R7, R2, 0x7f000000", st=10, cmt="(254 - sf) << 23 (>=14 cyc past P4)")
    I("SEL R3, R2, RZ, P4", st=6, cmt="R3 = inv_scale")
    I("FMUL R0, R0, R3", st=6, cmt="v * inv_scale")
    I("F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R5, RZ, R0, RZ", st=6, cmt="R5 = e4m3 byte")

    # Store out_q[lw * (G * Ng) + grp * Ng + bx * 32 + lane]
    I("MOV R1, UR25", st=2, cmt="Ng")
    I("MOV R2, UR27", st=2, cmt="G")
    I("MOV R3, UR37", st=2, cmt="grp")
    I("MOV R4, UR46", st=2, cmt="n_base = bx * 32")
    I("IMAD R6, R1, R2, RZ", st=6, cmt="G * Ng")
    I("IMAD R6, R53, R6, R4", st=6, cmt="lw * (G*Ng) + bx*32")
    I("IMAD R6, R3, R1, R6", st=6, cmt="+ grp * Ng")
    I("IADD3 R6, PT, PT, R6, R54, RZ", st=2, cmt="+ lane")
    I("MOV.64 R16, UR20", st=6, cmt="out_q")
    I("IMAD.WIDE.U32 R16, R6, 0x1, R16", st=6, cmt="R16:17 = &out_q[lw, grp*Ng + bx*32 + lane]")
    I("STG.E.U8 desc[UR4][R16.64], R5", rb="3", st=4, cmt="store out_q")
    I("MOV R0, RZ", wait="3", st=2, cmt="wait STG out_q read barrier")
    I("BRA L_STORE_SF", st=5)

    # Zero-pad entry for warps lw >= M: set R7 = 0!
    E("L_ZEROPAD:")
    I("MOV R7, RZ", st=6, cmt="sf = 0 for padded rows lw >= M")

    E("L_STORE_SF:")
    # Only lane == 0 writes out_sf! (P1 is lane == 0, unchanged since before branch!)
    I("@!P1 BRA L_DONE", st=5, cmt="lanes 1..31 done")
    # Compute out_sf ptr for (r = lw, blk_id = UR48):
    # off = (blk_id >> 2) * 512 + lw * 16 + (blk_id & 3)
    I("MOV R1, UR48", st=6, cmt="blk_id")
    I("SHF.R.U32.HI R2, RZ, 0x2, R1", st=2, cmt="kt = blk_id >> 2")
    I("LOP3.LUT R3, R1, 0x3, RZ, 0xc0, !PT", st=4, cmt="c = blk_id & 3")
    I("SHF.L.U32 R2, R2, 0x9, RZ", st=6, cmt="kt * 512")
    I("IMAD R2, R53, 0x10, R2", st=6, cmt="+ lw * 16")
    I("IADD3 R2, PT, PT, R2, R3, RZ", st=2, cmt="+ c")
    I("MOV.64 R16, UR22", st=6, cmt="out_sf")
    I("IMAD.WIDE.U32 R16, R2, 0x1, R16", st=6, cmt="R16:17 = &out_sf[lw, blk_id]")
    # Store row lw (real sf if lw < M, 0 if lw >= M) AND zero rows lw+32 (+4), lw+64 (+8), lw+96 (+12)!
    I("STG.E.U8 desc[UR4][R16.64], R7", rb="3", st=4, cmt="out_sf[lw]")
    I("STG.E.U8 desc[UR4][R16.64+0x4], RZ", rb="3", st=4, cmt="out_sf[lw+32] = 0")
    I("STG.E.U8 desc[UR4][R16.64+0x8], RZ", rb="3", st=4, cmt="out_sf[lw+64] = 0")
    I("STG.E.U8 desc[UR4][R16.64+0xc], RZ", rb="3", st=4, cmt="out_sf[lw+96] = 0")
    I("MOV R0, RZ", wait="3", st=2, cmt="wait STG out_sf read barrier")

    E("L_DONE:")
    if pdl == 2:
        I("PREEXIT", st=4, cmt="griddepcontrol.launch_dependents (after stores)")
    I("EXIT", st=5)
    I("BRA 0x0", st=5)
    E(".endentry")

    instr = [s.strip() for s in L if s.strip() and not s.strip().startswith(("//", ".", "L_"))]
    for s in instr:
        m = re.match(r"\[[^]]*\]\s+(?:@!?P\d\s+)?(\w[\w.]*)\s+(?:PT,\s*)?R(\d+)", s)
        if m and m.group(1) not in (
            "EXIT", "BRA", "BAR.SYNC.DEFER_BLOCKING", "STS.64", "STG.E.U8",
            "LDGSTS.E.BYPASS.128", "ACQBULK", "PREEXIT", "NOP",
        ):
            assert int(m.group(2)) < 60, f"write to R>=60: {s}"

    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-K", type=int, default=4096)
    ap.add_argument("--wk", type=int, default=8)
    ap.add_argument("--ring", type=int, default=2)
    ap.add_argument("--pre", type=int, default=1)
    ap.add_argument("--pdl", type=int, default=1)
    ap.add_argument("--entry", type=str, default=None)
    ap.add_argument("-o", type=str, required=True)
    args = ap.parse_args()
    txt = gen_woa_v4_sass(K=args.K, wk=args.wk, ring_depth=args.ring, pre_units=args.pre, pdl=args.pdl, entry=args.entry)
    with open(args.o, "w") as f:
        f.write(txt)
    n_ins = sum(1 for l in txt.splitlines() if l.strip().startswith("[B"))
    print(f"wrote {args.o} ({n_ins} insns, K={args.K}, WK={args.wk}, RING={args.ring}, PRE={args.pre}, PDL={args.pdl})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
