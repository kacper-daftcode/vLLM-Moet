#!/usr/bin/env python3
"""Generate sass/moe_w2_mm*_a32.sass — M<=4 GEMM over 2-bit tensor-sym
planes, per-32 f32-scaled A (a32 format rev).

C[M,N] (bf16) = A(fp8 e4m3 + f32 per-32-group scales, [M,K]) @ W(2-bit
codes {-4,-1,1,4} fragment-major plane, block-32 UE8M0 scales) ^T.

a32 vs the original a128 format: the A-side scale was f32 per-token-
group-128, folded into the f32 masters once per kb128 (FFMA). a32
reads the scale plane at PER-32 stride (f32 [rows, K/32], desc `as`
row stride (K/32)*4) and folds once per k32 — broadcasting one scale
over consecutive 32-groups is identical to quantizing at a coarser
group, so ONE cubin set serves activation groups {32, 64, 128},
selected host-side (VLLM_MOE_W2_A32_G1/G2 + _UE8M0).

Measured outcome (GSM8K-200, 2x6000 quintal tau 1.0; the reason the
per-32 groups this rev was built for are NOT the default): finer A
groups did not shorten completions and cost accuracy vs the 2-bit/
quintal weight planes — 32/32 f32 95.5%/127tok, 32/32 e8m0 (native
MXFP8 A format, via QMMA.SF sfa) 95.5%/122, 32/128 f32 96.5%/124,
while 128/128+ue8m0 (the exact a128 numerics on these kernels)
reproduces 97.0%/122 (a128 anchor 97.0%/125, native 97.0%/116).
Production defaults = 128/128/ue8m0; op-level the finer groups
measure BETTER (bf16-ref worst_rel 1.0-1.2x lower), so the loss is
a serving-distribution effect, not a kernel defect.

Differences vs gen_skinny_fp8 inherited by the a128 lineage and kept:
  - B source: 2-bit plane (N*K/4 bytes). Per lane per k64: LDG.E.64 of
    the 8-byte fragment chunk -> PRMT-LUT decode to e4m3 on the INT pipe.
  - B scales: block-32 UE8M0 bytes feed QMMA.SF's sfb per k32 per TILE;
    sfa stays neutral.
  - Per-expert indirection: desc = 6 x u64 per pair {a, as, b, bs, c,
    m_rows} indexed by blockIdx.y; K/N compile-time per cubin.
  - Scales plane layout (pack_scales): sbyte[nb, ks, row16] at offset
    (nb*(K/32) + ks)*16 + r.

Geometry: grid.x = N/16, grid.y = num pairs; NWARP split-K, smem
reduce, bf16 epilogue. MC=1 (decode, M<=4) and MC=4 (prefill, full
m16 QMMA tile) ship; AFRAG (fragment-major A codes) rides on MC=4.
The a128-era MC=2 and MB=2 experiments are RETIRED here (superseded
by MC=4/AFRAG; never launched by the server) — regenerate from git
history if the bench ever needs them.
"""

import os
import sys

K = int(sys.argv[2]) if len(sys.argv) > 2 else 4096


def _nwarp(k):
    nb = k // 128
    cap = 8 if k >= 1024 else 4
    for n in range(min(cap, nb), 0, -1):
        if nb % n == 0:
            return n
    return 1


if os.environ.get("MOEW2_NWARP", "").strip() not in ("", "0"):
    raise ValueError(
        "MOEW2_NWARP override is unsafe: runtime launch geometry is part "
        "of the cubin ABI and is derived from K. Add a versioned manifest/"
        "filename before introducing a non-default geometry.")
NWARP = _nwarp(K)
MC = int(os.environ.get("MOEW2_MC", "1"))      # m-chunks per pair-entry
# MC=1: decode (rows 0..7 via c0/c1; rows 8..15 stay zero);  MC=4: the c2/c3
# QMMA quadrants carry rows 8..15 in the SAME decode pass = the FULL m16 tile.
# With sfa applying the per-row A scale in-instruction, MC=4 no longer needs
# a second scale register or split masters: the QMMA quad IS the master.
assert MC in (1, 4), "a32 supports MC=1 (decode) and MC=4 (prefill) only"
# AFRAG=1: the activation A is pre-packed FRAGMENT-MAJOR so each lane's whole
# m16k32 QMMA A-fragment (4 words) is contiguous -> ONE LDG.E.128 replaces the 4
# strided 4-byte LDG.E per k32. Cuts A-load instructions 4x (8->2 per k64). A is
# 55% of the LDG mix and the kernel is L1/load-issue bound at 4 CTA/SM, so this
# is the occupancy-NEUTRAL lever. The packer is pack_a_fragment_major/glue.
AFRAG = int(os.environ.get("MOEW2_AFRAG", "0"))
assert AFRAG in (0, 1)
if AFRAG:
    assert MC == 4, "AFRAG requires MC=4 (full m16 fragment)"
# Opt-in SM120 direct-SASS L2 eviction & software prefetch (default OFF -> existing pinned .sass byte-identical):
#   MOEW2_L2_OPT=0|ef|na|na_pf2 (unified preset):
#     0        : disabled (default; falls back to MOEW2_L2_HINT / MOEW2_PF2 if set)
#     ef       : LDG.E.EF.64 on 2-bit weights + LDG.E.CONSTANT.NA.U8 on scales (MC=1) + STG.E.EF on output
#     na       : LDG.E.CONSTANT.NA.64 on 2-bit weights (scales kept L1-cached -> optimal for MC=4 AFRAG)
#     na_pf2   : na + strictly in-bounds CCTL.E.PF2 (+2 k64 tiles ahead) on weight plane
#   MOEW2_L2_HINT=""|"ef"|"na"  -> LDG.E.64 | LDG.E.EF.64 | LDG.E.NA.64.CONSTANT on 2-bit weight plane R8
#   MOEW2_PF2=0|N               -> emit CCTL.E.PF2 [R8.64+(j+N)*0x100] when j+N < KSLICE//64
L2_OPT = os.environ.get("MOEW2_L2_OPT", "0").strip()
assert L2_OPT in ("0", "ef", "na", "na_pf2"), f"unknown MOEW2_L2_OPT={L2_OPT!r}"
L2_HINT = os.environ.get("MOEW2_L2_HINT", "").strip().lower()
assert L2_HINT in ("", "ef", "na"), f"MOEW2_L2_HINT must be '', 'ef', or 'na' (got {L2_HINT!r})"
PF2_DIST = int(os.environ.get("MOEW2_PF2", "0"))
assert PF2_DIST >= 0
if L2_OPT != "0":
    _W_LDG64 = "LDG.E.EF.64" if L2_OPT == "ef" else "LDG.E.CONSTANT.NA.64"
    _SC_LDG8 = "LDG.E.CONSTANT.NA.U8" if (L2_OPT == "ef" and not AFRAG) else "LDG.E.U8"
    _PF2_DIST = PF2_DIST if PF2_DIST > 0 else (2 if L2_OPT == "na_pf2" else 0)
else:
    _W_LDG64 = {"": "LDG.E.64", "ef": "LDG.E.EF.64", "na": "LDG.E.NA.64.CONSTANT"}[L2_HINT]
    _SC_LDG8 = "LDG.E.U8"
    _PF2_DIST = PF2_DIST
KSLICE = K // NWARP
assert KSLICE % 128 == 0
NTHR = NWARP * 32
SMEM = NWARP * 1024 + (2048 if NTHR > 256 else 0)
ACC0, ACC1 = 48, 52

OUT = []


def L(s=""):
    OUT.append(s)


L("// moe_w2_mm — M<=4 GEMM over 2-bit tensor-sym planes, per-32 f32 A scales")
L("// (a32 — GENERATED by gen/gen_moe_w2.py; edit the generator, not this file).")
L("// PRMT-LUT decode {-4,-1,1,4} -> e4m3; block-32 UE8M0 via QMMA.SF sfb;")
L("// A f32 scales folded per k32 (a128 folded per kb128 — the 4x-coarser")
L("// groups were the last activation-precision gap vs native);")
L("// per-(expert,token-group) desc table indexed by CTAID.Y.")
L(".entry moe_w2_mm")
L("    .reg R0-R95")
L("    .param u64 d_desc")        # [pairs][6] u64 table
L("    .param u32 ldb")           # K (bytes per A row; codes row = K/4)
L("    .param u32 n_k64")
L("    .param u32 ldc")           # N*2
L("    .param u32 n_kb128")       # K/128 (As row stride = n_kb128*16 B = K/8)
L(f"    .shared .align 16 smem[{SMEM}]")
L()
L("    // ---- prologue ----")
L("    S2R R80, SR_TID.X ;")
L("    LDCU.64 UR4, c[0x0][0x358] ;")
L("    UMOV UR6, 0x0 ;")
L("    S2R R81, SR_CTAID.X ;                    // n-block (16 rows)")
L("    S2R R92, SR_CTAID.Y ;                    // (expert, token-group) pair")
L("    LDC R82, c[0x0][0x388] ;                 // ldb = K")
L("    LDC R84, c[0x0][0x394] ;                 // n_kb128")
L("    SHF.R.U32.HI R85, RZ, 0x5, R80 ;         // wid")
L("    LOP3.LUT R86, R80, 0x1f, RZ, 0xc0, !PT ; // lane")
L("    SHF.R.U32.HI R87, RZ, 0x2, R86 ;         // g")
L("    LOP3.LUT R88, R86, 0x3, RZ, 0xc0, !PT ;  // t")
L("    SHF.L.U32 R89, R88, 0x2, RZ ;            // 4t")
L()
L("    // desc = d_desc + pair*48 ; fields: a, as, b(codes), bs, c, m_rows")
L("    LDC.64 R2, c[0x0][0x380] ;               // d_desc")
L("    IMAD R0, R92, 0x30, RZ ;")
L("    IMAD.WIDE.U32 R2, PT, R0, 0x1, R2 ;")
L("    LDG.E.128 R4, desc[UR4][R2.64] ;         // a_lo,a_hi,as_lo,as_hi")
L("    LDG.E.128 R8, desc[UR4][R2.64+0x10] ;    // b_lo,b_hi,bs_lo,bs_hi")
L("    LDG.E.128 R12, desc[UR4][R2.64+0x20] ;   // c_lo,c_hi,m,pad")
L("    MOV R64, R4 ; MOV R65, R5 ;              // d_a")
L("    MOV R66, R6 ; MOV R67, R7 ;              // d_as")
L("    MOV R68, R8 ; MOV R69, R9 ;              // d_b (2-bit plane)")
L("    MOV R74, R10 ; MOV R75, R11 ;            // d_bs (scale plane)")
L("    MOV R76, R12 ; MOV R77, R13 ;            // d_c")
L("    MOV R79, R14 ;                           // m_rows")
L("    // pad pair (m_rows==0, moe_align filler): leave before any plane I/O")
L("    ISETP.EQ.AND P4, PT, R79, RZ, PT ;")
L("    @P4 EXIT ;")
L("    LDC R78, c[0x0][0x390] ;                 // ldc")
L()
L("    // P2: g < m_rows (A row-g loads); P5 (MC=4): g+8 < m_rows (c2/c3 rows)")
L("    ISETP.LT.AND P2, PT, R87, R79, PT ;")
if MC == 4:
    L("    IADD3 R0, PT, PT, R79, -0x8, RZ ;")
    L("    ISETP.LT.AND P5, PT, R87, R0, PT ;")  # P5: g+8 < m_rows
L()
L(f"    // B plane ptr: (ctaid.x*(K/64) + wid*(KSLICE/64)) blocks of 256B,")
L("    // + lane*8 inside the block")
L("    LDC R83, c[0x0][0x38c] ;                 // n_k64 = K/64")
L("    IMAD R0, R81, R83, RZ ;                  // nb * n_k64")
L(f"    IMAD R0, R85, {hex(KSLICE // 64)}, R0 ;  // + wid slice base (k64 units)")
L("    SHF.L.U32 R0, R0, 0x8, RZ ;              // *256B per (nb,k64,32 lanes)")
L("    IMAD.WIDE.U32 R8, PT, R0, 0x1, R68 ;")
L("    SHF.L.U32 R1, R86, 0x3, RZ ;             // lane*8")
L("    IMAD.WIDE.U32 R8, PT, R1, 0x1, R8 ;          // -> R8: lane's plane ptr")
L()
L("    // Bs plane ptr: ((nb*(K/32) + wid*(KSLICE/32))*16 + g  [16 row")
L("    // bytes per k32; lane reads row g (tile0) and row 8+g (tile1)]")
L("    SHF.R.U32.HI R0, RZ, 0x5, R82 ;          // K/32")
L("    IMAD R1, R81, R0, RZ ;")
L(f"    IMAD R1, R85, {hex(KSLICE // 32)}, R1 ;")
L("    SHF.L.U32 R1, R1, 0x4, RZ ;              // *16")
L("    IADD3 R1, PT, PT, R1, R87, RZ ;          // + g")
L("    IMAD.WIDE.U32 R74, PT, R1, 0x1, R74 ;        // -> R74: lane's sbyte ptr")
L()
L("    // A row ptr (row g, direct fp8)")
if AFRAG:
    L(f"    // A-frag ptr: base + wid*(16*KSLICE) + lane*32 ; LDG.128 per k32")
    L(f"    IMAD R0, R85, {hex(16 * KSLICE)}, RZ ;   // wid * 16*KSLICE bytes")
    L("    IMAD R0, R86, 0x20, R0 ;                 // + lane*32 (lane's frag)")
    L("    IMAD.WIDE.U32 R64, PT, R0, 0x1, R64 ;        // -> R64: lane A-frag ptr")
else:
    L("    IMAD.WIDE.U32 R64, PT, R87, R82, R64 ;       // + g*K")
    L("    IMAD.WIDE.U32 R64, PT, R89, 0x1, R64 ;       // + 4t")
    L(f"    IMAD R0, R85, {hex(KSLICE)}, RZ ;")
    L("    IMAD.WIDE.U32 R64, PT, R0, 0x1, R64 ;        // + wid K-slice")
L("    // As ptr (f32 [rows, K/32] — per-32 groups, 4x finer than a128)")
L("    SHF.L.U32 R0, R84, 0x4, RZ ;             // As row stride = n_kb128*16 = K/8")
L("    IMAD.WIDE.U32 R66, PT, R87, R0, R66 ;        // + g*stride")
L(f"    IMAD.WIDE.U32 R66, PT, R85, {hex(KSLICE // 8)}, R66 ;  // + wid slice")
L()
L("    // constants: pad A words zero, LUT, neutral sfa, As regs zero, accs zero")
L("    MOV R28, 0x7f7f7f7f ;                    // sfa neutral")
_zero = [5, 7, 21, 23, 4, 6, 20, 22, 30, 31, 40, 41, 42, 43, 44, 45, 46, 47]
if MC == 4:
    _zero += [10, 11]                            # As[g+8] k32a/b (MC=4 folds)
for r in _zero:
    L(f"    MOV R{r}, RZ ;")
L("    MOV R27, 0x4838b8c8 ;                    // PRMT LUT: -4,-1,1,4 e4m3")
for r in list(range(ACC0, ACC0 + 4)) + list(range(ACC1, ACC1 + 4)):
    L(f"    MOV R{r}, RZ ;")
L()


def emit_k64(j):
    """One k64: load 8B codes + 4 B-sbytes + 2(4) A f32 scales + A bytes;
    decode; per k32: 2x QMMA into kb-accs then FFMA fold into the masters
    (the a128 fold ran once per kb128 — per-32 A groups fold every k32)."""
    plane_off = 0x100 * j           # 256B per k64 block (32 lanes x 8B)
    aoff = 0x40 * j
    soff = 0x20 * j                 # 2 k32 x 16 row bytes per k64
    as_off = 8 * j                  # 2 f32 scales per k64
    L(f"    // ---- k64 {j} ----")
    L(f"    @P2 LDG.E R30, desc[UR4][R66.64+{hex(as_off)}] ;      // As[g, k32a]")
    L(f"    @P2 LDG.E R31, desc[UR4][R66.64+{hex(as_off + 4)}] ;  // As[g, k32b]")
    if MC == 4:
        as_ck = 8 * ((globals().get("K") or K) // 8)             # +8 rows (K/8 B each)
        L(f"    @P5 LDG.E R10, desc[UR4][R66.64+{hex(as_off + as_ck)}] ;      // As[g+8, k32a]")
        L(f"    @P5 LDG.E R11, desc[UR4][R66.64+{hex(as_off + 4 + as_ck)}] ;  // As[g+8, k32b]")
    # 2-bit fragment chunk: R24 = bytes [t0a_lo, t0a_hi, t0b_lo, t0b_hi],
    #                       R25 = tile1 likewise
    L(f"    {_W_LDG64} R24, desc[UR4][R8.64+{hex(plane_off)}] ;     // codes 8B")
    if _PF2_DIST > 0 and j + _PF2_DIST < (KSLICE // 64):
        L(f"    CCTL.E.PF2 [R8.64+{hex(0x100 * (j + _PF2_DIST))}] ;             // L2 prefetch +{_PF2_DIST} k64 tiles (in-bounds)")
    L(f"    {_SC_LDG8} R26, desc[UR4][R74.64+{hex(soff)}] ;         // S[g, k32a]")
    L(f"    {_SC_LDG8} R29, desc[UR4][R74.64+{hex(soff + 0x8)}] ;   // S[8+g, k32a]")
    L(f"    {_SC_LDG8} R56, desc[UR4][R74.64+{hex(soff + 0x10)}] ;  // S[g, k32b]")
    L(f"    {_SC_LDG8} R57, desc[UR4][R74.64+{hex(soff + 0x18)}] ;  // S[8+g, k32b]")
    if AFRAG:
        # fragment-major A: the lane's whole m16k32 A-fragment (4 words = rows
        # g/g+8 x 2 K-quads) is contiguous; base R64 = d_a + wid*(16*KSLICE) + lane*32 is
        # provably 32-B aligned, offsets 0x400*j are 32-B aligned, R4 & R20 are R(4k)-aligned.
        # Opt-in MOEW2_LDG256=ell2|enl2|efl2 (default "" = unchanged 2x LDG.E.128):
        # SM120 dual-dest order: R20 (first, hi bytes 16..31), R4 (second, lo bytes 0..15).
        # Silicon verified on RTX PRO 6000 SM120: ell2/enl2 wins -1.79%..-5.36% across k4096..k7168
        # with 0 regressions (use ell2/enl2 rather than efl2 since A-frag is L2-shared across N-blocks).
        _a256 = os.environ.get("MOEW2_LDG256", "").strip().lower()
        _a256_mnem = {"efl2": "LDG.E.EF.EFL2.256", "ell2": "LDG.E.ELL2.256", "enl2": "LDG.E.ENL2.256"}.get(_a256, "")
        if _a256_mnem:
            L(f"    {_a256_mnem} R20, R4, desc[UR4][R64.64+{hex(0x400 * j)}] ;  // widened A-frag k32a+b (R4=lo, R20=hi)")
        else:
            L(f"    LDG.E.128 R4, desc[UR4][R64.64+{hex(0x400 * j)}] ;        // A-frag k32a rows0-15 -> R4-7")
            L(f"    LDG.E.128 R20, desc[UR4][R64.64+{hex(0x400 * j + 0x10)}] ;  // A-frag k32b rows0-15 -> R20-23")
    else:
        L(f"    @P2 LDG.E R4, desc[UR4][R64.64+{hex(aoff)}] ;         // A w0 lo (a0 row g)")
        L(f"    @P2 LDG.E R6, desc[UR4][R64.64+{hex(aoff + 0x10)}] ;  // A w2 (a2 row g)")
        L(f"    @P2 LDG.E R20, desc[UR4][R64.64+{hex(aoff + 0x20)}] ;")
        L(f"    @P2 LDG.E R22, desc[UR4][R64.64+{hex(aoff + 0x30)}] ;")
        if MC == 4:
            # a1/a3 fragment slots = rows g+8 -> the c2/c3 QMMA quadrants. Load the
            # upper-half tokens (offset +8 rows = +8*K bytes) into R5/R7/R21/R23.
            a_ck = 8 * (globals().get("K") or K)
            L(f"    @P5 LDG.E R5, desc[UR4][R64.64+{hex(aoff + a_ck)}] ;          // a1 k32a row g+8")
            L(f"    @P5 LDG.E R7, desc[UR4][R64.64+{hex(aoff + 0x10 + a_ck)}] ;   // a3 k32a row g+8")
            L(f"    @P5 LDG.E R21, desc[UR4][R64.64+{hex(aoff + 0x20 + a_ck)}] ;  // a1 k32b row g+8")
            L(f"    @P5 LDG.E R23, desc[UR4][R64.64+{hex(aoff + 0x30 + a_ck)}] ;  // a3 k32b row g+8")
    L("    // spread 2-bit codes to nibble selectors + PRMT decode")
    # byte b of R24 -> selector word; chunk order [t0a_lo, t0a_hi, t0b_lo,
    # t0b_hi]; decode into B regs: k32a tile0 pair (R32,R33), k32b (R34,R35)
    # tile1 from R25 -> (R36,R37),(R38,R39)
    for (src, bit), dst in (
        (("R24", 0), 32), (("R24", 8), 33), (("R24", 16), 34), (("R24", 24), 35),
        (("R25", 0), 36), (("R25", 8), 37), (("R25", 16), 38), (("R25", 24), 39),
    ):
        # extract byte -> spread to 4 nibbles: n = b&3 | (b&0xC)<<2 |
        # (b&0x30)<<4 | (b&0xC0)<<6   (4x LOP3 + 3x IMAD, then PRMT)
        L(f"    SHF.R.U32.HI R0, RZ, {hex(bit)}, {src} ;" if bit else
          f"    MOV R0, {src} ;")
        L("    LOP3.LUT R1, R0, 0x03, RZ, 0xc0, !PT ;")
        L("    LOP3.LUT R2, R0, 0x0c, RZ, 0xc0, !PT ;")
        L("    LOP3.LUT R3, R0, 0x30, RZ, 0xc0, !PT ;")
        L("    LOP3.LUT R0, R0, 0xc0, RZ, 0xc0, !PT ;")
        L("    IMAD R1, R2, 0x4, R1 ;                   // |= (b&0xC)<<2")
        L("    IMAD R1, R3, 0x10, R1 ;")
        L("    IMAD R1, R0, 0x40, R1 ;")
        L(f"    PRMT R{dst}, R27, R1, RZ ;               // 4x e4m3 bytes")
    def fold(x, y):
        """masters += kb-acc * As (x = As[g] reg, y = As[g+8] reg), acc reset.
        B block scale is already applied in-QMMA via sfb."""
        L(f"    FFMA R48, R40, {x}, R48 ;")
        L(f"    FFMA R49, R41, {x}, R49 ;")
        L(f"    FFMA R52, R44, {x}, R52 ;")
        L(f"    FFMA R53, R45, {x}, R53 ;")
        L("    MOV R40, RZ ; MOV R41, RZ ;")
        L("    MOV R44, RZ ; MOV R45, RZ ;")
        if MC == 4:
            L(f"    FFMA R50, R42, {y}, R50 ;")
            L(f"    FFMA R51, R43, {y}, R51 ;")
            L(f"    FFMA R54, R46, {y}, R54 ;")
            L(f"    FFMA R55, R47, {y}, R55 ;")
            L("    MOV R42, RZ ; MOV R43, RZ ;")
            L("    MOV R46, RZ ; MOV R47, RZ ;")

    L("    // QMMA + fold per k32 (sfb = lane's COLUMN row scale, tile-exact)")
    L("    QMMA.SF.16832.F32.E4M3.E4M3.E8 R40, R4, R32, R40, R28, R26, UR6 ;")
    L("    QMMA.SF.16832.F32.E4M3.E4M3.E8 R44, R4, R36, R44, R28, R29, UR6 ;")
    L("    // fold k32a: masters += acc * As[·, k32a]")
    fold("R30", "R10")
    L("    QMMA.SF.16832.F32.E4M3.E4M3.E8 R40, R20, R34, R40, R28, R56, UR6 ;")
    L("    QMMA.SF.16832.F32.E4M3.E4M3.E8 R44, R20, R38, R44, R28, R57, UR6 ;")
    L("    // fold k32b: masters += acc * As[·, k32b]")
    fold("R31", "R11")


n_k64 = KSLICE // 64
L(f"    // ---- K march: {n_k64} x k64 ----")
for j in range(n_k64):
    emit_k64(j)
L()
L("    // OCCUPANCY: recompute the IDs the epilogue needs (tid/wid/lane/ctaid.x/")
L("    // ldc) HERE instead of carrying them from the prologue -> their live")
L("    // intervals no longer span the K-loop -> lower loop register pressure ->")
L("    // lower (liveness-based) regcount -> more CTA/SM. Cheap: S2R + shifts.")
L("    S2R R80, SR_TID.X ;")
L("    SHF.R.U32.HI R85, RZ, 0x5, R80 ;         // wid")
L("    LOP3.LUT R86, R80, 0x1f, RZ, 0xc0, !PT ; // lane")
L("    S2R R81, SR_CTAID.X ;                     // n-block")
L("    LDC R78, c[0x0][0x390] ;                  // ldc")
L("    // reload d_c + m_rows from desc (free their across-loop live intervals)")
L("    S2R R92, SR_CTAID.Y ;")
L("    LDC.64 R2, c[0x0][0x380] ;                // d_desc")
L("    IMAD R0, R92, 0x30, RZ ;")
L("    IMAD.WIDE.U32 R2, PT, R0, 0x1, R2 ;           // desc ptr")
L("    LDG.E.64 R76, desc[UR4][R2.64+0x20] ;     // d_c (c_lo, c_hi)")
L("    LDG.E R79, desc[UR4][R2.64+0x28] ;        // m_rows")
L("    // ---- epilogue: smem split-K reduce + bf16 store (skinny lineage) ----")
L("    IMAD R0, R85, 0x400, RZ ;")
L("    SHF.L.U32 R1, R86, 0x4, RZ ;")
L("    IADD3 R0, PT, PT, R0, R1, RZ ;")
# Master slots 2,3 (c2/c3 = rows 8..15) are folded only at MC=4; at MC=1 they
# stay exactly zero (never folded, A rows 8..15 never loaded) and the store
# predicate row < m_rows masks them anyway.
for i in range(4):
    L(f"    STS [R0+{hex(i * 4)}], R{ACC0 + i} ;")
for i in range(4):
    L(f"    STS [R0+{hex(0x200 + i * 4)}], R{ACC1 + i} ;")
L("    BAR.SYNC.DEFER_BLOCKING 0x0 ;")
L()


def emit_reduce_store(slot_base, row_off=0):
    sb = f"+{hex(slot_base)}" if slot_base else ""
    L(f"    // slot = tid{sb}")
    # Non-pow2 NTHR (first hit: K=3584 -> NWARP=7/224 thr, K=384 -> 3/96):
    # the tail pass pushes R19 past the 256 real slots -> OOB smem reads
    # (beyond the declared window) and stores into the NEXT n-block's
    # columns (R3 = R19>>7 reaches 2-3). Clamp the slot with an
    # unconditional AND 0xff (identity for in-range values; OOB threads
    # read some valid slot instead) and kill the OOB threads' store with
    # a tid guard — 256-slot_base is a compile-time constant. Pow2 NTHR
    # tiles [0,256) exactly, so shipped kernels are unaffected (regen is
    # byte-identical).
    overflow = slot_base + min(NTHR, 256) > 256
    if slot_base:
        L(f"    IADD3 R19, PT, PT, R80, {hex(slot_base)}, RZ ;")
    else:
        L("    MOV R19, R80 ;")
    if overflow:
        L("    LOP3.LUT R19, R19, 0xff, RZ, 0xc0, !PT ; // clamp OOB slot (reads)")
    L("    LOP3.LUT R2, R19, 0x7f, RZ, 0xc0, !PT ;")
    L("    SHF.R.U32.HI R3, RZ, 0x7, R19 ;")
    L("    IMAD R4, R3, 0x200, RZ ;")
    L("    IMAD R4, R2, 0x4, R4 ;")
    L("    LDS R30, [R4] ;")
    for wid in range(1, NWARP):
        L(f"    IADD3 R5, PT, PT, R4, {hex(wid * 0x400)}, RZ ;")
        L("    LDS R21, [R5] ;")
        L("    FADD R30, R30, R21 ;")
    L("    SHF.R.U32.HI R20, RZ, 0x2, R2 ;")
    L("    LOP3.LUT R21, R2, 0x3, RZ, 0xc0, !PT ;")
    L("    SHF.R.U32.HI R22, RZ, 0x2, R20 ;")
    L("    SHF.R.U32.HI R23, RZ, 0x1, R21 ;")
    L("    IMAD R22, R23, 0x8, R22 ;")
    L("    LOP3.LUT R24, R20, 0x3, RZ, 0xc0, !PT ;")
    L("    LOP3.LUT R25, R21, 0x1, RZ, 0xc0, !PT ;")
    L("    IMAD R24, R24, 0x2, R25 ;")
    L("    SHF.L.U32 R26, R81, 0x4, RZ ;")
    L("    IMAD R26, R3, 0x8, R26 ;")
    L("    IADD3 R26, PT, PT, R26, R24, RZ ;")
    L("    SHFL.DOWN PT, R31, R30, 0x1, 0x1f ;")
    L("    F2FP.BF16.F32.PACK_AB R31, R31, R30 ;")
    if row_off:
        L(f"    IADD3 R22, PT, PT, R22, {hex(row_off)}, RZ ;")
    L("    ISETP.LT.AND P1, PT, R22, R79, PT ;")
    L("    ISETP.EQ.AND P1, PT, R25, RZ, P1 ;")
    if NTHR > 256:
        L("    ISETP.LT.U32.AND P1, PT, R19, 0x100, P1 ;")
    if overflow:
        L(f"    ISETP.LT.U32.AND P1, PT, R80, {hex(256 - slot_base)}, P1 ; "
          "// kill OOB stores")
    L("    IMAD R14, R22, R78, RZ ;")
    L("    IMAD R14, R26, 0x2, R14 ;")
    L("    MOV R15, RZ ;")
    L("    IADD.64 R16, R14, R76 ;")
    _stg_op = "STG.E.EF" if L2_OPT == "ef" else "STG.E"
    L(f"    @P1 {_stg_op} desc[UR4][R16.64], R31 ;")


for base in range(0, 256, min(NTHR, 256)):
    emit_reduce_store(base)
L("    EXIT ;")

# OCCUPANCY: regcount = (max_reg+32)&~31 (main.rs) -> need max_reg<=63 for
# regcount 64 = 4 CTA/SM (vs 96 = 2). The loop live-set fits in <=64, so renumber
# every >R63 register into free <=63 slots. Epilogue-needed values (tid/wid/lane/
# ctaid.x/ldc/d_c/m_rows) are RECOMPUTED in the epilogue so their loop-spanning
# live intervals vanish; they must land OUTSIDE the reduce's scratch set
# {R2-5,14-26,30,31}. NB: R62/R63 are ILLEGAL as MOV-dest / LDG-addr-base on
# SM120 -> never target them with a pointer. Prologue-only IDs may land on the
# kb-acc slots R40-47 (their live ranges end at the constants section, which
# zeroes the accs); MC=4's As[g+8] pair lives in R10/R11 (desc-load scratch,
# dead after the prologue, NOT a remap target). The a128 renumber applies
# verbatim to both MC=1 and MC=4: regcount 64 = 4 CTA/SM.
_remap = {
    64: 58, 65: 59, 66: 60, 67: 61,                    # A, As (loop-live)
    74: 16, 75: 17,                                    # Bs (loop-live; R16/17 free)
    68: 32, 69: 33,                                    # d_b base (prologue)
    80: 34, 81: 35, 82: 36, 83: 37, 84: 38, 85: 39,    # tid,ctaid.x,K,nk64,nkb128,wid
    86: 44, 87: 45, 88: 46, 89: 47, 92: 18,            # lane,g,t,4t,ctaid.y
    76: 42, 77: 43, 78: 41, 79: 40,                    # d_c, ldc, m_rows
}
_maxreg = 61
import re as _re
def _occ(s):
    if ".reg R0-R95" in s:
        return s.replace("R0-R95", f"R0-R{_maxreg}")
    for _a in sorted(_remap, reverse=True):   # desc order: extra safety
        s = _re.sub(rf"\bR{_a}\b", f"R{_remap[_a]}", s)
    return s
OUT = [_occ(s) for s in OUT]

path = sys.argv[1] if len(sys.argv) > 1 else "sass/moe_w2_mm_a32.sass"
open(path, "w").write("\n".join(OUT) + "\n")
print(f"wrote {path} ({len(OUT)} lines, K={K}, NWARP={NWARP}, MC={MC}, AFRAG={AFRAG})")
