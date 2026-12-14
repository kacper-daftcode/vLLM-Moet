#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate and CUBIT_VERIFY SM120 direct-SASS K=6 EXL3 decode kernels for Kimi-K3.1-Pro
dense linear shapes (628+ launches/step!).

Native K3.1 ABI (ZERO weight repacking, drop-in replacement for `k_exl3_gemv<6,1,*,true>`):
  - Input weights : K3.1 M-major `trellis [M/16, K/16, 96]` uint16 (192 B/tile, 384 B/2-tile pair)
  - Input acts    : K3.1 `bfrag [K/16, 32, 4]` uint32 (from existing `k_exl3_bfrag_bf16`)
  - Output        : FP32 `partials [k_splits, 8, M]` (fed directly into `k_exl3_reduce_had128`)

SM120 Direct-SASS Optimizations over `nvcc`-compiled `k_exl3_gemv<6,1,0,true>`:
  1. Coalesced `LDGSTS.E.BYPASS.128` weight ring (24 active + 8 dup lanes -> 384 B = 2 K-tiles)
     with SM120 `L2::evict_first` policy descriptor (`UR6:UR7 = 0x12f00000_00000000`):
     eliminates 2.67x redundant 32-bit `LDG.E.EF` traffic and 5x `IMAD.WIDE.U32`/tile!
  2. 3-word `LDS` + 3x `SHF.R.U64` + 5x `SHF.R.U32.HI` + 8x `SGXT.U32` bit-window extractor
     (proven bit-exact vs `Exl3Win<6>` across all 32 lanes x 8 codewords).
  3. Alternating A-fragment register banks (`R20:R23` even K-tile <-> `R40:R43` odd K-tile):
     guarantees ZERO SM120 `TENSOR HOLD` hazards behind `HMMA.16816.F32`.
  4. Role-asymmetric yield flag (`SM120_T3_QUADRANT_RESULTS.md` §2):
     `Y=1` on `HMMA.16816.F32` ONLY, `Y=0` on all EXL3-ALU decode instructions.
  5. `.regcount 64` (4 CTAs/SM at 256 threads/CTA) + 8 KB SMEM + compact looped body (<5 KB).
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

CUBIT_BIN = Path(os.environ.get("CUBIT_BIN", "/opt/cubit/target/release/cubit"))
CUBIT_DIR = Path(os.environ.get("CUBIT_DIR", "/opt/cubit"))
MERC_STUB = Path(
    os.environ.get("EXL3_MERC_STUB", "/opt/vLLM-Moet/kernels/sass/qmma_e4m3.merc.stub")
)
OUT_DIR = Path(__file__).resolve().parent / "cubins_k31_exl3_k6"


@dataclass(frozen=True)
class K31Shape:
    name: str
    M: int
    K: int
    k_splits: int
    calls_per_step: int
    notes: str

    @property
    def kt16(self) -> int:
        assert self.K % 16 == 0
        return self.K // 16

    @property
    def per(self) -> int:
        assert self.kt16 % (2 * self.k_splits) == 0, (
            f"{self.name}: Kt16={self.kt16} not divisible by 2*k_splits={2 * self.k_splits}"
        )
        return self.kt16 // self.k_splits

    @property
    def n_pairs(self) -> int:
        return self.per // 2

    @property
    def grid_x(self) -> int:
        assert self.M % 128 == 0
        return self.M // 128

    @property
    def total_ctas(self) -> int:
        return self.grid_x * self.k_splits

    @property
    def kernel_name(self) -> str:
        return f"k31_exl3_k6_m8_m{self.M}_k{self.K}_s{self.k_splits}"


# Top 8 Kimi-K3.1-Pro + DSpark EXL3 6-bpw dense linear families (from rank0_meta.json + replicated_meta.json!)
# Covers 612 / 628 = 97.5% of all EXL3 dense linear launches per decode step!
K31_TOP_SHAPES: tuple[K31Shape, ...] = (
    K31Shape("kda_in_proj_qkvgfab", 6144, 7168, 8,  69,  "KDA QKVGFAB (largest single family)"),
    K31Shape("o_proj",              7168, 1536, 4,  98,  "KDA(69)+DSA(24)+DSpark(5) o_proj"),
    K31Shape("shared_gate_up",      1536, 7168, 16, 116, "MoE shared.gate_up(92)+MLA qkv_a(24)"),
    K31Shape("shared_down",         7168, 768,  4,  92,  "MoE shared.down"),
    K31Shape("routed_down",         512,  7168, 16, 92,  "Latent MoE routed_down (orig_m=448->512)"),
    K31Shape("routed_up",           896,  3584, 16, 92,  "Latent MoE routed_up"),
    K31Shape("mla_q_b_proj",        2304, 1536, 8,  29,  "DSA(24)+DSpark(5) q_b_proj"),
    K31Shape("dsa_indexer_wq",      4096, 1536, 6,  24,  "DSA indexer wq_index (replicated)"),
)


def _emit_decode_and_hmma(
    lines: list[str],
    *,
    smem_off: int,
    a_base: int,
    b_reg: int,
    b_wait_mask: str,
    depbar_le: int | None = None,
    advance_tr_reg: int | None = None,
    ldgsts_slot_off: int | None = None,
    ldgsts_ptr_reg: int | None = None,
    advance_bf_reg: int | None = None,
    b_reload_reg: int | None = None,
    b_reload_ptr_reg: int | None = None,
    b_reload_wbar: str = "-",
    tag: str = "",
) -> None:
    """Emit 1 K-tile (16x16, 8 weights/lane) EXL3 K=6 MUL1 decode + HMMA.16816.F32.

    Register convention (zero-hazard v2):
      - `a_base` in {20, 40}: writes decoded weights into R{a_base}..R{a_base+3}
          a0 = R{a_base+0} (cw[0], cw[1])
          a1 = R{a_base+1} (cw[4], cw[5])
          a2 = R{a_base+2} (cw[2], cw[3])
          a3 = R{a_base+3} (cw[6], cw[7])
      - `b_reg` in {24, 26}: reads bfrag pair R{b_reg}:R{b_reg+1} (guarded by `b_wait_mask`:
          B-1---- for W1 even bfrag R24:25, B--2--- for W2 odd bfrag R26:27)
      - Weight pointers (dual, stride R45=0x300): R12:R13 (slot 0), R48:R49 (slot 1).
        Every LDGSTS carries R3 read barrier (W-) + LDGDEPBAR (W0); pointers ONLY advance
        after DEPBAR.LE SB0 AND B---3-- (>120 cy before next LDGSTS!).
      - Bfrag pointers (dual, stride R46=0x400): R14:R15 (even, W1), R50:R51 (odd, W2).
        Pointers ONLY advance after their own W1/W2 wait on HMMA (>100 cy before next LDG!).
      - Accumulator: R28:R31 (FP32)
      - Scratch: R2, R3, R53 (LDS, W4/W5), R8, R9, R54 (SHF.R.U64), R36..R39 (decode ALU)
      - Live constants: R4 (s_hi), R19 (s_mid), R55 (s_lo), R5 (0x1eee1eee),
                        R6 (0x01010101), R7 (0x6400), R44 (0xc931c931), R45 (0x300), R46 (0x400)
      - Role-asymmetric yield: Y on HMMA ONLY, '-' on all ALU ops!
    """
    a0, a1, a2, a3 = a_base, a_base + 1, a_base + 2, a_base + 3
    off_s = f"+0x{smem_off:x}" if smem_off else ""
    lines.append(f"    // ---- tile {tag} (smem{off_s}, A=R{a0}:R{a3}, B=R{b_reg}:R{b_reg+1}) ----")

    # 0. Official SM120 async-copy drain (DEPBAR.LE SB0, 0x1 or 0x0) before reading a freshly-copied SMEM slot.
    #    RD8 Front T C8: Blackwell DEPBAR.LE unconditionally requires S >= 4 for BOTH Y=0 and Y=1
    #    (S01..S03 silently corrupts 100% at W=1 and 12.5%-55% at W=32 on all 4 tail sites where LDS follows immediately).
    if depbar_le is not None:
        lines.append(f"    [B------:R-:W-:-:S04] DEPBAR.LE SB0, 0x{depbar_le:x} ;  // drain async weight copy group (RD8 Front T C8: S>=4)")
    # Advance this slot's weight pointer ONLY after DEPBAR + R3 read-barrier drain (>120 cy before next LDGSTS!)
    if advance_tr_reg is not None:
        lines.append(
            f"    [B---3--:R-:W-:-:S06] IMAD.WIDE.U32 R{advance_tr_reg}, PT, R45, 0x1, R{advance_tr_reg} ;  // slot ptr += 768 B (post-R3!)"
        )

    # 1. Load w1 (W4) and w0 (W5), wait BOTH before SHF R8/R9, then reuse W4 cleanly for w2 (0 recycle-stale!)
    lines.append(f"    [B------:R-:W4:-:S04] LDS R2, [R11{off_s}] ;  // w1 (W4)")
    lines.append(f"    [B------:R-:W5:-:S04] LDS R3, [R1{off_s}] ;   // w0 (W5)")

    # 2. Extract R8 & R9 from (w0, w1) waiting B----45, then load w2 (reusing W4 after wait!)
    lines.append("    [B----45:R-:W-:-:S01] SHF.R.U64 R8, R2, R4, R3 ;    // cw[0], cw[1]")
    lines.append(f"    [B------:R-:W4:-:S04] LDS R53, [R52{off_s}] ;       // w2 (W4, clean reuse)")
    lines.append("    [B------:R-:W-:-:S01] SHF.R.U64 R9, R2, R19, R3 ;   // cw[2], cw[3], cw[4]")
    lines.append("    [B----4-:R-:W-:-:S04] SHF.R.U64 R54, R53, R55, R2 ; // cw[5], cw[6], cw[7]")

    # Optional: refill this SMEM slot after ALL 3 LDS have completed (B----4- drained above!).
    # LDGSTS carries R3 read barrier & W- (no wait mask: never_waits), committed to SB0 via LDGDEPBAR (W0)!
    if ldgsts_slot_off is not None:
        assert ldgsts_ptr_reg is not None
        s_off = f"+0x{ldgsts_slot_off:x}" if ldgsts_slot_off else ""
        lines.append(
            f"    [B------:R3:W-:-:S02] LDGSTS.E.BYPASS.128 [R10{s_off}], desc[UR6][R{ldgsts_ptr_reg}.64] ;  // refill slot (L2::EF, R3)"
        )
        lines.append("    [B------:R-:W0:-:S02] LDGDEPBAR ;  // commit copy group to SB0")

    # 3. Half-tile A: cw[7]=r54, cw[6]=r54>>6, cw[5]=r54>>12, cw[4]=r9 -> a3=(cw6,cw7), a1=(cw4,cw5)
    lines.append("    [B------:R-:W-:-:S01] SHF.R.U32.HI R37, RZ, 0x6, R54 ;  // cw[6]")
    lines.append("    [B------:R-:W-:-:S01] SHF.R.U32.HI R38, RZ, 0xc, R54 ;  // cw[5]")
    lines.append("    [B------:R-:W-:-:S04] SGXT.U32 R36, R54, 0x10 ;  // cw[7]")
    lines.append("    [B------:R-:W-:-:S01] SGXT.U32 R37, R37, 0x10 ;  // cw[6]")
    lines.append("    [B------:R-:W-:-:S01] SGXT.U32 R38, R38, 0x10 ;  // cw[5]")
    lines.append("    [B------:R-:W-:-:S04] SGXT.U32 R39, R9, 0x10 ;   // cw[4]")
    lines.append("    [B------:R-:W-:-:S02] IMAD R36, R36, -0x7c232ed3, RZ ;")
    lines.append("    [B------:R-:W-:-:S02] IMAD R37, R37, -0x7c232ed3, RZ ;")
    lines.append("    [B------:R-:W-:-:S02] IMAD R38, R38, -0x7c232ed3, RZ ;")
    lines.append("    [B------:R-:W-:-:S04] IMAD R39, R39, -0x7c232ed3, RZ ;")
    lines.append("    [B------:R-:W-:-:S02] IDP.4A.U8.U8 R36, R36, R6, R7 ;  // s(cw[7])")
    lines.append("    [B------:R-:W-:-:S02] IDP.4A.U8.U8 R37, R37, R6, R7 ;  // s(cw[6])")
    lines.append("    [B------:R-:W-:-:S02] IDP.4A.U8.U8 R38, R38, R6, R7 ;  // s(cw[5])")
    lines.append("    [B------:R-:W-:-:S06] IDP.4A.U8.U8 R39, R39, R6, R7 ;  // s(cw[4])")
    lines.append(f"    [B------:R-:W-:-:S02] PRMT R{a3}, R37, 0x5410, R36 ;  // (lo=cw[6], hi=cw[7])")
    lines.append(f"    [B------:R-:W-:-:S04] PRMT R{a1}, R39, 0x5410, R38 ;  // (lo=cw[4], hi=cw[5])")
    lines.append(f"    [B------:R-:W-:-:S02] HFMA2 R{a3}, R{a3}, R5, R44 ;   // a3")
    lines.append(f"    [B------:R-:W-:-:S02] HFMA2 R{a1}, R{a1}, R5, R44 ;   // a1")

    # 4. Half-tile B: cw[3]=r9>>6, cw[2]=r9>>12, cw[1]=r8, cw[0]=r8>>6 -> a2=(cw2,cw3), a0=(cw0,cw1)
    lines.append("    [B------:R-:W-:-:S01] SHF.R.U32.HI R36, RZ, 0x6, R9 ;   // cw[3]")
    lines.append("    [B------:R-:W-:-:S01] SHF.R.U32.HI R37, RZ, 0xc, R9 ;   // cw[2]")
    lines.append("    [B------:R-:W-:-:S04] SHF.R.U32.HI R39, RZ, 0x6, R8 ;   // cw[0]")
    lines.append("    [B------:R-:W-:-:S01] SGXT.U32 R36, R36, 0x10 ;  // cw[3]")
    lines.append("    [B------:R-:W-:-:S01] SGXT.U32 R37, R37, 0x10 ;  // cw[2]")
    lines.append("    [B------:R-:W-:-:S01] SGXT.U32 R38, R8, 0x10 ;   // cw[1]")
    lines.append("    [B------:R-:W-:-:S04] SGXT.U32 R39, R39, 0x10 ;  // cw[0]")
    lines.append("    [B------:R-:W-:-:S02] IMAD R36, R36, -0x7c232ed3, RZ ;")
    lines.append("    [B------:R-:W-:-:S02] IMAD R37, R37, -0x7c232ed3, RZ ;")
    lines.append("    [B------:R-:W-:-:S02] IMAD R38, R38, -0x7c232ed3, RZ ;")
    lines.append("    [B------:R-:W-:-:S04] IMAD R39, R39, -0x7c232ed3, RZ ;")
    lines.append("    [B------:R-:W-:-:S02] IDP.4A.U8.U8 R36, R36, R6, R7 ;  // s(cw[3])")
    lines.append("    [B------:R-:W-:-:S02] IDP.4A.U8.U8 R37, R37, R6, R7 ;  // s(cw[2])")
    lines.append("    [B------:R-:W-:-:S02] IDP.4A.U8.U8 R38, R38, R6, R7 ;  // s(cw[1])")
    lines.append("    [B------:R-:W-:-:S06] IDP.4A.U8.U8 R39, R39, R6, R7 ;  // s(cw[0])")
    lines.append(f"    [B------:R-:W-:-:S02] PRMT R{a2}, R37, 0x5410, R36 ;  // (lo=cw[2], hi=cw[3])")
    lines.append(f"    [B------:R-:W-:-:S04] PRMT R{a0}, R39, 0x5410, R38 ;  // (lo=cw[0], hi=cw[1])")
    lines.append(f"    [B------:R-:W-:-:S02] HFMA2 R{a2}, R{a2}, R5, R44 ;   // a2")
    lines.append(f"    [B------:R-:W-:-:S08] HFMA2 R{a0}, R{a0}, R5, R44 ;   // a0 (wait >=8 cy before HMMA)")

    # 5. Tensor core HMMA.16816.F32 with Y=1 (role-asymmetric yield!)
    lines.append(
        f"    [{b_wait_mask}:R-:W-:Y:S06] HMMA.16816.F32 R28, R{a0}, R{b_reg}, R28 ;  // c += W * bfrag (Y=1!)"
    )

    # Advance THIS tile's bfrag pointer strictly AFTER its own W1/W2 barrier was waited by HMMA above!
    if advance_bf_reg is not None:
        lines.append(
            f"    [B------:R-:W-:-:S06] IMAD.WIDE.U32 R{advance_bf_reg}, PT, R46, 0x1, R{advance_bf_reg} ;  // bfrag ptr += 1024 B (post-W!)"
        )
    # Reload the OTHER parity's bfrag (whose pointer was advanced >100 cy ago and whose reg was read >110 cy ago!)
    if b_reload_reg is not None:
        assert b_reload_ptr_reg is not None
        lines.append(
            f"    [B------:R-:W{b_reload_wbar}:-:S04] LDG.E.64 R{b_reload_reg}, desc[UR4][R{b_reload_ptr_reg}.64] ;  // next bfrag"
        )


def generate_sass(shape: K31Shape) -> str:
    """Generate complete SM120 SASS text for `shape`."""
    M, K, k_splits = shape.M, shape.K, shape.k_splits
    kt16 = shape.kt16
    per = shape.per
    n_pairs = shape.n_pairs
    assert n_pairs >= 2, f"{shape.name}: need n_pairs >= 2, got {n_pairs}"

    # Split n_pairs = 2 * loop_iters + tail_pairs where tail_pairs in {2, 3}.
    # Because we preload pair 0 (slot 0) and pair 1 (slot 1) before entering the loop,
    # each loop iteration consumes slot 0 (refills slot 0 with pair +2) and slot 1
    # (refills slot 1 with pair +3) — 0 out-of-bounds global reads!
    tail_pairs = 2 if (n_pairs % 2 == 0) else 3
    loop_iters = (n_pairs - tail_pairs) // 2

    lines: list[str] = [
        f"// {shape.kernel_name} — SM120 direct-SASS EXL3 K=6 MUL1 M<=8 dense GEMV ({shape.notes})",
        f"// Shape: M={M}, K={K}, Kt16={kt16}, k_splits={k_splits}, per={per} ({n_pairs} pairs = {loop_iters}x2 loop + {tail_pairs} tail)",
        f"// Grid: ({shape.grid_x}, {k_splits}) = {shape.total_ctas} CTAs, Block: 256 (8 warps), SMEM: 8192 B, regcount=64 (4 CTAs/SM)",
        f"// L2::evict_first (UR6:UR7=0x12f00000) on weight LDGSTS.E.BYPASS.128, Y=1 on HMMA only, alternating A-frags R20:23/R40:43",
        f".entry {shape.kernel_name}",
        "    .reg R0-R63",
        "    .regcount 64",
        "    .bar B0-B0",
        "    .param u64 d_tr",
        "    .param u64 d_bfrag",
        "    .param u64 d_out",
        "    .shared .align 16 smem[8192]",
        "",
        "    // ---- Prolog: descriptors, thread/CTA coords, bit-window constants ----",
        "    [B------:R-:W4:-:S01] LDCU.64 UR4, c[0x0][0x358] ;        // default global desc",
        "    [B------:R-:W-:-:S01] UMOV UR6, URZ ;                     // L2::evict_first lo",
        "    [B------:R-:W-:-:S06] UMOV UR7, 0x12f00000 ;              // L2::evict_first hi",
        "    [B------:R-:W5:-:S01] S2R R7, SR_TID.X ;                  // tid 0..255",
        "    [B------:R-:W0:-:S01] S2R R0, SR_CTAID.X ;                // bm = blockIdx.x",
        "    [B------:R-:W1:-:S01] S2R R3, SR_CTAID.Y ;                // split = blockIdx.y",
        "    [B------:R-:W2:-:S08] LDC.64 R12, c[0x0][0x380] ;         // d_tr",
        "    [B------:R-:W3:-:S04] LDC.64 R14, c[0x0][0x388] ;         // d_bfrag",
        "    [B-----5:R-:W-:-:S06] SHF.R.U32.HI R5, RZ, 0x5, R7 ;      // warp = tid >> 5",
        "    [B------:R-:W-:-:S06] LOP3.LUT R9, R7, 0x1f, RZ, 0xc0, !PT ;  // lane = tid & 31",
        "    [B0-----:R-:W-:-:S06] SHF.L.U32 R0, R0, 0x3, RZ ;         // bm * 8",
        "    [B------:R-:W-:-:S06] IADD3 R0, PT, PT, R0, R5, RZ ;      // nt = bm*8 + warp",
        f"    [B-1----:R-:W-:-:S06] IMAD R16, R3, 0x{per:x}, RZ ;          // t0 = split * {per}",
        f"    [B------:R-:W-:-:S06] IMAD R0, R0, 0x{kt16:x}, R16 ;         // nt * {kt16} + t0",
        "    [B------:R-:W-:-:S06] IMAD R0, R0, 0xc0, RZ ;             // tile_bytes = (nt*Kt16+t0)*192",
        "    // Per-lane LDGSTS.E.BYPASS.128 offset (24 active + 8 dup = 384 B = 2 K-tiles)",
        "    [B------:R-:W-:-:S08] ISETP.LT.AND P4, PT, R9, 0x18, PT ; // P4: lane < 24 (>=13 cy to @P4)",
        "    [B------:R-:W-:-:S06] MOV R17, R9 ;",
        "    [B------:R-:W-:-:S06] @!P4 IADD3 R17, PT, PT, R17, -0x8, RZ ; // lane>=24: lane-8",
        "    [B------:R-:W-:-:S06] SHF.L.U32 R17, R17, 0x4, RZ ;       // ld_lane * 16 B",
        "    [B------:R-:W-:-:S06] IADD3 R0, PT, PT, R0, R17, RZ ;     // total d_tr byte off",
        "    [B--2---:R-:W-:-:S06] IMAD.WIDE.U32 R12, PT, R0, 0x1, R12 ;   // R12:R13 = &trellis",
        "    // bfrag global ptr: (t0 * 512 + lane * 16) B",
        "    [B------:R-:W-:-:S06] SHF.L.U32 R16, R16, 0x9, RZ ;       // t0 * 512",
        "    [B------:R-:W-:-:S06] SHF.L.U32 R17, R9, 0x4, RZ ;        // lane * 16",
        "    [B------:R-:W-:-:S06] IADD3 R16, PT, PT, R16, R17, RZ ;",
        "    [B---3--:R-:W-:-:S06] IMAD.WIDE.U32 R14, PT, R16, 0x1, R14 ;  // R14:R15 = &bfrag",
        "    // Per-lane K=6 3-word bit-window indices (i0, i1, i2) & shifts (R4, R19, R55)",
        "    [B------:R-:W-:-:S06] IMAD R10, R9, 0x30, RZ ;            // 48 * lane",
        "    [B------:R-:W-:-:S06] IADD3 R10, PT, PT, R10, 0x5f6, RZ ; // b0 = 48*lane + 1526",
        "    [B------:R-:W-:-:S06] SHF.R.U32.HI R11, RZ, 0x5, R10 ;    // i0_raw = b0 >> 5",
        "    [B------:R-:W-:-:S06] ISETP.GE.AND P3, PT, R11, 0x30, PT ;",
        "    [B------:R-:W-:-:S06] IMAD R4, R10, -0x1, RZ ;",
        "    [B------:R-:W-:-:S06] LOP3.LUT R4, R4, 0x1f, RZ, 0xc0, !PT ;  // (-b0)&31",
        "    [B------:R-:W-:-:S06] IADD3 R4, PT, PT, R4, 0xa, RZ ;     // R4 = s_hi",
        "    [B------:R-:W-:-:S06] IADD3 R19, PT, PT, R4, -0x12, RZ ;  // R19 = s_mid",
        "    [B------:R-:W-:-:S06] IADD3 R55, PT, PT, R4, -0x4, RZ ;   // R55 = s_lo",
        "    [B------:R-:W-:-:S06] IADD3 R2, PT, PT, R11, -0x2f, RZ ;  // i1 = i0_raw - 47",
        "    [B------:R-:W-:-:S06] IADD3 R52, PT, PT, R11, -0x2e, RZ ; // i2 = i0_raw - 46",
        "    [B------:R-:W-:-:S06] @P3 IADD3 R11, PT, PT, R11, -0x30, RZ ; // i0 mod 48",
        "    // SMEM per-warp addresses: warp * 1024 B (2 slots x 512 B)",
        "    [B------:R-:W-:-:S06] SHF.L.U32 R0, R5, 0xa, RZ ;         // warp * 1024",
        "    [B------:R-:W-:-:S06] SHF.L.U32 R1, R11, 0x2, RZ ;",
        "    [B------:R-:W-:-:S06] IADD3 R1, PT, PT, R1, R0, RZ ;      // R1 = &smem[w0]",
        "    [B------:R-:W-:-:S06] SHF.L.U32 R11, R2, 0x2, RZ ;",
        "    [B------:R-:W-:-:S06] IADD3 R11, PT, PT, R11, R0, RZ ;    // R11 = &smem[w1]",
        "    [B------:R-:W-:-:S06] SHF.L.U32 R52, R52, 0x2, RZ ;",
        "    [B------:R-:W-:-:S06] IADD3 R52, PT, PT, R52, R0, RZ ;    // R52 = &smem[w2]",
        "    [B------:R-:W-:-:S06] SHF.L.U32 R10, R9, 0x4, RZ ;",
        "    [B------:R-:W-:-:S06] IADD3 R10, PT, PT, R10, R0, RZ ;    // R10 = LDGSTS dst",
        "    // Dual weight & bfrag pointers (eliminates ALL late-address WAR hazards on LDGSTS & LDG!)",
        "    [B------:R-:W-:-:S04] MOV R45, 0x180 ;                    // +1 pair (384 B) init offset",
        "    [B------:R-:W-:-:S04] MOV R46, 0x200 ;                    // +1 bfrag tile (512 B) init offset",
        "    [B------:R-:W-:-:S06] IMAD.WIDE.U32 R48, PT, R45, 0x1, R12 ;  // R48:R49 = &trellis[pair 1]",
        "    [B------:R-:W-:-:S06] IMAD.WIDE.U32 R50, PT, R46, 0x1, R14 ;  // R50:R51 = &bfrag[t0+1]",
        "    // Step constants & MUL1 decode constants",
        "    [B------:R-:W-:-:S02] MOV R45, 0x300 ;                    // 768 B / 2-pair slot stride",
        "    [B------:R-:W-:-:S02] MOV R46, 0x400 ;                    // 1024 B / 2-tile bfrag stride",
        "    [B------:R-:W-:-:S02] MOV R6, 0x01010101 ;                // IDP ones",
        "    [B------:R-:W-:-:S02] MOV R7, 0x6400 ;                    // IDP bias",
        "    [B------:R-:W-:-:S02] MOV R5, 0x1eee1eee ;                // k_inv half2",
        "    [B------:R-:W-:-:S02] MOV R44, 0xc931c931 ;               // k_bias half2",
        "    // Zero FP32 HMMA accumulators R28:R31 (drain LDCU.64 UR4 W4 on waitable MOV, never on LDGSTS!)",
        "    [B------:R-:W-:-:S01] MOV R28, RZ ;",
        "    [B------:R-:W-:-:S01] MOV R29, RZ ;",
        "    [B------:R-:W-:-:S01] MOV R30, RZ ;",
        "    [B----4-:R-:W-:-:S02] MOV R31, RZ ;",
        "",
        "    // ---- Pipeline Prime: preload weight pairs 0 & 1 (LDGDEPBAR SB0 + R3) + bfrag pair 0 (W1/W2) ----",
        "    [B------:R3:W-:-:S02] LDGSTS.E.BYPASS.128 [R10], desc[UR6][R12.64] ;        // pair 0 -> slot 0 (R3)",
        "    [B------:R-:W0:-:S02] LDGDEPBAR ;                                            // commit group 0 (SB0=1)",
        "    [B------:R-:W1:-:S04] LDG.E.64 R24, desc[UR4][R14.64] ;                      // bfrag tile 0 (W1)",
        "    [B------:R-:W2:-:S04] LDG.E.64 R26, desc[UR4][R50.64] ;                      // bfrag tile 1 (W2)",
        "    [B------:R3:W-:-:S02] LDGSTS.E.BYPASS.128 [R10+0x200], desc[UR6][R48.64] ;  // pair 1 -> slot 1 (R3)",
        "    [B------:R-:W0:-:S02] LDGDEPBAR ;                                            // commit group 1 (SB0=2)",
    ]

    if loop_iters > 0:
        lines.extend([
            f"    [B------:R-:W-:-:S06] MOV R32, 0x{loop_iters:x} ;  // {loop_iters} x 2-pair loop iters",
            "main_loop:",
        ])
        _emit_decode_and_hmma(
            lines,
            smem_off=0x000,
            a_base=20,
            b_reg=24,
            b_wait_mask="B-1----",
            depbar_le=1,
            advance_tr_reg=12,
            advance_bf_reg=14,
            tag="loop_s0_t0",
        )
        _emit_decode_and_hmma(
            lines,
            smem_off=0x0C0,
            a_base=40,
            b_reg=26,
            b_wait_mask="B--2---",
            ldgsts_slot_off=0x000,
            ldgsts_ptr_reg=12,
            advance_bf_reg=50,
            b_reload_reg=24,
            b_reload_ptr_reg=14,
            b_reload_wbar="1",
            tag="loop_s0_t1",
        )
        _emit_decode_and_hmma(
            lines,
            smem_off=0x200,
            a_base=20,
            b_reg=24,
            b_wait_mask="B-1----",
            depbar_le=1,
            advance_tr_reg=48,
            advance_bf_reg=14,
            b_reload_reg=26,
            b_reload_ptr_reg=50,
            b_reload_wbar="2",
            tag="loop_s1_t0",
        )
        _emit_decode_and_hmma(
            lines,
            smem_off=0x2C0,
            a_base=40,
            b_reg=26,
            b_wait_mask="B--2---",
            ldgsts_slot_off=0x200,
            ldgsts_ptr_reg=48,
            advance_bf_reg=50,
            b_reload_reg=24,
            b_reload_ptr_reg=14,
            b_reload_wbar="1",
            tag="loop_s1_t1",
        )
        # Loop decrement + predicate (>=32 cy after s1_t1 HMMA & >=20 cy after IMAD.WIDE R50!)
        lines.extend([
            "    [B------:R-:W-:-:S06] IADD3 R32, PT, PT, R32, -0x1, RZ ;",
            "    [B------:R-:W-:-:S10] ISETP.NE.AND P0, PT, R32, RZ, PT ;",
            "    [B------:R-:W2:-:S04] LDG.E.64 R26, desc[UR4][R50.64] ;  // bfrag next s0_t1 (W2)",
            "    [B------:R-:W-:-:S05] @P0 BRA main_loop ;",
        ])

    # ---- Tail Drain (2 pairs if even n_pairs, 3 pairs if odd n_pairs) ----
    if tail_pairs == 3:
        _emit_decode_and_hmma(
            lines,
            smem_off=0x000,
            a_base=20,
            b_reg=24,
            b_wait_mask="B-1----",
            depbar_le=1,
            advance_tr_reg=12,
            advance_bf_reg=14,
            tag="tail3_s0_t0",
        )
        _emit_decode_and_hmma(
            lines,
            smem_off=0x0C0,
            a_base=40,
            b_reg=26,
            b_wait_mask="B--2---",
            ldgsts_slot_off=0x000,
            ldgsts_ptr_reg=12,
            advance_bf_reg=50,
            b_reload_reg=24,
            b_reload_ptr_reg=14,
            b_reload_wbar="1",
            tag="tail3_s0_t1",
        )
        _emit_decode_and_hmma(
            lines,
            smem_off=0x200,
            a_base=20,
            b_reg=24,
            b_wait_mask="B-1----",
            depbar_le=1,
            advance_bf_reg=14,
            b_reload_reg=26,
            b_reload_ptr_reg=50,
            b_reload_wbar="2",
            tag="tail3_s1_t0",
        )
        _emit_decode_and_hmma(
            lines,
            smem_off=0x2C0,
            a_base=40,
            b_reg=26,
            b_wait_mask="B--2---",
            advance_bf_reg=50,
            b_reload_reg=24,
            b_reload_ptr_reg=14,
            b_reload_wbar="1",
            tag="tail3_s1_t1",
        )
        # Wait >=16 cy after tail3_s1_t1 HMMA & IMAD.WIDE R50 before reloading R26:27
        lines.append("    [B------:R-:W-:-:S06] NOP ;")
        lines.append("    [B------:R-:W-:-:S06] NOP ;")
        lines.append("    [B------:R-:W2:-:S04] LDG.E.64 R26, desc[UR4][R50.64] ;  // final bfrag (W2)")
        _emit_decode_and_hmma(
            lines,
            smem_off=0x000,
            a_base=20,
            b_reg=24,
            b_wait_mask="B-1----",
            depbar_le=0,
            tag="tail3_last_t0",
        )
        _emit_decode_and_hmma(
            lines,
            smem_off=0x0C0,
            a_base=40,
            b_reg=26,
            b_wait_mask="B--2---",
            tag="tail3_last_t1",
        )
    else:
        # tail_pairs == 2: consume preloaded slot 0 & slot 1 with ZERO extra global weight loads
        _emit_decode_and_hmma(
            lines,
            smem_off=0x000,
            a_base=20,
            b_reg=24,
            b_wait_mask="B-1----",
            depbar_le=1,
            advance_bf_reg=14,
            tag="tail2_s0_t0",
        )
        _emit_decode_and_hmma(
            lines,
            smem_off=0x0C0,
            a_base=40,
            b_reg=26,
            b_wait_mask="B--2---",
            advance_bf_reg=50,
            b_reload_reg=24,
            b_reload_ptr_reg=14,
            b_reload_wbar="1",
            tag="tail2_s0_t1",
        )
        _emit_decode_and_hmma(
            lines,
            smem_off=0x200,
            a_base=20,
            b_reg=24,
            b_wait_mask="B-1----",
            depbar_le=0,
            b_reload_reg=26,
            b_reload_ptr_reg=50,
            b_reload_wbar="2",
            tag="tail2_s1_t0",
        )
        _emit_decode_and_hmma(
            lines,
            smem_off=0x2C0,
            a_base=40,
            b_reg=26,
            b_wait_mask="B--2---",
            tag="tail2_s1_t1",
        )

    # ---- Epilogue: store FP32 partials[split, tok, row] (T_stride = 8, M = shape.M) ----
    row_stride_bytes = M * 4
    split_stride_bytes = 8 * M * 4
    lines.extend([
        "",
        "    // ---- Epilogue: drain R3 & store FP32 R28:R31 -> partials[split, tok0..tok1, row0..row1] ----",
        "    [B---3--:R-:W5:-:S01] S2R R0, SR_TID.X ;",
        "    [B------:R-:W0:-:S01] S2R R1, SR_CTAID.X ;",
        "    [B------:R-:W1:-:S01] S2R R2, SR_CTAID.Y ;",
        "    [B------:R-:W2:-:S01] LDC.64 R16, c[0x0][0x390] ;         // d_out",
        "    [B-----5:R-:W-:-:S06] SHF.R.U32.HI R3, RZ, 0x5, R0 ;      // warp",
        "    [B------:R-:W-:-:S06] LOP3.LUT R4, R0, 0x1f, RZ, 0xc0, !PT ;  // lane",
        "    [B------:R-:W-:-:S06] SHF.R.U32.HI R5, RZ, 0x2, R4 ;      // gid = lane >> 2",
        "    [B------:R-:W-:-:S06] LOP3.LUT R6, R4, 0x3, RZ, 0xc0, !PT ;   // tig = lane & 3",
        "    [B0-----:R-:W-:-:S06] SHF.L.U32 R1, R1, 0x3, RZ ;         // bm * 8",
        "    [B------:R-:W-:-:S06] IADD3 R1, PT, PT, R1, R3, RZ ;      // nt = bm*8 + warp",
        "    [B------:R-:W-:-:S06] SHF.L.U32 R1, R1, 0x4, RZ ;         // nt * 16",
        "    [B------:R-:W-:-:S06] IADD3 R1, PT, PT, R1, R5, RZ ;      // row0 = nt*16 + gid",
        "    [B------:R-:W-:-:S06] SHF.L.U32 R1, R1, 0x2, RZ ;         // row0 * 4 B",
        "    [B------:R-:W-:-:S06] SHF.L.U32 R6, R6, 0x1, RZ ;         // tok0 = 2 * tig",
        f"    [B-1----:R-:W-:-:S06] IMAD R2, R2, 0x{split_stride_bytes:x}, R1 ;  // split*8*M*4 + row0*4",
        f"    [B------:R-:W-:-:S06] IMAD R2, R6, 0x{row_stride_bytes:x}, R2 ;    // + tok0*M*4",
        f"    [B------:R-:W-:-:S02] MOV R7, 0x{row_stride_bytes:x} ;              // tok_stride = M*4 B",
        "    [B--2---:R-:W-:-:S06] IMAD.WIDE.U32 R16, PT, R2, 0x1, R16 ;   // R16:17 = &out[split,tok0,row0]",
        "    [B------:R-:W-:-:S06] IMAD.WIDE.U32 R18, PT, R7, 0x1, R16 ;   // R18:19 = &out[split,tok1,row0]",
        "    // Wait >=12 cycles past final HMMA before reading R28:R31 (already >100 cycles above!)",
        "    [B------:R-:W-:-:S04] STG.E desc[UR4][R16.64], R28 ;          // [tok0, row0]",
        "    [B------:R-:W-:-:S04] STG.E desc[UR4][R16.64+0x20], R30 ;     // [tok0, row1]",
        "    [B------:R-:W-:-:S04] STG.E desc[UR4][R18.64], R29 ;          // [tok1, row0]",
        "    [B------:R-:W-:-:S06] STG.E desc[UR4][R18.64+0x20], R31 ;     // [tok1, row1]",
        "    [B------:R-:W-:-:S05] EXIT ;",
        "",
    ])
    return "\n".join(lines)


def count_sass_metrics(sass_text: str) -> dict[str, int | float]:
    insns = [
        ln.strip()
        for ln in sass_text.splitlines()
        if ln.lstrip().startswith("[B")
    ]
    n_total = len(insns)
    n_hmma = sum(1 for ln in insns if "HMMA." in ln)
    n_hmma_y1 = sum(1 for ln in insns if "HMMA." in ln and ":Y:" in ln)
    n_non_hmma_y1 = sum(1 for ln in insns if "HMMA." not in ln and ":Y:" in ln)
    n_ldgsts_ef = sum(1 for ln in insns if "LDGSTS.E.BYPASS.128" in ln and "desc[UR6]" in ln)
    # Count instructions inside main_loop (or tail if no loop) per 16x16 tile (256 weights = 8/lane)
    loop_insns = 0
    in_loop = False
    loop_hmma = 0
    for ln in sass_text.splitlines():
        st = ln.strip()
        if st == "main_loop:":
            in_loop = True
            continue
        if in_loop:
            if st.startswith("[B"):
                loop_insns += 1
                if "HMMA." in st:
                    loop_hmma += 1
                if "BRA main_loop" in st:
                    break
    insns_per_tile = (loop_insns / loop_hmma) if loop_hmma > 0 else (n_total / max(1, n_hmma))
    return {
        "total_insns": n_total,
        "code_bytes": n_total * 16,
        "hmma_count": n_hmma,
        "hmma_y1": n_hmma_y1,
        "non_hmma_y1": n_non_hmma_y1,
        "ldgsts_l2ef": n_ldgsts_ef,
        "loop_insns": loop_insns,
        "loop_tiles": loop_hmma,
        "insns_per_tile": round(insns_per_tile, 2),
        "insns_per_weight_per_lane": round(insns_per_tile / 8.0, 2),
    }


def assemble_and_verify(shape: K31Shape, out_dir: Path) -> tuple[Path, dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    sass_path = out_dir / f"{shape.kernel_name}.sass"
    cubin_path = out_dir / f"{shape.kernel_name}.cubin"
    sass_text = generate_sass(shape)
    sass_path.write_text(sass_text, encoding="utf-8")

    env = os.environ.copy()
    env["CUBIT_VERIFY"] = "1"
    env["CUBIT_VERIFY_FLOW"] = "1"
    env["CUBIT_DEP_VERIFY"] = "1"

    cmd = [
        str(CUBIT_BIN),
        "asm",
        str(sass_path),
        "-o",
        str(cubin_path),
        "--kernel",
        shape.kernel_name,
        "--mercury-stub",
        str(MERC_STUB),
    ]
    res = subprocess.run(cmd, env=env, cwd=str(CUBIT_DIR), capture_output=True, text=True)
    combined = (res.stdout + "\n" + res.stderr).strip()
    if res.returncode != 0:
        raise RuntimeError(
            f"cubit asm FAILED for {shape.kernel_name} (rc={res.returncode}):\n{combined}"
        )

    # Assert strict 0/0/0/0 zero-hazard verification from CUBIT_VERIFY, FLOW, PATHS, TENSOR & DEP_VERIFY!
    for vl in combined.splitlines():
        if "CUBIT_VERIFY:" in vl:
            if "0 unprotected RAW, 0 broken WAR, 0 recycle-stale" not in vl:
                raise RuntimeError(f"CUBIT_VERIFY hazard in {shape.kernel_name}: {vl}")
        if "CUBIT_VERIFY_FLOW:" in vl and "unprotected RAW" in vl:
            if "0 unprotected RAW, 0 broken WAR, 0 recycle-stale" not in vl or "0 walk(s) end" not in vl:
                raise RuntimeError(f"CUBIT_VERIFY_FLOW hazard in {shape.kernel_name}: {vl}")
        if "STORE PATH:" in vl or ("CUBIT_VERIFY_PATHS:" in vl and "0 store -> overwriter" not in vl):
            raise RuntimeError(f"CUBIT_VERIFY_PATHS hazard in {shape.kernel_name}: {vl}")
        if "CUBIT_VERIFY_TENSOR:" in vl:
            if "0 source register(s)" not in vl or "0 branch(es)" not in vl:
                raise RuntimeError(f"CUBIT_VERIFY_TENSOR hazard in {shape.kernel_name}: {vl}")
        if "DEP_VERIFY " in vl:
            if (
                "0 below a table cell, 0 waits closer than the arming distance to their barrier's setter, "
                "0 below a resource spacing, 0 below a default"
            ) not in vl:
                raise RuntimeError(f"CUBIT_DEP_VERIFY violation in {shape.kernel_name}: {vl}")

    # Also verify roundtrip disassembly succeeds via cubit!
    rt = subprocess.run(
        [str(CUBIT_BIN), "roundtrip-strict", str(cubin_path)],
        cwd=str(CUBIT_DIR),
        capture_output=True,
        text=True,
    )
    if rt.returncode != 0:
        raise RuntimeError(
            f"cubit roundtrip-strict FAILED for {shape.kernel_name}:\n{rt.stdout}\n{rt.stderr}"
        )

    metrics = count_sass_metrics(sass_text)
    metrics["cubin_bytes"] = cubin_path.stat().st_size
    metrics["sha256"] = hashlib.sha256(cubin_path.read_bytes()).hexdigest()
    metrics["verify_output"] = combined
    return cubin_path, metrics


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args(argv)

    print(f"=== Building & CUBIT_VERIFY-ing {len(K31_TOP_SHAPES)} K3.1 EXL3 K=6 SM120 Cubins ===")
    sums: list[str] = []
    for sh in K31_TOP_SHAPES:
        cubin_path, m = assemble_and_verify(sh, args.out_dir)
        sums.append(f"{m['sha256']}  {cubin_path.name}")
        print(
            f"VERIFIED: {cubin_path.name:42s} {m['cubin_bytes']:6d} B | "
            f"insns={m['total_insns']:3d} ({m['insns_per_tile']:.2f}/tile = "
            f"{m['insns_per_weight_per_lane']:.2f}/wt) | "
            f"HMMA(Y=1)={m['hmma_y1']}/{m['hmma_count']} ALU(Y=1)={m['non_hmma_y1']} | "
            f"L2EF_LDGSTS={m['ldgsts_l2ef']} | sha256={m['sha256'][:12]}"
        )
        for ln in m["verify_output"].splitlines():
            if ln.strip():
                print(f"    {ln.strip()}")

    (args.out_dir / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    print(f"=== Wrote {len(sums)} CUBIT_VERIFY=1 SM120 cubins + SHA256SUMS to {args.out_dir} ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
