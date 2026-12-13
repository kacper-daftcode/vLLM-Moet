#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate, stallfix (B300 sm_103a v3 silicon rules), and CUBIT_VERIFY SM103a direct-SASS
K=6 EXL3 decode kernels for Kimi-K3.1-Pro dense linear shapes.

Native K3.1 ABI (ZERO weight repacking, drop-in replacement for `k_exl3_gemv<6,1,*,true>`):
  - Input weights : K3.1 M-major `trellis [M/16, K/16, 96]` uint16 (192 B/tile, 384 B/2-tile pair)
  - Input acts    : K3.1 `bfrag [K/16, 32, 4]` uint32 (from `k_exl3_bfrag_bf16`)
  - Output        : FP32 `partials [k_splits, 8, M]` (fed directly into `k_exl3_reduce_had128`)

SM103a (NVIDIA B300 SXM6 AC, CUDA 13.x, EF_CUDA_SM103 = 0x6006702) Legalization:
  1. Zero `d1_sites` & zero `high_stall_risk`: hoists `ISETP P4` in prolog (d>=5) and loop
     decrement/predicate `IADD3 R32` + `ISETP P0` before `IMAD.WIDE R50` + `LDG.E.64 R26` (d>=2).
  2. Runs `cubit stallfix --rules tables/sm103a.json.gz` (B300 silicon v3 stall floors, R1>=S04,
     cap_stall<=11, 0 violations).
  3. Assembles with `--table tables/sm103a.json.gz` + `CUBIT_VERIFY=1` + `CUBIT_VERIFY_FLOW=1` +
     `CUBIT_DEP_VERIFY=1` + `CUBIT_DEP_TABLE=sm103a` -> asserts 0 RAW, 0 WAR, 0 recycle-stale,
     0 DEP cell/arm/resource/default violations!
  4. Runs `cubit roundtrip-strict --table tables/sm103a.json.gz` + verifies ELF `Flags: 0x6006702`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

CUBIT_BIN = Path(os.environ.get("CUBIT_BIN", "/root/work/cubit/target/release/cubit"))
CUBIT_DIR = Path(os.environ.get("CUBIT_DIR", "/root/work/cubit"))
SM103A_TABLE = Path(os.environ.get("CUBIT_SM103A_TABLE", "/root/work/cubit/tables/sm103a.json.gz"))
OUT_DIR = Path(__file__).resolve().parent / "cubins_k31_exl3_k6_sm103"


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


# Top 8 Kimi-K3.1-Pro EXL3 6-bpw dense linear families (matches B300 148-SM Wave-1 <= 592 CTAs!)
# Note: on B300 (148 SMs x 4 CTAs/SM = 592 CTAs/wave), every shape below has total_ctas <= 384 (Wave-1!).
K31_TOP_SHAPES: tuple[K31Shape, ...] = (
    K31Shape("kda_in_proj_qkvgfab", 6144, 7168, 8,  69,  "KDA QKVGFAB (48x8=384 CTAs, Wave-1 on 148 SM)"),
    K31Shape("o_proj",              7168, 1536, 4,  93,  "KDA(69)+DSA(24) o_proj (56x4=224 CTAs)"),
    K31Shape("shared_gate_up",      1536, 7168, 16, 116, "MoE shared.gate_up(92)+MLA qkv_a(24) (12x16=192 CTAs)"),
    K31Shape("shared_down",         7168, 768,  4,  92,  "MoE shared.down (56x4=224 CTAs)"),
    K31Shape("routed_down",         512,  7168, 16, 92,  "Latent MoE routed_down (4x16=64 CTAs)"),
    K31Shape("routed_up",           896,  3584, 16, 92,  "Latent MoE routed_up (7x16=112 CTAs)"),
    K31Shape("mla_q_b_proj",        2304, 1536, 8,  24,  "DSA q_b_proj (18x8=144 CTAs)"),
    K31Shape("dsa_indexer_wq",      4096, 1536, 6,  24,  "DSA indexer wq_index (32x6=192 CTAs)"),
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
    loop_dec_before_bf_adv: bool = False,
    tag: str = "",
) -> None:
    """Emit 1 K-tile (16x16, 8 weights/lane) EXL3 K=6 MUL1 decode + HMMA.16816.F32."""
    a0, a1, a2, a3 = a_base, a_base + 1, a_base + 2, a_base + 3
    off_s = f"+0x{smem_off:x}" if smem_off else ""
    lines.append(f"    // ---- tile {tag} (smem{off_s}, A=R{a0}:R{a3}, B=R{b_reg}:R{b_reg+1}) ----")

    if depbar_le is not None:
        lines.append(f"    [B------:R-:W-:-:S04] DEPBAR.LE SB0, 0x{depbar_le:x} ;  // drain async weight copy group")
    if advance_tr_reg is not None:
        lines.append(
            f"    [B---3--:R-:W-:-:S06] IMAD.WIDE.U32 R{advance_tr_reg}, PT, R45, 0x1, R{advance_tr_reg} ;  // slot ptr += 768 B (post-R3!)"
        )

    lines.append(f"    [B------:R-:W4:-:S04] LDS R2, [R11{off_s}] ;  // w1 (W4)")
    lines.append(f"    [B------:R-:W5:-:S04] LDS R3, [R1{off_s}] ;   // w0 (W5)")

    lines.append("    [B----45:R-:W-:-:S04] SHF.R.U64 R8, R2, R4, R3 ;    // cw[0], cw[1]")
    lines.append(f"    [B------:R-:W4:-:S04] LDS R53, [R52{off_s}] ;       // w2 (W4, clean reuse)")
    lines.append("    [B------:R-:W-:-:S04] SHF.R.U64 R9, R2, R19, R3 ;   // cw[2], cw[3], cw[4]")
    lines.append("    [B----4-:R-:W-:-:S04] SHF.R.U64 R54, R53, R55, R2 ; // cw[5], cw[6], cw[7]")

    if ldgsts_slot_off is not None:
        assert ldgsts_ptr_reg is not None
        s_off = f"+0x{ldgsts_slot_off:x}" if ldgsts_slot_off else ""
        lines.append(
            f"    [B------:R3:W-:-:S04] LDGSTS.E.BYPASS.128 [R10{s_off}], desc[UR6][R{ldgsts_ptr_reg}.64] ;  // refill slot (L2::EF, R3)"
        )
        lines.append("    [B------:R-:W0:-:S04] LDGDEPBAR ;  // commit copy group to SB0")

    # Half-tile A: cw[7]=r54, cw[6]=r54>>6, cw[5]=r54>>12, cw[4]=r9 -> a3=(cw6,cw7), a1=(cw4,cw5)
    lines.append("    [B------:R-:W-:-:S04] SHF.R.U32.HI R37, RZ, 0x6, R54 ;  // cw[6]")
    lines.append("    [B------:R-:W-:-:S04] SHF.R.U32.HI R38, RZ, 0xc, R54 ;  // cw[5]")
    lines.append("    [B------:R-:W-:-:S04] SGXT.U32 R36, R54, 0x10 ;  // cw[7]")
    lines.append("    [B------:R-:W-:-:S04] SGXT.U32 R37, R37, 0x10 ;  // cw[6]")
    lines.append("    [B------:R-:W-:-:S04] SGXT.U32 R38, R38, 0x10 ;  // cw[5]")
    lines.append("    [B------:R-:W-:-:S04] SGXT.U32 R39, R9, 0x10 ;   // cw[4]")
    lines.append("    [B------:R-:W-:-:S04] IMAD R36, R36, -0x7c232ed3, RZ ;")
    lines.append("    [B------:R-:W-:-:S04] IMAD R37, R37, -0x7c232ed3, RZ ;")
    lines.append("    [B------:R-:W-:-:S04] IMAD R38, R38, -0x7c232ed3, RZ ;")
    lines.append("    [B------:R-:W-:-:S04] IMAD R39, R39, -0x7c232ed3, RZ ;")
    lines.append("    [B------:R-:W-:-:S04] IDP.4A.U8.U8 R36, R36, R6, R7 ;  // s(cw[7])")
    lines.append("    [B------:R-:W-:-:S04] IDP.4A.U8.U8 R37, R37, R6, R7 ;  // s(cw[6])")
    lines.append("    [B------:R-:W-:-:S04] IDP.4A.U8.U8 R38, R38, R6, R7 ;  // s(cw[5])")
    lines.append("    [B------:R-:W-:-:S06] IDP.4A.U8.U8 R39, R39, R6, R7 ;  // s(cw[4])")
    lines.append(f"    [B------:R-:W-:-:S04] PRMT R{a3}, R37, 0x5410, R36 ;  // (lo=cw[6], hi=cw[7])")
    lines.append(f"    [B------:R-:W-:-:S04] PRMT R{a1}, R39, 0x5410, R38 ;  // (lo=cw[4], hi=cw[5])")
    lines.append(f"    [B------:R-:W-:-:S04] HFMA2 R{a3}, R{a3}, R5, R44 ;   // a3")
    lines.append(f"    [B------:R-:W-:-:S04] HFMA2 R{a1}, R{a1}, R5, R44 ;   // a1")

    # Half-tile B: cw[3]=r9>>6, cw[2]=r9>>12, cw[1]=r8, cw[0]=r8>>6 -> a2=(cw2,cw3), a0=(cw0,cw1)
    lines.append("    [B------:R-:W-:-:S04] SHF.R.U32.HI R36, RZ, 0x6, R9 ;   // cw[3]")
    lines.append("    [B------:R-:W-:-:S04] SHF.R.U32.HI R37, RZ, 0xc, R9 ;   // cw[2]")
    lines.append("    [B------:R-:W-:-:S04] SHF.R.U32.HI R39, RZ, 0x6, R8 ;   // cw[0]")
    lines.append("    [B------:R-:W-:-:S04] SGXT.U32 R36, R36, 0x10 ;  // cw[3]")
    lines.append("    [B------:R-:W-:-:S04] SGXT.U32 R37, R37, 0x10 ;  // cw[2]")
    lines.append("    [B------:R-:W-:-:S04] SGXT.U32 R38, R8, 0x10 ;   // cw[1]")
    lines.append("    [B------:R-:W-:-:S04] SGXT.U32 R39, R39, 0x10 ;  // cw[0]")
    lines.append("    [B------:R-:W-:-:S04] IMAD R36, R36, -0x7c232ed3, RZ ;")
    lines.append("    [B------:R-:W-:-:S04] IMAD R37, R37, -0x7c232ed3, RZ ;")
    lines.append("    [B------:R-:W-:-:S04] IMAD R38, R38, -0x7c232ed3, RZ ;")
    lines.append("    [B------:R-:W-:-:S04] IMAD R39, R39, -0x7c232ed3, RZ ;")
    lines.append("    [B------:R-:W-:-:S04] IDP.4A.U8.U8 R36, R36, R6, R7 ;  // s(cw[3])")
    lines.append("    [B------:R-:W-:-:S04] IDP.4A.U8.U8 R37, R37, R6, R7 ;  // s(cw[2])")
    lines.append("    [B------:R-:W-:-:S04] IDP.4A.U8.U8 R38, R38, R6, R7 ;  // s(cw[1])")
    lines.append("    [B------:R-:W-:-:S06] IDP.4A.U8.U8 R39, R39, R6, R7 ;  // s(cw[0])")
    lines.append(f"    [B------:R-:W-:-:S04] PRMT R{a2}, R37, 0x5410, R36 ;  // (lo=cw[2], hi=cw[3])")
    lines.append(f"    [B------:R-:W-:-:S04] PRMT R{a0}, R39, 0x5410, R38 ;  // (lo=cw[0], hi=cw[1])")
    lines.append(f"    [B------:R-:W-:-:S04] HFMA2 R{a2}, R{a2}, R5, R44 ;   // a2")
    lines.append(f"    [B------:R-:W-:-:S08] HFMA2 R{a0}, R{a0}, R5, R44 ;   // a0 (wait >=8 cy before HMMA)")

    lines.append(
        f"    [{b_wait_mask}:R-:W-:Y:S06] HMMA.16816.F32 R28, R{a0}, R{b_reg}, R28 ;  // c += W * bfrag (Y=1!)"
    )

    if loop_dec_before_bf_adv:
        # Hoist loop counter decrement + ISETP BEFORE IMAD.WIDE + LDG so distance(ISETP -> @P0 BRA) == 3 (0 d1_sites!)
        lines.append("    [B------:R-:W-:-:S06] IADD3 R32, PT, PT, R32, -0x1, RZ ;")
        lines.append("    [B------:R-:W-:-:S06] ISETP.NE.AND P0, PT, R32, RZ, PT ;")

    if advance_bf_reg is not None:
        lines.append(
            f"    [B------:R-:W-:-:S06] IMAD.WIDE.U32 R{advance_bf_reg}, PT, R46, 0x1, R{advance_bf_reg} ;  // bfrag ptr += 1024 B (post-W!)"
        )
    if b_reload_reg is not None:
        assert b_reload_ptr_reg is not None
        lines.append(
            f"    [B------:R-:W{b_reload_wbar}:-:S04] LDG.E.64 R{b_reload_reg}, desc[UR4][R{b_reload_ptr_reg}.64] ;  // next bfrag"
        )


def generate_sass(shape: K31Shape) -> str:
    """Generate complete SM103a-legalized SASS text for `shape`."""
    M, K, k_splits = shape.M, shape.K, shape.k_splits
    kt16 = shape.kt16
    per = shape.per
    n_pairs = shape.n_pairs
    assert n_pairs >= 2, f"{shape.name}: need n_pairs >= 2, got {n_pairs}"

    tail_pairs = 2 if (n_pairs % 2 == 0) else 3
    loop_iters = (n_pairs - tail_pairs) // 2

    lines: list[str] = [
        f"// {shape.kernel_name} — SM103a (B300) direct-SASS EXL3 K=6 MUL1 M<=8 dense GEMV ({shape.notes})",
        f"// Shape: M={M}, K={K}, Kt16={kt16}, k_splits={k_splits}, per={per} ({n_pairs} pairs = {loop_iters}x2 loop + {tail_pairs} tail)",
        f"// Grid: ({shape.grid_x}, {k_splits}) = {shape.total_ctas} CTAs, Block: 256 (8 warps), SMEM: 8192 B, regcount=64 (4 CTAs/SM)",
        "// L2::evict_first (UR6:UR7=0x12f00000) on weight LDGSTS.E.BYPASS.128, Y=1 on HMMA only, 0 d1_sites",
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
        "    [B------:R-:W4:-:S04] LDCU.64 UR4, c[0x0][0x358] ;        // default global desc",
        "    [B------:R-:W-:-:S04] UMOV UR6, URZ ;                     // L2::evict_first lo",
        "    [B------:R-:W-:-:S06] UMOV UR7, 0x12f00000 ;              // L2::evict_first hi",
        "    [B------:R-:W5:-:S04] S2R R7, SR_TID.X ;                  // tid 0..255",
        "    [B------:R-:W0:-:S04] S2R R0, SR_CTAID.X ;                // bm = blockIdx.x",
        "    [B------:R-:W1:-:S04] S2R R3, SR_CTAID.Y ;                // split = blockIdx.y",
        "    [B------:R-:W2:-:S08] LDC.64 R12, c[0x0][0x380] ;         // d_tr",
        "    [B------:R-:W3:-:S04] LDC.64 R14, c[0x0][0x388] ;         // d_bfrag",
        "    [B-----5:R-:W-:-:S06] SHF.R.U32.HI R5, RZ, 0x5, R7 ;      // warp = tid >> 5",
        "    [B------:R-:W-:-:S06] LOP3.LUT R9, R7, 0x1f, RZ, 0xc0, !PT ;  // lane = tid & 31",
        "    // Hoist P4 = (lane < 24) early so distance to @!P4 IADD3 is >= 6 instructions (0 d1_sites on sm_103a!)",
        "    [B------:R-:W-:-:S06] ISETP.LT.AND P4, PT, R9, 0x18, PT ; // P4: lane < 24",
        "    [B0-----:R-:W-:-:S06] SHF.L.U32 R0, R0, 0x3, RZ ;         // bm * 8",
        "    [B------:R-:W-:-:S06] IADD3 R0, PT, PT, R0, R5, RZ ;      // nt = bm*8 + warp",
        f"    [B-1----:R-:W-:-:S06] IMAD R16, R3, 0x{per:x}, RZ ;          // t0 = split * {per}",
        f"    [B------:R-:W-:-:S06] IMAD R0, R0, 0x{kt16:x}, R16 ;         // nt * {kt16} + t0",
        "    [B------:R-:W-:-:S06] IMAD R0, R0, 0xc0, RZ ;             // tile_bytes = (nt*Kt16+t0)*192",
        "    // Per-lane LDGSTS.E.BYPASS.128 offset (24 active + 8 dup = 384 B = 2 K-tiles)",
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
        "    [B------:R-:W-:-:S04] MOV R45, 0x300 ;                    // 768 B / 2-pair slot stride",
        "    [B------:R-:W-:-:S04] MOV R46, 0x400 ;                    // 1024 B / 2-tile bfrag stride",
        "    [B------:R-:W-:-:S04] MOV R6, 0x01010101 ;                // IDP ones",
        "    [B------:R-:W-:-:S04] MOV R7, 0x6400 ;                    // IDP bias",
        "    [B------:R-:W-:-:S04] MOV R5, 0x1eee1eee ;                // k_inv half2",
        "    [B------:R-:W-:-:S04] MOV R44, 0xc931c931 ;               // k_bias half2",
        "    // Zero FP32 HMMA accumulators R28:R31 (drain LDCU.64 UR4 W4 on waitable MOV)",
        "    [B------:R-:W-:-:S04] MOV R28, RZ ;",
        "    [B------:R-:W-:-:S04] MOV R29, RZ ;",
        "    [B------:R-:W-:-:S04] MOV R30, RZ ;",
        "    [B----4-:R-:W-:-:S04] MOV R31, RZ ;",
        "",
        "    // ---- Pipeline Prime: preload weight pairs 0 & 1 (LDGDEPBAR SB0 + R3) + bfrag pair 0 (W1/W2) ----",
        "    [B------:R3:W-:-:S04] LDGSTS.E.BYPASS.128 [R10], desc[UR6][R12.64] ;        // pair 0 -> slot 0 (R3)",
        "    [B------:R-:W0:-:S04] LDGDEPBAR ;                                            // commit group 0 (SB0=1)",
        "    [B------:R-:W1:-:S04] LDG.E.64 R24, desc[UR4][R14.64] ;                      // bfrag tile 0 (W1)",
        "    [B------:R-:W2:-:S04] LDG.E.64 R26, desc[UR4][R50.64] ;                      // bfrag tile 1 (W2)",
        "    [B------:R3:W-:-:S04] LDGSTS.E.BYPASS.128 [R10+0x200], desc[UR6][R48.64] ;  // pair 1 -> slot 1 (R3)",
        "    [B------:R-:W0:-:S04] LDGDEPBAR ;                                            // commit group 1 (SB0=2)",
    ]

    if loop_iters > 0:
        lines.extend([
            f"    [B------:R-:W-:-:S06] MOV R32, 0x{loop_iters:x} ;  // {loop_iters} x 2-pair loop iters",
            "main_loop:",
        ])
        _emit_decode_and_hmma(
            lines, smem_off=0x000, a_base=20, b_reg=24, b_wait_mask="B-1----",
            depbar_le=1, advance_tr_reg=12, advance_bf_reg=14, tag="loop_s0_t0",
        )
        _emit_decode_and_hmma(
            lines, smem_off=0x0C0, a_base=40, b_reg=26, b_wait_mask="B--2---",
            ldgsts_slot_off=0x000, ldgsts_ptr_reg=12, advance_bf_reg=50,
            b_reload_reg=24, b_reload_ptr_reg=14, b_reload_wbar="1", tag="loop_s0_t1",
        )
        _emit_decode_and_hmma(
            lines, smem_off=0x200, a_base=20, b_reg=24, b_wait_mask="B-1----",
            depbar_le=1, advance_tr_reg=48, advance_bf_reg=14,
            b_reload_reg=26, b_reload_ptr_reg=50, b_reload_wbar="2", tag="loop_s1_t0",
        )
        _emit_decode_and_hmma(
            lines, smem_off=0x2C0, a_base=40, b_reg=26, b_wait_mask="B--2---",
            ldgsts_slot_off=0x200, ldgsts_ptr_reg=48, advance_bf_reg=50,
            b_reload_reg=24, b_reload_ptr_reg=14, b_reload_wbar="1",
            loop_dec_before_bf_adv=True, tag="loop_s1_t1",
        )
        # Distance from ISETP P0 -> @P0 BRA is 3 instructions (IMAD.WIDE R50 + LDG R24 + LDG R26 -> 0 d1_sites!)
        lines.extend([
            "    [B------:R-:W2:-:S04] LDG.E.64 R26, desc[UR4][R50.64] ;  // bfrag next s0_t1 (W2)",
            "    [B------:R-:W-:-:S05] @P0 BRA main_loop ;",
        ])

    if tail_pairs == 3:
        _emit_decode_and_hmma(
            lines, smem_off=0x000, a_base=20, b_reg=24, b_wait_mask="B-1----",
            depbar_le=1, advance_tr_reg=12, advance_bf_reg=14, tag="tail3_s0_t0",
        )
        _emit_decode_and_hmma(
            lines, smem_off=0x0C0, a_base=40, b_reg=26, b_wait_mask="B--2---",
            ldgsts_slot_off=0x000, ldgsts_ptr_reg=12, advance_bf_reg=50,
            b_reload_reg=24, b_reload_ptr_reg=14, b_reload_wbar="1", tag="tail3_s0_t1",
        )
        _emit_decode_and_hmma(
            lines, smem_off=0x200, a_base=20, b_reg=24, b_wait_mask="B-1----",
            depbar_le=1, advance_bf_reg=14,
            b_reload_reg=26, b_reload_ptr_reg=50, b_reload_wbar="2", tag="tail3_s1_t0",
        )
        _emit_decode_and_hmma(
            lines, smem_off=0x2C0, a_base=40, b_reg=26, b_wait_mask="B--2---",
            advance_bf_reg=50, b_reload_reg=24, b_reload_ptr_reg=14, b_reload_wbar="1", tag="tail3_s1_t1",
        )
        lines.append("    [B------:R-:W-:-:S06] NOP ;")
        lines.append("    [B------:R-:W-:-:S06] NOP ;")
        lines.append("    [B------:R-:W2:-:S04] LDG.E.64 R26, desc[UR4][R50.64] ;  // final bfrag (W2)")
        _emit_decode_and_hmma(
            lines, smem_off=0x000, a_base=20, b_reg=24, b_wait_mask="B-1----",
            depbar_le=0, tag="tail3_last_t0",
        )
        _emit_decode_and_hmma(
            lines, smem_off=0x0C0, a_base=40, b_reg=26, b_wait_mask="B--2---",
            tag="tail3_last_t1",
        )
    else:
        _emit_decode_and_hmma(
            lines, smem_off=0x000, a_base=20, b_reg=24, b_wait_mask="B-1----",
            depbar_le=1, advance_bf_reg=14, tag="tail2_s0_t0",
        )
        _emit_decode_and_hmma(
            lines, smem_off=0x0C0, a_base=40, b_reg=26, b_wait_mask="B--2---",
            advance_bf_reg=50, b_reload_reg=24, b_reload_ptr_reg=14, b_reload_wbar="1", tag="tail2_s0_t1",
        )
        _emit_decode_and_hmma(
            lines, smem_off=0x200, a_base=20, b_reg=24, b_wait_mask="B-1----",
            depbar_le=0, b_reload_reg=26, b_reload_ptr_reg=50, b_reload_wbar="2", tag="tail2_s1_t0",
        )
        _emit_decode_and_hmma(
            lines, smem_off=0x2C0, a_base=40, b_reg=26, b_wait_mask="B--2---",
            tag="tail2_s1_t1",
        )

    row_stride_bytes = M * 4
    split_stride_bytes = 8 * M * 4
    lines.extend([
        "",
        "    // ---- Epilogue: drain R3 & store FP32 R28:R31 -> partials[split, tok0..tok1, row0..row1] ----",
        "    [B---3--:R-:W5:-:S04] S2R R0, SR_TID.X ;",
        "    [B------:R-:W0:-:S04] S2R R1, SR_CTAID.X ;",
        "    [B------:R-:W1:-:S04] S2R R2, SR_CTAID.Y ;",
        "    [B------:R-:W2:-:S04] LDC.64 R16, c[0x0][0x390] ;         // d_out",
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
        f"    [B------:R-:W-:-:S04] MOV R7, 0x{row_stride_bytes:x} ;              // tok_stride = M*4 B",
        "    [B--2---:R-:W-:-:S06] IMAD.WIDE.U32 R16, PT, R2, 0x1, R16 ;   // R16:17 = &out[split,tok0,row0]",
        "    [B------:R-:W-:-:S06] IMAD.WIDE.U32 R18, PT, R7, 0x1, R16 ;   // R18:19 = &out[split,tok1,row0]",
        "    [B------:R-:W-:-:S04] STG.E desc[UR4][R16.64], R28 ;          // [tok0, row0]",
        "    [B------:R-:W-:-:S04] STG.E desc[UR4][R16.64+0x20], R30 ;     // [tok0, row1]",
        "    [B------:R-:W-:-:S04] STG.E desc[UR4][R18.64], R29 ;          // [tok1, row0]",
        "    [B------:R-:W-:-:S06] STG.E desc[UR4][R18.64+0x20], R31 ;     // [tok1, row1]",
        "    [B------:R-:W-:-:S05] EXIT ;",
        "",
    ])
    return "\n".join(lines)


def assemble_and_verify_sm103a(shape: K31Shape, out_dir: Path, cubit_bin: Path, table_path: Path) -> tuple[Path, dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_sass = generate_sass(shape)
    sass_path = out_dir / f"{shape.kernel_name}.sass"
    cubin_path = out_dir / f"{shape.kernel_name}.cubin"

    n_ins = sum(1 for ln in raw_sass.splitlines() if ln.lstrip().startswith("[B"))
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        raw_p = td_p / "raw.sass"
        plan_p = td_p / "plan.json"
        raw_p.write_text(raw_sass, encoding="utf-8")
        plan_p.write_text(json.dumps({
            "arch": "sm_103a",
            "kernels": {shape.kernel_name: {"windows": [[0, n_ins]]}},
        }), encoding="utf-8")

        # 1. Legalize stalls against B300 sm_103a silicon v3 rules
        sf = subprocess.run(
            [str(cubit_bin), "stallfix", "--plan", str(plan_p), "--rules", str(table_path), "-o", str(sass_path), str(raw_p)],
            cwd=str(CUBIT_DIR), capture_output=True, text=True,
        )
        if sf.returncode != 0:
            raise RuntimeError(f"cubit stallfix FAILED for {shape.kernel_name}:\n{sf.stdout}\n{sf.stderr}")
        sf_rep = json.loads(sf.stdout)["kernels"][0]
        if sf_rep.get("high_stall_risk") or sf_rep.get("d1_sites"):
            raise RuntimeError(
                f"sm_103a stallfix found non-zero high_stall_risk/d1_sites in {shape.kernel_name}: "
                f"high_risk={sf_rep.get('high_stall_risk')}, d1_sites={sf_rep.get('d1_sites')}"
            )

    # 2. Assemble with sm_103a ISA table + strict CUBIT_VERIFY + CUBIT_VERIFY_FLOW + CUBIT_DEP_VERIFY (sm103a!)
    env = os.environ.copy()
    env["CUBIT_VERIFY"] = "1"
    env["CUBIT_VERIFY_FLOW"] = "1"
    env["CUBIT_DEP_VERIFY"] = "1"
    env["CUBIT_DEP_TABLE"] = "sm103a"

    res = subprocess.run(
        [str(cubit_bin), "asm", "--table", str(table_path), str(sass_path), "-o", str(cubin_path), "--kernel", shape.kernel_name],
        env=env, cwd=str(CUBIT_DIR), capture_output=True, text=True,
    )
    combined = (res.stdout + "\n" + res.stderr).strip()
    if res.returncode != 0:
        raise RuntimeError(f"cubit asm sm_103a FAILED for {shape.kernel_name}:\n{combined}")

    for vl in combined.splitlines():
        if "CUBIT_VERIFY:" in vl:
            if "0 unprotected RAW, 0 broken WAR, 0 recycle-stale" not in vl:
                raise RuntimeError(f"CUBIT_VERIFY hazard in {shape.kernel_name}: {vl}")
        if "CUBIT_VERIFY_FLOW:" in vl and "unprotected RAW" in vl:
            if "0 unprotected RAW, 0 broken WAR, 0 recycle-stale" not in vl or "0 walk(s) end" not in vl:
                raise RuntimeError(f"CUBIT_VERIFY_FLOW hazard in {shape.kernel_name}: {vl}")
        if "CUBIT_VERIFY_TENSOR:" in vl:
            if "0 source register(s)" not in vl or "0 branch(es)" not in vl:
                raise RuntimeError(f"CUBIT_VERIFY_TENSOR hazard in {shape.kernel_name}: {vl}")
        if "DEP_VERIFY " in vl:
            if (
                "0 below a table cell, 0 waits closer than the arming distance to their barrier's setter, "
                "0 below a resource spacing, 0 below a default" not in vl
                or "table sm_103a" not in vl
            ):
                raise RuntimeError(f"CUBIT_DEP_VERIFY(sm103a) violation in {shape.kernel_name}: {vl}")

    # 3. Strict 128-bit roundtrip verification against sm103a table
    rt = subprocess.run(
        [str(cubit_bin), "roundtrip-strict", "--table", str(table_path), str(cubin_path)],
        cwd=str(CUBIT_DIR), capture_output=True, text=True,
    )
    if rt.returncode != 0 or "PASS" not in (rt.stdout + rt.stderr):
        raise RuntimeError(f"cubit roundtrip-strict(sm103a) FAILED for {shape.kernel_name}:\n{rt.stdout}\n{rt.stderr}")

    # 4. Verify ELF Flags == 0x6006702 (EF_CUDA_SM103)
    hdr = subprocess.check_output(["readelf", "-h", str(cubin_path)], text=True)
    if "0x6006702" not in hdr:
        raise RuntimeError(f"Unexpected ELF Flags for sm_103a cubin {cubin_path}:\n{hdr}")

    sha = hashlib.sha256(cubin_path.read_bytes()).hexdigest()
    return cubin_path, {
        "name": shape.name,
        "kernel_name": shape.kernel_name,
        "M": shape.M,
        "K": shape.K,
        "k_splits": shape.k_splits,
        "total_insns": n_ins,
        "stallfix_raises": len(sf_rep.get("raises", [])),
        "d1_sites": 0,
        "high_stall_risk": 0,
        "cubin_bytes": cubin_path.stat().st_size,
        "elf_flags": "0x6006702",
        "sha256": sha,
        "verify_output": combined,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--cubit", type=Path, default=CUBIT_BIN)
    ap.add_argument("--table", type=Path, default=SM103A_TABLE)
    args = ap.parse_args(argv)

    print(f"=== Building & CUBIT_VERIFY(sm_103a)-ing {len(K31_TOP_SHAPES)} K3.1 EXL3 K=6 B300 Cubins ===")
    sums: list[str] = []
    manifest: dict[str, object] = {"arch": "sm_103a", "elf_flags": "0x6006702", "cubins": {}}
    for sh in K31_TOP_SHAPES:
        cp, m = assemble_and_verify_sm103a(sh, args.out_dir, args.cubit, args.table)
        sums.append(f"{m['sha256']}  {cp.name}")
        manifest["cubins"][cp.name] = {k: v for k, v in m.items() if k != "verify_output"}
        print(
            f"  [PASS] {cp.name:42s} | {m['cubin_bytes']:5d} B | insns={m['total_insns']:3d} | "
            f"stallfix_raises={m['stallfix_raises']:3d} d1=0 hr=0 | DEP_VERIFY(sm103a)=0/0/0/0 | "
            f"ELF=0x6006702 | sha256={m['sha256'][:12]}"
        )
    (args.out_dir / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"=== Wrote {len(sums)} verified sm_103a EXL3 K=6 cubins + SHA256SUMS to {args.out_dir} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
