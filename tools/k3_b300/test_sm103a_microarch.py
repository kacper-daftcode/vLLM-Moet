#!/usr/bin/env python3
"""CPU-only unit tests for tools/k3_b300/sm103a_microarch/ (SASS auditor & tcgen05 formats)."""
from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from sm103a_microarch import sass_audit_sm103a as sa  # noqa: E402
from sm103a_microarch import tcgen05_formats as tf  # noqa: E402


class TestSassAuditSm103a(unittest.TestCase):
    """Validates all 29 B300 silicon laws (RD1-RD7) on both cubit-frozen and cuobjdump SASS."""

    def test_clean_b300_kernel_zero_findings(self) -> None:
        clean_frozen = "\n".join([
            ".entry fa4_clean_b300",
            "L_loop: [B------:R-:W0:-:S02] LDTM.32x32b.x32.F32.MAX.STAT R4, tmem[UR4] ;",
            "    [B0-----:R-:W-:-:S02] FFMA2 R4, R4, R2, R3 ;",
            "    [B------:R-:W1:-:S01] MUFU.EX2 R4, R4 ;",
            "    [B------:R-:W2:-:S01] MUFU.EX2 R5, R5 ;",
            "    [B------:R-:W-:-:S02] FFMA2 R6, R6, R2, R3 ;",
            "    [B------:R-:W3:-:S01] MUFU.EX2 R6, R6 ;",
            "    [B------:R-:W4:-:S01] MUFU.EX2 R7, R7 ;",
            "    [B------:R-:W-:-:S02] CREDUX.MAX.F32 UR8, R4 ;",
            "    [B------:R-:W-:Y:S05] @P0 BRA L_loop ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        rep = sa.audit_sass_text(clean_frozen, source="clean_frozen.sass")
        self.assertEqual(len(rep.kernels), 1)
        kr = rep.kernels[0]
        self.assertEqual(kr.ldtm_32x32b, 1)
        self.assertEqual(kr.ldtm_max_stat, 1)
        self.assertEqual(kr.ldtm_16x256b, 0)
        self.assertEqual(kr.credux_max_f32, 1)
        self.assertEqual(kr.mufu_ex2_f32, 4)
        self.assertEqual(kr.mufu_ex2_bf16_f16, 0)
        self.assertEqual(kr.mufu_ex2_b2b_s6, 0)
        self.assertEqual(kr.ffma2_imad_hfma2_d1_total, 0)
        self.assertEqual(rep.total_findings, 0)

    def test_catches_all_five_laws_frozen_sass(self) -> None:
        bad_lines = [
            ".entry bad_b300_all5",
            "L_hot: [B------:R-:W0:-:S04] LDTM.16dp256bit.x8 R4, tmem[UR4] ;",
            "    [B------:R-:W0:-:S04] STTM.16dp256bit.x8 tmem[UR4], R4 ;",
            "    [B------:R-:W-:-:S02] FFMA2 R8, R8, R2, R3 ;",
            "    [B------:R-:W-:-:S02] IMAD.U32 R10, R10, R11, R12 ;",
            "    [B------:R-:W-:-:S02] FMUL2 R14, R14, R2 ;",
            "    [B------:R-:W-:-:S02] HFMA2 R16, R16, R17, R18 ;",
            "    [B------:R-:W1:-:S08] MUFU.EX2 R8, R8 ;",
            "    [B------:R-:W2:-:S08] MUFU.EX2 R9, R9 ;",
            "    [B------:R-:W3:-:S04] MUFU.EX2.BF16x2 R10, R10 ;",
            "    [B------:R-:W-:-:S02] SHFL.BFLY PT, R20, R8, 0x10, 0x1f ;",
            "    [B------:R-:W-:-:S02] FMNMX R8, R8, R20, !PT ;",
            "    [B------:R-:W-:Y:S05] @P0 BRA L_hot ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ]
        rep = sa.audit_sass_text("\n".join(bad_lines), source="bad.sass")
        kr = rep.kernels[0]
        laws = {f.law_id for f in kr.findings}
        self.assertIn("LDTM_16X256B_CLIFF", laws)
        self.assertIn("STTM_16X256B_CLIFF", laws)
        self.assertIn("FFMA2_IMAD_HFMA2_HAZARD", laws)
        self.assertIn("MUFU_EX2_B2B_STALL", laws)
        self.assertIn("MUFU_EX2_BF16X2_TRAP", laws)
        self.assertIn("SCALAR_FP32_OR_SHFL_MAX", laws)
        self.assertEqual(kr.ldtm_16x256b, 1)
        self.assertEqual(kr.sttm_16x256b, 1)
        self.assertEqual(kr.mufu_ex2_bf16_f16, 1)
        self.assertEqual(kr.mufu_ex2_b2b_s6, 2)
        self.assertEqual(kr.shfl_bfly_fmnmx, 1)
        self.assertGreaterEqual(kr.ffma2_imad_hfma2_d1_arith, 2)

    def test_ffma2_no_reuse_rf_wall_positive_and_negative(self) -> None:
        # Positive: 12 hot-loop FFMA2 ops with 3 distinct vector register sources & 0% .reuse
        pos_lines = [".entry ffma2_rf_wall_pos", "L_0: [B------:R-:W-:-:S02] FFMA2 R4, R4, R2, R6 ;"]
        for i in range(11):
            r = 8 + (i % 4) * 2
            pos_lines.append(f"    [B------:R-:W-:-:S02] FFMA2 R{r}, R{r}, R2, R6 ;")
        pos_lines += [
            "    [B------:R-:W-:Y:S05] @P0 BRA L_0 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ]
        rep_pos = sa.audit_sass_text("\n".join(pos_lines), source="ffma2_pos.sass")
        kr_pos = rep_pos.kernels[0]
        rf_findings = [f for f in kr_pos.findings if f.law_id == "FFMA2_NO_REUSE_RF_WALL"]
        self.assertEqual(len(rf_findings), 1)  # Aggregated single summary warning, no spam
        self.assertEqual(rf_findings[0].severity, "warn")
        self.assertEqual(kr_pos.ffma2_3vec_no_reuse_loop, 12)
        self.assertEqual(kr_pos.ffma2_3vec_with_reuse_loop, 0)
        self.assertIn("3.00 cy/FFMA2", rf_findings[0].message)
        self.assertIn("2.125 cy/FFMA2", rf_findings[0].message)
        self.assertIn("FFMA2_R_R_UR_R", rf_findings[0].message)
        self.assertIn("2.00 cy/FFMA2", rf_findings[0].message)

        # Positive 2: .reuse with Y (yield=0) nullifies .reuse 100% on sm_103a -> still triggers
        pos_yield0 = "\n".join([
            ".entry ffma2_rf_wall_yield0_nullifies_reuse",
            "L_0: [B------:R-:W-:Y:S02] FFMA2 R4, R4, R2.reuse, R6 ;",
            "    [B------:R-:W-:Y:S02] FFMA2 R8, R8, R2.reuse, R6 ;",
            "    [B------:R-:W-:Y:S02] FFMA2 R10, R10, R2.reuse, R6 ;",
            "    [B------:R-:W-:Y:S02] FFMA2 R12, R12, R2.reuse, R6 ;",
            "    [B------:R-:W-:Y:S05] @P0 BRA L_0 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_y0 = sa.audit_sass_text(pos_yield0).kernels[0]
        self.assertEqual(kr_y0.ffma2_3vec_with_reuse_loop, 0)
        self.assertEqual(kr_y0.ffma2_3vec_no_reuse_loop, 4)
        self.assertTrue(any(f.law_id == "FFMA2_NO_REUSE_RF_WALL" for f in kr_y0.findings))

        # Negative 1: .reuse present with NO-YIELD (yield=1) -> no RF wall finding
        neg_reuse = "\n".join([
            ".entry ffma2_rf_wall_reuse_ok",
            "L_0: [B------:R-:W-:-:S02] FFMA2 R4, R4, R2.reuse, R6 ;",
            "    [B------:R-:W-:-:S02] FFMA2 R8, R8, R2.reuse, R6 ;",
            "    [B------:R-:W-:-:S02] FFMA2 R10, R10, R2, R6 ;",
            "    [B------:R-:W-:-:S02] FFMA2 R12, R12, R2, R6 ;",
            "    [B------:R-:W-:Y:S05] @P0 BRA L_0 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_reuse = sa.audit_sass_text(neg_reuse).kernels[0]
        self.assertEqual(kr_reuse.ffma2_3vec_with_reuse_loop, 2)
        self.assertFalse(any(f.law_id == "FFMA2_NO_REUSE_RF_WALL" for f in kr_reuse.findings))

        # Negative 2: UR / RZ / constant bank / duplicate register sources do not count as 3 distinct vec regs
        neg_nonvec = "\n".join([
            ".entry ffma2_rf_wall_nonvec_ok",
            "L_0: [B------:R-:W-:-:S02] FFMA2 R4, R4, R2, UR4 ;",
            "    [B------:R-:W-:-:S02] FFMA2 R6, R6, R2, RZ ;",
            "    [B------:R-:W-:-:S02] FFMA2 R8, R8, R2, c[0x0][0x160] ;",
            "    [B------:R-:W-:-:S02] FFMA2 R10, R2, R2, R12 ;",
            "    [B------:R-:W-:-:S02] FFMA2 R14, R14, R2, 0x3f800000 ;",
            "    [B------:R-:W-:Y:S05] @P0 BRA L_0 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_nonvec = sa.audit_sass_text(neg_nonvec).kernels[0]
        self.assertEqual(kr_nonvec.ffma2_3vec_no_reuse_loop, 0)
        self.assertFalse(any(f.law_id == "FFMA2_NO_REUSE_RF_WALL" for f in kr_nonvec.findings))

        # Negative 3: fewer than 4 ops in loop (3 ops) -> no warning
        neg_few = "\n".join([
            ".entry ffma2_rf_wall_few_ok",
            "L_0: [B------:R-:W-:-:S02] FFMA2 R4, R4, R2, R6 ;",
            "    [B------:R-:W-:-:S02] FFMA2 R8, R8, R2, R6 ;",
            "    [B------:R-:W-:-:S02] FFMA2 R10, R10, R2, R6 ;",
            "    [B------:R-:W-:Y:S05] @P0 BRA L_0 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_few = sa.audit_sass_text(neg_few).kernels[0]
        self.assertEqual(kr_few.ffma2_3vec_no_reuse_loop, 3)
        self.assertFalse(any(f.law_id == "FFMA2_NO_REUSE_RF_WALL" for f in kr_few.findings))

    def test_sttm_16x256b_cliff_positive_and_negative(self) -> None:
        pos = "\n".join([
            ".entry sttm_cliff_pos",
            "    [B------:R-:W0:-:S04] STTM.16dp256bit.x8 tmem[UR4], R4 ;",
            "    [B------:R-:W0:-:S04] STTM.16x256b.x16 tmem[UR8], R8 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_pos = sa.audit_sass_text(pos).kernels[0]
        sttm_findings = [f for f in kr_pos.findings if f.law_id == "STTM_16X256B_CLIFF"]
        self.assertEqual(kr_pos.sttm_16x256b, 2)
        self.assertEqual(len(sttm_findings), 2)
        self.assertEqual(sttm_findings[0].severity, "error")
        self.assertIn("3.24x", sttm_findings[0].message)
        self.assertIn("247.4", sttm_findings[0].message)
        self.assertIn("800.4", sttm_findings[0].message)

        # Also check LDTM.16dp256bit reports the equal-16KB 2.78x cliff (218.6 vs 607.9 B/cy/SM)
        ldtm_pos = "\n".join([
            ".entry ldtm_cliff_pos",
            "    [B------:R-:W0:-:S04] LDTM.16dp256bit.x8 R4, tmem[UR4] ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_ldtm = sa.audit_sass_text(ldtm_pos).kernels[0]
        ldtm_findings = [f for f in kr_ldtm.findings if f.law_id == "LDTM_16X256B_CLIFF"]
        self.assertEqual(len(ldtm_findings), 1)
        self.assertIn("2.78x", ldtm_findings[0].message)
        self.assertIn("218.6", ldtm_findings[0].message)
        self.assertIn("607.9", ldtm_findings[0].message)

        neg = "\n".join([
            ".entry sttm_32x32b_clean",
            "    [B------:R-:W0:-:S02] STTM.32x32b.x32 tmem[UR4], R4 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_neg = sa.audit_sass_text(neg).kernels[0]
        self.assertEqual(kr_neg.sttm_16x256b, 0)
        self.assertEqual(kr_neg.sttm_32x32b, 1)
        self.assertEqual(len(kr_neg.findings), 0)

    def test_utccp_mma_contention_positive_and_negative(self) -> None:
        # Positive: UTCCP interleaved inside hot loop with UTCQMMA / UTCOMMA
        pos = "\n".join([
            ".entry utccp_interleaved_pos",
            "L_k: [B------:R-:W0:-:S02] UTCCP.128x256b tmem[UR4], smem[UR6] ;",
            "    [B------:R-:W1:-:S02] UTCQMMA tmem[UR8], UR10, UR12, UR14 ;",
            "    [B------:R-:W2:-:S02] UTCOMMA tmem[UR8], UR10, UR12, UR14 ;",
            "    [B------:R-:W-:Y:S05] @P0 BRA L_k ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_pos = sa.audit_sass_text(pos).kernels[0]
        utccp_findings = [f for f in kr_pos.findings if f.law_id == "UTCCP_MMA_CONTENTION"]
        self.assertEqual(len(utccp_findings), 1)
        self.assertEqual(utccp_findings[0].severity, "warn")
        self.assertEqual(kr_pos.utccp_in_mma_loop, 1)
        self.assertEqual(kr_pos.tcgen05_mma_loop, 2)
        self.assertIn("53.7-63.7", utccp_findings[0].message)
        self.assertIn("+37.2%", utccp_findings[0].message)

        # Negative 1: UTCCP batched in prologue outside the MMA loop
        neg_prologue = "\n".join([
            ".entry utccp_batched_prologue_ok",
            "    [B------:R-:W0:-:S02] UTCCP.128x256b tmem[UR4], smem[UR6] ;",
            "L_k: [B------:R-:W1:-:S02] UTCHMMA tmem[UR8], UR10, UR12, UR14 ;",
            "    [B------:R-:W-:Y:S05] @P0 BRA L_k ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_pro = sa.audit_sass_text(neg_prologue).kernels[0]
        self.assertEqual(kr_pro.utccp_in_mma_loop, 0)
        self.assertFalse(any(f.law_id == "UTCCP_MMA_CONTENTION" for f in kr_pro.findings))

        # Negative 2: UTCCP batched in an outer loop, separate from the inner MMA loop
        neg_outer = "\n".join([
            ".entry utccp_outer_batched_ok",
            "L_outer: [B------:R-:W0:-:S02] UTCCP.128x256b tmem[UR4], smem[UR6] ;",
            "L_inner: [B------:R-:W1:-:S02] UTCQMMA tmem[UR8], UR10, UR12, UR14 ;",
            "    [B------:R-:W-:Y:S05] @P0 BRA L_inner ;",
            "    [B------:R-:W-:Y:S05] @P1 BRA L_outer ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_outer = sa.audit_sass_text(neg_outer).kernels[0]
        self.assertEqual(kr_outer.utccp_in_mma_loop, 0)
        self.assertFalse(any(f.law_id == "UTCCP_MMA_CONTENTION" for f in kr_outer.findings))

        # Negative 3: LDS + STTM.32x32b inside MMA loop (no UTCCP)
        neg_sttm = "\n".join([
            ".entry sttm_feed_mma_ok",
            "L_k: [B------:R-:W0:-:S02] LDS.128 R4, [R2] ;",
            "    [B------:R-:W1:-:S02] STTM.32x32b.x32 tmem[UR4], R4 ;",
            "    [B------:R-:W2:-:S02] UTCQMMA tmem[UR8], UR10, UR12, UR14 ;",
            "    [B------:R-:W-:Y:S05] @P0 BRA L_k ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_sttm = sa.audit_sass_text(neg_sttm).kernels[0]
        self.assertEqual(kr_sttm.utccp_in_mma_loop, 0)
        self.assertEqual(len(kr_sttm.findings), 0)

    def test_ldg128_hbm3e_bw_gap_positive_and_negative(self) -> None:
        # Positive: streaming loop with >= 4 LDG.E.128 and 0 LDG.E.256 / UTMALDG
        pos = "\n".join([
            ".entry ldg128_streaming_pos",
            "L_s: [B------:R-:W0:-:S02] LDG.E.128 R4, [R2.64] ;",
            "    [B------:R-:W1:-:S02] LDG.E.128.EF R8, [R2.64+0x10] ;",
            "    [B------:R-:W2:-:S02] LDG.E.LTC128B.128 R12, [R2.64+0x20] ;",
            "    [B------:R-:W3:-:S02] LDG.E.128 R16, [R2.64+0x30] ;",
            "    [B------:R-:W-:Y:S05] @P0 BRA L_s ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_pos = sa.audit_sass_text(pos).kernels[0]
        ldg_findings = [f for f in kr_pos.findings if f.law_id == "LDG128_HBM3E_BW_GAP"]
        self.assertEqual(len(ldg_findings), 1)
        self.assertEqual(ldg_findings[0].severity, "info")
        self.assertEqual(kr_pos.ldg_128_loop, 4)
        self.assertEqual(kr_pos.ldg_256_loop, 0)
        self.assertEqual(kr_pos.utmaldg_loop, 0)
        self.assertIn("7,338", ldg_findings[0].message)
        self.assertIn("6,215", ldg_findings[0].message)
        self.assertIn("+18.1%", ldg_findings[0].message)

        # Negative 1: LDG.E.256 present (including LTC128B modifier not misclassified as 128-bit!)
        neg_256 = "\n".join([
            ".entry ldg256_streaming_ok",
            "L_s: [B------:R-:W0:-:S02] LDG.E.LTC128B.256 R4, [R2.64] ;",
            "    [B------:R-:W1:-:S02] LDG.E.128 R12, [R2.64+0x20] ;",
            "    [B------:R-:W2:-:S02] LDG.E.128 R16, [R2.64+0x30] ;",
            "    [B------:R-:W3:-:S02] LDG.E.128 R20, [R2.64+0x40] ;",
            "    [B------:R-:W4:-:S02] LDG.E.128 R24, [R2.64+0x50] ;",
            "    [B------:R-:W-:Y:S05] @P0 BRA L_s ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_256 = sa.audit_sass_text(neg_256).kernels[0]
        self.assertEqual(kr_256.ldg_256_loop, 1)
        self.assertEqual(kr_256.ldg_128_loop, 4)
        self.assertFalse(any(f.law_id == "LDG128_HBM3E_BW_GAP" for f in kr_256.findings))

        # Negative 2: UTMALDG present -> TMA kernel, no advisory
        neg_tma = "\n".join([
            ".entry utmaldg_streaming_ok",
            "L_s: [B------:R-:W0:-:S02] UTMALDG.2D [UR4], [UR6] ;",
            "    [B------:R-:W1:-:S02] LDG.E.128 R12, [R2.64+0x20] ;",
            "    [B------:R-:W2:-:S02] LDG.E.128 R16, [R2.64+0x30] ;",
            "    [B------:R-:W3:-:S02] LDG.E.128 R20, [R2.64+0x40] ;",
            "    [B------:R-:W4:-:S02] LDG.E.128 R24, [R2.64+0x50] ;",
            "    [B------:R-:W-:Y:S05] @P0 BRA L_s ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_tma = sa.audit_sass_text(neg_tma).kernels[0]
        self.assertEqual(kr_tma.utmaldg_loop, 1)
        self.assertFalse(any(f.law_id == "LDG128_HBM3E_BW_GAP" for f in kr_tma.findings))

        # Negative 3: fewer than 4 LDG.E.128 ops in loop -> no advisory
        neg_few = "\n".join([
            ".entry ldg128_few_ok",
            "L_s: [B------:R-:W0:-:S02] LDG.E.128 R4, [R2.64] ;",
            "    [B------:R-:W1:-:S02] LDG.E.128 R8, [R2.64+0x10] ;",
            "    [B------:R-:W2:-:S02] LDG.E.128 R12, [R2.64+0x20] ;",
            "    [B------:R-:W-:Y:S05] @P0 BRA L_s ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_few = sa.audit_sass_text(neg_few).kernels[0]
        self.assertEqual(kr_few.ldg_128_loop, 3)
        self.assertFalse(any(f.law_id == "LDG128_HBM3E_BW_GAP" for f in kr_few.findings))

    def test_catches_scalar_fp32_loop_without_ffma2(self) -> None:
        lines = [".entry k3_scalar_loop", "L_0: [B------:R-:W1:-:S04] MUFU.EX2 R4, R4 ;"]
        for i in range(36):
            lines.append(f"    [B------:R-:W-:-:S02] FFMA R{(i % 8) + 4}, R4, R2, R3 ;")
        lines.append("    [B------:R-:W-:Y:S05] @P0 BRA L_0 ;")
        lines.append("    [B------:R-:W-:-:S05] EXIT ;")
        lines.append(".endentry")
        rep = sa.audit_sass_text("\n".join(lines), source="scalar.sass")
        kr = rep.kernels[0]
        self.assertEqual(kr.scalar_fp32_loop, 36)
        self.assertEqual(kr.packed_fp32_loop, 0)
        self.assertTrue(any(f.law_id == "SCALAR_FP32_OR_SHFL_MAX" for f in kr.findings))

    def test_cuobjdump_multiline_parser_and_ctrl_word_decoding(self) -> None:
        # Upper word with stall=8 (0x8 << 41), bit109=1 (no-yield), sched_mark=0;
        # and stall=2, bit109=0 (Y=0 yield), sched_mark=EXEMPT (0b101 << 58) / START (0b001 << 58).
        hi_s08_noy = (8 << 41) | (1 << 45)
        hi_s02_y = (2 << 41)
        hi_s06_y_exempt = (6 << 41) | (sa.SCHED_MARK_EXEMPT << 58)
        hi_s04_y_start = (4 << 41) | (sa.SCHED_MARK_START << 58)
        self.assertEqual(sa.decode_blackwell_ctrl_word(hi_s08_noy), (8, False, 0))
        self.assertEqual(sa.decode_blackwell_ctrl_word(hi_s02_y), (2, True, 0))
        self.assertEqual(
            sa.decode_blackwell_ctrl_word(hi_s06_y_exempt), (6, True, sa.SCHED_MARK_EXEMPT)
        )
        self.assertEqual(
            sa.decode_blackwell_ctrl_word(hi_s04_y_start), (4, True, sa.SCHED_MARK_START)
        )

        cuobj = "\n".join([
            "Fatbin elf code:",
            "arch = sm_103a",
            "        Function : _Z10test_cuobjv",
            f"        /*0000*/ MUFU.EX2 R4, R4 ; /* 0x0000000400047308 */",
            f"                                   /* 0x{hi_s08_noy:016x} */",
            f"        /*0010*/ MUFU.EX2 R5, R5 ; /* 0x0000000500057308 */",
            f"                                   /* 0x{hi_s08_noy:016x} */",
            f"        /*0020*/ LDTM.16dp256bit.x8 R8, tmem[UR4] ; /* 0x00000004000879ee */",
            f"                                                     /* 0x{hi_s02_y:016x} */",
            f"        /*0030*/ EXIT ; /* 0x000000000000794d */",
            f"                        /* 0x{hi_s02_y:016x} */",
        ])
        rep = sa.audit_sass_text(cuobj, source="cuobj.txt")
        self.assertEqual(len(rep.kernels), 1)
        kr = rep.kernels[0]
        self.assertEqual(kr.source_format, "cuobjdump")
        self.assertEqual(kr.mufu_ex2_b2b_s6, 1)
        self.assertEqual(kr.ldtm_16x256b, 1)
        self.assertGreaterEqual(kr.error_count, 1)
        self.assertGreaterEqual(kr.warning_count, 1)
        d = rep.to_dict()
        self.assertEqual(d["total_errors"], kr.error_count)

    def test_rlvr_k96_divergence_advisory_and_strict_modes(self) -> None:
        # Positive 1: explicit .K96 modifier on UTCOMMA
        k96_mod = "\n".join([
            ".entry utcomma_k96_mod",
            "    [B------:R-:W0:-:S02] UTCOMMA.MXF4.K96 tmem[UR4], UR6, UR8, UR10 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_adv = sa.audit_sass_text(k96_mod, rlvr_deterministic=False).kernels[0]
        f_adv = [f for f in kr_adv.findings if f.law_id == "RLVR_K96_DIVERGENCE"]
        self.assertEqual(len(f_adv), 1)
        self.assertEqual(f_adv[0].severity, "info")
        self.assertEqual(kr_adv.utcomma_k96, 1)

        kr_strict = sa.audit_sass_text(k96_mod, rlvr_deterministic=True).kernels[0]
        f_strict = [f for f in kr_strict.findings if f.law_id == "RLVR_K96_DIVERGENCE"]
        self.assertEqual(len(f_strict), 1)
        self.assertEqual(f_strict[0].severity, "error")
        self.assertIn("19.92%", f_strict[0].message)

        # Positive 2: UMOV UR17, 0x88c00480 (bit 31 k_size=1) feeding UTCOMMA idesc[UR17]
        k96_umov = "\n".join([
            ".entry utcomma_k96_umov",
            "    [B------:R-:W-:-:S01] UMOV UR17, 0x88c00480 ;",
            "    [B------:R-:W0:-:S02] UTCOMMA gdesc[UR8], gdesc[UR10], tmem[UR12], idesc[UR17] ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_u = sa.audit_sass_text(k96_umov, rlvr_deterministic=True).kernels[0]
        self.assertEqual(kr_u.utcomma_k96, 1)
        self.assertEqual(kr_u.error_count, 1)

        # Negative: k_size=0 (0x08c00480) -> 0 findings
        k64_clean = "\n".join([
            ".entry utcomma_k64_clean",
            "    [B------:R-:W-:-:S01] UMOV UR17, 0x08c00480 ;",
            "    [B------:R-:W0:-:S02] UTCOMMA gdesc[UR8], gdesc[UR10], tmem[UR12], idesc[UR17] ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_k64 = sa.audit_sass_text(k64_clean, rlvr_deterministic=True).kernels[0]
        self.assertEqual(kr_k64.utcomma_k96, 0)
        self.assertEqual(len(kr_k64.findings), 0)

    def test_acollector_commit_flush_and_missing_advisory(self) -> None:
        # Positive 1: UTCBAR / UTCCOMMIT between .A_KEEP and .A_REUSE -> error
        pos_flush = "\n".join([
            ".entry acoll_commit_flush_pos",
            "    [B------:R-:W0:-:S02] UTCHMMA gdesc[UR8].A_KEEP, gdesc[UR16], tmem[UR10], idesc[UR17] ;",
            "    [B------:R-:W1:-:S02] UTCBAR [UR4], URZ ;",
            "    [B------:R-:W2:-:S02] UTCHMMA gdesc[UR8].A_REUSE, gdesc[UR16], tmem[UR12], idesc[UR17] ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_f = sa.audit_sass_text(pos_flush).kernels[0]
        f_flush = [f for f in kr_f.findings if f.law_id == "ACOLLECTOR_COMMIT_FLUSH" and f.severity == "error"]
        self.assertEqual(len(f_flush), 1)
        self.assertEqual(kr_f.acollector_commit_flush, 1)

        # Negative 1: clean .A_KEEP -> .A_REUSE.A_KEEP -> .A_REUSE -> UTCBAR -> 0 findings
        neg_clean = "\n".join([
            ".entry acoll_clean_seq",
            "L_k: [B------:R-:W0:-:S02] UTCHMMA gdesc[UR8].A_KEEP, gdesc[UR16], tmem[UR10], idesc[UR17] ;",
            "    [B------:R-:W0:-:S02] UTCHMMA gdesc[UR8].A_REUSE.A_KEEP, gdesc[UR18], tmem[UR11], idesc[UR17] ;",
            "    [B------:R-:W0:-:S02] UTCHMMA gdesc[UR8].A_REUSE, gdesc[UR20], tmem[UR12], idesc[UR17] ;",
            "    [B------:R-:W1:-:S02] UTCBAR [UR4], URZ ;",
            "    [B------:R-:W-:Y:S05] @P0 BRA L_k ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_ok = sa.audit_sass_text(neg_clean).kernels[0]
        self.assertEqual(kr_ok.acollector_commit_flush, 0)
        self.assertEqual(kr_ok.acollector_keep, 2)
        self.assertEqual(kr_ok.acollector_reuse, 2)
        self.assertEqual(len(kr_ok.findings), 0)

        # Positive 2: multi-MMA loop (>=4 MMAs) with 0 .A_KEEP/.A_REUSE -> info advisory
        pos_miss = "\n".join([
            ".entry acoll_missing_loop",
            "L_k: [B------:R-:W0:-:S02] UTCQMMA gdesc[UR8], gdesc[UR16], tmem[UR10], idesc[UR17] ;",
            "    [B------:R-:W0:-:S02] UTCQMMA gdesc[UR8], gdesc[UR18], tmem[UR11], idesc[UR17] ;",
            "    [B------:R-:W0:-:S02] UTCQMMA gdesc[UR8], gdesc[UR20], tmem[UR12], idesc[UR17] ;",
            "    [B------:R-:W0:-:S02] UTCQMMA gdesc[UR8], gdesc[UR22], tmem[UR13], idesc[UR17] ;",
            "    [B------:R-:W-:Y:S05] @P0 BRA L_k ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_m = sa.audit_sass_text(pos_miss).kernels[0]
        f_miss = [f for f in kr_m.findings if f.law_id == "ACOLLECTOR_COMMIT_FLUSH" and f.severity == "info"]
        self.assertEqual(len(f_miss), 1)

    def test_two_cta_lds128_contention_positive_and_negative(self) -> None:
        pos = "\n".join([
            ".entry two_cta_lds128_pos",
            "L_k: [B------:R-:W0:-:S02] UTCHMMA.2CTA tmem[UR8], UR10, UR12, UR14 ;",
            "    [B------:R-:W1:-:S02] LDS.128 R4, [R2] ;",
            "    [B------:R-:W-:Y:S05] @P0 BRA L_k ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_p = sa.audit_sass_text(pos).kernels[0]
        f_2c = [f for f in kr_p.findings if f.law_id == "TWO_CTA_LDS128_CONTENTION"]
        self.assertEqual(len(f_2c), 1)
        self.assertEqual(f_2c[0].severity, "warn")
        self.assertIn("2.13x", f_2c[0].message)
        self.assertEqual(kr_p.lds128_in_2cta_loop, 1)

        # Negative: STS.128 + LDTM inside 2CTA loop WITH multicast UTCBAR commit (no LDS.128) -> clean
        neg = "\n".join([
            ".entry two_cta_sts_ldtm_ok",
            "L_k: [B------:R-:W0:-:S02] UTCHMMA.2CTA tmem[UR8], UR10, UR12, UR14 ;",
            "    [B------:R-:W-:-:S02] UTCBAR.2CTA [UR4], URZ ;",
            "    [B------:R-:W1:-:S02] STS.128 [R2], R4 ;",
            "    [B------:R-:W2:-:S02] LDTM.32x32b.x32 R8, tmem[UR4] ;",
            "    [B------:R-:W-:Y:S05] @P0 BRA L_k ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_n = sa.audit_sass_text(neg).kernels[0]
        self.assertEqual(kr_n.lds128_in_2cta_loop, 0)
        self.assertEqual(len(kr_n.findings), 0)

    def test_setmaxnreg_spill_merge_trap_and_ldl_stl_l1_cliff(self) -> None:
        # Positive 1: USETMAXREG with 20 LDL/STL spills -> SETMAXNREG_SPILL_MERGE_TRAP error
        bad_morph = [".entry morph_cfg_merge_trap", "    [B------:R-:W-:-:S02] USETMAXREG.TRY_ALLOC.CTAPOOL 0xd0 ;"]
        bad_morph.append("L_t: [B------:R-:W0:-:S02] LDL R4, [R1+0x10] ;")
        for j in range(10):
            bad_morph.append(f"    [B------:R-:W0:-:S02] LDL R4, [R1+0x{(j+2)*16:x}] ;")
            bad_morph.append(f"    [B------:R-:W1:-:S02] STL [R1+0x{(j+2)*16:x}], R4 ;")
        bad_morph += [
            "    [B------:R-:W-:Y:S05] @P0 BRA L_t ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ]
        kr_bad = sa.audit_sass_text("\n".join(bad_morph)).kernels[0]
        laws_bad = {f.law_id for f in kr_bad.findings}
        self.assertIn("SETMAXNREG_SPILL_MERGE_TRAP", laws_bad)
        self.assertIn("LDL_STL_L1_SPILL_CLIFF", laws_bad)
        self.assertEqual(kr_bad.usetmaxnreg_ops, 1)
        self.assertEqual(kr_bad.ldl_total, 11)
        self.assertEqual(kr_bad.stl_total, 10)

        # Negative: clean disjoint-CFG USETMAXREG with 0 LDL/STL -> 0 findings!
        clean_morph = "\n".join([
            ".entry morph_disjoint_clean",
            "    [B------:R-:W-:-:S02] USETMAXREG.TRY_ALLOC.CTAPOOL 0xd0 ;",
            "    [B------:R-:W-:-:S02] USETMAXREG.DEALLOC.CTAPOOL 0x28 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_ok = sa.audit_sass_text(clean_morph).kernels[0]
        self.assertEqual(kr_ok.usetmaxnreg_ops, 2)
        self.assertEqual(kr_ok.ldl_total, 0)
        self.assertEqual(kr_ok.stl_total, 0)
        self.assertEqual(len(kr_ok.findings), 0)

    def test_pdl_ldg_constant_above_acqbulk_positive_and_negative(self) -> None:
        # Positive: LDG.E.U16.CONSTANT hoisted above ACQBULK -> error
        pos = "\n".join([
            ".entry pdl_hoisted_const_pos",
            "    [B------:R-:W0:-:S02] LDG.E.U16.CONSTANT R0, desc[UR8][R6.64] ;",
            "    [B------:R-:W1:-:S02] LDG.E.128.CONSTANT R4, desc[UR8][R6.64+0x200] ;",
            "    [B------:R-:W-:-:S04] ACQBULK ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_pos = sa.audit_sass_text(pos).kernels[0]
        f_pdl = [f for f in kr_pos.findings if f.law_id == "PDL_LDG_CONSTANT_ABOVE_ACQBULK"]
        self.assertEqual(len(f_pdl), 1)
        self.assertEqual(f_pdl[0].severity, "error")
        self.assertEqual(kr_pos.pdl_ldg_const_before_acqbulk, 2)

        # Negative: coherent LDG.E after ACQBULK -> 0 findings
        neg = "\n".join([
            ".entry pdl_coherent_after_acqbulk_ok",
            "    [B------:R-:W-:-:S04] ACQBULK ;",
            "    [B------:R-:W0:-:S02] LDG.E.128 R4, desc[UR8][R6.64] ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_neg = sa.audit_sass_text(neg).kernels[0]
        self.assertEqual(kr_neg.pdl_ldg_const_before_acqbulk, 0)
        self.assertEqual(len(kr_neg.findings), 0)

    def test_bar_defer_blocking_timer_slip_past_positive_and_negative(self) -> None:
        # Positive 1: BAR.SYNC.DEFER_BLOCKING -> immediate CS2UR / coupled FFMA -> CS2R
        pos = "\n".join([
            ".entry bar_defer_slip_pos",
            "    [B------:R-:W-:-:S01] BAR.SYNC.DEFER_BLOCKING 0x1, 0x40 ;",
            "    [B------:R-:W-:-:S02] FFMA R4, R4, R2, R3 ;",
            "    [B------:R-:W-:-:S01] CS2UR UR6, SR_CLOCKLO ;",
            "    [B------:R-:W-:-:S01] BAR.SYNC.DEFER_BLOCKING 0x0 ;",
            "    [B------:R-:W-:-:S01] CS2R R2, SR_GLOBALTIMERLO ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_pos = sa.audit_sass_text(pos).kernels[0]
        f_bar = [f for f in kr_pos.findings if f.law_id == "BAR_DEFER_BLOCKING_TIMER_SLIP_PAST"]
        self.assertEqual(len(f_bar), 2)
        self.assertEqual(f_bar[0].severity, "error")
        self.assertEqual(kr_pos.bar_defer_timer_slip_past, 2)

        # Positive 2 (RD11 P0 fix): BAR.SYNC.DEFER_BLOCKING [S01..S07] + MEMBAR.SC.CTA STILL BYPASSES 8,101c!
        for bad_s in (1, 6, 7):
            pos_lt8 = "\n".join([
                f".entry bar_defer_s{bad_s:02d}_membar_bad",
                f"    [B------:R-:W-:Y:S{bad_s:02d}] BAR.SYNC.DEFER_BLOCKING 0x0 ;",
                "    [B------:R-:W-:-:S02] MEMBAR.SC.CTA ;",
                "    [B------:R-:W-:-:S01] CS2R R2, SR_CLOCKLO ;",
                "    [B------:R-:W-:-:S05] EXIT ;",
                ".endentry",
            ])
            kr_lt8 = sa.audit_sass_text(pos_lt8).kernels[0]
            f_lt8 = [f for f in kr_lt8.findings if f.law_id == "BAR_DEFER_BLOCKING_STALL_LT8"]
            self.assertEqual(len(f_lt8), 1, f"expected STALL_LT8 error for S{bad_s:02d}")
            self.assertEqual(f_lt8[0].severity, "error")
            self.assertEqual(kr_lt8.bar_defer_stall_lt8, 1)

        # Negative: BAR.SYNC.DEFER_BLOCKING >= S08 + MEMBAR.SC.CTA -> clean!
        neg = "\n".join([
            ".entry bar_defer_fenced_ok",
            "    [B------:R-:W-:Y:S08] BAR.SYNC.DEFER_BLOCKING 0x0 ;",
            "    [B------:R-:W-:-:S02] MEMBAR.SC.CTA ;",
            "    [B------:R-:W-:-:S01] CS2R R2, SR_CLOCKLO ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_neg = sa.audit_sass_text(neg).kernels[0]
        self.assertEqual(kr_neg.bar_defer_timer_slip_past, 0)
        self.assertEqual(kr_neg.bar_defer_stall_lt8, 0)
        self.assertEqual(len(kr_neg.findings), 0)

    def test_b300_sts128_throttle_positive_and_negative(self) -> None:
        # Positive: back-to-back STS.128 and STSM.16.M88.4
        pos_sts = "\n".join([
            ".entry sts128_b2b_pos",
            "    [B------:R0:W-:-:S04] STS.128 [R10], R4 ;",
            "    [B------:R0:W-:-:S04] STS.128 [R10+0x10], R8 ;",
            "    [B------:R0:W-:-:S04] STSM.16.M88.4 [R12], R12 ;",
            "    [B------:R0:W-:-:S04] STSM.16.M88.4.MT88 [R12+0x10], R16 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_pos = sa.audit_sass_text(pos_sts).kernels[0]
        f_sts = [f for f in kr_pos.findings if f.law_id == "B300_STS128_THROTTLE"]
        self.assertEqual(len(f_sts), 1)
        self.assertEqual(f_sts[0].severity, "warn")
        self.assertEqual(kr_pos.b2b_sts128_pairs, 3)
        self.assertIn("112.0 B/cy/SM", f_sts[0].message)

        # Negative: 2x STS.64 and 2x STSM.16.M88.2 cure -> 0 findings
        neg_cure = "\n".join([
            ".entry sts64_cure_ok",
            "    [B------:R0:W-:-:S02] STS.64 [R10], R4 ;",
            "    [B------:R0:W-:-:S02] STS.64 [R10+0x8], R6 ;",
            "    [B------:R0:W-:-:S02] STSM.16.M88.2 [R12], R8 ;",
            "    [B------:R0:W-:-:S02] STSM.16.M88.2 [R12+0x8], R10 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_neg = sa.audit_sass_text(neg_cure).kernels[0]
        self.assertEqual(kr_neg.b2b_sts128_pairs, 0)
        self.assertEqual(len(kr_neg.findings), 0)

    def test_ldg_ltc256b_and_bare_na128_trap_positive_and_negative(self) -> None:
        # Positive 1: LDG.E.LTC256B + bare LDG.E.NA.128 (both no-desc and default stream desc)
        pos = "\n".join([
            ".entry ldg_l2_traps_pos",
            "    [B------:R-:W-:-:S02] LDCU.64 UR8, c[0x0][0x358] ;",
            "    [B------:R-:W0:-:S02] LDG.E.LTC256B.128 R4, desc[UR8][R2.64] ;",
            "    [B------:R-:W1:-:S02] LDG.E.NA.128 R8, desc[UR8][R2.64+0x10] ;",
            "    [B------:R-:W2:-:S02] LDG.E.NA.128 R12, [R2.64+0x20] ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_pos = sa.audit_sass_text(pos).kernels[0]
        laws = {f.law_id for f in kr_pos.findings}
        self.assertIn("LDG_LTC256B_OVERFETCH", laws)
        self.assertIn("LDG_BARE_NA128_L2_EF_TRAP", laws)
        self.assertEqual(kr_pos.ldg_ltc256b_ops, 1)
        self.assertEqual(kr_pos.ldg_bare_na128_ops, 2)

        # Negative: explicit LTC64B + rescued LDG.E.NA.128 via desc[0x16f00000] + LDG.E.NA.ENL2.256
        neg = "\n".join([
            ".entry ldg_l2_rescued_ok",
            "    [B------:R-:W-:-:S01] UMOV UR4, 0xf0 ;",
            "    [B------:R-:W-:-:S01] USHF.R.U32 UR4, UR4, 0x4, URZ ;",
            "    [B------:R-:W-:-:S01] UMOV UR5, 0x160 ;",
            "    [B------:R-:W-:-:S01] ULOP3.LUT UR5, UR5, 0xf, UR4, 0xf8, !UPT ;",
            "    [B------:R-:W-:-:S01] USHF.L.U32 UR5, UR5, 0x14, URZ ;",
            "    [B------:R-:W-:-:S01] UMOV UR4, URZ ;",
            "    [B------:R-:W0:-:S02] LDG.E.LTC64B.128 R4, desc[UR4][R2.64] ;",
            "    [B------:R-:W1:-:S02] LDG.E.NA.128.CONSTANT R8, desc[UR4][R2.64+0x10] ;",
            "    [B------:R-:W2:-:S02] LDG.E.NA.ENL2.256 R12, R16, [R2.64+0x20] ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_neg = sa.audit_sass_text(neg).kernels[0]
        self.assertEqual(kr_neg.ldg_ltc256b_ops, 0)
        self.assertEqual(kr_neg.ldg_bare_na128_ops, 0)
        self.assertEqual(len(kr_neg.findings), 0)

    def test_b300_32kb_l1_icache_cliff_positive_and_negative(self) -> None:
        # Positive: cuobjdump function ending at PC 0x9000 (36,880 B > 32,768 B)
        hi = (2 << 41) | (1 << 45)
        pos_cuobj = "\n".join([
            "        Function : _Z13big_b300_kernv",
            f"        /*0000*/ NOP ; /* 0x0000000000007918 */",
            f"                       /* 0x{hi:016x} */",
            f"        /*9000*/ EXIT ; /* 0x000000000000794d */",
            f"                        /* 0x{hi:016x} */",
        ])
        kr_pos = sa.audit_sass_text(pos_cuobj).kernels[0]
        self.assertEqual(kr_pos.text_bytes, 0x9000 + 16)
        f_ic = [f for f in kr_pos.findings if f.law_id == "B300_L1_ICACHE_32KB_CLIFF"]
        self.assertEqual(len(f_ic), 1)
        self.assertEqual(f_ic[0].severity, "warn")
        self.assertIn("32 KB/TPC", f_ic[0].message)

        # Negative: <= 32 KB (0x7ff0 + 16 == 32768 B) -> clean
        neg_cuobj = "\n".join([
            "        Function : _Z13fit_b300_kernv",
            f"        /*0000*/ NOP ; /* 0x0000000000007918 */",
            f"                       /* 0x{hi:016x} */",
            f"        /*7ff0*/ EXIT ; /* 0x000000000000794d */",
            f"                        /* 0x{hi:016x} */",
        ])
        kr_neg = sa.audit_sass_text(neg_cuobj).kernels[0]
        self.assertEqual(kr_neg.text_bytes, 32768)
        self.assertEqual(len(kr_neg.findings), 0)

    def test_mufu_ex2_rcp_silu_antipattern_positive_and_softmax_negative(self) -> None:
        # Positive: elementwise SiLU EX2 + FADD + RCP -> warns to use single-op MUFU.TANH
        pos = "\n".join([
            ".entry silu_ex2_rcp_pos",
            "    [B------:R-:W0:-:S02] FMUL R4, R2, -1.442695 ;",
            "    [B------:R-:W1:-:S04] MUFU.EX2 R4, R4 ;",
            "    [B-1----:R-:W-:-:S02] FADD R4, R4, 1.0 ;",
            "    [B------:R-:W2:-:S04] MUFU.RCP R4, R4 ;",
            "    [B--2---:R-:W-:-:S02] FMUL R4, R2, R4 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_pos = sa.audit_sass_text(pos).kernels[0]
        f_er = [f for f in kr_pos.findings if f.law_id == "MUFU_EX2_RCP_SILU_GELU_ANTIPATTERN"]
        self.assertEqual(len(f_er), 1)
        self.assertEqual(f_er[0].severity, "warn")
        self.assertEqual(kr_pos.mufu_ex2_rcp_pairs, 1)
        self.assertIn("MUFU.TANH", f_er[0].message)

        # Negative 1: softmax (warp reduction SHFL/CREDUX between EX2 and RCP) -> NOT flagged!
        neg_softmax = "\n".join([
            ".entry softmax_ex2_then_reduce_rcp_ok",
            "    [B------:R-:W0:-:S04] MUFU.EX2 R4, R4 ;",
            "    [B0-----:R-:W-:-:S02] SHFL.BFLY PT, R5, R4, 0x1, 0x1f ;",
            "    [B------:R-:W-:-:S02] FADD R4, R4, R5 ;",
            "    [B------:R-:W1:-:S04] MUFU.RCP R4, R4 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_sm = sa.audit_sass_text(neg_softmax).kernels[0]
        self.assertEqual(kr_sm.mufu_ex2_rcp_pairs, 0)
        self.assertFalse(any(f.law_id == "MUFU_EX2_RCP_SILU_GELU_ANTIPATTERN" for f in kr_sm.findings))

        # Negative 2: single-op MUFU.TANH SiLU -> 0 findings
        neg_tanh = "\n".join([
            ".entry silu_mufu_tanh_ok",
            "    [B------:R-:W-:-:S02] FMUL R4, R2, 0.5 ;",
            "    [B------:R-:W0:-:S04] MUFU.TANH R5, R4 ;",
            "    [B0-----:R-:W-:-:S02] FFMA R4, R4, R5, R4 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_t = sa.audit_sass_text(neg_tanh).kernels[0]
        self.assertEqual(kr_t.mufu_ex2_rcp_pairs, 0)
        self.assertEqual(len(kr_t.findings), 0)

    def test_defer_blocking_recognizes_fence_op(self) -> None:
        self.assertIn("FENCE", sa.DEFER_BLOCKING_FORCE_OPS)
        fenced = "\n".join([
            ".entry bar_defer_fence_view_ok",
            "    [B------:R-:W-:-:S08] BAR.SYNC.DEFER_BLOCKING 0x0 ;",
            "    [B------:R-:W-:-:S02] FENCE.VIEW.ASYNC.S ;",
            "    [B------:R-:W-:-:S01] CS2R R2, SR_CLOCKLO ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr = sa.audit_sass_text(fenced).kernels[0]
        self.assertEqual(kr.bar_defer_timer_slip_past, 0)
        self.assertEqual(kr.bar_defer_stall_lt8, 0)
        self.assertEqual(len(kr.findings), 0)

    def test_rfc_zero_write_snoop_hazard_all_pipes_and_cures(self) -> None:
        # Positive 1: cross-instruction overwrite (MOV at S06, hi[45]=1) -> silent stale read
        pos_mov = "\n".join([
            ".entry rfc_cross_mov_stale",
            "    [B------:R-:W-:-:S02] FFMA R22, R16.reuse, R18, R20 ;",
            "    [B------:R-:W-:-:S06] MOV R16, 10.0 ;",
            "    [B------:R-:W-:-:S02] FFMA R26, R16, R18, R20 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_m = sa.audit_sass_text(pos_mov).kernels[0]
        f_m = [f for f in kr_m.findings if f.law_id == "RFC_ZERO_WRITE_SNOOP_HAZARD"]
        self.assertEqual(len(f_m), 1)
        self.assertEqual(f_m[0].severity, "error")
        self.assertEqual(kr_m.rfc_zero_write_snoop_hazards, 1)

        # Positive 2: self-overwrite FFMA R16, R16.reuse, R21, R23 at S08 -> poisons subsequent read
        pos_self = "\n".join([
            ".entry rfc_self_overwrite_stale",
            "    [B------:R-:W-:-:S08] FFMA R16, R16.reuse, R21, R23 ;",
            "    [B------:R-:W-:-:S02] FFMA R26, R16, R18, R20 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_s = sa.audit_sass_text(pos_self).kernels[0]
        self.assertEqual(kr_s.rfc_zero_write_snoop_hazards, 1)

        # Positive 3: commutative FADD R16, R21(O), R18(E) fails to evict (p0, Bank0) -> STALE!
        pos_comm = "\n".join([
            ".entry rfc_commutative_stale",
            "    [B------:R-:W-:-:S02] FFMA R22, R16.reuse, R18, R20 ;",
            "    [B------:R-:W-:-:S06] FADD R16, R21, R18 ;",
            "    [B------:R-:W-:-:S02] FFMA R26, R16, R18, R20 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_cs = sa.audit_sass_text(pos_comm).kernels[0]
        self.assertEqual(kr_cs.rfc_zero_write_snoop_hazards, 1)

        # Negative 1: commutative FADD R16, R18(E), R21(O) read-evicts (p0, Bank0) -> FRESH!
        neg_comm = "\n".join([
            ".entry rfc_commutative_evict_ok",
            "    [B------:R-:W-:-:S02] FFMA R22, R16.reuse, R18, R20 ;",
            "    [B------:R-:W-:-:S06] FADD R16, R18, R21 ;",
            "    [B------:R-:W-:-:S02] FFMA R26, R16, R18, R20 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_cf = sa.audit_sass_text(neg_comm).kernels[0]
        self.assertEqual(kr_cf.rfc_zero_write_snoop_hazards, 0)
        self.assertEqual(len(kr_cf.findings), 0)

        # Negative 2: hi[45]=0 (Y) flushes all 6 RFC entries unconditionally -> FRESH!
        neg_y = "\n".join([
            ".entry rfc_yield_flush_ok",
            "    [B------:R-:W-:-:S02] FFMA R22, R16.reuse, R18, R20 ;",
            "    [B------:R-:W-:Y:S06] MOV R16, 10.0 ;",
            "    [B------:R-:W-:-:S02] FFMA R26, R16, R18, R20 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_y = sa.audit_sass_text(neg_y).kernels[0]
        self.assertEqual(kr_y.rfc_zero_write_snoop_hazards, 0)
        self.assertEqual(len(kr_y.findings), 0)

    def test_sts_to_async_missing_fence_view_positive_and_negative(self) -> None:
        # Positive: STS -> MEMBAR.SC.CTA -> UTMASTG / UTCHMMA (MEMBAR.CTA fails live silicon!)
        pos = "\n".join([
            ".entry sts_membar_only_pos",
            "    [B------:R0:W-:-:S02] STS.64 [R4], R6 ;",
            "    [B------:R-:W-:-:S04] MEMBAR.SC.CTA ;",
            "    [B------:R-:W0:-:S02] UTMASTG.2D [UR4], [R4] ;",
            "    [B------:R0:W-:-:S02] STS.64 [R8], R10 ;",
            "    [B------:R-:W-:-:S04] BAR.SYNC 0x0 ;",
            "    [B------:R-:W1:-:S02] UTCHMMA tmem[UR8], UR10, UR12, UR14 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_p = sa.audit_sass_text(pos).kernels[0]
        f_p = [f for f in kr_p.findings if f.law_id == "STS_TO_ASYNC_MISSING_FENCE_VIEW"]
        self.assertEqual(len(f_p), 2)
        self.assertEqual(f_p[0].severity, "error")
        self.assertIn("FENCE.VIEW.ASYNC.S", f_p[0].message)
        self.assertEqual(kr_p.sts_to_async_missing_fence_view, 2)

        # Negative: STS -> FENCE.VIEW.ASYNC.S -> UTMASTG & UTCHMMA -> clean
        neg = "\n".join([
            ".entry sts_fence_view_ok",
            "    [B------:R0:W-:-:S02] STS.64 [R4], R6 ;",
            "    [B------:R-:W-:-:S02] FENCE.VIEW.ASYNC.S ;",
            "    [B------:R-:W0:-:S02] UTMASTG.2D [UR4], [R4] ;",
            "    [B------:R0:W-:-:S02] STS.64 [R8], R10 ;",
            "    [B------:R-:W-:-:S02] FENCE.VIEW.ASYNC.S ;",
            "    [B------:R-:W1:-:S02] UTCHMMA tmem[UR8], UR10, UR12, UR14 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_n = sa.audit_sass_text(neg).kernels[0]
        self.assertEqual(kr_n.sts_to_async_missing_fence_view, 0)
        self.assertEqual(len(kr_n.findings), 0)

    def test_sttm_hoisted_syncs_arrive_positive_and_negative(self) -> None:
        # Positive: ptxas 13.3 hoists SYNCS.ARRIVE above trailing STTM.32x32b.x4
        pos = "\n".join([
            ".entry sttm_hoisted_pos",
            "    [B------:R-:W0:-:S02] STTM.32x32b.x4 tmem[UR4], R4 ;",
            "    [B------:R-:W-:-:S02] SYNCS.ARRIVE.TRANS64.A1T0 [UR6], R2 ;",
            "    [B------:R-:W1:-:S02] STTM.32x32b.x4 tmem[UR8], R8 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_p = sa.audit_sass_text(pos).kernels[0]
        f_p = [f for f in kr_p.findings if f.law_id == "STTM_HOISTED_SYNCS_ARRIVE"]
        self.assertEqual(len(f_p), 1)
        self.assertEqual(f_p[0].severity, "error")
        self.assertIn("tcgen05.fence::before_thread_sync", f_p[0].message)
        self.assertEqual(kr_p.sttm_hoisted_syncs_arrive, 1)

        # Negative: all STTM complete before NOP (tcgen05.fence::before) -> SYNCS.ARRIVE -> clean
        neg = "\n".join([
            ".entry sttm_ordered_ok",
            "    [B------:R-:W0:-:S02] STTM.32x32b.x4 tmem[UR4], R4 ;",
            "    [B------:R-:W1:-:S02] STTM.32x32b.x4 tmem[UR8], R8 ;",
            "    [B------:R-:W-:-:S01] NOP ;",
            "    [B------:R-:W-:-:S02] SYNCS.ARRIVE.TRANS64.A1T0 [UR6], R2 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_n = sa.audit_sass_text(neg).kernels[0]
        self.assertEqual(kr_n.sttm_hoisted_syncs_arrive, 0)
        self.assertEqual(len(kr_n.findings), 0)

    def test_fence_proxy_alias_and_unnecessary_cctl_ivall_reduction(self) -> None:
        # Positive 1: fence.proxy.alias (MEMBAR.SC.SYS + CCTL.IVALL, no ERRBAR)
        pos_alias = "\n".join([
            ".entry alias_landmine_pos",
            "    [B------:R-:W-:-:S04] MEMBAR.SC.SYS ;",
            "    [B------:R-:W-:-:S04] CCTL.IVALL ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_a = sa.audit_sass_text(pos_alias).kernels[0]
        f_a = [f for f in kr_a.findings if f.law_id == "FENCE_PROXY_ALIAS_SYS_LANDMINE"]
        self.assertEqual(len(f_a), 1)
        self.assertEqual(f_a[0].severity, "warn")
        self.assertEqual(kr_a.fence_proxy_alias_ops, 1)

        # Negative 1: explicit fence.sc.sys emits ERRBAR + CGAERRBAR -> not flagged as proxy.alias
        neg_sc = "\n".join([
            ".entry explicit_fence_sc_sys_ok",
            "    [B------:R-:W-:-:S04] MEMBAR.SC.SYS ;",
            "    [B------:R-:W-:-:S02] ERRBAR ;",
            "    [B------:R-:W-:-:S02] CGAERRBAR ;",
            "    [B------:R-:W-:-:S04] CCTL.IVALL ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_sc = sa.audit_sass_text(neg_sc).kernels[0]
        self.assertEqual(kr_sc.fence_proxy_alias_ops, 0)
        self.assertEqual(len(kr_sc.findings), 0)

        # Positive 2: CCTL.IVALL inside spin loop + ATOMG with dead RZ dst
        pos_iv = "\n".join([
            ".entry spin_ivall_and_atomg_rz_pos",
            "L_spin: [B------:R-:W0:-:S04] LDG.E.STRONG.GPU R4, [R2.64] ;",
            "    [B------:R-:W-:-:S02] CCTL.IVALL ;",
            "    [B------:R-:W-:Y:S05] @P0 BRA L_spin ;",
            "    [B------:R-:W-:-:S02] ATOMG.E.ADD.F32.FTZ.RN PT, RZ, [R2.64], R4 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_iv = sa.audit_sass_text(pos_iv).kernels[0]
        f_iv = [f for f in kr_iv.findings if f.law_id == "UNNECESSARY_CCTL_IVALL_REDUCTION"]
        self.assertEqual(len(f_iv), 2)
        self.assertEqual(kr_iv.cctl_ivall_in_loop, 1)
        self.assertEqual(kr_iv.atomg_dead_dst_ops, 1)

        # Negative 2: relaxed spin + REDG + post-loop single CCTL.IVALL -> clean
        neg_iv = "\n".join([
            ".entry relaxed_spin_redg_ok",
            "L_spin: [B------:R-:W0:-:S04] LDG.E.STRONG.GPU R4, [R2.64] ;",
            "    [B------:R-:W-:Y:S05] @P0 BRA L_spin ;",
            "    [B------:R-:W-:-:S02] CCTL.IVALL ;",
            "    [B------:R-:W-:-:S02] REDG.E.ADD.F32.FTZ.RN [R2.64], R4 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_ok = sa.audit_sass_text(neg_iv).kernels[0]
        self.assertEqual(kr_ok.cctl_ivall_in_loop, 0)
        self.assertEqual(kr_ok.atomg_dead_dst_ops, 0)
        self.assertEqual(len(kr_ok.findings), 0)

    def test_imad_wide_same_parity_urf_quad_mov_flip_and_lds128_ffma2_caveat(self) -> None:
        # Law 27: IMAD.WIDE OO same-parity + src0==src2_hi non-dedup vs EO/.reuse clean
        pos_iw = "\n".join([
            ".entry imad_wide_conflicts_pos",
            "    [B------:R-:W-:-:S04] IMAD.WIDE.U32 R38, P0, R13, R29, R38 ;",
            "    [B------:R-:W-:-:S04] IMAD.WIDE.U32 R76, P1, R89, 0x3d1, R88 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_iw = sa.audit_sass_text(pos_iw).kernels[0]
        f_iw = [f for f in kr_iw.findings if f.law_id == "IMAD_WIDE_SAME_PARITY_SRC"]
        self.assertEqual(len(f_iw), 1)
        self.assertEqual(kr_iw.imad_wide_same_parity_ops, 2)

        neg_iw = "\n".join([
            ".entry imad_wide_eo_clean",
            "    [B------:R-:W-:-:S04] IMAD.WIDE.U32 R38, P0, R13, R28, R38 ;",
            "    [B------:R-:W-:-:S04] IMAD.WIDE.U32 R40, P0, R13.reuse, R29, R40 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_iw_ok = sa.audit_sass_text(neg_iw).kernels[0]
        self.assertEqual(kr_iw_ok.imad_wide_same_parity_ops, 0)
        self.assertEqual(len(kr_iw_ok.findings), 0)

        # Law 28: URF 128b quad conflict (Q1+Q2+Q3 = 3 quads vs single quad Q1={UR4..7})
        pos_uq = "\n".join([
            ".entry urf_quad_conflict_pos",
            "    [B------:R-:W-:-:S02] UIADD3 UR16, UR4, UR9, UR14 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_uq = sa.audit_sass_text(pos_uq).kernels[0]
        f_uq = [f for f in kr_uq.findings if f.law_id == "URF_128B_QUAD_CONFLICT"]
        self.assertEqual(len(f_uq), 1)
        self.assertIn("UR[4k:4k+3]", f_uq[0].message)
        self.assertEqual(kr_uq.urf_128b_quad_conflicts, 1)

        neg_uq = "\n".join([
            ".entry urf_single_quad_ok",
            "    [B------:R-:W-:-:S02] UIADD3 UR16, UR4, UR6, UR7 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_uq_ok = sa.audit_sass_text(neg_uq).kernels[0]
        self.assertEqual(kr_uq_ok.urf_128b_quad_conflicts, 0)
        self.assertEqual(len(kr_uq_ok.findings), 0)

        # Law 29: B300 MOV -> FFMA = 5c (S04 fails; S05 and MOV -> IADD3 S04 pass)
        pos_mv = "\n".join([
            ".entry mov_pipe_flip_b300_pos",
            "    [B------:R-:W-:-:S04] MOV R16, 10.0 ;",
            "    [B------:R-:W-:-:S02] FFMA R26, R16, R18, R20 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_mv = sa.audit_sass_text(pos_mv).kernels[0]
        f_mv = [f for f in kr_mv.findings if f.law_id == "MOV_PIPE_FLIP_B300"]
        self.assertEqual(len(f_mv), 1)
        self.assertEqual(f_mv[0].severity, "error")
        self.assertEqual(kr_mv.mov_pipe_flip_hazards, 1)

        neg_mv = "\n".join([
            ".entry mov_pipe_flip_b300_ok",
            "    [B------:R-:W-:-:S05] MOV R16, 10.0 ;",
            "    [B------:R-:W-:-:S02] FFMA R26, R16, R18, R20 ;",
            "    [B------:R-:W-:-:S04] MOV R17, 0x4 ;",
            "    [B------:R-:W-:-:S02] IADD3 R27, R17, R19, RZ ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_mv_ok = sa.audit_sass_text(neg_mv).kernels[0]
        self.assertEqual(kr_mv_ok.mov_pipe_flip_hazards, 0)
        self.assertEqual(len(kr_mv_ok.findings), 0)

        # Law 4 caveat: LDS.128-backed FFMA2 loop explicitly warns about -3.7% h0->h1 regression
        lds_ffma2 = "\n".join([
            ".entry ffma2_lds128_caveat",
            "L_0: [B------:R-:W0:-:S02] LDS.128 R16, [R20] ;",
            "    [B0-----:R-:W-:-:S02] FFMA2 R4, R4, R2, R6 ;",
            "    [B------:R-:W-:-:S02] FFMA2 R8, R8, R2, R6 ;",
            "    [B------:R-:W-:-:S02] FFMA2 R10, R10, R2, R6 ;",
            "    [B------:R-:W-:-:S02] FFMA2 R12, R12, R2, R6 ;",
            "    [B------:R-:W-:Y:S05] @P0 BRA L_0 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_lf = sa.audit_sass_text(lds_ffma2).kernels[0]
        f_lf = [f for f in kr_lf.findings if f.law_id == "FFMA2_NO_REUSE_RF_WALL"]
        self.assertEqual(len(f_lf), 1)
        self.assertEqual(kr_lf.ffma2_3vec_no_reuse_loop, 4)
        self.assertIn("-3.7%", f_lf[0].message)
        self.assertIn("LDS.128", f_lf[0].message)

    def test_rd9_b300_y1_stall_ge12_ban(self) -> None:
        # Positive: [Y=1, S12..S15] all emit RD9_B300_Y1_STALL_GE12 error
        for stall in (12, 13, 14, 15):
            pos = "\n".join([
                f".entry rd9_y1_s{stall}_pos",
                f"    [B------:R-:W-:Y:S{stall:02d}] UMOV UR4, 0x10 ;",
                "    [B------:R-:W-:-:S05] EXIT ;",
                ".endentry",
            ])
            kr = sa.audit_sass_text(pos).kernels[0]
            f_y = [f for f in kr.findings if f.law_id == "RD9_B300_Y1_STALL_GE12"]
            self.assertEqual(len(f_y), 1, f"expected Y1@S{stall} error")
            self.assertEqual(f_y[0].severity, "error")
            self.assertEqual(kr.y1_stall_ge12_hazards, 1)

        # Negative: Y=0 (-:S12..S15) and Y=1@S11 are clean
        neg = "\n".join([
            ".entry rd9_y0_ge12_ok",
            "    [B------:R-:W-:-:S12] UMOV UR4, 0x10 ;",
            "    [B------:R-:W-:-:S15] UMOV UR5, 0x20 ;",
            "    [B------:R-:W-:Y:S11] UMOV UR6, 0x30 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_ok = sa.audit_sass_text(neg).kernels[0]
        self.assertEqual(kr_ok.y1_stall_ge12_hazards, 0)
        self.assertEqual(len(kr_ok.findings), 0)

        # cuobjdump hex polarity check: hi[45]==0 (-:S13, ptxas legal) passes; hi[45]==1 (Y:S13) fails!
        hi_s13_ptxas_ok = (13 << 41)
        hi_s13_cubit_y1_bad = (13 << 41) | (1 << 45)
        hi_s05_ok = (5 << 41)
        cuobj_ok = "\n".join([
            "        Function : _Z10cuobj_y0_kv",
            "        /*0000*/ ISETP.GT.U32.AND P0, PT, R7, 0xff, PT ; /* 0x000000ff0700780c */",
            f"                                                          /* 0x{hi_s13_ptxas_ok:016x} */",
            "        /*0010*/ EXIT ; /* 0x000000000000794d */",
            f"                        /* 0x{hi_s05_ok:016x} */",
        ])
        self.assertEqual(sa.audit_sass_text(cuobj_ok).kernels[0].y1_stall_ge12_hazards, 0)
        cuobj_bad = cuobj_ok.replace(f"0x{hi_s13_ptxas_ok:016x}", f"0x{hi_s13_cubit_y1_bad:016x}")
        self.assertEqual(sa.audit_sass_text(cuobj_bad).kernels[0].y1_stall_ge12_hazards, 1)

    def test_rd9_b300_tcgen05_5tier_ur_up_latency(self) -> None:
        # Tier 1: UMOV -> tmem[UR20] passes at S01:Y (1c floor)
        t1_ok = "\n".join([
            ".entry t1_umov_tmem_ok",
            "    [B------:R-:W-:Y:S01] UMOV UR20, 0x0 ;",
            "    [B------:R-:W0:-:S02] UTCQMMA gdesc[UR8], gdesc[UR10], tmem[UR20], idesc[UR17], !UPT ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        self.assertEqual(len(sa.audit_sass_text(t1_ok).kernels[0].findings), 0)

        # Tier 2: UMOV -> gdesc[UR8] (both lo UR8 and hi UR9) fails S01:Y, passes S01:- and S02:Y
        for dst_ur in ("UR8", "UR9"):
            t2_fail = "\n".join([
                f".entry t2_umov_{dst_ur}_fail",
                f"    [B------:R-:W-:Y:S01] UMOV {dst_ur}, 0x0 ;",
                "    [B------:R-:W0:-:S02] UTCQMMA gdesc[UR8], gdesc[UR10], tmem[UR20], idesc[UR17], !UPT ;",
                "    [B------:R-:W-:-:S05] EXIT ;",
                ".endentry",
            ])
            kr = sa.audit_sass_text(t2_fail).kernels[0]
            self.assertEqual(kr.tcgen05_ur_up_latency_hazards, 1, dst_ur)
            self.assertEqual(kr.findings[0].law_id, "RD9_B300_TCGEN05_UR_UP_LATENCY")
            self.assertEqual(kr.findings[0].severity, "error")

            for ctrl in ("-:S01", "Y:S02"):
                t2_pass = t2_fail.replace("Y:S01", ctrl)
                self.assertEqual(len(sa.audit_sass_text(t2_pass).kernels[0].findings), 0)

        # Tier 3: UIADD3/ULOP3/ULEA -> gdesc[UR10] (including odd UR11) fails 7c, passes 8c
        for prod in ("UIADD3 UR11, UR11, 0x10, URZ", "ULOP3.LUT UR10, UR10, 0xf, URZ, 0xc0, !UPT", "ULEA UR11, UR10, 0x4"):
            t3_fail = "\n".join([
                ".entry t3_udp_fail",
                f"    [B------:R-:W-:-:S07] {prod} ;",
                "    [B------:R-:W0:-:S02] UTCHMMA gdesc[UR8], gdesc[UR10], tmem[UR20], idesc[UR17], !UPT ;",
                "    [B------:R-:W-:-:S05] EXIT ;",
                ".endentry",
            ])
            kr = sa.audit_sass_text(t3_fail).kernels[0]
            self.assertEqual(kr.tcgen05_ur_up_latency_hazards, 1, prod)
            t3_pass = t3_fail.replace("-:S07", "-:S08")
            self.assertEqual(len(sa.audit_sass_text(t3_pass).kernels[0].findings), 0)

        # Tier 4: UISETP -> acc UP3 fails 8c, passes 9c
        t4_fail = "\n".join([
            ".entry t4_acc_fail",
            "    [B------:R-:W-:-:S08] UISETP.NE.AND UP3, UPT, UR4, URZ, UPT ;",
            "    [B------:R-:W0:-:S02] UTCQMMA gdesc[UR8], gdesc[UR10], tmem[UR20], idesc[UR17], UP3 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr4 = sa.audit_sass_text(t4_fail).kernels[0]
        self.assertEqual(kr4.tcgen05_ur_up_latency_hazards, 1)
        self.assertEqual(len(sa.audit_sass_text(t4_fail.replace("-:S08", "-:S09")).kernels[0].findings), 0)

        # Tier 5: UISETP -> @UP0 guard fails 9c, passes 10c; Y=1@S12 fails BOTH Y1 & latency rules
        t5_fail = "\n".join([
            ".entry t5_guard_fail",
            "    [B------:R-:W-:-:S09] UISETP.NE.AND UP0, UPT, UR4, URZ, UPT ;",
            "    [B------:R-:W0:-:S02] @UP0 UTCOMMA gdesc[UR8], gdesc[UR10], tmem[UR20], idesc[UR17], !UPT ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr5 = sa.audit_sass_text(t5_fail).kernels[0]
        self.assertEqual(kr5.tcgen05_ur_up_latency_hazards, 1)
        self.assertEqual(len(sa.audit_sass_text(t5_fail.replace("-:S09", "-:S10")).kernels[0].findings), 0)

        t5_y12 = t5_fail.replace("-:S09", "Y:S12")
        kr5_y = sa.audit_sass_text(t5_y12).kernels[0]
        laws_y = {f.law_id for f in kr5_y.findings}
        self.assertIn("RD9_B300_Y1_STALL_GE12", laws_y)
        self.assertIn("RD9_B300_TCGEN05_UR_UP_LATENCY", laws_y)

    def test_rd9_pdl_redundant_fence_before_preexit_and_nonftz_ex2_wrapper(self) -> None:
        # Positive COM-017: MEMBAR.SC.GPU + CCTL.IVALL right before PREEXIT -> warn
        pos_fence = "\n".join([
            ".entry pdl_redundant_fence_pos",
            "    [B------:R-:W-:-:S02] STG.E [R2.64], R4 ;",
            "    [B------:R-:W-:-:S02] MEMBAR.SC.GPU ;",
            "    [B------:R-:W-:-:S02] ERRBAR ;",
            "    [B------:R-:W-:-:S02] CGAERRBAR ;",
            "    [B------:R-:W-:-:S02] CCTL.IVALL ;",
            "    [B------:R-:W-:-:S02] PREEXIT ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_f = sa.audit_sass_text(pos_fence).kernels[0]
        f_pdl = [f for f in kr_f.findings if f.law_id == "PDL_REDUNDANT_FENCE_BEFORE_PREEXIT"]
        self.assertEqual(len(f_pdl), 1)
        self.assertEqual(f_pdl[0].severity, "warn")
        self.assertEqual(kr_f.pdl_redundant_fence_preexit, 1)

        # Negative COM-017: clean STG -> PREEXIT -> EXIT (no redundant GPU fence), OR fence followed by STG -> PREEXIT
        neg_clean = "\n".join([
            ".entry pdl_clean_preexit_ok",
            "    [B------:R-:W-:-:S02] STG.E [R2.64], R4 ;",
            "    [B------:R-:W-:-:S02] PREEXIT ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        self.assertEqual(len(sa.audit_sass_text(neg_clean).kernels[0].findings), 0)

        neg_intervening_stg = "\n".join([
            ".entry pdl_fence_before_flag_stg_ok",
            "    [B------:R-:W-:-:S02] MEMBAR.SC.GPU ;",
            "    [B------:R-:W-:-:S02] STG.E [R2.64], R4 ;",
            "    [B------:R-:W-:-:S02] PREEXIT ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        self.assertEqual(len(sa.audit_sass_text(neg_intervening_stg).kernels[0].findings), 0)

        # Positive COM-018: 4-insn non-FTZ ex2.approx.f32 wrapper (real ptxas 13.2 sm_103a sequence)
        pos_ex2 = "\n".join([
            ".entry nonftz_ex2_wrapper_pos",
            "    [B------:R-:W-:-:S02] FSETP.GEU.AND P0, PT, R0, -126, PT ;",
            "    [B------:R-:W-:-:S02] @!P0 FMUL R0, R0, 0.5 ;",
            "    [B------:R-:W0:-:S04] MUFU.EX2 R2, R0 ;",
            "    [B0-----:R-:W-:-:S02] @!P0 FMUL R2, R2, R2 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_e = sa.audit_sass_text(pos_ex2).kernels[0]
        f_e = [f for f in kr_e.findings if f.law_id == "NONFTZ_EX2_WRAPPER_TRAP"]
        self.assertEqual(len(f_e), 1)
        self.assertEqual(f_e[0].severity, "warn")
        self.assertEqual(kr_e.nonftz_ex2_wrappers, 1)

        # Negative COM-018: clean bare FTZ MUFU.EX2 -> 0 findings
        neg_ex2 = "\n".join([
            ".entry ftz_ex2_clean_ok",
            "    [B------:R-:W0:-:S04] MUFU.EX2 R2, R0 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        self.assertEqual(len(sa.audit_sass_text(neg_ex2).kernels[0].findings), 0)

    def test_rd10_cctl_rml2_umemsets_utccp_ldtm_and_2cta_guards(self) -> None:
        # 1. CCTL.E.RML2 dirty-discard P0 error
        pos_rml2 = "\n".join([
            ".entry cctl_rml2_pos",
            "    [B------:R-:W-:-:S02] CCTL.E.RML2 [R4.64] ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_r = sa.audit_sass_text(pos_rml2).kernels[0]
        self.assertEqual(kr_r.cctl_rml2_ops, 1)
        self.assertEqual(kr_r.findings[0].law_id, "CCTL_RML2_DIRTY_DISCARD")
        self.assertEqual(kr_r.findings[0].severity, "error")

        # 2. UMEMSETS non-URZ Trap 715 & missing FENCE.VIEW.ASYNC.S
        pos_um = "\n".join([
            ".entry umemsets_bad",
            "    [B------:R-:W-:-:S02] UMEMSETS.64 [UR4], UR6, UR8 ;",
            "    [B------:R-:W-:-:S06] BAR.SYNC 0x0 ;",
            "    [B------:R-:W0:-:S02] LDS.128 R4, [R10] ;",
            "    [B0-----:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_um = sa.audit_sass_text(pos_um).kernels[0]
        um_laws = {f.law_id for f in kr_um.findings}
        self.assertIn("UMEMSETS_NON_URZ_TRAP715", um_laws)
        self.assertIn("UMEMSETS_MISSING_FENCE_VIEW", um_laws)
        self.assertEqual(kr_um.umemsets_non_urz_ops, 1)
        self.assertEqual(kr_um.umemsets_missing_fence_view, 1)

        neg_um = "\n".join([
            ".entry umemsets_ok",
            "    [B------:R-:W-:-:S02] UMEMSETS.64 [UR4], URZ, UR8 ;",
            "    [B------:R-:W-:-:S02] FENCE.VIEW.ASYNC.S ;",
            "    [B------:R-:W0:-:S02] LDS.128 R4, [R10] ;",
            "    [B0-----:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        self.assertEqual(len(sa.audit_sass_text(neg_um).kernels[0].findings), 0)

        # 3. UTCCP -> LDTM RAW without UTCBAR (even with BAR.SYNC!)
        pos_cp = "\n".join([
            ".entry utccp_ldtm_raw_pos",
            "    [B------:R-:W0:-:S02] UTCCP.128x256b tmem[UR4], smem[UR6] ;",
            "    [B------:R-:W-:-:S06] BAR.SYNC 0x0 ;",
            "    [B------:R-:W1:-:S02] LDTM.32x32b.x32 R4, tmem[UR4] ;",
            "    [B1-----:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_cp = sa.audit_sass_text(pos_cp).kernels[0]
        self.assertEqual(kr_cp.utccp_ldtm_raw_hazards, 1)
        self.assertEqual(kr_cp.findings[0].law_id, "UTCCP_LDTM_RAW")
        self.assertEqual(kr_cp.findings[0].severity, "error")

        neg_cp = "\n".join([
            ".entry utccp_ldtm_committed_ok",
            "    [B------:R-:W0:-:S02] UTCCP.128x256b tmem[UR4], smem[UR6] ;",
            "    [B------:R-:W-:-:S02] UTCBAR [UR8], URZ ;",
            "    [B------:R-:W1:-:S02] LDTM.32x32b.x32 R4, tmem[UR4] ;",
            "    [B1-----:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        self.assertEqual(len(sa.audit_sass_text(neg_cp).kernels[0].findings), 0)

        # 4. cta_group::2 sB WAR & un-predicated UTCATOMSWS.2CTA Trap 719
        pos_2c = "\n".join([
            ".entry two_cta_war_and_alloc_pos",
            "    [B------:R-:W-:-:S02] UTCATOMSWS.2CTA.FIND_AND_SET.ALIGN UR4, [R6], UR8 ;",
            "    [B------:R-:W0:-:S02] UTCHMMA.2CTA tmem[UR8], UR10, UR12, UR14 ;",
            "    [B------:R-:W1:-:S02] STS.64 [R2], R4 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_2c = sa.audit_sass_text(pos_2c).kernels[0]
        laws_2c = {f.law_id for f in kr_2c.findings}
        self.assertIn("TWO_CTA_SB_WAR", laws_2c)
        self.assertIn("TWO_CTA_MULTIWARP_ALLOC", laws_2c)

        neg_2c = "\n".join([
            ".entry two_cta_clean_ok",
            "    [B------:R-:W-:-:S02] @UP0 UTCATOMSWS.2CTA.FIND_AND_SET.ALIGN UR4, [R6], UR8 ;",
            "    [B------:R-:W0:-:S02] UTCHMMA.2CTA tmem[UR8], UR10, UR12, UR14 ;",
            "    [B------:R-:W-:-:S02] UTCBAR.2CTA [UR4], URZ ;",
            "    [B------:R-:W1:-:S02] STS.64 [R2], R4 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        self.assertEqual(len(sa.audit_sass_text(neg_2c).kernels[0].findings), 0)

    def test_rd11_rd12_bra_s04_sb54_atoms_stsm_interleave_and_bit17_tma(self) -> None:
        # 1. B300 BRA < S04 error vs BRA >= S04 clean
        for bad_s in (1, 2, 3):
            pos_bra = "\n".join([
                f".entry bra_s{bad_s:02d}_pos",
                f"    [B------:R-:W-:Y:S{bad_s:02d}] @P0 BRA L_end ;",
                "L_end: [B------:R-:W-:-:S05] EXIT ;",
                ".endentry",
            ])
            kr_b = sa.audit_sass_text(pos_bra).kernels[0]
            self.assertEqual(kr_b.b300_bra_stall_lt4, 1)
            self.assertEqual(kr_b.findings[0].law_id, "B300_BRA_STALL_LT4")
            self.assertEqual(kr_b.findings[0].severity, "error")

        # 2. 54-op SBx cap: 54 clean, 55 fail, W4/W5 striped 64 clean
        sb54 = [".entry sb54_ok"] + [
            f"    [B------:R-:W5:-:S02] LDG.E.256 R4, [R2.64+0x{i*32:x}] ;" for i in range(54)
        ] + ["    [B-----5:R-:W-:-:S05] EXIT ;", ".endentry"]
        self.assertEqual(sa.audit_sass_text("\n".join(sb54)).kernels[0].sb_overflow_54_hazards, 0)

        sb55 = [".entry sb55_bad"] + [
            f"    [B------:R-:W5:-:S02] LDG.E.256 R4, [R2.64+0x{i*32:x}] ;" for i in range(55)
        ] + ["    [B-----5:R-:W-:-:S05] EXIT ;", ".endentry"]
        kr_55 = sa.audit_sass_text("\n".join(sb55)).kernels[0]
        self.assertEqual(kr_55.sb_overflow_54_hazards, 1)
        self.assertEqual(kr_55.findings[0].law_id, "SB_CAPACITY_OVERFLOW_54")
        self.assertEqual(kr_55.findings[0].severity, "error")

        # 3. ATOMS.CAST.SPIN[.64], ATOMS.POPC cliff vs clean ATOMS.POPC.INC.32 RZ
        pos_at = "\n".join([
            ".entry atoms_cliffs_pos",
            "    [B------:R-:W0:-:S02] ATOMS.CAST.SPIN.64 R4, [R10], R6 ;",
            "    [B------:R-:W1:-:S02] ATOMS.ADD R8, [R10], 0x1 ;",
            "    [B------:R-:W2:-:S02] ATOMS.INC RZ, [R10], 0x3ff ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_at = sa.audit_sass_text(pos_at).kernels[0]
        self.assertEqual(kr_at.atoms_cast_spin_ops, 1)
        self.assertEqual(kr_at.atoms_popc_cliff_ops, 2)

        neg_at = "\n".join([
            ".entry atoms_popc_clean",
            "    [B------:R-:W0:-:S02] ATOMS.POPC.INC.32 RZ, [R10] ;",
            "    [B------:R-:W1:-:S02] ATOMS.INC RZ, [R10], 0xffffffff ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        self.assertEqual(len(sa.audit_sass_text(neg_at).kernels[0].findings), 0)

        # 4. 1:1 LDS+STS interleave hides B300 7/8 STS.128 throttle -> 0 findings!
        interl_ok = "\n".join([
            ".entry sts128_lds128_interleave_ok",
            "    [B------:R0:W-:-:S02] STS.128 [R10], R4 ;",
            "    [B------:R-:W1:-:S02] LDS.128 R12, [R14] ;",
            "    [B------:R0:W-:-:S02] STS.128 [R10+0x10], R8 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        self.assertEqual(sa.audit_sass_text(interl_ok).kernels[0].b2b_sts128_pairs, 0)

        # 5. B300 bit 17 / 128 KiB TMA SMEM conflict (SM120 64 KiB split 0x0 vs 0x10000 FAILS; 0x0 vs 0x20000 PASSES)
        bad_bit17 = "\n".join([
            ".entry tma_bit17_conflict_pos",
            "L_t: [B------:R-:W0:-:S02] UBLKCP.S.G [UR4+0x0], [UR6] ;",
            "    [B------:R1:W-:-:S02] STS.64 [R8+0x10000], R4 ;",
            "    [B------:R-:W-:Y:S05] @P0 BRA L_t ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_17 = sa.audit_sass_text(bad_bit17).kernels[0]
        f_17 = [f for f in kr_17.findings if f.law_id == "B300_TMA_SMEM_BIT17_CONFLICT"]
        self.assertEqual(len(f_17), 1)
        self.assertIn("64 KiB", f_17[0].message)

        ok_bit17 = bad_bit17.replace("0x10000", "0x20000")
        self.assertEqual(sa.audit_sass_text(ok_bit17).kernels[0].tma_smem_bit17_conflicts, 0)

        # 6. B300 2-quad URF is clean (T_B300 = max(2, #q)); non-EX2 packed MUFU traps 715
        ok_2q = "\n".join([
            ".entry urf_2q_b300_ok",
            "    [B------:R-:W-:-:S02] UIADD3 UR16, UR4, UR8, URZ ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        self.assertEqual(sa.audit_sass_text(ok_2q).kernels[0].urf_128b_quad_conflicts, 0)

        bad_mufu = "\n".join([
            ".entry mufu_packed_trap_pos",
            "    [B------:R-:W0:-:S04] MUFU.TANH.BF16X2 R4, R6 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_mf = sa.audit_sass_text(bad_mufu).kernels[0]
        self.assertEqual(kr_mf.mufu_packed_non_ex2_traps, 1)
        self.assertEqual(kr_mf.findings[0].law_id, "MUFU_PACKED_NON_EX2_TRAP715")
        self.assertEqual(kr_mf.findings[0].severity, "error")

    def test_rd13_cs2r64_cs2ur_bar0_usetmaxnreg_504_tma_and_relinquish(self) -> None:
        # 1. CS2R.64 symmetric lo=6 / hi=6 stall floor (S=5 stale on BOTH Rd and Rd+1; S=6 & CS2R.32 S=4 clean)
        for reg_read, want_half in (("R4", "lo"), ("R5", "hi")):
            bad_cs2r = "\n".join([
                f".entry cs2r64_s5_{want_half}_bad",
                "    [B------:R-:W-:-:S05] CS2R R4, SR_CLOCKLO ;",
                f"    [B------:R-:W-:-:S02] MOV R6, {reg_read} ;",
                "    [B------:R-:W-:-:S05] EXIT ;",
                ".endentry",
            ])
            kr_c = sa.audit_sass_text(bad_cs2r).kernels[0]
            self.assertEqual(kr_c.cs2r64_stall_lt6_hazards, 1)
            self.assertEqual(kr_c.findings[0].law_id, "CS2R64_STALL_LT6")
            self.assertEqual(kr_c.findings[0].severity, "error")
            self.assertIn(want_half, kr_c.findings[0].message)

        ok_cs2r = "\n".join([
            ".entry cs2r64_s6_and_cs2r32_s4_ok",
            "    [B------:R-:W-:-:S06] CS2R R4, SR_CLOCKLO ;",
            "    [B------:R-:W-:-:S02] IADD3 R6, R4, R5, RZ ;",
            "    [B------:R-:W-:-:S04] CS2R.32 R8, SR_CLOCKLO ;",
            "    [B------:R-:W-:-:S02] MOV R9, R8 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        self.assertEqual(len(sa.audit_sass_text(ok_cs2r).kernels[0].findings), 0)

        # 2. CS2UR (0x8cb) is SM120-only and absent on B300 -> error
        bad_cs2ur = "\n".join([
            ".entry b300_cs2ur_absent_bad",
            "    [B------:R-:W-:-:S06] CS2UR.32 UR4, SR_CLOCKLO ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_u = sa.audit_sass_text(bad_cs2ur).kernels[0]
        self.assertEqual(kr_u.cs2ur_b300_traps, 1)
        self.assertEqual(kr_u.findings[0].law_id, "B300_CS2UR_ABSENT_TRAP")
        self.assertEqual(kr_u.findings[0].severity, "error")

        # 3. Mixed partial-count BAR 0 + full-CTA BAR 0 -> Trap 715; BAR 1 + BAR 0 -> clean
        bad_bar0 = "\n".join([
            ".entry bar0_mixed_partial_bad",
            "    [B------:R-:W-:-:S06] BAR.SYNC 0x0 ;",
            "    [B------:R-:W-:-:S06] BAR.SYNC 0x0, 0x80 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_b0 = sa.audit_sass_text(bad_bar0).kernels[0]
        self.assertEqual(kr_b0.bar0_partial_count_traps, 1)
        self.assertEqual(kr_b0.findings[0].law_id, "BAR0_PARTIAL_COUNT_TRAP715")
        self.assertEqual(kr_b0.findings[0].severity, "error")

        ok_bar1 = "\n".join([
            ".entry bar1_subgroup_ok",
            "    [B------:R-:W-:-:S06] BAR.SYNC 0x0 ;",
            "    [B------:R-:W-:-:S06] BAR.SYNC 0x1, 0x80 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        self.assertEqual(len(sa.audit_sass_text(ok_bar1).kernels[0].findings), 0)

        # 4. Ungated USETMAXREG.TRY_ALLOC spin-wait warning & 3-WG CTAPOOL = 504 cap error
        bad_spin = "\n".join([
            ".entry usetmaxnreg_ungated_spin_bad",
            "    [B------:R-:W-:-:S06] BAR.SYNC 0x0 ;",
            "L_spin: [B------:R-:W-:-:S02] USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 0x68 ;",
            "    [B------:R-:W-:-:S05] @!UP0 BRA L_spin ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_sp = sa.audit_sass_text(bad_spin).kernels[0]
        self.assertEqual(kr_sp.usetmaxnreg_ungated_spins, 1)
        self.assertTrue(any(f.law_id == "USETMAXREG_UNGATED_SPIN" for f in kr_sp.findings))

        ok_gated_spin = "\n".join([
            ".entry usetmaxnreg_gated_spin_ok",
            "    [B------:R-:W-:-:S06] BAR.SYNC 0x0 ;",
            "    [B------:R-:W-:-:S06] BAR.SYNC 0x2, 0x180 ;",
            "L_spin: [B------:R-:W-:-:S02] USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 0x68 ;",
            "    [B------:R-:W-:-:S05] @!UP0 BRA L_spin ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        self.assertEqual(sa.audit_sass_text(ok_gated_spin).kernels[0].usetmaxnreg_ungated_spins, 0)

        bad_504 = "\n".join([
            ".entry three_wg_512_deadlock_bad",
            "    [B------:R-:W-:-:S02] USETMAXREG.DEALLOC.CTAPOOL 0xa0 ;",
            "    [B------:R-:W-:-:S06] BAR.SYNC 0x2, 0x180 ;",
            "    [B------:R-:W-:-:S02] USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 0xb0 ;",
            "    [B------:R-:W-:-:S02] USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 0xb0 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_504 = sa.audit_sass_text(bad_504).kernels[0]
        self.assertEqual(kr_504.three_wg_ctapool_504_violations, 1)
        self.assertTrue(any(f.law_id == "THREE_WG_CTAPOOL_504_CAP" and f.severity == "error" for f in kr_504.findings))

        ok_504 = bad_504.replace("0xa0", "0x90").replace("0xb0", "0xb4")  # 144 + 180 + 180 = 504 exact!
        self.assertEqual(sa.audit_sass_text(ok_504).kernels[0].three_wg_ctapool_504_violations, 0)

        # 5. TMA 128 B align (rc=716), 0x080 phase-shift, 20-bit expect_tx (rc=719), UTMASTG neg coord (rc=715), W128 sparse-stride
        bad_tma = "\n".join([
            ".entry rd13_tma_traps_bad",
            "    [B------:R-:W-:-:S02] UTMALDG.2D [UR4+0x40], desc[UR6], UR8 ;",
            "    [B------:R-:W-:-:S02] UTMALDG.2D [UR4+0x480], desc[UR6], UR8 ;",
            "    [B------:R-:W-:-:S02] UMOV UR10, 0x100000 ;",
            "    [B------:R-:W-:-:S02] SYNCS.ARRIVE.TRANS64.A1T0 [UR8], UR10 ;",
            "    [B------:R-:W-:-:S02] UMOV UR12, -1 ;",
            "    [B------:R-:W-:-:S02] UTMASTG.2D.SCATTER4 [UR4+0x400], desc[UR6], UR12 ;",
            "    [B------:R-:W-:-:S02] UTMALDG.3D.W128 [UR4+0x0], desc[UR6], UR8 ;",
            "    [B------:R-:W-:-:S02] UTMALDG.3D.W128 [UR4+0x2000], desc[UR6], UR8 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_t = sa.audit_sass_text(bad_tma).kernels[0]
        laws_t = {f.law_id for f in kr_t.findings}
        self.assertEqual(kr_t.tma_smem_align_128b_traps, 1)
        self.assertEqual(kr_t.tma_swizzle_0x080_warnings, 1)
        self.assertEqual(kr_t.mbar_expect_tx_20bit_traps, 1)
        self.assertEqual(kr_t.tma_neg_coord_store_traps, 1)
        self.assertEqual(kr_t.utmaldg_w128_sparse_stride_warns, 1)
        self.assertTrue(
            {
                "TMA_SMEM_ALIGN_128B_TRAP716",
                "TMA_SWIZZLE_0X080_PHASE_TRAP",
                "TMA_MBAR_EXPECT_TX_20BIT_TRAP719",
                "TMA_UTMASTG_NEG_COORD_TRAP715",
                "UTMALDG_3D_W128_SPARSE_STRIDE",
            }.issubset(laws_t)
        )

        # 6. tcgen05.alloc ncols <= 256 missing UVIRTCOUNT.DEALLOC.SMPOOL warning vs clean relinquish
        bad_rel = "\n".join([
            ".entry tcgen05_no_relinquish_warn",
            "    [B------:R-:W-:-:S02] UMOV UR8, 0x80 ;",
            "    [B------:R-:W-:-:S02] @UP0 UTCATOMSWS.FIND_AND_SET.ALIGN UR4, [R6], UR8 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_r = sa.audit_sass_text(bad_rel).kernels[0]
        self.assertEqual(kr_r.tcgen05_missing_relinquish_warns, 1)
        self.assertEqual(kr_r.findings[0].law_id, "TCGEN05_MISSING_RELINQUISH_ALLOC_PERMIT")

        ok_rel = "\n".join([
            ".entry tcgen05_with_relinquish_ok",
            "    [B------:R-:W-:-:S02] UMOV UR8, 0x80 ;",
            "    [B------:R-:W-:-:S02] @UP0 UTCATOMSWS.FIND_AND_SET.ALIGN UR4, [R6], UR8 ;",
            "    [B------:R-:W-:-:S02] @UP0 UVIRTCOUNT.DEALLOC.SMPOOL 0x80 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        self.assertEqual(len(sa.audit_sass_text(ok_rel).kernels[0].findings), 0)

    def test_rd14_sched_marks_sb_first_n_sust_carry_imad_udp_and_dfma(self) -> None:
        # 1. BAR_DEFER_ARM_D6: cumulative d >= 6 across ALU spacers (S=1+sp=4 [d=5] FAILS; d=6 & [S00, Y=0] PASS)
        bad_d5 = "\n".join([
            ".entry bar_defer_d5_spacer_bad",
            "    [B------:R-:W-:-:S01] BAR.SYNC.DEFER_BLOCKING 0x0 ;",
            "    [B------:R-:W-:-:S04] IADD3 R4, R4, 0x1, RZ ;",
            "    [B------:R-:W0:-:S02] LDS R6, [R8] ;",
            "    [B0-----:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_d5 = sa.audit_sass_text(bad_d5).kernels[0]
        self.assertEqual(kr_d5.bar_defer_arm_d6_hazards, 1)
        self.assertEqual(kr_d5.findings[0].law_id, "BAR_DEFER_ARM_D6")
        self.assertEqual(kr_d5.findings[0].severity, "error")

        ok_d6 = bad_d5.replace("S04", "S05")  # 1 + 5 = 6 -> clean!
        self.assertEqual(len(sa.audit_sass_text(ok_d6).kernels[0].findings), 0)

        ok_hard_drain = "\n".join([
            ".entry bar_defer_s00_y0_hard_drain_ok",
            "    [B------:R-:W-:-:S00] BAR.SYNC.DEFER_BLOCKING 0x0 ;",
            "    [B------:R-:W0:-:S02] LDS R6, [R8] ;",
            "    [B0-----:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        self.assertEqual(len(sa.audit_sass_text(ok_hard_drain).kernels[0].findings), 0)

        # 2. BAR_EXEMPT_PENDING_CLOBBER (both cuobjdump hi_word & frozen SASS; SYNCS.ARRIVE [EX] safe!)
        hi_s06_ex = (6 << 41) | (sa.SCHED_MARK_EXEMPT << 58)
        hi_s02_ok = (2 << 41)
        cuobj_bar_ex = "\n".join([
            "        Function : _Z10bar_ex_badv",
            "        /*0000*/ BAR.ARV 0x1, 0x40 ; /* 0x0000004000007b1d */",
            f"                                     /* 0x{hi_s06_ex:016x} */",
            "        /*0010*/ SYNCS.ARRIVE.TRANS64.A1T0 [UR4] ; /* 0x000000000000791a */",
            f"                                                   /* 0x{hi_s06_ex:016x} */",
            "        /*0020*/ EXIT ; /* 0x000000000000794d */",
            f"                        /* 0x{hi_s02_ok:016x} */",
        ])
        kr_bex = sa.audit_sass_text(cuobj_bar_ex).kernels[0]
        self.assertEqual(kr_bex.bar_exempt_clobber_hazards, 1)
        self.assertEqual(len(kr_bex.findings), 1)
        self.assertEqual(kr_bex.findings[0].law_id, "BAR_EXEMPT_PENDING_CLOBBER")
        self.assertEqual(kr_bex.findings[0].severity, "error")

        # 3. ASYNC_PROXY_DUAL_EXEMPT: FENCE.VIEW.ASYNC.S [EX] + UBLKCP [EX] lacking MEMBAR.ALL.CTA
        bad_dual_ex = "\n".join([
            ".entry async_dual_ex_bad",
            "    [B------:R-:W-:-:S02:EX] FENCE.VIEW.ASYNC.S ;",
            "    [B------:R-:W0:-:S02:EX] UBLKCP.G.S [UR4], [UR6] ;",
            "    [B0-----:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_dex = sa.audit_sass_text(bad_dual_ex).kernels[0]
        self.assertEqual(kr_dex.async_proxy_dual_exempt_hazards, 1)
        self.assertEqual(kr_dex.findings[0].law_id, "ASYNC_PROXY_DUAL_EXEMPT")
        self.assertEqual(kr_dex.findings[0].severity, "error")

        ok_dual_ex_membar = "\n".join([
            ".entry async_dual_ex_membar_ok",
            "    [B------:R-:W-:-:S02:EX] FENCE.VIEW.ASYNC.S ;",
            "    [B------:R-:W-:-:S02:EX] MEMBAR.ALL.CTA ;",
            "    [B------:R-:W0:-:S02:EX] UBLKCP.G.S [UR4], [UR6] ;",
            "    [B0-----:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        self.assertEqual(len(sa.audit_sass_text(ok_dual_ex_membar).kernels[0].findings), 0)

        # Single-EXEMPT (f0_uEX or fEX_u0) is 0/444 safe; frozen BAR.SYNC [EX] fails!
        ok_single_ex = "\n".join([
            ".entry async_single_ex_ok",
            "    [B------:R-:W-:-:S02:EX] FENCE.VIEW.ASYNC.S ;",
            "    [B------:R-:W0:-:S02] UBLKCP.G.S [UR4], [UR6] ;",
            "    [B0-----:R-:W-:-:S02] FENCE.VIEW.ASYNC.S ;",
            "    [B------:R-:W1:-:S02:EX] UBLKCP.G.S [UR4], [UR6] ;",
            "    [B-1----:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        self.assertEqual(len(sa.audit_sass_text(ok_single_ex).kernels[0].findings), 0)

        bad_bar_frozen_ex = "\n".join([
            ".entry bar_frozen_ex_bad",
            "    [B------:R-:W-:-:S06] BAR.SYNC 0x1 [EX] ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        self.assertEqual(sa.audit_sass_text(bad_bar_frozen_ex).kernels[0].bar_exempt_clobber_hazards, 1)

        # 4. Unified LDG+TLD/TLD4/SULD SBx & FIRST_N 53 -> 54 cross-barrier freeze
        sb55_tmu_bad = (
            [".entry sb55_tmu_bad"]
            + [f"    [B------:R-:W5:-:S02] TLD4.B.LZ.P R8, R4, 0x0, 0x0 ;" for _ in range(30)]
            + [f"    [B------:R-:W5:-:S02] SULD.D.BA.2D.STRONG.SM.IGN R12, [R14], 0x0 ;" for _ in range(25)]
            + ["    [B-----5:R-:W-:-:S05] EXIT ;", ".endentry"]
        )
        kr_55t = sa.audit_sass_text("\n".join(sb55_tmu_bad)).kernels[0]
        self.assertEqual(kr_55t.sb_overflow_54_hazards, 1)
        self.assertEqual(kr_55t.findings[0].law_id, "SB_CAPACITY_OVERFLOW_54")
        sb_first54_bad = (
            [".entry sb_first54_cross_bad"]
            + [f"    [B------:R-:W5:-:S02] LDG.E.64 R4, [R2.64+0x{i*8:x}] ;" for i in range(27)]
            + [f"    [B------:R-:W5:-:S02] TLD.LZ.P R8, R4, 0x0, 0x0 ;" for _ in range(27)]
            + [
                "    [B------:R-:W4:-:S02] SULD.D.BA.2D.STRONG.SM.IGN R12, [R14], 0x0 ;",
                "    [B----45:R-:W-:-:S05] EXIT ;",
                ".endentry",
            ]
        )
        kr_fn = sa.audit_sass_text("\n".join(sb_first54_bad)).kernels[0]
        self.assertEqual(kr_fn.sb_first_n_53_freezes, 1)
        self.assertEqual(kr_fn.findings[0].law_id, "SB_FIRST_N_53_CROSS_BARRIER_FREEZE")
        self.assertEqual(kr_fn.findings[0].severity, "error")

        sb_first53_ok = (
            [".entry sb_first53_cross_ok"]
            + [f"    [B------:R-:W5:-:S02] LDG.E.64 R4, [R2.64+0x{i*8:x}] ;" for i in range(27)]
            + [f"    [B------:R-:W5:-:S02] TLD.LZ.P R8, R4, 0x0, 0x0 ;" for _ in range(26)]
            + [
                "    [B------:R-:W4:-:S02] SULD.D.BA.2D.STRONG.SM.IGN R12, [R14], 0x0 ;",
                "    [B----45:R-:W-:-:S05] EXIT ;",
                ".endentry",
            ]
        )
        self.assertEqual(len(sa.audit_sass_text("\n".join(sb_first53_ok)).kernels[0].findings), 0)

        # 5. SUST_TO_TLD_STALE_L1 (CCTL.IVALL-immune; SULD clean!)
        bad_sust = "\n".join([
            ".entry sust_to_tld_stale_bad",
            "    [B------:R0:W-:-:S02] SUST.D.BA.2D.STRONG.SM.IGN [R4], R6, 0x0 ;",
            "    [B------:R-:W-:-:S04] MEMBAR.SC.GPU ;",
            "    [B------:R-:W-:-:S04] CCTL.IVALL ;",
            "    [B------:R-:W1:-:S02] TLD.LZ.P R8, R4, 0x0, 0x0 ;",
            "    [B-1----:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_st = sa.audit_sass_text(bad_sust).kernels[0]
        self.assertEqual(kr_st.sust_to_tld_stale_l1_hazards, 1)
        self.assertEqual(kr_st.findings[0].law_id, "SUST_TO_TLD_STALE_L1")
        self.assertEqual(kr_st.findings[0].severity, "error")
        self.assertIn("CCTL.IVALL", kr_st.findings[0].message)

        ok_sust_suld = bad_sust.replace(
            "TLD.LZ.P R8, R4, 0x0, 0x0", "SULD.D.BA.2D.STRONG.SM.IGN R8, [R4], 0x0"
        )
        self.assertEqual(len(sa.audit_sass_text(ok_sust_suld).kernels[0].findings), 0)

        ok_sust_kernel_boundary = "\n".join([
            ".entry sust_writer_kernel",
            "    [B------:R0:W-:-:S02] SUST.D.BA.2D.STRONG.SM.IGN [R4], R6, 0x0 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
            ".entry tld_reader_kernel",
            "    [B------:R-:W1:-:S02] TLD.LZ.P R8, R4, 0x0, 0x0 ;",
            "    [B-1----:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        self.assertEqual(sa.audit_sass_text(ok_sust_kernel_boundary).total_findings, 0)

        # 6. P0_CARRY_IADD3_IMAD_X_S05: IADD3 -> IMAD.X < 5 FAILS at S04; IADD3 -> IADD3.X < 4 FAILS at S03
        bad_imad_x = "\n".join([
            ".entry carry_iadd3_imad_x_s04_bad",
            "    [B------:R-:W-:-:S04] IADD3 R4, P0, R2, R3, RZ ;",
            "    [B------:R-:W-:-:S02] IMAD.X R6, R5, 0x1, R7, P0 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_cx = sa.audit_sass_text(bad_imad_x).kernels[0]
        self.assertEqual(kr_cx.p0_carry_stall_hazards, 1)
        self.assertEqual(kr_cx.findings[0].law_id, "P0_CARRY_IADD3_IMAD_X_S05")
        self.assertEqual(kr_cx.findings[0].severity, "error")

        self.assertEqual(len(sa.audit_sass_text(bad_imad_x.replace("S04", "S05")).kernels[0].findings), 0)

        bad_iadd3_x = "\n".join([
            ".entry carry_iadd3_x_s03_bad",
            "    [B------:R-:W-:-:S03] IADD3.X R4, P0, R2, R3, RZ, P1, !PT ;",
            "    [B------:R-:W-:-:S02] IADD3.X R6, R5, R7, RZ, P0, !PT ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_ix = sa.audit_sass_text(bad_iadd3_x).kernels[0]
        self.assertEqual(kr_ix.p0_carry_stall_hazards, 1)
        self.assertEqual(kr_ix.findings[0].law_id, "P0_CARRY_IADD3_IMAD_X_S05")
        self.assertEqual(len(sa.audit_sass_text(bad_iadd3_x.replace("S03", "S04")).kernels[0].findings), 0)

        # 7. IMAD_HI_ODD_RC_TRAP715 & IMAD_WIDE_RDHI_S04
        bad_imad_hi = "\n".join([
            ".entry imad_hi_odd_rc_bad",
            "    [B------:R-:W-:-:S04] IMAD.HI.U32 R4, R2, R3, R7 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_hi = sa.audit_sass_text(bad_imad_hi).kernels[0]
        self.assertEqual(kr_hi.imad_hi_odd_rc_traps, 1)
        self.assertEqual(kr_hi.findings[0].law_id, "IMAD_HI_ODD_RC_TRAP715")
        self.assertEqual(kr_hi.findings[0].severity, "error")

        for good_rc in ("R6", "RZ"):
            self.assertEqual(
                len(sa.audit_sass_text(bad_imad_hi.replace("R7", good_rc)).kernels[0].findings), 0
            )

        bad_wide_rdhi = "\n".join([
            ".entry imad_wide_rdhi_s03_bad",
            "    [B------:R-:W-:-:S03] IMAD.WIDE.U32 R8, R2, R3, R4 ;",
            "    [B------:R-:W-:-:S04] IMAD.WIDE.U32 R12, R9, R2, R10 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_wh = sa.audit_sass_text(bad_wide_rdhi).kernels[0]
        self.assertEqual(kr_wh.imad_wide_rdhi_s04_hazards, 1)
        self.assertEqual(kr_wh.findings[0].law_id, "IMAD_WIDE_RDHI_S04")
        self.assertEqual(kr_wh.findings[0].severity, "error")

        bad_wide_rdhi_rb = bad_wide_rdhi.replace("R12, R9, R2, R10", "R12, R2, R9, R10")
        self.assertEqual(sa.audit_sass_text(bad_wide_rdhi_rb).kernels[0].imad_wide_rdhi_s04_hazards, 1)

        # S04 passes; Rd->Rc (S01) and Rd_lo->Ra (S01) pass!
        self.assertEqual(
            len(sa.audit_sass_text(bad_wide_rdhi.replace("S03", "S04")).kernels[0].findings), 0
        )
        ok_wide_acc_and_lo = "\n".join([
            ".entry imad_wide_acc_lo_s01_ok",
            "    [B------:R-:W-:-:S01] IMAD.WIDE.U32 R8, R2, R3, R8 ;",
            "    [B------:R-:W-:-:S01] IMAD.WIDE.U32 R12, R8, R3, R10 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        self.assertEqual(len(sa.audit_sass_text(ok_wide_acc_and_lo).kernels[0].findings), 0)

        # 8. P1 advisories: UDP_BITOPS_OFFLOAD_ADVISORY & DFMA_PADDED_STATIC_NOP_ADVISORY
        adv_sfu_dfma = "\n".join([
            ".entry rd14_p1_advisories",
            "    [B------:R-:W0:-:S04] POPC R4, R2 ;",
            "    [B0-----:R-:W1:-:S04] DFMA R6, R8, R10, R12 ;",
            "    [B------:R-:W-:-:S15] NOP ;",
            "    [B------:R-:W-:-:S15] NOP ;",
            "    [B------:R-:W-:-:S15] NOP ;",
            "    [B------:R-:W-:-:S15] NOP ;",
            "    [B-1----:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_adv = sa.audit_sass_text(adv_sfu_dfma).kernels[0]
        adv_laws = {f.law_id: f.severity for f in kr_adv.findings}
        self.assertEqual(kr_adv.sfu_bitops_ops, 1)
        self.assertEqual(kr_adv.dfma_padded_ops, 1)
        self.assertEqual(adv_laws.get("UDP_BITOPS_OFFLOAD_ADVISORY"), "info")
        self.assertEqual(adv_laws.get("DFMA_PADDED_STATIC_NOP_ADVISORY"), "info")

        clean_udp_dfma = "\n".join([
            ".entry rd14_clean_udp_unpadded_dfma",
            "    [B------:R-:W-:-:S04] UPOPC UR4, UR2 ;",
            "    [B------:R-:W0:-:S02] DFMA R6, R8, R10, R12 ;",
            "    [B0-----:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        kr_cln = sa.audit_sass_text(clean_udp_dfma).kernels[0]
        self.assertEqual(kr_cln.udp_bitops_ops, 1)
        self.assertEqual(kr_cln.dfma_padded_ops, 0)
        self.assertEqual(len(kr_cln.findings), 0)


class TestTcgen05Formats(unittest.TestCase):
    """Validates B300 tcgen05 runtime idesc bitfields, E3M4 clamp, and NVINT4 guardrails."""

    def test_idesc_bit_exact_matches_b300_silicon_constants(self) -> None:
        # Cross-checked against live B300 tcgen05_formats.cuh execution
        expected = {
            "mxfp8": 0x08C00000,
            "mx_e3m4": 0x08C00900,
            "mix_fp8_e3m4_e4m3": 0x08C00100,
            "nvfp4": 0x08400480,
            "nvint4": 0x08400000,
            "mix_fp4_e0m3_e2m1": 0x08400400,
            "mxfp4_k64": 0x08C00480,
            "mxfp4_k96": 0x88C00480,
            "w6a8_e2m3_e3m4": 0x08C00980,  # af=3 (E2M3), bf=2 (E3M4), sf=1 (UE8M0), M=128, N=256
            "w4a8_e2m1_e3m4": 0x08C00A80,  # af=5 (E2M1), bf=2 (E3M4), sf=1 (UE8M0), M=128, N=256
            "w4a8_e2m1_e4m3": 0x08C00280,  # af=5 (E2M1), bf=0 (E4M3), sf=1 (UE8M0), M=128, N=256
        }
        for name, want_idesc in expected.items():
            sel = tf.resolve_tcgen05_format(name, m_tile=128, n_tile=256, compute_capability=(10, 3))
            self.assertTrue(sel.enabled, f"{name} should be enabled on sm_103a")
            self.assertEqual(sel.idesc, want_idesc, f"idesc mismatch for {name}: 0x{sel.idesc:08x}")

    def test_default_off_and_fail_closed_non_b300(self) -> None:
        sel_def = tf.resolve_tcgen05_format(None, default_format="mxfp8", compute_capability=(10, 3), env={})
        self.assertFalse(sel_def.enabled)
        self.assertEqual(sel_def.spec.name, "mxfp8")
        self.assertEqual(sel_def.idesc, 0x08C00000)

        sel_env = tf.resolve_tcgen05_format(
            None,
            default_format="mxfp8",
            compute_capability=(10, 3),
            env={tf.ENV_B300_TCGEN05_FORMAT: "mx_e3m4"},
        )
        self.assertTrue(sel_env.enabled)
        self.assertEqual(sel_env.spec.name, "mx_e3m4")
        self.assertEqual(sel_env.idesc, 0x08C00900)

        # Non-sm_103a falls back cleanly to official default
        sel_sm120 = tf.resolve_tcgen05_format(
            "mx_e3m4", default_format="mxfp8", compute_capability=(12, 0)
        )
        self.assertFalse(sel_sm120.enabled)
        self.assertEqual(sel_sm120.spec.name, "mxfp8")

    def test_illegal_e0m3_block32_and_invalid_ksize_rejected(self) -> None:
        # E0M3 with block32 traps CUDA 715 on silicon -> must raise ValueError
        with self.assertRaises(ValueError):
            tf.build_tcgen05_block_scale_idesc(
                a_format=tf.TCGEN05_FP4_E0M3,
                b_format=tf.TCGEN05_FP4_E0M3,
                sf_format=tf.TCGEN05_SF_UE8M0,
                m_tile=128,
                n_tile=128,
                mma_kind="mxf4.block_scale.block32",
            )
        # k_size=1 requires mxf4.block_scale.block32 and sfa_id=sfb_id=0
        with self.assertRaises(ValueError):
            tf.build_tcgen05_block_scale_idesc(
                a_format=tf.TCGEN05_FP4_E2M1,
                b_format=tf.TCGEN05_FP4_E2M1,
                sf_format=tf.TCGEN05_SF_UE4M3,
                m_tile=128,
                n_tile=128,
                mma_kind="mxf4nvf4.block_scale.block16",
                k_size=1,
            )

    def test_e3m4_mandatory_clamp_never_emits_nan_and_exact_lut(self) -> None:
        # Hardware silicon proof: 0x7F and 0xFF are NaN; 0x7E = +30.0, 0xFE = -30.0
        self.assertTrue(math.isnan(tf.decode_e3m4(0x7F)))
        self.assertTrue(math.isnan(tf.decode_e3m4(0xFF)))
        self.assertEqual(tf.decode_e3m4(0x7E), 30.0)
        self.assertEqual(tf.decode_e3m4(0xFE), -30.0)
        self.assertEqual(tf.decode_e3m4(0x3C), 1.75)

        for x in (-1e6, -31.0, -30.5, -30.0, -0.0, 0.0, 0.25, 1.75, 29.9, 30.0, 30.5, 31.0, 1e6, float("nan")):
            code = tf.encode_e3m4_rn(x)
            self.assertNotIn(code, (0x7F, 0xFF), f"encode_e3m4_rn({x}) emitted NaN code 0x{code:02x}")
            self.assertFalse(math.isnan(tf.decode_e3m4(code)))

        self.assertEqual(tf.encode_e3m4_rn(31.0), 0x7E)
        self.assertEqual(tf.encode_e3m4_rn(-31.0), 0xFE)

    def test_e2m3_6bit_roundtrip_all_64_codes(self) -> None:
        for c in range(64):
            v = tf.decode_e2m3(c)
            self.assertFalse(math.isnan(v))
            if c != 0x20:  # -0 canonicalizes to +0
                self.assertEqual(tf.encode_e2m3_rn(v), c)
        self.assertEqual(tf.decode_e2m3(0x1F), 7.5)
        self.assertEqual(tf.decode_e2m3(0x3F), -7.5)
        self.assertEqual(tf.encode_e2m3_rn(99.0), 0x1F)
        self.assertEqual(tf.encode_e2m3_rn(-99.0), 0x3F)
        self.assertEqual(tf.B300_TMA_16U6_TILE_128X128_TX_BYTES, 12288)

    def test_e0m3_and_e2m1_roundtrip_16_nibbles(self) -> None:
        for nib in range(16):
            v0 = tf.decode_e0m3(nib)
            if nib != 8:  # -0 canonicalizes to +0
                self.assertEqual(tf.encode_e0m3_rn(v0), nib)
            v2 = tf.decode_e2m1(nib)
            if nib != 8:
                self.assertEqual(tf.encode_e2m1_rn(v2), nib)
        self.assertEqual(tf.encode_e0m3_rn(99.0), 0x7)
        self.assertEqual(tf.encode_e0m3_rn(-99.0), 0xF)

    def test_tcgen05_sparse_idesc_bit2_guard(self) -> None:
        # sparse=True MUST set bit 2 (0x4, sparsity_enable)
        dense_idesc = tf.build_tcgen05_block_scale_idesc(
            a_format=tf.TCGEN05_FP8_E4M3,
            b_format=tf.TCGEN05_FP8_E4M3,
            sf_format=tf.TCGEN05_SF_UE8M0,
            m_tile=128,
            n_tile=256,
            sparse=False,
        )
        sparse_idesc = tf.build_tcgen05_block_scale_idesc(
            a_format=tf.TCGEN05_FP8_E4M3,
            b_format=tf.TCGEN05_FP8_E4M3,
            sf_format=tf.TCGEN05_SF_UE8M0,
            m_tile=128,
            n_tile=256,
            sparse=True,
        )
        helper_sparse = tf.make_tcgen05_sparse_idesc(
            a_format=tf.TCGEN05_FP8_E4M3,
            b_format=tf.TCGEN05_FP8_E4M3,
            sf_format=tf.TCGEN05_SF_UE8M0,
            m_tile=128,
            n_tile=256,
        )
        self.assertEqual(dense_idesc & tf.TCGEN05_IDESC_SPARSE_MASK, 0)
        self.assertEqual(sparse_idesc & tf.TCGEN05_IDESC_SPARSE_MASK, 0x4)
        self.assertEqual(sparse_idesc, dense_idesc | 0x4)
        self.assertEqual(helper_sparse, sparse_idesc)

        # resolve_tcgen05_format(..., sparse=True) sets bit 2 = 1
        sel_sp = tf.resolve_tcgen05_format(
            "mxfp8", m_tile=128, n_tile=256, sparse=True, compute_capability=(10, 3)
        )
        self.assertEqual(sel_sp.idesc & 0x4, 0x4)

        # Validator accepts matching polarity and rejects bit-2 mismatch fail-closed
        self.assertEqual(tf.validate_tcgen05_sparse_idesc(sparse_idesc, sparse=True), sparse_idesc)
        self.assertEqual(tf.validate_tcgen05_sparse_idesc(dense_idesc, sparse=False), dense_idesc)

        with self.assertRaises(ValueError):
            tf.validate_tcgen05_sparse_idesc(dense_idesc, sparse=True)
        with self.assertRaises(ValueError):
            tf.validate_tcgen05_sparse_idesc(sparse_idesc & ~0x4, sparse=True)
        with self.assertRaises(ValueError):
            tf.validate_tcgen05_sparse_idesc(sparse_idesc, sparse=False)

        # C++ header mirrors the bit-2 constant and fail-closed validators
        cuh_text = (_THIS_DIR / "sm103a_microarch" / "tcgen05_formats.cuh").read_text(encoding="utf-8")
        for sym in (
            "kTcgen05IdescSparseMask",
            "is_valid_tcgen05_sparse_idesc",
            "validate_tcgen05_sparse_idesc_ct",
            "assert_tcgen05_sparse_idesc",
            "make_tcgen05_sparse_block_scale_idesc",
            "kTcgen05Mxf8E2M1",
            "kTma16U4Tile128x128TxBytes",
            "kW4A8E2M1xE3M4",
            "kW4A8E2M1xE4M3",
            "is_rlvr_cross_arch_deterministic",
            "encode_ue8m0_e2m1_mse_block32",
        ):
            self.assertIn(sym, cuh_text)

    def test_w4a8_mse_quantizer_beats_rtn_and_packs_exact_nibbles(self) -> None:
        self.assertEqual(tf.TCGEN05_MXF8_E2M1, 5)
        self.assertEqual(tf.B300_TMA_16U4_TILE_128X128_TX_BYTES, 8192)

        # Leptokurtic block with 1 outlier slightly above 3.0 -> amax-ceil RTN wastes half the E2M1 grid,
        # while MSE-optimal UE8M0 drops exponent by 1 and strictly lowers squared error!
        blk = [3.15] + [0.18 * ((-1) ** i) * (1.0 + (i % 5) * 0.25) for i in range(31)]
        res = tf.quantize_w4a8_e2m1_mse_block32(blk)
        self.assertEqual(len(res.nibbles), 32)
        self.assertEqual(len(res.packed_bytes), 16)
        self.assertEqual(len(res.ue8m0_scales), 1)
        self.assertLess(res.mse, res.rtn_mse)

        # Verify bit-exact 2-nibbles-per-byte packing (lo = even k, hi = odd k)
        for i in range(16):
            b = res.packed_bytes[i]
            self.assertEqual(b & 0xF, res.nibbles[2 * i])
            self.assertEqual((b >> 4) & 0xF, res.nibbles[2 * i + 1])

        # Zero block -> scale 127, all zeros
        res_z = tf.quantize_w4a8_e2m1_mse_block32([0.0] * 32)
        self.assertEqual(res_z.ue8m0_scales, (127,))
        self.assertEqual(res_z.packed_bytes, bytes(16))
        self.assertEqual(res_z.mse, 0.0)

        # Invalid length rejected fail-closed
        with self.assertRaises(ValueError):
            tf.quantize_w4a8_e2m1_mse_block32([1.0] * 16)

    def test_rlvr_cross_arch_determinism_validator_and_det_header(self) -> None:
        # Certified 0-ULP formats pass with split_k=1 and k_size_bit=0/None
        for name, want_k in (
            ("bf16", 16),
            ("mxfp8", 32),
            ("mx_e3m4", 32),
            ("w4a8_e2m1_e3m4", 32),
            ("w4a8_e2m1_e4m3", 32),
            ("nvfp4", 64),
            ("mxfp4_k64", 64),
        ):
            v = tf.validate_rlvr_cross_arch_determinism(name, split_k=1, k_size_bit=0)
            self.assertTrue(v.certified_zero_ulp)
            self.assertEqual(v.split_k, 1)
            self.assertEqual(v.k_size_bit, 0)
            self.assertEqual(v.k_atom, want_k)
            self.assertIn("A_COLLECTOR", v.b300_modes)

        # Hard-reject Split-K != 1
        for bad_sk in (0, 2, 4, True):
            with self.assertRaises(ValueError):
                tf.validate_rlvr_cross_arch_determinism("bf16", split_k=bad_sk)  # type: ignore[arg-type]

        # Hard-reject mxfp4_k96 and k_size_bit == 1 (19.92% / 204 of 1,024 divergence!)
        with self.assertRaises(ValueError) as ctx_k96:
            tf.validate_rlvr_cross_arch_determinism("mxfp4_k96", split_k=1)
        self.assertIn("19.92%", str(ctx_k96.exception))

        with self.assertRaises(ValueError):
            tf.validate_rlvr_cross_arch_determinism("mxfp4_k64", split_k=1, k_size_bit=1)

        with self.assertRaises(ValueError):
            tf.validate_rlvr_cross_arch_determinism("unknown_fmt", split_k=1)

        # Verify standalone det_rlvr_gemm.cuh header exists and defines both arch kernels
        det_hdr = (_THIS_DIR / "sm103a_microarch" / "det_rlvr_gemm.cuh").read_text(encoding="utf-8")
        for sym in (
            "DetRlvrFormat",
            "det_rlvr_gemm_sm103a_kernel",
            "det_rlvr_gemm_sm120a_kernel",
            "launch_det_rlvr_gemm_sm103a",
            "launch_det_rlvr_gemm_sm120a",
        ):
            self.assertIn(sym, det_hdr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
