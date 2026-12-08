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
    """Validates all 5 B300 silicon laws on both cubit-frozen and cuobjdump SASS."""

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
        # Upper word with stall=8 (0x8 << 41 -> nibble10=0, nibble11=1? Check bit math directly!)
        hi_s08_noy = (8 << 41) | (1 << 45)
        hi_s02_y = (2 << 41)
        self.assertEqual(sa.decode_blackwell_ctrl_word(hi_s08_noy), (8, False))
        self.assertEqual(sa.decode_blackwell_ctrl_word(hi_s02_y), (2, True))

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
