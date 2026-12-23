#!/usr/bin/env python3
"""CPU-only unit tests for B300 W4A8 UBLKRED and 512 B Sparse MLA TMA GATHER4 promotion headers.

Verifies:
  1. Strict default-OFF opt-in gates (`VLLM_MOET_B300_W4A8_UBLKRED`, `VLLM_MOET_B300_MLA_TMA_GATHER4`).
  2. Fail-closed W4A8 shape admission policy (`>= 128 MiB` FP8 weight floor: admits `18944x8192` &
     `18944x16384`; explicitly rejects `<= 64 MiB` `8192x8192`, misaligned shapes, `M > 32`, non-B300).
  3. Strict `512 B` Sparse MLA TMA GATHER4 gate (`< 512 B` falls back to `LDG+STS`, `>= 512 B` on
     `sm_103a` selects `4-stage L2_256B TMA GATHER4`).
  4. Static RD7 #025 source compliance on both `.cuh` headers (`tcgen05.fence::{before,after}_thread_sync`,
     `: "memory"` / `::: "memory"` clobbers on every inline `asm volatile`, `fence.proxy.async.shared::cta`
     before `cp.reduce.async.bulk...bf16` / `cp.async.bulk.global`, zero `16dp256b` cliff ops).
  5. `sass_audit_sm103a.py` compliance (clean W4A8 UBLKRED & MLA GATHER4 SASS has 0 P0 errors;
     missing `FENCE.VIEW.ASYNC.S` or hoisted `SYNCS.ARRIVE` above `STTM` fails P0 audit).
"""
from __future__ import annotations

from pathlib import Path
import re
import sys
import unittest

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from sm103a_microarch import sass_audit_sm103a as sa  # noqa: E402
from sm103a_microarch import w4a8_mla_policy as pol  # noqa: E402

_MICROARCH_DIR = _THIS_DIR / "sm103a_microarch"
_W4A8_HDR = _MICROARCH_DIR / "w4a8_2cta_ublkred_sm103a.cuh"
_W4A8_BENCH = _MICROARCH_DIR / "bench_w4a8_ublkred_sm103a.cu"
_MLA_HDR = _MICROARCH_DIR / "mla_tma_gather4_512b_sm103a.cuh"
_MLA_BENCH = _MICROARCH_DIR / "bench_mla_gather4_512b_sm103a.cu"

_ASM_BLOCK_RE = re.compile(r"\basm\s+volatile\s*\((.*?)\)\s*;", re.DOTALL)


class TestW4A8UblkredShapeAdmissionPolicyCPU(unittest.TestCase):
    def test_default_off_unless_explicitly_opted_in(self) -> None:
        dec = pol.decide_w4a8_ublkred_admission(n_out=18944, k_dim=16384, m_act=32, sm_arch=103, env={})
        self.assertFalse(dec.enabled)
        self.assertIn("disabled_by_default", dec.reason)
        self.assertEqual(dec.persist_clusters, 0)

    def test_admits_wide_projections_and_rejects_small_8192_square(self) -> None:
        opt_in = {pol.ENV_B300_W4A8_UBLKRED: "1"}

        # Admitted: 18944 x 8192 (148 MiB >= 128 MiB) and 18944 x 16384 (296 MiB >= 128 MiB)
        for n_out, k_dim in ((18944, 8192), (18944, 16384)):
            for m_act in (1, 4, 8, 16, 32):
                dec = pol.decide_w4a8_ublkred_admission(
                    n_out=n_out, k_dim=k_dim, m_act=m_act, sm_arch=103, env=opt_in
                )
                self.assertTrue(dec.enabled, f"{n_out}x{k_dim} M={m_act}: {dec.reason}")
                self.assertEqual(dec.reason, "ok_sm103a_w4a8_2cta_ublkred")
                self.assertGreaterEqual(dec.fp8_weight_bytes, pol.B300_W4A8_UBLKRED_MIN_FP8_WEIGHT_BYTES)
                self.assertLess(dec.w4a8_total_bytes / dec.fp8_total_bytes, 0.52)
                self.assertGreater(dec.persist_clusters, 0)

        # Explicitly rejected: small <= 64 MiB standalone linear (8192 x 8192 = 64 MiB < 128 MiB)
        for m_act in (1, 16, 32):
            dec_small = pol.decide_w4a8_ublkred_admission(
                n_out=8192, k_dim=8192, m_act=m_act, sm_arch=103, env=opt_in
            )
            self.assertFalse(dec_small.enabled)
            self.assertIn("rejected_small_weight_matrix", dec_small.reason)
            self.assertEqual(dec_small.fp8_weight_bytes, 64 * 1024 * 1024)

        # Boundary check: 16384 x 8192 = 128 MiB exact -> admitted; 16128 x 8192 = 126 MiB -> rejected
        self.assertTrue(
            pol.decide_w4a8_ublkred_admission(n_out=16384, k_dim=8192, m_act=16, sm_arch=103, env=opt_in).enabled
        )
        self.assertFalse(
            pol.decide_w4a8_ublkred_admission(n_out=16128, k_dim=8192, m_act=16, sm_arch=103, env=opt_in).enabled
        )

    def test_rejects_non_b300_unaligned_and_out_of_range_batch(self) -> None:
        opt_in = {pol.ENV_B300_W4A8_UBLKRED: "1"}
        for bad_arch in (90, 100, 120):
            dec = pol.decide_w4a8_ublkred_admission(
                n_out=18944, k_dim=16384, m_act=32, sm_arch=bad_arch, env=opt_in
            )
            self.assertFalse(dec.enabled)
            self.assertIn("unsupported_arch", dec.reason)

        dec_align = pol.decide_w4a8_ublkred_admission(
            n_out=18944 + 128, k_dim=16384, m_act=32, sm_arch=103, env=opt_in
        )
        self.assertFalse(dec_align.enabled)
        self.assertIn("unaligned_shape", dec_align.reason)

        for bad_m in (0, 33, 64):
            dec_m = pol.decide_w4a8_ublkred_admission(
                n_out=18944, k_dim=16384, m_act=bad_m, sm_arch=103, env=opt_in
            )
            self.assertFalse(dec_m.enabled)
            self.assertIn("batch_out_of_range", dec_m.reason)


class TestMlaTmaGather4GateCPU(unittest.TestCase):
    def test_default_off_and_rd13_b300_gather4_policy_with_ldg_sts_fallback(self) -> None:
        dec_off = pol.decide_mla_tma_gather4(row_bytes=512, sm_arch=103, env={})
        self.assertFalse(dec_off.enabled)
        self.assertEqual(dec_off.backend, "ldg_sts_fallback")
        self.assertIn("disabled_by_default", dec_off.reason)

        opt_in = {pol.ENV_B300_MLA_TMA_GATHER4: "1"}

        # RD13 HH-B300-1a: 32 B & 64 B select B300 GATHER4_L2_64B shrink inversion (-22.4% pJ/B @ 32B, #1 @ 64B)
        for narrow_l64 in (32, 64):
            dec_l64 = pol.decide_mla_tma_gather4(row_bytes=narrow_l64, sm_arch=103, env=opt_in)
            self.assertTrue(dec_l64.enabled)
            self.assertEqual(dec_l64.backend, "tma_gather4_l2_64b")

        # RD13: 128 B uses GATHER4_NONE (forbids L2_256B's -24.1% collapse even if prefer_l2_256b=True!)
        dec_128 = pol.decide_mla_tma_gather4(
            row_bytes=128, sm_arch=103, prefer_l2_256b=True, env=opt_in
        )
        self.assertTrue(dec_128.enabled)
        self.assertEqual(dec_128.backend, "tma_gather4_l2_none")

        # >= 256 B (256, 384, 512, 1024 B) on sm_103a -> NONE by default (Cold-HBM3e), L2_256B only when opted in
        for wide in (256, 384, 512, 1024):
            dec_wide = pol.decide_mla_tma_gather4(row_bytes=wide, sm_arch=103, env=opt_in)
            self.assertTrue(dec_wide.enabled)
            self.assertEqual(dec_wide.backend, "tma_gather4_l2_none")
            dec_wide_256 = pol.decide_mla_tma_gather4(
                row_bytes=wide, sm_arch=103, prefer_l2_256b=True, env=opt_in
            )
            self.assertTrue(dec_wide_256.enabled)
            self.assertEqual(dec_wide_256.backend, "tma_gather4_l2_256b")

        # Unaligned/unsupported row widths fall back cleanly to LDG+STS
        for odd_w in (16, 48, 96, 192, 496):
            dec_fb = pol.decide_mla_tma_gather4(row_bytes=odd_w, sm_arch=103, env=opt_in)
            self.assertFalse(dec_fb.enabled)
            self.assertEqual(dec_fb.backend, "ldg_sts_fallback")

        # Non-B300 (including SM120 where 32 B L2::64B inflates +5.77% pJ/B!) falls back to LDG+STS
        for other_arch in (100, 120):
            dec_other = pol.decide_mla_tma_gather4(row_bytes=64, sm_arch=other_arch, env=opt_in)
            self.assertFalse(dec_other.enabled)
            self.assertEqual(dec_other.backend, "ldg_sts_fallback")

        for bad_row in (0, -512, 20, 500):
            dec_bad = pol.decide_mla_tma_gather4(row_bytes=bad_row, sm_arch=103, env=opt_in)
            self.assertFalse(dec_bad.enabled)
            self.assertEqual(dec_bad.backend, "rejected_invalid")


class TestStaticHeaderRd7AndSassAuditComplianceCPU(unittest.TestCase):
    def test_headers_and_harnesses_exist_and_constants_match(self) -> None:
        for path in (_W4A8_HDR, _W4A8_BENCH, _MLA_HDR, _MLA_BENCH):
            self.assertTrue(path.is_file(), f"missing {path}")

        w4_src = _W4A8_HDR.read_text(encoding="utf-8")
        self.assertIn("kB300W4A8UblkredMinFp8WeightBytes = 128ULL * 1024ULL * 1024ULL", w4_src)
        self.assertIn("CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B", w4_src)
        self.assertIn("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.bf16", w4_src)
        self.assertIn("tcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale", w4_src)
        self.assertIn("tcgen05.fence::before_thread_sync;", w4_src)
        self.assertIn("tcgen05.fence::after_thread_sync;", w4_src)
        self.assertIn("fence.proxy.async.shared::cta;", w4_src)
        self.assertIn("barrier.cluster.arrive.relaxed.aligned;", w4_src)
        self.assertNotIn("16dp256b", w4_src)
        self.assertNotIn("16x256b", w4_src)

        mla_src = _MLA_HDR.read_text(encoding="utf-8")
        self.assertIn("kB300TmaGather4MinRowBytes", mla_src)
        self.assertIn("kB300MlaGather4Stages = 4", mla_src)
        self.assertIn("CU_TENSOR_MAP_L2_PROMOTION_L2_64B", mla_src)
        self.assertIn("CU_TENSOR_MAP_L2_PROMOTION_NONE", mla_src)
        self.assertIn("CU_TENSOR_MAP_L2_PROMOTION_L2_256B", mla_src)
        self.assertIn("kBlackwellMbarExpectTxLimit", mla_src)
        self.assertIn("bdim[1] != 1u", mla_src)
        self.assertIn("cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4", mla_src)
        self.assertIn("fence.proxy.async.shared::cta;", mla_src)

    def test_every_inline_asm_block_has_memory_clobber(self) -> None:
        for hdr in (_W4A8_HDR, _MLA_HDR):
            src = hdr.read_text(encoding="utf-8")
            blocks = _ASM_BLOCK_RE.findall(src)
            self.assertGreater(len(blocks), 5, f"expected asm volatile blocks in {hdr.name}")
            for idx, blk in enumerate(blocks):
                self.assertIn(
                    '"memory"',
                    blk,
                    f"{hdr.name} asm volatile block #{idx} missing memory clobber:\n{blk[:200]}",
                )

    def test_sass_audit_sm103a_clean_and_negative_p0_gates(self) -> None:
        clean_w4a8_mla_sass = "\n".join([
            ".entry w4a8_2cta_ublkred_clean",
            "    [B------:R-:W0:-:S02] STTM.x1 tmem[UR4], R2 ;",
            "    [B0-----:R-:W-:-:S01] NOP ;",
            "    [B------:R-:W-:-:S02] SYNCS.ARRIVE.TRANS64.A1T0 [UR8] ;",
            "    [B------:R-:W1:-:S02] LDTM.32x32b.x32 R4, tmem[UR6] ;",
            "    [B1-----:R-:W-:-:S02] STS.64 [R0], R4 ;",
            "    [B------:R-:W2:-:S02] FENCE.VIEW.ASYNC.S ;",
            "    [B2-----:R-:W-:-:S08] BAR.SYNC.DEFER_BLOCKING 0x1, 0x80 ;",
            "    [B------:R-:W-:-:S02] MEMBAR.SC.CTA ;",
            "    [B------:R-:W-:-:S02] UBLKRED.G.S.ADD.BF16.RN [UR10], [UR12], UR14 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
            ".entry mla_gather4_512b_clean",
            "    [B------:R-:W-:-:S02] UTMALDG.2D.GATHER4 [UR4], desc[UR6], UR8 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        rep_clean = sa.audit_sass_text(clean_w4a8_mla_sass, source="clean_w4a8_mla.sass")
        self.assertEqual(rep_clean.total_errors, 0, rep_clean.to_dict())

        # Negative P0 check 1: hoisted SYNCS.ARRIVE above trailing STTM (#025 Law 24)
        bad_hoist = "\n".join([
            ".entry bad_sttm_hoist",
            "    [B------:R-:W0:-:S02] STTM.x1 tmem[UR4], R2 ;",
            "    [B------:R-:W-:-:S02] SYNCS.ARRIVE.TRANS64.A1T0 [UR8] ;",
            "    [B------:R-:W1:-:S02] STTM.x1 tmem[UR6], R3 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        rep_hoist = sa.audit_sass_text(bad_hoist, source="bad_hoist.sass")
        self.assertGreater(rep_hoist.total_errors, 0)
        self.assertTrue(
            any(f.law_id == "STTM_HOISTED_SYNCS_ARRIVE" for f in rep_hoist.kernels[0].findings)
        )

        # Negative P0 check 2: STS -> UTMASTG without FENCE.VIEW.ASYNC.S (#025 Law 23)
        bad_fence = "\n".join([
            ".entry bad_missing_fence_view",
            "    [B------:R-:W-:-:S02] STS.64 [R0], R4 ;",
            "    [B------:R-:W-:-:S02] MEMBAR.ALL.CTA ;",
            "    [B------:R-:W-:-:S02] UTMASTG.2D [UR4], desc[UR6], UR8 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        rep_fence = sa.audit_sass_text(bad_fence, source="bad_fence.sass")
        self.assertGreater(rep_fence.total_errors, 0)
        self.assertTrue(
            any(f.law_id == "STS_TO_ASYNC_MISSING_FENCE_VIEW" for f in rep_fence.kernels[0].findings)
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
