#!/usr/bin/env python3
"""CPU-only unit tests for tools/k3_b300/b300_greenctx_gpc.py."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import b300_greenctx_gpc as bg  # noqa: E402


class TestB300GreenCtxAndL2Policy(unittest.TestCase):
    """Validates B300 8-GPC domain map, 40+108/96+52 magic splits, CE L2, L2::64B & TMA rules."""

    def test_148_sm_8_gpc_domain_map_is_complete_and_disjoint(self) -> None:
        all_smids: list[int] = []
        die_counts = {0: 0, 1: 0}
        for gpc_id, (die, smids) in bg.B300_GPC_DOMAINS.items():
            self.assertIn(gpc_id, range(8))
            self.assertIn(die, (0, 1))
            die_counts[die] += len(smids)
            all_smids.extend(smids)
        self.assertEqual(len(all_smids), 148)
        self.assertEqual(sorted(all_smids), list(range(148)))
        self.assertEqual(die_counts, {0: 76, 1: 72})
        self.assertEqual(bg.b300_smid_to_gpc(2), 1)
        self.assertEqual(bg.b300_smid_to_die(2), 0)
        self.assertEqual(bg.b300_smid_to_gpc(0), 0)
        self.assertEqual(bg.b300_smid_to_die(0), 1)
        with self.assertRaises(ValueError):
            bg.b300_smid_to_gpc(148)

    def test_only_40_108_and_96_52_achieve_zero_gpc_fracture(self) -> None:
        zero_leak_splits = []
        for min_cnt in range(8, 144, 8):
            plan = bg.validate_b300_greenctx_split(
                min_cnt, flags=bg.CU_DEV_SM_RESOURCE_SPLIT_MAX_POTENTIAL_CLUSTER_SIZE
            )
            self.assertEqual(plan.primary_sms + plan.remaining_sms, 148)
            if plan.is_zero_leak:
                zero_leak_splits.append((plan.primary_sms, plan.remaining_sms))
                self.assertEqual(plan.fractured_gpcs, ())
                self.assertEqual(plan.estimated_sibling_leak_pct, 0.0)
            else:
                self.assertGreater(len(plan.fractured_gpcs), 0)
                self.assertGreater(plan.estimated_sibling_leak_pct, 0.0)
        self.assertEqual(tuple(zero_leak_splits), bg.B300_ZERO_LEAK_MAGIC_SPLITS)

        # flags=0 fractures GPCs even on 40+108!
        bad_flags = bg.validate_b300_greenctx_split(40, flags=bg.CU_DEV_SM_RESOURCE_SPLIT_DEFAULT)
        self.assertFalse(bad_flags.is_zero_leak)
        self.assertEqual(len(bad_flags.fractured_gpcs), 8)

    def test_opt_in_selector_default_off_snapping_and_fail_closed(self) -> None:
        # Default OFF when env unset
        off = bg.select_b300_zero_leak_split(None, env={})
        self.assertFalse(off.enabled)

        # Env opt-in "40+108" and "96+52"
        p40 = bg.select_b300_zero_leak_split(None, env={bg.ENV_B300_GREENCTX_SPLIT: "40+108"})
        self.assertTrue(p40.enabled)
        self.assertTrue(p40.is_zero_leak)
        self.assertEqual((p40.primary_sms, p40.remaining_sms), (40, 108))
        self.assertEqual(p40.flags, bg.CU_DEV_SM_RESOURCE_SPLIT_MAX_POTENTIAL_CLUSTER_SIZE)

        p96 = bg.select_b300_zero_leak_split(None, env={bg.ENV_B300_GREENCTX_SPLIT: "96+52"})
        self.assertTrue(p96.enabled)
        self.assertTrue(p96.is_zero_leak)
        self.assertEqual((p96.primary_sms, p96.remaining_sms), (96, 52))

        # Non-magic target snaps to nearest zero-leak split
        snapped_lo = bg.select_b300_zero_leak_split(32)
        self.assertEqual((snapped_lo.primary_sms, snapped_lo.remaining_sms), (40, 108))
        snapped_hi = bg.select_b300_zero_leak_split(80)
        self.assertEqual((snapped_hi.primary_sms, snapped_hi.remaining_sms), (96, 52))

        # Fail-closed on non-B300 or non-148-SM SKU
        non_b300 = bg.select_b300_zero_leak_split(40, compute_capability=(12, 0), total_sms=188)
        self.assertFalse(non_b300.enabled)

    def test_copy_engine_l2_physics(self) -> None:
        h2d = bg.classify_ce_l2_impact("h2d")
        self.assertFalse(h2d.evicts_hot_l2)
        self.assertEqual(h2d.eviction_pct, 0.0)

        d2d = bg.classify_ce_l2_impact("d2d")
        self.assertTrue(d2d.evicts_hot_l2)
        self.assertEqual(d2d.eviction_pct, 100.0)
        self.assertAlmostEqual(d2d.sm120_cold_dram_lat_mult, 7.07)
        self.assertAlmostEqual(d2d.b300_cold_dram_lat_mult, 1.97)
        self.assertEqual(d2d.tma_parity_min_bytes_per_sm, 96 * 1024)

        ms = bg.classify_ce_l2_impact("memset")
        self.assertTrue(ms.evicts_hot_l2)
        with self.assertRaises(ValueError):
            bg.classify_ce_l2_impact("unknown")

    def test_l2_persist_16way_staircase(self) -> None:
        # P=0 still reserves 1/16 way floor
        q0 = bg.quantize_b300_l2_persist_ways(0)
        self.assertEqual(q0.allocated_ways, 1)
        self.assertTrue(q0.within_safe_48mb_budget)
        self.assertFalse(q0.crosses_half_l2_cliff)

        # 48 MiB -> 7/16 ways, strictly safe
        q48 = bg.quantize_b300_l2_persist_ways(48 * 1024 * 1024)
        self.assertEqual(q48.allocated_ways, 7)
        self.assertTrue(q48.within_safe_48mb_budget)
        self.assertFalse(q48.crosses_half_l2_cliff)

        # 64 MiB -> jumps to 9/16 ways (71.16 MiB), crosses 63.25 MiB half-L2 cliff!
        q64 = bg.quantize_b300_l2_persist_ways(64 * 1024 * 1024)
        self.assertEqual(q64.allocated_ways, 9)
        self.assertFalse(q64.within_safe_48mb_budget)
        self.assertTrue(q64.crosses_half_l2_cliff)

    def test_ldg_l2_64b_sparse_gather_and_na_rescue(self) -> None:
        # B300 <=64 B sparse -> explicit L2::64B
        g_b300 = bg.recommend_ldg_l2_hint(64, access_pattern="sparse", compute_capability=(10, 3))
        self.assertEqual(g_b300.ptx_l2_hint, "L2::64B")
        self.assertEqual(g_b300.sass_modifier, "LTC64B")
        self.assertFalse(g_b300.needs_createpolicy_desc)

        # SM120 32 B sparse -> L2::NONE (true 32B sector)
        g_sm120 = bg.recommend_ldg_l2_hint(32, access_pattern="sparse", compute_capability=(12, 0))
        self.assertEqual(g_sm120.ptx_l2_hint, "L2::NONE")

        # L1 bypass + L2 reuse -> attaches desc[0x16f00000] rescue!
        g_rescue = bg.recommend_ldg_l2_hint(
            64, access_pattern="sparse", compute_capability=(10, 3), bypass_l1=True, reuse_in_l2=True
        )
        self.assertTrue(g_rescue.needs_createpolicy_desc)
        self.assertEqual(g_rescue.desc_ur_hi, bg.DESC_UR_HI_EVICT_NORMAL)
        self.assertIn("createpolicy.fractional.L2::evict_normal.b64", g_rescue.ptx_recipe)

    def test_tma_inverted_l2_promotion_and_mirror_swizzle_guards(self) -> None:
        # Partial X-OOB: B300 uses L2_64B, SM120 uses L2_NONE
        a_b300 = bg.recommend_tma_l2_promotion(partial_x_oob=True, inner_box_bytes=128, compute_capability=(10, 3))
        self.assertEqual(a_b300.l2_promotion_enum, bg.CU_TENSOR_MAP_L2_PROMOTION_L2_64B)
        self.assertTrue(a_b300.inner_box_width_ok)
        self.assertEqual(a_b300.utmapf_queue_bytes, 192 * 1024)

        a_sm120 = bg.recommend_tma_l2_promotion(partial_x_oob=True, inner_box_bytes=32, compute_capability=(12, 0))
        self.assertEqual(a_sm120.l2_promotion_enum, bg.CU_TENSOR_MAP_L2_PROMOTION_NONE)
        self.assertFalse(a_sm120.inner_box_width_ok)
        self.assertIn("0.500x", a_sm120.guidance)

        # Asymmetric mirror swizzle rc=715 traps
        self.assertEqual(
            bg.validate_tma_swizzle_direction("SWIZZLE_128B_ATOM_32B_FLIP_8B", "load"),
            "SWIZZLE_128B_ATOM_32B_FLIP_8B",
        )
        with self.assertRaises(ValueError):
            bg.validate_tma_swizzle_direction("SWIZZLE_128B_ATOM_32B_FLIP_8B", "store")
        with self.assertRaises(ValueError):
            bg.validate_tma_swizzle_direction("SWIZZLE_128B_ATOM_32B_FLIP_8B", "reduce")

        self.assertEqual(
            bg.validate_tma_swizzle_direction("CU_TENSOR_MAP_SWIZZLE_128B_ATOM_64B", "store"),
            "SWIZZLE_128B_ATOM_64B",
        )
        self.assertEqual(
            bg.validate_tma_swizzle_direction("SWIZZLE_128B_ATOM_64B", "reduce"),
            "SWIZZLE_128B_ATOM_64B",
        )
        with self.assertRaises(ValueError):
            bg.validate_tma_swizzle_direction("SWIZZLE_128B_ATOM_64B", "load")

    def test_workload_kind_compute_vs_memory_decode_dichotomy(self) -> None:
        # Compute-bound 40+108 uses MAX_POTENTIAL_CLUSTER_SIZE (0x2); flags=0 penalizes +6.47%
        comp_opt = bg.select_b300_zero_leak_split(40, workload_kind="compute")
        self.assertEqual(comp_opt.flags, bg.CU_DEV_SM_RESOURCE_SPLIT_MAX_POTENTIAL_CLUSTER_SIZE)
        self.assertEqual(comp_opt.workload_kind, "compute")
        self.assertTrue(comp_opt.is_zero_leak)

        comp_def = bg.validate_b300_greenctx_split(
            40, flags=bg.CU_DEV_SM_RESOURCE_SPLIT_DEFAULT, workload_kind="compute"
        )
        self.assertAlmostEqual(comp_def.estimated_sibling_leak_pct, 6.47)

        # Memory-bound 40-SM Decode selects 5-GPC DEFAULT (0x0) for +1.9%..+6.7% fan-out BW
        mem_opt = bg.select_b300_zero_leak_split(40, workload_kind="memory_decode")
        self.assertEqual(mem_opt.flags, bg.CU_DEV_SM_RESOURCE_SPLIT_DEFAULT)
        self.assertEqual(mem_opt.workload_kind, "memory_decode")
        self.assertEqual(mem_opt.estimated_sibling_leak_pct, 0.0)
        self.assertIn("+1.9%..+6.7%", mem_opt.recommendation)

        mem_maxcl = bg.validate_b300_greenctx_split(
            40,
            flags=bg.CU_DEV_SM_RESOURCE_SPLIT_MAX_POTENTIAL_CLUSTER_SIZE,
            workload_kind="memory_decode",
        )
        self.assertIn("DEFAULT (0x0)", mem_maxcl.recommendation)

        with self.assertRaises(ValueError):
            bg.validate_b300_greenctx_split(40, workload_kind="invalid")

    def test_validate_b300_cluster_grid_wave1_ceilings(self) -> None:
        # cl=4 fits cleanly at <= 132 CTAs (33 clusters, 16 stranded)
        v132 = bg.validate_b300_cluster_grid(132, 4)
        self.assertTrue(v132.fits_single_wave)
        self.assertEqual(v132.max_wave1_ctas, 132)
        self.assertEqual(v132.stranded_sms, 16)
        self.assertEqual(v132.waves, 1)

        # cl=4 at 136..148 triggers 2.00x Wave-2 cliff -> rejected fail-closed!
        for bad_n in (136, 140, 144, 148):
            with self.assertRaises(ValueError) as ctx:
                bg.validate_b300_cluster_grid(bad_n, 4)
            self.assertIn("132", str(ctx.exception))

        # cl=8 fits at <= 120 CTAs (15 clusters, 28 stranded); rejects 128..144
        v120 = bg.validate_b300_cluster_grid(120, 8)
        self.assertTrue(v120.fits_single_wave)
        self.assertEqual(v120.stranded_sms, 28)
        with self.assertRaises(ValueError):
            bg.validate_b300_cluster_grid(128, 8)

        # allow_multiwave=True returns verdict with waves=2
        mw = bg.validate_b300_cluster_grid(136, 4, allow_multiwave=True)
        self.assertFalse(mw.fits_single_wave)
        self.assertEqual(mw.waves, 2)

        # Non-multiple grid or illegal cluster size rejected
        with self.assertRaises(ValueError):
            bg.validate_b300_cluster_grid(130, 4)
        with self.assertRaises(ValueError):
            bg.validate_b300_cluster_grid(64, 3)

    def test_validate_sm120_mps_pct_rejects_25_and_74_and_documents_pareto(self) -> None:
        # Rejects 25% (-> 46 SMs, +40.6% Wave-2 cliff) and 74% (-> 138 SMs, -17.4% Wave-5 cliff)
        with self.assertRaises(ValueError) as ctx25:
            bg.validate_sm120_mps_pct(25)
        self.assertIn("46 SMs", str(ctx25.exception))
        self.assertIn("26%", str(ctx25.exception))

        with self.assertRaises(ValueError) as ctx74:
            bg.validate_sm120_mps_pct(74)
        self.assertIn("138 SMs", str(ctx74.exception))
        self.assertIn("75%", str(ctx74.exception))

        # Accepts 26% (48 SMs) and 75% (140 SMs) on the Pareto frontier
        v26 = bg.validate_sm120_mps_pct(26, target_sms=48)
        self.assertEqual(v26.allocated_sms, 48)
        self.assertIn("+30.1%", v26.pareto_frontier)
        self.assertIn("-12.0%", v26.pareto_frontier)

        v75 = bg.validate_sm120_mps_pct(75, target_sms=140)
        self.assertEqual(v75.allocated_sms, 140)

        # Ceiling + TPC floor helper
        self.assertEqual(bg.recommend_sm120_mps_pct(48), 26)
        self.assertEqual(bg.recommend_sm120_mps_pct(140), 75)

        # Rejects under-allocation vs target_sms
        with self.assertRaises(ValueError):
            bg.validate_sm120_mps_pct(20, target_sms=48)

    def test_rd10_rd12_cluster_domains_single_die_and_nccl_pcie_knobs(self) -> None:
        # Exact 11-domain B300 & 12-domain SM120 cluster capacity
        self.assertEqual(sum(bg.B300_CLUSTER_DOMAINS), 148)
        self.assertEqual(sum(bg.SM120_CLUSTER_DOMAINS), 188)
        self.assertEqual(bg.max_active_clusters_for_domains(4, blocks_per_sm=1, compute_capability=(10, 3)), 33)
        self.assertEqual(bg.max_active_clusters_for_domains(8, blocks_per_sm=1, compute_capability=(10, 3)), 15)
        self.assertEqual(bg.max_active_clusters_for_domains(16, blocks_per_sm=1, compute_capability=(10, 3)), 7)
        # B300 relinquish_alloc_permit unlocks 8 CTAs/SM inside clusters (C=4 -> 1,136 CTAs [4.05%], C=16 -> 1,056 [10.81%])
        self.assertEqual(bg.max_active_clusters_for_domains(4, blocks_per_sm=8, compute_capability=(10, 3)) * 4, 1136)
        self.assertEqual(bg.max_active_clusters_for_domains(16, blocks_per_sm=8, compute_capability=(10, 3)) * 16, 1056)
        # SM120 10x16+2x14 domains & hard 2 CTAs/SM cap even if blocks_per_sm > 2
        self.assertEqual(bg.max_active_clusters_for_domains(4, blocks_per_sm=1, compute_capability=(12, 0)), 46)
        self.assertEqual(bg.max_active_clusters_for_domains(8, blocks_per_sm=1, compute_capability=(12, 0)), 22)
        self.assertEqual(bg.max_active_clusters_for_domains(9, blocks_per_sm=1, compute_capability=(12, 0)), 12)
        self.assertEqual(bg.max_active_clusters_for_domains(16, blocks_per_sm=1, compute_capability=(12, 0)), 10)
        self.assertEqual(bg.max_active_clusters_for_domains(1, blocks_per_sm=24, compute_capability=(12, 0)), 376)

        self.assertEqual(bg.B300_SINGLE_DIE_MAX_CLUSTER_SPLITS, (8, 16, 24, 48, 64))
        self.assertEqual(bg.B300_DYN_MPS_MAX_SUM_PCT, 90)
        self.assertEqual(bg.B300_TMA_1D_QUEUE_SLOTS, 128)
        self.assertEqual(bg.B300_TC_STRETCHER_DISENGAGE_KNEE_MHZ, (1690, 1790))

        # RD12 NCCL 2.30.7 PCIe Gen5 rescue knobs + fail-closed ban on crashing combo
        e_a2a = bg.recommend_sm120_nccl_pcie_env("moe_a2a")
        self.assertEqual(e_a2a["NCCL_P2P_READ_ENABLE"], "1")
        self.assertNotIn("NCCL_P2P_USE_CUDA_MEMCPY", e_a2a)

        e_ar = bg.recommend_sm120_nccl_pcie_env("large_ar")
        self.assertEqual(e_ar["NCCL_P2P_USE_CUDA_MEMCPY"], "1")
        self.assertEqual(e_ar["NCCL_BUFFSIZE"], "16777216")
        self.assertNotIn("NCCL_P2P_READ_ENABLE", e_ar)

        with self.assertRaises(ValueError) as ctx_crash:
            bg.validate_sm120_nccl_pcie_env(
                {"NCCL_P2P_USE_CUDA_MEMCPY": "1", "NCCL_P2P_READ_ENABLE": "1"}
            )
        self.assertIn("ncclInternalError", str(ctx_crash.exception))

    def test_rd13_swizzle_0x080_g2s_port_gather4_expect_tx_and_w128(self) -> None:
        # 1. RD13 certified constants (4:1 G2S:S2G = 125.9 B/cy/SM, 120-122 GATHER4 slots, 20-bit expect_tx, 504 cap)
        self.assertAlmostEqual(bg.B300_TMA_G2S_BYTES_PER_CY_SM, 125.9)
        self.assertEqual(bg.B300_TMA_GATHER4_QUEUE_SLOTS, (120, 122))
        self.assertEqual(bg.SM120_TMA_QUEUE_PHYSICAL_SLOTS, 14)
        self.assertEqual(bg.BLACKWELL_MBAR_EXPECT_TX_LIMIT, 1 << 20)
        self.assertEqual(bg.BLACKWELL_3WG_CTAPOOL_MAX_REG_SUM, 504)

        # 2. 0x080 absolute-SMEM swizzle period alignment validator (256/512/1024 B) & 128 B rc=716
        self.assertEqual(bg.validate_tma_swizzle_alignment(0x480, "SWIZZLE_NONE"), 128)
        with self.assertRaises(ValueError) as ctx_716:
            bg.validate_tma_swizzle_alignment(0x440, "SWIZZLE_NONE")
        self.assertIn("716", str(ctx_716.exception))

        for mode, period in (
            ("SWIZZLE_32B", 256),
            ("SWIZZLE_128B_ATOM_64B", 256),
            ("SWIZZLE_64B", 512),
            ("SWIZZLE_128B_ATOM_32B", 512),
            ("SWIZZLE_128B_ATOM_32B_FLIP_8B", 512),
            ("SWIZZLE_128B", 1024),
        ):
            self.assertEqual(bg.validate_tma_swizzle_alignment(period * 2, mode), period)
            with self.assertRaises(ValueError) as ctx_080:
                bg.validate_tma_swizzle_alignment(0x480, mode)
            self.assertIn("0x080", str(ctx_080.exception))

        # 3. 20-bit mbarrier.expect_tx limit (< 2^20 single-call, <= 2^20 cumulative)
        self.assertEqual(bg.validate_mbar_expect_tx((1 << 20) - 1), (1 << 20) - 1)
        self.assertEqual(
            bg.validate_mbar_expect_tx(8192, cumulative_outstanding_bytes=128 * 8192), 8192
        )
        with self.assertRaises(ValueError) as ctx_tx1:
            bg.validate_mbar_expect_tx(1 << 20)
        self.assertIn("719", str(ctx_tx1.exception))
        with self.assertRaises(ValueError) as ctx_tx_cum:
            bg.validate_mbar_expect_tx(8192, cumulative_outstanding_bytes=129 * 8192)
        self.assertIn("719", str(ctx_tx_cum.exception))

        # 4. GATHER4/SCATTER4 descriptor guards (boxDim[1]==1, r<0 store trap 715)
        bg.validate_tma_gather4_descriptor(
            box_dim_1=1, coord_row=0, coord_col=0, direction="store", smem_phys_addr=0x400, swizzle_mode="SWIZZLE_128B"
        )
        with self.assertRaises(ValueError) as ctx_bdim:
            bg.validate_tma_gather4_descriptor(box_dim_1=2)
        self.assertIn("715", str(ctx_bdim.exception))
        with self.assertRaises(ValueError) as ctx_neg:
            bg.validate_tma_gather4_descriptor(box_dim_1=1, coord_row=-1, direction="store")
        self.assertIn("715", str(ctx_neg.exception))

        # 5. B300 GATHER4_L2_64B shrink inversion vs SM120 32 B L2::64B (+5.77% pJ/B) trap
        g4_b300_64 = bg.recommend_tma_l2_promotion(inner_box_bytes=64, compute_capability=(10, 3), gather4=True)
        self.assertEqual(g4_b300_64.l2_promotion_enum, bg.CU_TENSOR_MAP_L2_PROMOTION_L2_64B)
        g4_b300_128 = bg.recommend_tma_l2_promotion(inner_box_bytes=128, compute_capability=(10, 3), gather4=True)
        self.assertEqual(g4_b300_128.l2_promotion_enum, bg.CU_TENSOR_MAP_L2_PROMOTION_NONE)
        self.assertIn("-24.07%", g4_b300_128.guidance)
        g4_sm120_32 = bg.recommend_tma_l2_promotion(inner_box_bytes=32, compute_capability=(12, 0), gather4=True)
        self.assertEqual(g4_sm120_32.l2_promotion_enum, bg.CU_TENSOR_MAP_L2_PROMOTION_NONE)
        self.assertIn("+5.77%", g4_sm120_32.guidance)
        self.assertIn("+21.71%", g4_sm120_32.guidance)

        # 6. Live B300 UTMALDG.3D.W128 halo & sparse-stride footprint formula (rejects SM120 rc=715!)
        fp_dense = bg.compute_b300_w128_footprint(128, w_halo=2, swizzle_mode="SWIZZLE_128B")
        self.assertEqual(fp_dense.total_pixels, 136)
        self.assertEqual(fp_dense.expect_tx_bytes, 136 * 128)
        self.assertEqual(fp_dense.smem_bytes, 136 * 128)
        self.assertFalse(fp_dense.sparse_stride_doubled)
        self.assertEqual(bg.b300_w128_halo_pixel_index(1, 2), 134)
        self.assertEqual(bg.b300_w128_halo_source_w(16, 1, 2), 16 + 96 + 1)

        # Sparse-stride P0 doubling: C=32 B, SWZ_64B -> 8,192 B; C=64 B, SWZ_128B -> 16,384 B
        fp_s32 = bg.compute_b300_w128_footprint(32, w_halo=0, swizzle_mode="SWIZZLE_64B")
        self.assertTrue(fp_s32.sparse_stride_doubled)
        self.assertEqual(fp_s32.expect_tx_bytes, 4096)
        self.assertEqual(fp_s32.smem_bytes, 8192)
        fp_s64 = bg.compute_b300_w128_footprint(64, w_halo=0, swizzle_mode="SWIZZLE_128B")
        self.assertTrue(fp_s64.sparse_stride_doubled)
        self.assertEqual(fp_s64.expect_tx_bytes, 8192)
        self.assertEqual(fp_s64.smem_bytes, 16384)

        with self.assertRaises(ValueError) as ctx_w128_sm120:
            bg.compute_b300_w128_footprint(64, w_halo=0, compute_capability=(12, 0))
        self.assertIn("715", str(ctx_w128_sm120.exception))

    def test_rd14_memcpy_batch_lazy_cublas_fp4_portability_and_tmu_notes(self) -> None:
        # Verify __all__ exports
        for sym in (
            "CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE",
            "B300_MIN_SAFE_CUBLAS_VERSION",
            "recommend_memcpy_batch_policy",
            "validate_lazy_module_loading_for_memop",
            "validate_b300_cublas_version",
            "describe_fp4_mma_portability",
        ):
            self.assertIn(sym, bg.__all__)

        # 1. recommend_memcpy_batch_policy (NN-1..NN-4, NN-S2, NN-S3)
        p_small = bg.recommend_memcpy_batch_policy(24_576, 1024, arch="sm_103a")
        self.assertEqual(p_small.channel_without_flags, "COMPUTE_INLINE")
        self.assertTrue(p_small.require_prefer_overlap_flag)
        self.assertEqual(p_small.memcpy_flags, bg.CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE)
        self.assertFalse(p_small.allow_event_disable_timing_fallback)
        self.assertIn("cudaEventDisableTiming", p_small.fallback_recipe)
        self.assertEqual(p_small.h2d_loop_regime, "two_slot_spill_1025_to_24576b")
        self.assertEqual(p_small.recommended_batch_cap, 64)

        p_1024 = bg.recommend_memcpy_batch_policy(1_024, 32, arch="sm_103a")
        self.assertEqual(p_1024.h2d_loop_regime, "unlimited_inline_le_1024b")
        p_1025 = bg.recommend_memcpy_batch_policy(1_025, 32, arch="sm_103a")
        self.assertEqual(p_1025.h2d_loop_regime, "two_slot_spill_1025_to_24576b")

        p_large_sm120 = bg.recommend_memcpy_batch_policy(117_216, 4096, arch="sm_120a")
        self.assertEqual(p_large_sm120.channel_without_flags, "ASYNC_MEMCPY")
        self.assertFalse(p_large_sm120.require_prefer_overlap_flag)
        self.assertEqual(p_large_sm120.memcpy_flags, 0x0)
        self.assertEqual(p_large_sm120.recommended_cap_range, (64, 128))
        self.assertEqual(p_large_sm120.recommended_batch_cap, 128)
        self.assertEqual(p_large_sm120.h2d_loop_regime, "async_memcpy_ge_24577b")

        p_d2h = bg.recommend_memcpy_batch_policy(4_096, 1024, arch="sm_103a", direction="d2h")
        self.assertEqual(p_d2h.channel_without_flags, "ASYNC_MEMCPY")
        self.assertFalse(p_d2h.require_prefer_overlap_flag)
        self.assertEqual(p_d2h.h2d_loop_regime, "d2h_100pct_async_memcpy")

        # 2. validate_lazy_module_loading_for_memop (NN-5, NN-S4)
        with self.assertRaises(ValueError) as ctx_lazy:
            bg.validate_lazy_module_loading_for_memop(env={}, prewarmed_all_kernels=False)
        self.assertIn("cudaStreamNonBlocking", str(ctx_lazy.exception))
        self.assertIn("cudaFuncGetAttributes", str(ctx_lazy.exception))

        with self.assertRaises(ValueError) as ctx_nb:
            bg.validate_lazy_module_loading_for_memop(
                env={"CUDA_MODULE_LOADING": "LAZY"},
                prewarmed_all_kernels=False,
                uses_nonblocking_streams=True,
            )
        self.assertIn("cudaStreamNonBlocking", str(ctx_nb.exception))

        v_eager = bg.validate_lazy_module_loading_for_memop(env={"CUDA_MODULE_LOADING": "EAGER"})
        self.assertTrue(v_eager.safe)
        self.assertEqual(v_eager.cure, "CUDA_MODULE_LOADING=EAGER")

        v_warm = bg.validate_lazy_module_loading_for_memop(
            env={"CUDA_MODULE_LOADING": "LAZY"}, prewarmed_all_kernels=True
        )
        self.assertTrue(v_warm.safe)

        v_fga = bg.validate_lazy_module_loading_for_memop(
            env={"CUDA_MODULE_LOADING": "LAZY"}, preloaded_via_func_get_attributes=True
        )
        self.assertTrue(v_fga.safe)
        self.assertIn("cudaFuncGetAttributes", v_fga.cure)

        # 3. validate_b300_cublas_version (NN-9, NN-10, NN-S1)
        for bad_ver in (130101, 130401, 130600, 130801):
            with self.assertRaises(ValueError) as ctx_cb:
                bg.validate_b300_cublas_version(bad_ver, arch="sm_103a")
            msg = str(ctx_cb.exception)
            self.assertIn("ALGO_ID=66", msg)
            self.assertIn("1,784", msg)
            self.assertIn("272", msg)

        v_b300_ok = bg.validate_b300_cublas_version(130802, arch="sm_103a")
        self.assertTrue(v_b300_ok.safe)
        self.assertFalse(v_b300_ok.sm120_arch_immune)
        self.assertTrue(v_b300_ok.sm_count_target_safe)

        v_sm120_ok = bg.validate_b300_cublas_version(130101, arch="sm_120a")
        self.assertTrue(v_sm120_ok.safe)
        self.assertTrue(v_sm120_ok.sm120_arch_immune)
        self.assertIn("ARCH_MISMATCH", v_sm120_ok.guidance)
        self.assertIn("8", v_sm120_ok.guidance)

        # 4. describe_fp4_mma_portability (Blackwell Gen-2 FP4 MMA Law)
        fp4 = bg.describe_fp4_mma_portability()
        self.assertIn("SM120 (OMMA.SF) == B300 (UTCOMMA) != B200", fp4.equivalence)
        self.assertEqual(fp4.q_formula, "q = max(S, raw_exp(C)) - 35")
        self.assertEqual(fp4.merge_group_k, 16)
        self.assertEqual(fp4.max_r_minus_s, 12)
        self.assertEqual(fp4.accumulator_span_bits, 48)
        self.assertEqual(fp4.sm120_vs_b300_diffs, 0)
        self.assertEqual(fp4.sm120_vs_b300_checked, 38_426)
        self.assertEqual(fp4.b200_identical_divergences, 206)
        self.assertEqual(fp4.cta_group_2_vs_1_diffs, 0)
        self.assertEqual(fp4.cta_group_2_vs_1_checked, 250_839_040)
        self.assertTrue(fp4.mxf4_k96_2cta_supported)

        # 5. Updated recommend_ldg_l2_hint TMU/SUST metadata
        g_b300_tmu = bg.recommend_ldg_l2_hint(64, access_pattern="sparse", compute_capability=(10, 3))
        self.assertIn("128 B", g_b300_tmu.tmu_l2_note)
        self.assertIn("SUST", g_b300_tmu.tmu_l2_note)
        self.assertIn("CCTL.IVALL-immune", g_b300_tmu.tmu_l2_note)


if __name__ == "__main__":
    unittest.main(verbosity=2)
