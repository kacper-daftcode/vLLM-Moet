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


if __name__ == "__main__":
    unittest.main(verbosity=2)
