#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU and live CUDA unit tests for `tools/sm103a_power_pace.py`."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import torch

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import sm103a_power_pace as pp  # noqa: E402


class TestPowerPaceScheduler(unittest.TestCase):
    def test_default_off_inert_and_env_parsing(self) -> None:
        self.assertFalse(pp.resolve_power_pace_enabled(env={}))
        self.assertFalse(pp.resolve_power_pace_enabled(env={pp.ENV_POWER_PACE: "0"}))
        self.assertTrue(pp.resolve_power_pace_enabled(env={pp.ENV_POWER_PACE: "1"}))
        with self.assertRaises(ValueError):
            pp.resolve_power_pace_enabled(env={pp.ENV_POWER_PACE: "invalid"})

        plan = pp.resolve_power_pace_schedule(
            compute_ops=384,
            compute_op_ms=0.56,
            low_power_phase_ms=320.0,
            low_power_draw_w=640.0,
            arch="sm_103a",
            env={},
        )
        self.assertFalse(plan.enabled)
        self.assertFalse(plan.interleave_active)
        self.assertEqual(plan.num_bursts, 1)
        self.assertEqual(plan.burst_ops, 384)
        self.assertEqual(plan.reason, "disabled_default_off")

    def test_governor_profiles_match_silicon_measurements(self) -> None:
        b300 = pp.get_governor_profile("sm_103a")
        self.assertEqual(b300.tdp_w, 1100.0)
        self.assertEqual(b300.turbo_window_ms, 50.0)
        self.assertEqual(b300.turbo_window_for_dtype("nvfp4"), 60.0)
        self.assertEqual(b300.tau_rec_ms, 42.0)
        self.assertTrue(b300.recharges_during_hbm)
        self.assertEqual(b300.optimal_burst_min_ms, 2.0)
        self.assertEqual(b300.optimal_burst_max_ms, 28.0)

        sm120 = pp.get_governor_profile("sm_120a")
        self.assertEqual(sm120.tdp_w, 400.0)
        self.assertEqual(sm120.turbo_window_ms, 58.0)
        self.assertEqual(sm120.pid_undershoot_mhz, 1168)
        self.assertEqual(sm120.tau_rec_ms, 22.0)
        self.assertFalse(sm120.recharges_during_hbm)
        self.assertEqual(sm120.min_power_contrast_w, 50.0)

        with self.assertRaises(ValueError):
            pp.get_governor_profile("sm_80")

    def test_b300_wall_clock_vs_energy_interleaving(self) -> None:
        # 384 projections x 0.56 ms (~215 ms total) + 320 ms HBM3e KV-cache at 640 W (dP = 460 W)
        p_wall = pp.plan_power_pace_schedule(
            compute_ops=384,
            compute_op_ms=0.56,
            low_power_phase_ms=320.0,
            low_power_draw_w=640.0,
            low_power_kind="memory",
            arch="sm_103a",
            dtype="bf16",
            objective="wall_clock",
            requested_concurrent_overlap=True,
        )
        self.assertTrue(p_wall.enabled)
        self.assertTrue(p_wall.interleave_active)
        self.assertTrue(p_wall.reject_concurrent_overlap)
        self.assertIn("BLOCKED", p_wall.concurrent_overlap_note)
        self.assertAlmostEqual(p_wall.power_contrast_w, 460.0)
        self.assertGreaterEqual(p_wall.burst_ms, 2.0)
        self.assertLess(p_wall.burst_ms, p_wall.turbo_window_ms)
        self.assertLessEqual(p_wall.burst_ms, 10.0)
        self.assertEqual(sum(ph.op_count for ph in p_wall.phases if ph.kind == "compute"), 384)
        self.assertAlmostEqual(
            sum(ph.estimated_ms for ph in p_wall.phases if ph.kind == "memory"), 320.0, places=1
        )

        # Energy objective selects ~28 ms sweet spot (< 50 ms turbo window) with fewer bursts.
        p_energy = pp.plan_power_pace_schedule(
            compute_ops=384,
            compute_op_ms=0.56,
            low_power_phase_ms=320.0,
            low_power_draw_w=640.0,
            low_power_kind="memory",
            arch="sm_103a",
            dtype="bf16",
            objective="energy",
        )
        self.assertTrue(p_energy.interleave_active)
        self.assertGreaterEqual(p_energy.burst_ms, 24.0)
        self.assertLessEqual(p_energy.burst_ms, 30.0)
        self.assertLess(p_energy.burst_ms, p_energy.turbo_window_ms)
        self.assertLess(p_energy.num_bursts, p_wall.num_bursts)
        self.assertEqual(sum(ph.op_count for ph in p_energy.phases if ph.kind == "compute"), 384)

    def test_fail_closed_low_contrast_and_sm120_gddr7_vs_allreduce(self) -> None:
        # SM120 zero-idle GDDR7 (374 W / 400 W, dP = 26 W): must fail closed!
        p_gddr = pp.plan_power_pace_schedule(
            compute_ops=128,
            compute_op_ms=1.5,
            low_power_phase_ms=200.0,
            low_power_draw_w=374.0,
            low_power_kind="memory",
            arch="sm_120a",
        )
        self.assertFalse(p_gddr.interleave_active)
        self.assertTrue(p_gddr.reject_concurrent_overlap)
        self.assertAlmostEqual(p_gddr.power_contrast_w, 26.0)
        self.assertIn("fail_closed", p_gddr.reason)

        # B300 with insufficient power contrast (dP = 30 W < 50 W): fails closed!
        p_low_dp = pp.plan_power_pace_schedule(
            compute_ops=128,
            compute_op_ms=1.5,
            low_power_phase_ms=200.0,
            low_power_draw_w=1070.0,
            low_power_kind="memory",
            arch="sm_103a",
        )
        self.assertFalse(p_low_dp.interleave_active)
        self.assertIn("insufficient_power_contrast", p_low_dp.reason)

        # SM120 with AllReduce wait (250 W -> dP = 150 W >= 50 W): interleaving active & < 58 ms!
        p_ar = pp.plan_power_pace_schedule(
            compute_ops=128,
            compute_op_ms=1.5,
            low_power_phase_ms=180.0,
            low_power_draw_w=250.0,
            low_power_kind="allreduce",
            arch="sm_120a",
            objective="wall_clock",
        )
        self.assertTrue(p_ar.interleave_active)
        self.assertFalse(p_ar.reject_concurrent_overlap)
        self.assertLess(p_ar.burst_ms, 58.0)
        self.assertEqual(sum(ph.op_count for ph in p_ar.phases if ph.kind == "compute"), 128)

    def test_execute_power_pace_schedule_exact_order_and_live_gpu(self) -> None:
        plan = pp.plan_power_pace_schedule(
            compute_ops=17,
            compute_op_ms=5.0,
            low_power_phase_ms=40.0,
            low_power_draw_w=640.0,
            low_power_kind="memory",
            arch="sm_103a",
            objective="energy",
        )
        self.assertTrue(plan.interleave_active)

        trace: list[tuple[str, int]] = []
        n_comp, n_mem = pp.execute_power_pace_schedule(
            plan,
            list(range(17)),
            lambda op: trace.append(("compute", op)),
            lambda idx, tot: trace.append(("memory", idx)),
        )
        self.assertEqual(n_comp, 17)
        self.assertEqual(n_mem, plan.num_bursts)
        comp_order = [v for k, v in trace if k == "compute"]
        self.assertEqual(comp_order, list(range(17)))

        if torch.cuda.is_available():
            dev = torch.device("cuda:0")
            a = torch.randn((512, 512), device=dev, dtype=torch.bfloat16)
            b = torch.randn((512, 512), device=dev, dtype=torch.bfloat16)
            buf = torch.empty((1024 * 1024,), device=dev, dtype=torch.float32)
            out_acc = torch.zeros((512, 512), device=dev, dtype=torch.float32)
            ref_acc = torch.zeros((512, 512), device=dev, dtype=torch.float32)
            for _ in range(8):
                ref_acc += torch.mm(a, b).float()

            gpu_plan = pp.plan_power_pace_schedule(
                compute_ops=8,
                compute_op_ms=10.0,
                low_power_phase_ms=40.0,
                low_power_draw_w=640.0,
                low_power_kind="memory",
                arch="sm_103a",
                objective="energy",
            )
            self.assertTrue(gpu_plan.interleave_active)

            def _gemm(_i: int) -> None:
                out_acc.add_(torch.mm(a, b).float())

            def _mem(idx: int, tot: int) -> None:
                _ = buf.sum()

            n_c, n_m = pp.execute_power_pace_schedule(gpu_plan, list(range(8)), _gemm, _mem)
            torch.cuda.synchronize(dev)
            self.assertEqual(n_c, 8)
            self.assertEqual(n_m, gpu_plan.num_bursts)
            self.assertTrue(torch.equal(out_acc.view(torch.int32), ref_acc.view(torch.int32)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
