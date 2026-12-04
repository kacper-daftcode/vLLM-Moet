#!/usr/bin/env python3
"""Unit tests for tools/k3_b300/l2_persist_k3.py (Q5 + Q7 B300 sm_103a policy & guardrails).

Runs cleanly on CPU (no GPU required) via unittest / pytest, validating:
  1. Verified B300 (sm_103a) hardware constants (L2=126.5 MiB, maxPersist=79.06 MiB, maxWin=128 MiB).
  2. Default VLLM_MOET_K3_L2_PERSIST_MB=64 on sm_103a vs 0 on non-sm_103a + explicit env overrides.
  3. OPT Q7 per-shape LDG.E.EF.128 routing:
       - M=1 all K -> ON
       - K=7168, M=4 -> ON
       - K=3584, M=4 -> OFF
       - Unverified shapes -> OFF (no blanket global EF)
       - VLLM_MOET_K3_LDG_EF_POLICY override behavior.
  4. CCTL.E.PF2 strictly disabled on sm_103a (warns or raises even if requested / env enabled),
     while still permitted when requested on sm_120.
  5. Capture-baked CUDA Graph helper & replay-only trap guardrails (mocked driver calls).
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import unittest
from unittest import mock
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parent))
import l2_persist_k3 as k3l2  # noqa: E402


class TestB300HardwareConstants(unittest.TestCase):
    def test_verified_b300_parameters(self) -> None:
        prof = k3l2.B300_SM103A_HW_PROFILE
        self.assertEqual(prof.compute_capability, (10, 3))
        self.assertEqual(prof.sm_count, 148)
        self.assertEqual(prof.l2_cache_bytes, 132_644_864)
        self.assertAlmostEqual(prof.l2_cache_mib, 126.5, places=4)
        self.assertEqual(prof.max_persisting_l2_bytes, 82_903_040)
        self.assertAlmostEqual(prof.max_persisting_l2_mib, 79.0625, places=4)
        self.assertEqual(prof.max_window_bytes, 134_217_728)
        self.assertAlmostEqual(prof.max_window_mib, 128.0, places=4)
        self.assertEqual(prof.default_persist_mb, 64)
        self.assertFalse(prof.cctl_pf2_allowed)

    def test_default_persist_mb_by_arch_and_env(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VLLM_MOET_K3_L2_PERSIST_MB", None)
            self.assertEqual(k3l2.configured_persist_mb(compute_capability=(10, 3)), 64)
            self.assertEqual(k3l2.configured_persist_mb(compute_capability=(12, 0)), 0)
            self.assertEqual(k3l2.configured_persist_mb(compute_capability=(9, 0)), 0)

        # Explicit 0 overrides sm_103a default cleanly
        with mock.patch.dict(os.environ, {"VLLM_MOET_K3_L2_PERSIST_MB": "0"}):
            self.assertEqual(k3l2.configured_persist_mb(compute_capability=(10, 3)), 0)

        # Explicit custom MiB works on any arch
        with mock.patch.dict(os.environ, {"VLLM_MOET_K3_L2_PERSIST_MB": "48"}):
            self.assertEqual(k3l2.configured_persist_mb(compute_capability=(10, 3)), 48)
            self.assertEqual(k3l2.configured_persist_mb(compute_capability=(12, 0)), 48)

        # Invalid/negative env values safely clamp to 0
        with mock.patch.dict(os.environ, {"VLLM_MOET_K3_L2_PERSIST_MB": "-16"}):
            self.assertEqual(k3l2.configured_persist_mb(compute_capability=(10, 3)), 0)
        with mock.patch.dict(os.environ, {"VLLM_MOET_K3_L2_PERSIST_MB": "not_an_int"}):
            self.assertEqual(k3l2.configured_persist_mb(compute_capability=(10, 3)), 0)


class TestQ7LdgEfPolicy(unittest.TestCase):
    def test_q7_six_verified_k31_shapes(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VLLM_MOET_K3_LDG_EF_POLICY", None)
            # M=1 all K -> EF ON
            self.assertTrue(k3l2.select_ldg_ef(m=1, k=3584, n=3072, compute_capability=(10, 3)))
            self.assertTrue(k3l2.select_ldg_ef(m=1, k=3584, n=3584, compute_capability=(10, 3)))
            self.assertTrue(k3l2.select_ldg_ef(m=1, k=7168, n=4096, compute_capability=(10, 3)))
            self.assertTrue(k3l2.select_ldg_ef(m=1, k=2048, n=2048, compute_capability=(10, 3)))
            self.assertTrue(k3l2.select_ldg_ef(m=1, k=14336, n=4096, compute_capability=(10, 3)))

            # K=7168 M=4 -> EF ON
            self.assertTrue(k3l2.select_ldg_ef(m=4, k=7168, n=4096, compute_capability=(10, 3)))

            # K=3584 M=4 -> EF OFF (Q7 solo BW regression, 0.00% combined wall)
            self.assertFalse(k3l2.select_ldg_ef(m=4, k=3584, n=3072, compute_capability=(10, 3)))
            self.assertFalse(k3l2.select_ldg_ef(m=4, k=3584, n=3584, compute_capability=(10, 3)))

            # Unverified shapes -> conservative EF OFF (no global EF)
            self.assertFalse(k3l2.select_ldg_ef(m=4, k=4096, n=4096, compute_capability=(10, 3)))
            self.assertFalse(k3l2.select_ldg_ef(m=8, k=7168, n=4096, compute_capability=(10, 3)))
            self.assertFalse(k3l2.select_ldg_ef(m=16, k=3584, n=3584, compute_capability=(10, 3)))

    def test_ef_env_overrides_and_validation(self) -> None:
        with mock.patch.dict(os.environ, {"VLLM_MOET_K3_LDG_EF_POLICY": "0"}):
            self.assertFalse(k3l2.select_ldg_ef(m=1, k=7168, n=4096, compute_capability=(10, 3)))
            self.assertFalse(k3l2.select_ldg_ef(m=4, k=7168, n=4096, compute_capability=(10, 3)))

        with mock.patch.dict(os.environ, {"VLLM_MOET_K3_LDG_EF_POLICY": "1"}):
            self.assertTrue(k3l2.select_ldg_ef(m=4, k=3584, n=3072, compute_capability=(10, 3)))

        with self.assertRaises(ValueError):
            k3l2.select_ldg_ef(m=0, k=7168, compute_capability=(10, 3))
        with self.assertRaises(ValueError):
            k3l2.select_ldg_ef(m=1, k=-3584, compute_capability=(10, 3))
        with self.assertRaises(ValueError):
            k3l2.select_ldg_ef(m=1, k=7168, n=0, compute_capability=(10, 3))
        with self.assertRaises(ValueError):
            k3l2.select_ldg_ef(m=1, k=7168, compute_capability=(10, 3), env_override="bogus")


class TestSm103aCctlPf2Guardrail(unittest.TestCase):
    def test_pf2_strictly_off_on_sm103a(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VLLM_MOET_K3_PF2", None)
            self.assertFalse(k3l2.allow_cctl_pf2(compute_capability=(10, 3), requested=False))

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                self.assertFalse(k3l2.allow_cctl_pf2(compute_capability=(10, 3), requested=True))
                self.assertTrue(any("CCTL.E.PF2" in str(w.message) for w in caught))

            with self.assertRaises(ValueError):
                k3l2.allow_cctl_pf2(
                    compute_capability=(10, 3),
                    requested=True,
                    raise_on_sm103a=True,
                )

        # Even if env VLLM_MOET_K3_PF2=1 is set, sm_103a MUST keep PF2 disabled!
        with mock.patch.dict(os.environ, {"VLLM_MOET_K3_PF2": "1"}):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                self.assertFalse(k3l2.allow_cctl_pf2(compute_capability=(10, 3), requested=False))
                self.assertTrue(any("CCTL.E.PF2" in str(w.message) for w in caught))

    def test_pf2_allowed_on_sm120_when_requested(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VLLM_MOET_K3_PF2", None)
            self.assertFalse(k3l2.allow_cctl_pf2(compute_capability=(12, 0), requested=False))
            self.assertTrue(k3l2.allow_cctl_pf2(compute_capability=(12, 0), requested=True))

    def test_combined_memory_policy_object(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VLLM_MOET_K3_L2_PERSIST_MB", None)
            os.environ.pop("VLLM_MOET_K3_LDG_EF_POLICY", None)
            os.environ.pop("VLLM_MOET_K3_PF2", None)

            p_m1 = k3l2.select_k3_b300_memory_policy(1, 3584, 3072, compute_capability=(10, 3))
            self.assertEqual(p_m1.l2_persist_mb, 64)
            self.assertTrue(p_m1.use_ldg_ef)
            self.assertFalse(p_m1.use_cctl_pf2)
            self.assertEqual(p_m1.pf2_distance_lines, 0)
            self.assertTrue(p_m1.require_capture_baked)

            p_m4_k7168 = k3l2.select_k3_b300_memory_policy(4, 7168, 4096, compute_capability=(10, 3))
            self.assertTrue(p_m4_k7168.use_ldg_ef)
            self.assertFalse(p_m4_k7168.use_cctl_pf2)

            p_m4_k3584 = k3l2.select_k3_b300_memory_policy(4, 3584, 3584, compute_capability=(10, 3))
            self.assertFalse(p_m4_k3584.use_ldg_ef)
            self.assertFalse(p_m4_k3584.use_cctl_pf2)


class TestCaptureBakedGuardrails(unittest.TestCase):
    def test_guard_capture_baked_graph_blocks_replay_only(self) -> None:
        self.assertTrue(
            k3l2.guard_capture_baked_graph(graph_captured_with_persist=True, is_capturing=False)
        )
        self.assertTrue(
            k3l2.guard_capture_baked_graph(graph_captured_with_persist=False, is_capturing=True)
        )
        with self.assertRaises(RuntimeError) as ctx:
            k3l2.guard_capture_baked_graph(
                graph_captured_with_persist=False,
                is_capturing=False,
                strict=True,
            )
        self.assertIn("replay-only", str(ctx.exception))

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ok = k3l2.guard_capture_baked_graph(
                graph_captured_with_persist=False,
                is_capturing=False,
                strict=False,
            )
            self.assertFalse(ok)
            self.assertTrue(any("replay-only" in str(w.message) for w in caught))

    def test_capture_baked_context_manager_enforces_capture(self) -> None:
        fake_tensor = mock.MagicMock()
        fake_tensor.is_cuda = True
        fake_tensor.nbytes = 64 << 20

        # Non-capturing + require_capturing=True -> raises RuntimeError
        with self.assertRaises(RuntimeError):
            with k3l2.k3_capture_baked_l2_persist_window(
                fake_tensor,
                limit_mb=64,
                require_capturing=True,
                is_capturing=False,
            ):
                pass

        # Non-capturing + require_capturing=False -> emits replay-only warning
        with mock.patch.object(k3l2, "pin_kda_or_kv", return_value=64 << 20) as m_pin, \
             mock.patch.object(k3l2, "clear_window") as m_clear:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with k3l2.k3_capture_baked_l2_persist_window(
                    fake_tensor,
                    limit_mb=64,
                    require_capturing=False,
                    warn_on_non_capturing=True,
                    is_capturing=False,
                ) as pinned:
                    self.assertEqual(pinned, 64 << 20)
                self.assertTrue(any("replay-only" in str(w.message) for w in caught))
            m_pin.assert_called_once()
            m_clear.assert_called_once_with(stream=None, reset_lines=False)

        # Capturing -> zero warnings, pins and clears cleanly on exit (without ctx reset)
        with mock.patch.object(k3l2, "pin_kda_or_kv", return_value=64 << 20) as m_pin, \
             mock.patch.object(k3l2, "clear_window") as m_clear:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with k3l2.k3_capture_baked_l2_persist_window(
                    fake_tensor,
                    limit_mb=64,
                    require_capturing=True,
                    is_capturing=True,
                ) as pinned:
                    self.assertEqual(pinned, 64 << 20)
                self.assertEqual(len(caught), 0)
            m_pin.assert_called_once()
            m_clear.assert_called_once_with(stream=None, reset_lines=False)

    def test_prepare_capture_persisting_l2_rejects_inside_capture_and_warns_above_cap(self) -> None:
        with self.assertRaises(RuntimeError):
            k3l2.prepare_capture_persisting_l2(
                limit_mb=64,
                device=0,
                compute_capability=(10, 3),
                is_capturing=True,
            )

        b300_caps = {
            "l2_cache_bytes": k3l2.B300_L2_CACHE_BYTES,
            "max_persisting_l2_bytes": k3l2.B300_MAX_PERSISTING_L2_BYTES,
            "max_window_bytes": k3l2.B300_MAX_WINDOW_BYTES,
        }
        with mock.patch.object(k3l2, "query_device_l2", return_value=b300_caps), \
             mock.patch.object(k3l2, "set_persisting_l2_limit", return_value=b300_caps["max_persisting_l2_bytes"]) as m_lim, \
             mock.patch.object(k3l2, "reset_persisting_l2_cache") as m_rst:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                reserved = k3l2.prepare_capture_persisting_l2(
                    limit_mb=128,
                    device=0,
                    reset_lines=True,
                    compute_capability=(10, 3),
                    is_capturing=False,
                )
                self.assertEqual(reserved, k3l2.B300_MAX_PERSISTING_L2_BYTES)
                self.assertTrue(any("exceeds device max persisting L2" in str(w.message) for w in caught))
            m_lim.assert_called_once_with(128 << 20, device=0)
            m_rst.assert_called_once()


if __name__ == "__main__":
    unittest.main(verbosity=2)
