#!/usr/bin/env python3
"""Unit & GPU test for tools/k3_b300/l2_persist_k3.py (sm_120 RTX PRO 6000 and sm_103a B300).

Validates:
  1. CPU-safe unit tests for OPT Q12 co-residency L2 persisting cap (`Q12_B300_SAFE_L2_PERSIST_MB = 48`):
       - Legacy default behavior (`VLLM_MOET_B300_VMM_COMPRESS` unset / `0`) stays 100% untouched.
       - Auto-capping to `<= 48 MiB` on sm_103a when `VLLM_MOET_B300_VMM_COMPRESS=1` or explicit
         `q12_co_resident=True` across `configured_persist_mb()`, `apply_q12_co_residency_cap()`,
         `select_k3_b300_memory_policy()`, `prepare_capture_persisting_l2()`, `pin_kda_or_kv()`,
         `k3_l2_persist_window()`, and `k3_capture_baked_l2_persist_window()`.
       - Explicit disable (`VLLM_MOET_K3_L2_PERSIST_MB=0` or `limit_mb=0`) always stays `0`.
       - Explicit opt-out (`q12_co_resident=False`) and non-sm_103a devices remain unaffected.
       - Optional explicit `VLLM_MOET_B300_Q12_L2_PERSIST_MB` tuning override.
  2. Live GPU test (when CUDA is available and `--cpu-only` is not passed):
       - Simulates a 64 MiB Kimi K3 KDA recurrent state pool under a 128 MiB MoE weight stream,
         verifying bit-exactness, default-off behavior, Q12 48 MiB co-resident pinning on sm_103a,
         and real persisting L2 retention speedup.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import statistics
import sys
import unittest
from unittest import mock
import warnings

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

sys.path.insert(0, str(Path(__file__).resolve().parent))
import l2_persist_k3 as k3l2  # noqa: E402


class _FakeCudaDevice:
    def __init__(self, index: int = 0) -> None:
        self.index = index


class _FakeCudaTensor:
    def __init__(self, nbytes: int, ptr: int = 0x7000000000, device_index: int = 0) -> None:
        self.is_cuda = True
        self.nbytes = int(nbytes)
        self._ptr = int(ptr)
        self.device = _FakeCudaDevice(device_index)

    def data_ptr(self) -> int:
        return self._ptr


class _FakeCudaStream:
    def __init__(self, handle: int = 0x12345) -> None:
        self.cuda_stream = handle


class TestQ12CoResidencyL2Cap(unittest.TestCase):
    """CPU-only unit tests for OPT Q12 48 MiB persisting L2 co-residency cap."""

    def _clean_env(self) -> dict[str, str]:
        env = dict(os.environ)
        for key in (
            "VLLM_MOET_K3_L2_PERSIST_MB",
            k3l2.ENV_B300_VMM_COMPRESS,
            k3l2.ENV_B300_Q12_L2_PERSIST_MB,
            "VLLM_MOET_K3_LDG_EF_POLICY",
            "VLLM_MOET_K3_PF2",
        ):
            env.pop(key, None)
        return env

    def test_constants_and_legacy_defaults_untouched(self) -> None:
        self.assertEqual(k3l2.Q12_B300_SAFE_L2_PERSIST_MB, 48)
        self.assertEqual(k3l2.B300_DEFAULT_PERSIST_MB, 64)
        self.assertEqual(k3l2.B300_SM103A_HW_PROFILE.default_persist_mb, 64)
        self.assertEqual(k3l2.B300_SM103A_HW_PROFILE.q12_safe_persist_mb, 48)

        with mock.patch.dict(os.environ, self._clean_env(), clear=True):
            self.assertFalse(k3l2.is_q12_vmm_compress_enabled())
            self.assertFalse(k3l2.is_q12_co_resident())
            self.assertEqual(k3l2.configured_persist_mb(compute_capability=(10, 3)), 64)
            self.assertEqual(k3l2.configured_persist_mb(compute_capability=(12, 0)), 0)
            self.assertEqual(k3l2.configured_persist_mb(compute_capability=(9, 0)), 0)

        # Explicit VLLM_MOET_B300_VMM_COMPRESS=0 keeps legacy 64 MiB untouched
        with mock.patch.dict(
            os.environ,
            {**self._clean_env(), k3l2.ENV_B300_VMM_COMPRESS: "0"},
            clear=True,
        ):
            self.assertFalse(k3l2.is_q12_vmm_compress_enabled())
            self.assertEqual(k3l2.configured_persist_mb(compute_capability=(10, 3)), 64)
            self.assertEqual(k3l2.configured_persist_mb(compute_capability=(12, 0)), 0)

    def test_env_vmm_compress_auto_caps_b300_to_48mb(self) -> None:
        for truthy in ("1", "true", "YES", "on"):
            with mock.patch.dict(
                os.environ,
                {**self._clean_env(), k3l2.ENV_B300_VMM_COMPRESS: truthy},
                clear=True,
            ):
                self.assertTrue(k3l2.is_q12_vmm_compress_enabled())
                self.assertEqual(
                    k3l2.configured_persist_mb(compute_capability=(10, 3)),
                    k3l2.Q12_B300_SAFE_L2_PERSIST_MB,
                )
                # Non-B300 default stays 0 (off)
                self.assertEqual(k3l2.configured_persist_mb(compute_capability=(12, 0)), 0)
                self.assertEqual(k3l2.configured_persist_mb(compute_capability=(9, 0)), 0)

        # Explicit VLLM_MOET_K3_L2_PERSIST_MB > 48 is capped to 48 on sm_103a
        with mock.patch.dict(
            os.environ,
            {
                **self._clean_env(),
                k3l2.ENV_B300_VMM_COMPRESS: "1",
                "VLLM_MOET_K3_L2_PERSIST_MB": "64",
            },
            clear=True,
        ):
            self.assertEqual(k3l2.configured_persist_mb(compute_capability=(10, 3)), 48)
            # Non-sm_103a explicit budget is not capped by the B300 cliff rule
            self.assertEqual(k3l2.configured_persist_mb(compute_capability=(12, 0)), 64)

        # Smaller values (<= 48) and explicit disable (=0) are preserved
        for val, expected in (("32", 32), ("48", 48), ("0", 0), ("-8", 0)):
            with mock.patch.dict(
                os.environ,
                {
                    **self._clean_env(),
                    k3l2.ENV_B300_VMM_COMPRESS: "1",
                    "VLLM_MOET_K3_L2_PERSIST_MB": val,
                },
                clear=True,
            ):
                self.assertEqual(k3l2.configured_persist_mb(compute_capability=(10, 3)), expected)

    def test_explicit_q12_co_resident_flag_and_override_env(self) -> None:
        # Explicit q12_co_resident=True caps to 48 even when env VLLM_MOET_B300_VMM_COMPRESS is unset
        with mock.patch.dict(os.environ, self._clean_env(), clear=True):
            self.assertEqual(
                k3l2.configured_persist_mb(compute_capability=(10, 3), q12_co_resident=True),
                48,
            )
            self.assertEqual(
                k3l2.configured_persist_mb(compute_capability=(12, 0), q12_co_resident=True),
                0,
            )

        # Explicit q12_co_resident=False opts out even if env VLLM_MOET_B300_VMM_COMPRESS=1
        with mock.patch.dict(
            os.environ,
            {**self._clean_env(), k3l2.ENV_B300_VMM_COMPRESS: "1"},
            clear=True,
        ):
            self.assertEqual(
                k3l2.configured_persist_mb(compute_capability=(10, 3), q12_co_resident=False),
                64,
            )

        # Explicit VLLM_MOET_B300_Q12_L2_PERSIST_MB tunes the co-resident cap
        for val, expected in (("32", 32), ("0", 0), ("64", 64), ("bogus", 0)):
            with mock.patch.dict(
                os.environ,
                {
                    **self._clean_env(),
                    k3l2.ENV_B300_VMM_COMPRESS: "1",
                    k3l2.ENV_B300_Q12_L2_PERSIST_MB: val,
                },
                clear=True,
            ):
                self.assertEqual(k3l2.configured_persist_mb(compute_capability=(10, 3)), expected)

    def test_select_memory_policy_q12_co_residency(self) -> None:
        with mock.patch.dict(os.environ, self._clean_env(), clear=True):
            p_legacy = k3l2.select_k3_b300_memory_policy(1, 7168, 4096, compute_capability=(10, 3))
            self.assertEqual(p_legacy.l2_persist_mb, 64)
            self.assertFalse(p_legacy.q12_co_resident)
            self.assertTrue(p_legacy.use_ldg_ef)
            self.assertFalse(p_legacy.use_cctl_pf2)

            p_co = k3l2.select_k3_b300_memory_policy(
                1, 7168, 4096, compute_capability=(10, 3), q12_co_resident=True
            )
            self.assertEqual(p_co.l2_persist_mb, 48)
            self.assertTrue(p_co.q12_co_resident)
            self.assertIn("48MiB", p_co.reason)
            self.assertTrue(p_co.use_ldg_ef)
            self.assertFalse(p_co.use_cctl_pf2)

            # Explicit persist_mb=64 with q12_co_resident=True warns and clamps to 48 MiB
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                p_clamped = k3l2.select_k3_b300_memory_policy(
                    4, 3584, 3584, compute_capability=(10, 3), persist_mb=64, q12_co_resident=True
                )
                self.assertEqual(p_clamped.l2_persist_mb, 48)
                self.assertFalse(p_clamped.use_ldg_ef)
                self.assertTrue(any("48 MiB" in str(w.message) for w in caught))

        with mock.patch.dict(
            os.environ,
            {**self._clean_env(), k3l2.ENV_B300_VMM_COMPRESS: "1"},
            clear=True,
        ):
            p_env = k3l2.select_k3_b300_memory_policy(4, 7168, 4096, compute_capability=(10, 3))
            self.assertEqual(p_env.l2_persist_mb, 48)
            self.assertTrue(p_env.q12_co_resident)

    def test_prepare_capture_persisting_l2_caps_at_48mb(self) -> None:
        b300_caps = {
            "l2_cache_bytes": k3l2.B300_L2_CACHE_BYTES,
            "max_persisting_l2_bytes": k3l2.B300_MAX_PERSISTING_L2_BYTES,
            "max_window_bytes": k3l2.B300_MAX_WINDOW_BYTES,
        }
        with mock.patch.dict(
            os.environ,
            {**self._clean_env(), k3l2.ENV_B300_VMM_COMPRESS: "1"},
            clear=True,
        ):
            with mock.patch.object(k3l2, "query_device_l2", return_value=b300_caps), \
                 mock.patch.object(k3l2, "set_persisting_l2_limit", side_effect=lambda b, device=0: b) as m_lim, \
                 mock.patch.object(k3l2, "reset_persisting_l2_cache") as m_rst:
                # Default limit_mb=None reserves 48 MiB cleanly with no warning
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    res = k3l2.prepare_capture_persisting_l2(
                        limit_mb=None,
                        device=0,
                        reset_lines=True,
                        compute_capability=(10, 3),
                        is_capturing=False,
                    )
                    self.assertEqual(res, 48 << 20)
                    self.assertEqual(len(caught), 0)
                m_lim.assert_called_once_with(48 << 20, device=0)
                m_rst.assert_called_once()

            # Caller passing explicit limit_mb=64 while Q12 is active warns and clamps to 48 MiB
            with mock.patch.object(k3l2, "query_device_l2", return_value=b300_caps), \
                 mock.patch.object(k3l2, "set_persisting_l2_limit", side_effect=lambda b, device=0: b) as m_lim, \
                 mock.patch.object(k3l2, "reset_persisting_l2_cache"):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    res = k3l2.prepare_capture_persisting_l2(
                        limit_mb=64,
                        device=0,
                        reset_lines=False,
                        compute_capability=(10, 3),
                        is_capturing=False,
                    )
                    self.assertEqual(res, 48 << 20)
                    self.assertTrue(any("48 MiB" in str(w.message) for w in caught))
                m_lim.assert_called_once_with(48 << 20, device=0)

            # Explicit limit_mb=0 remains disabled (returns 0, no driver call)
            with mock.patch.object(k3l2, "set_persisting_l2_limit") as m_lim:
                self.assertEqual(
                    k3l2.prepare_capture_persisting_l2(
                        limit_mb=0,
                        device=0,
                        compute_capability=(10, 3),
                        is_capturing=False,
                    ),
                    0,
                )
                m_lim.assert_not_called()

    def test_pin_and_context_managers_cap_window_at_48mb(self) -> None:
        b300_caps = {
            "l2_cache_bytes": k3l2.B300_L2_CACHE_BYTES,
            "max_persisting_l2_bytes": k3l2.B300_MAX_PERSISTING_L2_BYTES,
            "max_window_bytes": k3l2.B300_MAX_WINDOW_BYTES,
        }
        fake_tensor = _FakeCudaTensor(64 << 20)
        fake_stream = _FakeCudaStream()
        fake_drv = mock.MagicMock()
        fake_drv.cuStreamSetAttribute.return_value = 0

        with mock.patch.dict(os.environ, self._clean_env(), clear=True):
            with mock.patch.object(k3l2, "query_device_l2", return_value=b300_caps), \
                 mock.patch.object(k3l2, "is_stream_capturing", return_value=False), \
                 mock.patch.object(k3l2, "set_persisting_l2_limit", side_effect=lambda b, device=0: b) as m_lim, \
                 mock.patch.object(k3l2, "_driver", return_value=fake_drv), \
                 mock.patch.object(k3l2, "_detect_compute_capability", return_value=(10, 3)):
                # Explicit limit_mb=0 is a no-op
                self.assertEqual(k3l2.pin_kda_or_kv(fake_tensor, limit_mb=0, stream=fake_stream), 0)

                # Legacy default (non-Q12) pins full 64 MiB
                win_legacy = k3l2.pin_kda_or_kv(fake_tensor, stream=fake_stream)
                self.assertEqual(win_legacy, 64 << 20)
                m_lim.assert_called_with(64 << 20, device=0)

                # Explicit q12_co_resident=True caps both limit and window to 48 MiB
                with k3l2.k3_l2_persist_window(
                    fake_tensor, stream=fake_stream, q12_co_resident=True
                ) as win_q12:
                    self.assertEqual(win_q12, 48 << 20)
                m_lim.assert_called_with(48 << 20, device=0)

                # Capture-baked context manager with explicit limit_mb=64 + q12_co_resident=True
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    with k3l2.k3_capture_baked_l2_persist_window(
                        fake_tensor,
                        limit_mb=64,
                        stream=fake_stream,
                        require_capturing=True,
                        is_capturing=True,
                        q12_co_resident=True,
                    ) as win_cb:
                        self.assertEqual(win_cb, 48 << 20)
                    self.assertTrue(any("48 MiB" in str(w.message) for w in caught))


class TestB300StreamingWriteRfoAndDieProbe(unittest.TestCase):
    """CPU unit tests for 16-way L2 constants, streaming-write RFO bypass, and dynamic die probing."""

    def test_16way_half_l2_physical_constants(self) -> None:
        prof = k3l2.B300_SM103A_HW_PROFILE
        self.assertEqual(k3l2.B300_L2_NUM_WAYS, 16)
        self.assertEqual(k3l2.B300_L2_WAY_BYTES, 8_290_304)
        self.assertEqual(k3l2.B300_L2_HALF_BYTES, 66_322_432)
        self.assertAlmostEqual(prof.l2_way_mib, 7.90625, places=5)
        self.assertAlmostEqual(prof.l2_half_mib, 63.25, places=5)
        self.assertEqual(prof.l2_num_ways, 16)
        # Safe cap (48 MiB) must remain strictly below the 63.25 MiB (8/16 ways) half-L2 cliff
        self.assertLess(k3l2.Q12_B300_SAFE_L2_PERSIST_MB << 20, k3l2.B300_L2_HALF_BYTES)
        # Hardware max persisting L2 equals exactly 10 of 16 ways (79.0625 MiB)
        self.assertEqual(k3l2.B300_MAX_PERSISTING_L2_BYTES, 10 * k3l2.B300_L2_WAY_BYTES)

    def test_streaming_write_rfo_bypass_policy_and_fail_closed(self) -> None:
        # Default OFF when unset or "0"
        d_off = k3l2.resolve_streaming_write_rfo_bypass(compute_capability=(10, 3), env={})
        self.assertFalse(d_off.enabled)
        self.assertEqual(d_off.window_mb, 0)
        self.assertEqual(k3l2.configured_streaming_write_window_mb(compute_capability=(10, 3), env={}), 0)

        d_zero = k3l2.resolve_streaming_write_rfo_bypass(
            compute_capability=(10, 3),
            env={k3l2.ENV_B300_STREAMING_WRITE_WINDOW_MB: "0"},
        )
        self.assertFalse(d_zero.enabled)
        self.assertEqual(d_zero.window_mb, 0)

        # Legal range 4..20 MiB on sm_103a sets missProp = CU_ACCESS_PROPERTY_STREAMING
        for mb in (4, 8, 16, 20):
            dec = k3l2.resolve_streaming_write_rfo_bypass(
                compute_capability=(10, 3),
                env={k3l2.ENV_B300_STREAMING_WRITE_WINDOW_MB: str(mb)},
            )
            self.assertTrue(dec.enabled)
            self.assertEqual(dec.window_mb, mb)
            self.assertEqual(dec.hit_prop, k3l2.CU_ACCESS_PROPERTY_PERSISTING)
            self.assertEqual(dec.miss_prop, k3l2.CU_ACCESS_PROPERTY_STREAMING)
            self.assertEqual(
                k3l2.configured_streaming_write_window_mb(
                    compute_capability=(10, 3),
                    env={k3l2.ENV_B300_STREAMING_WRITE_WINDOW_MB: str(mb)},
                ),
                mb,
            )

        # Out of legal range (<4 or >20 or invalid) fails closed
        for bad in ("-4", "2", "3", "21", "48", "64", "bogus"):
            dec_bad = k3l2.resolve_streaming_write_rfo_bypass(
                compute_capability=(10, 3),
                env={k3l2.ENV_B300_STREAMING_WRITE_WINDOW_MB: bad},
            )
            self.assertFalse(dec_bad.enabled, f"expected fail-closed for {bad!r}")
            self.assertEqual(dec_bad.window_mb, 0)

        # Non-sm_103a fails closed
        for cc in ((12, 0), (9, 0), None):
            dec_arch = k3l2.resolve_streaming_write_rfo_bypass(window_mb=16, compute_capability=cc)
            self.assertFalse(dec_arch.enabled)
            self.assertEqual(dec_arch.window_mb, 0)
            self.assertIn("unsupported_arch", dec_arch.reason)

        # Co-residency safe budget check: active_persist_mb + window_mb <= 48 MiB
        dec_fit = k3l2.resolve_streaming_write_rfo_bypass(
            window_mb=16, compute_capability=(10, 3), active_persist_mb=32
        )
        self.assertTrue(dec_fit.enabled)
        self.assertEqual(dec_fit.window_mb, 16)

        dec_over = k3l2.resolve_streaming_write_rfo_bypass(
            window_mb=16, compute_capability=(10, 3), active_persist_mb=40
        )
        self.assertFalse(dec_over.enabled)
        self.assertEqual(dec_over.window_mb, 0)
        self.assertIn("exceeds_safe_l2_budget", dec_over.reason)

    def test_streaming_write_rfo_bypass_context_manager_driver_args(self) -> None:
        b300_caps = {
            "l2_cache_bytes": k3l2.B300_L2_CACHE_BYTES,
            "max_persisting_l2_bytes": k3l2.B300_MAX_PERSISTING_L2_BYTES,
            "max_window_bytes": k3l2.B300_MAX_WINDOW_BYTES,
        }
        fake_tensor = _FakeCudaTensor(32 << 20)
        fake_stream = _FakeCudaStream()
        recorded_miss_props: list[int] = []
        recorded_hit_props: list[int] = []

        def fake_set_attr(_st, _attr, val_ptr):
            # ctypes.byref(_CuStreamAttrValue) -> _obj
            val = val_ptr._obj
            if val.accessPolicyWindow.num_bytes > 0:
                recorded_hit_props.append(int(val.accessPolicyWindow.hitProp))
                recorded_miss_props.append(int(val.accessPolicyWindow.missProp))
            return 0

        fake_drv = mock.MagicMock()
        fake_drv.cuStreamSetAttribute.side_effect = fake_set_attr

        with mock.patch.object(k3l2, "query_device_l2", return_value=b300_caps), \
             mock.patch.object(k3l2, "is_stream_capturing", return_value=False), \
             mock.patch.object(k3l2, "set_persisting_l2_limit", side_effect=lambda b, device=0: b) as m_lim, \
             mock.patch.object(k3l2, "_driver", return_value=fake_drv):
            # Default off (window_mb=0) is a clean no-op
            with k3l2.k3_streaming_write_rfo_bypass_window(
                fake_tensor, window_mb=0, stream=fake_stream, compute_capability=(10, 3)
            ) as w0:
                self.assertEqual(w0, 0)
            m_lim.assert_not_called()

            # Valid 16 MiB streaming-write RFO bypass binds missProp = CU_ACCESS_PROPERTY_STREAMING
            with k3l2.k3_streaming_write_rfo_bypass_window(
                fake_tensor, window_mb=16, stream=fake_stream, compute_capability=(10, 3)
            ) as w16:
                self.assertEqual(w16, 16 << 20)
            m_lim.assert_called_with(16 << 20, device=0)
            self.assertEqual(recorded_hit_props, [k3l2.CU_ACCESS_PROPERTY_PERSISTING])
            self.assertEqual(recorded_miss_props, [k3l2.CU_ACCESS_PROPERTY_STREAMING])

            # Raw pointer mode (torch-free driver callers)
            with k3l2.k3_streaming_write_rfo_bypass_window(
                anchor_ptr=0x8000000000,
                anchor_nbytes=8 << 20,
                window_mb=8,
                stream=fake_stream,
                device=0,
                compute_capability=(10, 3),
            ) as w8:
                self.assertEqual(w8, 8 << 20)

            # Fail-closed when exceeding safe budget (no driver call)
            with warnings.catch_warnings(record=True):
                warnings.simplefilter("always")
                with k3l2.k3_streaming_write_rfo_bypass_window(
                    fake_tensor,
                    window_mb=20,
                    active_persist_mb=40,
                    stream=fake_stream,
                    compute_capability=(10, 3),
                ) as wrej:
                    self.assertEqual(wrej, 0)

    def test_dynamic_smid_to_die_clustering_honors_asymmetric_binning(self) -> None:
        # Simulate an asymmetrically binned 148-SM B300 card (76 SMs Die 0, 72 SMs Die 1)
        # where neither `% 16` nor `< 74` matches physical dies.
        die0_expected = set(range(2, 10)) | set(range(18, 26)) | set(range(34, 42)) | set(range(50, 58))
        # Remaining SMs up to 76 on Die 0 using non-power-of-two stride (asymmetric 76/72 binning)
        for s in range(66, 148):
            if len(die0_expected) < 76 and ((s - 66) % 14) in (0, 1, 2, 3, 4, 5, 6, 7):
                die0_expected.add(s)
        anchor = 2
        lats = {}
        for s in range(148):
            if s == anchor:
                lats[s] = 0.0
            elif s in die0_expected:
                lats[s] = 860.0 + float((s * 7) % 55)   # intra-die 860..914 cyc
            else:
                lats[s] = 1440.0 + float((s * 11) % 75)  # cross-die 1440..1514 cyc

        dm = k3l2.probe_smid_to_die_map(device=0, anchor_smid=anchor, latencies_override=lats)
        self.assertTrue(dm.dual_die_detected)
        self.assertEqual(dm.sm_count, 148)
        self.assertEqual(set(dm.die0_smids), die0_expected)
        self.assertEqual(len(dm.die0_smids), 76)
        self.assertEqual(len(dm.die1_smids), 72)
        self.assertGreater(dm.gap_cycles, 400.0)
        self.assertGreater(dm.cross_die_median_cycles - dm.intra_die_median_cycles, 500.0)

        # Single-die GPU (uniform latency spread < min_gap_cycles) -> dual_die_detected=False
        single_lats = {s: (0.0 if s == 0 else 420.0 + float(s % 12)) for s in range(188)}
        dm_single = k3l2.cluster_smid_latencies_to_dies(single_lats, device=0, anchor_smid=0)
        self.assertFalse(dm_single.dual_die_detected)
        self.assertEqual(len(dm_single.die0_smids), 188)
        self.assertEqual(len(dm_single.die1_smids), 0)


def run_gpu_l2_persist_test() -> int:
    if torch is None or not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable for GPU test")
    torch.cuda.init()
    dev = torch.device("cuda")
    caps = k3l2.query_device_l2(0)
    cc = torch.cuda.get_device_capability(0)
    print(f"device={torch.cuda.get_device_name(0)} cc={cc} L2_caps={caps}")
    assert caps["l2_cache_bytes"] > 0 and caps["max_persisting_l2_bytes"] > 0

    kda_mb = min(64, max(16, (caps["max_persisting_l2_bytes"] >> 20) - 16))
    kda = torch.randn((kda_mb << 20) // 4, dtype=torch.float32, device=dev)
    moe = torch.randn((128 << 20) // 4, dtype=torch.float32, device=dev)
    ref = kda.sum().clone()
    out1 = torch.empty(1, dtype=torch.float32, device=dev)
    out2 = torch.empty(1, dtype=torch.float32, device=dev)

    # Default off check
    assert k3l2.pin_kda_or_kv(kda, limit_mb=0) == 0

    stream = torch.cuda.Stream()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = {"base": [], "persist": []}
    with torch.cuda.stream(stream):
        # On B300 (sm_103a), also verify Q12 co-residency caps pinning cleanly at 48 MiB
        if cc == k3l2.B300_COMPUTE_CAPABILITY:
            pinned_q12 = k3l2.pin_kda_or_kv(
                kda, limit_mb=kda_mb, stream=stream, q12_co_resident=True
            )
            assert pinned_q12 == min(kda.nbytes, k3l2.Q12_B300_SAFE_L2_PERSIST_MB << 20)
            k3l2.clear_window(stream=stream, reset_lines=True)
            k3l2.set_persisting_l2_limit(0, device=0)

        for r in range(16):
            arms = [("base", False), ("persist", True)]
            if r % 2 == 1:
                arms.reverse()
            for name, en in arms:
                if en:
                    k3l2.pin_kda_or_kv(kda, limit_mb=kda_mb, stream=stream, q12_co_resident=False)
                else:
                    k3l2.clear_window(stream=stream, reset_lines=True)
                    k3l2.set_persisting_l2_limit(0, device=0)
                out1.copy_(kda.sum().unsqueeze(0))
                out1.copy_(kda.sum().unsqueeze(0))
                out2.copy_(moe.sum().unsqueeze(0))
                e0.record(stream)
                out1.copy_(kda.sum().unsqueeze(0))
                e1.record(stream)
                e1.synchronize()
                ts[name].append(e0.elapsed_time(e1) * 1000.0)
        assert torch.equal(out1[0], ref), "bit mismatch with persisting L2"
        k3l2.clear_window(stream=stream, reset_lines=True)
        k3l2.set_persisting_l2_limit(0, device=0)

    mb, mp = statistics.median(ts["base"]), statistics.median(ts["persist"])
    delta = (mp / mb - 1.0) * 100.0
    print(f"K3 {kda_mb} MiB KDA state under 128 MiB MoE stream: base={mb:.2f} us, persist={mp:.2f} us ({delta:+.1f}%, {mb / mp:.2f}x)")
    assert mp < mb * 0.65, f"expected >=35% latency reduction, got {delta:+.1f}%"
    print("PASS: l2_persist_k3")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Unit & GPU tests for tools/k3_b300/l2_persist_k3.py")
    parser.add_argument("--cpu-only", action="store_true", help="Run CPU unit tests only (skip GPU benchmark)")
    parser.add_argument("--gpu-only", action="store_true", help="Run live GPU test only")
    args = parser.parse_args(argv)

    if not args.gpu_only:
        suite = unittest.TestSuite([
            unittest.defaultTestLoader.loadTestsFromTestCase(TestQ12CoResidencyL2Cap),
            unittest.defaultTestLoader.loadTestsFromTestCase(TestB300StreamingWriteRfoAndDieProbe),
        ])
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        if not res.wasSuccessful():
            return 1

    if not args.cpu_only and torch is not None and torch.cuda.is_available():
        return run_gpu_l2_persist_test()
    return 0


if __name__ == "__main__":
    sys.exit(main())
