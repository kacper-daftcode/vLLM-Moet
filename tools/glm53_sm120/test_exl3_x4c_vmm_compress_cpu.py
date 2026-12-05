#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for GLM-5.3 EXL3 x4c V2 all-4 VMM COMP_GENERIC=1 opt-in integration."""
from __future__ import annotations

import importlib.util
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent


def _load_exl3_tier():
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    spec = importlib.util.spec_from_file_location("exl3_tier_v2_test", str(HERE / "exl3_tier.py"))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestExl3X4cVmmCompressCpu(unittest.TestCase):
    def test_default_off_inert(self):
        mod = _load_exl3_tier()
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(mod._vmm_compress_requested())

    def test_env_primary_and_legacy_alias(self):
        mod = _load_exl3_tier()
        with mock.patch.dict(os.environ, {"VLLM_MOET_VMM_COMPRESS": "1"}, clear=True):
            self.assertTrue(mod._vmm_compress_requested())
        with mock.patch.dict(os.environ, {"VLLM_MOET_VMM_COMPRESS": "0", "VLLM_MOET_GDDR7_COMPRESS": "1"}, clear=True):
            self.assertFalse(mod._vmm_compress_requested())
        with mock.patch.dict(os.environ, {"VLLM_MOET_GDDR7_COMPRESS": "yes"}, clear=True):
            self.assertTrue(mod._vmm_compress_requested())

    def test_non_sm120_returns_none(self):
        import torch
        mod = _load_exl3_tier()
        with mock.patch.dict(os.environ, {"VLLM_MOET_VMM_COMPRESS": "1"}, clear=True):
            with mock.patch.object(torch.cuda, "is_available", return_value=True),                  mock.patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)):
                self.assertIsNone(mod._load_vmm_comp_mod(torch.device("cuda:0")))

    def test_v2_all4_cu_and_tier_contract(self):
        cu_txt = (HERE / "exl3_x4c_fast.cu").read_text()
        tier_txt = (HERE / "exl3_tier.py").read_text()
        self.assertIn("exl3_x4c_set_vmm_wb_c", cu_txt)
        self.assertIn("x4c_stage_in_kernel_impl<true>", cu_txt)
        self.assertIn("VLLM_MOET_GDDR7_COMPRESS", cu_txt)
        self.assertIn("exl3_x4c_set_vmm_wb_c", tier_txt)
        self.assertIn("def x4c_vmm_stats", tier_txt)
        self.assertIn("def preallocate_x4c", tier_txt)

    def test_x4c_prealloc_env_default_off_and_alias(self):
        mod = _load_exl3_tier()
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(mod._x4c_prealloc_requested())
        with mock.patch.dict(os.environ, {"VLLM_TQ_EXL3_X4C_PREALLOC": "1"}, clear=True):
            self.assertTrue(mod._x4c_prealloc_requested())
        with mock.patch.dict(
            os.environ,
            {"VLLM_TQ_EXL3_X4C_PREALLOC": "0", "VLLM_MOET_X4C_VMM_PREALLOC": "1"},
            clear=True,
        ):
            self.assertFalse(mod._x4c_prealloc_requested())
        with mock.patch.dict(os.environ, {"VLLM_MOET_X4C_VMM_PREALLOC": "yes"}, clear=True):
            self.assertTrue(mod._x4c_prealloc_requested())

    def _make_fake_tier_env(self, mod, *, H: int = 64, I: int = 32, E: int = 4, bits: int = 3):
        import contextlib
        import types
        import torch

        class _FakeStore:
            def __init__(self, ckpt, li, dev, **kw):
                self.H, self.I, self.E = H, I, E
                self.bits = bits
                self.bits_set = (bits,)
                self.is_mixed = False
                self.owned = list(range(E))
                self.nbytes = 1024
                self.load_s = 0.01

            def owned_mask(self):
                return torch.ones(self.E, dtype=torch.bool)

        class _FakeExt:
            def exl3_wave_wide_available(self, b, h, i, guarded):
                return True

            def exl3_wave_x4c_available(self, b, h, i):
                return True

        class _FakeCkpt(mod.Exl3Checkpoint):
            def __init__(self):
                self.dir = "/fake/ckpt"

        def _make_vmm_mod(grants=(1, 1, 1, 1)):
            pool_entries: list[tuple[int, bool]] = []
            idx = {"i": 0}

            @contextlib.contextmanager
            def _pool(dev_idx, compress=True):
                pool_entries.append((int(dev_idx), bool(compress)))
                yield None

            def _verify(t):
                g = grants[idx["i"]]
                idx["i"] += 1
                return {"found": True, "granted_comp": g, "alloc_bytes": t.numel() * t.element_size(), "in_use": True}

            vm = types.SimpleNamespace(
                compressible_mem_pool=_pool,
                verify_tensor_compressed=_verify,
                pool_entries=pool_entries,
            )
            return vm

        wb_calls: list[int] = []
        fake_fast_lib = types.SimpleNamespace(exl3_x4c_set_vmm_wb_c=lambda flag: wb_calls.append(int(flag)))
        return _FakeCkpt(), _FakeStore, _FakeExt(), _make_vmm_mod, fake_fast_lib, wb_calls

    def test_eager_prealloc_default_off_and_vmm_off_inert(self):
        mod = _load_exl3_tier()
        ckpt, fake_store, fake_ext, make_vmm, fake_fast, wb_calls = self._make_fake_tier_env(mod)
        vmm_mod = make_vmm((1, 1, 1, 1))

        # Default (x4c_prealloc=False) stays lazy even with VLLM_MOET_VMM_COMPRESS=1
        with mock.patch.dict(os.environ, {"VLLM_MOET_VMM_COMPRESS": "1"}, clear=True), \
             mock.patch.object(mod, "Exl3LayerStore", fake_store), \
             mock.patch.object(mod, "_load_vmm_comp_mod", return_value=vmm_mod), \
             mock.patch.object(mod, "_get_x4c_fast_lib", return_value=fake_fast):
            tier = mod.Exl3Tier(ckpt, layers=(), device="cpu", prefill="x4c", ext=fake_ext, x4c_chunk=2)
            tier.add_layer(3)
            self.assertIsNone(tier._x4c)
            st = tier.x4c_vmm_stats()
            self.assertFalse(st["allocated"])
            self.assertFalse(st["preallocated"])
            self.assertEqual(st["x4c_bytes"], 0)
            self.assertEqual(vmm_mod.pool_entries, [])
            self.assertEqual(wb_calls, [])

        # Opt-in prealloc=1 stays inert when VLLM_MOET_VMM_COMPRESS=0
        with mock.patch.dict(os.environ, {"VLLM_MOET_VMM_COMPRESS": "0", "VLLM_TQ_EXL3_X4C_PREALLOC": "1"}, clear=True), \
             mock.patch.object(mod, "Exl3LayerStore", fake_store), \
             mock.patch.object(mod, "_load_vmm_comp_mod", return_value=vmm_mod), \
             mock.patch.object(mod, "_get_x4c_fast_lib", return_value=fake_fast):
            tier = mod.Exl3Tier(ckpt, layers=(), device="cpu", prefill="x4c", ext=fake_ext, x4c_chunk=2)
            tier.add_layer(3)
            self.assertIsNone(tier._x4c)
            self.assertFalse(tier.preallocate_x4c())
            self.assertIsNone(tier._x4c)
            self.assertEqual(vmm_mod.pool_entries, [])

    def test_eager_prealloc_allocates_in_vmm_pool_and_idempotent(self):
        mod = _load_exl3_tier()
        ckpt, fake_store, fake_ext, make_vmm, fake_fast, wb_calls = self._make_fake_tier_env(mod, H=64, I=32)
        vmm_mod = make_vmm((1, 1, 1, 1))
        logs: list[str] = []

        with mock.patch.dict(os.environ, {"VLLM_MOET_VMM_COMPRESS": "1", "VLLM_TQ_EXL3_X4C_PREALLOC": "1"}, clear=True), \
             mock.patch.object(mod, "Exl3LayerStore", fake_store), \
             mock.patch.object(mod, "_load_vmm_comp_mod", return_value=vmm_mod), \
             mock.patch.object(mod, "_get_x4c_fast_lib", return_value=fake_fast):
            tier = mod.Exl3Tier(ckpt, layers=(), device="cpu", prefill="x4c", ext=fake_ext, x4c_chunk=2, log=logs.append)
            tier.add_layer(3)
            self.assertIsNotNone(tier._x4c)
            first_ids = tuple(id(t) for t in tier._x4c)
            self.assertEqual(tuple(tuple(t.shape) for t in tier._x4c), (
                (4, 4, 4, 256),
                (4, 64, 32),
                (2, 4, 2, 256),
                (2, 64, 64),
            ))
            st = tier.x4c_vmm_stats()
            self.assertTrue(st["allocated"])
            self.assertTrue(st["preallocated"])
            self.assertTrue(st["all4_compressed"])
            self.assertEqual(st["vmm_grants"], (1, 1, 1, 1))
            self.assertGreater(st["x4c_bytes"], 0)
            self.assertEqual(vmm_mod.pool_entries, [(0, True)])
            self.assertEqual(wb_calls, [1])
            self.assertTrue(any("pre-allocated x4c VMM scratch" in m for m in logs))

            # Second layer + explicit preallocate_x4c() are idempotent (no second VMM allocation)
            tier.add_layer(4)
            self.assertTrue(tier.preallocate_x4c())
            self.assertEqual(tuple(id(t) for t in tier._x4c), first_ids)
            self.assertEqual(len(vmm_mod.pool_entries), 1)
            self.assertEqual(wb_calls, [1])

    def test_eager_prealloc_fail_closed_on_denied_grant_and_unavailable_vmm(self):
        mod = _load_exl3_tier()
        ckpt, fake_store, fake_ext, make_vmm, fake_fast, wb_calls = self._make_fake_tier_env(mod, H=64, I=32)

        # Case 1: driver returns granted_comp=0 for a16x4 -> MUST force wb=0 (fail-closed)
        vmm_denied = make_vmm((0, 1, 1, 1))
        with mock.patch.dict(os.environ, {"VLLM_MOET_VMM_COMPRESS": "1", "VLLM_TQ_EXL3_X4C_PREALLOC": "1"}, clear=True), \
             mock.patch.object(mod, "Exl3LayerStore", fake_store), \
             mock.patch.object(mod, "_load_vmm_comp_mod", return_value=vmm_denied), \
             mock.patch.object(mod, "_get_x4c_fast_lib", return_value=fake_fast):
            tier = mod.Exl3Tier(ckpt, layers=(), device="cpu", prefill="x4c", ext=fake_ext, x4c_chunk=2)
            tier.add_layer(3)
            self.assertIsNotNone(tier._x4c)
            st = tier.x4c_vmm_stats()
            self.assertEqual(st["vmm_grants"], (0, 1, 1, 1))
            self.assertFalse(st["all4_compressed"])
            self.assertEqual(wb_calls, [0])

        # Case 2: _load_vmm_comp_mod returns None (non-SM120 or missing helper) -> no eager alloc, wb=0 fail-closed
        wb_calls.clear()
        with mock.patch.dict(os.environ, {"VLLM_MOET_VMM_COMPRESS": "1", "VLLM_TQ_EXL3_X4C_PREALLOC": "1"}, clear=True), \
             mock.patch.object(mod, "Exl3LayerStore", fake_store), \
             mock.patch.object(mod, "_load_vmm_comp_mod", return_value=None), \
             mock.patch.object(mod, "_get_x4c_fast_lib", return_value=fake_fast):
            tier = mod.Exl3Tier(ckpt, layers=(), device="cpu", prefill="x4c", ext=fake_ext, x4c_chunk=2)
            tier.add_layer(3)
            self.assertIsNone(tier._x4c)
            self.assertFalse(tier.preallocate_x4c())
            self.assertEqual(wb_calls, [0, 0])


if __name__ == "__main__":
    unittest.main()
