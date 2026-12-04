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


if __name__ == "__main__":
    unittest.main()
