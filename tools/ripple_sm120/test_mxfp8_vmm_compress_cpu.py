#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Ripple step 4 MXFP8 UE8M0 VMM COMP_GENERIC=1 patcher."""
from __future__ import annotations

import importlib.util
import os
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent


def _load_patcher():
    spec = importlib.util.spec_from_file_location(
        "patch_vllm_mxfp8_vmm_compress_sm120_test",
        str(HERE / "patch_vllm_mxfp8_vmm_compress_sm120.py"),
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestRippleMxfp8VmmCompressCpu(unittest.TestCase):
    def test_patch_applies_and_is_idempotent_on_real_mxfp8_flashinfer(self):
        ref_env = os.environ.get("VLLM_REF_MXFP8_FLASHINFER_PY", "")
        ref = Path(ref_env) if ref_env else None
        if ref is None or not ref.exists():
            self.skipTest("VLLM_REF_MXFP8_FLASHINFER_PY not set or not present")
        mod = _load_patcher()
        src = ref.read_text(encoding="utf-8")
        patched = mod.patch_text(src)
        self.assertIn(mod.MARKER, patched)
        compile(patched, str(ref), "exec")
        self.assertEqual(mod.patch_text(patched), patched)

    def test_env_guards_default_off_and_alias(self):
        mod = _load_patcher()
        ns: dict = {}
        import torch

        ns["torch"] = torch
        exec(mod.HELPERS.format(marker=mod.MARKER), ns)
        fn_req = ns["_moet_mxfp8_vmm_compress_requested"]
        fn_scale = ns["_moet_mxfp8_vmm_compress_scale"]

        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(fn_req())
            t = torch.zeros((16, 16), dtype=torch.uint8)
            self.assertIs(fn_scale(t), t)
        with mock.patch.dict(os.environ, {"VLLM_MOET_VMM_COMPRESS": "1"}, clear=True):
            self.assertTrue(fn_req())
        with mock.patch.dict(os.environ, {"VLLM_MOET_VMM_COMPRESS": "0", "VLLM_MOET_GDDR7_COMPRESS": "1"}, clear=True):
            self.assertFalse(fn_req())
        with mock.patch.dict(os.environ, {"VLLM_MOET_GDDR7_COMPRESS": "yes"}, clear=True):
            self.assertTrue(fn_req())

    def test_rejects_non_ue8m0_and_non_sm120(self):
        mod = _load_patcher()
        import torch

        ns = {"torch": torch}
        exec(mod.HELPERS.format(marker=mod.MARKER), ns)
        fn_scale = ns["_moet_mxfp8_vmm_compress_scale"]

        with mock.patch.dict(os.environ, {"VLLM_MOET_VMM_COMPRESS": "1"}, clear=True):
            # CPU tensor stays untouched
            t_cpu = torch.zeros((256, 256), dtype=torch.uint8)
            self.assertIs(fn_scale(t_cpu), t_cpu)
            # FP8 E4M3 NVFP4 scale must never be touched even on sm_120
            t_e4m3 = mock.MagicMock(spec=torch.Tensor)
            t_e4m3.is_cuda = True
            t_e4m3.numel.return_value = 1024 * 1024
            t_e4m3.dtype = torch.float8_e4m3fn
            t_e4m3.nbytes = 1024 * 1024
            t_e4m3.device = torch.device("cpu")
            with mock.patch.object(torch.cuda, "is_available", return_value=True), \
                 mock.patch.object(torch.cuda, "get_device_capability", return_value=(12, 0)):
                self.assertIs(fn_scale(t_e4m3), t_e4m3)


if __name__ == "__main__":
    unittest.main()
