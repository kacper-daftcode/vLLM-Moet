#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for SM120 Zero-Plane 12+4 policy, calibrators, and vLLM patchers."""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

HERE = Path(__file__).resolve().parent


def _load_mod(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, str(HERE / filename))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestZPlanePolicyAndCalibratorCpu(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.zp = _load_mod("zplane_bf16_sm120_cpu_test", "zplane_bf16_sm120.py")

    def test_runtime_switches_default_off(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(self.zp.zplane_lmhead_enabled())
            self.assertFalse(self.zp.zplane_bf16_enabled())
            self.assertFalse(self.zp.zplane_kv_enabled())
            self.assertAlmostEqual(self.zp.zplane_min_zero_line_frac(), 0.85)
            self.assertEqual(self.zp.zplane_max_m(), 8)
            self.assertTrue(self.zp.zplane_keep_raw())

        with mock.patch.dict(
            os.environ,
            {
                "VLLM_MOET_ZPLANE_LMHEAD": "1",
                "VLLM_MOET_ZPLANE_BF16": "yes",
                "VLLM_MOET_ZPLANE_KV": "true",
                "VLLM_MOET_ZPLANE_MIN_ZERO_LINE_FRAC": "90",
                "VLLM_MOET_ZPLANE_MAX_M": "4",
                "VLLM_MOET_ZPLANE_KEEP_RAW": "0",
            },
            clear=True,
        ):
            self.assertTrue(self.zp.zplane_lmhead_enabled())
            self.assertTrue(self.zp.zplane_bf16_enabled())
            self.assertTrue(self.zp.zplane_kv_enabled())
            self.assertAlmostEqual(self.zp.zplane_min_zero_line_frac(), 0.90)
            self.assertEqual(self.zp.zplane_max_m(), 4)
            self.assertFalse(self.zp.zplane_keep_raw())

    def test_site_filter_policy(self) -> None:
        self.assertTrue(self.zp.zplane_site_allowed("model.layers.0.self_attn.qkg_proj", "all"))
        self.assertFalse(self.zp.zplane_site_allowed("model.layers.0.self_attn.qkg_proj", "none"))
        spec = "qkg_proj,o_proj,v_proj,dflash"
        self.assertTrue(self.zp.zplane_site_allowed("model.layers.12.self_attn.qkg_proj", spec))
        self.assertTrue(self.zp.zplane_site_allowed("model.layers.12.self_attn.v_proj", spec))
        self.assertTrue(self.zp.zplane_site_allowed("dflash2.layers.0.mlp.down_proj", spec))
        self.assertFalse(self.zp.zplane_site_allowed("model.layers.12.mlp.gate_up_proj", spec))

    def test_bf16_calibrator_llm_weights_pass_and_random_exponents_fallback(self) -> None:
        g = torch.Generator().manual_seed(123)
        # Realistic LLM weight distribution: N(0, 0.02) BF16 -> tight exponent band -> >90% 128B zero lines.
        w_llm = (torch.randn((256, 512), generator=g, dtype=torch.float32) * 0.02).to(torch.bfloat16)
        cal_llm = self.zp.calibrate_bf16(w_llm, min_zero_line_frac=0.85, force_cpu=True)
        self.assertTrue(cal_llm.should_use_zplane, f"expected LLM weights to pass: {cal_llm}")
        self.assertGreaterEqual(cal_llm.line_zero_frac, 0.85)
        self.assertGreaterEqual(cal_llm.bias, 0)
        self.assertLessEqual(cal_llm.bias, 15)
        self.assertGreaterEqual(cal_llm.mode, 1)
        self.assertLessEqual(cal_llm.mode, 15)

        # High-entropy random exponent bits: must fail threshold and fall back cleanly to RAW BF16.
        raw_u16 = torch.randint(0, 65536, (256, 512), generator=g, dtype=torch.int32).to(torch.uint16)
        w_rand = raw_u16.view(torch.bfloat16)
        cal_rand = self.zp.calibrate_bf16(w_rand, min_zero_line_frac=0.85, force_cpu=True)
        self.assertFalse(cal_rand.should_use_zplane, f"expected random BF16 bits to fall back: {cal_rand}")
        self.assertLess(cal_rand.line_zero_frac, 0.05)

        # Non-CUDA fallback wrapper still computes exact linear via RAW BF16.
        zp_w = self.zp.ZPlaneBF16Weight.from_tensor(w_llm)
        self.assertFalse(zp_w.active)
        self.assertEqual(zp_w.fallback_reason, "non_cuda_tensor")
        x = torch.randn((4, 512), generator=g, dtype=torch.bfloat16)
        self.assertTrue(torch.equal(zp_w.linear(x), torch.nn.functional.linear(x, w_llm)))

    def test_fp32_calibrator_adamw_variance_and_random_fallback(self) -> None:
        g = torch.Generator().manual_seed(99)
        # Realistic AdamW EMA variance (beta2=0.999): v ~ 3.0e-6 + 0.001 * g^2 -> constant top byte 0x36.
        grad = torch.randn(32768, generator=g, dtype=torch.float32) * 1.0e-2
        v = 3.0e-6 + 0.001 * grad * grad
        cal_v = self.zp.calibrate_fp32(v, min_zero_line_frac=0.85, force_cpu=True)
        self.assertTrue(cal_v.should_use_zplane, f"expected AdamW v to pass: {cal_v}")
        self.assertGreater(cal_v.line_zero_frac, 0.99)

        # Uniform random FP32 bits -> must fall back.
        u32 = torch.randint(-2**31, 2**31 - 1, (32768,), generator=g, dtype=torch.int32).view(torch.float32)
        cal_u = self.zp.calibrate_fp32(u32, min_zero_line_frac=0.85, force_cpu=True)
        self.assertFalse(cal_u.should_use_zplane)


class TestZPlanePatchersCpu(unittest.TestCase):
    def test_lm_head_patcher_unpatched_and_post_mxfp8_and_cli_check(self) -> None:
        mod = _load_mod("patch_lm_head_test", "patch_vllm_zplane_lm_head_sm120.py")
        stub_plain = (
            "import torch\n"
            "logger = init_logger(__name__)\n\n"
            "class DeepseekV41LLMForCausalLM(\n"
            "    object,\n"
            "):\n"
            "    def compute_logits(\n"
            "        self,\n"
            "        hidden_states: torch.Tensor,\n"
            "    ) -> torch.Tensor | None:\n"
            "        logits = self.logits_processor(self.lm_head, hidden_states)\n"
            "        return logits\n"
        )
        stub_after_mxfp8 = (
            "import torch\n"
            "logger = init_logger(__name__)\n\n"
            "class DeepseekV41LLMForCausalLM(\n"
            "    object,\n"
            "):\n"
            "    def compute_logits(\n"
            "        self,\n"
            "        hidden_states: torch.Tensor,\n"
            "    ) -> torch.Tensor | None:\n"
            "        logits = _moet_target_mxfp8_lm_head(self, hidden_states)\n"
            "        if logits is not None:\n"
            "            return logits\n"
            "        logits = self.logits_processor(self.lm_head, hidden_states)\n"
            "        return logits\n"
        )
        for src in (stub_plain, stub_after_mxfp8):
            patched = mod.patch_text(src)
            self.assertIn(mod.MARKER, patched)
            compile(patched, "<stub>", "exec")
            # Idempotent on second application
            self.assertEqual(mod.patch_text(patched), patched)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "model.py"
            p.write_text(stub_after_mxfp8, encoding="utf-8")
            r = subprocess.run(
                [sys.executable, str(HERE / "patch_vllm_zplane_lm_head_sm120.py"), "--file", str(p), "--check"],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("patch applies cleanly", r.stdout)
            self.assertEqual(p.read_text(encoding="utf-8"), stub_after_mxfp8)

        # Env guard default OFF
        ns = {"torch": torch, "logger": mock.MagicMock()}
        exec(mod.HELPER, ns)
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(ns["_moet_zplane_lm_head_requested"]())
            self.assertIsNone(ns["_moet_target_zplane_lm_head"](mock.MagicMock(), torch.zeros((1, 512), dtype=torch.bfloat16)))

    def test_bf16_linear_and_logits_processor_patcher_and_cli_check(self) -> None:
        mod = _load_mod("patch_bf16_test", "patch_vllm_zplane_bf16_sm120.py")
        stub_linear = (
            "import torch\n"
            "class LinearMethodBase: pass\n"
            "class UnquantizedLinearMethod(LinearMethodBase):\n"
            "    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:\n"
            "        if False:\n"
            "            pass\n"
            "        elif self._gemm_impl is cuda_unquantized_gemm:\n"
            "            maybe_use_skinny_gemm(layer)\n"
            "    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:\n"
            "        return self._gemm_impl(layer, x, layer.weight, bias)\n"
        )
        stub_lp = (
            "import torch\n"
            "class PluggableLayer:\n"
            "    @staticmethod\n"
            "    def register(name): return lambda cls: cls\n"
            '@PluggableLayer.register("logits_processor")\n'
            "class LogitsProcessor(PluggableLayer):\n"
            "    def _apply_head(\n"
            "        self,\n"
            "        lm_head: VocabParallelEmbedding,\n"
            "        hidden_states: torch.Tensor,\n"
            "        embedding_bias: torch.Tensor | None,\n"
            "    ) -> torch.Tensor:\n"
            '        """Project hidden states through the lm_head, honoring head_dtype."""\n'
            "        return lm_head.quant_method.apply(lm_head, hidden_states, bias=embedding_bias)\n"
        )
        p_lin = mod.patch_linear_text(stub_linear)
        self.assertIn(mod.MARKER, p_lin)
        compile(p_lin, "<linear>", "exec")
        self.assertEqual(mod.patch_linear_text(p_lin), p_lin)

        p_lp = mod.patch_logits_processor_text(stub_lp)
        self.assertIn(mod.MARKER, p_lp)
        compile(p_lp, "<logits_processor>", "exec")
        self.assertEqual(mod.patch_logits_processor_text(p_lp), p_lp)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "model_executor/layers").mkdir(parents=True)
            (root / "model_executor/layers/linear.py").write_text(stub_linear, encoding="utf-8")
            (root / "model_executor/layers/logits_processor.py").write_text(stub_lp, encoding="utf-8")
            r = subprocess.run(
                [sys.executable, str(HERE / "patch_vllm_zplane_bf16_sm120.py"), "--root", str(root), "--check"],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("2 file(s) patch cleanly", r.stdout)

        ns_lin = {"torch": torch}
        exec(mod.LINEAR_HELPERS, ns_lin)
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(ns_lin["_moet_zplane_bf16_requested"]())
            self.assertIsNone(ns_lin["_moet_zplane_try_apply"](mock.MagicMock(), torch.zeros((2, 512), dtype=torch.bfloat16)))

    def test_kv_patcher_and_cli_check(self) -> None:
        mod = _load_mod("patch_kv_test", "patch_vllm_zplane_kv_sm120.py")
        stub_fa = (
            "import torch\n"
            "class AttentionImpl: pass\n"
            "class FlashAttentionImpl(AttentionImpl):\n"
            "    def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):\n"
            "        reshape_and_cache_flash(\n"
            "            key,\n"
            "            value,\n"
            "            key_cache,\n"
            "            value_cache,\n"
            "            slot_mapping,\n"
            "            self.kv_cache_dtype,\n"
            "            layer._k_scale,\n"
            "            layer._v_scale,\n"
            "        )\n"
        )
        patched = mod.patch_text(stub_fa)
        self.assertIn(mod.MARKER, patched)
        compile(patched, "<flash_attn>", "exec")
        self.assertEqual(mod.patch_text(patched), patched)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "flash_attn.py"
            p.write_text(stub_fa, encoding="utf-8")
            r = subprocess.run(
                [sys.executable, str(HERE / "patch_vllm_zplane_kv_sm120.py"), "--file", str(p), "--check"],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("patch applies cleanly", r.stdout)

        ns = {"torch": torch}
        exec(mod.HELPERS, ns)
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(ns["_moet_zplane_kv_requested"]())


class TestZPlaneSplitKRouterCpu(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.zp = _load_mod("zplane_bf16_sm120_splitk_cpu_test", "zplane_bf16_sm120.py")
        bf16_path = HERE.parent / "dsv41_sm120" / "bf16_gemm" / "bf16_replica_gemm_sm120.py"
        spec = importlib.util.spec_from_file_location("bf16_replica_gemm_sm120_cpu_test", str(bf16_path))
        assert spec and spec.loader
        cls.bf16_rep = importlib.util.module_from_spec(spec)
        sys.modules["bf16_replica_gemm_sm120_cpu_test"] = cls.bf16_rep
        spec.loader.exec_module(cls.bf16_rep)

    def test_router_switches_default_off_and_exact_on(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(self.zp.zplane_router_sites(), frozenset())
            self.assertTrue(self.zp.zplane_router_exact_enabled())
            self.bf16_rep._zplane_router_sites.cache_clear()
            self.assertEqual(self.bf16_rep._zplane_router_sites(), frozenset())

        with mock.patch.dict(
            os.environ,
            {
                "VLLM_MOET_ZPLANE_ROUTER_SITES": "router, compressor",
                "VLLM_MOET_ZPLANE_ROUTER_EXACT": "0",
            },
            clear=True,
        ):
            self.assertEqual(self.zp.zplane_router_sites(), frozenset({"router", "compressor"}))
            self.assertFalse(self.zp.zplane_router_exact_enabled())
            self.bf16_rep._zplane_router_sites.cache_clear()
            self.assertEqual(self.bf16_rep._zplane_router_sites(), frozenset({"router", "compressor"}))
        self.bf16_rep._zplane_router_sites.cache_clear()

    def test_m8k64_and_m16k32_non_cuda_fallback(self) -> None:
        g = torch.Generator().manual_seed(7)
        w = (torch.randn((384, 5120), generator=g, dtype=torch.float32) * 0.02).to(torch.bfloat16)
        pw8 = self.zp.ZPlaneM8K64ExactWeight.from_tensor(w)
        self.assertFalse(pw8.active)
        self.assertEqual(pw8.fallback_reason, "non_cuda_tensor")
        pw16 = self.zp.ZPlaneM16K32Weight.from_tensor(w)
        self.assertFalse(pw16.active)
        self.assertEqual(pw16.fallback_reason, "non_cuda_tensor")


if __name__ == "__main__":
    unittest.main()
