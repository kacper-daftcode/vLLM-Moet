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
            self.assertEqual(self.zp.zplane_bf16_max_m(), 4)
            self.assertEqual(self.zp.zplane_lmhead_max_m(), 8)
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
            self.assertEqual(self.zp.zplane_bf16_max_m(), 4)
            # With VLLM_MOET_ZPLANE_BF16=yes and no VLLM_MOET_ZPLANE_LMHEAD_MAX_M, lm_head keeps M <= 8
            self.assertEqual(self.zp.zplane_lmhead_max_m(), 8)
            self.assertFalse(self.zp.zplane_keep_raw())

        with mock.patch.dict(
            os.environ,
            {
                "VLLM_MOET_ZPLANE_LMHEAD": "1",
                "VLLM_MOET_ZPLANE_MAX_M": "6",
            },
            clear=True,
        ):
            self.assertEqual(self.zp.zplane_bf16_max_m(), 6)
            self.assertEqual(self.zp.zplane_lmhead_max_m(), 6)

        with mock.patch.dict(
            os.environ,
            {
                "VLLM_MOET_ZPLANE_BF16": "1",
                "VLLM_MOET_ZPLANE_LMHEAD_MAX_M": "6",
            },
            clear=True,
        ):
            self.assertEqual(self.zp.zplane_bf16_max_m(), 4)
            self.assertEqual(self.zp.zplane_lmhead_max_m(), 6)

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
        if bf16_path.is_file():
            spec = importlib.util.spec_from_file_location("bf16_replica_gemm_sm120_cpu_test", str(bf16_path))
            assert spec and spec.loader
            cls.bf16_rep = importlib.util.module_from_spec(spec)
            sys.modules["bf16_replica_gemm_sm120_cpu_test"] = cls.bf16_rep
            spec.loader.exec_module(cls.bf16_rep)
        else:
            cls.bf16_rep = None

    def test_router_switches_default_off_and_exact_on(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(self.zp.zplane_router_sites(), frozenset())
            self.assertTrue(self.zp.zplane_router_exact_enabled())
            if self.bf16_rep is not None:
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
            if self.bf16_rep is not None:
                self.bf16_rep._zplane_router_sites.cache_clear()
                self.assertEqual(self.bf16_rep._zplane_router_sites(), frozenset({"router", "compressor"}))
        if self.bf16_rep is not None:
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


class TestZPlaneWiringCpu(unittest.TestCase):
    """Verify Dockerfile & launcher Zero-Plane 12+4 wiring (default OFF, fail-closed, .ENL2 check)."""

    def _repo_root(self) -> Path | None:
        cand = HERE.parents[1]
        if (cand / "Dockerfile.sm120-dsv41-nightly").is_file() and (cand / "docker/sm120/run-dsv41.sh").is_file():
            return cand
        return None

    def test_enl2_fix_present_in_cuda_source(self) -> None:
        cu_src = (HERE / "zplane_bf16_sm120.cu").read_text(encoding="utf-8")
        self.assertIn("ld.global.ca.L2::256B.v4.b32", cu_src)
        self.assertIn("ld.global.ca.L2::256B.v2.b32", cu_src)

    def test_dockerfiles_and_launchers_opt_in_default_off(self) -> None:
        root = self._repo_root()
        if root is None:
            self.skipTest("not running inside full repo tree")

        df_ds = (root / "Dockerfile.sm120-dsv41-nightly").read_text(encoding="utf-8")
        for tok in (
            "COPY tools/sm120_zplane/ /opt/vllm-moet/sm120_zplane/",
            "ARG VLLM_MOET_ZPLANE_PATCH=1",
            "libzplane_bf16_sm120.so",
            "patch_vllm_zplane_lm_head_sm120.py --check",
            'com.vllm-moet.sm120-zplane="${VLLM_MOET_ZPLANE_PATCH}"',
        ):
            self.assertIn(tok, df_ds)

        df_rp = (root / "Dockerfile.sm120-ripple").read_text(encoding="utf-8")
        for tok in (
            "COPY tools/sm120_zplane/ /opt/vllm-moet/sm120_zplane/",
            "ARG VLLM_MOET_RIPPLE_ZPLANE_PATCH=1",
            "libzplane_bf16_sm120.so",
            "patch_vllm_zplane_bf16_sm120.py --check",
            'com.vllm-moet.ripple.zplane="${VLLM_MOET_RIPPLE_ZPLANE_PATCH}"',
        ):
            self.assertIn(tok, df_rp)

        run_ds = root / "docker/sm120/run-dsv41.sh"
        run_rp = root / "docker/sm120/run-ripple.sh"
        for sh in (run_ds, run_rp):
            r = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, f"bash -n failed for {sh}: {r.stderr}")

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            bin_dir = tdp / "bin"
            model_dir = tdp / "model"
            cache_dir = tdp / "cache"
            bin_dir.mkdir()
            model_dir.mkdir()
            (model_dir / "config.json").write_text("{}", encoding="utf-8")
            argv_log = tdp / "docker_argv.txt"
            mock_docker = bin_dir / "docker"
            mock_docker.write_text(
                "#!/usr/bin/env bash\nset -euo pipefail\n"
                'cmd="${1:-}"\n'
                'if [[ "$cmd" == "ps" || "$cmd" == "rm" ]]; then exit 0; fi\n'
                'if [[ "$cmd" == "image" && "${2:-}" == "inspect" ]]; then\n'
                '  if [[ "$*" == *"com.vllm-moet.kv-mode"* ]]; then echo "upstream"; fi\n'
                '  if [[ "$*" == *"com.vllm-moet.v41-kv-records"* ]]; then echo "interleaved"; fi\n'
                "  exit 0\nfi\n"
                f'if [[ "$cmd" == "run" ]]; then printf "%s\\n" "$@" > "{argv_log}"; exit 0; fi\n',
                encoding="utf-8",
            )
            mock_docker.chmod(0o755)

            base_env = {
                "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
                "MODEL_DIR": str(model_dir),
                "CACHE_DIR": str(cache_dir),
                "RUNTIME_AB_KEEP_FILE": "1",
            }

            # DS4.1 default OFF
            env = dict(base_env, SERVED="1")
            r = subprocess.run(["bash", str(run_ds)], env=env, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            argv = argv_log.read_text(encoding="utf-8").splitlines()
            self.assertIn("VLLM_MOET_ZPLANE_ROUTER_SITES=", argv)
            self.assertIn("VLLM_MOET_ZPLANE_LMHEAD=0", argv)

            # DS4.1 opt-in router + EXTRA_DOCKER_ARGS override order
            env = dict(base_env, SERVED="1", ZPLANE_ROUTER_SITES="router,compressor",
                       EXTRA_DOCKER_ARGS="-e VLLM_MOET_ZPLANE_ROUTER_SITES=router")
            r = subprocess.run(["bash", str(run_ds)], env=env, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            argv = argv_log.read_text(encoding="utf-8").splitlines()
            i_set = argv.index("VLLM_MOET_ZPLANE_ROUTER_SITES=router,compressor")
            i_ovr = argv.index("VLLM_MOET_ZPLANE_ROUTER_SITES=router")
            self.assertLess(i_set, i_ovr)
            self.assertIn("VLLM_MOET_ZPLANE_ROUTER_EXACT=1", argv)
            self.assertIn("VLLM_MOET_ZPLANE_SO=/opt/vllm-moet/sm120_zplane/libzplane_bf16_sm120.so", argv)

            # DS4.1 fail-closed bad inputs
            r = subprocess.run(["bash", str(run_ds)], env=dict(base_env, ZPLANE_ROUTER_SITES="bad;cmd"),
                               capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)
            r = subprocess.run(["bash", str(run_ds)], env=dict(base_env, ZPLANE_LMHEAD="2"),
                               capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)

            # Ripple default OFF
            r = subprocess.run(["bash", str(run_rp)], env=dict(base_env), capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            argv = argv_log.read_text(encoding="utf-8").splitlines()
            self.assertIn("VLLM_MOET_ZPLANE_BF16=0", argv)
            self.assertIn("VLLM_MOET_ZPLANE_LMHEAD=0", argv)

            # Ripple opt-in BF16 ON (default ZPLANE_MAX_M=4 avoids M=8 crossover on small linears)
            env = dict(base_env, ZPLANE_BF16="1", ZPLANE_BF16_SITES="qkg_proj,o_proj")
            r = subprocess.run(["bash", str(run_rp)], env=env, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            argv = argv_log.read_text(encoding="utf-8").splitlines()
            self.assertIn("VLLM_MOET_ZPLANE_BF16=1", argv)
            self.assertIn("VLLM_MOET_ZPLANE_BF16_SITES=qkg_proj,o_proj", argv)
            self.assertIn("VLLM_MOET_ZPLANE_MAX_M=4", argv)
            self.assertIn("VLLM_MOET_ZPLANE_SO=/opt/vllm-moet/sm120_zplane/libzplane_bf16_sm120.so", argv)

            # Ripple opt-in lm_head-only ON (retains M <= 8 on 640 MiB lm_head)
            env = dict(base_env, ZPLANE_LMHEAD="1")
            r = subprocess.run(["bash", str(run_rp)], env=env, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            argv = argv_log.read_text(encoding="utf-8").splitlines()
            self.assertIn("VLLM_MOET_ZPLANE_BF16=0", argv)
            self.assertIn("VLLM_MOET_ZPLANE_LMHEAD=1", argv)
            self.assertIn("VLLM_MOET_ZPLANE_MAX_M=8", argv)
            self.assertIn("VLLM_MOET_ZPLANE_SO=/opt/vllm-moet/sm120_zplane/libzplane_bf16_sm120.so", argv)

            # Ripple explicit ZPLANE_MAX_M override honored
            env = dict(base_env, ZPLANE_BF16="1", ZPLANE_MAX_M="2")
            r = subprocess.run(["bash", str(run_rp)], env=env, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            argv = argv_log.read_text(encoding="utf-8").splitlines()
            self.assertIn("VLLM_MOET_ZPLANE_MAX_M=2", argv)

            # Ripple fail-closed bad ZPLANE_MAX_M
            r = subprocess.run(["bash", str(run_rp)], env=dict(base_env, ZPLANE_MAX_M="16"),
                               capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)


if __name__ == "__main__":
    unittest.main()
