#!/usr/bin/env python3
"""CPU-only unit tests for docker/sm120/run-glm53-exl3.sh (4-GPU lean profiles,
RAM auto-sizing for 64/128/256/512/751 GiB hosts, dual-instance 2x4 GPU isolation,
prompt_logprobs-safe preset, 8-GPU profile, and fail-closed input validation).
"""
from __future__ import annotations

import os
import subprocess
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LAUNCHER = os.path.join(REPO_ROOT, "docker", "sm120", "run-glm53-exl3.sh")


def run_dry(extra_env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.update(
        {
            "MODEL_DIR": "/srv/models/glm53-base",
            "EXL3_CKPT_DIR": "/srv/models/glm53-exl3-3.24",
            "EXL3_BUNDLE_DIR": "/srv/bundles/glm53-exl3",
            "DRY": "1",
        }
    )
    env.update(extra_env)
    return subprocess.run(["bash", LAUNCHER], env=env, text=True, capture_output=True)


class TestGlm53Launcher(unittest.TestCase):
    def test_4gpu_lean_128gib_ram(self):
        r = run_dry({"GPUS": "0,1,2,3", "MEM_AVAIL_GB_OVERRIDE": "112", "X4C_FAST_SO": "/srv/libexl3_x4c_fast.so"})
        self.assertEqual(r.returncode, 0, r.stderr)
        out = r.stdout
        self.assertIn("--tensor-parallel-size 4", out)
        self.assertIn("--pipeline-parallel-size 1", out)
        self.assertIn("--decode-context-parallel-size 2", out)
        self.assertIn("--max-model-len 524288", out)
        self.assertIn("--gpu-memory-utilization 0.96", out)
        self.assertIn("--max-num-batched-tokens 4096", out)
        self.assertIn("VLLM_TQ_EXL3_X4C_CHUNK=128", out)
        self.assertIn("VLLM_TQ_INDEXER_TP_SPLIT=32768", out)
        self.assertIn("VLLM_TQ_FAIR_PREFILL_SHARE=0.5", out)
        self.assertIn("VLLM_TQ_FAIR_PREFILL_CHUNK=512", out)
        self.assertIn("VLLM_TQ_EXL3_X4C_FAST_SO=/opt/x4c-fast/libexl3_x4c_fast.so", out)
        self.assertIn("VLLM_TQ_EXL3_MIXED_WIDE_PAR=0", out)
        self.assertIn("VLLM_TQ_EXL3_SLAB_MB=128", out)
        self.assertIn("tools/glm53_sm120/exl3_ckpt.py:/opt/exl3/exl3_ckpt.py:ro", out)
        self.assertIn("tools/dsv41_sm120/moe_l2:/opt/vllm-moet/dsv41_sm120/moe_l2:ro", out)
        self.assertIn("VLLM_MOET_VMM_COMPRESS=0", out)
        self.assertIn("vmm_comp=0(prealloc=0)", out)
        self.assertNotIn("VLLM_TQ_EXL3_X4C_PREALLOC=1", out)
        self.assertIn("VLLM_MOET_HOST_2M_PTE=off", out)
        self.assertIn("host_2m=off", out)
        self.assertIn("uk3_m16x4cf_k6144_n512.cubin", out)
        self.assertIn("exl3-m8-l2ef/uk3_m8w_k6144_n512.cubin", out)
        self.assertIn("exl3-m8-l2ef/dk4_m8g_k512_n6144.cubin", out)
        self.assertIn("gpu_worker_single_mmap.py", out)
        self.assertIn("kv_offload=72GiB", out)  # 112 - 40 spare = 72 GiB (~1.2M tok at 60 KiB/tok)
        self.assertIn("--ipc private", out)

    def test_m8_l2ef_opt_out(self):
        r = run_dry({"GPUS": "0,1,2,3", "M8_L2EF": "0", "MEM_AVAIL_GB_OVERRIDE": "235"})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("m8l2ef=0", r.stdout)
        self.assertNotIn("exl3-m8-l2ef/", r.stdout)

    def test_4gpu_ram_tiers(self):
        # 64 GiB host (~55 GiB avail) -> offload auto-disabled cleanly
        r64 = run_dry({"GPUS": "0,1,2,3", "MEM_AVAIL_GB_OVERRIDE": "55"})
        self.assertEqual(r64.returncode, 0, r64.stderr)
        self.assertIn("kv_offload=0GiB", r64.stdout)
        self.assertNotIn("--kv-transfer-config", r64.stdout)

        # 256 GiB host (~235 GiB avail) -> 235 - 64 = 171 GiB
        r256 = run_dry({"GPUS": "0,1,2,3", "MEM_AVAIL_GB_OVERRIDE": "235"})
        self.assertEqual(r256.returncode, 0, r256.stderr)
        self.assertIn("kv_offload=171GiB", r256.stdout)

        # 512 GiB host (~480 GiB avail) -> 480 - 64 = 416 GiB
        r512 = run_dry({"GPUS": "0,1,2,3", "MEM_AVAIL_GB_OVERRIDE": "480"})
        self.assertEqual(r512.returncode, 0, r512.stderr)
        self.assertIn("kv_offload=416GiB", r512.stdout)

        # 751 GiB host (~700 GiB avail) -> capped at 540 GiB
        r751 = run_dry({"GPUS": "0,1,2,3", "MEM_AVAIL_GB_OVERRIDE": "700"})
        self.assertEqual(r751.returncode, 0, r751.stderr)
        self.assertIn("kv_offload=540GiB", r751.stdout)

    def test_4gpu_prompt_logprobs_safe(self):
        r = run_dry({"GPUS": "0,1,2,3", "PROMPT_LOGPROBS_SAFE": "1", "MEM_AVAIL_GB_OVERRIDE": "235"})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("--max-num-batched-tokens 2048", r.stdout)
        self.assertIn("VLLM_TQ_EXL3_X4C_CHUNK=96", r.stdout)

    def test_2x4gpu_dual_instance_isolation(self):
        r = run_dry(
            {
                "GPUS": "4,5,6,7",
                "NAME": "glm53-4c-b",
                "PORT": "8001",
                "KV_OFFLOAD_GB": "270",
                "CPUS": "64-127",
                "CPUSET_MEMS": "1",
                "MEM_AVAIL_GB_OVERRIDE": "700",
            }
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("--name glm53-4c-b", r.stdout)
        self.assertIn("--port 8001", r.stdout)
        self.assertIn("--ipc private", r.stdout)
        self.assertIn("--cpuset-cpus 64-127", r.stdout)
        self.assertIn("--cpuset-mems 1", r.stdout)
        self.assertIn("kv_offload=270GiB", r.stdout)

    def test_8gpu_full_preset(self):
        r = run_dry({"GPUS": "0,1,2,3,4,5,7,8", "MEM_AVAIL_GB_OVERRIDE": "700"})
        self.assertEqual(r.returncode, 0, r.stderr)
        import shlex
        argv = shlex.split(r.stdout.splitlines()[1])
        self.assertIn('"device=0,1,2,3,4,5,7,8"', argv)
        self.assertIn("VLLM_PP_LAYER_PARTITION=41,37", argv)
        self.assertIn("--pipeline-parallel-size", argv)
        self.assertEqual(argv[argv.index("--pipeline-parallel-size") + 1], "2")
        self.assertEqual(argv[argv.index("--decode-context-parallel-size") + 1], "1")
        self.assertEqual(argv[argv.index("--max-model-len") + 1], "1048576")
        self.assertIn("VLLM_TQ_EXL3_X4C_CHUNK=188", argv)
        self.assertIn("VLLM_TQ_FAIR_PREFILL_CHUNK=1024", argv)
        self.assertEqual(argv[argv.index("--ipc") + 1], "host")

    def test_4gpu_750k_exl3_308_override(self):
        r = run_dry(
            {
                "GPUS": "0,1,2,3",
                "EXL3_CKPT_DIR": "/srv/models/glm53-exl3-3.08",
                "X4C_FAST_SO": "/srv/libexl3_x4c_fast.so",
                "GPU_UTIL": "0.97",
                "MAX_MODEL_LEN": "768000",
                "EXL3_SLAB_MB": "128",
                "MEM_AVAIL_GB_OVERRIDE": "700",
            }
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("--max-model-len 768000", r.stdout)
        self.assertIn("--gpu-memory-utilization 0.97", r.stdout)
        self.assertIn("VLLM_TQ_EXL3_SLAB_MB=128", r.stdout)

    def test_vmm_compress_and_x4c_prealloc_opt_in(self):
        import shlex

        # Primary env var VLLM_MOET_VMM_COMPRESS=1 + X4C_PREALLOC=1 with X4C_FAST_SO
        r = run_dry(
            {
                "GPUS": "0,1,2,3",
                "X4C_FAST_SO": "/srv/libexl3_x4c_fast.so",
                "VLLM_MOET_VMM_COMPRESS": "1",
                "X4C_PREALLOC": "1",
                "MEM_AVAIL_GB_OVERRIDE": "700",
            }
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        argv = shlex.split(r.stdout.splitlines()[1])
        self.assertIn("VLLM_MOET_VMM_COMPRESS=1", argv)
        self.assertIn("VLLM_TQ_EXL3_X4C_PREALLOC=1", argv)
        self.assertIn("vmm_comp=1(prealloc=1)", r.stdout.splitlines()[0])
        self.assertTrue(
            any(a.endswith("tools/dsv41_sm120/moe_l2:/opt/vllm-moet/dsv41_sm120/moe_l2:ro") for a in argv),
            argv,
        )
        # No duplicate /opt/exl3/exl3_tier.py mounts when X4C_FAST_SO is also set
        tier_mounts = [a for a in argv if a.endswith(":/opt/exl3/exl3_tier.py:ro")]
        self.assertEqual(len(tier_mounts), 1, tier_mounts)

        # Short alias VMM_COMPRESS=1 without X4C_FAST_SO still mounts VMM-aware exl3_tier.py + exl3_ckpt.py
        r_alias = run_dry({"GPUS": "0,1,2,3", "VMM_COMPRESS": "1", "MEM_AVAIL_GB_OVERRIDE": "235"})
        self.assertEqual(r_alias.returncode, 0, r_alias.stderr)
        argv_a = shlex.split(r_alias.stdout.splitlines()[1])
        self.assertIn("VLLM_MOET_VMM_COMPRESS=1", argv_a)
        self.assertEqual(len([a for a in argv_a if a.endswith(":/opt/exl3/exl3_tier.py:ro")]), 1)
        self.assertEqual(len([a for a in argv_a if a.endswith(":/opt/exl3/exl3_ckpt.py:ro")]), 1)

        # Explicit VLLM_MOET_VMM_COMPRESS=0 takes precedence over VMM_COMPRESS=1
        r_off = run_dry(
            {
                "GPUS": "0,1,2,3",
                "VLLM_MOET_VMM_COMPRESS": "0",
                "VMM_COMPRESS": "1",
                "MEM_AVAIL_GB_OVERRIDE": "235",
            }
        )
        self.assertEqual(r_off.returncode, 0, r_off.stderr)
        self.assertIn("VLLM_MOET_VMM_COMPRESS=0", r_off.stdout)

    def test_host_2m_pte_vmm_only_opt_in_and_uvm_refusal(self):
        import shlex

        # Opt-in VMM mode binds engram_2m_pte helper and passes VLLM_MOET_HOST_2M_PTE=vmm
        r_vmm = run_dry({"GPUS": "0,1,2,3", "HOST_2M_PTE": "vmm", "MEM_AVAIL_GB_OVERRIDE": "235"})
        self.assertEqual(r_vmm.returncode, 0, r_vmm.stderr)
        argv = shlex.split(r_vmm.stdout.splitlines()[1])
        self.assertIn("VLLM_MOET_HOST_2M_PTE=vmm", argv)
        self.assertIn("host_2m=vmm", r_vmm.stdout.splitlines()[0])
        self.assertTrue(
            any(a.endswith("tools/dsv41_sm120/engram_2m_pte:/opt/vllm-moet/dsv41_sm120/engram_2m_pte:ro") for a in argv),
            argv,
        )

        # Fail-closed refusal of mode=uvm (both short alias and full env var, case-insensitive)
        for env_key, env_val in (
            ("HOST_2M_PTE", "uvm"),
            ("VLLM_MOET_HOST_2M_PTE", "uvm"),
            ("HOST_2M_PTE", "UVM"),
        ):
            r_uvm = run_dry({"GPUS": "0,1,2,3", env_key: env_val, "MEM_AVAIL_GB_OVERRIDE": "235"})
            self.assertNotEqual(r_uvm.returncode, 0, f"{env_key}={env_val} must be refused")
            self.assertIn("refused", r_uvm.stderr.lower())

    def test_baked_image_and_unified_hf_dir(self):
        import shlex

        env = os.environ.copy()
        for k in ("EXL3_CKPT_DIR", "EXL3_BUNDLE_DIR", "X4C_FAST_SO", "BAKED", "IMAGE"):
            env.pop(k, None)
        env.update(
            {
                "GPUS": "0,1,2,3",
                "MODEL_DIR": "/srv/models/GLM-5.3-EXL3-3.08bpw",
                "GPU_UTIL": "0.97",
                "MAX_MODEL_LEN": "768000",
                "MEM_AVAIL_GB_OVERRIDE": "235",
                "DRY": "1",
            }
        )
        r = subprocess.run(["bash", LAUNCHER], env=env, text=True, capture_output=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("baked=1", r.stdout.splitlines()[0])
        self.assertIn("x4c_fast=1", r.stdout.splitlines()[0])
        argv = shlex.split(r.stdout.splitlines()[1])
        self.assertIn("/srv/models/GLM-5.3-EXL3-3.08bpw/base:/model:ro", argv)
        self.assertIn("/srv/models/GLM-5.3-EXL3-3.08bpw/exl3:/exl3ckpt:ro", argv)
        self.assertIn("ghcr.io/kacper-daftcode/vllm-moet:glm53-exl3-r1", argv)
        self.assertIn("VLLM_TQ_EXL3_X4C_FAST_SO=/opt/x4c-fast/libexl3_x4c_fast.so", argv)
        self.assertIn("VLLM_TQ_EXL3_SLAB_MB=128", argv)
        # Zero external bundle bind mounts in baked mode
        self.assertFalse(any(":/opt/exl3:" in a or ":/opt/fd:" in a for a in argv), argv)

    def test_fail_closed_inputs(self):
        self.assertNotEqual(run_dry({"GPUS": "all"}).returncode, 0)
        self.assertNotEqual(run_dry({"GPUS": "0,1"}).returncode, 0)
        self.assertNotEqual(run_dry({"GPUS": "0,1,2,3", "MAX_SEQS": "64"}).returncode, 0)
        self.assertNotEqual(run_dry({"GPUS": "0,1,2,3", "FAIR_SHARE": "1.5"}).returncode, 0)
        self.assertNotEqual(run_dry({"GPUS": "0,1,2,3", "M8_L2EF": "2"}).returncode, 0)
        self.assertNotEqual(run_dry({"GPUS": "0,1,2,3", "MIXED_WIDE_PAR": "2"}).returncode, 0)
        self.assertNotEqual(run_dry({"GPUS": "0,1,2,3", "EXL3_SLAB_MB": "96"}).returncode, 0)
        self.assertNotEqual(run_dry({"GPUS": "0,1,2,3", "VLLM_MOET_VMM_COMPRESS": "2"}).returncode, 0)
        self.assertNotEqual(run_dry({"GPUS": "0,1,2,3", "VMM_COMPRESS": "yes"}).returncode, 0)
        self.assertNotEqual(run_dry({"GPUS": "0,1,2,3", "X4C_PREALLOC": "2"}).returncode, 0)
        self.assertNotEqual(run_dry({"GPUS": "0,1,2,3", "HOST_2M_PTE": "invalid"}).returncode, 0)


if __name__ == "__main__":
    unittest.main()
