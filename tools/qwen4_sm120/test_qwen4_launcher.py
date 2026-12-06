#!/usr/bin/env python3
"""CPU-only unit tests for docker/sm120/run-qwen4-5090.sh."""
from __future__ import annotations

import os
import shlex
import subprocess
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LAUNCHER = os.path.join(REPO_ROOT, "docker", "sm120", "run-qwen4-5090.sh")


def run_dry(extra_env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    for k in ("EXL3_CKPT_DIR", "EXL3_REPO", "KV_CACHE_MEMORY", "TRELLIS_CPU_RAM", "HOST_2M_PTE", "HOST_RAM_GIB_OVERRIDE"):
        env.pop(k, None)
    env.update({"GPUS": "0", "MODEL_DIR": "/srv/models/Qwen4-35B-A3B-EXL3-5.75-d7", "DRY": "1"})
    env.update(extra_env)
    return subprocess.run(["bash", LAUNCHER], env=env, text=True, capture_output=True)


class TestQwen4Launcher(unittest.TestCase):
    def test_unified_hf_dir_and_baked_exl3(self):
        r = run_dry({})
        self.assertEqual(r.returncode, 0, r.stderr)
        argv = shlex.split(r.stdout)
        self.assertIn("/srv/models/Qwen4-35B-A3B-EXL3-5.75-d7/base", argv)
        self.assertIn("/srv/models/Qwen4-35B-A3B-EXL3-5.75-d7/exl3:/exl3-ckpt:ro", argv)
        self.assertIn("VLLM_MOET_EXL3_REPO=/opt/exllamav3", argv)
        # Baked image needs no host /opt/exllamav3 bind mount
        self.assertFalse(any(a.endswith(":/opt/exllamav3:ro") for a in argv), argv)
        self.assertIn("ghcr.io/kacper-daftcode/vllm-moet:qwen4-exl3-tkv-r1", argv)

    def test_split_dirs_and_exl3_repo_override(self):
        r = run_dry(
            {
                "MODEL_DIR": "/srv/models/qwen4-base",
                "EXL3_CKPT_DIR": "/srv/models/qwen4-exl3",
                "EXL3_REPO": "/opt/custom-exl3",
            }
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        argv = shlex.split(r.stdout)
        self.assertIn("/srv/models/qwen4-base", argv)
        self.assertIn("/srv/models/qwen4-exl3:/exl3-ckpt:ro", argv)
        self.assertIn("/opt/custom-exl3:/opt/exllamav3:ro", argv)

    def test_cold_ram_1m_ram_autosizing(self):
        r64 = run_dry({"TRELLIS_CPU_RAM": "1", "MAX_MODEL_LEN": "1048576", "HOST_RAM_GIB_OVERRIDE": "64"})
        self.assertEqual(r64.returncode, 0, r64.stderr)
        argv64 = shlex.split(r64.stdout)
        self.assertIn("VLLM_QWEN4_TRELLIS_CPU_RAM=1", argv64)
        self.assertIn("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128", argv64)
        self.assertEqual(argv64[argv64.index("--kv-cache-memory") + 1], "900M")

        r256 = run_dry({"TRELLIS_CPU_RAM": "1", "MAX_MODEL_LEN": "1048576", "HOST_RAM_GIB_OVERRIDE": "256"})
        self.assertEqual(r256.returncode, 0, r256.stderr)
        argv256 = shlex.split(r256.stdout)
        self.assertEqual(argv256[argv256.index("--kv-cache-memory") + 1], "3000M")

    def test_fail_closed_validation(self):
        self.assertNotEqual(run_dry({"GPUS": "all"}).returncode, 0)
        self.assertNotEqual(run_dry({"GPUS": "0,1"}).returncode, 0)
        self.assertNotEqual(run_dry({"HOST_2M_PTE": "bogus"}).returncode, 0)


if __name__ == "__main__":
    unittest.main()
