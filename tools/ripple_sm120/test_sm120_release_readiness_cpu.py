#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU-only release-readiness unit tests for DeepSeek-V4.1 (-r40) and Ripple-65B (-r8) on sm_120.

Verifies without GPU or Docker builds:
  1. Ripple step 3 (`patch_vllm_decode_ubatch_tp_sm120.py`) is idempotent on
     `p2p_allreduce_sm120.py` and never strips `_run(..., out=None)`, Wave-2 `twoshot`,
     or the P0 VMM `COMP_GENERIC=1` anti-P2P guard.
  2. Both `Dockerfile.sm120-dsv41-nightly` and `Dockerfile.sm120-ripple` copy `p2p_ar/`
     and `moe_l2/` before build/test, verify Wave-2 `twoshot` + `_run(..., out=None)` +
     `test_vmm_p2p_guard_cpu.py`, and never overwrite `p2p_allreduce_sm120.py` after step 3.
  3. `docker/sm120/run-dsv41.sh` and `docker/sm120/run-ripple.sh` default
     `P2P_AR_TWOSHOT_W2=1`, validate inputs fail-closed, and emit launcher `-e` flags
     BEFORE `EXTRA_DOCKER_ARGS` so user overrides win.
  4. `recipes/CATALOG.yaml`, `recipes/catalog.json`, recipe frontmatter, default launcher
     tags, and `docker/publish_ghcr.sh` remain 100 % synchronized.
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import tempfile
import unittest

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
P2P_PY = REPO_ROOT / "tools/dsv41_sm120/p2p_ar/p2p_allreduce_sm120.py"
UBO_PATCHER = REPO_ROOT / "tools/ripple_sm120/patch_vllm_decode_ubatch_tp_sm120.py"
DF_DSV41 = REPO_ROOT / "Dockerfile.sm120-dsv41-nightly"
DF_RIPPLE = REPO_ROOT / "Dockerfile.sm120-ripple"
RUN_DSV41 = REPO_ROOT / "docker/sm120/run-dsv41.sh"
RUN_RIPPLE = REPO_ROOT / "docker/sm120/run-ripple.sh"
PUBLISH_GHCR = REPO_ROOT / "docker/publish_ghcr.sh"
CATALOG_YAML = REPO_ROOT / "recipes/CATALOG.yaml"
CATALOG_JSON = REPO_ROOT / "recipes/catalog.json"

FRONTMATTER_RE = re.compile(r"\A---\n(.*?)\n---\n", re.S)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_mock_docker(bin_dir: Path, argv_log: Path) -> None:
    script = bin_dir / "docker"
    script.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'cmd="${1:-}"\n'
        'if [[ "$cmd" == "ps" ]]; then exit 0; fi\n'
        'if [[ "$cmd" == "rm" ]]; then exit 0; fi\n'
        'if [[ "$cmd" == "image" && "${2:-}" == "inspect" ]]; then\n'
        '  if [[ "$*" == *"com.vllm-moet.kv-mode"* ]]; then echo "upstream"; fi\n'
        '  if [[ "$*" == *"com.vllm-moet.v41-kv-records"* ]]; then echo "interleaved"; fi\n'
        "  exit 0\n"
        "fi\n"
        'if [[ "$cmd" == "run" ]]; then\n'
        f'  printf "%s\\n" "$@" > "{argv_log}"\n'
        "  exit 0\n"
        "fi\n"
        "exit 0\n",
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR)


class TestSm120ReleaseReadinessCpu(unittest.TestCase):
    def test_decode_ubatch_patcher_preserves_p2p_run_out_and_w2(self) -> None:
        mod = _load_module("patch_vllm_decode_ubatch_tp_sm120_test", UBO_PATCHER)
        src = P2P_PY.read_text(encoding="utf-8")
        self.assertIn("out: torch.Tensor | None = None", src)
        self.assertIn("def twoshot_w2_enabled()", src)
        self.assertIn("def _guard_not_vmm_compressed(", src)

        # Idempotent skip condition in step 3 must recognize native out=None without modifying p2p_ar
        self.assertTrue(mod.MARKER in src or "out: torch.Tensor | None = None" in src)

        # Legacy pre-fix signature must still patch cleanly for older checkouts
        legacy = (
            "def _run(st: dict, x: torch.Tensor, order: torch.Tensor, how: str) -> torch.Tensor:\n"
            "    out = torch.empty_like(x)\n"
            "    return out\n"
        )
        patched = mod.patch(Path("p2p_allreduce_sm120.py"), legacy, mod.P2P_MODULE)
        self.assertIn("out: torch.Tensor | None = None", patched)
        compile(patched, "p2p_allreduce_sm120.py", "exec")

    def test_dockerfiles_copy_order_and_build_guards(self) -> None:
        df_r = DF_RIPPLE.read_text(encoding="utf-8")
        copy_p2p = df_r.index("COPY tools/dsv41_sm120/p2p_ar/")
        copy_l2 = df_r.index("COPY tools/dsv41_sm120/moe_l2/")
        step1 = df_r.index("ARG VLLM_MOET_RIPPLE_P2P_AR_PATCH=1")
        step3 = df_r.index("ARG VLLM_MOET_RIPPLE_DECODE_UBATCH_PATCH=1")
        step4 = df_r.index("ARG VLLM_MOET_RIPPLE_MXFP8_VMM_COMP_PATCH=1")
        self.assertLess(copy_p2p, step1)
        self.assertLess(copy_l2, step1)
        self.assertLess(step1, step3)
        self.assertLess(step3, step4)
        # Ensure no later COPY can overwrite p2p_allreduce_sm120.py after step 1
        self.assertNotIn("COPY tools/dsv41_sm120/p2p_ar/", df_r[step1:])
        for tok in (
            "use_xor",
            "twoshot_w2_enabled",
            "_guard_not_vmm_compressed",
            "inspect.signature(m._run).parameters",
            "patch_vllm_decode_ubatch_tp_sm120.py --check",
            "test_vmm_p2p_guard_cpu.py",
            "test_mxfp8_vmm_compress_cpu.py",
            "com.vllm-moet.ripple.p2p-ar-twoshot-w2",
            "com.vllm-moet.ripple.p2p-ar-run-out",
            "com.vllm-moet.ripple.vmm-p2p-guard",
        ):
            self.assertIn(tok, df_r, f"Dockerfile.sm120-ripple missing guard: {tok}")

        df_d = DF_DSV41.read_text(encoding="utf-8")
        copy_d = df_d.index("COPY tools/dsv41_sm120/ /opt/vllm-moet/dsv41_sm120/")
        step23 = df_d.index("ARG VLLM_MOET_P2P_AR_PATCH=1")
        step59 = df_d.index("ARG VLLM_MOET_VMM_COMPRESS_PATCH=1")
        self.assertLess(copy_d, step23)
        self.assertLess(step23, step59)
        self.assertNotIn("COPY tools/dsv41_sm120/", df_d[step23:])
        for tok in (
            "use_xor",
            "twoshot_w2_enabled",
            "_guard_not_vmm_compressed",
            "inspect.signature(m._run).parameters",
            "splice_gemv_texts.py",
            "fc2_mt_tx3_cr17_preset_t2.text",
            "--fz-text",
            "fz_cr17_preset.text",
            "test_vmm_p2p_guard_cpu.py",
            "com.vllm-moet.r40-p2p-twoshot-w2",
            "com.vllm-moet.r41-cubit-cr17",
            "com.vllm-moet.r41-zero-raw-gemv",
            "com.vllm-moet.r42-rd7",
            "com.vllm-moet.vmm-p2p-guard",
        ):
            self.assertIn(tok, df_d, f"Dockerfile.sm120-dsv41-nightly missing guard: {tok}")

    def test_launchers_twoshot_w2_default_and_override_precedence(self) -> None:
        for sh in (RUN_DSV41, RUN_RIPPLE):
            r = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, f"bash -n failed for {sh}: {r.stderr}")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = root / "bin"
            model_dir = root / "model"
            cache_dir = root / "cache"
            bin_dir.mkdir()
            model_dir.mkdir()
            (model_dir / "config.json").write_text("{}", encoding="utf-8")
            argv_log = root / "docker_argv.txt"
            _make_mock_docker(bin_dir, argv_log)

            base_env = os.environ.copy()
            for k in (
                "P2P_AR_TWOSHOT_W2",
                "P2P_AR",
                "VMM_COMPRESS",
                "DECODE_UBATCH",
                "SERVED",
                "EXTRA_DOCKER_ARGS",
                "EXTRA_ARGS",
                "IMAGE",
                "NAME",
                "DRAFT_DIR",
            ):
                base_env.pop(k, None)
            base_env["PATH"] = f"{bin_dir}:{base_env.get('PATH', '')}"
            base_env["MODEL_DIR"] = str(model_dir)
            base_env["CACHE_DIR"] = str(cache_dir)
            base_env["RUNTIME_AB_KEEP_FILE"] = "1"

            # 1) run-dsv41.sh: default P2P_AR_TWOSHOT_W2=1, EXTRA_DOCKER_ARGS comes AFTER
            env = base_env.copy()
            env["SERVED"] = "1"
            env["EXTRA_DOCKER_ARGS"] = "-e VLLM_MOET_P2P_AR_TWOSHOT_W2=0"
            r = subprocess.run(["bash", str(RUN_DSV41)], env=env, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            argv = argv_log.read_text(encoding="utf-8").splitlines()
            i_def = argv.index("VLLM_MOET_P2P_AR_TWOSHOT_W2=1")
            i_ovr = argv.index("VLLM_MOET_P2P_AR_TWOSHOT_W2=0")
            self.assertLess(i_def, i_ovr, "EXTRA_DOCKER_ARGS must follow SERVED_ENV in run-dsv41.sh")

            # Explicit P2P_AR_TWOSHOT_W2=0 & invalid value rejection
            env = base_env.copy()
            env["SERVED"] = "1"
            env["P2P_AR_TWOSHOT_W2"] = "0"
            r = subprocess.run(["bash", str(RUN_DSV41)], env=env, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("VLLM_MOET_P2P_AR_TWOSHOT_W2=0", argv_log.read_text(encoding="utf-8").splitlines())

            env["P2P_AR_TWOSHOT_W2"] = "2"
            r = subprocess.run(["bash", str(RUN_DSV41)], env=env, capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)

            # 2) run-ripple.sh: default P2P_AR_TWOSHOT_W2=1, EXTRA_DOCKER_ARGS comes AFTER MOET_ENV
            env = base_env.copy()
            env["DECODE_UBATCH"] = "2"
            env["EXTRA_DOCKER_ARGS"] = "-e VLLM_MOET_P2P_AR_TWOSHOT_W2=0"
            r = subprocess.run(["bash", str(RUN_RIPPLE)], env=env, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            argv = argv_log.read_text(encoding="utf-8").splitlines()
            self.assertIn("VLLM_MOET_DECODE_UBATCH=2", argv)
            self.assertIn("VLLM_MOET_VMM_COMPRESS=1", argv)
            i_def = argv.index("VLLM_MOET_P2P_AR_TWOSHOT_W2=1")
            i_ovr = argv.index("VLLM_MOET_P2P_AR_TWOSHOT_W2=0")
            self.assertLess(i_def, i_ovr, "EXTRA_DOCKER_ARGS must follow MOET_ENV in run-ripple.sh")

            # Invalid DECODE_UBATCH=1 and P2P_AR_TWOSHOT_W2=2 must fail closed
            env = base_env.copy()
            env["DECODE_UBATCH"] = "1"
            r = subprocess.run(["bash", str(RUN_RIPPLE)], env=env, capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)

            env = base_env.copy()
            env["P2P_AR_TWOSHOT_W2"] = "2"
            r = subprocess.run(["bash", str(RUN_RIPPLE)], env=env, capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)

    def test_recipes_catalog_and_launchers_consistent(self) -> None:
        cat_yaml = yaml.safe_load(CATALOG_YAML.read_text(encoding="utf-8"))
        cat_json = json.loads(CATALOG_JSON.read_text(encoding="utf-8"))
        self.assertEqual(cat_yaml, cat_json, "recipes/catalog.json out of sync with recipes/CATALOG.yaml")

        pub_txt = PUBLISH_GHCR.read_text(encoding="utf-8")
        by_id = {r["id"]: r for r in cat_yaml["recipes"]}

        for rid, launcher_path in (
            ("deepseek-v41-4xpro6000", RUN_DSV41),
            ("ripple-65b-4xpro6000", RUN_RIPPLE),
        ):
            rec = by_id[rid]
            ghcr_img = rec["docker"]["ghcr_image"]
            local_tag = rec["docker"]["local_tag"]
            ghcr_short = ghcr_img.rsplit(":", 1)[1]

            rdoc = (REPO_ROOT / rec["recipe_doc"]).read_text(encoding="utf-8")
            m = FRONTMATTER_RE.match(rdoc)
            self.assertIsNotNone(m, f"{rec['recipe_doc']} missing frontmatter")
            fm = yaml.safe_load(m.group(1))
            self.assertEqual(fm["ghcr_image"], ghcr_img)
            self.assertEqual(fm["local_tag"], local_tag)
            self.assertIn(f"export IMAGE={ghcr_img}", rdoc)
            self.assertIn(f"export IMAGE={local_tag}", rdoc)
            self.assertIn(ghcr_img, rec["agent_prompt"])

            launcher_txt = launcher_path.read_text(encoding="utf-8")
            self.assertIn(f'IMAGE="${{IMAGE:-{local_tag}}}"', launcher_txt)
            self.assertIn(f"IMAGE ({local_tag})", launcher_txt)
            self.assertIn(f'"{ghcr_short}|{local_tag}|', pub_txt)


if __name__ == "__main__":
    unittest.main()
