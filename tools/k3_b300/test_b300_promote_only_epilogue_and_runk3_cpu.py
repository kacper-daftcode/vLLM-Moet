#!/usr/bin/env python3
"""CPU unit tests for B300 PROMOTE-ONLY run-k3.sh env-var fixes, VMM_COMPRESS <= 48 MiB guard,
Dockerfile.b300-k31 opt-in epilogue arg, and DeepGEMM sm_103a epilogue patcher (0 dropped levers).
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

_K3_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _K3_DIR.parents[1]

_PATCHER_SPEC = importlib.util.spec_from_file_location(
    "patch_deepgemm_sm103a_epilogue",
    _K3_DIR / "patch_deepgemm_sm103a_epilogue.py",
)
assert _PATCHER_SPEC is not None and _PATCHER_SPEC.loader is not None
dg_patch = importlib.util.module_from_spec(_PATCHER_SPEC)
sys.modules["patch_deepgemm_sm103a_epilogue"] = dg_patch
_PATCHER_SPEC.loader.exec_module(dg_patch)


class TestB300RunK3PromoteOnlyWiringCPU(unittest.TestCase):
    def _run_k3_validation_probe(self, extra_env: dict[str, str]) -> subprocess.CompletedProcess[str]:
        """Exercise run-k3.sh B300 knob validation & export block without docker."""
        run_k3 = _REPO_ROOT / "docker" / "b300" / "run-k3.sh"
        src = run_k3.read_text(encoding="utf-8")
        start_idx = src.index('B300_VMM_COMPRESS="')
        defaults_end = src.index('FABRIC_WAIT_MIN="')
        val_start = src.index("ENV_ARGS=()")
        end_idx = src.index("# One -p per BIND prefix")
        harness = (
            "set -euo pipefail\n"
            'API_KEY_FILE=""\n'
            + src[start_idx:defaults_end]
            + src[val_start:end_idx]
            + 'printf "%s\\n" "${ENV_ARGS[@]}"\n'
        )
        env = {"PATH": "/usr/bin:/bin", **extra_env}
        return subprocess.run(
            ["bash", "-c", harness],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )

    def test_run_k3_bash_syntax_and_defaults_off(self) -> None:
        run_k3 = _REPO_ROOT / "docker" / "b300" / "run-k3.sh"
        r_syn = subprocess.run(["bash", "-n", str(run_k3)], capture_output=True, text=True, check=False)
        self.assertEqual(r_syn.returncode, 0, r_syn.stderr)

        r_def = self._run_k3_validation_probe({})
        self.assertEqual(r_def.returncode, 0, r_def.stderr)
        self.assertEqual(r_def.stdout.strip(), "")

    def test_run_k3_env_var_bug_fixes_and_vmm_48mb_cap(self) -> None:
        # Promoted B300_VMM_COMPRESS=1 + B300_L2_PERSIST_MB=48 + B300_HOST_2M_PTE=uvm -> PASS
        r_ok = self._run_k3_validation_probe({
            "B300_VMM_COMPRESS": "1",
            "B300_L2_PERSIST_MB": "48",
            "B300_HOST_2M_PTE": "uvm",
        })
        self.assertEqual(r_ok.returncode, 0, r_ok.stderr)
        out = r_ok.stdout
        self.assertIn("VLLM_MOET_B300_VMM_COMPRESS=1", out)
        self.assertIn("VLLM_MOET_L2_PERSIST_MB=48", out)
        self.assertIn("VLLM_MOET_K3_L2_PERSIST_MB=48", out)
        self.assertIn("VLLM_MOET_B300_Q12_L2_PERSIST_MB=48", out)
        self.assertIn("VLLM_MOET_HOST_2M_PTE=uvm", out)
        self.assertIn("VLLM_MOET_B300_HOST_2M_PTE=uvm", out)

        # Without VMM_COMPRESS=1, L2_PERSIST exports legacy + K3 canonical but not Q12
        r_no_vmm = self._run_k3_validation_probe({"B300_L2_PERSIST_MB": "32"})
        self.assertEqual(r_no_vmm.returncode, 0, r_no_vmm.stderr)
        self.assertIn("VLLM_MOET_L2_PERSIST_MB=32", r_no_vmm.stdout)
        self.assertIn("VLLM_MOET_K3_L2_PERSIST_MB=32", r_no_vmm.stdout)
        self.assertNotIn("VLLM_MOET_B300_Q12_L2_PERSIST_MB", r_no_vmm.stdout)

        # VMM_COMPRESS=1 + L2_PERSIST_MB=64 -> fail closed (> 48 MiB half-L2 cliff)
        r_cliff = self._run_k3_validation_probe({
            "B300_VMM_COMPRESS": "1",
            "B300_L2_PERSIST_MB": "64",
        })
        self.assertNotEqual(r_cliff.returncode, 0)
        self.assertIn("48 MiB", r_cliff.stderr)

    def test_dockerfile_k31_opt_in_epilogue_default_off(self) -> None:
        df = (_REPO_ROOT / "Dockerfile.b300-k31").read_text(encoding="utf-8")
        self.assertIn("ARG VLLM_MOET_K31_DEEPGEMM_SM103A_EPILOGUE=0", df)
        self.assertIn("COPY tools/k3_b300/sm103a_microarch/", df)
        self.assertIn("COPY tools/k3_b300/patch_deepgemm_sm103a_epilogue.py", df)
        self.assertIn("patch_deepgemm_sm103a_epilogue.py --check", df)
        self.assertNotIn("16dp256b4x", df)

    def test_dropped_patch1_kda_q11_flags_absent(self) -> None:
        ws_dir = _K3_DIR / "warpspec_tcgen05_kda"
        self.assertFalse((ws_dir / "bwm_upgrade_flags.py").exists())
        for cu in ("warpspec_tcgen05_kda.cu", "warpspec_tcgen05_q11.cu"):
            src = (ws_dir / cu).read_text(encoding="utf-8")
            for dropped in (
                "VLLM_MOET_K3_BWM_SLEEP_MBAR",
                "VLLM_MOET_K3_BWM_LDG256",
                "VLLM_MOET_K3_BWM_FFMA2",
                "VLLM_MOET_K3_BWM_HW_FP4_DEQ",
                "VLLM_MOET_K3_BWM_ACOLLECTOR",
            ):
                self.assertNotIn(dropped, src)


class TestDeepGemmSm103aPromoteOnlyPatcherCPU(unittest.TestCase):
    def test_promote_only_patches_apply_idempotently_and_exclude_16dp256b4x(self) -> None:
        swap_ab_full = (
            "void f() {\n"
            + dg_patch.OLD_SWAP_AB
            + " else {\n"
            + "                cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr, values[0], values[1], values[2], values[3]);\n"
            + "                cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr | 0x00100000, values[4], values[5], values[6], values[7]);\n"
            + "                cutlass::arch::fence_view_async_tmem_load();\n"
            + "                ptx::SM90_U32x4_STSM_T<int>::copy(a, b, c, d, smem_ptr);\n"
            + "            }\n}\n"
        )
        with tempfile.TemporaryDirectory(prefix="dg_epilogue_promote_test_") as td:
            root = Path(td)
            (root / "epilogue").mkdir()
            (root / "impls").mkdir()
            (root / "ptx").mkdir()

            (root / "epilogue" / "sm100_store_cd.cuh").write_text(
                f"void f() {{\n{dg_patch.OLD_STORE_CD}\n}}\n", encoding="utf-8"
            )
            (root / "epilogue" / "sm100_store_cd_swap_ab.cuh").write_text(
                swap_ab_full, encoding="utf-8"
            )
            (root / "impls" / "sm100_fp8_gemm_1d1d.cuh").write_text(
                f"void f() {{\n{dg_patch.OLD_FP8_1D1D}\n}}\n", encoding="utf-8"
            )
            (root / "ptx" / "tcgen05.cuh").write_text(
                f"namespace deep_gemm::ptx {{\n{dg_patch.OLD_PTX_TCGEN05}\n}}\n",
                encoding="utf-8",
            )

            # Dry-run check leaves files untouched
            msgs_chk = dg_patch.patch_deepgemm_tree(root, check=True)
            self.assertTrue(any("sm100_store_cd.cuh: patched" in m for m in msgs_chk))
            self.assertFalse((root / "epilogue" / "sm103_store_cd_quant.cuh").exists())

            # Real apply writes all 4 patched headers + installs sm103_store_cd_quant.cuh
            msgs_apply = dg_patch.patch_deepgemm_tree(root, check=False)
            self.assertTrue(any("sm103_store_cd_quant.cuh: install" in m for m in msgs_apply))
            self.assertTrue((root / "epilogue" / "sm103_store_cd_quant.cuh").is_file())

            # Verify exact promoted invariants
            cd_out = (root / "epilogue" / "sm100_store_cd.cuh").read_text(encoding="utf-8")
            self.assertIn("SM100_TMEM_LOAD_32dp32b32x::copy", cd_out)

            fp8_out = (root / "impls" / "sm100_fp8_gemm_1d1d.cuh").read_text(encoding="utf-8")
            self.assertIn("SM100_TMEM_LOAD_32dp32b32x::copy", fp8_out)

            swap_out = (root / "epilogue" / "sm100_store_cd_swap_ab.cuh").read_text(encoding="utf-8")
            self.assertGreaterEqual(swap_out.count("fence_view_async_tmem_load()"), 2)
            self.assertIn("SM100_TMEM_LOAD_16dp256b1x::copy", swap_out)
            self.assertIn("SM90_U32x4_STSM_T<int>::copy", swap_out)
            self.assertNotIn("16dp256b4x", swap_out)
            self.assertNotIn("16dp256b2x", swap_out)
            self.assertNotIn("__shfl", swap_out)

            ptx_out = (root / "ptx" / "tcgen05.cuh").read_text(encoding="utf-8")
            self.assertIn("tcgen05.ld.red.sync.aligned.32x32b.x32.max.abs.f32", ptx_out)
            self.assertIn("tcgen05.ld.red.sync.aligned.32x32b.x16.max.abs.f32", ptx_out)
            self.assertIn("SM103_TMEM_LOAD_RED_32dp32b32x_MAXABS", ptx_out)
            self.assertIn("SM103_TMEM_LOAD_RED_32dp32b16x_MAXABS", ptx_out)

            # Verify patcher script itself contains ZERO 16dp256b4x / 16dp256b2x codegen
            patcher_src = (_K3_DIR / "patch_deepgemm_sm103a_epilogue.py").read_text(encoding="utf-8")
            self.assertNotIn("SM100_TMEM_LOAD_16dp256b4x", patcher_src)
            self.assertNotIn("SM100_TMEM_LOAD_16dp256b2x", patcher_src)

            # Second pass is 100% idempotent
            msgs_idem = dg_patch.patch_deepgemm_tree(root, check=False)
            self.assertTrue(all("already" in m for m in msgs_idem), msgs_idem)


if __name__ == "__main__":
    unittest.main(verbosity=2)
