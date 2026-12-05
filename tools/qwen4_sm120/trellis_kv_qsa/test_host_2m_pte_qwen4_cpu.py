#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for opt-in VLLM_MOET_HOST_2M_PTE=uvm|vmm integration in qwen4_sm120."""
from __future__ import annotations

import gc
import importlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch


def _import_qwen4_trellis(qwen4_root: Path):
    if str(qwen4_root) not in sys.path:
        sys.path.insert(0, str(qwen4_root))
    if "trellis_kv_qsa" in sys.modules:
        del sys.modules["trellis_kv_qsa"]
    return importlib.import_module("trellis_kv_qsa")


class TestQwen4Host2MPteCPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.qwen4_root = Path(__file__).resolve().parents[1]
        cls.engram_dir = Path(
            os.environ.get(
                "VLLM_MOET_HOST_2M_PTE_DIR",
                str(Path("/workspace/vllm-moet/tools/dsv41_sm120/engram_2m_pte")),
            )
        )

    def test_default_off_inert(self):
        tkv = _import_qwen4_trellis(self.qwen4_root)
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(tkv._host_2m_mode_env(), "off")
            self.assertIsNone(tkv._load_host_2m_pte_mod())

    def test_cold_ram_pool_cpu_test_mode_2m_align_and_zero_leak(self):
        tkv = _import_qwen4_trellis(self.qwen4_root)
        env = {
            "VLLM_MOET_HOST_2M_PTE": "cpu_test",
            "VLLM_MOET_HOST_2M_PTE_DIR": str(self.engram_dir),
        }
        if "VLLM_MOET_HOST_2M_PTE_LIB" in os.environ:
            env["VLLM_MOET_HOST_2M_PTE_LIB"] = os.environ["VLLM_MOET_HOST_2M_PTE_LIB"]
        with mock.patch.dict(os.environ, env, clear=False):
            tkv._HOST_2M_MOD = None
            h2m = tkv._load_host_2m_pte_mod()
            self.assertIsNotNone(h2m)
            st0 = h2m.get_stats()

            pool = tkv._TrellisColdRamPool(
                num_layers=3,
                num_blocks=4,
                num_kv_heads=2,
                block_size=128,
                device=torch.device("cpu"),
            )
            self.assertEqual(pool.host_2m_mode, "cpu_test")
            self.assertEqual(len(pool.views), 3)
            for idx, v in enumerate(pool.views):
                self.assertEqual(tuple(v.shape), (4, 2, 128, 264))
                self.assertEqual(v.dtype, torch.uint8)
                # Every layer base pointer must be 2 MiB aligned!
                self.assertEqual(v.data_ptr() % (2 << 20), 0, f"layer {idx} not 2 MiB aligned")
                v.fill_(idx + 7)
            for idx, v in enumerate(pool.views):
                self.assertTrue(bool((v == (idx + 7)).all().item()))

            # Loop var `v` still references the underlying DLPack block -> must stay alive (no dangling view)
            pool.cleanup()
            del pool
            gc.collect()
            self.assertEqual(h2m.get_stats()["active_blocks"], st0["active_blocks"] + 1)
            self.assertTrue(bool((v == 9).all().item()))

            del v
            gc.collect()
            st1 = h2m.get_stats()
            self.assertEqual(st1["active_blocks"], st0["active_blocks"])
            self.assertEqual(st1["active_bytes"], st0["active_bytes"])
            self.assertEqual(
                st1["total_dlpack_exports"] - st0["total_dlpack_exports"],
                st1["total_dlpack_deletes"] - st0["total_dlpack_deletes"],
            )

    def test_ple_allocate_pinned_numa_tensor_allow_host_2m_and_guard(self):
        tkv = _import_qwen4_trellis(self.qwen4_root)
        env = {
            "VLLM_MOET_HOST_2M_PTE": "cpu_test",
            "VLLM_MOET_HOST_2M_PTE_DIR": str(self.engram_dir),
        }
        if "VLLM_MOET_HOST_2M_PTE_LIB" in os.environ:
            env["VLLM_MOET_HOST_2M_PTE_LIB"] = os.environ["VLLM_MOET_HOST_2M_PTE_LIB"]
        with mock.patch.dict(os.environ, env, clear=False):
            tkv._HOST_2M_MOD = None
            h2m = tkv._load_host_2m_pte_mod()
            st0 = h2m.get_stats()

            t = tkv.allocate_pinned_numa_tensor(
                (8192, 160), torch.bfloat16, tag="PLE_TEST", allow_host_2m=True
            )
            self.assertEqual(tuple(t.shape), (8192, 160))
            self.assertEqual(t.dtype, torch.bfloat16)
            self.assertEqual(t.data_ptr() % (2 << 20), 0)
            self.assertTrue(tkv.is_host_2m_backed(t))
            q = tkv.eager_map_host_2m_tensor(t, device=0, tag="PLE_TEST")
            self.assertIsNotNone(q)
            self.assertEqual(q["mode"], "cpu_test")

            del t
            gc.collect()
            st1 = h2m.get_stats()
            self.assertEqual(st1["active_blocks"], st0["active_blocks"])
            self.assertEqual(st1["active_bytes"], st0["active_bytes"])

    def test_patch_qsa_trellis_kv_anchors_on_real_ngram_embedding(self):
        ref_env = os.environ.get("VLLM_REF_NGRAM_EMBEDDING_PY", "")
        ref = Path(ref_env) if ref_env else None
        if ref is None or not ref.exists():
            self.skipTest("VLLM_REF_NGRAM_EMBEDDING_PY not set or not present")
        patcher_path = self.qwen4_root / "patch_qsa_trellis_kv.py"
        spec = importlib.util.spec_from_file_location("patch_qsa_trellis_kv_test", str(patcher_path))
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ngram_embedding.py"
            p.write_text(ref.read_text(encoding="utf-8"), encoding="utf-8")
            # Extract section 6 replacements directly via patch_all against a minimal fake tree
            # by running _patch_file with the exact 4 replacements from patch_qsa_trellis_kv.py
            src = p.read_text(encoding="utf-8")
            # Build a fake vllm_root containing only ngram_embedding.py and invoke section 6 directly
            # Parse section 6 by running patch_all on a tree containing dummy copies? Simpler:
            # verify every anchor in patch_qsa_trellis_kv.py section 6 compiles cleanly on real ngram_embedding.py
            fake_root = Path(td) / "vllm"
            (fake_root / "models" / "qwen4_exp" / "common").mkdir(parents=True)
            target = fake_root / "models" / "qwen4_exp" / "common" / "ngram_embedding.py"
            target.write_text(src, encoding="utf-8")

            # Verify idempotent single-patch behavior by running _patch_file with section 6 anchors
            # Extract section 6 by calling patch_all with mocked other files:
            orig_patch_file = mod._patch_file
            applied = {}

            def _only_ngram(path: Path, replacements, dry_run: bool = False):
                if path.name != "ngram_embedding.py":
                    return "skipped"
                res = orig_patch_file(path, replacements, dry_run=dry_run)
                applied["res"] = res
                return res

            with mock.patch.object(mod, "_patch_file", side_effect=_only_ngram):
                mod.patch_all(fake_root, dry_run=False)
                self.assertEqual(applied.get("res"), "patched")
                patched_src = target.read_text(encoding="utf-8")
                compile(patched_src, str(target), "exec")
                self.assertIn("allow_host_2m=True", patched_src)
                self.assertIn("get_uva_view_for_host_tensor", patched_src)
                self.assertIn("eager_map_host_2m_tensor", patched_src)
                # Idempotent re-run
                mod.patch_all(fake_root, dry_run=False)
                self.assertEqual(applied.get("res"), "already_patched")


if __name__ == "__main__":
    unittest.main()
