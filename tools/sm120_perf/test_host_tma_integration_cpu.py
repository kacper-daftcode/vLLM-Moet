#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU-only verification for SM120 PROMOTE-ONLY Host-RAM TMA 1D (`trellis_kv_qsa`) integration."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]


def _load_py(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestSm120HostTmaPromoteOnlyCpu(unittest.TestCase):
    def test_qwen4_trellis_alignment_invariants(self) -> None:
        # Qwen4 trellis-kv QSA fast_interleaved_4x2: 4 tok x 2 (K+V) x 132 B = 1,056 B/head
        head_bytes = 4 * 2 * 132
        block_bytes = 2 * head_bytes
        self.assertEqual(head_bytes, 1056)
        self.assertEqual(block_bytes, 2112)
        self.assertEqual(head_bytes % 16, 0)
        self.assertEqual(block_bytes % 16, 0)

    def test_qwen4_trellis_host_tma_default_off_and_pruned(self) -> None:
        cu_src = (REPO_ROOT / "tools/qwen4_sm120/trellis_kv_qsa/trellis_kv_qsa.cu").read_text(encoding="utf-8")
        for tok in (
            "host_tma_sm120.cuh",
            "k_gather_qsa_blocks_host_tma",
            "k_gather_qsa_t1_host_tma",
            "moet_sm120::tma_host_load_1d",
            "moet_sm120::tma_host_store_1d",
            "moet_sm120::mbarrier_wait_parity",
        ):
            self.assertIn(tok, cu_src)

        # Strictly exclude dropped/held levers from PROMOTE-ONLY bundle
        for forbidden in (
            "L1::no_allocate",
            "VLLM_QWEN4_TRELLIS_KV_L1_NO_ALLOC",
            "VLLM_QWEN4_TRELLIS_STRIDE_PAD",
            "partial_o_split_stride",
        ):
            self.assertNotIn(forbidden, cu_src)

        df_q4 = (REPO_ROOT / "Dockerfile.sm120-qwen4").read_text(encoding="utf-8")
        self.assertIn("COPY tools/sm120_perf/host_tma_sm120.cuh /opt/vllm-moet/sm120_perf/host_tma_sm120.cuh", df_q4)

        init_path = REPO_ROOT / "tools/qwen4_sm120/trellis_kv_qsa/__init__.py"
        mod = _load_py("trellis_kv_qsa_host_tma_cpu_test", init_path)
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(mod.is_uva_host_tma_enabled())
        with mock.patch.dict(os.environ, {"VLLM_QWEN4_TRELLIS_UVA_HOST_TMA": "1"}, clear=True):
            self.assertTrue(mod.is_uva_host_tma_enabled())

    def test_dropped_engram_and_device_comm_levers_absent(self) -> None:
        engram_cu = (REPO_ROOT / "tools/dsv41_5090/engram_v2/engram_v2_cuda.cu").read_text(encoding="utf-8")
        self.assertNotIn("wait_copy_host_tma_kernel", engram_cu)
        engram_py = (REPO_ROOT / "tools/dsv41_5090/engram_v2/vllm_moet_engram_v2.py").read_text(encoding="utf-8")
        self.assertNotIn("VLLM_MOET_ENGRAM_HOST_TMA", engram_py)

        dc_cu = (REPO_ROOT / "tools/dsv41_sm120/sp_pipeline/moet_device_comm_sm120.cu").read_text(encoding="utf-8")
        self.assertNotIn("push_range_tma", dc_cu)
        dc_py = (REPO_ROOT / "tools/dsv41_sm120/sp_pipeline/moet_device_comm.py").read_text(encoding="utf-8")
        self.assertNotIn("TMA_PUSH", dc_py)


if __name__ == "__main__":
    unittest.main()
