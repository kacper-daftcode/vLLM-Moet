#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive CPU-only pytest suite for the GLM-5.4 SM120 integration stack.

Validates all 7 domains without requiring a GPU:
  1. Every anchor in `patch_glm54_sm120.py` against upstream PR #77220 (`f7cfc345b9`)
     files (temp copy + `--check` + `--apply` + AST compile + post-apply `--check` +
     idempotent re-apply + fail-closed anchor corruption).
  2. Exact damp-gate FP32-eps (`1.1920929e-7`) reference math and progressive residual
     updates across all 106 slots (`0..105`), plus bit-exact equivalence between
     sequential execution and 4-phase cyclic Re-entrant PP2 (`cut=42`) including all
     5 DFlash2 aux hidden-state taps `[82, 88, 94, 100, 106]`.
  3. Exact dual-bank overlapping softmax math proving overlapping tokens present in
     BOTH Cycle-0 prefix Top-K and Cycle-1 SWA-128 window are double-counted
     identically to two-bank `merge_banks` LSE merge within `< 1e-6` FP32.
  4. Exact GLM-5.4 `IDX_SPLIT` 21/21 trunk coverage (including all 7 Cycle-0 anchors
     `26, 30, 34, 38, 42, 46, 50` with distinct `topk_indices_buffer` addresses!) +
     unified trunk self-check accumulator + MTP `L78` (`".mtp_block."`) exclusion.
  5. Exact Re-entrant PP2 `cut=42` zero-duplication, zero-Cycle0-KV-duplication,
     zero-TopK-relay, and zero-DFlash2-relay mathematical proofs + VRAM/KV calculator.
  6. `Exl3Arena` loop weight-sharing (`Cycle-0 26..53` <-> `Cycle-1 54..81`),
     fractional-K (`2.5`, `3.5`) fail-closed rejection, Dual L2 Policy metadata,
     `WIDE_MAX_ROWS` validation, and loop-aware `quantize_glm54_exl3.py` bit budgets
     (`3.08`, `3.37`, `4.50` bpw) + dual-cycle Hessian capture plan.
  7. `docker/sm120/run-glm54-sm120.sh` `DRY=1` matrix across all topologies, weight
     formats, KV dtypes, speculators, and fail-closed refusal exits.
"""
from __future__ import annotations

import ast
import json
import math
import os
import shlex
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.glm53_sm120.exl3_ckpt import MUL1, Exl3Checkpoint
from tools.glm54_sm120 import patch_glm54_sm120 as patcher
from tools.glm54_sm120.exl3_glm54_plugin import (
    Exl3Glm54QuantConfig,
    Exl3LoopTier,
    resolve_physical_layer_from_prefix,
    slot_l2_policy,
    validate_integer_k,
    validate_trellis_shape_k,
    validate_wide_max_rows,
)
from tools.glm54_sm120.quantize_glm54_exl3 import (
    LOOP_LAYERS,
    TAIL_CODA_LAYERS,
    TOTAL_TRUNK_EXPERTS,
    TRUNK_MOE_LAYERS,
    allocate_expert_bits,
    build_hessian_capture_plan,
    generate_profile_recipe,
    layer_sensitivity_multiplier,
)
from tools.glm54_sm120.reentrant_pp2 import (
    GLM54_DFLASH2_TAPS,
    GLM54_EFFECTIVE_LAYERS,
    GLM54_FP32_EPS,
    GLM54_FULL_INDEXER_PHYSICAL,
    GLM54_PHYSICAL_LAYERS,
    compare_topologies,
    effective_to_physical,
    estimate_topology,
    plan_reentrant_pp2,
    simulate_reentrant_pp2_forward,
    slot_topk_anchor,
    verify_reentrant_pp2,
)

LAUNCHER = REPO_ROOT / "docker" / "sm120" / "run-glm54-sm120.sh"


def _discover_pr77220_overlay() -> Path | None:
    """Locate sibling upstream PR #77220 overlay directory if present locally."""
    env_p = os.environ.get("VLLM_PR77220_REF", "").strip()
    candidates = [Path(env_p)] if env_p else [REPO_ROOT.parent / "upstream-pr77220"]
    for c in candidates:
        if (c / "vllm" / "models" / "glm_loop" / "nvidia" / "attention.py").is_file():
            return c / "vllm"
    return None


def _build_verbatim_f7cfc345b9_fixture_tree(root: Path) -> None:
    """Populate `root` with syntactically valid Python files containing the exact
    verbatim upstream anchors of all 16 files patched by `patch_glm54_sm120.py`."""
    # Map each target file to a clean minimal Python module holding its exact anchors.
    by_file: dict[str, list[str]] = {}
    for fp in patcher.ALL_PATCHES:
        by_file.setdefault(fp.rel_path, [])
        for h in fp.hunks:
            by_file[fp.rel_path].append(h.old)

    # Construct valid, AST-parseable Python modules embedding every exact hunk verbatim.
    modules: dict[str, str] = {
        "transformers_utils/model_arch_config_convertor.py": (
            "class ModelArchConfigConvertorBase:\n"
            "    def get_quantization_config(self):\n"
            "        return None\n\n"
            + patcher.TRAP1_CONVERTOR.hunks[0].old
        ),
        "model_executor/kernels/linear/__init__.py": (
            "from enum import Enum\n"
            "class PlatformEnum(Enum):\n    CUDA = 1\n"
            "class Mxfp8LinearKernel: pass\n"
            "class FlashInferCutedslMxfp8LinearKernel(Mxfp8LinearKernel): pass\n"
            "class FlashInferCutlassMxfp8LinearKernel(Mxfp8LinearKernel): pass\n"
            "class MarlinMxfp8LinearKernel(Mxfp8LinearKernel): pass\n"
            "class B12xMxfp8LinearKernel(Mxfp8LinearKernel): pass\n"
            + patcher.TRAP1_LINEAR_KERNELS.hunks[0].old
            + "    ],\n}\n"
        ),
        "model_executor/layers/fused_moe/oracle/mxfp8.py": (
            "def select_mxfp8_moe_backend(config):\n"
            + patcher.TRAP1_MOE_ORACLE.hunks[0].old
            + '    raise ValueError("none")\n'
        ),
        "model_executor/models/config.py": (
            "def verify_and_update_config(vllm_config, requested_cache_dtype, reject, cache_config, current_platform, AttentionBackendEnum):\n"
            + patcher.TRAP2_MODEL_CONFIG.hunks[0].old
            + "\n"
            + patcher.TRAP2_MODEL_CONFIG.hunks[1].old
        ),
        "v1/attention/backends/mla/flashinfer_mla_sparse.py": (
            "from typing import ClassVar\n"
            "import torch\n"
            "CacheDType = str\n"
            "class _FlashInferMLASparseBackendBase: pass\n\n"
            + patcher.TRAP2_FLASHINFER_BACKEND.hunks[0].old
            + "    @classmethod\n"
            "    def supports_combination(cls, kv_cache_dtype):\n"
            + patcher.TRAP2_FLASHINFER_BACKEND.hunks[1].old
            + "        return None\n"
        ),
        "v1/attention/backends/mla/flashinfer_mla_sparse_sm120.py": (
            "import torch\n"
            + patcher.TRAP2_FLASHINFER_SM120_IMPL.hunks[0].old
            + "\nclass FlashInferMLASparseSM120Impl:\n"
            + patcher.TRAP2_FLASHINFER_SM120_IMPL.hunks[1].old
            + patcher.TRAP2_FLASHINFER_SM120_IMPL.hunks[2].old
        ),
        "models/glm_loop/nvidia/attention.py": (
            "import torch\n"
            + patcher.TRAP2_GLM_LOOP_ATTENTION.hunks[0].old
            + patcher.TRAP2_GLM_LOOP_ATTENTION.hunks[1].old
            + "\n"
            + patcher.TRAP2_GLM_LOOP_ATTENTION.hunks[2].old
            + "\nclass GlmLoopAttention:\n"
            "    def init_fused_prologue(self):\n"
            + patcher.TRAP2_GLM_LOOP_ATTENTION.hunks[3].old
            + "        return None\n"
            "    def _sparse_indexer_and_attn(self, mqa_q, ql_nope, num_actual, kv_cache, attn_metadata, output, generic_kvp):\n"
            + patcher.TRAP2_GLM_LOOP_ATTENTION.hunks[4].old
            + patcher.TRAP2_GLM_LOOP_ATTENTION.hunks[5].old
            + "            return\n"
            "    def _later_cycle_attn(self, rope_into, mqa_q, ql_nope, num_actual, source_kv_cache, source_metadata, source_layer, kv_cache, attn_metadata, output):\n"
            + patcher.TRAP2_GLM_LOOP_ATTENTION.hunks[6].old
            + "            return num_actual\n"
        ),
        "models/glm_loop/nvidia/model.py": (
            "from typing import cast\nimport torch\n"
            "class _GlmLoopState: pass\n"
            "class GlmLoopModel:\n"
            + patcher.TRAP2_GLM_LOOP_MODEL.hunks[0].old
        ),
        "v1/attention/backends/mla/indexer.py": (
            "def get_max_prefill_buffer_size(vllm_config):\n"
            "    max_model_len = vllm_config.model_config.max_model_len\n"
            "    factor = 5\n"
            + patcher.TRAP2_INDEXER.hunks[0].old
            + "\n"
            + patcher.TRAP2_INDEXER.hunks[1].old
        ),
        "model_executor/layers/sparse_attn_indexer.py": (
            "import torch\nimport torch.distributed as dist\n"
            "logger = None\n"
            + patcher.TRAP3_SPARSE_INDEXER.hunks[0].old
            + "\ndef _sparse_attn_indexer_impl(prefill_chunks, k_cache_prefix, prefill_kv_cache, prefill_q, prefill_q_scale, prefill_weights, k_quant_full, k_scale_full, topk_indices_buffer, topk_tokens, use_fp4_cache, prefill_dcp_world_size, dcp_rank, cp_kv_cache_interleave_size, candidate_blocks, pcp_chunks):\n"
            + patcher.TRAP3_SPARSE_INDEXER.hunks[1].old
            + "            pass\n\n"
            "class SparseAttnIndexer:\n"
            "    def __init__(self):\n"
            "        if True:\n"
            "            if True:\n"
            + patcher.TRAP3_SPARSE_INDEXER.hunks[2].old
            + "        self, x):\n        return x\n"
        ),
        "v1/core/sched/scheduler.py": (
            "import time\n"
            "def init_logger(n): return None\n"
            + patcher.TRAP4_SCHEDULER.hunks[0].old
            + "\nclass Scheduler:\n"
            "    def __init__(self):\n"
            + patcher.TRAP4_SCHEDULER.hunks[1].old
            + "    def schedule(self, token_budget, input_budget, draft_slots, num_eligible_reqs, long_prefill_token_threshold, scheduled_timestamp, prefill_scheduled):\n"
            + patcher.TRAP4_SCHEDULER.hunks[2].old
            + "        req_index = 0\n"
            "        for request in self.running:\n"
            + patcher.TRAP4_SCHEDULER.hunks[3].old
            + "        while False:\n            if True:\n                if True:\n"
            "                    num_new_tokens = 1\n"
            "                    pad_spec_decode = False\n"
            + patcher.TRAP4_SCHEDULER.hunks[4].old
            + "                num_scheduled_tokens = {}\n"
            "                request_id = 'r'\n"
            + patcher.TRAP4_SCHEDULER.hunks[5].old
            + "        scheduler_output = None\n"
            "        total_num_scheduled_tokens = 0\n"
            + patcher.TRAP4_SCHEDULER.hunks[6].old
            + "    def _make_cached_request_data(self, running_reqs):\n"
            "        num_computed_tokens, num_output_tokens = [], []\n"
            "        for req in running_reqs:\n"
            + patcher.TRAP4_SCHEDULER.hunks[7].old
            + "    def update_from_output(self, scheduler_output):\n"
            + patcher.TRAP4_SCHEDULER.hunks[8].old
        ),
        "v1/kv_offload/cpu/gpu_worker.py": (
            "import time\nimport torch\n"
            "def init_logger(n): return None\n"
            + patcher.TRAP5_GPU_WORKER.hunks[0].old
            + "\nclass CPUOffloadingWorker:\n"
            "    def __init__(self, kv_caches, blocks_per_chunk, num_cpu_chunks, mmap_region, canonical_bytes_per_block, pin_memory):\n"
            + patcher.TRAP5_GPU_WORKER.hunks[1].old
            + "    def shutdown(self, handler_failed):\n"
            + patcher.TRAP5_GPU_WORKER.hunks[2].old
            + "                pass\n"
        ),
        "distributed/kv_transfer/kv_connector/v1/offloading/config.py": (
            "class SlidingWindowManager:\n    class Params:\n        sliding_window: int = 128\n"
            + patcher.TRAP5_OFFLOAD_CONFIG.hunks[0].old
            + "    return ()\n"
        ),
        "v1/worker/gpu/spec_decode/dflash/cudagraph.py": (
            "from collections.abc import Callable\nfrom typing import Any\n"
            "class CUDAGraphMode: pass\n"
            "class DFlashCudaGraphManager:\n"
            "    def capture(\n        self,\n"
            + patcher.TRAP6_DFLASH_CUDAGRAPH.hunks[0].old
            + "    ):\n"
            "        def create(num_reqs, num_tokens, attn_metadata):\n"
            + patcher.TRAP6_DFLASH_CUDAGRAPH.hunks[1].old
            + "                return None\n            return forward\n"
        ),
        "v1/worker/gpu/spec_decode/dflash/speculator.py": (
            "from typing import Any\nimport torch\n"
            "class DFlashSpeculatorConfig: pass\n"
            "class DFlashCudaGraphManager:\n    def __init__(self, *a, **k): pass\n"
            "class DFlashSpeculator:\n"
            + patcher.TRAP6_DFLASH_SPECULATOR.hunks[0].old
            + "    def __init__(self, speculative_config, cudagraph_mode):\n"
            + patcher.TRAP6_DFLASH_SPECULATOR.hunks[1].old
            + patcher.TRAP6_DFLASH_SPECULATOR.hunks[2].old
            + patcher.TRAP6_DFLASH_SPECULATOR.hunks[3].old
            + "        return None\n"
            "    def propose(self, input_batch, dp_sync_state, dummy_run, mm_inputs, num_speculative_tokens):\n"
            + patcher.TRAP6_DFLASH_SPECULATOR.hunks[4].old
            + "        return num_query_tokens\n"
        ),
        "v1/worker/gpu/spec_decode/dflash2/speculator.py": (
            "import torch\n"
            "class DFlashSpeculator: pass\n"
            + patcher.TRAP6_DFLASH2_SPECULATOR.hunks[0].old
            + patcher.TRAP6_DFLASH2_SPECULATOR.hunks[1].old
            + "        return anchor_token_ids\n"
        ),
    }

    assert set(modules.keys()) == {fp.rel_path for fp in patcher.ALL_PATCHES}
    for rel, content in modules.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        ast.parse(content, filename=rel)
        p.write_text(content, encoding="utf-8")


# ==============================================================================
# 1. Patcher Anchor & Idempotency Tests (upstream PR #77220 + all 16 files)
# ==============================================================================

def test_patcher_all_16_files_check_apply_idempotent(tmp_path: Path):
    vllm_root = tmp_path / "vllm"
    _build_verbatim_f7cfc345b9_fixture_tree(vllm_root)

    res_check = patcher.run_patcher(vllm_root, apply=False)
    assert len(res_check) == 16
    assert all(v == "would-patch" for v in res_check.values())

    res_apply = patcher.run_patcher(vllm_root, apply=True)
    assert all(v == "patched" for v in res_apply.values())

    # Post-apply --check must report already-patched and pass AST parse
    res_check2 = patcher.run_patcher(vllm_root, apply=False)
    assert all(v == "already-patched" for v in res_check2.values())

    # Idempotent re-apply must not duplicate hunks
    res_apply2 = patcher.run_patcher(vllm_root, apply=True)
    assert all(v == "already-patched" for v in res_apply2.values())


def test_patcher_against_real_upstream_pr77220_overlay(tmp_path: Path):
    overlay = _discover_pr77220_overlay()
    if overlay is None:
        pytest.skip("upstream-pr77220 overlay checkout not present next to repo")
    work = tmp_path / "vllm_pr77220"
    shutil.copytree(overlay, work)

    # Check -> Apply -> Check -> Re-apply on real upstream-pr77220 files
    r0 = patcher.run_patcher(work, apply=False, allow_partial=True)
    assert r0["models/glm_loop/nvidia/attention.py"] == "would-patch"
    assert r0["models/glm_loop/nvidia/model.py"] == "would-patch"

    r1 = patcher.run_patcher(work, apply=True, allow_partial=True)
    assert r1["models/glm_loop/nvidia/attention.py"] == "patched"
    assert r1["models/glm_loop/nvidia/model.py"] == "patched"

    r2 = patcher.run_patcher(work, apply=False, allow_partial=True)
    assert r2["models/glm_loop/nvidia/attention.py"] == "already-patched"
    assert r2["models/glm_loop/nvidia/model.py"] == "already-patched"

    r3 = patcher.run_patcher(work, apply=True, allow_partial=True)
    assert r3["models/glm_loop/nvidia/attention.py"] == "already-patched"
    assert r3["models/glm_loop/nvidia/model.py"] == "already-patched"

    # Both patched upstream files must compile cleanly
    for rel in ("models/glm_loop/nvidia/attention.py", "models/glm_loop/nvidia/model.py"):
        ast.parse((work / rel).read_text(encoding="utf-8"), filename=rel)


def test_patcher_fail_closed_on_missing_anchor(tmp_path: Path):
    vllm_root = tmp_path / "vllm"
    _build_verbatim_f7cfc345b9_fixture_tree(vllm_root)
    bad = vllm_root / "transformers_utils/model_arch_config_convertor.py"
    bad.write_text("class Broken: pass\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="Anchor mismatch"):
        patcher.run_patcher(vllm_root, apply=False, groups=("mxfp8",))


def test_patched_offload_uvm_refusal_and_swa128_exclusion(tmp_path: Path, monkeypatch):
    vllm_root = tmp_path / "vllm"
    _build_verbatim_f7cfc345b9_fixture_tree(vllm_root)
    patcher.run_patcher(vllm_root, apply=True, groups=("kv_offload",))

    # Execute patched SWA-128 exclusion logic
    ns: dict = {}
    exec((vllm_root / "distributed/kv_transfer/kv_connector/v1/offloading/config.py").read_text(), ns)
    SWP = ns["SlidingWindowManager"].Params
    full_grp = SimpleNamespace(manager_config=SimpleNamespace(params=SimpleNamespace()))
    swa128_grp = SimpleNamespace(manager_config=SimpleNamespace(params=SWP()))
    swa128_grp.manager_config.params.sliding_window = 128
    swa2048_grp = SimpleNamespace(manager_config=SimpleNamespace(params=SWP()))
    swa2048_grp.manager_config.params.sliding_window = 2048
    kv_cfg = SimpleNamespace(
        hisparse_host_num_blocks=None,
        prefix_cacheable_group_ids=(0, 1, 2),
        kv_cache_groups=[full_grp, swa128_grp, swa2048_grp],
    )
    monkeypatch.setenv("VLLM_MOET_OFFLOAD_EXCLUDE_SWA", "1")
    assert ns["get_offloading_group_ids"](kv_cfg) == (0, 2)
    monkeypatch.setenv("VLLM_MOET_OFFLOAD_EXCLUDE_SWA", "0")
    assert ns["get_offloading_group_ids"](kv_cfg) == (0, 1, 2)

    # Execute patched _tq_resolve_host_2m_mode directly
    gw_src = (vllm_root / "v1/kv_offload/cpu/gpu_worker.py").read_text()
    gw_ns: dict = {"current_platform": SimpleNamespace(is_cuda_alike=lambda: False)}
    exec(gw_src, gw_ns)
    monkeypatch.setenv("VLLM_MOET_HOST_2M_PTE", "off")
    assert gw_ns["_tq_resolve_host_2m_mode"]() == ("off", None)
    monkeypatch.setenv("VLLM_MOET_HOST_2M_PTE", "vmm")
    assert gw_ns["_tq_resolve_host_2m_mode"]() == ("vmm", None)
    monkeypatch.setenv("VLLM_MOET_HOST_2M_PTE", "uvm")
    with pytest.raises(ValueError, match="refused"):
        gw_ns["_tq_resolve_host_2m_mode"]()


def test_patched_mxfp8_convertor_and_marlin_moe_guard_runtime(tmp_path: Path, monkeypatch):
    vllm_root = tmp_path / "vllm"
    _build_verbatim_f7cfc345b9_fixture_tree(vllm_root)
    patcher.run_patcher(vllm_root, apply=True, groups=("mxfp8",))

    # Test MXFP8 convertor on SM120 vs SM100
    conv_src = (vllm_root / "transformers_utils/model_arch_config_convertor.py").read_text()
    for cap, expected_qm in ((120, "mxfp8"), (100, "fp8")):
        fake_plat = SimpleNamespace(
            is_cuda=lambda: True,
            is_device_capability_family=lambda f, _c=cap: f == _c,
        )
        patched_src = conv_src.replace(
            "from vllm.platforms import current_platform as _moet_plat",
            "_moet_plat = _FAKE_PLAT",
        )
        ns = {"_FAKE_PLAT": fake_plat}
        exec(patched_src, ns)

        class _TestConv(ns["GlmLoopModelArchConfigConvertor"]):
            def get_quantization_config(self):
                return super().get_quantization_config()

        ns["ModelArchConfigConvertorBase"].get_quantization_config = lambda self: {
            "quant_method": "mxfp8",
            "weight_block_size": [1, 32],
        }
        monkeypatch.setenv("VLLM_MOET_GLM54_FORCE_FP8_CONVERT", "0")
        assert _TestConv().get_quantization_config()["quant_method"] == expected_qm

    # Test Marlin W8A16 MoE guard on SM120
    ora_src = (vllm_root / "model_executor/layers/fused_moe/oracle/mxfp8.py").read_text().replace(
        "from vllm.platforms import current_platform as _moet_plat",
        "_moet_plat = _FAKE_PLAT",
    )
    fake_backend = SimpleNamespace(MARLIN="marlin")
    ns_ora = {
        "_FAKE_PLAT": SimpleNamespace(is_cuda=lambda: True, is_device_capability_family=lambda f: f == 120),
        "Fp8MoeBackend": fake_backend,
        "_SUPPORTED_BACKENDS": (fake_backend.MARLIN,),
        "prioritize_humming": lambda b: b,
        "_select_kernel_cls": lambda b, c: object,
    }
    exec(ora_src, ns_ora)
    monkeypatch.setenv("VLLM_MOET_GLM54_ALLOW_MARLIN_MOE", "0")
    with pytest.raises(RuntimeError, match="Refusing silent W8A16 Marlin"):
        ns_ora["select_mxfp8_moe_backend"](None)
    monkeypatch.setenv("VLLM_MOET_GLM54_ALLOW_MARLIN_MOE", "1")
    assert ns_ora["select_mxfp8_moe_backend"](None)[0] == "marlin"


def test_patched_tq_fair_srpt_and_1_of_8_anti_starvation(tmp_path: Path, monkeypatch):
    vllm_root = tmp_path / "vllm"
    _build_verbatim_f7cfc345b9_fixture_tree(vllm_root)
    patcher.run_patcher(vllm_root, apply=True, groups=("tq_fair",))

    monkeypatch.setenv("VLLM_TQ_FAIR_PREFILL_SHARE", "0.5")
    monkeypatch.setenv("VLLM_TQ_FAIR_PREFILL_CHUNK", "512")
    monkeypatch.setenv("VLLM_TQ_FAIR_SHORT_TOKENS", "128")

    ns: dict = {"KV_FETCH_STAGES": ()}
    exec((vllm_root / "v1/core/sched/scheduler.py").read_text(), ns)
    sched = ns["Scheduler"].__new__(ns["Scheduler"])
    sched.scheduler_config = SimpleNamespace(enable_chunked_prefill=True)
    sched.max_num_scheduled_tokens = 4096
    sched.max_model_len = 1048576
    sched.num_sampled_tokens_per_step = 1
    sched.current_step = 0
    sched.waiting = []
    sched._needs_no_more_steps = lambda r: False
    ns["Scheduler"].__init__(sched)

    # Two contending long prefills: oldest (req_old) needs 4096, shorter (req_short) needs 1024
    req_old = SimpleNamespace(
        request_id="req_old", is_prefill_chunk=True,
        num_tokens_with_spec=4096, num_output_placeholders=0, num_computed_tokens=0,
        next_decode_eligible_step=0,
    )
    req_short = SimpleNamespace(
        request_id="req_short", is_prefill_chunk=True,
        num_tokens_with_spec=1024, num_output_placeholders=0, num_computed_tokens=0,
        next_decode_eligible_step=0,
    )
    sched.running = [req_old, req_short]

    # Steps 0..6: SRPT picks req_short (full 512 slice); Step 7 (% 8 == 7): anti-starvation picks req_old!
    winners = []
    for _ in range(8):
        defer, alloc, _ = sched._tq_fs_decide()
        assert defer is False and alloc is not None
        winners.append(next(iter(alloc.keys())))
        assert sum(alloc.values()) == 512
    assert winners == ["req_short"] * 7 + ["req_old"]


def test_patched_dflash2_mm_decode_passthrough_and_wide_guard(tmp_path: Path, monkeypatch):
    vllm_root = tmp_path / "vllm"
    _build_verbatim_f7cfc345b9_fixture_tree(vllm_root)
    patcher.run_patcher(vllm_root, apply=True, groups=("dflash2",))

    ns: dict = {}
    exec((vllm_root / "v1/worker/gpu/spec_decode/dflash/speculator.py").read_text(), ns)
    DF = ns["DFlashSpeculator"]
    SpecCfg = ns["DFlashSpeculatorConfig"]

    def _make_df(max_reqs: int, k: int, wide_cap: str = "256"):
        monkeypatch.setenv("VLLM_MOET_DFLASH_ALLOW_MM_DECODE", "1")
        monkeypatch.setenv("VLLM_MOET_GLM54_DFLASH_K", str(k))
        monkeypatch.setenv("VLLM_MOET_EXL3_WIDE_MAX_ROWS", wide_cap)
        obj = DF.__new__(DF)
        obj._dynamic_query_width = True
        obj.context_kv_only = False
        obj.vllm_config = SimpleNamespace()
        obj.device = torch.device("cpu")
        obj.max_num_reqs = max_reqs
        obj.num_speculative_steps = 7
        sc = SpecCfg()
        sc.sample_from_anchor = False
        sc.num_query_tokens = 8
        DF.__init__(obj, SimpleNamespace(speculator_config=sc), None)
        return obj

    # Valid envelope: 16 * (1 + 7) * 2 = 256 <= 256
    df = _make_df(max_reqs=16, k=7, wide_cap="256")
    assert df.supports_mm_inputs is True
    # Active vision prefill -> num_speculative_tokens forced to 0 (1 query row/req)
    ib = SimpleNamespace(num_reqs=4, num_tokens=128)
    mm_active = ([torch.zeros(1, 8)], torch.tensor([False, True, False]))
    assert df.propose(ib, None, False, mm_active, 7) == 4 * 1
    # Text-only decode after screenshot (no active MM tokens) -> speculates full K=7 (8 query rows/req)!
    mm_inactive = ([torch.zeros(1, 8)], torch.tensor([False, False, False]))
    assert df.propose(ib, None, False, mm_inactive, 7) == 4 * 8
    assert df.propose(ib, None, False, None, 5) == 4 * 6  # Dynamic-K = 5 -> 1+5=6 rows/req

    # Overflow envelope: 32 * (1 + 7) * 2 = 512 > 256 -> fail-closed ValueError
    with pytest.raises(ValueError, match="WIDE_MAX_ROWS"):
        _make_df(max_reqs=32, k=7, wide_cap="256")


# ==============================================================================
# 2. Damp-Gate FP32-eps (1.1920929e-7) & Progressive Residual Updates (0..105)
# ==============================================================================

def test_damp_gate_fp32_eps_exact_reference_math():
    """Verify F.rms_norm(x_bf16, (H,)) uses FP32 eps (1.1920929e-7), NOT BF16 eps."""
    assert abs(GLM54_FP32_EPS - torch.finfo(torch.float32).eps) == 0.0
    assert abs(GLM54_FP32_EPS - 1.1920929e-7) < 1e-13

    torch.manual_seed(42)
    # Small magnitude BF16 activations make FP32-eps vs BF16-eps (7.8125e-3) diverge wildly
    x_bf16 = (torch.randn(8, 64, dtype=torch.float32) * 1e-2).to(torch.bfloat16)
    gate = torch.nn.Linear(64, 1, bias=True).to(torch.bfloat16)

    # PyTorch upstream formula (vllm/models/glm_loop/common/layout.py:241)
    norm_upstream = F.rms_norm(x_bf16, (x_bf16.size(-1),))
    beta_upstream = torch.sigmoid(gate(norm_upstream))

    # Explicit FP32-eps reference
    xf = x_bf16.float()
    rms_fp32 = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + GLM54_FP32_EPS)
    norm_ref_fp32 = (xf * rms_fp32).to(torch.bfloat16)
    beta_ref_fp32 = torch.sigmoid(gate(norm_ref_fp32))

    # Wrong BF16-eps formula (must diverge!)
    bf16_eps = float(torch.finfo(torch.bfloat16).eps)
    rms_bf16 = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + bf16_eps)
    norm_wrong = (xf * rms_bf16).to(torch.bfloat16)

    assert (norm_upstream.float() - norm_ref_fp32.float()).abs().max().item() < 1e-2
    assert (beta_upstream.float() - beta_ref_fp32.float()).abs().max().item() < 1e-3
    assert (norm_upstream.float() - norm_wrong.float()).abs().max().item() > 0.25


def test_progressive_residual_106_slots_matches_reentrant_pp2_cut42():
    """Prove 4-phase cyclic Re-entrant PP2 (cut=42) matches single-stage sequential
    execution across all 106 slots (0..105) AND all 5 DFlash2 aux taps identically."""
    torch.manual_seed(123)
    T, H = 6, 32
    # 78 physical layer weight matrices (shared across Cycle 0 and Cycle 1!)
    phys_w = [torch.randn(H, H) * 0.02 for _ in range(GLM54_PHYSICAL_LAYERS)]
    gates = (
        torch.nn.Linear(H, 1, bias=True),
        torch.nn.Linear(H, 1, bias=True),
    )

    def layer_fn(slot: int, phys: int, h: torch.Tensor) -> torch.Tensor:
        # Distinct deterministic residual update per physical layer (+ tiny slot-KV term)
        return h + (h @ phys_w[phys]) + 1e-3 * math.sin(slot + 1)

    def gate_fn(g: torch.nn.Linear):
        def _run(x: torch.Tensor) -> torch.Tensor:
            n = F.rms_norm(x, (x.size(-1),))
            return torch.sigmoid(g(n))
        return _run

    g0, g1 = gate_fn(gates[0]), gate_fn(gates[1])
    x0 = torch.randn(T, H)

    # 1. Single-stage sequential reference over slots 0..105
    h_seq = x0.clone()
    c_in = None
    beta = None
    aux_seq: dict[int, torch.Tensor] = {}
    for slot in range(GLM54_EFFECTIVE_LAYERS):
        if slot == 26:
            c_in = h_seq
            beta = g0(h_seq)
            h_seq = h_seq.clone()
        elif slot == 54:
            assert c_in is not None and beta is not None
            h_seq = c_in + beta * (h_seq - c_in)
            c_in = h_seq
            beta = g1(h_seq)
            h_seq = h_seq.clone()
        elif slot == 82:
            assert c_in is not None and beta is not None
            h_seq = c_in + beta * (h_seq - c_in)
        if slot in GLM54_DFLASH2_TAPS:
            aux_seq[slot] = h_seq.clone()
        h_seq = layer_fn(slot, effective_to_physical(slot), h_seq)
    if GLM54_EFFECTIVE_LAYERS in GLM54_DFLASH2_TAPS:
        aux_seq[GLM54_EFFECTIVE_LAYERS] = h_seq.clone()

    # 2. 4-phase cyclic Re-entrant PP2 (cut=42)
    h_pp2, aux_pp2 = simulate_reentrant_pp2_forward(
        x0.clone(), layer_fn, (g0, g1), cut=42, aux_taps=GLM54_DFLASH2_TAPS
    )

    assert torch.equal(h_seq, h_pp2), f"max diff {(h_seq - h_pp2).abs().max().item()}"
    assert set(aux_pp2.keys()) == set(GLM54_DFLASH2_TAPS)
    for tap in GLM54_DFLASH2_TAPS:
        assert torch.equal(aux_seq[tap], aux_pp2[tap]), f"tap {tap} mismatch"


# ==============================================================================
# 3. Exact Dual-Bank Overlapping Softmax Math (< 1e-6 FP32)
# ==============================================================================

def _single_bank_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor, scale: float):
    """Exact FP32 reference for one sparse bank returning (out [T, H, Dv], lse [T, H])."""
    # q: [T, H, Dk], k: [T, K, Dk], v: [T, K, Dv], mask: [T, K] bool
    scores = torch.einsum("thd,tkd->thk", q.float(), k.float()) * scale
    scores = scores.masked_fill(~mask.unsqueeze(1), float("-inf"))
    lse = torch.logsumexp(scores, dim=-1)  # [T, H]
    probs = torch.softmax(scores, dim=-1)
    probs = torch.where(mask.unsqueeze(1), probs, torch.zeros_like(probs))
    out = torch.einsum("thk,tkv->thv", probs, v.float())
    return out, lse


def _merge_banks_ref(out_a, lse_a, out_b, lse_b):
    m = torch.maximum(lse_a, lse_b)
    wa = torch.exp(lse_a - m)
    wb = torch.exp(lse_b - m)
    return (wa.unsqueeze(-1) * out_a + wb.unsqueeze(-1) * out_b) / (wa + wb).unsqueeze(-1)


def test_dual_bank_overlapping_softmax_double_counts_exact():
    """Verify single-pass fused dual-bank softmax matches two-bank `merge_banks`
    within < 1e-6 FP32, and strictly double-counts tokens present in BOTH banks."""
    torch.manual_seed(77220)
    T, H, Dk, Dv = 4, 8, 64, 32
    seq_len = 256
    topk = 48
    window = 32
    scale = 1.0 / math.sqrt(Dk)

    q = torch.randn(T, H, Dk, dtype=torch.float32)
    kv_c0_k = torch.randn(seq_len, Dk, dtype=torch.float32)
    kv_c0_v = torch.randn(seq_len, Dv, dtype=torch.float32)
    # Cycle-1 owns its OWN KV cache with distinct representations for overlapping positions
    kv_c1_k = torch.randn(seq_len, Dk, dtype=torch.float32)
    kv_c1_v = torch.randn(seq_len, Dv, dtype=torch.float32)

    # Deliberately force heavy overlap: prefix Top-K includes the last 16 window positions!
    positions = torch.tensor([10, 60, 180, 255], dtype=torch.int32)
    prefix_ids = torch.full((T, topk), -1, dtype=torch.int32)
    window_ids = torch.full((T, window), -1, dtype=torch.int32)
    for t in range(T):
        pos = int(positions[t].item())
        w_idx = torch.arange(pos, max(-1, pos - window), -1, dtype=torch.int32)
        window_ids[t, : w_idx.numel()] = w_idx
        # Include valid earlier positions PLUS overlapping tail positions from w_idx
        avail = torch.arange(0, pos + 1, dtype=torch.int32)
        take = min(topk, avail.numel())
        prefix_ids[t, :take] = avail[-take:]  # guarantees overlap with window_ids!

    p_mask = prefix_ids >= 0
    w_mask = window_ids >= 0
    p_k = kv_c0_k[prefix_ids.clamp(min=0)]
    p_v = kv_c0_v[prefix_ids.clamp(min=0)]
    w_k = kv_c1_k[window_ids.clamp(min=0)]
    w_v = kv_c1_v[window_ids.clamp(min=0)]

    # 1. Two-bank separate softmax + merge_banks (upstream reference)
    out_p, lse_p = _single_bank_attn(q, p_k, p_v, p_mask, scale)
    out_w, lse_w = _single_bank_attn(q, w_k, w_v, w_mask, scale)
    out_merged = _merge_banks_ref(out_p, lse_p, out_w, lse_w)

    # 2. Single-pass fused dual-bank online softmax (double-counting overlap)
    cat_k = torch.cat([p_k, w_k], dim=1)
    cat_v = torch.cat([p_v, w_v], dim=1)
    cat_mask = torch.cat([p_mask, w_mask], dim=1)
    out_fused, _ = _single_bank_attn(q, cat_k, cat_v, cat_mask, scale)

    max_err = (out_fused - out_merged).abs().max().item()
    assert max_err < 1e-6, f"dual-bank mismatch: max_err={max_err}"

    # 3. Sanity: prove deduplicating overlap would produce a DIFFERENT (wrong) result!
    dedup_mask = p_mask.clone()
    for t in range(T):
        w_set = set(window_ids[t][w_mask[t]].tolist())
        for j in range(topk):
            if p_mask[t, j] and int(prefix_ids[t, j].item()) in w_set:
                dedup_mask[t, j] = False
    out_dedup, _ = _single_bank_attn(
        q, cat_k, cat_v, torch.cat([dedup_mask, w_mask], dim=1), scale
    )
    assert (out_fused - out_dedup).abs().max().item() > 1e-2


# ==============================================================================
# 4. Exact IDX_SPLIT 21/21 Trunk Coverage + MTP L78 Exclusion
# ==============================================================================

def test_idxsplit_glm54_21_of_21_trunk_and_mtp_exclusion(tmp_path: Path, monkeypatch):
    vllm_root = tmp_path / "vllm"
    _build_verbatim_f7cfc345b9_fixture_tree(vllm_root)
    patcher.run_patcher(vllm_root, apply=True, groups=("idx_split",))

    monkeypatch.setenv("VLLM_TQ_INDEXER_TP_SPLIT", "32768")
    monkeypatch.setenv("VLLM_TQ_INDEXER_TP_SPLIT_CHECK", "1")
    monkeypatch.setenv("VLLM_TQ_INDEXER_TP_SPLIT_DRAFT", "0")

    src = (vllm_root / "model_executor/layers/sparse_attn_indexer.py").read_text()
    # Stub out vllm distributed import for standalone exec
    src_exec = src.replace(
        "from vllm.distributed.parallel_state import get_tp_group as _tq_get_tp_group",
        "_tq_get_tp_group = lambda: SimpleNamespace(world_size=4, rank_in_group=0, device_communicator=None, device_group=None)",
    )
    ns: dict = {
        "SimpleNamespace": SimpleNamespace,
        "current_platform": SimpleNamespace(is_cuda=lambda: False),
        "logger": SimpleNamespace(warning=lambda *a, **k: None, info=lambda *a, **k: None),
    }
    exec(src_exec, ns)

    shared_buf = torch.empty((16, 2048), dtype=torch.int32)
    cycle0_anchors = {26, 30, 34, 38, 42, 46, 50}
    trunk_prefixes: list[str] = []
    for phys in GLM54_FULL_INDEXER_PHYSICAL:
        eff_slot = phys + 28 if phys >= 54 else phys
        prefix = f"language_model.model.layers.{eff_slot}.self_attn.indexer.k_cache"
        trunk_prefixes.append(prefix)
        # Every Cycle-0 anchor owns its own distinct buffer (the exact PR #77220 layout!)
        buf = torch.empty((16, 2048), dtype=torch.int32) if phys in cycle0_anchors else shared_buf
        op = SimpleNamespace(
            topk_indices_buffer=buf,
            k_cache=SimpleNamespace(prefix=prefix),
            dcp_world_size=1,
            dcp_rank=0,
            use_fp4_cache=False,
        )
        ns["_tq_idxsplit_register"](op)

    mtp_prefix = "model.layers.78.mtp_block.self_attn.indexer.k_cache"
    ns["_tq_idxsplit_register"](
        SimpleNamespace(
            topk_indices_buffer=torch.empty((16, 2048), dtype=torch.int32),
            k_cache=SimpleNamespace(prefix=mtp_prefix),
            dcp_world_size=1,
            dcp_rank=0,
            use_fp4_cache=False,
        )
    )

    assert len(trunk_prefixes) == 21
    assert len(ns["_tq_idxsplit_layers"]["trunk"]) == 21
    assert ns["_tq_idxsplit_layers"]["draft"] == [mtp_prefix]

    # ALL 21/21 trunk anchors (including ALL 7 Cycle-0 anchors!) MUST split!
    for p in trunk_prefixes:
        assert ns["_tq_idxsplit_should_split"](p) is True, f"trunk anchor skipped: {p}"
        assert ns["_tq_idxsplit_model_key"](p) == "trunk"

    # MTP draft L78 MUST be excluded by default and opt-in with VLLM_TQ_INDEXER_TP_SPLIT_DRAFT=1
    assert ns["_tq_idxsplit_should_split"](mtp_prefix) is False
    assert ns["_tq_idxsplit_model_key"](mtp_prefix) == "draft"
    assert ns["_tq_idxsplit_should_split"](mtp_prefix, {"VLLM_TQ_INDEXER_TP_SPLIT_DRAFT": "1"}) is True


# ==============================================================================
# 5. Re-entrant PP2 (cut=42) Proofs & Topology VRAM/KV Calculator
# ==============================================================================

def test_reentrant_pp2_cut42_mathematical_proofs():
    plan = plan_reentrant_pp2(cut=42)
    proof = verify_reentrant_pp2(plan)

    assert proof.valid is True
    assert proof.total_physical_stored == 78
    assert proof.duplicated_physical_layers == 0
    assert proof.duplicated_cycle0_kv_layers == 0
    assert proof.cross_stage_topk_relays == 0
    assert proof.cross_stage_dflash2_aux_relays == 0
    assert proof.slot_coverage_exact is True
    assert proof.cut_is_full_anchor is True
    assert (proof.s0_physical, proof.s1_physical) == (42, 36)
    assert (proof.s0_slots, proof.s1_slots) == (58, 48)
    assert proof.stock_pp2_duplicated_layers == 28
    assert proof.stock_pp2_duplicated_kv_layers == 28
    assert proof.stock_pp2_topk_relays == 7

    # Verify every Cycle-1 slot's anchor stays on its own stage
    for s in range(54, 82):
        assert plan.stage_of_slot(s) == plan.stage_of_slot(s - 28)
        assert plan.stage_of_slot(s) == plan.stage_of_slot(slot_topk_anchor(s))

    # Non-anchor cuts must fail closed
    for bad_cut in (26, 41, 43, 54):
        with pytest.raises(ValueError):
            plan_reentrant_pp2(cut=bad_cut)


def test_topology_vram_and_kv_capacity_calculator():
    est_450 = {e.topology: e for e in compare_topologies(weight_format="exl3_4.50", kv_dtype="nvfp4_ds_mla", spec="dflash2")}
    assert est_450["pp2_reent"].fits is True
    assert est_450["pp2_reent"].duplicated_moe_layers == 0
    assert est_450["pp2_stock"].duplicated_moe_layers == 28
    assert est_450["pp2_reent"].max_weight_gib_per_gpu < est_450["pp2_stock"].max_weight_gib_per_gpu - 15.0
    assert est_450["pp2_reent"].total_gpu_kv_tokens > 2 * est_450["pp2_stock"].total_gpu_kv_tokens
    assert est_450["pp2_reent"].total_gpu_kv_tokens > est_450["tp8"].total_gpu_kv_tokens

    est_308_dp = estimate_topology("dp2_tp4", weight_format="exl3_3.08", kv_dtype="nvfp4_ds_mla", spec="dflash2")
    assert est_308_dp.fits is True
    assert est_308_dp.gpu_kv_tokens_per_replica > 500_000


# ==============================================================================
# 6. Exl3Arena Loop Weight-Sharing, Fractional-K Rejection & Recipes
# ==============================================================================

def _write_mini_safetensors_exl3(ckpt_dir: Path, layers: dict[int, list[int]], H: int = 128, I: int = 128):
    """Create a tiny valid MUL1 EXL3 safetensors checkpoint for CPU unit tests."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    wm: dict[str, str] = {}
    for L, expert_bits in layers.items():
        shard_name = f"layer-{L:03d}.safetensors"
        tensors: dict[str, np.ndarray] = {}
        for e, k in enumerate(expert_bits):
            p = f"model.layers.{L}.mlp.experts.{e}."
            for pr, (in_d, out_d) in (
                ("gate_proj", (H, I)),
                ("up_proj", (H, I)),
                ("down_proj", (I, H)),
            ):
                tensors[f"{p}{pr}.trellis"] = np.zeros((in_d // 16, out_d // 16, 16 * k), dtype=np.int16)
                tensors[f"{p}{pr}.suh"] = np.ones((in_d,), dtype=np.float16)
                tensors[f"{p}{pr}.svh"] = np.ones((out_d,), dtype=np.float16)
                tensors[f"{p}{pr}.mul1"] = np.array([MUL1], dtype=np.uint32).view(np.int32)
        header: dict[str, dict] = {}
        blobs: list[bytes] = []
        off = 0
        dt_map = {np.dtype(np.int16): "I16", np.dtype(np.float16): "F16", np.dtype(np.int32): "I32"}
        for name, arr in tensors.items():
            raw = arr.tobytes()
            header[name] = {"dtype": dt_map[arr.dtype], "shape": list(arr.shape), "data_offsets": [off, off + len(raw)]}
            blobs.append(raw)
            off += len(raw)
            wm[name] = shard_name
        hdr_bytes = json.dumps(header).encode("utf-8")
        with open(ckpt_dir / shard_name, "wb") as f:
            f.write(struct.pack("<Q", len(hdr_bytes)))
            f.write(hdr_bytes)
            for b in blobs:
                f.write(b)
    (ckpt_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}))


def test_exl3_arena_loop_weight_sharing_and_dual_l2_policy(tmp_path: Path):
    ckpt_dir = tmp_path / "mini_exl3"
    # Physical layer 26 with mixed integer K=3 and K=4 experts
    _write_mini_safetensors_exl3(ckpt_dir, {26: [3, 4, 3, 4]}, H=128, I=128)
    ckpt = Exl3Checkpoint(str(ckpt_dir))

    tier = Exl3LoopTier(ckpt, device="cpu", tp=1, rank=0, slab_mb=16)
    st_c0, pol_c0 = tier.bind_slot(26)  # Cycle 0
    bytes_after_c0 = tier.total_weight_bytes()
    slabs_after_c0 = len(tier.arena._slabs) if tier.arena is not None else 0

    st_c1, pol_c1 = tier.bind_slot(54)  # Cycle 1 aliasing physical L26!

    assert st_c0 is st_c1
    assert st_c0.ptab.data_ptr() == st_c1.ptab.data_ptr()
    assert tier.num_physical_loaded == 1
    assert tier.total_weight_bytes() == bytes_after_c0
    assert (len(tier.arena._slabs) if tier.arena is not None else 0) == slabs_after_c0
    assert pol_c0.region == "cycle0" and pol_c0.l2_hint == "retain"
    assert pol_c1.region == "cycle1" and pol_c1.l2_hint == "evict_first"

    # Prefix resolution checks
    assert resolve_physical_layer_from_prefix("language_model.model.layers.54.mlp.experts") == (54, 26, False)
    assert resolve_physical_layer_from_prefix("language_model.model.layers.82.mlp.experts") == (82, 54, False)
    assert resolve_physical_layer_from_prefix("model.layers.78.mtp_block.mlp.experts") == (78, 78, True)
    assert slot_l2_policy(82).region == "coda" and slot_l2_policy(82).l2_hint == "evict_first"


def test_exl3_fractional_k_fail_closed_and_wide_envelope():
    for ok_k in (3, 4, 5, 6):
        assert validate_integer_k(ok_k) == ok_k
        assert validate_trellis_shape_k((8, 8, 16 * ok_k)) == ok_k

    for bad_k in (2.5, 3.5, 4.25, 2, 7, True, "3.5"):
        with pytest.raises(ValueError):
            validate_integer_k(bad_k)

    with pytest.raises(ValueError, match="fractional"):
        validate_trellis_shape_k((8, 8, 40))  # 2.5 * 16 = 40 -> refused!

    # Config constructor also refuses fractional K
    with pytest.raises(ValueError, match="Fractional"):
        Exl3Glm54QuantConfig(exl3_dir="/exl3", default_bits=3.5)  # type: ignore[arg-type]

    # WIDE_MAX_ROWS checks: MTP3 (K=3) & DFlash2 (K=5 / K=7)
    assert validate_wide_max_rows(max_num_seqs=32, spec_k=3, wide_max_rows=256) == 256
    assert validate_wide_max_rows(max_num_seqs=16, spec_k=7, wide_max_rows=256) == 256
    assert validate_wide_max_rows(max_num_seqs=21, spec_k=5, wide_max_rows=256) == 252
    with pytest.raises(ValueError, match="WIDE_MAX_ROWS"):
        validate_wide_max_rows(max_num_seqs=32, spec_k=7, wide_max_rows=256)


def test_quantize_glm54_exl3_loop_aware_recipes_and_hessian_plan():
    assert layer_sensitivity_multiplier(26) == 2.0
    assert layer_sensitivity_multiplier(53) == 2.0
    assert layer_sensitivity_multiplier(75) == 1.5
    assert layer_sensitivity_multiplier(10) == 1.0

    for prof_name, target, lo, hi in (
        ("dp2_tp4_3.08", 3.08, 3, 4),
        ("dp2_tp4_3.37", 3.37, 3, 4),
        ("pp2_tp8_4.50", 4.50, 4, 5),
    ):
        r = generate_profile_recipe(prof_name)
        assert r["default_bits"] == lo and r["high_bits"] == hi
        assert r["total_experts_trunk"] == TOTAL_TRUNK_EXPERTS == 19200
        assert abs(r["actual_bpw"] - target) < 1e-4
        bd = r["region_high_k_breakdown"]
        # 2x loop weighting must prioritize L26..53 first!
        if prof_name == "dp2_tp4_3.08":
            assert bd["loop_L26_53"] == r["total_high_k_experts"]
        elif prof_name == "pp2_tp8_4.50":
            assert bd["loop_L26_53"] == len(LOOP_LAYERS) * 256
            assert bd["tail_coda_L72_77"] == len(TAIL_CODA_LAYERS) * 256

    # Uniform raw sensitivity proves 2x loop multiplier still upgrades L26..53 first
    flat_sens = {L: [1.0] * 256 for L in TRUNK_MOE_LAYERS}
    r_flat = allocate_expert_bits(low_k=3, high_k=4, target_bpw=3.08, raw_sensitivity=flat_sens)
    assert r_flat["region_high_k_breakdown"]["loop_L26_53"] == r_flat["total_high_k_experts"]

    hplan = build_hessian_capture_plan()
    assert len(hplan) == 75
    dual = [h for h in hplan if h.expected_pass_count == 2]
    assert len(dual) == 28
    assert [h.physical_layer for h in dual] == list(LOOP_LAYERS)
    assert all(h.effective_slots == (h.physical_layer, h.physical_layer + 28) for h in dual)


# ==============================================================================
# 7. Launcher DRY=1 Matrix & Fail-Closed Error Exits
# ==============================================================================

def _run_launcher(extra_env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    for k in (
        "MODE", "WEIGHT_FORMAT", "KV_DTYPE", "SPEC", "DFLASH_K", "MAX_SEQS",
        "WIDE_MAX_ROWS", "HOST_2M_PTE", "VLLM_MOET_HOST_2M_PTE",
        "NCCL_P2P_USE_CUDA_MEMCPY", "NCCL_P2P_READ_ENABLE",
        "FAIR_SHARE", "FAIR_CHUNK", "EXL3_SLAB_MB", "EXL3_CKPT_DIR",
    ):
        env.pop(k, None)
    env.update(
        {
            "MODEL_DIR": "/srv/models/GLM-5.4-EXL3",
            "DRY": "1",
            "MEM_AVAIL_GB_OVERRIDE": "700",
        }
    )
    env.update(extra_env)
    return subprocess.run(["bash", str(LAUNCHER)], env=env, text=True, capture_output=True)


@pytest.mark.parametrize(
    "mode,gpus,wf,kv,spec",
    [
        ("dp2_tp4", "0,1,2,3", "exl3_mixed", "nvfp4_ds_mla", "dflash2"),
        ("dp2_tp4", "4,5,6,7", "exl3_mixed", "trellis_mla", "mtp3"),
        ("pp2_reent", "0,1,2,3,4,5,6,7", "exl3_mixed", "nvfp4_ds_mla", "dflash2"),
        ("pp2_reent", "0,1,2,3,4,5,6,7", "nvfp4", "fp8_ds_mla", "dflash2"),
        ("pp2_stock", "0,1,2,3,4,5,6,7", "mxfp4", "nvfp4_ds_mla", "mtp3"),
        ("tp8", "0,1,2,3,4,5,6,7", "nvfp4", "trellis_mla", "none"),
    ],
)
def test_launcher_dry_matrix(mode, gpus, wf, kv, spec):
    r = _run_launcher(
        {
            "MODE": mode,
            "GPUS": gpus,
            "WEIGHT_FORMAT": wf,
            "KV_DTYPE": kv,
            "SPEC": spec,
            "HOST_2M_PTE": "vmm",
        }
    )
    assert r.returncode == 0, r.stderr
    header, cmdline = r.stdout.splitlines()[:2]
    argv = shlex.split(cmdline)
    assert f"mode={mode}" in header
    assert "--attention-backend" in argv and "FLASHINFER_MLA_SPARSE_SM120" in argv
    assert kv in argv
    assert "VLLM_MOET_HOST_2M_PTE=vmm" in argv
    assert "VLLM_MOET_OFFLOAD_EXCLUDE_SWA=1" in argv
    if mode == "pp2_reent":
        assert "VLLM_MOET_GLM54_REENTRANT_PP2=1" in argv
        assert "VLLM_MOET_GLM54_PP2_CUT=42" in argv
    elif mode == "pp2_stock":
        assert "VLLM_PP_LAYER_PARTITION=54,52" in argv
    elif mode == "dp2_tp4":
        assert "--decode-context-parallel-size" in argv
        assert argv[argv.index("--decode-context-parallel-size") + 1] == "2"


def test_launcher_fail_closed_guards():
    # 1. NCCL P2P MEMCPY + READ refusal
    r_nccl = _run_launcher(
        {
            "GPUS": "0,1,2,3,4,5,6,7",
            "NCCL_P2P_USE_CUDA_MEMCPY": "1",
            "NCCL_P2P_READ_ENABLE": "1",
        }
    )
    assert r_nccl.returncode != 0 and "REFUSED" in r_nccl.stderr

    # 2. HOST_2M_PTE=uvm refusal
    for env_key in ("HOST_2M_PTE", "VLLM_MOET_HOST_2M_PTE"):
        r_uvm = _run_launcher({"GPUS": "0,1,2,3", env_key: "uvm"})
        assert r_uvm.returncode != 0 and "REFUSED" in r_uvm.stderr

    # 3. WIDE_MAX_ROWS overflow refusal (32 * (1+7) * 2 = 512 > 256)
    r_wide = _run_launcher(
        {
            "GPUS": "0,1,2,3,4,5,6,7",
            "WEIGHT_FORMAT": "exl3_mixed",
            "SPEC": "dflash2",
            "DFLASH_K": "7",
            "MAX_SEQS": "32",
            "WIDE_MAX_ROWS": "256",
        }
    )
    assert r_wide.returncode != 0 and "WIDE_MAX_ROWS" in r_wide.stderr

    # 4. GPUS=all refusal + wrong card count refusals
    assert _run_launcher({"GPUS": "all"}).returncode != 0
    assert _run_launcher({"MODE": "pp2_reent", "GPUS": "0,1,2,3"}).returncode != 0
    assert _run_launcher({"MODE": "dp2_tp4", "GPUS": "0,1,2,3,4,5,6,7"}).returncode != 0

    # 5. FAIR_CHUNK < 512 under EXL3 refusal (protects x4c-ws8-v3)
    r_fc = _run_launcher(
        {
            "GPUS": "0,1,2,3",
            "WEIGHT_FORMAT": "exl3_mixed",
            "FAIR_SHARE": "0.5",
            "FAIR_CHUNK": "256",
        }
    )
    assert r_fc.returncode != 0 and "FAIR_CHUNK" in r_fc.stderr

    # 6. Non-power-of-2 EXL3_SLAB_MB refusal
    assert _run_launcher({"GPUS": "0,1,2,3", "EXL3_SLAB_MB": "100"}).returncode != 0
