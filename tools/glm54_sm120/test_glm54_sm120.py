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
import ctypes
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
    SM120_L2_CAPACITY_MIB,
    Exl3Glm54QuantConfig,
    Exl3LoopTier,
    compact_weight_l2_policy,
    resolve_physical_layer_from_prefix,
    slot_l2_policy,
    validate_cubin_manifest,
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
    verbatim upstream anchors of all 18 files patched by `patch_glm54_sm120.py`."""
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
        ),
        "model_executor/layers/quantization/modelopt.py": (
            "from typing import Any, cast\n"
            "class ModelOptQuantConfigBase:\n"
            "    @classmethod\n"
            "    def from_config(cls, config):\n"
            "        return config\n\n"
            "class ModelOptMxFp8Config(ModelOptQuantConfigBase):\n"
            "    @classmethod\n"
            "    def from_config(cls, config: dict[str, Any]):\n"
            + patcher.TRAP1_MODELOPT_MXFP8.hunks[0].old
            + "            excluded = config.get('ignored_layers') or []\n"
            "            config = {\n"
            "                'quant_method': 'modelopt',\n"
            "                'quantization': {\n"
            "                    'quant_algo': 'MXFP8',\n"
            "                    'kv_cache_quant_algo': config.get('kv_cache_quant_algo'),\n"
            "                    'exclude_modules': excluded,\n"
            "                    'moe_quant_algo': moe_quant_algo,\n"
            "                },\n"
            "            }\n"
            "        return cast('ModelOptMxFp8Config', super().from_config(config))\n"
        ),
        "models/glm_loop/common/mxfp8.py": (
            "from collections.abc import Iterable\n"
            "import torch\n\n"
            "def remap_mxfp8_scales(weights: Iterable[tuple[str, torch.Tensor]], quant_config):\n"
            + patcher.TRAP1_GLM_LOOP_MXFP8.hunks[0].old
            + "    for name, tensor in weights:\n"
            "        if name.endswith('weight_scale_inv') and tensor.dtype == torch.uint8:\n"
            "            if modelopt:\n"
            "                name = name.removesuffix('_inv')\n"
            "            else:\n"
            "                tensor = tensor.view(torch.float8_e8m0fnu)\n"
            "        yield name, tensor\n"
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
            "from typing import Any, cast\n"
            "import torch\n"
            + patcher.TRAP2_FLASHINFER_SM120_IMPL.hunks[0].old
            + "\nclass FlashInferMLASparseSM120Impl:\n"
            + patcher.TRAP2_FLASHINFER_SM120_IMPL.hunks[1].old
            + patcher.TRAP2_FLASHINFER_SM120_IMPL.hunks[2].old
            + patcher.TRAP2_FLASHINFER_SM120_IMPL.hunks[3].old
            + "\n    def forward_mqa(self, q, kv_c_and_k_pe_cache, attn_metadata, layer):\n"
            "        num_actual_toks = q.shape[0]\n"
            "        topk_indices = self.topk_indices_buffer[:num_actual_toks]\n"
            + patcher.TRAP2_FLASHINFER_SM120_IMPL.hunks[4].old
            + "        return kv_rows, None\n"
        ),
        "models/glm_loop/nvidia/attention.py": (
            "import torch\n"
            "class FlashInferCutedslMxfp8LinearKernel: pass\n"
            "class FlashInferCutlassMxfp8LinearKernel: pass\n"
            "_MXFP8_INPUT_KERNELS = (\n"
            "    FlashInferCutedslMxfp8LinearKernel,\n"
            "    FlashInferCutlassMxfp8LinearKernel,\n"
            ")\n"
            + patcher.TRAP2_GLM_LOOP_ATTENTION.hunks[0].old
            + "\nclass GlmLoopAttention:\n"
            "    def init_fused_prologue(self):\n"
            + patcher.TRAP2_GLM_LOOP_ATTENTION.hunks[1].old
            + "        return None\n"
            "    def _sparse_indexer_and_attn(self, mqa_q, ql_nope, num_actual, kv_cache, attn_metadata, output, generic_kvp):\n"
            + patcher.TRAP2_GLM_LOOP_ATTENTION.hunks[2].old
            + patcher.TRAP2_GLM_LOOP_ATTENTION.hunks[3].old
            + "            return\n"
            "    def _later_cycle_attn(self, rope_into, mqa_q, ql_nope, num_actual, source_kv_cache, source_metadata, source_layer, kv_cache, attn_metadata, output):\n"
            + patcher.TRAP2_GLM_LOOP_ATTENTION.hunks[4].old
            + "            return None\n"
            + patcher.TRAP2_GLM_LOOP_ATTENTION.hunks[5].old
            + "            return num_actual\n"
        ),
        "models/glm_loop/nvidia/model.py": (
            "from dataclasses import dataclass\n"
            "from typing import cast\n"
            "import torch\n\n"
            + patcher.TRAP2_GLM_LOOP_MODEL.hunks[0].old
            + "\nclass GlmLoopModel:\n"
            "    def _enter_region(self, slot, hidden_states, residual, state, mlp_reduced=False, layout=None, norm=None):\n"
            + patcher.TRAP2_GLM_LOOP_MODEL.hunks[1].old
            + "\n"
            + patcher.TRAP2_GLM_LOOP_MODEL.hunks[2].old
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
        "model_executor/layers/indexer_topk.py": (
            "import torch\n"
            + patcher.TRAP3_INDEXER_TOPK.hunks[0].old
            + "\nclass SparseIndexerTopk:\n"
            "    def forward_prefill(self, logits, row_starts, row_ends, topk_indices, topk_tokens):\n"
            + patcher.TRAP3_INDEXER_TOPK.hunks[1].old
            + "        return backend\n"
            "    def forward(self, logits, seq_lens, next_n, topk_indices, topk_tokens, max_seq_len):\n"
            + patcher.TRAP3_INDEXER_TOPK.hunks[2].old
            + "        return backend\n"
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
            + "    def update_from_output(self, scheduler_output):\n"
            + patcher.TRAP4_SCHEDULER.hunks[7].old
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
            + "    return ()\n\n"
            "def compute_worker_bytes(kv_cache_config, parallel_config, kv_cache_groups_tp_replicas):\n"
            "    selected_groups = tuple(\n"
            "        (gid, kv_cache_config.kv_cache_groups[gid])\n"
            "        for gid in get_offloading_group_ids(kv_cache_config)\n"
            "    )\n"
            "    worker_kv_bytes_per_block = 0\n"
            "    kv_tp_replicas = kv_cache_config.kv_tp_replicas\n"
            + patcher.TRAP5_OFFLOAD_CONFIG.hunks[1].old
            + "        total_gpu_kv_bytes = kv_cache_config.kv_cache_tensors[0].size\n"
            "        worker_kv_bytes_per_block = total_gpu_kv_bytes // kv_cache_config.num_blocks\n"
            "    elif kv_cache_config.num_blocks > 0:\n"
            "        worker_kv_bytes_per_block = sum(\n"
            "            group.page_size_bytes for _, group in selected_groups\n"
            "        )\n"
            "        kv_tp_replicas = kv_cache_groups_tp_replicas(\n"
            "            [group for _, group in selected_groups],\n"
            "            parallel_config.tensor_parallel_size,\n"
            "            parallel_config.decode_context_parallel_size,\n"
            "        )\n"
            "    return worker_kv_bytes_per_block, kv_tp_replicas\n"
        ),
        "config/speculative.py": (
            "class SpeculativeConfig:\n"
            "    def __init__(self, method=None, num_speculative_tokens=None):\n"
            "        self.method = method\n"
            "        self.num_speculative_tokens = num_speculative_tokens\n"
            "    def _post_init(self, config_cls, get_speculator_config_class):\n"
            + patcher.TRAP6_SPECULATIVE_CONFIG.hunks[0].old
            + "        return config_cls\n"
        ),
        "v1/worker/gpu/spec_decode/dflash/speculator.py": (
            "import torch\n"
            "class DFlashSpeculatorConfig: pass\n"
            "class DFlashSpeculator:\n"
            "    def __init__(self, speculative_config):\n"
            "        self.supports_mm_inputs = False\n"
            + patcher.TRAP6_DFLASH_SPECULATOR.hunks[0].old
        ),
        "distributed/device_communicators/cuda_communicator.py": (
            "class CudaCommunicator:\n"
            "    def __init__(self, unique_name, world_size, device_group, cpu_group, device):\n"
            "        self.use_flashinfer_pcie_ipc_allreduce = False\n"
            "        self.world_size = world_size\n"
            "        self.device_group = device_group\n"
            "        self.cpu_group = cpu_group\n"
            "        self.device = device\n"
            "        self.fi_pcie_ipc_ar_comm = None\n"
            "        self.fi_ar_comm = None\n"
            "        self.pynccl_comm = None\n"
            "        self.all2all_manager = None\n"
            + patcher.TRAP7_CUDA_COMMUNICATOR.hunks[0].old
            + "    def _log_all_reduce_backend_selection(self):\n"
            + patcher.TRAP7_CUDA_COMMUNICATOR.hunks[1].old
            + "        return enabled_ar_backends\n"
            + patcher.TRAP7_CUDA_COMMUNICATOR.hunks[2].old
            + "        return self.pynccl_comm.all_reduce(input_)\n"
            + "    def destroy(self):\n"
            + patcher.TRAP7_CUDA_COMMUNICATOR.hunks[3].old
            + "            self.all2all_manager.destroy()\n"
        ),
    }

    assert set(modules.keys()) == {fp.rel_path for fp in patcher.ALL_PATCHES}
    for rel, content in modules.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        ast.parse(content, filename=rel)
        p.write_text(content, encoding="utf-8")


# ==============================================================================
# 1. Patcher Anchor & Idempotency Tests (upstream PR #77220 + all 18 files)
# ==============================================================================

def test_patcher_all_19_files_check_apply_idempotent(tmp_path: Path):
    vllm_root = tmp_path / "vllm"
    _build_verbatim_f7cfc345b9_fixture_tree(vllm_root)

    res_check = patcher.run_patcher(vllm_root, apply=False)
    assert len(res_check) == 19
    assert all(v == "would-patch" for v in res_check.values())

    res_apply = patcher.run_patcher(vllm_root, apply=True)
    assert all(v == "patched" for v in res_apply.values())

    # Post-apply --check must report already-patched and pass AST parse
    res_check2 = patcher.run_patcher(vllm_root, apply=False)
    assert all(v == "already-patched" for v in res_check2.values())

    # Idempotent re-apply must not duplicate hunks
    res_apply2 = patcher.run_patcher(vllm_root, apply=True)
    assert all(v == "already-patched" for v in res_apply2.values())

    # P1-03: verify dead no-op zero_copy_prefill_reentry hunk was removed
    assert not any(
        "zero_copy" in h.name for h in patcher.TRAP4_SCHEDULER.hunks
    )
    # P1-06: verify B12xMxfp8LinearKernel is NOT added to _MXFP8_INPUT_KERNELS
    attn_src = (vllm_root / "models/glm_loop/nvidia/attention.py").read_text()
    assert "B12xMxfp8LinearKernel" not in attn_src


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

    # Execute patched SWA-128 exclusion + P1-07 worker_kv_bytes_per_block logic
    ns: dict = {}
    exec((vllm_root / "distributed/kv_transfer/kv_connector/v1/offloading/config.py").read_text(), ns)
    SWP = ns["SlidingWindowManager"].Params
    full_grp = SimpleNamespace(manager_config=SimpleNamespace(params=SimpleNamespace()), page_size_bytes=4096)
    swa128_grp = SimpleNamespace(manager_config=SimpleNamespace(params=SWP()), page_size_bytes=1024)
    swa128_grp.manager_config.params.sliding_window = 128
    swa2048_grp = SimpleNamespace(manager_config=SimpleNamespace(params=SWP()), page_size_bytes=2048)
    swa2048_grp.manager_config.params.sliding_window = 2048
    kv_cfg = SimpleNamespace(
        hisparse_host_num_blocks=None,
        prefix_cacheable_group_ids=(0, 1, 2),
        kv_cache_groups=[full_grp, swa128_grp, swa2048_grp],
        num_blocks=10,
        kv_cache_tensors=[SimpleNamespace(size=10 * (4096 + 1024 + 2048))],
        kv_tp_replicas=4,
    )
    par_cfg = SimpleNamespace(tensor_parallel_size=4, decode_context_parallel_size=1)
    monkeypatch.setenv("VLLM_MOET_OFFLOAD_EXCLUDE_SWA", "1")
    assert ns["get_offloading_group_ids"](kv_cfg) == (0, 2)
    # P1-07: excluded SWA-128 group must NOT inflate worker_kv_bytes_per_block!
    bpb_excl, rep_excl = ns["compute_worker_bytes"](kv_cfg, par_cfg, lambda grps, tp, dcp: tp)
    assert bpb_excl == 4096 + 2048 and rep_excl == 4

    monkeypatch.setenv("VLLM_MOET_OFFLOAD_EXCLUDE_SWA", "0")
    assert ns["get_offloading_group_ids"](kv_cfg) == (0, 1, 2)
    bpb_all, _ = ns["compute_worker_bytes"](kv_cfg, par_cfg, lambda grps, tp, dcp: tp)
    assert bpb_all == 4096 + 1024 + 2048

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


def test_patched_mxfp8_convertor_hybrid_nvfp4_scales_and_marlin_guard(tmp_path: Path, monkeypatch):
    vllm_root = tmp_path / "vllm"
    _build_verbatim_f7cfc345b9_fixture_tree(vllm_root)
    patcher.run_patcher(vllm_root, apply=True, groups=("mxfp8",))

    # 1. Test MXFP8 convertor on SM120 vs SM100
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

    # 2. P2-02: Marlin guard must `continue` past MARLIN to try later non-Marlin backends,
    #    raising RuntimeError ONLY if no non-Marlin backend succeeds!
    ora_src = (vllm_root / "model_executor/layers/fused_moe/oracle/mxfp8.py").read_text().replace(
        "from vllm.platforms import current_platform as _moet_plat",
        "_moet_plat = _FAKE_PLAT",
    )
    fake_backend = SimpleNamespace(MARLIN="marlin", TRITON_MXFP8="triton_mxfp8")
    ns_ora = {
        "_FAKE_PLAT": SimpleNamespace(is_cuda=lambda: True, is_device_capability_family=lambda f: f == 120),
        "Fp8MoeBackend": fake_backend,
        "_SUPPORTED_BACKENDS": (fake_backend.MARLIN, fake_backend.TRITON_MXFP8),
        "prioritize_humming": lambda b: b,
        "_select_kernel_cls": lambda b, c: object,
    }
    exec(ora_src, ns_ora)
    monkeypatch.setenv("VLLM_MOET_GLM54_ALLOW_MARLIN_MOE", "0")
    # Later non-Marlin backend available -> picks TRITON_MXFP8 cleanly!
    assert ns_ora["select_mxfp8_moe_backend"](None)[0] == "triton_mxfp8"
    # Only MARLIN available -> raises RuntimeError!
    ns_ora["_SUPPORTED_BACKENDS"] = (fake_backend.MARLIN,)
    with pytest.raises(RuntimeError, match="Refusing silent W8A16 Marlin"):
        ns_ora["select_mxfp8_moe_backend"](None)
    monkeypatch.setenv("VLLM_MOET_GLM54_ALLOW_MARLIN_MOE", "1")
    assert ns_ora["select_mxfp8_moe_backend"](None)[0] == "marlin"

    # 3. P0-04: ModelOptMxFp8Config.from_config on Inferact/GLM-5.4-NVFP4 hybrid checkpoints
    mo_ns: dict = {}
    exec((vllm_root / "model_executor/layers/quantization/modelopt.py").read_text(), mo_ns)
    MO = mo_ns["ModelOptMxFp8Config"]
    res_wbs = MO.from_config({
        "quant_method": "mxfp8",
        "weight_block_size": [1, 32],
        "moe_quant_algo": "NVFP4",
    })
    assert res_wbs["quantization"]["moe_quant_algo"] == "NVFP4"
    res_layers = MO.from_config({
        "quant_method": "mxfp8",
        "moe_quant_algo": "NVFP4",
        "moe_nvfp4_layers": list(range(3, 78)),
    })
    assert res_layers["quantization"]["moe_quant_algo"] == "NVFP4"
    with pytest.raises(ValueError, match="Unsupported MXFP8"):
        MO.from_config({
            "quant_method": "mxfp8",
            "weight_block_size": [1, 32],
            "moe_quant_algo": "NVFP4",
            "group_size": 32,
        })

    # 4. P0-05: remap_mxfp8_scales accepts both "modelopt_mxfp8" and "exl3"
    sc_ns: dict = {}
    exec((vllm_root / "models/glm_loop/common/mxfp8.py").read_text(), sc_ns)
    raw = [("model.layers.0.self_attn.q_b_proj.weight_scale_inv", torch.ones(4, dtype=torch.uint8))]
    for qname in ("modelopt_mxfp8", "exl3"):
        out = list(sc_ns["remap_mxfp8_scales"](raw, SimpleNamespace(get_name=lambda _q=qname: _q)))
        assert out[0][0] == "model.layers.0.self_attn.q_b_proj.weight_scale"
        assert out[0][1].dtype == torch.uint8
    out_fp8 = list(sc_ns["remap_mxfp8_scales"](raw, SimpleNamespace(get_name=lambda: "fp8")))
    assert out_fp8[0][0].endswith("weight_scale_inv")
    assert out_fp8[0][1].dtype == torch.float8_e8m0fnu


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


def test_patched_dflash2_config_time_k_and_wide_guard(tmp_path: Path, monkeypatch):
    vllm_root = tmp_path / "vllm"
    _build_verbatim_f7cfc345b9_fixture_tree(vllm_root)
    patcher.run_patcher(vllm_root, apply=True, groups=("dflash2",))

    # P0-11: Config-time VLLM_MOET_GLM54_DFLASH_K override in SpeculativeConfig
    sc_ns: dict = {}
    exec((vllm_root / "config/speculative.py").read_text(), sc_ns)
    SC = sc_ns["SpeculativeConfig"]

    class _FakeCfgCls:
        @staticmethod
        def configure(spec):
            if spec.method is None:
                spec.method = "dflash"
            if spec.num_speculative_tokens is None:
                spec.num_speculative_tokens = 7

    monkeypatch.setenv("VLLM_MOET_GLM54_DFLASH_K", "5")
    s1 = SC(method="dflash", num_speculative_tokens=7)
    s1._post_init(_FakeCfgCls, lambda _s: _FakeCfgCls)
    assert s1.num_speculative_tokens == 5

    # Inferred dflash method also gets config-time K=5
    s2 = SC(method=None, num_speculative_tokens=None)
    s2._post_init(_FakeCfgCls, lambda _s: _FakeCfgCls)
    assert s2.method == "dflash" and s2.num_speculative_tokens == 5

    # Non-dflash (mtp) stays untouched
    s3 = SC(method="mtp", num_speculative_tokens=3)
    s3._post_init(_FakeCfgCls, lambda _s: _FakeCfgCls)
    assert s3.num_speculative_tokens == 3

    # Invalid K <= 0 fails closed
    monkeypatch.setenv("VLLM_MOET_GLM54_DFLASH_K", "0")
    with pytest.raises(ValueError, match="VLLM_MOET_GLM54_DFLASH_K"):
        SC(method="dflash", num_speculative_tokens=7)._post_init(_FakeCfgCls, lambda _s: _FakeCfgCls)

    # P1-02: No synchronous GPU .any(), no stale MM passthrough, WIDE_MAX_ROWS guard active
    spec_src = (vllm_root / "v1/worker/gpu/spec_decode/dflash/speculator.py").read_text()
    assert ".any()" not in spec_src
    assert "VLLM_MOET_DFLASH_ALLOW_MM_DECODE" not in spec_src

    ns: dict = {}
    exec(spec_src, ns)
    DF = ns["DFlashSpeculator"]
    SpecCfg = ns["DFlashSpeculatorConfig"]

    def _make_df(max_reqs: int, k: int, wide_cap: str = "256"):
        monkeypatch.setenv("VLLM_MOET_EXL3_WIDE_MAX_ROWS", wide_cap)
        obj = DF.__new__(DF)
        obj.max_num_reqs = max_reqs
        obj.num_speculative_steps = k
        sc = SpecCfg()
        sc.sample_from_anchor = False
        sc.num_query_tokens = k + 1
        DF.__init__(obj, SimpleNamespace(speculator_config=sc))
        return obj

    # Valid envelope: 16 * (1 + 7) * 2 = 256 <= 256, and supports_mm_inputs stays False
    df = _make_df(max_reqs=16, k=7, wide_cap="256")
    assert df.supports_mm_inputs is False
    assert df.num_query_per_req == 8

    # Overflow envelope: 32 * (1 + 7) * 2 = 512 > 256 -> fail-closed ValueError
    with pytest.raises(ValueError, match="WIDE_MAX_ROWS"):
        _make_df(max_reqs=32, k=7, wide_cap="256")


def test_real_built_so_ctypes_symbols_and_exact_argtypes(tmp_path: Path, monkeypatch):
    """CPU-only ctypes.CDLL verification against the REAL built SM120 .so libraries
    proving 100% symbol existence, exact argtypes lengths (36, 15, 8), and OSError safety."""
    build_dir = REPO_ROOT / "tools" / "glm54_sm120" / "kernels" / "build"
    expected = (
        ("libglm54_dualbank_mla_sm120.so", "glm54_launch_dualbank_mla_sm120", 36),
        ("libglm54_loop_boundary_sm120.so", "glm54_launch_loop_gate_commit_rmsnorm_sm120", 15),
        ("libglm54_dsa_indexer_topk_sm120.so", "glm54_launch_dsa_radix_topk2048_sm120", 8),
    )
    missing = [name for name, _, _ in expected if not (build_dir / name).is_file()]
    if missing:
        pytest.skip(f"built .so artifacts not present locally: {missing}")

    # 1. Direct ctypes.CDLL symbol existence on all 3 compiled .so files
    for so_name, sym_name, _ in expected:
        lib = ctypes.CDLL(str(build_dir / so_name))
        assert hasattr(lib, sym_name), f"{so_name} missing symbol {sym_name}"
    bnd_lib = ctypes.CDLL(str(build_dir / "libglm54_loop_boundary_sm120.so"))
    assert hasattr(bnd_lib, "glm54_launch_pcie_ipc_allreduce_norm_sm120")
    assert hasattr(bnd_lib, "glm54_launch_pcie_ipc_allreduce_norm_graph_sm120")
    assert hasattr(bnd_lib, "glm54_launch_pcie_ipc_allreduce_bf16_sm120")
    assert hasattr(bnd_lib, "glm54_launch_hring_allreduce_bf16_sm120")
    assert hasattr(bnd_lib, "glm54_launch_hring_allreduce_norm_bf16_sm120")
    assert hasattr(bnd_lib, "glm54_pcie_ipc_alloc_arena_sm120")
    assert hasattr(bnd_lib, "glm54_pcie_ipc_open_peer_sm120")
    assert hasattr(bnd_lib, "glm54_pcie_ipc_close_peer_sm120")
    assert hasattr(bnd_lib, "glm54_pcie_ipc_free_arena_sm120")

    from tools.glm54_sm120.pcie_ipc_ar_sm120 import load_boundary_ipc_lib

    bound_ipc = load_boundary_ipc_lib(build_dir / "libglm54_loop_boundary_sm120.so")
    assert bound_ipc is not None
    assert len(bound_ipc.launch_bf16.argtypes) == 16
    assert bound_ipc.launch_hring_bf16 is not None
    assert len(bound_ipc.launch_hring_bf16.argtypes) == 20
    assert bound_ipc.launch_hring_norm_bf16 is not None
    assert len(bound_ipc.launch_hring_norm_bf16.argtypes) == 23
    assert bound_ipc.launch_hring_norm_bf16.restype is ctypes.c_int
    assert len(bound_ipc.alloc_arena.argtypes) == 4
    assert len(bound_ipc.open_peer.argtypes) == 4
    assert len(bound_ipc.close_peer.argtypes) == 2
    assert len(bound_ipc.free_arena.argtypes) == 2
    assert bound_ipc.launch_bf16.restype is ctypes.c_int

    # 2. Verify patched Python loaders bind exact argtypes (36, 15, 8) + c_int restype
    vllm_root = tmp_path / "vllm"
    _build_verbatim_f7cfc345b9_fixture_tree(vllm_root)
    patcher.run_patcher(vllm_root, apply=True, groups=("mla_sm120", "idx_split"))

    # Dual-bank MLA loader (36 args)
    mla_src = (vllm_root / "v1/attention/backends/mla/flashinfer_mla_sparse_sm120.py").read_text()
    mla_src = mla_src.replace(
        "from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (\n"
        "    FlashInferMLASparseMetadata,\n"
        "    _get_workspace_buffer,\n"
        ")\n"
        "from vllm.v1.attention.backends.mla.flashmla_sparse import SparseMLABank\n",
        "FlashInferMLASparseMetadata = object\n_get_workspace_buffer = lambda d: None\nSparseMLABank = lambda **k: k\nAttentionLayer = object\n",
    )
    monkeypatch.setenv("VLLM_MOET_GLM54_DUALBANK_FUSED", "1")
    monkeypatch.setenv("VLLM_MOET_GLM54_DUALBANK_SO", str(build_dir / "libglm54_dualbank_mla_sm120.so"))
    mla_ns: dict = {}
    exec(mla_src, mla_ns)
    fn_mla = mla_ns["_load_glm54_dualbank_lib"]()
    assert fn_mla is not None
    assert len(fn_mla.argtypes) == 36
    assert fn_mla.restype is ctypes.c_int

    # Loop boundary loader (15 args)
    mod_src = (vllm_root / "models/glm_loop/nvidia/model.py").read_text()
    monkeypatch.setenv("VLLM_MOET_GLM54_FUSED_BOUNDARY", "1")
    monkeypatch.setenv("VLLM_MOET_GLM54_BOUNDARY_SO", str(build_dir / "libglm54_loop_boundary_sm120.so"))
    mod_ns: dict = {}
    exec(mod_src, mod_ns)
    fn_bnd = mod_ns["_load_glm54_boundary_lib"]()
    assert fn_bnd is not None
    assert len(fn_bnd.argtypes) == 15
    assert fn_bnd.restype is ctypes.c_int

    # DSA indexer Top-K loader (8 args)
    topk_src = (vllm_root / "model_executor/layers/indexer_topk.py").read_text()
    monkeypatch.setenv("VLLM_MOET_GLM54_TOPK_FUSED", "1")
    monkeypatch.setenv("VLLM_MOET_GLM54_TOPK_SO", str(build_dir / "libglm54_dsa_indexer_topk_sm120.so"))
    topk_ns: dict = {}
    exec(topk_src, topk_ns)
    fn_topk = topk_ns["_load_glm54_topk_lib"]()
    assert fn_topk is not None
    assert len(fn_topk.argtypes) == 8
    assert fn_topk.restype is ctypes.c_int

    # 3. Verify graceful try/except OSError fallback on corrupt .so files
    bad_so = tmp_path / "corrupt.so"
    bad_so.write_bytes(b"not-an-elf-binary")
    for ns_mod, fn_name, env_var, flag_var in (
        (mla_ns, "_load_glm54_dualbank_lib", "VLLM_MOET_GLM54_DUALBANK_SO", "_MOET_DUALBANK_CHECKED"),
        (mod_ns, "_load_glm54_boundary_lib", "VLLM_MOET_GLM54_BOUNDARY_SO", "_MOET_BOUNDARY_CHECKED"),
        (topk_ns, "_load_glm54_topk_lib", "VLLM_MOET_GLM54_TOPK_SO", "_MOET_TOPK_CHECKED"),
    ):
        monkeypatch.setenv(env_var, str(bad_so))
        ns_mod[flag_var] = False
        assert ns_mod[fn_name]() is None


def test_patched_sm120_mla_36arg_dualbank_singlebank_and_dcp_guard(tmp_path: Path, monkeypatch):
    """Verify P0-01 (36-arg dual-bank), P0-08 (single-bank forward_mqa window_size=0),
    and P0-09 (DCP > 1 fail-closed in both backend and impl)."""
    vllm_root = tmp_path / "vllm"
    _build_verbatim_f7cfc345b9_fixture_tree(vllm_root)
    patcher.run_patcher(vllm_root, apply=True, groups=("mla_sm120",))

    # P0-09a: FlashInferMLASparseSM120Backend.supports_combination rejects DCP > 1
    be_src = (vllm_root / "v1/attention/backends/mla/flashinfer_mla_sparse.py").read_text()
    be_ns: dict = {
        "get_current_vllm_config": lambda: SimpleNamespace(
            parallel_config=SimpleNamespace(decode_context_parallel_size=2)
        )
    }
    exec(be_src, be_ns)
    err = be_ns["FlashInferMLASparseSM120Backend"].supports_combination("nvfp4_ds_mla")
    assert err is not None and "decode_context_parallel_size=2" in err

    be_ns["get_current_vllm_config"] = lambda: SimpleNamespace(
        parallel_config=SimpleNamespace(decode_context_parallel_size=1)
    )
    assert be_ns["FlashInferMLASparseSM120Backend"].supports_combination("nvfp4_ds_mla") is None
    assert be_ns["FlashInferMLASparseSM120Backend"].supports_combination("trellis_mla") is None

    # P0-09b + P0-01 + P0-08: FlashInferMLASparseSM120Impl
    mla_src = (vllm_root / "v1/attention/backends/mla/flashinfer_mla_sparse_sm120.py").read_text()
    mla_src = mla_src.replace(
        "from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (\n"
        "    FlashInferMLASparseMetadata,\n"
        "    _get_workspace_buffer,\n"
        ")\n"
        "from vllm.v1.attention.backends.mla.flashmla_sparse import SparseMLABank\n",
        "FlashInferMLASparseMetadata = object\n_get_workspace_buffer = lambda d: None\nSparseMLABank = lambda **k: k\nAttentionLayer = object\n",
    )
    mla_ns: dict = {
        "AttentionType": SimpleNamespace(DECODER="decoder"),
        "get_current_vllm_config": lambda: SimpleNamespace(
            parallel_config=SimpleNamespace(decode_context_parallel_size=2)
        ),
        "flat_kv_row_view": lambda kv, bs: (kv.reshape(-1, kv.shape[-1]), bs),
    }
    exec(mla_src, mla_ns)
    Impl = mla_ns["FlashInferMLASparseSM120Impl"]

    with pytest.raises(NotImplementedError, match="decode_context_parallel_size=2"):
        Impl(16, 576, 0.1, 1, None, 128, "nvfp4_ds_mla", None, "decoder", None)

    # Now instantiate with DCP=1 and capture exact 36-arg calls
    mla_ns["get_current_vllm_config"] = lambda: SimpleNamespace(
        parallel_config=SimpleNamespace(decode_context_parallel_size=1)
    )
    calls: list[tuple] = []

    def _fake_launch(*args):
        calls.append(args)
        return 0

    mla_ns["_load_glm54_dualbank_lib"] = lambda: _fake_launch
    impl = Impl(16, 576, 0.125, 1, None, 128, "nvfp4_ds_mla", None, "decoder", None)
    impl.kv_cache_dtype = "nvfp4_ds_mla"
    impl.kv_lora_rank = 512
    impl.scale = 0.125
    impl.topk_indices_buffer = torch.zeros((4, 2048), dtype=torch.int32)

    q = torch.randn((4, 16, 576), dtype=torch.bfloat16)
    kv_p = torch.zeros((2, 64, 352), dtype=torch.uint8)
    kv_w = torch.zeros((2, 64, 352), dtype=torch.uint8)
    md = SimpleNamespace(
        block_size=64,
        block_table=torch.zeros((4, 2), dtype=torch.int32),
        req_id_per_token=torch.arange(4, dtype=torch.int32),
    )
    seq_pos_1d = torch.tensor([10, 60, 180, 255], dtype=torch.int32)

    # 1. Dual-bank (window_size=128, kv_format=0, global_scale=-1.0, page_shift=6, Split-K buffers cached)
    out_db = impl.forward_dual_bank(q, kv_p, impl.topk_indices_buffer, md, kv_w, None, md, seq_pos_1d=seq_pos_1d, window_size=128)
    assert out_db is not None and out_db.shape == (4, 16, 512)
    assert len(calls) == 1 and len(calls[0]) == 36
    c = calls[0]
    assert c[0] == 0            # kv_format = 0 (nvfp4_ds_mla)
    assert c[2] == -1.0         # nvfp4_latent_global_scale = -1.0
    assert c[3] == 16           # h_local = 16
    assert c[4] == 32           # wave-aligned num_splits = min(32, 376 // 4) = 32 for num_tokens=4
    assert c[19] == seq_pos_1d.data_ptr()  # seq_pos_1d
    assert c[20] == 128         # window_size = 128
    assert c[30] != 0 and c[31] != 0       # cached partial_o, partial_lse
    assert c[33] == 6           # page_shift = 64.bit_length() - 1 = 6

    # 2. P0-08: Single-bank forward_mqa (window_size=0, seq_pos_1d=0)
    out_sb, _ = impl.forward_mqa(q, kv_p, md, None)
    assert out_sb is not None and out_sb.shape == (4, 16, 512)
    assert len(calls) == 2 and len(calls[1]) == 36
    c1 = calls[1]
    assert c1[0] == 0 and c1[17] == 0 and c1[19] == 0 and c1[20] == 0

    # 3. Trellis KV (kv_format=1) requires 4096-entry FP16 LUT
    impl.kv_cache_dtype = "trellis_mla"
    assert impl.forward_dual_bank(q, kv_p, impl.topk_indices_buffer, md, kv_w, None, md, seq_pos_1d=seq_pos_1d, window_size=128) is None
    impl._trellis_lut = torch.zeros(4096, dtype=torch.float16)
    kv_t = torch.zeros((2, 64, 400), dtype=torch.uint8)
    out_tr = impl.forward_dual_bank(q, kv_t, impl.topk_indices_buffer, md, kv_t, None, md, seq_pos_1d=seq_pos_1d, window_size=128)
    assert out_tr is not None and calls[-1][0] == 1 and calls[-1][25] == impl._trellis_lut.data_ptr()

    # 4. fp8_ds_mla returns None cleanly (defers to FlashInfer FP8 path)
    impl.kv_cache_dtype = "fp8_ds_mla"
    assert impl.forward_dual_bank(q, kv_p, impl.topk_indices_buffer, md, kv_w, None, md, seq_pos_1d=seq_pos_1d, window_size=128) is None

    # 5. Fail-closed RuntimeError if nvfp4_ds_mla cannot launch in single-bank forward_mqa
    impl.kv_cache_dtype = "nvfp4_ds_mla"
    mla_ns["_load_glm54_dualbank_lib"] = lambda: None
    with pytest.raises(RuntimeError, match="refusing fallback to fp8_ds_mla"):
        impl.forward_mqa(q, kv_p, md, None)


def test_patched_loop_boundary_15arg_and_indexer_topk_8arg_dispatch(tmp_path: Path):
    """Verify P0-02 (exact 15-arg loop boundary ABI) and P1-01 (exact 8-arg radix top-k ABI)."""
    vllm_root = tmp_path / "vllm"
    _build_verbatim_f7cfc345b9_fixture_tree(vllm_root)
    patcher.run_patcher(vllm_root, apply=True, groups=("mla_sm120", "idx_split"))

    # 1. Verify P0-02 15-arg loop boundary signature order
    mod_ns: dict = {}
    exec((vllm_root / "models/glm_loop/nvidia/model.py").read_text(), mod_ns)
    assert len(mod_ns["_MOET_BOUNDARY_ARGTYPES"]) == 15
    assert mod_ns["_MOET_BOUNDARY_ARGTYPES"][:3] == (ctypes.c_int, ctypes.c_int, ctypes.c_int)
    assert mod_ns["_MOET_BOUNDARY_ARGTYPES"][12] is ctypes.c_int
    assert mod_ns["_MOET_BOUNDARY_ARGTYPES"][13] is ctypes.c_float
    assert mod_ns["_MOET_BOUNDARY_ARGTYPES"][14] is ctypes.c_void_p

    # 2. Verify P1-01 8-arg DSA radix topk2048 signature order
    topk_ns: dict = {
        "envs": SimpleNamespace(VLLM_BATCH_INVARIANT=False),
        "current_platform": SimpleNamespace(is_device_capability_family=lambda f: f == 120),
        "logger": SimpleNamespace(info_once=lambda *a, **k: None),
    }
    exec((vllm_root / "model_executor/layers/indexer_topk.py").read_text(), topk_ns)
    assert len(topk_ns["_MOET_TOPK_ARGTYPES"]) == 8
    assert topk_ns["_MOET_TOPK_ARGTYPES"] == (
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_void_p,
    )
    # CPU tensor cleanly returns False without launching CUDA kernel
    assert topk_ns["_try_glm54_radix_topk2048"](
        torch.zeros((2, 4096), dtype=torch.float32),
        torch.tensor([4096, 4096], dtype=torch.int32),
        torch.zeros((2, 2048), dtype=torch.int32),
        2048,
    ) is False


def test_patched_idxsplit_prefill_compressed_row_ends_no_oob(tmp_path: Path, monkeypatch):
    """Verify P0-10: _tq_idxsplit_prefill passes (zeros, cu_ke - cu_ks) to
    ops.top_k_per_row_prefill and row_starts=None to _merge_dcp_topk_global."""
    vllm_root = tmp_path / "vllm"
    _build_verbatim_f7cfc345b9_fixture_tree(vllm_root)
    patcher.run_patcher(vllm_root, apply=True, groups=("idx_split",))

    src = (vllm_root / "model_executor/layers/sparse_attn_indexer.py").read_text().replace(
        "from vllm.distributed.parallel_state import get_tp_group as _tq_get_tp_group",
        "_tq_get_tp_group = lambda: None",
    )
    topk_calls: list[tuple] = []
    dcp_calls: list[dict] = []

    fake_ops = SimpleNamespace(
        cp_gather_indexer_k_quant_cache=lambda *a, **k: None,
        top_k_per_row_prefill=lambda logits, starts, ends, out, n, s0, s1, k: topk_calls.append(
            (starts.clone(), ends.clone(), logits.shape[1])
        ),
    )
    ns: dict = {
        "ops": fake_ops,
        "fp8_fp4_mqa_logits": lambda q, k, w, ks, ke, max_k: torch.zeros((ks.numel(), max_k), dtype=torch.float32),
        "_merge_dcp_topk_global": lambda *a, **kw: dcp_calls.append(kw),
        "current_platform": SimpleNamespace(is_cuda=lambda: False),
        "logger": SimpleNamespace(warning=lambda *a, **k: None),
    }
    exec(src, ns)

    # Mock all_gather so we can execute _tq_idxsplit_prefill end-to-end on CPU
    ns["_tq_idxsplit_all_gather"] = lambda st, recv, send, per: None
    state = ns["_TqIdxSplit"](
        depth=16, check=0, bands=False,
        tp=SimpleNamespace(world_size=4, rank_in_group=0, device_group=None),
        pynccl=None, dcp_world=2, dcp_rank=0,
    )
    # Multi-request batch where request 1 starts at cu_ks=100 (previously OOB past max_seqlen_k=64!)
    chunk = SimpleNamespace(
        skip_kv_gather=False,
        total_seq_lens=200,
        local_total_seq_lens=100,
        max_local_total_seq_lens=100,
        num_reqs=2,
        token_start=0,
        token_end=4,
        block_table=None,
        local_cu_seq_lens=None,
        cu_seqlen_ks=torch.tensor([0, 0, 100, 100], dtype=torch.int32),
        cu_seqlen_ke=torch.tensor([32, 33, 140, 141], dtype=torch.int32),
        max_seqlen_k=64,
    )
    done = ns["_tq_idxsplit_prefill"](
        state,
        "language_model.model.layers.26.self_attn.indexer.k_cache",
        [chunk],
        None,
        torch.zeros((4, 32, 128), dtype=torch.float32),
        None,
        torch.zeros((4, 32), dtype=torch.float32),
        torch.zeros((100, 128), dtype=torch.float32),
        torch.zeros((100, 1), dtype=torch.float32),
        torch.full((4, 16), -1, dtype=torch.int32),
        16,
        False,
        dcp_world_size=2,
        dcp_rank=0,
    )
    assert done == {id(chunk)}
    assert len(topk_calls) == 1
    starts, ends, width = topk_calls[0]
    assert torch.equal(starts, torch.zeros_like(ends))
    assert (ends <= width).all()
    assert len(dcp_calls) == 1 and dcp_calls[0]["row_starts"] is None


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

def _write_mini_safetensors_exl3(
    ckpt_dir: Path,
    layers: dict[int, list[int]],
    H: int = 128,
    I: int = 128,
    prefix: str = "model.layers.",
):
    """Create a tiny valid MUL1 EXL3 safetensors checkpoint for CPU unit tests."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    wm: dict[str, str] = {}
    for L, expert_bits in layers.items():
        shard_name = f"layer-{L:03d}.safetensors"
        tensors: dict[str, np.ndarray] = {}
        for e, k in enumerate(expert_bits):
            p = f"{prefix}{L}.mlp.experts.{e}."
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


def test_exl3_arena_loop_weight_sharing_and_dual_l2_policy(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("VLLM_MOE_W2_EXL3_WAVE_WIDE_CUBIN_DIR", raising=False)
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
    # Silicon-proven Dual L2 Policy (RTX PRO 6000 Exp 3A-3C): 28-layer routed MoE
    # (1,008 MiB >> 128 MiB L2) uses evict_first on BOTH Cycle-0 and Cycle-1.
    assert pol_c0.region == "cycle0" and pol_c0.l2_hint == "evict_first"
    assert pol_c1.region == "cycle1" and pol_c1.l2_hint == "evict_first"

    # Prefix resolution checks (including slot 78 = Cycle-1 L50 NOT misclassified as MTP!)
    assert resolve_physical_layer_from_prefix("language_model.model.layers.54.mlp.experts") == (54, 26, False)
    assert resolve_physical_layer_from_prefix("language_model.model.layers.78.mlp.experts") == (78, 50, False)
    assert resolve_physical_layer_from_prefix("language_model.model.layers.82.mlp.experts") == (82, 54, False)
    assert resolve_physical_layer_from_prefix("model.layers.78.mtp_block.mlp.experts") == (78, 78, True)
    assert resolve_physical_layer_from_prefix("model.layers.106.mlp.experts") == (106, 78, True)
    assert slot_l2_policy(0).region == "prelude" and slot_l2_policy(0).l2_hint == "evict_first"
    assert slot_l2_policy(53).region == "cycle0" and slot_l2_policy(53).l2_hint == "evict_first"
    assert slot_l2_policy(81).region == "cycle1" and slot_l2_policy(81).l2_hint == "evict_first"
    assert slot_l2_policy(82).region == "coda" and slot_l2_policy(82).l2_hint == "evict_first"
    assert slot_l2_policy(106, is_mtp=True).region == "mtp" and slot_l2_policy(106, is_mtp=True).l2_hint == "evict_first"

    # compact_weight_l2_policy: "retain" (l2norm) ONLY for Cycle-0 compact weights <= 128 MiB
    assert SM120_L2_CAPACITY_MIB == 128.0
    assert compact_weight_l2_policy("cycle0", 32.0) == "retain"
    assert compact_weight_l2_policy("cycle0", 128.0) == "retain"
    assert compact_weight_l2_policy("cycle0", 128.1) == "evict_first"
    assert compact_weight_l2_policy("cycle0", 1008.0) == "evict_first"
    assert compact_weight_l2_policy("cycle0", 0.0) == "evict_first"
    for non_c0 in ("prelude", "cycle1", "coda", "mtp"):
        assert compact_weight_l2_policy(non_c0, 32.0) == "evict_first"
        assert compact_weight_l2_policy(non_c0, 128.0) == "evict_first"
    with pytest.raises(ValueError, match="Unknown L2 policy phase"):
        compact_weight_l2_policy("invalid_phase", 32.0)
    with pytest.raises(ValueError, match="working_set_mib"):
        compact_weight_l2_policy("cycle0", -1.0)
    with pytest.raises(ValueError, match="working_set_mib"):
        compact_weight_l2_policy("cycle0", float("nan"))

    # override_quantization_method + Exl3LoopTier.forward_topk via attached exec_tier
    assert Exl3Glm54QuantConfig.override_quantization_method({"quant_method": "mxfp8"}, "exl3") == "exl3"
    assert Exl3Glm54QuantConfig.override_quantization_method({"quant_method": "mxfp8"}, "fp8") is None

    dispatched: list[tuple[int, tuple[int, ...]]] = []

    class _MockExecTier:
        def __init__(self):
            self.layers = []
            self.stores = {}
            self.reach = {}
            self.own = {}
            self.ext = None
            self._work_dirty = False

        def forward_topk(self, phys, x, topk_ids, topk_weights, mask=None):
            dispatched.append((phys, tuple(x.shape)))
            return torch.zeros_like(x, dtype=torch.float32)

    tier.attach_exec_tier(_MockExecTier())
    x_bf16 = torch.randn((2, 128), dtype=torch.bfloat16)
    out = tier.forward_topk(26, x_bf16, torch.zeros((2, 2), dtype=torch.int32), torch.ones((2, 2)))
    assert out.dtype == torch.bfloat16 and out.shape == (2, 128)
    assert dispatched == [(26, (2, 128))]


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


def test_exl3_ckpt_glm54_language_model_prefix_discovery_and_store(tmp_path: Path):
    """Verify Exl3Checkpoint & Exl3LayerStore auto-detect BOTH GLM-5.4
    `model.language_model.layers.` and legacy GLM-5.3 `model.layers.` prefixes."""
    # 1. GLM-5.4 VLM checkpoint layout (`model.language_model.layers.{L}.mlp.experts...`)
    ckpt54_dir = tmp_path / "glm54_exl3"
    _write_mini_safetensors_exl3(
        ckpt54_dir,
        {3: [5, 5, 5, 5], 26: [3, 4, 3, 4], 50: [4, 5, 4, 5]},
        H=128,
        I=128,
        prefix="model.language_model.layers.",
    )
    ck54 = Exl3Checkpoint(str(ckpt54_dir))
    try:
        assert ck54.layers() == [3, 26, 50]
        assert ck54._layer_prefix == "model.language_model.layers."
        assert ck54.layer_prefix(26) == "model.language_model.layers."
        assert ck54.layer_meta(3)["bits_set"] == (5,)
        assert ck54.layer_meta(26)["bits_set"] == (3, 4)
        assert ck54.layer_meta(50)["bits_set"] == (4, 5)
        ck54.check_mul1(26, 0)
        ex = ck54.expert_numpy(50, 1)
        assert ex["bits"] == 5 and ex["g"].shape == (8, 8, 80)
        assert len(ck54.layer_spans(26)) == 1

        # Loop weight-sharing through Exl3LoopTier works seamlessly on GLM-5.4 prefix
        tier = Exl3LoopTier(ck54, device="cpu", tp=1, rank=0, slab_mb=16)
        st_c0, _ = tier.bind_slot(26)
        st_c1, _ = tier.bind_slot(54)
        assert st_c0 is st_c1
        assert st_c0.bits_set == (3, 4)
        st_l3 = tier.add_layer(3)
        assert st_l3.bits_set == (5,) and not st_l3.is_mixed
    finally:
        ck54.close()

    # 2. Legacy GLM-5.3 layout (`model.layers.{L}.mlp.experts...`) stays 100% compatible
    ckpt53_dir = tmp_path / "glm53_exl3"
    _write_mini_safetensors_exl3(ckpt53_dir, {3: [3, 4, 3, 4]}, H=128, I=128, prefix="model.layers.")
    ck53 = Exl3Checkpoint(str(ckpt53_dir))
    try:
        assert ck53.layers() == [3]
        assert ck53._layer_prefix == "model.layers."
        assert ck53.layer_meta(3)["bits"] == 34
    finally:
        ck53.close()


def test_exl3_manifest_28_canon_coverage_sha256_and_tier_routing(tmp_path: Path, monkeypatch):
    """Verify 28-canon GLM-5.4 manifest coverage (K=3/4/5 x TP4/TP8), SHA-256 fail-closed
    startup validation, and uniform-K + mixed-K routing via fast_lib."""
    import hashlib
    from tools.glm53_sm120 import exl3_tier as tier_mod
    from tools.glm54_sm120.kernels.gen_glm54_exl3_sass import GLM54_PRESETS

    # 1. Preset matrix has exact 28 canons covering K=3/4/5 x TP4(N=512)/TP8(N=256)
    assert len(GLM54_PRESETS) == 28
    key_set = {
        (s["mode"], s.get("dir", ""), s["bits"], s["k"], s.get("n", 0), s.get("l2_policy", "evict_first"))
        for s in GLM54_PRESETS
    }
    for n_dim in (256, 512):
        for k_bits in (3, 4, 5):
            assert ("moe-m8", "up", k_bits, 6144, n_dim, "evict_first") in key_set
            assert ("moe-m8", "dn", k_bits, n_dim, 6144, "evict_first") in key_set
        for k_bits in (3, 4):
            assert ("moe-x4c", "up", k_bits, 6144, n_dim, "evict_first") in key_set
            assert ("moe-x4c", "dn", k_bits, n_dim, 6144, "evict_first") in key_set
    # Cycle-0 compact l2norm pair + 6 dense-splitk K=6/7 canons
    assert ("moe-m8", "up", 4, 6144, 512, "evict_normal") in key_set
    assert ("moe-m8", "dn", 4, 512, 6144, "evict_normal") in key_set
    assert sum(1 for s in GLM54_PRESETS if s["mode"] == "dense-splitk") == 6

    # 2. Validate built 28-canon manifest.json SHA-256 on disk when present
    built_exl3_dir = REPO_ROOT / "tools" / "glm54_sm120" / "kernels" / "build" / "exl3_sass"
    if (built_exl3_dir / "manifest.json").is_file():
        m_real = validate_cubin_manifest(built_exl3_dir)
        assert m_real is not None and len(m_real["canons"]) == 28
        for c in m_real["canons"]:
            if c["mode"] == "moe-m8" and c["dir"] == "dn":
                assert c["block_threads"] == 256

    # 3. Synthetic manifest.json SHA-256 startup validation & tamper fail-closed
    mdir = tmp_path / "cubins"
    mdir.mkdir()
    payload = b"\x7fELF-fake-sm120-cubin"
    sha = hashlib.sha256(payload).hexdigest()
    (mdir / "c_up.cubin").write_bytes(payload)
    (mdir / "c_dn.cubin").write_bytes(payload)
    manifest_obj = {
        "schema_version": 1,
        "arch": "sm_120a",
        "canons": [
            {
                "cubin": "c_up.cubin", "entry": "e_up", "block_threads": 512,
                "k": 128, "n": 128, "bits": 5, "mode": "moe-m8", "dir": "up",
                "l2_policy": "evict_first", "sha256": sha,
            },
            {
                "cubin": "c_dn.cubin", "entry": "e_dn", "block_threads": 256,
                "k": 128, "n": 128, "bits": 5, "mode": "moe-m8", "dir": "dn",
                "l2_policy": "evict_first", "sha256": sha,
            },
        ],
    }
    (mdir / "manifest.json").write_text(json.dumps(manifest_obj), encoding="utf-8")
    (mdir / "SHA256SUMS").write_text(f"{sha}  c_up.cubin\n{sha}  c_dn.cubin\n", encoding="utf-8")
    assert validate_cubin_manifest(mdir) is not None

    # Tampering a single byte must fail closed on startup
    (mdir / "c_dn.cubin").write_bytes(payload + b"X")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        validate_cubin_manifest(mdir)
    (mdir / "c_dn.cubin").write_bytes(payload)

    # 4. Exl3Tier queries fast_lib availability first and routes BOTH uniform-K (n_cap_b=0)
    #    and mixed-K layers through exl3_wide_mixed_init_c + exl3_wide_layer_mixed_c
    ckpt_dir = tmp_path / "uni_and_mix"
    _write_mini_safetensors_exl3(
        ckpt_dir,
        {3: [5, 5, 5, 5], 26: [4, 5, 4, 5]},
        H=128,
        I=128,
        prefix="model.language_model.layers.",
    )
    init_calls: list[tuple[int, int, int, int]] = []
    wide_calls: list[tuple[int, int, int, int]] = []

    class _FakeFastLib:
        def exl3_wide_available_c(self, dev, b, h, i):
            return 1 if b in (4, 5) else 0

        def exl3_x4c_available_c(self, dev, b, h, i):
            return 1 if b in (3, 4) else 0

        def exl3_wide_mixed_init_c(self, dev, b, h, i):
            init_calls.append((dev, b, h, i))
            return 0

        def exl3_wide_layer_mixed_c(self, *args):
            # args[21..24] = bits_a, bits_b, n_cap_a, n_cap_b
            wide_calls.append((args[21], args[22], args[23], args[24]))
            return 0

        def exl3_x4c_layer_mixed_fast_c(self, *args):
            return 0

    class _FakeExtNoCanons:
        def exl3_wave_wide_available(self, b, h, i, guarded):
            return False

        def exl3_wave_x4c_available(self, b, h, i):
            return False

        def exl3_wave_wide_describe(self):
            return "none"

    monkeypatch.setenv("VLLM_MOE_W2_EXL3_WAVE_WIDE_CUBIN_DIR", str(mdir))
    monkeypatch.setattr(tier_mod, "_get_x4c_fast_lib", lambda: _FakeFastLib())
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda _dev=None: SimpleNamespace(cuda_stream=0)
    )

    # Uniform K=5 (L3) + Mixed K=4/5 (L26) must succeed even though ext reports False!
    exec_tier = tier_mod.Exl3Tier(
        str(ckpt_dir), layers=(3, 26), device="cpu", tp=1, rank=0, topk=2,
        max_rows=8, prefill="x4c", ext=_FakeExtNoCanons(),
    )
    assert (0, 5, 128, 128) in init_calls
    assert (0, 4, 128, 128) in init_calls
    assert exec_tier._use_fast_wide[3] is True
    assert exec_tier._use_fast_wide[26] is True
    # x4c_ok uses fast_lib.exl3_x4c_available_c (K=5 unavailable -> False)
    assert exec_tier.x4c_ok(3) is False
    assert exec_tier.x4c_ok(26) is False

    x_in = torch.zeros((2, 128), dtype=torch.half)
    ids = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    wts = torch.full((2, 2), 0.5, dtype=torch.float32)
    exec_tier.forward_topk(3, x_in, ids, wts)
    exec_tier.forward_topk(26, x_in, ids, wts)
    # L3 uniform-K routed through exl3_wide_layer_mixed_c with n_cap_b == 0
    assert wide_calls[0][0] == 5 and wide_calls[0][1] == 0 and wide_calls[0][2] > 0 and wide_calls[0][3] == 0
    # L26 mixed-K routed with both n_cap_a > 0 and n_cap_b > 0
    assert wide_calls[1][0] == 4 and wide_calls[1][1] == 5 and wide_calls[1][2] > 0 and wide_calls[1][3] > 0

    # Exl3LoopTier also calls fast_lib.exl3_wide_mixed_init_c for uniform-K layers!
    init_calls.clear()
    loop_tier = Exl3LoopTier(str(ckpt_dir), device="cpu", tp=1, rank=0, slab_mb=0)
    loop_tier.add_layer(3)
    mock_exec = SimpleNamespace(
        layers=[], stores={}, reach={}, own={}, _use_fast_wide={},
        ext=_FakeExtNoCanons(), _work_dirty=False,
    )
    loop_tier.attach_exec_tier(mock_exec)
    assert (0, 5, 128, 128) in init_calls
    assert mock_exec._use_fast_wide[3] is True


def test_exl3_l78_mxfp8_skip_when_absent_from_ckpt(tmp_path: Path):
    """Verify EXL3 routing skips MTP L78 when `78 not in ckpt.layers()` or
    `draft_mode == 'mxfp8'` while keeping Cycle-1 slot 78 (physical L50) in EXL3."""
    # Checkpoint with trunk layers only (26 & 50) — NO physical layer 78 (draft_mode=mxfp8)
    ckpt_no78 = tmp_path / "exl3_no_l78"
    _write_mini_safetensors_exl3(
        ckpt_no78,
        {26: [3, 4, 3, 4], 50: [4, 4, 4, 4]},
        H=128,
        I=128,
        prefix="model.language_model.layers.",
    )
    tier = Exl3LoopTier(str(ckpt_no78), device="cpu", tp=1, rank=0, slab_mb=0)
    assert tier.has_layer(50) is True
    assert tier.has_layer(78) is False
    # Slot 78 without mtp tag is Cycle-1 of physical L50 -> MUST still route to EXL3!
    assert tier.should_route_exl3("language_model.model.layers.78.mlp.experts") is True
    # MTP L78 prefixes resolve to phys=78 (absent from ckpt) -> MUST skip EXL3!
    assert tier.should_route_exl3("model.layers.78.mtp_block.mlp.experts") is False
    assert tier.should_route_exl3("model.layers.106.mlp.experts") is False

    cfg_auto = Exl3Glm54QuantConfig(exl3_dir=str(ckpt_no78))
    assert cfg_auto.route_module("language_model.model.layers.26.mlp.experts") == "exl3_moe"
    assert cfg_auto.route_module("language_model.model.layers.78.mlp.experts") == "exl3_moe"
    assert cfg_auto.route_module("model.layers.78.mtp_block.mlp.experts") == "modelopt_mxfp8"
    assert cfg_auto.route_module("model.layers.106.mlp.experts") == "modelopt_mxfp8"

    # Checkpoint WITH physical L78: draft_mode='auto' routes L78 to EXL3; draft_mode='mxfp8' keeps L78 in MXFP8
    ckpt_with78 = tmp_path / "exl3_with_l78"
    _write_mini_safetensors_exl3(
        ckpt_with78,
        {50: [4, 4, 4, 4], 78: [4, 4, 4, 4]},
        H=128,
        I=128,
        prefix="model.language_model.layers.",
    )
    cfg_with78 = Exl3Glm54QuantConfig(exl3_dir=str(ckpt_with78), draft_mode="auto")
    assert cfg_with78.route_module("model.layers.78.mtp_block.mlp.experts") == "exl3_moe"

    cfg_draft_mxfp8 = Exl3Glm54QuantConfig(exl3_dir=str(ckpt_with78), draft_mode="mxfp8")
    assert cfg_draft_mxfp8.route_module("model.layers.78.mtp_block.mlp.experts") == "modelopt_mxfp8"
    assert cfg_draft_mxfp8.route_module("language_model.model.layers.78.mlp.experts") == "exl3_moe"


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
        "MODE", "DCP", "WEIGHT_FORMAT", "QUANT_OVERRIDE", "KV_DTYPE", "SPEC",
        "DFLASH_K", "MAX_SEQS", "WIDE_MAX_ROWS", "HOST_2M_PTE",
        "VLLM_MOET_HOST_2M_PTE", "NCCL_P2P_USE_CUDA_MEMCPY",
        "NCCL_P2P_READ_ENABLE", "FAIR_SHARE", "FAIR_CHUNK", "EXL3_SLAB_MB",
        "EXL3_CKPT_DIR", "ALLOW_EXPERIMENTAL_REENTRANT_PP2",
        "ALLOW_EXPERIMENTAL_TRELLIS_MLA", "REASONING_PARSER", "TOOL_CALL_PARSER",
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
    "mode,gpus,wf,kv,spec,extra",
    [
        ("dp2_tp4", "0,1,2,3", "exl3_mixed", "nvfp4_ds_mla", "dflash2", {}),
        ("dp2_tp4", "4,5,6,7", "exl3_mixed", "trellis_mla", "mtp3", {"ALLOW_EXPERIMENTAL_TRELLIS_MLA": "1"}),
        ("pp2_reent", "0,1,2,3,4,5,6,7", "exl3_mixed", "nvfp4_ds_mla", "dflash2", {}),
        ("pp2_reent", "0,1,2,3,4,5,6,7", "nvfp4", "fp8_ds_mla", "dflash2", {}),
        ("pp2_stock", "0,1,2,3,4,5,6,7", "mxfp4", "nvfp4_ds_mla", "mtp3", {}),
        ("tp8", "0,1,2,3,4,5,6,7", "nvfp4", "trellis_mla", "none", {"ALLOW_EXPERIMENTAL_TRELLIS_MLA": "1"}),
    ],
)
def test_launcher_dry_matrix(mode, gpus, wf, kv, spec, extra):
    env_req = {
        "MODE": mode,
        "GPUS": gpus,
        "WEIGHT_FORMAT": wf,
        "KV_DTYPE": kv,
        "SPEC": spec,
        "HOST_2M_PTE": "vmm",
    }
    env_req.update(extra)
    r = _run_launcher(env_req)
    assert r.returncode == 0, r.stderr
    header, cmdline = r.stdout.splitlines()[:2]
    argv = shlex.split(cmdline)
    assert f"mode={mode}" in header
    assert "--attention-backend" in argv and "FLASHINFER_MLA_SPARSE_SM120" in argv
    assert kv in argv
    assert "VLLM_MOET_HOST_2M_PTE=vmm" in argv
    assert "VLLM_MOET_OFFLOAD_EXCLUDE_SWA=1" in argv
    # Reasoning & tool-call parsers default to glm47
    assert "--reasoning-parser" in argv and argv[argv.index("--reasoning-parser") + 1] == "glm47"
    assert "--enable-auto-tool-choice" in argv
    assert "--tool-call-parser" in argv and argv[argv.index("--tool-call-parser") + 1] == "glm47"
    # No forced --quantization modelopt_fp4 / mxfp4 on hybrid checkpoints; exl3_mixed sets --quantization exl3
    if wf == "exl3_mixed":
        assert "--quantization" in argv and argv[argv.index("--quantization") + 1] == "exl3"
    else:
        assert "--quantization" not in argv
    # SM120 backend always uses DCP=1
    assert "--decode-context-parallel-size" in argv
    assert argv[argv.index("--decode-context-parallel-size") + 1] == "1"
    if mode == "pp2_reent":
        assert "VLLM_MOET_GLM54_REENTRANT_PP2=1" in argv
        assert "VLLM_MOET_GLM54_PP2_CUT=42" in argv
    elif mode == "pp2_stock":
        assert "VLLM_PP_LAYER_PARTITION=54,52" in argv


def test_launcher_fail_closed_guards():
    # 0. 8-card auto default is MODE=tp8; MODE=pp2_reent is live-ready on 8 cards
    r_auto8 = _run_launcher({"GPUS": "0,1,2,3,4,5,6,7"})
    assert r_auto8.returncode == 0 and "mode=tp8" in r_auto8.stdout.splitlines()[0]

    # 1. MODE=pp2_reent runs directly on 8 cards; experimental trellis_mla still fails closed
    r_reent = _run_launcher({"MODE": "pp2_reent", "GPUS": "0,1,2,3,4,5,6,7"})
    assert r_reent.returncode == 0 and "reent_pp2=1(cut=42)" in r_reent.stdout.splitlines()[0]
    r_trellis = _run_launcher({"GPUS": "0,1,2,3", "KV_DTYPE": "trellis_mla"})
    assert r_trellis.returncode != 0 and "REFUSED" in r_trellis.stderr

    # 2. DCP > 1 fail-closed guard
    r_dcp = _run_launcher({"MODE": "dp2_tp4", "GPUS": "0,1,2,3", "DCP": "2"})
    assert r_dcp.returncode != 0 and "REFUSED" in r_dcp.stderr

    # 3. NCCL P2P MEMCPY + READ refusal
    r_nccl = _run_launcher(
        {
            "GPUS": "0,1,2,3,4,5,6,7",
            "NCCL_P2P_USE_CUDA_MEMCPY": "1",
            "NCCL_P2P_READ_ENABLE": "1",
        }
    )
    assert r_nccl.returncode != 0 and "REFUSED" in r_nccl.stderr

    # 4. HOST_2M_PTE=uvm refusal
    for env_key in ("HOST_2M_PTE", "VLLM_MOET_HOST_2M_PTE"):
        r_uvm = _run_launcher({"GPUS": "0,1,2,3", env_key: "uvm"})
        assert r_uvm.returncode != 0 and "REFUSED" in r_uvm.stderr

    # 5. WIDE_MAX_ROWS overflow refusal (32 * (1+7) * 2 = 512 > 256)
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

    # 6. GPUS=all refusal + wrong card count refusals
    assert _run_launcher({"GPUS": "all"}).returncode != 0
    assert _run_launcher({"MODE": "pp2_reent", "GPUS": "0,1,2,3", "ALLOW_EXPERIMENTAL_REENTRANT_PP2": "1"}).returncode != 0
    assert _run_launcher({"MODE": "dp2_tp4", "GPUS": "0,1,2,3,4,5,6,7"}).returncode != 0

    # 7. FAIR_CHUNK < 512 under EXL3 refusal (protects x4c-ws8-v3)
    r_fc = _run_launcher(
        {
            "GPUS": "0,1,2,3",
            "WEIGHT_FORMAT": "exl3_mixed",
            "FAIR_SHARE": "0.5",
            "FAIR_CHUNK": "256",
        }
    )
    assert r_fc.returncode != 0 and "FAIR_CHUNK" in r_fc.stderr

    # 8. Non-power-of-2 EXL3_SLAB_MB refusal
    assert _run_launcher({"GPUS": "0,1,2,3", "EXL3_SLAB_MB": "100"}).returncode != 0


# ==============================================================================
# 8. SM120 PCIe Gen5 CUDA IPC AllReduce (TP4 & Hierarchical TP8)
# ==============================================================================

def test_pcie_ipc_ar_layout_and_peer_topology():
    from tools.glm54_sm120.pcie_ipc_ar_sm120 import (
        DEFAULT_MAX_BYTES,
        compute_ipc_arena_layout,
        is_pcie_ipc_ar_enabled,
        parse_max_ipc_bytes,
        parse_max_safe_ctas,
        required_peer_ranks,
    )

    assert is_pcie_ipc_ar_enabled({}) is False
    assert is_pcie_ipc_ar_enabled({"VLLM_MOET_GLM54_PCIE_IPC_AR": "1"}) is True
    assert parse_max_ipc_bytes({}) == DEFAULT_MAX_BYTES == 3 * 1024 * 1024
    assert parse_max_safe_ctas({}) == 128

    l4 = compute_ipc_arena_layout(4, 128)
    assert l4.slot_stride_bytes == 128 * 6144 * 2 == 1_572_864
    assert l4.intra_data_off == 0
    assert l4.intra_flag_off == 2 * l4.slot_stride_bytes
    assert l4.numa_data_off is None and l4.numa_flag_off is None
    assert l4.total_bytes == 3_153_920  # ~3.01 MiB/GPU

    l8 = compute_ipc_arena_layout(8, 128)
    assert l8.slot_stride_bytes == 1_572_864
    assert l8.numa_data_off == l8.intra_flag_off + 4096
    assert l8.numa_flag_off == l8.numa_data_off + 2 * l8.slot_stride_bytes
    assert l8.dev_gen_off == l8.numa_flag_off + 4096
    assert l8.total_bytes == 6_303_744  # ~6.01 MiB/GPU

    # TP4: 3 peers/GPU; TP8: ONLY 4 peers/GPU (3 intra-NUMA + rank ^ 4)!
    for r in range(4):
        island, intra, cross, all_p = required_peer_ranks(r, 4)
        assert island == (0, 1, 2, 3)
        assert len(intra) == 3 and r not in intra
        assert cross is None and all_p == intra

    for r in range(8):
        island, intra, cross, all_p = required_peer_ranks(r, 8)
        assert island == ((0, 1, 2, 3) if r < 4 else (4, 5, 6, 7))
        assert len(intra) == 3 and r not in intra
        assert cross == (r ^ 4)
        assert len(all_p) == 4 and set(all_p) == set(intra) | {r ^ 4}

    for bad_tp in (1, 2, 6, 16):
        with pytest.raises(ValueError):
            compute_ipc_arena_layout(bad_tp)
    with pytest.raises(ValueError):
        compute_ipc_arena_layout(8, 129)
    with pytest.raises(ValueError):
        parse_max_ipc_bytes({"VLLM_MOET_GLM54_PCIE_IPC_MAX_BYTES": "8"})
    with pytest.raises(ValueError):
        parse_max_safe_ctas({"VLLM_MOET_GLM54_PCIE_IPC_MAX_CTAS": "256"})


def _run_simulated_collective_init(
    world_size: int,
    *,
    fail_open_on_rank: int | None = None,
    max_bytes: int | None = None,
):
    """Run real `Sm120PcieIpcAllReduce.__init__` across `world_size` threads in-process."""
    import threading
    from tools.glm54_sm120.pcie_ipc_ar_sm120 import (
        BoundBoundaryIpcLib,
        Sm120PcieIpcAllReduce,
    )

    barrier = threading.Barrier(world_size)
    lock = threading.Lock()
    shared_slots: list[object] = [None] * world_size

    class _SimDist:
        def __init__(self, r: int):
            self._r = r

        def get_world_size(self, group):
            return world_size

        def get_rank(self, group):
            return self._r

        def all_gather_object(self, out_list, obj, group=None):
            shared_slots[self._r] = obj
            barrier.wait()
            snap = list(shared_slots)
            barrier.wait()
            for i in range(world_size):
                out_list[i] = snap[i]

    events: dict[int, dict[str, list]] = {
        r: {"alloc": [], "open": [], "close": [], "free": [], "launch": []}
        for r in range(world_size)
    }

    def _make_fake_lib(r: int) -> BoundBoundaryIpcLib:
        def alloc_arena(dev_id, total_bytes, out_ptr, out_handle):
            base = 0x1000_0000 * (r + 1)
            out_ptr._obj.value = base
            for i in range(64):
                out_handle[i] = (r * 17 + i) & 0xFF
            with lock:
                events[r]["alloc"].append((dev_id, total_bytes, base))
            return 0

        def open_peer(local_dev, peer_dev, handle_arr, out_ptr):
            with lock:
                events[r]["open"].append((local_dev, peer_dev, bytes(handle_arr)))
            if fail_open_on_rank is not None and r == fail_open_on_rank:
                return 217  # cudaErrorPeerAccessUnsupported
            # Map peer device back to deterministic synthetic remote pointer
            peer_base = 0x2000_0000 * (peer_dev + 1) + 0x1000 * r
            out_ptr._obj.value = peer_base
            return 0

        def close_peer(local_dev, peer_ptr):
            with lock:
                events[r]["close"].append((local_dev, int(peer_ptr)))
            return 0

        def free_arena(local_dev, dev_ptr):
            with lock:
                events[r]["free"].append((local_dev, int(dev_ptr)))
            return 0

        def launch_bf16(*args):
            with lock:
                events[r]["launch"].append(args)
            return 0

        return BoundBoundaryIpcLib(
            path="<fake-ipc-so>",
            cdll=None,
            launch_bf16=launch_bf16,
            alloc_arena=alloc_arena,
            open_peer=open_peer,
            close_peer=close_peer,
            free_arena=free_arena,
        )

    comms: list[Sm120PcieIpcAllReduce | None] = [None] * world_size
    errors: list[BaseException] = []

    def _worker(r: int):
        try:
            comms[r] = Sm120PcieIpcAllReduce(
                group=object(),
                device=torch.device("cpu"),
                max_bytes=max_bytes,
                _lib_override=_make_fake_lib(r),
                _dist_module=_SimDist(r),
                _allow_non_cuda_for_test=True,
            )
        except BaseException as exc:
            with lock:
                errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(r,)) for r in range(world_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
    assert not errors, errors
    return comms, events


@pytest.mark.parametrize("world_size,expected_peers", [(4, 3), (8, 4)])
def test_pcie_ipc_ar_collective_init_and_dispatch(world_size: int, expected_peers: int):
    comms, events = _run_simulated_collective_init(world_size)
    for r, comm in enumerate(comms):
        assert comm is not None and comm.disabled is False
        assert len(events[r]["alloc"]) == 1
        assert len(events[r]["open"]) == expected_peers
        opened_peer_devs = {peer_dev for _, peer_dev, _ in events[r]["open"]}
        island_base = (r // 4) * 4
        expected_set = {island_base + j for j in range(4) if (island_base + j) != r}
        if world_size == 8:
            expected_set.add(r ^ 4)
        assert opened_peer_devs == expected_set
        assert comm._dev_gen_ptr == comm._local_arena_ptr + comm.layout.dev_gen_off
        if world_size == 8:
            assert comm._local_numa_buf == comm._local_arena_ptr + comm.layout.numa_data_off
            assert comm._cross_numa_buf != 0 and comm._cross_numa_flag != 0
        else:
            assert comm._local_numa_buf == 0 and comm._cross_numa_buf == 0

    # Verify deterministic should_use() gates + out-of-place all_reduce() dispatch on rank 0
    c0 = comms[0]
    assert c0 is not None
    x_ok = torch.zeros((16, 6144), dtype=torch.bfloat16)
    x_max = torch.zeros((256, 6144), dtype=torch.bfloat16)
    x_over = torch.zeros((257, 6144), dtype=torch.bfloat16)
    x_arb = torch.zeros((1, 1000), dtype=torch.bfloat16)
    x_odd = torch.zeros((1, 1002), dtype=torch.bfloat16)
    x_fp16 = torch.zeros((16, 6144), dtype=torch.float16)
    x_noncontig = torch.zeros((6144, 16), dtype=torch.bfloat16).t()

    assert c0.should_use(x_ok) is True
    assert c0.should_use(x_max) is True
    assert c0.should_use(x_arb) is True
    assert c0.should_use(x_over) is False
    assert c0.should_use(x_odd) is False
    assert c0.should_use(x_fp16) is False
    assert c0.should_use(x_noncontig) is False
    assert c0.should_use(torch.empty((0, 6144), dtype=torch.bfloat16)) is False

    out = c0.all_reduce(x_ok)
    assert out.shape == x_ok.shape and out.dtype == torch.bfloat16
    assert out.data_ptr() != x_ok.data_ptr()
    assert len(events[0]["launch"]) == 1
    call_args = events[0]["launch"][0]
    assert len(call_args) == 16
    assert call_args[0] == world_size
    assert call_args[1] == x_ok.data_ptr()
    assert call_args[2] == out.data_ptr()
    assert call_args[9] == c0.layout.slot_stride_bytes
    assert call_args[10] == 0
    assert call_args[11] == 0
    assert call_args[12] == c0._dev_gen_ptr
    assert call_args[13] == 128
    assert call_args[14] == 16 * 6144

    # Destroy must close every opened peer + free arena, and be idempotent
    for r, comm in enumerate(comms):
        assert comm is not None
        comm.destroy()
        comm.destroy()
        assert comm.disabled is True
        assert len(events[r]["close"]) == expected_peers
        assert len(events[r]["free"]) == 1


def test_pcie_ipc_ar_asymmetric_p2p_failure_rolls_back_all_ranks():
    """If ANY single rank fails P2P/IPC open, ALL 8 ranks roll back and disable symmetrically."""
    comms, events = _run_simulated_collective_init(8, fail_open_on_rank=5)
    for r, comm in enumerate(comms):
        assert comm is not None and comm.disabled is True
        assert len(events[r]["free"]) == 1
        if r != 5:
            assert len(events[r]["close"]) == 4
        else:
            assert len(events[r]["close"]) == 0


def test_patched_cuda_communicator_ipc_ar_opt_in_and_dispatch(tmp_path: Path, monkeypatch):
    """Verify patched cuda_communicator.py respects VLLM_MOET_GLM54_PCIE_IPC_AR opt-in,
    logs SM120_PCIE_IPC first, routes eligible BF16 tensors, and falls through to PYNCCL."""
    vllm_root = tmp_path / "vllm"
    _build_verbatim_f7cfc345b9_fixture_tree(vllm_root)
    patcher.run_patcher(vllm_root, apply=True, groups=("ipc_ar",))

    src = (vllm_root / "distributed/device_communicators/cuda_communicator.py").read_text()
    calls: list[str] = []

    class _FakeIpcComm:
        def __init__(self, group, device):
            self.disabled = False
            self.destroyed = False

        def should_use(self, inp):
            return inp.dtype is torch.bfloat16 and inp.numel() <= 16 * 6144

        def all_reduce(self, inp):
            calls.append("sm120_ipc")
            return inp + 1

        def destroy(self):
            self.destroyed = True

    class _FakePyNccl:
        def all_reduce(self, inp):
            calls.append("pynccl")
            return inp + 2

    src_exec = src.replace(
        "from tools.glm54_sm120.pcie_ipc_ar_sm120 import (\n"
        "                    Sm120PcieIpcAllReduce,\n"
        "                )",
        "Sm120PcieIpcAllReduce = _FAKE_IPC_CLS",
    )
    ns: dict = {
        "_FAKE_IPC_CLS": _FakeIpcComm,
        "current_platform": SimpleNamespace(is_cuda=lambda: True),
        "logger": SimpleNamespace(warning_once=lambda *a, **k: None),
        "FlashInferPcieIpcAllReduce": None,
    }
    exec(src_exec, ns)
    CC = ns["CudaCommunicator"]

    # 1. Default opt-out (env unset) -> sm120_pcie_ipc_ar_comm stays None, routes to PYNCCL
    monkeypatch.delenv("VLLM_MOET_GLM54_PCIE_IPC_AR", raising=False)
    cc_off = CC("tp:0", 8, None, None, torch.device("cpu"))
    cc_off.pynccl_comm = _FakePyNccl()
    assert cc_off.sm120_pcie_ipc_ar_comm is None
    assert "SM120_PCIE_IPC" not in cc_off._log_all_reduce_backend_selection()
    cc_off.all_reduce(torch.zeros((4, 6144), dtype=torch.bfloat16))
    assert calls == ["pynccl"]

    # 2. Opt-in VLLM_MOET_GLM54_PCIE_IPC_AR=1 -> eligible BF16 uses SM120_PCIE_IPC, large falls through
    calls.clear()
    monkeypatch.setenv("VLLM_MOET_GLM54_PCIE_IPC_AR", "1")
    cc_on = CC("tp:0", 8, None, None, torch.device("cpu"))
    cc_on.pynccl_comm = _FakePyNccl()
    assert cc_on.sm120_pcie_ipc_ar_comm is not None
    assert cc_on._log_all_reduce_backend_selection()[0] == "SM120_PCIE_IPC"
    cc_on.all_reduce(torch.zeros((4, 6144), dtype=torch.bfloat16))
    cc_on.all_reduce(torch.zeros((32, 6144), dtype=torch.bfloat16))
    assert calls == ["sm120_ipc", "pynccl"]
    ipc_ref = cc_on.sm120_pcie_ipc_ar_comm
    cc_on.destroy()
    assert ipc_ref.destroyed is True and cc_on.sm120_pcie_ipc_ar_comm is None

    # 3. Non-TP group (e.g. "dp:0" or "pp:0") MUST NOT enable SM120_PCIE_IPC
    cc_dp = CC("dp:0", 8, None, None, torch.device("cpu"))
    assert cc_dp.sm120_pcie_ipc_ar_comm is None


def test_hring_fused_norm_gates_and_dispatch(monkeypatch):
    """Verify HRing fused AllReduce+ResidualAdd+RMSNorm gates, 23-arg ABI, and opt-out."""
    import threading
    from types import SimpleNamespace
    from tools.glm54_sm120.pcie_ipc_ar_sm120 import (
        BoundBoundaryIpcLib,
        Sm120PcieIpcAllReduce,
    )

    world_size = 8
    barrier = threading.Barrier(world_size)
    shared: list[object] = [None] * world_size
    norm_calls: list[tuple] = []

    class _SimDist:
        def __init__(self, r: int):
            self._r = r

        def get_world_size(self, group):
            return world_size

        def get_rank(self, group):
            return self._r

        def all_gather_object(self, out_list, obj, group=None):
            shared[self._r] = obj
            barrier.wait()
            snap = list(shared)
            barrier.wait()
            for i in range(world_size):
                out_list[i] = snap[i]

    def _make_lib(r: int) -> BoundBoundaryIpcLib:
        def alloc_arena(dev_id, total_bytes, out_ptr, out_handle):
            out_ptr._obj.value = 0x1000_0000 * (r + 1)
            for i in range(64):
                out_handle[i] = (r + i) & 0xFF
            return 0

        def open_peer(local_dev, peer_dev, handle_arr, out_ptr):
            out_ptr._obj.value = 0x2000_0000 * (peer_dev + 1) + 0x1000 * r
            return 0

        def launch_hring_norm(*args):
            if r == 0:
                norm_calls.append(args)
            return 0

        return BoundBoundaryIpcLib(
            path="<fake-hring-so>",
            cdll=None,
            launch_bf16=lambda *a: 0,
            alloc_arena=alloc_arena,
            open_peer=open_peer,
            close_peer=lambda *a: 0,
            free_arena=lambda *a: 0,
            launch_hring_bf16=lambda *a: 0,
            launch_hring_norm_bf16=launch_hring_norm,
        )

    def _init_all() -> list[Sm120PcieIpcAllReduce]:
        comms: list[Sm120PcieIpcAllReduce | None] = [None] * world_size

        def _w(r: int):
            comms[r] = Sm120PcieIpcAllReduce(
                group=object(),
                device=torch.device("cpu"),
                _lib_override=_make_lib(r),
                _dist_module=_SimDist(r),
                _allow_non_cuda_for_test=True,
            )

        ts = [threading.Thread(target=_w, args=(r,)) for r in range(world_size)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout=10.0)
        return [c for c in comms if c is not None]

    monkeypatch.setenv("VLLM_MOET_GLM54_PCIE_IPC_MODE", "hring")
    monkeypatch.delenv("VLLM_MOET_GLM54_HRING_FUSED_NORM", raising=False)
    comms = _init_all()
    c0 = comms[0]
    assert c0.disabled is False and c0._use_hring is True and c0._use_hring_fused_norm is True
    assert c0.hring_layout is not None and c0.hring_layout.nctas == 64

    x = torch.zeros((16, 6144), dtype=torch.bfloat16)
    res = torch.zeros((16, 6144), dtype=torch.bfloat16)
    norm_ok = SimpleNamespace(
        weight=torch.ones((6144,), dtype=torch.bfloat16),
        variance_epsilon=1e-5,
        has_weight=True,
        variance_size_override=None,
    )
    norm_bad_dim = SimpleNamespace(
        weight=torch.ones((4096,), dtype=torch.bfloat16),
        variance_epsilon=1e-5,
    )
    norm_no_w = SimpleNamespace(
        weight=torch.ones((6144,), dtype=torch.bfloat16),
        variance_epsilon=1e-5,
        has_weight=False,
    )

    assert c0.should_use_fused_norm(x, res, norm_ok) is True
    assert c0.should_use_fused_norm(x, None, norm_ok) is True
    assert c0.should_use_fused_norm(torch.zeros((16, 4096), dtype=torch.bfloat16), None, norm_bad_dim) is False
    assert c0.should_use_fused_norm(x, res, norm_no_w) is False
    assert c0.should_use_fused_norm(torch.zeros((257, 6144), dtype=torch.bfloat16), None, norm_ok) is False

    normed, res_out = c0.all_reduce_rms_norm(x, res, norm_ok)
    assert normed.shape == x.shape and res_out.shape == x.shape
    assert normed.data_ptr() != res_out.data_ptr() and res_out.data_ptr() != res.data_ptr()
    assert len(norm_calls) == 1 and len(norm_calls[0]) == 23
    assert norm_calls[0][0] == 8
    assert norm_calls[0][1] == x.data_ptr()
    assert norm_calls[0][2] == res.data_ptr()
    assert norm_calls[0][3] == norm_ok.weight.data_ptr()
    assert norm_calls[0][19] == 64
    assert norm_calls[0][21] == 16

    # residual=None passes residual_in=0
    c0.all_reduce_rms_norm(x, None, norm_ok)
    assert norm_calls[1][2] == 0

    for c in comms:
        c.destroy()

    # Opt-out via VLLM_MOET_GLM54_HRING_FUSED_NORM=0
    monkeypatch.setenv("VLLM_MOET_GLM54_HRING_FUSED_NORM", "0")
    comms_off = _init_all()
    assert comms_off[0]._use_hring is True
    assert comms_off[0]._use_hring_fused_norm is False
    assert comms_off[0].should_use_fused_norm(x, res, norm_ok) is False
    for c in comms_off:
        c.destroy()


def test_patch_m8_hring_fused_norm_check_apply_idempotent(tmp_path: Path):
    """Verify patch_m8_hring_fused_norm.py applies cleanly and is idempotent."""
    from tools.glm54_sm120 import patch_m8_hring_fused_norm as m8

    root = tmp_path / "vllm"
    p_ar = root / "models/common/ops/fused_allreduce_rms_norm.py"
    p_mod = root / "models/glm_loop/nvidia/model.py"
    p_ar.parent.mkdir(parents=True, exist_ok=True)
    p_mod.parent.mkdir(parents=True, exist_ok=True)
    p_ar.write_text(
        "def fused_allreduce_rms_norm(hidden_states, residual, norm):\n"
        + m8.PATCH_FUSED_AR_NORM.hunks[0].old
        + "        pass\n",
        encoding="utf-8",
    )
    p_mod.write_text(
        "class M:\n"
        "    def forward(self):\n"
        "        for slot in range(1):\n"
        + m8.PATCH_GLM_LOOP_TAP_DEDUP.hunks[0].old
        + m8.PATCH_GLM_LOOP_TAP_DEDUP.hunks[1].old,
        encoding="utf-8",
    )
    assert m8.main(["--check", "--vllm-root", str(root)]) == 0
    assert m8.main(["--apply", "--vllm-root", str(root)]) == 0
    assert m8.MARKER in p_ar.read_text(encoding="utf-8")
    assert m8.MARKER in p_mod.read_text(encoding="utf-8")
    assert m8.main(["--check", "--vllm-root", str(root)]) == 0
    assert m8.main(["--apply", "--vllm-root", str(root)]) == 0


def test_patch_m9_reentrant_pp2_check_apply_idempotent(tmp_path: Path):
    """Verify patch_m9_reentrant_pp2.py applies cleanly across all 4 target files and is idempotent."""
    from tools.glm54_sm120 import patch_m9_reentrant_pp2 as m9

    root = tmp_path / "vllm"
    p_mod = root / "models/glm_loop/nvidia/model.py"
    p_run = root / "v1/worker/gpu/model_runner.py"
    p_cg = root / "v1/worker/gpu/cudagraph_utils.py"
    p_wrk = root / "v1/worker/gpu_worker.py"
    for p in (p_mod, p_run, p_cg, p_wrk):
        p.parent.mkdir(parents=True, exist_ok=True)

    p_mod.write_text(
        m9.PATCH_GLM_LOOP_MODEL.hunks[0].old
        + m9.PATCH_GLM_LOOP_MODEL.hunks[1].old
        + "    def __init__(self):\n"
        + m9.PATCH_GLM_LOOP_MODEL.hunks[2].old
        + m9.PATCH_GLM_LOOP_MODEL.hunks[3].old
        + "    def _bind_next_norms(self):\n"
        + m9.PATCH_GLM_LOOP_MODEL.hunks[4].old
        + "    def _enter_region(self, slot):\n"
        + m9.PATCH_GLM_LOOP_MODEL.hunks[5].old
        + "class GlmLoopForCausalLM:\n"
        + "    def set_aux_hidden_state_layers(self, layers):\n"
        + m9.PATCH_GLM_LOOP_MODEL.hunks[6].old,
        encoding="utf-8",
    )
    p_run.write_text(
        "class GPUModelRunner:\n"
        + "    def __init__(self):\n"
        + m9.PATCH_MODEL_RUNNER.hunks[0].old
        + "    def load_model(self):\n"
        + m9.PATCH_MODEL_RUNNER.hunks[1].old
        + "    def init_cg(self):\n"
        + m9.PATCH_MODEL_RUNNER.hunks[2].old
        + "    def _dummy_run(self):\n"
        + m9.PATCH_MODEL_RUNNER.hunks[3].old
        + "    def execute_model(self):\n"
        + m9.PATCH_MODEL_RUNNER.hunks[4].old
        + "            return None\n",
        encoding="utf-8",
    )
    p_cg.write_text(
        "class CudaGraphManager:\n"
        + "    def release_graphs(self):\n"
        + m9.PATCH_CUDAGRAPH_UTILS.hunks[0].old
        + m9.PATCH_CUDAGRAPH_UTILS.hunks[1].old
        + "class ModelCudaGraphManager(CudaGraphManager):\n"
        + "    def __init__(self):\n"
        + m9.PATCH_CUDAGRAPH_UTILS.hunks[2].old
        + "        pass\n",
        encoding="utf-8",
    )
    p_wrk.write_text(
        "class GPUWorker:\n"
        + "    def load_model(self):\n"
        + m9.PATCH_GPU_WORKER.hunks[0].old
        + "    def execute_model(self):\n"
        + m9.PATCH_GPU_WORKER.hunks[1].old
        + "            pass\n",
        encoding="utf-8",
    )

    assert m9.main(["--check", "--vllm-root", str(root)]) == 0
    assert m9.main(["--apply", "--vllm-root", str(root)]) == 0
    for p in (p_mod, p_run, p_cg, p_wrk):
        assert m9.MARKER in p.read_text(encoding="utf-8")
    assert m9.main(["--check", "--vllm-root", str(root)]) == 0
    assert m9.main(["--apply", "--vllm-root", str(root)]) == 0


def test_reentrant_pp2_runtime_two_rank_bit_exact():
    """Run Stage 0 and Stage 1 concurrently via ReentrantPP2Runner over a 2-rank
    queue transport on a 106-slot looped PyTorch model (78 physical layers, 2 damp
    gates, 5 DFlash2 aux taps [82, 88, 94, 100, 106]) and verify bit-exact parity
    against single-stage sequential 106-slot execution (padded & unpadded + MRoPE)."""
    import contextlib
    import queue
    import sys
    import threading
    import types

    from tools.glm54_sm120.reentrant_pp2 import (
        GLM54_DFLASH2_TAPS,
        GLM54_EFFECTIVE_LAYERS,
        GLM54_LOOP_LAYERS,
        GLM54_PHYSICAL_LAYERS,
        GLM54_PRELUDE_LAYERS,
        effective_to_physical,
        plan_reentrant_pp2,
    )
    from tools.glm54_sm120.reentrant_pp2_runtime import ReentrantPP2Runner

    torch.manual_seed(2026)
    H = 64
    T = 5
    N_PAD = 8
    plan = plan_reentrant_pp2(cut=42)

    phys_w = [torch.randn(H, H, dtype=torch.bfloat16) * 0.03 for _ in range(GLM54_PHYSICAL_LAYERS)]
    phys_b = [torch.randn(H, dtype=torch.bfloat16) * 0.01 for _ in range(GLM54_PHYSICAL_LAYERS)]
    gate_w = [torch.randn(1, H, dtype=torch.bfloat16) * 0.05 for _ in range(2)]
    gate_b = [torch.randn(1, dtype=torch.bfloat16) * 0.1 for _ in range(2)]
    final_w = torch.randn(H, dtype=torch.bfloat16) * 0.1 + 1.0
    embed_w = torch.randn(32, H, dtype=torch.bfloat16) * 0.2

    def _run_layer(slot: int, h: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        p = effective_to_physical(slot)
        pos_scale = (positions[0].to(torch.bfloat16).unsqueeze(-1) * 1e-3 + 1.0)
        return h + ((h * pos_scale) @ phys_w[p] + phys_b[p])

    def _run_gate(cycle: int, x: torch.Tensor) -> torch.Tensor:
        xn = torch.nn.functional.rms_norm(x, (x.size(-1),))
        return torch.sigmoid(torch.nn.functional.linear(xn, gate_w[cycle], gate_b[cycle]))

    input_ids_full = torch.randint(0, 32, (N_PAD,), dtype=torch.int64)
    pos_s0 = torch.arange(N_PAD, dtype=torch.int64).repeat(3, 1)
    pos_s1 = torch.zeros_like(pos_s0)

    h_seq = embed_w[input_ids_full[:T]]
    aux_seq: dict[int, torch.Tensor] = {}
    c_in = None
    beta = None
    c1_start = GLM54_PRELUDE_LAYERS + GLM54_LOOP_LAYERS
    coda_start = c1_start + GLM54_LOOP_LAYERS
    for slot in range(GLM54_EFFECTIVE_LAYERS):
        if slot == GLM54_PRELUDE_LAYERS:
            c_in = h_seq
            beta = _run_gate(0, h_seq)
            h_seq = h_seq.clone()
        elif slot == c1_start:
            assert c_in is not None and beta is not None
            h_seq = c_in + beta * (h_seq - c_in)
            c_in = h_seq
            beta = _run_gate(1, h_seq)
            h_seq = h_seq.clone()
        elif slot == coda_start:
            assert c_in is not None and beta is not None
            h_seq = c_in + beta * (h_seq - c_in)
        if slot in GLM54_DFLASH2_TAPS:
            aux_seq[slot] = h_seq.clone()
        h_seq = _run_layer(slot, h_seq, pos_s0[:, :T])
    aux_seq[GLM54_EFFECTIVE_LAYERS] = h_seq.clone()
    out_seq = torch.nn.functional.rms_norm(h_seq, (H,), final_w, eps=1e-5)

    q_0to1: queue.Queue = queue.Queue()
    q_1to0: queue.Queue = queue.Queue()

    class _MockTransport:
        def __init__(self, rank: int):
            self.rank = rank

        def hop1_send(self, h, c0, b0, positions=None):
            q_0to1.put((h.clone(), c0.clone(), b0.clone(), None if positions is None else positions.clone()))

        def hop1_recv(self, h_buf, c0_buf, b0_buf, positions_buf=None):
            h, c0, b0, pos = q_0to1.get(timeout=5.0)
            h_buf.copy_(h)
            c0_buf.copy_(c0)
            b0_buf.copy_(b0)
            if positions_buf is not None:
                assert pos is not None
                positions_buf.copy_(pos)

        def hop2_send(self, h):
            q_1to0.put(h.clone())

        def hop2_recv(self, h_buf):
            h_buf.copy_(q_1to0.get(timeout=5.0))

        def hop3_send(self, h):
            q_0to1.put(h.clone())

        def hop3_recv(self, h_buf):
            h_buf.copy_(q_0to1.get(timeout=5.0))

    class _MockDecoder:
        def __init__(self, pp_rank: int):
            self._reentrant_pp2 = True
            self._pp2_cut = 42
            self.pp_first = pp_rank == 0
            self.pp_last = pp_rank == 1
            self.config = types.SimpleNamespace(hidden_size=H)
            self._pp2_phase_a_slots = plan.phases[0].slots if self.pp_first else plan.phases[1].slots
            self._pp2_phase_b_slots = plan.phases[2].slots if self.pp_first else plan.phases[3].slots
            self.resets = 0

        def reset_step_cache(self):
            self.resets += 1

        def forward_phase_a(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
            if self.pp_first:
                h = embed_w[input_ids]
                c0 = None
                b0 = None
                for slot in self._pp2_phase_a_slots:
                    if slot == GLM54_PRELUDE_LAYERS:
                        c0 = h
                        b0 = _run_gate(0, h)
                        h = h.clone()
                    h = _run_layer(slot, h, positions)
                return h, c0, b0
            h = intermediate_tensors["hidden_states"].clone()
            c0 = intermediate_tensors["cycle0_input"]
            b0 = intermediate_tensors["beta0"]
            for slot in self._pp2_phase_a_slots:
                h = _run_layer(slot, h, positions)
            h = c0 + b0 * (h - c0)
            b1 = _run_gate(1, h)
            return h, b1

        def forward_phase_b(self, positions, intermediate_tensors):
            h = intermediate_tensors["hidden_states"].clone()
            if self.pp_first:
                for slot in self._pp2_phase_b_slots:
                    h = _run_layer(slot, h, positions)
                return h
            c1 = intermediate_tensors["cycle1_input"]
            b1 = intermediate_tensors["beta1"]
            aux = []
            for slot in self._pp2_phase_b_slots:
                if slot == coda_start:
                    h = c1 + b1 * (h - c1)
                if slot in GLM54_DFLASH2_TAPS:
                    aux.append(h.clone())
                h = _run_layer(slot, h, positions)
            aux.append(h.clone())
            out = torch.nn.functional.rms_norm(h, (H,), final_w, eps=1e-5)
            return out, aux

    dummy_cg_mod = types.ModuleType("vllm.config.compilation")
    dummy_cg_mod.CUDAGraphMode = types.SimpleNamespace(NONE=0, PIECEWISE=1, FULL=2)  # type: ignore[attr-defined]
    dummy_fc_mod = types.ModuleType("vllm.forward_context")
    dummy_fc_mod.BatchDescriptor = lambda **kw: kw  # type: ignore[attr-defined]
    dummy_fc_mod.set_forward_context = lambda *a, **kw: contextlib.nullcontext()  # type: ignore[attr-defined]
    saved_mods = {
        k: sys.modules.get(k)
        for k in ("vllm", "vllm.config", "vllm.config.compilation", "vllm.forward_context")
    }
    try:
        for pkg in ("vllm", "vllm.config"):
            if pkg not in sys.modules:
                sys.modules[pkg] = types.ModuleType(pkg)
        sys.modules["vllm.config.compilation"] = dummy_cg_mod
        sys.modules["vllm.forward_context"] = dummy_fc_mod

        dec0, dec1 = _MockDecoder(0), _MockDecoder(1)
        r0 = ReentrantPP2Runner(
            decoder=dec0,
            vllm_config=None,
            max_num_tokens=16,
            dtype=torch.bfloat16,
            device="cpu",
            relay_positions=True,
            mrope_num_dims=3,
            pp_group=types.SimpleNamespace(rank_in_group=0, world_size=2),
            transport=_MockTransport(0),
        )
        r1 = ReentrantPP2Runner(
            decoder=dec1,
            vllm_config=None,
            max_num_tokens=16,
            dtype=torch.bfloat16,
            device="cpu",
            relay_positions=True,
            mrope_num_dims=3,
            pp_group=types.SimpleNamespace(rank_in_group=1, world_size=2),
            transport=_MockTransport(1),
        )
        batch_desc = types.SimpleNamespace(cg_mode=0, num_active_loras=0)
        input_batch = types.SimpleNamespace(
            num_tokens=T, num_tokens_after_padding=N_PAD, is_padding=None
        )
        kv_conn = types.SimpleNamespace(pre_forward=lambda *a, **kw: None)
        results: dict[int, object] = {}
        errors: list[BaseException] = []

        def _run_stage(rank: int, runner: ReentrantPP2Runner, pos: torch.Tensor):
            try:
                results[rank] = runner.execute(
                    cg_mgr=None,
                    batch_desc=batch_desc,
                    model_inputs={
                        "input_ids": input_ids_full if rank == 0 else None,
                        "positions": pos,
                        "inputs_embeds": None,
                    },
                    input_batch=input_batch,
                    scheduler_output=None,
                    attn_metadata=None,
                    slot_mappings_by_layer=None,
                    dp_sync_state=None,
                    ubatch_slices=None,
                    skip_compiled=False,
                    kv_connector=kv_conn,
                    generic_kvp=None,
                    batch_req_state=None,
                    req_states=None,
                    dummy_run=False,
                )
            except BaseException as exc:
                errors.append(exc)

        t0 = threading.Thread(target=_run_stage, args=(0, r0, pos_s0))
        t1 = threading.Thread(target=_run_stage, args=(1, r1, pos_s1))
        t0.start()
        t1.start()
        t0.join(timeout=10.0)
        t1.join(timeout=10.0)
        assert not errors, errors
        assert results[0] is None
        out_pp2, aux_pp2 = results[1]  # type: ignore[misc]
        assert torch.equal(pos_s1[:, :T], pos_s0[:, :T]), "MRoPE positions relay mismatch"
        assert torch.equal(out_pp2[:T], out_seq), (
            f"Final hidden mismatch: max diff {(out_pp2[:T] - out_seq).abs().max().item()}"
        )
        assert len(aux_pp2) == len(GLM54_DFLASH2_TAPS)
        for i, tap in enumerate(GLM54_DFLASH2_TAPS):
            assert torch.equal(aux_pp2[i][:T], aux_seq[tap]), f"Aux tap {tap} mismatch"
        assert dec0.resets == 1 and dec1.resets == 1
    finally:
        for k, v in saved_mods.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


