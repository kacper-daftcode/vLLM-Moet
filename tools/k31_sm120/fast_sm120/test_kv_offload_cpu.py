#!/usr/bin/env python3
"""Comprehensive CPU-only verification suite for:
  - Part 1: patch_dspark_kv_compact.py (DSpark block_size=4096 packing, planning,
            KVCacheManager & HybridKVCacheCoordinator fine-grained prefix caching)
  - Part 2 Phase 0: patch_kv_offload_phase0.py (state.py LCM fix, multi-full-attn
            partial-tail lookup/load, worker.py compact BLHNC slicing, FileSystemTierManager LRU)
  - Part 2 Phase 1: k31_compact_kv_offload.py (K31CompactTieringSpec via OffloadingSpecFactory,
            8-group 8-rank BLHNC bit-exact GPU->RAM->FS->evict->RAM->GPU round-trip,
            1x DSpark dedup + 8-rank restore, NUMA-1 mbind verification, LRU disk quota,
            and versioned namespace hash auto-invalidation).

Runs 100% on CPU (ZERO CUDA initialization, ZERO GPU VRAM, scratch in /tmp cleaned up).
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

STAGE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(STAGE_DIR))


def _section(title: str) -> None:
    print(f"\n{'=' * 78}\n[TEST] {title}\n{'=' * 78}", flush=True)


# ---------------------------------------------------------------------------
# 1. Apply patches cleanly & verify idempotency inside ephemeral container
# ---------------------------------------------------------------------------
def test_1_apply_patches_idempotent() -> None:
    _section("1. Patch Application & Idempotency (Part 1 + Phase 0)")
    for script in ("patch_dspark_kv_compact.py", "patch_kv_offload_phase0.py"):
        path = STAGE_DIR / script
        for run_idx in (1, 2):
            res = subprocess.run(
                [sys.executable, str(path)],
                capture_output=True,
                text=True,
                check=True,
            )
            print(f"  {script} (pass {run_idx}): {res.stdout.strip()}")
            if run_idx == 2:
                assert "[skip]" in res.stdout, f"{script} not idempotent on pass 2!"
    print("  PASS: both patchers applied cleanly and are 100% idempotent.")


# ---------------------------------------------------------------------------
# Helper: build exact Kimi-K3.1-Pro + DSpark 122-layer KV cache configs
# ---------------------------------------------------------------------------
def _make_k31_vllm_config(
    *,
    max_model_len: int = 524288,
    tp_size: int = 8,
    dcp_size: int = 8,
    draft_dcp_size: int = 1,
    retention_interval: int = 0,
    extra_config: dict | None = None,
    indexer_kv_dtype: str = "mxfp4",
    mamba_cache_dtype: str = "auto",
    mamba_ssm_cache_dtype: str = "auto",
    model_name: str = "moonshotai/Kimi-K3.1-Pro",
    rank: int = 0,
):
    from vllm.v1.kv_cache_layout import KVCacheLayout

    class _CacheCfg:
        block_size = 1024
        mamba_block_size = 1024
        cache_dtype = "fp8_ds_mla"
        enable_prefix_caching = True
        prefix_match_unit = None
        prefix_cache_retention_interval = retention_interval
        kv_cache_layout = "BLHNC"
        enable_extensible_kv_cache = True

        def __init__(self):
            self.mamba_cache_dtype = mamba_cache_dtype
            self.mamba_ssm_cache_dtype = mamba_ssm_cache_dtype

        def get_resolved_kv_cache_layout(self):
            return KVCacheLayout.BLHNC

    class _ParallelCfg:
        def __init__(self):
            self.rank = rank
            self.world_size = tp_size
            self.local_world_size = tp_size
            self.tensor_parallel_size = tp_size
            self.pipeline_parallel_size = 1
            self.prefill_context_parallel_size = 1
            self.decode_context_parallel_size = dcp_size
            self.data_parallel_index = 0
            self.data_parallel_size = 1
            self.data_parallel_rank_local = 0
            self.distributed_executor_backend = "mp"
            self.nnodes_within_dp = 1
            self.cp_kv_cache_interleave_size = 1

    class _ModelCfg:
        use_mla = True
        dtype = torch.bfloat16

        def __init__(self):
            self.model = model_name
            self.max_model_len = max_model_len

        def get_total_num_kv_heads(self):
            return 1

    spec_cfg = SimpleNamespace(
        method="dspark",
        num_speculative_tokens=2,
        draft_decode_context_parallel_size=draft_dcp_size,
        draft_model_config=SimpleNamespace(model="/draft"),
    )
    kv_transfer_cfg = (
        SimpleNamespace(
            engine_id="test-k31-engine",
            kv_connector="OffloadingConnector",
            kv_role="kv_both",
            kv_connector_extra_config=extra_config or {},
        )
        if extra_config is not None
        else None
    )
    return SimpleNamespace(
        cache_config=_CacheCfg(),
        parallel_config=_ParallelCfg(),
        model_config=_ModelCfg(),
        scheduler_config=SimpleNamespace(
            max_num_seqs=1,
            max_num_batched_tokens=2048,
        ),
        attention_config=SimpleNamespace(
            hisparse_config=None,
            indexer_kv_dtype=indexer_kv_dtype,
        ),
        speculative_config=spec_cfg,
        kv_transfer_config=kv_transfer_cfg,
        kv_events_config=None,
        num_hash_lookahead_tokens=0,
        max_in_flight_tokens=0,
    )


def _make_k31_layer_configs(
    *,
    draft_row_bytes: int = 400,
    draft_dcp_sharded: bool = False,
):
    from vllm.models.kimi_k3.common.dsa_cache import SelfAddressedMLASpec
    from vllm.v1.attention.backend import MultipleOf
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
        MambaManager,
    )
    from vllm.v1.kv_cache_interface import (
        KVCacheLayerConfig,
        MambaSpec,
        ManagerConfig,
        MLAAttentionSpec,
    )

    configs: dict[str, KVCacheLayerConfig] = {}
    full_mgr = ManagerConfig(FullAttentionManager, FullAttentionManager.Params())
    mamba_mgr = ManagerConfig(
        MambaManager,
        MambaManager.Params(
            enable_prefix_caching=True,
            num_speculative_blocks=0,
            num_prefill_checkpoint_blocks=1,
            prefill_checkpoint_alignment=16,
        ),
    )

    # 69 KDA Mamba layers: conv (5, 4608) bf16 = 46,080 B + ssm (12, 128, 128) fp32 = 786,432 B
    # Total = 832,512 B/layer
    kda_spec = MambaSpec(
        shapes=((5, 4608), (12, 128, 128)),
        dtypes=(torch.bfloat16, torch.float32),
        block_size=1024,
        dcp_sharded=False,
    )
    assert kda_spec.page_size_bytes == 832_512
    for i in range(69):
        configs[f"model.layers.kda_{i}"] = KVCacheLayerConfig(
            spec=kda_spec, manager_config=mamba_mgr, is_draft=False
        )

    # 24 Target DSA MLA layers: 400 B/tok uint8, block_size=1024, dcp_sharded=True, align=MultipleOf(64)
    dsa_mla_spec = MLAAttentionSpec(
        block_size=1024,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.uint8,
        state_content_bytes=400,
        dcp_sharded=True,
        max_tp_shards=1,
        block_stride_alignment=MultipleOf(64),
    )
    assert dsa_mla_spec.page_size_bytes == 409_600

    # 24 Target DSA MXFP4 Indexer layers: 68 B/tok uint8, block_size=1024, dcp_sharded=True, align=MultipleOf(64)
    dsa_idx_spec = SelfAddressedMLASpec(
        block_size=1024,
        num_kv_heads=1,
        head_size=68,
        dtype=torch.uint8,
        dcp_sharded=True,
        max_tp_shards=1,
        block_stride_alignment=MultipleOf(64),
    )
    assert dsa_idx_spec.page_size_bytes == 69_632

    for i in range(24):
        configs[f"model.layers.dsa_mla_{i}"] = KVCacheLayerConfig(
            spec=dsa_mla_spec, manager_config=full_mgr, is_draft=False
        )
        configs[f"model.layers.dsa_idx_{i}"] = KVCacheLayerConfig(
            spec=dsa_idx_spec, manager_config=full_mgr, is_draft=False
        )

    # 5 DSpark Draft MLA layers: 400 B/tok (Trellis-4) or 576 B/tok (FP8), block_size=1024
    draft_spec = SelfAddressedMLASpec(
        block_size=1024,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.uint8,
        state_content_bytes=draft_row_bytes,
        dcp_sharded=draft_dcp_sharded,
        max_tp_shards=1,
    )
    draft_names: set[str] = set()
    for i in range(5):
        ln = f"draft.layers.{i}.self_attn"
        draft_names.add(ln)
        configs[ln] = KVCacheLayerConfig(
            spec=draft_spec, manager_config=full_mgr, is_draft=True
        )

    return configs, draft_names


def _plan_k31_kv_cache_config(
    vllm_config,
    *,
    num_blocks: int = 762,
    draft_kv_block_size_env: str = "0",
    draft_row_bytes: int = 400,
):
    from vllm.v1.core.kv_cache_planning import (
        _get_kv_cache_bytes_per_block,
        _get_packed_kv_cache_groups,
        get_kv_cache_config_from_groups,
    )
    from vllm.v1.core.kv_cache_utils import (
        resolve_cache_hit_alignment_tokens,
        resolve_kv_cache_block_sizes,
    )
    from vllm.v1.worker.gpu.model_runner import (
        _maybe_compact_replicated_draft_kv_configs,
    )

    configs, draft_names = _make_k31_layer_configs(draft_row_bytes=draft_row_bytes)
    old_env = os.environ.get("VLLM_MOET_K31_DRAFT_KV_BLOCK_SIZE")
    try:
        os.environ["VLLM_MOET_K31_DRAFT_KV_BLOCK_SIZE"] = draft_kv_block_size_env
        _maybe_compact_replicated_draft_kv_configs(
            configs,
            draft_names,
            vllm_config.parallel_config.decode_context_parallel_size,
        )
    finally:
        if old_env is None:
            os.environ.pop("VLLM_MOET_K31_DRAFT_KV_BLOCK_SIZE", None)
        else:
            os.environ["VLLM_MOET_K31_DRAFT_KV_BLOCK_SIZE"] = old_env

    groups = _get_packed_kv_cache_groups(vllm_config, configs)
    assert groups is not None
    layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
    bytes_per_block = _get_kv_cache_bytes_per_block(groups, layout)
    kv_cfg = get_kv_cache_config_from_groups(vllm_config, groups, num_blocks=num_blocks)
    sched_bs, hash_bs = resolve_kv_cache_block_sizes(kv_cfg, vllm_config)
    hit_align = resolve_cache_hit_alignment_tokens(kv_cfg, vllm_config, sched_bs, hash_bs)
    kv_cfg.cache_hit_alignment_tokens = hit_align
    return kv_cfg, bytes_per_block, sched_bs, hash_bs, hit_align


# ---------------------------------------------------------------------------
# 2. Part 1: DSpark KV Compaction planning + KVCacheManager prefix-cache test
# ---------------------------------------------------------------------------
def test_2_dspark_kv_compaction() -> None:
    _section("2. Part 1: DSpark KV Compaction (Planning + KVCacheManager + Prefix Cache)")
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import BlockHash, get_request_block_hasher, init_none_hash
    from vllm.v1.request import Request

    vcfg = _make_k31_vllm_config()

    # 2a. Baseline (env=0): must match live k31-hybrid-r8 numbers to the exact byte!
    kv_base, bpb_base, sched_base, hash_base, align_base = _plan_k31_kv_cache_config(
        vcfg, num_blocks=762, draft_kv_block_size_env="0"
    )
    assert len(kv_base.kv_cache_groups) == 8
    assert bpb_base == 11_750_400, f"Expected 11750400, got {bpb_base}"
    assert (sched_base, hash_base, align_base) == (8192, 1024, 1024)
    base_blks_524k = [
        g.max_allocated_blocks_per_request(vcfg) for g in kv_base.kv_cache_groups
    ]
    assert sum(base_blks_524k) == 594, f"Expected 594 blocks, got {base_blks_524k}"
    assert base_blks_524k[6] == 64 and base_blks_524k[7] == 512
    base_toks = int((762 / sum(base_blks_524k)) * 524288)
    assert base_toks == 672_571, f"Expected 672571 tokens, got {base_toks}"
    print(
        f"  Baseline verified: 8 groups, bpb={bpb_base:,} B, blocks/524K={sum(base_blks_524k)} "
        f"(KDA={sum(base_blks_524k[:6])}, DSA={base_blks_524k[6]}, DSpark={base_blks_524k[7]}), "
        f"762-blk capacity={base_toks:,} tok ({762/594:.2f}x)"
    )

    # 2b. Compacted (env=auto -> 4096):
    kv_cmp, bpb_cmp, sched_cmp, hash_cmp, align_cmp = _plan_k31_kv_cache_config(
        vcfg, num_blocks=762, draft_kv_block_size_env="auto"
    )
    assert len(kv_cmp.kv_cache_groups) == 8
    assert kv_cmp.kv_cache_groups[7].block_size == 4096
    assert kv_cmp.kv_cache_groups[7].page_size_bytes == 5 * 4096 * 400 == 8_192_000
    assert bpb_cmp == 11_750_400, f"Block stride widened! {bpb_cmp} != 11750400"
    assert (sched_cmp, hash_cmp, align_cmp) == (8192, 1024, 1024)
    cmp_blks_524k = [
        g.max_allocated_blocks_per_request(vcfg) for g in kv_cmp.kv_cache_groups
    ]
    assert cmp_blks_524k[6] == 64 and cmp_blks_524k[7] == 128
    assert sum(cmp_blks_524k) == 210, f"Expected 210 blocks, got {cmp_blks_524k}"
    freed_blocks = sum(base_blks_524k) - sum(cmp_blks_524k)
    freed_bytes = freed_blocks * bpb_cmp
    freed_gib = freed_bytes / (1 << 30)
    new_toks = int((762 / sum(cmp_blks_524k)) * 524288)
    moe_slot_bytes = 92 * 2_193_408  # 92 MoE layers * 2,193,408 B/record
    extra_moe_slots = freed_bytes // moe_slot_bytes
    print(
        f"  Compact (bs=4096) verified: bpb={bpb_cmp:,} B (UNCHANGED!), "
        f"lcm={sched_cmp}, gcd={hash_cmp}, hit_align={align_cmp}"
    )
    print(
        f"  Blocks/524K: {sum(base_blks_524k)} -> {sum(cmp_blks_524k)} "
        f"(-{freed_blocks} blocks = {freed_gib:.4f} GiB/GPU freed, "
        f"{freed_gib * 8:.2f} GiB across 8 GPUs!)"
    )
    print(
        f"  Capacity at 762 blocks: {base_toks:,} -> {new_toks:,} tok "
        f"({762/594:.2f}x -> {762/210:.2f}x = {new_toks/base_toks:.2f}x boost) "
        f"OR +{extra_moe_slots} uniform MoE resident slots/layer!"
    )

    # 2c. Guard test with FP8 draft KV (576 B/tok): auto must pick 2048 so stride stays 11,750,400!
    kv_fp8, bpb_fp8, sched_fp8, hash_fp8, _ = _plan_k31_kv_cache_config(
        vcfg, num_blocks=762, draft_kv_block_size_env="auto", draft_row_bytes=576
    )
    assert kv_fp8.kv_cache_groups[7].block_size == 2048
    assert bpb_fp8 == 11_750_400
    assert (sched_fp8, hash_fp8) == (8192, 1024)
    print("  FP8 draft fallback verified: auto safely selected block_size=2048 (no stride blowup).")

    # 2d. Real KVCacheManager + HybridKVCacheCoordinator fine-grained prefix hit test (13,312 tok)!
    mgr = KVCacheManager(
        kv_cache_config=kv_cmp,
        max_model_len=524288,
        enable_caching=True,
        dcp_world_size=8,
        scheduler_block_size=sched_cmp,
        hash_block_size=hash_cmp,
    )

    def _fake_hash_fn(x) -> bytes:
        return hashlib.sha256(repr(x).encode()).digest()

    init_none_hash(_fake_hash_fn)
    hasher = get_request_block_hasher(hash_cmp, _fake_hash_fn)

    def _make_req(req_id: str, prompt_tokens: list[int]):
        from vllm.sampling_params import SamplingParams

        r = Request(
            request_id=req_id,
            prompt_token_ids=prompt_tokens,
            sampling_params=SamplingParams(max_tokens=16),
            pooling_params=None,
            block_hasher=hasher,
        )
        return r

    # Prompt of 13,313 tokens -> reusable boundary = 13,312 = 8192 + 4096 + 1024
    # (partial tail in BOTH Group 6 [8192] AND Group 7 [4096]!)
    shared_prefix = list(range(100, 100 + 13313))
    r1 = _make_req("req-1", shared_prefix)
    blocks1, hit1, *_ = mgr.get_computed_blocks(r1)
    assert hit1 == 0
    alloc1 = mgr.allocate_slots(r1, num_new_tokens=13313, num_new_computed_tokens=0, new_computed_blocks=blocks1)
    assert alloc1 is not None
    # Simulate completing prefill & caching blocks, then advance scheduler step
    mgr.free(r1)
    mgr.new_step_starts()

    # Turn 2 shares first 13,312 tokens + different suffix
    r2 = _make_req("req-2", shared_prefix[:13312] + [999999, 999998])
    blocks2, hit2, *_ = mgr.get_computed_blocks(r2)
    assert hit2 == 13312, f"Expected fine-grained 13312-token prefix hit, got {hit2}!"
    alloc2 = mgr.allocate_slots(r2, num_new_tokens=2, num_new_computed_tokens=hit2, new_computed_blocks=blocks2)
    assert alloc2 is not None
    cow_copies, _ = mgr.take_kv_cache_block_copies()
    assert len(cow_copies) > 0, "Expected CoW block copies for partial-tail hit!"
    mgr.free(r2)
    print(
        f"  KVCacheManager + HybridKVCacheCoordinator fine-grained hit verified: "
        f"hit={hit2} tokens (8192+4096+1024), CoW copies={len(cow_copies)}. PASS!"
    )


# ---------------------------------------------------------------------------
# 3. Phase 0: Offloading state.py + scheduler.py multi-full-attn partial tails
# ---------------------------------------------------------------------------
def test_3_phase0_multi_full_attn_partial_tail() -> None:
    _section("3. Phase 0: state.py LCM + scheduler.py Multi-Full-Attn Partial-Tail Hits")
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
        build_offloading_config,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        OffloadingConnectorScheduler,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.state import (
        SchedulerOffloadConfig,
    )
    from vllm.sampling_params import SamplingParams
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher
    from vllm.v1.kv_offload.base import (
        LookupResult,
        ReqContext,
        StoreTrigger,
        make_offload_key,
    )
    from vllm.v1.kv_offload.factory import OffloadingSpecFactory
    from vllm.v1.request import Request

    for draft_bs_mode, expected_g7_bs in (("0", 1024), ("auto", 4096)):
        with tempfile.TemporaryDirectory(prefix="k31_p0_test_") as tmp:
            shm_dir = os.path.join(tmp, "shm")
            fs_dir = os.path.join(tmp, "fs")
            os.makedirs(shm_dir)
            os.makedirs(fs_dir)

            extra = {
                "spec_name": "K31CompactTieringSpec",
                "spec_module_path": "k31_compact_kv_offload",
                "cpu_bytes_to_use": 4 * (1 << 30),  # 4 GiB for fast test
                "numa_node": 1,
                "shm_dir": shm_dir,
                "fs_root_dir": fs_dir,
                "fs_max_bytes": 4 * (1 << 30),
                "fs_n_read_threads": 2,
                "fs_n_write_threads": 2,
                "fs_use_o_direct": False,
            }
            vcfg = _make_k31_vllm_config(extra_config=extra)
            kv_cfg, _, sched_bs, hash_bs, hit_align = _plan_k31_kv_cache_config(
                vcfg, num_blocks=256, draft_kv_block_size_env=draft_bs_mode
            )
            assert kv_cfg.kv_cache_groups[7].block_size == expected_g7_bs

            off_cfg = build_offloading_config(vcfg, kv_cfg)
            assert len(off_cfg.groups) == 8
            assert off_cfg.groups[6].tokens_per_block == 8192
            assert off_cfg.groups[7].tokens_per_block == expected_g7_bs
            assert off_cfg.groups[7].replicated_across_tp is True
            assert all(not g.replicated_across_tp for g in off_cfg.groups[:7])

            spec = OffloadingSpecFactory.create_spec(off_cfg)
            sched_cfg = SchedulerOffloadConfig.from_spec(spec, vcfg, kv_cfg)
            assert sched_cfg.alignment_tokens == 8192, (
                f"Expected alignment_tokens=8192, got {sched_cfg.alignment_tokens}"
            )
            assert sched_cfg.supports_partial_tail is True, (
                "supports_partial_tail must be True for mixed full-attn groups!"
            )

            # Instantiate real OffloadingConnectorScheduler and verify partial-tail lookup!
            sched = OffloadingConnectorScheduler(spec, vcfg, kv_cfg)
            try:
                def _hfn(x) -> bytes:
                    return hashlib.sha256(repr(x).encode()).digest()

                hasher = get_request_block_hasher(hash_bs, _hfn)
                tokens = list(range(500, 500 + 13313))
                req = Request(
                    request_id=f"p0-req-{expected_g7_bs}",
                    prompt_token_ids=tokens,
                    sampling_params=SamplingParams(max_tokens=8),
                    pooling_params=None,
                    block_hasher=hasher,
                )
                # Populate manager directly with exact keys that Turn 1 would store:
                #  - Group 6 (8192): complete chunk 0 (8192) + partial tail (13312)
                #  - Group 7 (1024 or 4096): all complete chunks up to 13312 + partial tail (13312)
                #  - Groups 0..5 (Mamba 1024): boundary CoW state at 13312 ONLY (retention_interval=0!)
                mgr = sched.manager
                rctx = ReqContext(req_id="producer")
                keys_to_seed = []
                # Group 6 complete chunk 0 -> hash idx 7 (8*1024=8192)
                keys_to_seed.append(make_offload_key(req.block_hashes[7], 6))
                # Group 6 partial tail at 13312 -> hash idx 12 (13*1024=13312)
                keys_to_seed.append(make_offload_key(req.block_hashes[12], 6))
                # Group 7 complete chunks before 13312 + tail at 13312
                g7_stride = expected_g7_bs // 1024
                num_g7_full = 13312 // expected_g7_bs
                for ci in range(num_g7_full):
                    h_idx = (ci + 1) * g7_stride - 1
                    keys_to_seed.append(make_offload_key(req.block_hashes[h_idx], 7))
                if 13312 % expected_g7_bs != 0:
                    keys_to_seed.append(make_offload_key(req.block_hashes[12], 7))
                # Mamba groups 0..5 boundary at 13312 ONLY (NOT at 8192!)
                for gid in range(6):
                    keys_to_seed.append(make_offload_key(req.block_hashes[12], gid))

                with mgr.lock:
                    prep = mgr.prepare_store(
                        keys_to_seed, rctx, trigger=StoreTrigger.ON_COMPUTE
                    )
                    assert prep is not None and len(prep.keys_to_store) == len(keys_to_seed)
                    mgr.complete_store(
                        prep.keys_to_store, rctx, trigger=StoreTrigger.ON_COMPUTE, success=True
                    )
                mgr.flush_and_drain_fs()

                # Evict everything from primary RAM so lookup MUST promote from NVMe FS!
                with mgr.lock:
                    evicted_n = mgr.evict_all_primary_ram()
                assert evicted_n == len(keys_to_seed)

                # Turn 2 lookup via real OffloadingConnectorScheduler
                sched.on_new_request(req)
                # Step 1: cold RAM -> triggers NVMe promotion of Group 6 chunk 0 & Group 7 chunks -> returns None (deferred)
                matched1, _ = sched.get_num_new_matched_tokens(req, num_computed_tokens=0)
                assert matched1 is None, f"Expected deferred lookup while promoting from FS, got {matched1}"
                sched._release_step()
                with mgr.lock:
                    mgr.flush_and_drain_fs()

                # Step 2: complete chunks in RAM; partial-tail lookup initiates promotion of tail keys -> deferred
                matched2, _ = sched.get_num_new_matched_tokens(req, num_computed_tokens=0)
                if matched2 is None:
                    sched._release_step()
                    with mgr.lock:
                        mgr.flush_and_drain_fs()
                    matched2, _ = sched.get_num_new_matched_tokens(req, num_computed_tokens=0)

                assert matched2 == 13312, (
                    f"[draft_bs={expected_g7_bs}] Expected 13,312-token partial-tail hit, got {matched2}!"
                )

                # Verify update_state_after_alloc succeeds without KeyError/AssertionError!
                kv_mgr = KVCacheManager(
                    kv_cache_config=kv_cfg,
                    max_model_len=524288,
                    enable_caching=True,
                    dcp_world_size=8,
                    scheduler_block_size=sched_bs,
                    hash_block_size=hash_bs,
                )
                empty_blocks = kv_mgr.empty_kv_cache_blocks
                alloc_blocks = kv_mgr.allocate_slots(
                    req,
                    num_new_tokens=1,
                    num_new_computed_tokens=0,
                    new_computed_blocks=empty_blocks,
                    num_external_computed_tokens=matched2,
                )
                assert alloc_blocks is not None
                req_all_blocks = kv_mgr.get_blocks(req.request_id)
                sched.update_state_after_alloc(
                    req, req_all_blocks, num_external_tokens=matched2
                )
                assert len(sched._current_batch_load_jobs) == 1
                sched._release_step()

                # Also verify unaligned local GPU partial hit guard (5120 % 8192 != 0 -> returns 0, never crashes!)
                req_local = Request(
                    request_id=f"p0-local-unaligned-{expected_g7_bs}",
                    prompt_token_ids=tokens,
                    sampling_params=SamplingParams(max_tokens=8),
                    pooling_params=None,
                    block_hasher=hasher,
                )
                sched.on_new_request(req_local)
                m_unaligned, _ = sched.get_num_new_matched_tokens(
                    req_local, num_computed_tokens=5120
                )
                assert m_unaligned == 0, f"Expected 0 on unaligned local hit, got {m_unaligned}"
                sched._release_step()

                print(
                    f"  [draft_bs={expected_g7_bs}] alignment=8192, supports_partial_tail=True, "
                    f"NVMe->RAM partial-tail hit={matched2} tok, update_state_after_alloc OK, "
                    f"unaligned local guard OK!"
                )
            finally:
                sched.shutdown()


# ---------------------------------------------------------------------------
# 4. Phase 1: Full 8-Rank, 8-Group BLHNC Round-Trip + DSpark 1x Dedup
# ---------------------------------------------------------------------------
def test_4_k31_compact_8rank_blhnc_roundtrip() -> None:
    _section("4. Phase 1: K31CompactTieringSpec 8-Rank 8-Group BLHNC Round-Trip + 1x DSpark Dedup")
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
        build_offloading_config,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
        OffloadingConnectorWorker,
    )
    from vllm.v1.kv_offload.base import (
        GPULoadStoreSpec,
        LookupResult,
        ReqContext,
        StoreTrigger,
        make_offload_key,
    )
    from vllm.v1.kv_offload.factory import OffloadingSpecFactory
    from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers
    from vllm.v1.metrics.cache_hit_source import CacheHitSource

    num_blocks = 2  # Block 0 = null, Block 1 = test data (exact 11,750,400 B physical stride!)
    world_size = 8

    for draft_bs_mode, expected_g7_bytes in (("0", 2_048_000), ("auto", 8_192_000)):
        with tempfile.TemporaryDirectory(prefix="k31_p1_rt_") as tmp:
            shm_dir = os.path.join(tmp, "shm")
            fs_dir = os.path.join(tmp, "fs")
            os.makedirs(shm_dir)
            os.makedirs(fs_dir)

            extra = {
                "spec_name": "K31CompactTieringSpec",
                "spec_module_path": "k31_compact_kv_offload",
                # Enough for >= 8 large slots (8*92 MB ~ 736 MB) + small slots -> 1.1 GiB
                "cpu_bytes_to_use": 1200 * (1 << 20),
                "numa_node": 1,
                "eviction_policy": "arc",
                "shm_dir": shm_dir,
                "fs_root_dir": fs_dir,
                "fs_max_bytes": 4 * (1 << 30),
                "fs_n_read_threads": 4,
                "fs_n_write_threads": 2,
                "fs_use_o_direct": None,
            }

            vcfg_sched = _make_k31_vllm_config(extra_config=extra, rank=0)
            kv_cfg, bpb, _, _, _ = _plan_k31_kv_cache_config(
                vcfg_sched, num_blocks=num_blocks, draft_kv_block_size_env=draft_bs_mode
            )
            assert bpb == 11_750_400

            off_cfg_sched = build_offloading_config(vcfg_sched, kv_cfg)
            spec_sched = OffloadingSpecFactory.create_spec(off_cfg_sched)
            mgr = spec_sched.get_manager()

            # Build 8 mock workers (rank 0..7), each with its own exact BLHNC backing tensor
            # of shape (num_blocks=2, 11,750,400) int8 on CPU!
            workers: list[OffloadingConnectorWorker] = []
            rank_raw_buffers: list[torch.Tensor] = []
            rank_expected_data: list[dict[int, bytes]] = []

            # Canonical DSpark Group 7 payload (identical across all 8 ranks!)
            rng_g7 = np.random.default_rng(777)
            g7_canonical = rng_g7.integers(0, 256, size=expected_g7_bytes, dtype=np.uint8)

            try:
                for rank in range(world_size):
                    vcfg_r = _make_k31_vllm_config(extra_config=extra, rank=rank)
                    off_cfg_r = build_offloading_config(vcfg_r, kv_cfg)
                    spec_r = OffloadingSpecFactory.create_spec(off_cfg_r)
                    w = OffloadingConnectorWorker(spec_r, vcfg_r, kv_cfg)

                    # Allocate 1 BLHNC backing buffer per rank: [num_blocks, 11,750,400] uint8
                    backing = torch.zeros((num_blocks, bpb), dtype=torch.uint8)
                    raw_i8 = backing.view(torch.int8)

                    # Construct per-layer strided views matching kv_cache_planning.py BLHNC offsets
                    kv_caches_dict: dict[str, torch.Tensor] = {}
                    for kvt in kv_cfg.kv_cache_tensors:
                        for li, ln in enumerate(kvt.layers):
                            # Find layer's spec to get its page_size_bytes
                            lspec = None
                            for grp in kv_cfg.kv_cache_groups:
                                if ln in grp.kv_cache_specs:
                                    lspec = grp.kv_cache_specs[ln]
                                    break
                            assert lspec is not None
                            off = kvt.offset + li * kvt.layer_stride
                            view = torch.tensor([], dtype=torch.int8).set_(
                                raw_i8.untyped_storage(),
                                off,
                                (num_blocks, lspec.page_size_bytes),
                                (kvt.block_stride, 1),
                            )
                            kv_caches_dict[ln] = view

                    w.register_kv_caches(kv_caches_dict)
                    # Verify compact refs registered exact per-group page_size_bytes!
                    for gid, grp in enumerate(kv_cfg.kv_cache_groups):
                        ref_sz = w._kv_caches.group_data_refs[gid][0].page_size_bytes
                        assert ref_sz == grp.page_size_bytes, (
                            f"Group {gid}: expected compact slice {grp.page_size_bytes}, got {ref_sz}"
                        )
                    workers.append(w)
                    rank_raw_buffers.append(backing)

                # Test EVERY one of the 8 groups (0..7) round-trip!
                # Each group uses physical block 1 (since groups alias in BLHNC, we store one group
                # at a time into block 1, then restore one group at a time and check bit-exactness).
                rctx = ReqContext(req_id="rt-req")
                group_keys: dict[int, Any] = {}
                for gid, grp in enumerate(kv_cfg.kv_cache_groups):
                    key = make_offload_key(hashlib.sha256(f"blk-g{gid}-{draft_bs_mode}".encode()).digest(), gid)
                    group_keys[gid] = key
                    g_bytes = grp.page_size_bytes

                    # Fill block 1 on each rank: [0:g_bytes] = test data, [g_bytes:bpb] = 0xAA canary!
                    expected_per_rank: list[bytes] = []
                    for rank in range(world_size):
                        buf = rank_raw_buffers[rank]
                        buf[1, :].fill_(0xAA)
                        if gid == 7:
                            # Replicated group: rank 0 has canonical payload; give ranks 1..7 DIFFERENT
                            # poison bytes to PROVE ranks 1..7 do NOT write and get overwritten by rank 0's copy!
                            if rank == 0:
                                payload = g7_canonical
                            else:
                                payload = np.full(g_bytes, 0x55, dtype=np.uint8)
                        else:
                            rng = np.random.default_rng(1000 * gid + rank)
                            payload = rng.integers(0, 256, size=g_bytes, dtype=np.uint8)
                        buf[1, :g_bytes].copy_(torch.from_numpy(payload))
                        expected_per_rank.append(
                            g7_canonical.tobytes() if gid == 7 else payload.tobytes()
                        )
                    rank_expected_data.append({rank: expected_per_rank[rank] for rank in range(world_size)})

                    # Prepare store on scheduler
                    with mgr.lock:
                        prep = mgr.prepare_store([key], rctx, trigger=StoreTrigger.ON_COMPUTE)
                        assert prep is not None and prep.keys_to_store == [key]

                    group_sizes = [0] * 8
                    group_sizes[gid] = 1
                    gpu_spec = GPULoadStoreSpec([1], group_sizes=group_sizes, block_indices=[0] * 8)

                    # Execute store across all 8 ranks
                    for rank, w in enumerate(workers):
                        dptrs = resolve_device_pointers(gpu_spec, w._kv_caches)
                        assert w.worker is not None
                        prev_bytes = w.worker.total_store_bytes
                        assert w.worker.submit_store(100 + gid, dptrs, prep.store_spec)
                        fins = w.worker.get_finished()
                        assert len(fins) == 1 and fins[0].success
                        delta = w.worker.total_store_bytes - prev_bytes
                        if gid == 7 and rank > 0:
                            assert delta == 0, f"Rank {rank} must skip writing replicated Group 7!"
                        else:
                            assert delta == g_bytes, (
                                f"Rank {rank} group {gid}: expected {g_bytes}B stored, got {delta}B"
                            )

                    with mgr.lock:
                        mgr.complete_store([key], rctx, trigger=StoreTrigger.ON_COMPUTE, success=True)

                # Drain NVMe writes & verify exact compact file sizes on disk!
                with mgr.lock:
                    mgr.flush_and_drain_fs()

                expected_disk_sizes = {
                    0: 79_921_152,
                    1: 79_921_152,
                    2: 79_921_152,
                    3: 73_261_056,
                    4: 73_261_056,
                    5: 73_261_056,
                    6: 92_012_544,
                    7: expected_g7_bytes,  # 2,048,000 B (45.9x smaller!) or 8,192,000 B!
                }
                for gid, key in group_keys.items():
                    fpath = mgr.fs_tier.get_file_path(key)
                    assert os.path.isfile(fpath), f"Missing persisted file for group {gid}: {fpath}"
                    actual_sz = os.path.getsize(fpath)
                    assert actual_sz == expected_disk_sizes[gid], (
                        f"Group {gid}: expected disk file {expected_disk_sizes[gid]} B, got {actual_sz} B"
                    )
                print(
                    f"  [draft_bs={expected_g7_bytes // 2000}] Disk sizes verified (O_DIRECT={mgr.fs_tier.use_o_direct}): "
                    f"G0-2={expected_disk_sizes[0]:,}B, G3-5={expected_disk_sizes[3]:,}B, "
                    f"G6={expected_disk_sizes[6]:,}B, G7={expected_disk_sizes[7]:,}B "
                    f"(vs {8 * bpb:,}B raw BLHNC = {(8*bpb)/expected_disk_sizes[7]:.1f}x smaller!)"
                )

                # Evict ALL 8 keys from primary RAM -> forces reload from FS!
                with mgr.lock:
                    evicted = mgr.evict_all_primary_ram()
                    assert evicted == 8

                # Reload each group from FS -> RAM -> all 8 ranks' GPU tensors and verify bit-exactness!
                rctx2 = ReqContext(req_id="reload-req")
                for gid, key in group_keys.items():
                    with mgr.lock:
                        r1 = mgr.lookup(key, rctx2)
                        assert r1 is LookupResult.HIT_PENDING, f"Expected FS promotion HIT_PENDING, got {r1}"
                        mgr.flush_and_drain_fs()
                        r2 = mgr.lookup(key, rctx2)
                        assert r2 is LookupResult.HIT, f"Expected HIT after FS promotion, got {r2}"
                        assert mgr.get_load_source(key, rctx2) is CacheHitSource.DISK
                        load_spec = mgr.prepare_load([key], rctx2)

                    group_sizes = [0] * 8
                    group_sizes[gid] = 1
                    gpu_spec = GPULoadStoreSpec([1], group_sizes=group_sizes, block_indices=[0] * 8)
                    g_bytes = kv_cfg.kv_cache_groups[gid].page_size_bytes

                    for rank, w in enumerate(workers):
                        # Zero entire block 1 before load so padding tail must remain 0x00!
                        buf = rank_raw_buffers[rank]
                        buf[1, :].zero_()
                        dptrs = resolve_device_pointers(gpu_spec, w._kv_caches)
                        assert w.worker.submit_load(200 + gid, load_spec, dptrs)
                        fins = w.worker.get_finished()
                        assert len(fins) == 1 and fins[0].success

                        actual_payload = buf[1, :g_bytes].numpy().tobytes()
                        assert actual_payload == rank_expected_data[gid][rank], (
                            f"BIT MISMATCH on group {gid} rank {rank}!"
                        )
                        # Verify padding tail [g_bytes:bpb] was NOT touched (remained 0)!
                        if g_bytes < bpb:
                            assert int(buf[1, g_bytes:].sum().item()) == 0, (
                                f"Padding tail corrupted on group {gid} rank {rank}!"
                            )

                    with mgr.lock:
                        mgr.complete_load([key], rctx2)

                # Confirm ranks 1..7 skipped replicated Group 7 stores
                for rank in range(1, world_size):
                    assert workers[rank].worker.skipped_replicated_store_ops == 1
                assert workers[0].worker.skipped_replicated_store_ops == 0
                print(
                    f"  [draft_bs={expected_g7_bytes // 2000}] Bit-exact GPU->RAM->FS->evict->RAM->GPU "
                    f"verified across ALL 8 groups x 8 ranks (64/64 exact matches, 1x DSpark dedup confirmed)!"
                )
            finally:
                for w in workers:
                    w.shutdown()
                mgr.shutdown()


# ---------------------------------------------------------------------------
# 5. Disk LRU Quota Eviction (K31CompactFSTier & patched FileSystemTierManager)
# ---------------------------------------------------------------------------
def test_5_disk_lru_quota_eviction() -> None:
    _section("5. Disk LRU Quota Eviction (K31CompactFSTier + Patched FileSystemTierManager)")
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
        build_offloading_config,
    )
    from vllm.v1.kv_offload.base import LookupResult, ReqContext, StoreTrigger, make_offload_key
    from vllm.v1.kv_offload.factory import OffloadingSpecFactory
    from vllm.v1.kv_offload.tiering.fs.manager import FileSystemTierManager
    from vllm.v1.kv_offload.tiering.base import TransferJob

    # 5a. K31CompactFSTier strict LRU quota on Group 7 (2,048,000 B files)
    with tempfile.TemporaryDirectory(prefix="k31_lru_") as tmp:
        shm_dir = os.path.join(tmp, "shm")
        fs_dir = os.path.join(tmp, "fs")
        os.makedirs(shm_dir)
        os.makedirs(fs_dir)

        g7_sz = 2_048_000
        # Quota holds at most 3 Group-7 files (3 * 2,048,000 = 6,144,000 B)
        quota_bytes = 3 * g7_sz
        extra = {
            "spec_name": "K31CompactTieringSpec",
            "spec_module_path": "k31_compact_kv_offload",
            "cpu_bytes_to_use": 512 * (1 << 20),
            "numa_node": 1,
            "shm_dir": shm_dir,
            "fs_root_dir": fs_dir,
            "fs_max_bytes": quota_bytes,
            "fs_n_read_threads": 2,
            "fs_n_write_threads": 1,
            "fs_use_o_direct": False,
        }
        vcfg = _make_k31_vllm_config(extra_config=extra)
        kv_cfg, _, _, _, _ = _plan_k31_kv_cache_config(vcfg, num_blocks=16, draft_kv_block_size_env="0")
        off_cfg = build_offloading_config(vcfg, kv_cfg)
        spec = OffloadingSpecFactory.create_spec(off_cfg)
        mgr = spec.get_manager()
        try:
            rctx = ReqContext(req_id="lru-test")
            keys = [
                make_offload_key(hashlib.sha256(f"g7-k{i}".encode()).digest(), 7)
                for i in range(5)
            ]
            # Store keys 0, 1, 2 (fills quota to 3/3 files)
            for k in keys[:3]:
                with mgr.lock:
                    prep = mgr.prepare_store([k], rctx, trigger=StoreTrigger.ON_COMPUTE)
                    mgr.complete_store([k], rctx, trigger=StoreTrigger.ON_COMPUTE, success=True)
                    mgr.flush_and_drain_fs()

            assert mgr.fs_tier.num_files == 3
            assert mgr.fs_tier.disk_used_bytes == quota_bytes

            # Touch key 0 via FS load so key 0 becomes MRU (LRU order becomes: k1, k2, k0)
            with mgr.lock:
                mgr.evict_all_primary_ram()
                assert mgr.lookup(keys[0], rctx) is LookupResult.HIT_PENDING
                mgr.flush_and_drain_fs()
                assert mgr.lookup(keys[0], rctx) is LookupResult.HIT

            # Store keys 3 and 4 -> must evict k1 and k2 while KEEPING k0, k3, k4!
            for k in keys[3:]:
                with mgr.lock:
                    prep = mgr.prepare_store([k], rctx, trigger=StoreTrigger.ON_COMPUTE)
                    mgr.complete_store([k], rctx, trigger=StoreTrigger.ON_COMPUTE, success=True)
                    mgr.flush_and_drain_fs()

            assert mgr.fs_tier.disk_used_bytes <= quota_bytes
            assert mgr.fs_tier.num_files == 3
            assert mgr.fs_tier.evicted_count == 2
            assert mgr.fs_tier.lookup(keys[0]) is LookupResult.HIT, "MRU key 0 was wrongly evicted!"
            assert mgr.fs_tier.lookup(keys[1]) is LookupResult.MISS, "LRU key 1 should be evicted!"
            assert mgr.fs_tier.lookup(keys[2]) is LookupResult.MISS, "LRU key 2 should be evicted!"
            assert mgr.fs_tier.lookup(keys[3]) is LookupResult.HIT
            assert mgr.fs_tier.lookup(keys[4]) is LookupResult.HIT
            print(
                f"  K31CompactFSTier LRU quota verified: used={mgr.fs_tier.disk_used_bytes:,} <= "
                f"cap={quota_bytes:,}, evicted={mgr.fs_tier.evicted_count}, MRU k0 retained!"
            )
        finally:
            mgr.shutdown()

    # 5b. Patched upstream FileSystemTierManager max_disk_bytes quota (4KB-aligned mmap for O_DIRECT)
    import mmap as _mmap
    with tempfile.TemporaryDirectory(prefix="p0_fs_lru_") as tmp:
        block_sz = 65536
        mm = _mmap.mmap(-1, 4 * block_sz)
        buf = np.frombuffer(mm, dtype=np.uint8).reshape(4, block_sz)
        for i in range(4):
            buf[i, :] = i + 1
        vcfg = _make_k31_vllm_config(extra_config={"spec_name": "K31CompactTieringSpec", "spec_module_path": "k31_compact_kv_offload", "cpu_bytes_to_use": 256 * (1 << 20), "shm_dir": tmp})
        kv_cfg, _, _, _, _ = _plan_k31_kv_cache_config(vcfg, num_blocks=16, draft_kv_block_size_env="0")
        off_cfg = build_offloading_config(vcfg, kv_cfg)
        spec = OffloadingSpecFactory.create_spec(off_cfg)
        mv = memoryview(buf)
        fs_mgr = FileSystemTierManager(
            offloading_spec=spec,
            primary_kv_view=mv,
            tier_type="fs",
            root_dir=tmp,
            n_read_threads=1,
            n_write_threads=1,
            max_disk_bytes=2 * block_sz,
        )
        try:
            rctx = ReqContext(req_id="p0-fs")
            ks = [make_offload_key(hashlib.sha256(f"p0-k{i}".encode()).digest(), 0) for i in range(4)]
            for i, k in enumerate(ks):
                tj = TransferJob(
                    job_id=i,
                    keys=[k],
                    chunk_ids=np.array([i], dtype=np.int32),
                    is_promotion=False,
                    req_context=rctx,
                )
                fs_mgr.submit_store(tj)
                fs_mgr.drain_jobs()
                list(fs_mgr.get_finished_jobs())
            assert fs_mgr._disk_used_bytes <= 2 * block_sz
            assert len(fs_mgr._lru_files) == 2
            print(
                f"  Patched FileSystemTierManager max_disk_bytes verified: "
                f"used={fs_mgr._disk_used_bytes:,} <= {2*block_sz:,} (2/4 files retained)."
            )
        finally:
            fs_mgr.shutdown()
            del fs_mgr
            mv.release()
            del buf
            mm.close()


# ---------------------------------------------------------------------------
# 6. NUMA-1 Allocation Verification
# ---------------------------------------------------------------------------
def test_6_numa1_allocation() -> None:
    _section("6. NUMA-1 Shared RAM Pool Allocation & Page Placement Check")
    from k31_compact_kv_offload import (
        K31CompactSharedRegion,
        _get_online_numa_nodes,
        query_range_numa_maps,
    )

    online = _get_online_numa_nodes()
    with tempfile.TemporaryDirectory(prefix="k31_numa_") as tmp:
        reg = K31CompactSharedRegion(
            engine_id="numa-verify",
            total_bytes=4 * (1 << 20),  # 4 MiB (1024 x 4KB pages)
            is_creator_preferred=True,
            numa_node=1,
            numa_strict=False,
            populate=True,
            shm_dir=tmp,
        )
        try:
            res = reg.numa_result
            nm = query_range_numa_maps(reg.base_ptr)
            print(f"  Online NUMA nodes: {online}")
            print(f"  mbind result: {res}")
            print(f"  /proc/self/numa_maps: {nm}")
            if 1 in online and nm is not None:
                policy, node_counts = nm
                n1_pages = node_counts.get(1, 0)
                n0_pages = node_counts.get(0, 0)
                total_pages = sum(node_counts.values())
                assert total_pages == 1024 and n1_pages == 1024 and n0_pages == 0, (
                    f"Expected 1024/1024 pages on NUMA 1, got policy={policy}, counts={node_counts}"
                )
                print(
                    f"  PASS: 100% ({n1_pages}/{total_pages}) of 4KB pages verified on NUMA node 1 "
                    f"(0 on NUMA 0, policy={policy}, method={res.method if res.applied else 'first-touch-affinity'})!"
                )
            else:
                print(
                    f"  PASS (single-node fallback): online={online}, res={res}, numa_maps={nm}."
                )
        finally:
            reg.cleanup()


# ---------------------------------------------------------------------------
# 7. Versioned Namespace Hash Auto-Invalidation
# ---------------------------------------------------------------------------
def test_7_namespace_hash_invalidation() -> None:
    _section("7. Versioned Namespace Hash Auto-Invalidation")
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
        build_offloading_config,
    )
    from vllm.v1.kv_offload.factory import OffloadingSpecFactory

    with tempfile.TemporaryDirectory(prefix="k31_ns_") as tmp:
        cb1 = os.path.join(tmp, "cb1.npy")
        cb2 = os.path.join(tmp, "cb2.npy")
        np.save(cb1, np.arange(16, dtype=np.float32))
        np.save(cb2, np.arange(16, dtype=np.float32) + 1.0)

        def _ns_for(
            *,
            model="moonshotai/Kimi-K3.1-Pro",
            tp=8,
            dcp=8,
            draft_dcp=1,
            trellis="1",
            cb=cb1,
            fp4="mxfp4",
            exl3="1",
            mamba_dt="auto",
            draft_bs_env="0",
        ) -> str:
            extra = {
                "spec_name": "K31CompactTieringSpec",
                "spec_module_path": "k31_compact_kv_offload",
                "cpu_bytes_to_use": 512 * (1 << 20),
                "trellis_kv": trellis,
                "draft_trellis_kv": trellis,
                "trellis_codebook_path": cb,
                "exl3": exl3,
            }
            vcfg = _make_k31_vllm_config(
                model_name=model,
                tp_size=tp,
                dcp_size=dcp,
                draft_dcp_size=draft_dcp,
                indexer_kv_dtype=fp4,
                mamba_cache_dtype=mamba_dt,
                extra_config=extra,
            )
            kv_cfg, _, _, _, _ = _plan_k31_kv_cache_config(
                vcfg, num_blocks=16, draft_kv_block_size_env=draft_bs_env
            )
            off_cfg = build_offloading_config(vcfg, kv_cfg)
            spec = OffloadingSpecFactory.create_spec(off_cfg)
            return spec.namespace_id

        base_ns = _ns_for()
        # Deterministic across identical configs
        assert _ns_for() == base_ns

        mutations = {
            "model_change": _ns_for(model="moonshotai/Kimi-K3.2-Pro"),
            "tp_change": _ns_for(tp=4, dcp=4),
            "draft_dcp_change": _ns_for(draft_dcp=8),
            "trellis_off": _ns_for(trellis="0"),
            "codebook_change": _ns_for(cb=cb2),
            "fp4_indexer_change": _ns_for(fp4="auto"),
            "exl3_change": _ns_for(exl3="0"),
            "mamba_dtype_change": _ns_for(mamba_dt="float32"),
            "draft_block_size_4096": _ns_for(draft_bs_env="auto"),
        }
        print(f"  Base namespace: {base_ns}")
        for label, ns in mutations.items():
            assert ns != base_ns, f"Namespace FAILED to invalidate on {label}!"
            print(f"    {label:24s} -> {ns} (distinct!)")
        assert len(set(mutations.values()) | {base_ns}) == len(mutations) + 1
        print("  PASS: all 9 config/codebook/quant/layout mutations auto-invalidated cleanly!")


def main() -> int:
    t0 = time.monotonic()
    # Strictly assert NO CUDA init happened
    test_1_apply_patches_idempotent()
    test_2_dspark_kv_compaction()
    test_3_phase0_multi_full_attn_partial_tail()
    test_4_k31_compact_8rank_blhnc_roundtrip()
    test_5_disk_lru_quota_eviction()
    test_6_numa1_allocation()
    test_7_namespace_hash_invalidation()
    assert not torch.cuda.is_initialized(), "SAFETY VIOLATION: CUDA was initialized!"
    print(f"\nALL 7 TEST SUITES PASSED in {time.monotonic() - t0:.2f}s (CUDA initialized: False)!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
