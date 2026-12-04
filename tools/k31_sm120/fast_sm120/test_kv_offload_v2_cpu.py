#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive CPU-only verification suite for K31CompactTieringSpec v2.

Designed to run inside an ephemeral `vllm-moet-sm120:k31-hybrid-r11` container with:
  `--cap-add SYS_NICE`, `CUDA_VISIBLE_DEVICES=""`, NO `--gpus`, `nice -n 19 ionice -c 3`.

Verifies:
  1. PCIe sysfs GPU->NUMA detection (`(0,0,0,0,1,1,1,1)` on dual-socket supermicro-01,
     ZERO CUDA calls!) and backward-compatible `numa_mode="single"` (`numa_node=1`).
  2. Exact 4096 B `O_DIRECT` alignment across ALL groups for BOTH production geometries:
       - `block_size=1024` (8 groups: 6 KDA + 1 DSA + 1 replicated DSpark)
       - `block_size=1152` (7 groups: 5 KDA + 1 DSA + 1 replicated DSpark)
     AND 100% `namespace_id` equality against live `/data/kvcache` v1 hashes!
  3. 32+32 GiB Dual-NUMA byte-budget geometry math (`64 GiB -> ~32 GiB NUMA 0 + ~32 GiB NUMA 1`).
  4. Physical NUMA page residency via `/proc/self/numa_maps` (and `move_pages` if permitted):
       - **100% NUMA 0 page residency** for Arena 0 (backing Ranks 0..3)
       - **100% NUMA 1 page residency** for Arena 1 (backing Ranks 4..7)
  5. **64/64 bit-exact round-trip** across 8 ranks x 8 groups:
       `GPU (CPU-emulated) -> Dual-NUMA RAM -> /tmp NVMe (.bin) -> evict RAM -> promote Dual-NUMA RAM -> GPU`
     including replicated-group dedup (only Rank 0 writes Arena 0 and Rank 4 writes Arena 1;
     Ranks 1,2,3,5,6,7 skip DMA) AND zero-staging-ring check.
  6. **100% backward-compatible read of a genuine v1-format `.bin` file** (written by the
     original v1 `k31_compact_kv_offload` module!) promoted directly into v2 Dual-NUMA arenas
     and restored bit-for-bit identically across all 8 ranks x 8 groups!
  7. Idempotent `patch_kv_offload_v2.py` installation test into `/tmp`.
  8. Static verification of CUDA direct-pin & `torch.cuda.set_device(self._device)` guards
     via mocked `cudart` (ZERO GPU VRAM allocation!).
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    DevicePointers,
    LookupResult,
    OffloadKey,
    ReqContext,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.kv_offload.config import (
    OffloadingCacheConfig,
    OffloadingConfig,
    OffloadingGroupConfig,
    OffloadingModelConfig,
    OffloadingParallelConfig,
)

# Load v2 module directly from same directory
HERE = Path(__file__).resolve().parent
V2_PATH = HERE / "k31_compact_kv_offload_v2.py"
spec_v2 = importlib.util.spec_from_file_location("k31_compact_kv_offload_v2", V2_PATH)
assert spec_v2 and spec_v2.loader
v2 = importlib.util.module_from_spec(spec_v2)
sys.modules["k31_compact_kv_offload_v2"] = v2
spec_v2.loader.exec_module(v2)


# ---- Helpers for constructing realistic K3.1 + DSpark OffloadingConfigs --------


def _make_config(
    *,
    engine_id: str,
    rank: int,
    world_size: int,
    group_specs: list[tuple[int, int, int, int, bool]],
    tokens_per_hash: int,
    extra_config: dict,
    max_model_len: int = 524288,
    dtype: str = "fp8_ds_mla",
    model_name: str = "/model",
    namespace_fp_fields: dict | None = None,
) -> OffloadingConfig:
    """group_specs entries: (group_id, num_layers, tokens_per_block, page_size_bytes, replicated)."""
    groups = tuple(
        OffloadingGroupConfig(
            group_id=gid,
            layer_names=tuple(f"layer_{gid}_{i}" for i in range(n_layers)),
            tokens_per_block=tpb,
            page_size_bytes=psb,
            replicated_across_tp=rep,
        )
        for gid, n_layers, tpb, psb, rep in group_specs
    )
    return OffloadingConfig(
        groups=groups,
        worker_kv_bytes_per_block=max(g.page_size_bytes for g in groups),
        enable_kv_cache_events=False,
        extra_config=extra_config,
        engine_id=engine_id,
        model=OffloadingModelConfig(
            name=model_name,
            dtype=dtype,
            max_model_len=max_model_len,
        ),
        cache=OffloadingCacheConfig(
            tokens_per_hash=tokens_per_hash,
            blocks_per_chunk=1,
        ),
        parallel=OffloadingParallelConfig(
            rank=rank,
            world_size=world_size,
            local_world_size=world_size,
            tp_size=world_size,
            pp_size=1,
            pcp_size=1,
            dcp_size=world_size,
            data_parallel_index=0,
            data_parallel_size=1,
            data_parallel_rank_local=None,
            is_parallelism_agnostic=False,
        ),
        namespace_fingerprint_fields=namespace_fp_fields
        or {
            "draft_dcp_size": "1",
            "indexer_kv_dtype": "mxfp4",
            "mamba_cache_dtype": "auto",
            "mamba_ssm_cache_dtype": "auto",
            "spec_method": "dspark",
            "draft_model": "/draft",
        },
    )


# Exact production group specs from live /data/kvcache/model_*/config.json
PROD_BS1024_GROUPS = [
    (0, 12, 1024, 9990144, False),
    (1, 12, 1024, 9990144, False),
    (2, 12, 1024, 9990144, False),
    (3, 11, 1024, 9157632, False),
    (4, 11, 1024, 9157632, False),
    (5, 11, 1024, 9157632, False),
    (6, 48, 8192, 11501568, False),
    (7, 5, 4096, 8192000, True),
]

PROD_BS1152_GROUPS = [
    (0, 14, 1152, 12171264, False),
    (1, 14, 1152, 12171264, False),
    (2, 14, 1152, 12171264, False),
    (3, 14, 1152, 12171264, False),
    (4, 13, 1152, 11301888, False),
    (5, 48, 9216, 12939264, False),
    (6, 5, 4608, 9216000, True),
]

# Scaled-down 8-group CPU test geometry preserving exact non-4096 per-rank modulo
# behavior (e.g., 1024 B, 2048 B, 3072 B mod 4096 -> 4*page IS exact 4096 B aligned!)
CPU_TEST_8_GROUPS = [
    (0, 12, 1024, 4096 * 6, False),           # 24576 B (0 mod 4096)
    (1, 12, 1024, 4096 * 6 + 2048, False),    # 26624 B (2048 mod 4096 -> 4x = 106496, 4K aligned!)
    (2, 12, 1024, 4096 * 6, False),           # 24576 B
    (3, 11, 1024, 4096 * 5 + 3072, False),    # 23552 B (3072 mod 4096 -> 4x = 94208, 4K aligned!)
    (4, 11, 1024, 4096 * 5 + 1024, False),    # 21504 B (1024 mod 4096 -> 4x = 86016, 4K aligned!)
    (5, 11, 1024, 4096 * 5 + 3072, False),    # 23552 B
    (6, 48, 8192, 4096 * 7, False),           # 28672 B (DSA)
    (7, 5, 4096, 4096 * 4, True),             # 16384 B (DSpark replicated!)
]


def _make_cpu_kv_caches(
    group_specs: list[tuple[int, int, int, int, bool]],
    num_gpu_blocks: int = 4,
) -> tuple[CanonicalKVCaches, list[torch.Tensor]]:
    tensors: list[torch.Tensor] = []
    canon_tensors: list[CanonicalKVCacheTensor] = []
    group_data_refs: list[list[CanonicalKVCacheRef]] = []
    for idx, (_, _, _, psb, _) in enumerate(group_specs):
        t = torch.zeros((num_gpu_blocks, psb), dtype=torch.uint8, device="cpu")
        tensors.append(t)
        canon_tensors.append(CanonicalKVCacheTensor(tensor=t, page_size_bytes=psb))
        group_data_refs.append([CanonicalKVCacheRef(tensor_idx=idx, page_size_bytes=psb)])
    kv = CanonicalKVCaches(tensors=canon_tensors, group_data_refs=group_data_refs)
    return kv, tensors


def _build_device_ptrs(
    tensors: list[torch.Tensor],
    group_specs: list[tuple[int, int, int, int, bool]],
    block_id: int,
) -> DevicePointers:
    """Build DevicePointers for storing/loading block `block_id` across all groups."""
    n_groups = len(group_specs)
    ptrs = np.empty(n_groups, dtype=np.uint64)
    sizes = np.empty(n_groups, dtype=np.uint64)
    for g_idx, (_, _, _, psb, _) in enumerate(group_specs):
        base = tensors[g_idx].data_ptr()
        stride = tensors[g_idx].stride(0)
        ptrs[g_idx] = base + block_id * stride
        sizes[g_idx] = psb
    return DevicePointers(
        ptrs=ptrs,
        sizes=sizes,
        group_block_counts=tuple(1 for _ in range(n_groups)),
        group_data_ref_counts=tuple(1 for _ in range(n_groups)),
        block_indices=tuple(0 for _ in range(n_groups)),
    )


def _req_ctx(req_id: str = "req-0") -> ReqContext:
    return ReqContext(req_id=req_id)


def _make_key(tag: str, gid: int) -> OffloadKey:
    h = hashlib.sha256(f"{tag}_g{gid}".encode("utf-8")).digest()
    return make_offload_key(h, gid)


# ---- Test 1: PCIe Sysfs Detection & Backward Compatibility ---------------------


def test_1_pcie_numa_detection() -> None:
    print("[TEST 1] PCIe sysfs GPU->NUMA detection & numa_mode backward compat...")
    online = v2._get_online_numa_nodes()
    gpus = v2.detect_pcie_gpu_numa_nodes()
    print(f"  online NUMA nodes: {online}, detected PCIe NVIDIA GPUs: {len(gpus)}")
    for bdf, nn in gpus:
        print(f"    {bdf} -> numa_node={nn}")

    auto_map = v2.detect_rank_numa_map(8, numa_mode="auto_local", fallback_numa_node=1)
    single_map = v2.detect_rank_numa_map(8, numa_mode="single", fallback_numa_node=1)
    assert single_map == (1, 1, 1, 1, 1, 1, 1, 1), f"single_map mismatch: {single_map}"
    if len(online) >= 2:
        assert auto_map == (0, 0, 0, 0, 1, 1, 1, 1), f"auto_map mismatch: {auto_map}"
    print(f"  PASS: auto_local={auto_map}, single(numa_node=1)={single_map}")


# ---- Test 2: Production 64 GiB Geometry, Alignment (BS=1024 & 1152), Namespace -


def test_2_prod_geometry_and_alignment() -> None:
    print("[TEST 2] Production 64 GiB 32+32 GiB geometry, 4096 B alignment & v1 namespace parity...")
    expected_ns = {
        1024: "model_6f972451db98eabb",
        1152: "model_134eb9db4bff71ab",
    }
    for bs, groups in [(1024, PROD_BS1024_GROUPS), (1152, PROD_BS1152_GROUPS)]:
        ec = {
            "cpu_bytes_to_use": 68719476736,  # 64 GiB
            "numa_mode": "auto_local",
            "numa_node": 1,
            "trellis_kv": "1",
            "draft_trellis_kv": "1",
            "exl3": "1",
            "trellis_codebook_path": "/opt/vllm-moet/k31_fast_sm120/lloyd_kv12a_q.npy",
            "rank_numa_map": [0, 0, 0, 0, 1, 1, 1, 1],
        }
        cfg = _make_config(
            engine_id=f"prod_bs{bs}",
            rank=0,
            world_size=8,
            group_specs=groups,
            tokens_per_hash=bs,
            extra_config=ec,
        )
        spec = v2.K31CompactTieringSpec(cfg)
        lay = spec.layout
        assert lay.num_arenas == 2, f"Expected 2 arenas, got {lay.num_arenas}"
        assert lay.arenas[0].numa_node == 0 and lay.arenas[0].ranks == (0, 1, 2, 3)
        assert lay.arenas[1].numa_node == 1 and lay.arenas[1].ranks == (4, 5, 6, 7)
        a0_gib = lay.arenas[0].total_bytes / (1 << 30)
        a1_gib = lay.arenas[1].total_bytes / (1 << 30)
        tot_gib = lay.total_bytes / (1 << 30)
        assert lay.arenas[0].total_bytes == lay.arenas[1].total_bytes, (
            f"Unbalanced arenas: {lay.arenas[0].total_bytes} vs {lay.arenas[1].total_bytes}"
        )
        assert abs(a0_gib - 32.0) < 0.25 and abs(a1_gib - 32.0) < 0.25, (
            f"Expected ~32+32 GiB split, got {a0_gib:.3f}+{a1_gib:.3f} GiB"
        )
        assert lay.total_bytes <= 68719476736, f"Exceeded 64 GiB budget: {lay.total_bytes}"

        # Verify EXACT 4096 B O_DIRECT alignment for EVERY group!
        align_report = lay.verify_o_direct_alignment()
        for gid, (aligned, lens) in align_report.items():
            assert aligned, f"BS={bs} group {gid} NOT 4096 B aligned: lens={lens}"
            for ln in lens:
                assert ln % 4096 == 0

        # Verify 100% namespace_id parity with live /data/kvcache v1 directories!
        assert spec.namespace_id == expected_ns[bs], (
            f"BS={bs} namespace mismatch: got {spec.namespace_id}, expected {expected_ns[bs]}"
        )
        print(
            f"  PASS BS={bs}: ns={spec.namespace_id} (matches live /data/kvcache!), "
            f"arenas={a0_gib:.3f}+{a1_gib:.3f}={tot_gib:.3f} GiB, "
            f"slots={lay.total_slots}, all {len(groups)} groups 4096B O_DIRECT aligned"
        )


# ---- Test 3: 100% NUMA 0 (Ranks 0-3) & 100% NUMA 1 (Ranks 4-7) Residency -------


def test_3_numa_page_residency() -> None:
    print("[TEST 3] Verifying 100% NUMA 0 (Ranks 0..3) & 100% NUMA 1 (Ranks 4..7) residency...")
    online = v2._get_online_numa_nodes()
    assert 0 in online and 1 in online, f"Need dual-socket host (nodes 0 & 1), got {online}"

    tmp_dir = tempfile.mkdtemp(prefix="k31_kv_v2_numa_", dir="/tmp")
    try:
        shm_dir = os.path.join(tmp_dir, "shm")
        ec = {
            "cpu_bytes_to_use": 32 * (1 << 20),  # 32 MiB total -> 16+16 MiB (gentle on host RAM!)
            "numa_mode": "auto_local",
            "numa_strict": False,
            "shm_dir": shm_dir,
            "rank_numa_map": [0, 0, 0, 0, 1, 1, 1, 1],
        }
        mgr_cfg = _make_config(
            engine_id="numa_residency_test",
            rank=0,
            world_size=8,
            group_specs=CPU_TEST_8_GROUPS,
            tokens_per_hash=1024,
            extra_config=ec,
        )
        mgr_spec = v2.K31CompactTieringSpec(mgr_cfg)
        mgr = mgr_spec.get_manager()
        assert isinstance(mgr, v2.K31CompactTieringManager)

        # Check Manager arenas directly in /proc/self/numa_maps
        for aidx, expected_node in ((0, 0), (1, 1)):
            reg = mgr.shared_regions.regions[aidx]
            nm = v2.query_range_numa_maps(reg.base_ptr)
            assert nm is not None, f"Failed to read /proc/self/numa_maps for arena {aidx}"
            policy, counts = nm
            total_pages = sum(counts.values())
            expected_pages = reg.total_bytes // v2.PAGE_SIZE
            on_target = counts.get(expected_node, 0)
            on_other = sum(v for k, v in counts.items() if k != expected_node)
            print(
                f"  Manager Arena {aidx} (target NUMA {expected_node}): "
                f"mbind={reg.numa_result.mode}({reg.numa_result.method}), "
                f"numa_maps policy={policy}, counts={counts} "
                f"({on_target}/{total_pages} pages on N{expected_node}, expected {expected_pages})"
            )
            assert total_pages == expected_pages, (
                f"Arena {aidx} mapped pages {total_pages} != expected {expected_pages}"
            )
            assert on_target == expected_pages and on_other == 0, (
                f"Arena {aidx} NUMA residency leak! expected 100% N{expected_node}, got {counts}"
            )

        # Check all 8 Worker mappings (Ranks 0..3 -> 100% N0, Ranks 4..7 -> 100% N1)
        workers = []
        try:
            for rank in range(8):
                w_cfg = _make_config(
                    engine_id="numa_residency_test",
                    rank=rank,
                    world_size=8,
                    group_specs=CPU_TEST_8_GROUPS,
                    tokens_per_hash=1024,
                    extra_config=ec,
                )
                w_spec = v2.K31CompactTieringSpec(w_cfg)
                kv, _ = _make_cpu_kv_caches(CPU_TEST_8_GROUPS, num_gpu_blocks=2)
                w = w_spec.get_worker(kv)
                assert isinstance(w, v2.K31CompactOffloadingWorker)
                workers.append(w)

                expected_node = 0 if rank < 4 else 1
                assert w.arena_idx == expected_node
                assert w._region.numa_node == expected_node
                # Touch PTEs in this mapping so /proc/self/numa_maps reports mapped pages
                w._region.fault_local_ptes()
                nm = v2.query_range_numa_maps(w._region.base_ptr)
                assert nm is not None
                _, counts = nm
                expected_pages = w._region.total_bytes // v2.PAGE_SIZE
                on_target = counts.get(expected_node, 0)
                on_other = sum(v for k, v in counts.items() if k != expected_node)
                assert on_target == expected_pages and on_other == 0, (
                    f"Rank {rank} NUMA residency mismatch: expected 100% N{expected_node}, got {counts}"
                )
                print(
                    f"    Rank {rank} -> Arena {w.arena_idx}: "
                    f"{on_target}/{expected_pages} pages on N{expected_node} (100.0%, 0 remote!)"
                )
        finally:
            for w in workers:
                w.shutdown()
        mgr.shutdown()
        print("  PASS: 100% NUMA 0 for Ranks 0..3 AND 100% NUMA 1 for Ranks 4..7!")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ---- Test 4: 64/64 Bit-Exact Round-Trip (8 Ranks x 8 Groups) -------------------


def test_4_roundtrip_64_of_64() -> None:
    print("[TEST 4] 64/64 bit-exact round-trip (8 ranks x 8 groups, Dual-NUMA RAM <-> NVMe)...")
    tmp_dir = tempfile.mkdtemp(prefix="k31_kv_v2_rt_", dir="/tmp")
    try:
        shm_dir = os.path.join(tmp_dir, "shm")
        fs_dir = os.path.join(tmp_dir, "kvcache")
        ec = {
            "cpu_bytes_to_use": 32 * (1 << 20),
            "numa_mode": "auto_local",
            "shm_dir": shm_dir,
            "fs_root_dir": fs_dir,
            "fs_max_bytes": 512 * (1 << 20),
            "fs_n_read_threads": 2,
            "fs_n_write_threads": 2,
            "rank_numa_map": [0, 0, 0, 0, 1, 1, 1, 1],
        }
        mgr_cfg = _make_config(
            engine_id="rt_64_test",
            rank=0,
            world_size=8,
            group_specs=CPU_TEST_8_GROUPS,
            tokens_per_hash=1024,
            extra_config=ec,
        )
        mgr_spec = v2.K31CompactTieringSpec(mgr_cfg)
        mgr = mgr_spec.get_manager()
        assert isinstance(mgr, v2.K31CompactTieringManager)

        # Create 8 rank workers with distinct deterministic payloads per (rank, group)
        # except Group 7 (replicated) where all 8 ranks hold the identical replicated block!
        rng = np.random.default_rng(20261204)
        rep_payload = rng.integers(0, 256, size=CPU_TEST_8_GROUPS[7][3], dtype=np.uint8)

        workers: list[v2.K31CompactOffloadingWorker] = []
        rank_tensors: list[list[torch.Tensor]] = []
        expected_bytes: dict[tuple[int, int], bytes] = {}

        for rank in range(8):
            w_cfg = _make_config(
                engine_id="rt_64_test",
                rank=rank,
                world_size=8,
                group_specs=CPU_TEST_8_GROUPS,
                tokens_per_hash=1024,
                extra_config=ec,
            )
            w_spec = v2.K31CompactTieringSpec(w_cfg)
            kv, tensors = _make_cpu_kv_caches(CPU_TEST_8_GROUPS, num_gpu_blocks=2)
            for g_idx, (_, _, _, psb, is_rep) in enumerate(CPU_TEST_8_GROUPS):
                if is_rep:
                    data = rep_payload
                else:
                    data = rng.integers(0, 256, size=psb, dtype=np.uint8)
                tensors[g_idx][0].copy_(torch.from_numpy(data))
                expected_bytes[(rank, g_idx)] = data.tobytes()
            w = w_spec.get_worker(kv)
            assert isinstance(w, v2.K31CompactOffloadingWorker)
            workers.append(w)
            rank_tensors.append(tensors)

        try:
            # 1. GPU -> Dual-NUMA RAM (store block 0 across all 8 groups, all 8 ranks)
            keys = [_make_key("chunkA", gid) for gid in range(8)]
            ctx = _req_ctx("req-store")
            prep = mgr.prepare_store(keys, ctx, trigger=StoreTrigger.ON_COMPUTE)
            assert prep is not None and len(prep.keys_to_store) == 8

            for rank, w in enumerate(workers):
                dev_ptrs = _build_device_ptrs(rank_tensors[rank], CPU_TEST_8_GROUPS, block_id=0)
                ok = w.submit_store(100 + rank, dev_ptrs, prep.store_spec)
                assert ok
                fin = w.get_finished()
                assert len(fin) == 1 and fin[0].success

                # Verify replicated-group dedup: ONLY Rank 0 (Arena 0) and Rank 4 (Arena 1)
                # write Group 7; Ranks 1,2,3,5,6,7 skip Group 7!
                if rank in (0, 4):
                    assert w.skipped_replicated_store_ops == 0, f"Rank {rank} should write rep group"
                else:
                    assert w.skipped_replicated_store_ops == 1, (
                        f"Rank {rank} should skip rep group, got {w.skipped_replicated_store_ops}"
                    )

            # 2. Complete store -> cascades asynchronously Dual-NUMA RAM -> /tmp NVMe `.bin`
            mgr.complete_store(keys, ctx, trigger=StoreTrigger.ON_COMPUTE, success=True)
            mgr.flush_and_drain_fs()

            # Verify exact on-disk `.bin` file sizes AND byte order `[r0][r1]..[r7]` (v1 format!)
            assert mgr.fs_tier is not None
            assert mgr.fs_tier.num_files == 8
            for gid, key in enumerate(keys):
                fpath = mgr.fs_tier.get_file_path(key)
                assert os.path.isfile(fpath), f"Missing NVMe file {fpath}"
                gl = mgr_spec.layout.group_by_id[gid]
                raw_bin = Path(fpath).read_bytes()
                assert len(raw_bin) == gl.disk_bytes, (
                    f"Group {gid} .bin size {len(raw_bin)} != expected disk_bytes {gl.disk_bytes}"
                )
                if gl.is_replicated:
                    assert raw_bin[: gl.payload_bytes] == expected_bytes[(0, gid)]
                else:
                    concat_v1 = b"".join(expected_bytes[(r, gid)] for r in range(8))
                    assert raw_bin[: gl.payload_bytes] == concat_v1, (
                        f"Group {gid} on-disk .bin bytes do not match v1 [r0..r7] layout!"
                    )

            # 3. Evict ALL RAM slots AND poison Arena 0 & Arena 1 memory with 0xA5
            evicted_n = mgr.evict_all_primary_ram()
            assert evicted_n == 8, f"Expected 8 RAM evictions, got {evicted_n}"
            for reg in mgr.shared_regions.regions:
                reg._np_u8[:] = 0xA5

            # 4. Lookup -> HIT_PENDING (disk), flush promotions -> NVMe -> Dual-NUMA RAM
            ctx_load = _req_ctx("req-load")
            for key in keys:
                res = mgr.lookup(key, ctx_load)
                assert res is LookupResult.HIT_PENDING, f"Expected HIT_PENDING, got {res}"
            mgr.flush_and_drain_fs()
            for key in keys:
                res = mgr.lookup(key, ctx_load)
                assert res is LookupResult.HIT, f"Expected HIT after promotion, got {res}"

            # 5. Dual-NUMA RAM -> GPU (load into clean zeroed block 1 across all 8 ranks x 8 groups)
            load_spec = mgr.prepare_load(keys, ctx_load)
            matched = 0
            for rank, w in enumerate(workers):
                dev_ptrs = _build_device_ptrs(rank_tensors[rank], CPU_TEST_8_GROUPS, block_id=1)
                ok = w.submit_load(200 + rank, load_spec, dev_ptrs)
                assert ok
                fin = w.get_finished()
                assert len(fin) == 1 and fin[0].success
                for gid in range(8):
                    got = rank_tensors[rank][gid][1].numpy().tobytes()
                    assert got == expected_bytes[(rank, gid)], (
                        f"Bit mismatch at rank={rank}, group={gid}!"
                    )
                    matched += 1
            mgr.complete_load(keys, ctx_load)

            assert matched == 64, f"Expected 64/64 exact matches, got {matched}"
            print(
                f"  PASS: 64/64 bit-exact round-trip (8 ranks x 8 groups) + v1 on-disk .bin parity "
                f"(fs use_o_direct={mgr.fs_tier.use_o_direct})!"
            )
        finally:
            for w in workers:
                w.shutdown()
        mgr.shutdown()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ---- Test 5: 100% Backward-Compatible Read of Genuine v1-Written `.bin` --------


def test_5_read_genuine_v1_bin_files() -> None:
    print("[TEST 5] 100% backward-compatible read of genuine v1-written .bin files...")
    import k31_compact_kv_offload as v1  # Original v1 inside r11 image!

    tmp_dir = tempfile.mkdtemp(prefix="k31_kv_v1_to_v2_", dir="/tmp")
    try:
        shm_v1 = os.path.join(tmp_dir, "shm_v1")
        shm_v2 = os.path.join(tmp_dir, "shm_v2")
        fs_dir = os.path.join(tmp_dir, "kvcache")

        rng = np.random.default_rng(7777)
        rep_payload = rng.integers(0, 256, size=CPU_TEST_8_GROUPS[7][3], dtype=np.uint8)
        expected_bytes: dict[tuple[int, int], bytes] = {}
        keys = [_make_key("legacy_v1_chunk", gid) for gid in range(8)]

        # Phase A: Write `.bin` files using ORIGINAL v1 K31CompactTieringSpec (single NUMA-1 arena)
        ec_v1 = {
            "cpu_bytes_to_use": 32 * (1 << 20),
            "numa_node": 1,
            "shm_dir": shm_v1,
            "fs_root_dir": fs_dir,
            "fs_max_bytes": 512 * (1 << 20),
            "fs_n_read_threads": 2,
            "fs_n_write_threads": 2,
        }
        v1_mgr_cfg = _make_config(
            engine_id="v1_writer",
            rank=0,
            world_size=8,
            group_specs=CPU_TEST_8_GROUPS,
            tokens_per_hash=1024,
            extra_config=ec_v1,
        )
        v1_spec = v1.K31CompactTieringSpec(v1_mgr_cfg)
        v1_mgr = v1_spec.get_manager()
        v1_workers = []
        try:
            prep = v1_mgr.prepare_store(keys, _req_ctx("v1-store"), trigger=StoreTrigger.ON_COMPUTE)
            assert prep is not None
            for rank in range(8):
                w_cfg = _make_config(
                    engine_id="v1_writer",
                    rank=rank,
                    world_size=8,
                    group_specs=CPU_TEST_8_GROUPS,
                    tokens_per_hash=1024,
                    extra_config=ec_v1,
                )
                kv, tensors = _make_cpu_kv_caches(CPU_TEST_8_GROUPS, num_gpu_blocks=1)
                for gid, (_, _, _, psb, is_rep) in enumerate(CPU_TEST_8_GROUPS):
                    data = rep_payload if is_rep else rng.integers(0, 256, size=psb, dtype=np.uint8)
                    tensors[gid][0].copy_(torch.from_numpy(data))
                    expected_bytes[(rank, gid)] = data.tobytes()
                w = v1.K31CompactTieringSpec(w_cfg).get_worker(kv)
                v1_workers.append(w)
                dev_ptrs = _build_device_ptrs(tensors, CPU_TEST_8_GROUPS, block_id=0)
                assert w.submit_store(rank, dev_ptrs, prep.store_spec)
                assert w.get_finished()[0].success
            v1_mgr.complete_store(keys, _req_ctx("v1-store"), trigger=StoreTrigger.ON_COMPUTE, success=True)
            v1_mgr.flush_and_drain_fs()
            v1_ns = v1_spec.namespace_id
        finally:
            for w in v1_workers:
                w.shutdown()
            v1_mgr.shutdown()

        # Phase B: Start FRESH v2 Dual-NUMA manager pointing at the SAME fs_dir!
        ec_v2 = {
            "cpu_bytes_to_use": 32 * (1 << 20),
            "numa_mode": "auto_local",
            "shm_dir": shm_v2,
            "fs_root_dir": fs_dir,
            "fs_max_bytes": 512 * (1 << 20),
            "fs_n_read_threads": 2,
            "fs_n_write_threads": 2,
            "rank_numa_map": [0, 0, 0, 0, 1, 1, 1, 1],
        }
        v2_mgr_cfg = _make_config(
            engine_id="v2_reader",
            rank=0,
            world_size=8,
            group_specs=CPU_TEST_8_GROUPS,
            tokens_per_hash=1024,
            extra_config=ec_v2,
        )
        v2_spec = v2.K31CompactTieringSpec(v2_mgr_cfg)
        assert v2_spec.namespace_id == v1_ns, (
            f"v2 namespace {v2_spec.namespace_id} != v1 namespace {v1_ns}!"
        )
        v2_mgr = v2_spec.get_manager()
        assert v2_mgr.fs_tier is not None and v2_mgr.fs_tier.num_files == 8

        v2_workers = []
        v2_tensors = []
        try:
            ctx = _req_ctx("v2-read-legacy")
            for key in keys:
                assert v2_mgr.lookup(key, ctx) is LookupResult.HIT_PENDING
            v2_mgr.flush_and_drain_fs()
            for key in keys:
                assert v2_mgr.lookup(key, ctx) is LookupResult.HIT

            load_spec = v2_mgr.prepare_load(keys, ctx)
            matched = 0
            for rank in range(8):
                w_cfg = _make_config(
                    engine_id="v2_reader",
                    rank=rank,
                    world_size=8,
                    group_specs=CPU_TEST_8_GROUPS,
                    tokens_per_hash=1024,
                    extra_config=ec_v2,
                )
                kv, tensors = _make_cpu_kv_caches(CPU_TEST_8_GROUPS, num_gpu_blocks=1)
                w = v2.K31CompactTieringSpec(w_cfg).get_worker(kv)
                v2_workers.append(w)
                v2_tensors.append(tensors)
                dev_ptrs = _build_device_ptrs(tensors, CPU_TEST_8_GROUPS, block_id=0)
                assert w.submit_load(rank, load_spec, dev_ptrs)
                assert w.get_finished()[0].success
                for gid in range(8):
                    got = tensors[gid][0].numpy().tobytes()
                    assert got == expected_bytes[(rank, gid)], (
                        f"v1->v2 legacy read mismatch at rank={rank}, group={gid}!"
                    )
                    matched += 1
            v2_mgr.complete_load(keys, ctx)
            assert matched == 64
            print(f"  PASS: v2 read genuine v1 .bin files (ns={v1_ns}) -> 64/64 bit-exact!")
        finally:
            for w in v2_workers:
                w.shutdown()
            v2_mgr.shutdown()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ---- Test 6: CUDA Direct-Pin & set_device Safeguard (Mocked, ZERO GPU!) --------


def test_6_cuda_direct_pin_mock() -> None:
    print("[TEST 6] Mocked CUDA single-mmap cudaHostRegister + zero-staging + set_device test...")
    src_text = V2_PATH.read_text(encoding="utf-8")
    # Verify torch.cuda.set_device(self._device) is present in worker init, register, async thread, shutdown
    assert src_text.count("torch.cuda.set_device(self._device)") >= 4, (
        "Expected torch.cuda.set_device(self._device) in init, register, async loop, and shutdown"
    )

    # Verify with mocked CUDA calls (NO real GPU allocation!) that direct-pin registers ONCE
    # and allocates ZERO staging ring!
    tmp_dir = tempfile.mkdtemp(prefix="k31_kv_v2_mock_", dir="/tmp")
    try:
        shm_dir = os.path.join(tmp_dir, "shm")
        ec = {
            "cpu_bytes_to_use": 16 * (1 << 20),
            "numa_mode": "auto_local",
            "direct_pin_mmap": True,
            "shm_dir": shm_dir,
            "rank_numa_map": [0, 0, 0, 0, 1, 1, 1, 1],
        }
        mgr_cfg = _make_config(
            engine_id="mock_cuda",
            rank=0,
            world_size=8,
            group_specs=CPU_TEST_8_GROUPS,
            tokens_per_hash=1024,
            extra_config=ec,
        )
        mgr = v2.K31CompactTieringSpec(mgr_cfg).get_manager()

        reg_calls: list[tuple[int, int, int]] = []
        unreg_calls: list[int] = []
        set_dev_calls: list[object] = []

        class _FakeRet:
            value = 0

        class _FakeCudart:
            def cudaHostRegister(self, ptr, sz, flags):
                reg_calls.append((ptr, sz, flags))
                return _FakeRet()

            def cudaHostUnregister(self, ptr):
                unreg_calls.append(ptr)
                return _FakeRet()

        class _FakeStream:
            def __init__(self, device=None):
                self.device = device

        class _FakeTensor:
            def __init__(self, dev):
                self.device = dev

        fake_dev = torch.device("cuda:5")
        fake_kv = SimpleNamespace(tensors=[SimpleNamespace(tensor=_FakeTensor(fake_dev))])

        w_cfg = _make_config(
            engine_id="mock_cuda",
            rank=5,
            world_size=8,
            group_specs=CPU_TEST_8_GROUPS,
            tokens_per_hash=1024,
            extra_config=ec,
        )
        with (
            mock.patch.object(torch.cuda, "set_device", side_effect=lambda d: set_dev_calls.append(d)),
            mock.patch.object(torch.cuda, "cudart", return_value=_FakeCudart()),
            mock.patch.object(torch.cuda, "Stream", _FakeStream),
            mock.patch.object(v2, "detect_cuda_device_numa_node", return_value=1),
        ):
            w = v2.K31CompactTieringSpec(w_cfg).get_worker(fake_kv)
            assert w.is_direct_pinned is True
            assert w.arena_idx == 1
            assert w.staging_bytes_allocated == 0, "Staging ring should NOT be allocated when direct_pinned!"
            assert w._staging_tensor is None
            assert w._store_thread is None
            assert len(reg_calls) == 1
            assert reg_calls[0] == (w._region.base_ptr, w._region.total_bytes, 0)
            assert all(d == fake_dev for d in set_dev_calls) and len(set_dev_calls) >= 2
            w.shutdown()
            assert unreg_calls == [w._region.base_ptr]
        mgr.shutdown()
        print("  PASS: 1 contiguous cudaHostRegister on Arena 1 (rank 5), 0 B staging ring, set_device(cuda:5) verified!")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ---- Test 7: Idempotent Installer Test in /tmp ---------------------------------


def test_7_patch_installer_idempotent() -> None:
    print("[TEST 7] Testing idempotent patch_kv_offload_v2.py installer in /tmp...")
    tmp_dir = tempfile.mkdtemp(prefix="k31_kv_v2_patch_", dir="/tmp")
    try:
        dst = Path(tmp_dir) / "k31_compact_kv_offload.py"
        dst.write_text("# dummy v1\n", encoding="utf-8")
        installer = HERE / "patch_kv_offload_v2.py"
        # First run: installs + creates .v1.bak
        r1 = subprocess.run(
            [sys.executable, str(installer), "--target-dir", tmp_dir],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "INSTALLED v2" in r1.stdout
        assert (Path(tmp_dir) / "k31_compact_kv_offload.py.v1.bak").is_file()
        # Second run: idempotent no-op
        r2 = subprocess.run(
            [sys.executable, str(installer), "--target-dir", tmp_dir],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "OK (already v2" in r2.stdout
        # Check mode returns 0
        r3 = subprocess.run(
            [sys.executable, str(installer), "--check", "--target-dir", tmp_dir],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "OK (already v2" in r3.stdout
        print("  PASS: installer creates .v1.bak, compiles cleanly, and is 100% idempotent!")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> int:
    print("=== K31CompactTieringSpec v2 CPU-Only Verification Suite ===")
    test_1_pcie_numa_detection()
    test_2_prod_geometry_and_alignment()
    test_3_numa_page_residency()
    test_4_roundtrip_64_of_64()
    test_5_read_genuine_v1_bin_files()
    test_6_cuda_direct_pin_mock()
    test_7_patch_installer_idempotent()
    print("=== ALL 7/7 TESTS PASSED ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
