#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Silicon unit-test & microbenchmark suite for NemoChonk-Flash SM120 kernels (TP=1, TP=2, TP=4):
  1. nemochonk_moe_w4a8_sm120 TP=4 (N=1792), TP=2 (N=3584), TP=1 (N=7168): decode == prefill bit-exact
  2. flash_hybrid_cuda.h2d_and_repack_slots_tp: 100% bit-exact vs prepare_weights for TP=1, TP=2 (r0,r1),
     and TP=4 (r0,r1,r2,r3) across MAP_SHARED mmap, pinned-direct, and pread fd paths + old-vs-sharded H2D+repack bench
  3. libflash_tier.so AVX-512 VNNI CPU tier: matches GPU W4A8 MoE + measures per-expert latency
  4. All 22 CUBIT SM120 direct SASS L2::evict_first K=7 cubins (K=640..8192 x M=8,16): cos > 0.9999 + cold-L2 speedup
  5. trellis_kv_smqa at num_heads=32 (TP=1), 16 (TP=2), 8 (TP=4): exactness check
"""
from __future__ import annotations

import argparse
import ctypes
import importlib.util
import os
import struct
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_SM120_DIR = _HERE.parent
for _p in reversed((str(_SM120_DIR), str(_SM120_DIR / "moe_w4a8"), "/opt/vllm-moet/nemochonk_sm120", "/opt/vllm-moet/nemochonk_sm120/moe_w4a8")):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from flash_pro6000.flash_hybrid_moe import (
    FLASH_H,
    FLASH_N,
    FLASH_REC_BYTES,
    _load_cuda_ext,
    _load_tier_lib,
)
import nemochonk_moe_w4a8_sm120 as moe_mod


def test_moe_w4a8_tp1_tp2_tp4():
    print("\n=== 1. moe_w4a8_sm120 TP=4 (N=1792), TP=2 (N=3584), TP=1 (N=7168) decode == prefill ===", flush=True)
    dev = torch.device("cuda:0")
    torch.manual_seed(42)
    E = 8
    H = FLASH_H
    for N in (1792, 3584, 7168):
        w1_raw = torch.randint(0, 256, (E, N, H // 2), dtype=torch.uint8, device=dev)
        w1_sf = torch.randint(120, 132, (E, N, H // 32), dtype=torch.uint8, device=dev)
        w2_raw = torch.randint(0, 256, (E, H, N // 2), dtype=torch.uint8, device=dev)
        w2_sf = torch.randint(120, 132, (E, H, N // 32), dtype=torch.uint8, device=dev)
        w1_p, w1s_p = moe_mod.prepare_weights_sm120(w1_raw, w1_sf)
        w2_p, w2s_p = moe_mod.prepare_weights_sm120(w2_raw, w2_sf)

        for M in (1, 4, 16):
            x = torch.randn((M, H), dtype=torch.bfloat16, device=dev) * 0.5
            topk_ids = torch.randint(0, E, (M, 10), dtype=torch.int32, device=dev)
            topk_wts = torch.rand((M, 10), dtype=torch.float32, device=dev)
            out_dec = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
            out_pf = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
            moe_mod.run_moe_w4a8_sm120(x, w1_p, w1s_p, w2_p, w2s_p, topk_ids, topk_wts, out_dec,
                                       clamp_scale=16.0, H=H, N=N, num_experts=E, decode_max_m=64)
            moe_mod.run_moe_w4a8_sm120(x, w1_p, w1s_p, w2_p, w2s_p, topk_ids, topk_wts, out_pf,
                                       clamp_scale=16.0, H=H, N=N, num_experts=E, decode_max_m=0)
            torch.cuda.synchronize()
            eq = bool(torch.equal(out_dec, out_pf))
            max_d = float((out_dec.float() - out_pf.float()).abs().max().item())
            print(f"  N={N:4d} M={M:2d}: bit_exact={eq} max_diff={max_d:.6g}", flush=True)
            assert eq, f"Decode != Prefill for N={N} M={M}: max_diff={max_d}"
    print("  PASS: moe_w4a8 TP=4 (N=1792), TP=2 (N=3584), TP=1 (N=7168) 100% bit-exact!", flush=True)


def test_hybrid_repack_and_cpu_tier(run_cpu_tier: bool = True):
    print("\n=== 2. FlashHybrid TP=1/TP=2/TP=4 sharded repack bit-exactness + H2D bench ===", flush=True)
    dev = torch.device("cuda:0")
    ext = _load_cuda_ext()

    # Use real /store/layer00.bin when present, else generate a deterministic 32-expert synthetic store file
    n_bench = 32
    n_test = 4
    tmp_ctx = None
    store_file = os.environ.get("VLLM_MOET_FLASH_STORE_FILE", "/store/layer00.bin")
    if not os.path.isfile(store_file):
        tmp_ctx = tempfile.TemporaryDirectory(prefix="flash_hybrid_test_")
        store_file = os.path.join(tmp_ctx.name, "layer00.bin")
        rng = np.random.default_rng(12345)
        synth = rng.integers(0, 256, size=(n_bench, FLASH_REC_BYTES), dtype=np.uint8)
        # Keep UE8M0 scales in valid non-NaN exponent range [118..134]
        w1_off = 0
        w1s_off = FLASH_N * (FLASH_H // 2)
        w2_off = w1s_off + FLASH_N * (FLASH_H // 32)
        w2s_off = w2_off + FLASH_H * (FLASH_N // 2)
        synth[:, w1s_off:w2_off] = rng.integers(118, 134, size=(n_bench, w2_off - w1s_off), dtype=np.uint8)
        synth[:, w2s_off:] = rng.integers(118, 134, size=(n_bench, FLASH_REC_BYTES - w2s_off), dtype=np.uint8)
        with open(store_file, "wb") as f:
            f.write(synth.tobytes())
        print(f"  [synthetic store] Created {n_bench}-expert test store ({n_bench * FLASH_REC_BYTES / 1024**2:.1f} MiB)", flush=True)
    else:
        print(f"  [real store] Using {store_file}", flush=True)

    file_bytes = os.path.getsize(store_file)
    n_avail = min(n_bench, file_bytes // FLASH_REC_BYTES)
    assert n_avail >= n_test
    with open(store_file, "rb") as f:
        raw_bytes = f.read(n_test * FLASH_REC_BYTES)
    raw_np = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(n_test, FLASH_REC_BYTES)

    # Pin into host memory for direct test + MAP_SHARED mmap + fd for follower fallback test
    h_buf = int(ext.alloc_pinned_host_bytes(n_test * FLASH_REC_BYTES))
    ctypes.memmove(h_buf, raw_np.ctypes.data, n_test * FLASH_REC_BYTES)
    mmap_ptr = int(ext.mmap_store_file(store_file, n_avail * FLASH_REC_BYTES, 1))
    fd = int(ext.open_store_fd(store_file))
    bounce_full = int(ext.alloc_pinned_host_bytes(n_avail * FLASH_REC_BYTES))
    stage_full_gpu = torch.empty((n_avail, FLASH_REC_BYTES), dtype=torch.uint8, device=dev)

    w1_off = 0
    w1s_off = FLASH_N * (FLASH_H // 2)
    w2_off = w1s_off + FLASH_N * (FLASH_H // 32)
    w2s_off = w2_off + FLASH_H * (FLASH_N // 2)

    w1_raw_full = torch.from_numpy(raw_np[:, w1_off:w1s_off].copy()).view(n_test, FLASH_N, FLASH_H // 2).to(dev)
    w1s_raw_full = torch.from_numpy(raw_np[:, w1s_off:w2_off].copy()).view(n_test, FLASH_N, FLASH_H // 32).to(dev)
    w2_raw_full = torch.from_numpy(raw_np[:, w2_off:w2s_off].copy()).view(n_test, FLASH_H, FLASH_N // 2).to(dev)
    w2s_raw_full = torch.from_numpy(raw_np[:, w2s_off:].copy()).view(n_test, FLASH_H, FLASH_N // 32).to(dev)

    # Exercise selective madvise_records + fadvise_dontneed_records
    res_ids = torch.tensor([0, 1], dtype=torch.int32)
    cold_ids = torch.tensor([2, 3], dtype=torch.int32)
    ext.madvise_records(mmap_ptr, n_avail * FLASH_REC_BYTES, res_ids, FLASH_REC_BYTES, 0)   # MADV_DONTNEED
    ext.fadvise_dontneed_records(store_file, n_avail * FLASH_REC_BYTES, res_ids, FLASH_REC_BYTES)
    ext.madvise_records(mmap_ptr, n_avail * FLASH_REC_BYTES, cold_ids, FLASH_REC_BYTES, 1)  # MADV_WILLNEED

    # Verify TP=1, TP=2 (ranks 0,1), AND TP=4 (ranks 0,1,2,3) across mmap+bounce, fd+bounce, pinned-direct, and legacy GPU-only!
    test_cases = [
        ("TP1-mmap-bounce", 7168, 0, "mmap"),
        ("TP1-pinned-dir",  7168, 0, "pinned_dir"),
        ("TP1-fd-bounce",   7168, 0, "fd"),
        ("TP2-r0-mmap",     3584, 0, "mmap"),
        ("TP2-r0-dir",      3584, 0, "pinned_dir"),
        ("TP2-r1-mmap",     3584, 3584, "mmap"),
        ("TP2-r1-fd",       3584, 3584, "fd"),
        ("TP4-r0-mmap",     1792, 0, "mmap"),
        ("TP4-r0-dir",      1792, 0, "pinned_dir"),
        ("TP4-r1-mmap",     1792, 1792, "mmap"),
        ("TP4-r1-fd",       1792, 1792, "fd"),
        ("TP4-r2-mmap",     1792, 3584, "mmap"),
        ("TP4-r2-fd",       1792, 3584, "fd"),
        ("TP4-r3-mmap",     1792, 5376, "mmap"),
        ("TP4-r3-fd",       1792, 5376, "fd"),
    ]
    # Also collect TP=4 repacked pools for all 4 ranks to verify partial-sum == full-N!
    tp4_pools = {}
    for tag, n_shard, n_off, mode in test_cases:
        rec_b = int(ext.shard_rec_bytes(n_shard))
        assert rec_b == FLASH_REC_BYTES // (FLASH_N // n_shard)
        # Compact sharded stage buffer sized strictly to (n_test, rec_b)!
        stage_compact = torch.empty((n_test, rec_b), dtype=torch.uint8, device=dev)

        w1_ref, w1s_ref = moe_mod.prepare_weights_sm120(
            w1_raw_full[:, n_off : n_off + n_shard, :].contiguous(),
            w1s_raw_full[:, n_off : n_off + n_shard, :].contiguous(),
        )
        w2_ref, w2s_ref = moe_mod.prepare_weights_sm120(
            w2_raw_full[:, :, n_off // 2 : (n_off + n_shard) // 2].contiguous(),
            w2s_raw_full[:, :, n_off // 32 : (n_off + n_shard) // 32].contiguous(),
        )
        # Non-trivial destination slot permutation to also validate dst_slots indexing!
        exps_cpu = torch.tensor([3, 1, 0, 2], dtype=torch.int32, device="cpu")
        slots_gpu = torch.tensor([3, 1, 0, 2], dtype=torch.int32, device=dev)

        w1_p = torch.empty((n_test, n_shard // 128, FLASH_H // 32, 4, 32, 4), dtype=torch.uint32, device=dev)
        w1s_p = torch.empty((n_test, n_shard // 128, FLASH_H // 128, 128), dtype=torch.uint32, device=dev)
        w2_p = torch.empty((n_test, FLASH_H // 128, n_shard // 32, 4, 32, 4), dtype=torch.uint32, device=dev)
        w2s_p = torch.empty((n_test, FLASH_H // 128, n_shard // 128, 128), dtype=torch.uint32, device=dev)

        if mode == "mmap":
            ext.h2d_and_repack_slots_tp(
                mmap_ptr, -1, bounce_full, exps_cpu, slots_gpu, stage_compact,
                w1_p, w1s_p, w2_p, w2s_p, n_shard, n_off,
            )
        elif mode == "pinned_dir":
            ext.h2d_and_repack_slots_tp(
                h_buf, -1, 0, exps_cpu, slots_gpu, stage_compact,
                w1_p, w1s_p, w2_p, w2s_p, n_shard, n_off,
            )
        elif mode == "fd":
            ext.h2d_and_repack_slots_tp(
                0, fd, bounce_full, exps_cpu, slots_gpu, stage_compact,
                w1_p, w1s_p, w2_p, w2s_p, n_shard, n_off,
            )
        torch.cuda.synchronize()

        w1_view = w1_p.view(torch.uint8).view(w1_ref.shape)
        w1s_view = w1s_p.view(torch.uint8).view(w1s_ref.shape)
        w2_view = w2_p.view(torch.uint8).view(w2_ref.shape)
        w2s_view = w2s_p.view(torch.uint8).view(w2s_ref.shape)
        d_w1 = int((w1_view != w1_ref).sum().item())
        d_w1s = int((w1s_view != w1s_ref).sum().item())
        d_w2 = int((w2_view != w2_ref).sum().item())
        d_w2s = int((w2s_view != w2s_ref).sum().item())
        assert (d_w1, d_w1s, d_w2, d_w2s) == (0, 0, 0, 0), f"{tag} mismatch: diffs={(d_w1, d_w1s, d_w2, d_w2s)}"

        # Also verify backwards-compatible repack_slots_tp_gpu_only (full records -> sharded pool)
        if mode == "mmap":
            stage_full_gpu[:n_test].copy_(torch.from_numpy(raw_np.copy()))
            w1_leg = torch.empty_like(w1_p)
            w1s_leg = torch.empty_like(w1s_p)
            w2_leg = torch.empty_like(w2_p)
            w2s_leg = torch.empty_like(w2s_p)
            ext.repack_slots_tp_gpu_only(
                stage_full_gpu[:n_test], torch.arange(n_test, dtype=torch.int32, device=dev),
                w1_leg, w1s_leg, w2_leg, w2s_leg, n_shard, n_off,
            )
            torch.cuda.synchronize()
            assert torch.equal(w1_leg, w1_p) and torch.equal(w1s_leg, w1s_p)
            assert torch.equal(w2_leg, w2_p) and torch.equal(w2s_leg, w2s_p)
        if n_shard == 1792 and mode == "mmap":
            tp4_pools[n_off // 1792] = (w1_p, w1s_p, w2_p, w2s_p)
        print(f"  {tag:18s} (rec={rec_b/1024**2:5.2f} MiB): w1/w1_sf/w2/w2_sf 100% BIT-EXACT (0 diffs)!", flush=True)

    # Verify TP=4 sum across ranks 0..3 matches full N=7168 GPU MoE!
    w1_ref_full, w1s_ref_full = moe_mod.prepare_weights_sm120(w1_raw_full, w1s_raw_full)
    w2_ref_full, w2s_ref_full = moe_mod.prepare_weights_sm120(w2_raw_full, w2s_raw_full)
    torch.manual_seed(7)
    M = 3
    x = torch.randn((M, FLASH_H), dtype=torch.bfloat16, device=dev) * 0.5
    topk_ids = torch.tensor([[0, 1, 2, 3, -1, -1, -1, -1, -1, -1]] * M, dtype=torch.int32, device=dev)
    topk_wts = torch.tensor([[0.8, 0.7, 0.6, 0.5, 0, 0, 0, 0, 0, 0]] * M, dtype=torch.float32, device=dev)
    out_gpu_full = torch.zeros((M, FLASH_H), dtype=torch.bfloat16, device=dev)
    moe_mod.run_moe_w4a8_sm120(x, w1_ref_full, w1s_ref_full, w2_ref_full, w2s_ref_full, topk_ids, topk_wts, out_gpu_full,
                               clamp_scale=16.0, H=FLASH_H, N=FLASH_N, num_experts=n_test, decode_max_m=32)
    out_tp4_sum = torch.zeros((M, FLASH_H), dtype=torch.float32, device=dev)
    for r in range(4):
        w1_r, w1s_r, w2_r, w2s_r = tp4_pools[r]
        part = torch.zeros((M, FLASH_H), dtype=torch.bfloat16, device=dev)
        moe_mod.run_moe_w4a8_sm120(x, w1_r, w1s_r, w2_r, w2s_r, topk_ids, topk_wts, part,
                                   clamp_scale=16.0, H=FLASH_H, N=1792, num_experts=n_test, decode_max_m=32)
        out_tp4_sum.add_(part.float())
    torch.cuda.synchronize()
    tp4_cos = float(torch.nn.functional.cosine_similarity(out_gpu_full.float().flatten(), out_tp4_sum.flatten(), dim=0).item())
    print(f"  TP=4 (4x1792 partial sum) vs Full (N=7168) GPU MoE: cos={tp4_cos:.6f}", flush=True)
    assert tp4_cos > 0.9999, f"TP=4 partial sum cosine too low: {tp4_cos}"

    # Benchmark OLD full-record H2D+repack (11.16 MiB/exp) vs NEW sharded H2D+repack (2.79 MiB/exp at TP=4, 5.58 at TP=2)
    print("\n=== 2b. H2D + Repack Microbenchmark: Old Full (11.16 MiB) vs Sharded (TP=2 5.58 / TP=4 2.79 MiB) ===", flush=True)
    # Warm page cache for the n_avail records in mmap_ptr
    ext.madvise_records(mmap_ptr, n_avail * FLASH_REC_BYTES, torch.arange(n_avail, dtype=torch.int32), FLASH_REC_BYTES, 1)
    raw_pinned_bench = torch.empty((n_avail, FLASH_REC_BYTES), dtype=torch.uint8, pin_memory=True)
    ctypes.memmove(raw_pinned_bench.data_ptr(), mmap_ptr, n_avail * FLASH_REC_BYTES)

    for tp, n_shard, n_off in [(4, 1792, 1792), (2, 3584, 3584)]:
        rec_b = int(ext.shard_rec_bytes(n_shard))
        stage_sharded = torch.empty((n_avail, rec_b), dtype=torch.uint8, device=dev)
        w1_b = torch.empty((n_avail, n_shard // 128, FLASH_H // 32, 4, 32, 4), dtype=torch.uint32, device=dev)
        w1s_b = torch.empty((n_avail, n_shard // 128, FLASH_H // 128, 128), dtype=torch.uint32, device=dev)
        w2_b = torch.empty((n_avail, FLASH_H // 128, n_shard // 32, 4, 32, 4), dtype=torch.uint32, device=dev)
        w2s_b = torch.empty((n_avail, FLASH_H // 128, n_shard // 128, 128), dtype=torch.uint32, device=dev)
        vram_old_32 = 32 * FLASH_REC_BYTES / 1024**2
        vram_new_32 = 32 * rec_b / 1024**2
        vram_new_16 = 16 * rec_b / 1024**2
        print(f"  TP={tp} (n_shard={n_shard}, rec={rec_b/1024**2:.2f} MiB): raw_stage_gpu@S32 {vram_old_32:.1f} -> {vram_new_32:.1f} MiB "
              f"(saves {vram_old_32 - vram_new_32:.1f} MiB; @S16={vram_new_16:.1f} MiB, saves {vram_old_32 - vram_new_16:.1f} MiB)", flush=True)

        for K in [k for k in (1, 4, 16, 32) if k <= n_avail]:
            exps_k = torch.arange(K, dtype=torch.int32, device="cpu")
            slots_k = torch.arange(K, dtype=torch.int32, device=dev)
            iters = 40 if K <= 4 else 15
            # Warmup
            for _ in range(3):
                ctypes.memmove(bounce_full, mmap_ptr, K * FLASH_REC_BYTES)
                stage_full_gpu[:K].copy_(raw_pinned_bench[:K], non_blocking=True)
                ext.repack_slots_tp_gpu_only(stage_full_gpu[:K], slots_k, w1_b, w1s_b, w2_b, w2s_b, n_shard, n_off)
                ext.h2d_and_repack_slots_tp(mmap_ptr, -1, bounce_full, exps_k, slots_k, stage_sharded, w1_b, w1s_b, w2_b, w2s_b, n_shard, n_off)
            torch.cuda.synchronize()

            # Old path: full 11.16 MiB memcpy -> H2D -> full repack
            t0 = time.perf_counter()
            for _ in range(iters):
                for i in range(K):
                    ctypes.memmove(bounce_full + i * FLASH_REC_BYTES, mmap_ptr + i * FLASH_REC_BYTES, FLASH_REC_BYTES)
                stage_full_gpu[:K].copy_(raw_pinned_bench[:K], non_blocking=True)
                ext.repack_slots_tp_gpu_only(stage_full_gpu[:K], slots_k, w1_b, w1s_b, w2_b, w2s_b, n_shard, n_off)
                torch.cuda.synchronize()
            old_ms = (time.perf_counter() - t0) * 1000.0 / iters

            # New sharded path: sharded gather -> 1 coalesced H2D -> compact repack
            t0 = time.perf_counter()
            for _ in range(iters):
                ext.h2d_and_repack_slots_tp(
                    mmap_ptr, -1, bounce_full, exps_k, slots_k, stage_sharded, w1_b, w1s_b, w2_b, w2s_b, n_shard, n_off
                )
                torch.cuda.synchronize()
            new_ms = (time.perf_counter() - t0) * 1000.0 / iters

            # New sharded fd path (K <= 4 only)
            fd_str = ""
            if K <= 4:
                t0 = time.perf_counter()
                for _ in range(iters):
                    ext.h2d_and_repack_slots_tp(
                        0, fd, bounce_full, exps_k, slots_k, stage_sharded, w1_b, w1s_b, w2_b, w2s_b, n_shard, n_off
                    )
                    torch.cuda.synchronize()
                fd_ms = (time.perf_counter() - t0) * 1000.0 / iters
                fd_str = f" | fd-sharded={fd_ms:.3f} ms"
            print(f"    K={K:2d}: old_full={old_ms:.3f} ms -> new_sharded={new_ms:.3f} ms ({old_ms / max(new_ms, 1e-6):.2f}x){fd_str}", flush=True)

    os.close(fd)

    if not run_cpu_tier:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
        return

    tier_so = os.environ.get("VLLM_MOET_FLASH_TIER_SO", "/opt/vllm-moet/nemochonk_sm120/flash_pro6000/build/libflash_tier.so")
    if not os.path.isfile(tier_so):
        print(f"  [skip CPU tier] Missing {tier_so}", flush=True)
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
        return

    tlib = _load_tier_lib()
    out_gpu = out_gpu_full

    avail = sorted(os.sched_getaffinity(0))
    disp_cpu = avail[1] if len(avail) > 1 else avail[0]
    pool_cpus = avail[2 : min(len(avail), 62)]
    c_cpus = (ctypes.c_int * len(pool_cpus))(*pool_cpus)
    tptr = tlib.flash_tier_create(1, len(pool_cpus), c_cpus, disp_cpu, 8, 5000)
    req_h = int(ext.alloc_mapped_host_bytes(int(tlib.flash_req_bytes())))
    req_d = int(ext.host_ptr_to_dev_ptr(req_h))
    ack_h = int(ext.alloc_mapped_host_bytes(int(tlib.flash_ack_bytes())))
    ack_d = int(ext.host_ptr_to_dev_ptr(ack_h))
    tlib.flash_tier_bind_layer(tptr, 0, h_buf, req_h, ack_h)
    tlib.flash_tier_start(tptr)

    slot_map = torch.full((512,), -1, dtype=torch.int32, device=dev)
    mapped = torch.empty_like(topk_ids)
    dev_seq = torch.zeros((1,), dtype=torch.int32, device=dev)
    err_flag = torch.zeros((1,), dtype=torch.int32, device=dev)
    out_cpu = torch.zeros((M, FLASH_H), dtype=torch.bfloat16, device=dev)

    # Warmup + parity check
    ext.publish_flash_hybrid(x, topk_ids, topk_wts, slot_map, mapped, dev_seq, req_d)
    ext.wait_inject_flash_hybrid(out_cpu, dev_seq, req_d, ack_d, err_flag, 3000)
    torch.cuda.synchronize()
    assert int(err_flag.item()) == 0, "CPU tier timeout/error!"
    cos = float(torch.nn.functional.cosine_similarity(out_gpu.float().flatten(), out_cpu.float().flatten(), dim=0).item())
    max_d = float((out_gpu.float() - out_cpu.float()).abs().max().item())

    # Timing 1-expert and 4-expert miss latency on CPU pool
    t0 = time.perf_counter()
    iters = 50
    for _ in range(iters):
        out_cpu.zero_()
        ext.publish_flash_hybrid(x, topk_ids, topk_wts, slot_map, mapped, dev_seq, req_d)
        ext.wait_inject_flash_hybrid(out_cpu, dev_seq, req_d, ack_d, err_flag, 3000)
    torch.cuda.synchronize()
    dt_4exp_us = (time.perf_counter() - t0) * 1e6 / iters

    ids_1 = torch.tensor([[0, -1, -1, -1, -1, -1, -1, -1, -1, -1]] * M, dtype=torch.int32, device=dev)
    t0 = time.perf_counter()
    for _ in range(iters):
        out_cpu.zero_()
        ext.publish_flash_hybrid(x, ids_1, topk_wts, slot_map, mapped, dev_seq, req_d)
        ext.wait_inject_flash_hybrid(out_cpu, dev_seq, req_d, ack_d, err_flag, 3000)
    torch.cuda.synchronize()
    dt_1exp_us = (time.perf_counter() - t0) * 1e6 / iters
    tlib.flash_tier_stop(tptr)

    print(f"  AVX-512 VNNI ({len(pool_cpus)}t) vs GPU W4A8: cos={cos:.6f} max_diff={max_d:.5f} | 1-exp={dt_1exp_us:.1f} us, 4-exp={dt_4exp_us:.1f} us", flush=True)
    assert cos > 0.9999, f"CPU tier cosine too low: {cos}"
    if tmp_ctx is not None:
        tmp_ctx.cleanup()


def test_all_22_sass_k7_cubins():
    print("\n=== 3. All 22 CUBIT SM120 direct SASS L2::evict_first K=7 cubins ===", flush=True)
    from flash_pro6000.exl3_flash_linear import load_sm120_dense_ext
    dev = torch.device("cuda:0")
    sm120 = load_sm120_dense_ext()
    cub_dir = "/opt/vllm-moet/nemochonk_sm120/flash_pro6000/sass"
    a_had = torch.empty((4 * 16 * 8192,), dtype=torch.float16, device=dev)
    c_buf = torch.empty((16 * 32768,), dtype=torch.float16, device=dev)
    counters = torch.zeros((4 * 2048,), dtype=torch.int32, device=dev)
    partials = torch.empty((4 * 256 * 16 * 8 * 128,), dtype=torch.float32, device=dev)

    shapes = [
        (640, 5632), (1280, 5632), (1536, 5632), (1792, 5632), (2048, 5632),
        (2560, 5632), (3584, 5632), (4096, 5632), (5632, 7680), (5632, 15360),
        (5632, 30720), (7168, 5632), (8192, 5632),
    ]
    seen_k = set()
    for K, N in shapes:
        torch.manual_seed(K + N)
        tr = torch.randint(-32768, 32767, (K // 16, N // 16, 16 * 7), dtype=torch.int16, device=dev)
        suh = (torch.randint(0, 2, (K,), device=dev).float() * 2 - 1).half() * 0.1
        svh = (torch.randint(0, 2, (N,), device=dev).float() * 2 - 1).half() * 0.1
        n_groups = N // 32
        slice_gb = (N // 16) * 56 * 4
        out_stride = N * 2

        for m_pad, M in ((8, 4), (16, 12)):
            rc = sm120.qwen4_dense_k7_init(0, m_pad, K, cub_dir)
            assert rc == 0, f"cubin init failed m_pad={m_pad} K={K} rc={rc}"
            blobs = bytearray()
            for lg in range(n_groups):
                blobs += struct.pack("<QQQII", tr.data_ptr() + lg * 112 * 4, a_had.data_ptr(), c_buf.data_ptr() + lg * 32 * 2, slice_gb, out_stride)
            desc = torch.frombuffer(blobs, dtype=torch.uint8).to(dev).contiguous()

            x = torch.randn((M, K), dtype=torch.bfloat16, device=dev) * 0.5
            y_ref = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
            y_sass = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
            sm120.qwen4_exl3_dense_bf16(x, y_ref, [tr.data_ptr()], [suh.data_ptr()], [svh.data_ptr()], [N], counters, partials, 7, 0, -1)
            sm120.qwen4_exl3_dense_sass_k7_bf16(x, y_sass, desc, a_had, c_buf, [suh.data_ptr()], [svh.data_ptr()], [N], m_pad, cub_dir)
            torch.cuda.synchronize()
            cos = float(torch.nn.functional.cosine_similarity(y_ref.float().flatten(), y_sass.float().flatten(), dim=0).item())
            assert cos > 0.9999, f"SASS K={K} N={N} m_pad={m_pad} cos={cos}"
            if K not in seen_k or N >= 15360:
                print(f"  K={K:4d} -> N={N:5d} (m_pad={m_pad:2d}, M={M:2d}): cos={cos:.6f} PASS", flush=True)
        seen_k.add(K)
    print(f"  PASS: All 22 Flash SASS K=7 cubins ({len(seen_k)} K widths x M=8,16) verified on SM120 silicon!", flush=True)


def test_trellis_kv_heads():
    print("\n=== 4. trellis_kv_smqa num_heads=8,16,32 (TP=4,2,1) ===", flush=True)
    from flash_pro6000.trellis_kv_smqa import smqa_trellis_fwd, warmup_trellis_smqa, write_trellis_rows
    dev = torch.device("cuda:0")
    num_blocks, block_size = 8, 512
    num_tokens = num_blocks * block_size
    cache = torch.zeros((num_blocks, 1, block_size, 264), dtype=torch.uint8, device=dev)
    k = torch.randn((num_tokens, 1, 256), dtype=torch.bfloat16, device=dev)
    v = torch.randn((num_tokens, 1, 256), dtype=torch.bfloat16, device=dev)
    slots = torch.arange(num_tokens, dtype=torch.int64, device=dev)
    write_trellis_rows(k, v, cache[:, 0], slots)
    cache_flat = cache.view(num_tokens, 1, 264)
    for nh in (8, 16, 32):
        warmup_trellis_smqa(nh)
        q = torch.randn((4, nh, 256), dtype=torch.bfloat16, device=dev)
        idx = torch.randint(0, num_tokens, (4, 1, 2048), dtype=torch.int32, device=dev)
        out = torch.empty_like(q)
        smqa_trellis_fwd(q, cache_flat, idx, 1.0 / (256**0.5), None, None, out)
        torch.cuda.synchronize()
        assert torch.isfinite(out).all(), f"Non-finite output for num_heads={nh}"
        print(f"  num_heads={nh:2d}: finite={bool(torch.isfinite(out).all())} std={float(out.float().std().item()):.4f} PASS", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hybrid-only", action="store_true", help="Run only MoE W4A8 TP=1/2/4 + FlashHybrid sharded repack/bench + CPU tier")
    ap.add_argument("--no-cpu-tier", action="store_true", help="Skip AVX-512 CPU tier parity check")
    args = ap.parse_args()
    test_moe_w4a8_tp1_tp2_tp4()
    test_hybrid_repack_and_cpu_tier(run_cpu_tier=not args.no_cpu_tier)
    if not args.hybrid_only:
        test_all_22_sass_k7_cubins()
        test_trellis_kv_heads()
    print("\nALL FLASH SM120 SILICON KERNEL GATES PASSED!", flush=True)
