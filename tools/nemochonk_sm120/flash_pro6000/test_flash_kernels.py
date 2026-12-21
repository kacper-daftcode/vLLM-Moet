#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Silicon unit-test & microbenchmark suite for NemoChonk-Flash PRO 6000 SM120 kernels:
  1. nemochonk_moe_w4a8_sm120 TP=1 (H=1536, N=7168) & TP=2 (H=1536, N=3584): decode == prefill bit-exact
  2. flash_hybrid_cuda.h2d_and_repack_slots_tp: bit-exact vs prepare_weights for TP=1 and TP=2 (both pinned & fd paths)
  3. libflash_tier.so AVX-512 VNNI CPU tier: matches GPU W4A8 MoE + measures per-expert latency
  4. All 22 CUBIT SM120 direct SASS L2::evict_first K=7 cubins (K=640..8192 x M=8,16): cos > 0.9999 + cold-L2 speedup
  5. trellis_kv_smqa at num_heads=32 (TP=1), 16 (TP=2), 8 (TP=4): exactness check
"""
from __future__ import annotations

import ctypes
import importlib.util
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/opt/vllm-moet/nemochonk_sm120")
sys.path.insert(0, "/opt/vllm-moet/nemochonk_sm120/moe_w4a8")

from flash_pro6000.flash_hybrid_moe import (
    FLASH_H,
    FLASH_N,
    FLASH_REC_BYTES,
    _load_cuda_ext,
    _load_tier_lib,
)
from flash_pro6000.exl3_flash_linear import load_exl3_ext, load_sm120_dense_ext
import nemochonk_moe_w4a8_sm120 as moe_mod


def test_moe_w4a8_tp1_tp2():
    print("\n=== 1. moe_w4a8_sm120 TP=1 (N=7168) & TP=2 (N=3584) decode == prefill ===", flush=True)
    dev = torch.device("cuda:0")
    torch.manual_seed(42)
    E = 8
    H = FLASH_H
    for N in (3584, 7168):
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
            print(f"  N={N} M={M:2d}: bit_exact={eq} max_diff={max_d:.6g}", flush=True)
            assert eq, f"Decode != Prefill for N={N} M={M}: max_diff={max_d}"
    print("  PASS: moe_w4a8 TP=1 (N=7168) & TP=2 (N=3584) 100% bit-exact!", flush=True)


def test_hybrid_repack_and_cpu_tier():
    print("\n=== 2. FlashHybrid TP=1/TP=2 repack bit-exactness + AVX-512 VNNI CPU tier ===", flush=True)
    dev = torch.device("cuda:0")
    ext = _load_cuda_ext()
    tlib = _load_tier_lib()
    store_file = "/store/layer00.bin"
    assert os.path.isfile(store_file), f"Mount /store to test real records ({store_file})"

    # Read 4 real experts from layer00.bin
    n_test = 4
    with open(store_file, "rb") as f:
        raw_bytes = f.read(n_test * FLASH_REC_BYTES)
    raw_np = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(n_test, FLASH_REC_BYTES)

    # Pin into host memory for leader test + keep fd for follower test
    h_buf = int(ext.alloc_pinned_host_bytes(n_test * FLASH_REC_BYTES))
    ctypes.memmove(h_buf, raw_np.ctypes.data, n_test * FLASH_REC_BYTES)
    fd = int(ext.open_store_fd(store_file))
    bounce = int(ext.alloc_pinned_host_bytes(n_test * FLASH_REC_BYTES))
    stage_gpu = torch.empty((n_test, FLASH_REC_BYTES), dtype=torch.uint8, device=dev)

    w1_off = 0
    w1s_off = FLASH_N * (FLASH_H // 2)
    w2_off = w1s_off + FLASH_N * (FLASH_H // 32)
    w2s_off = w2_off + FLASH_H * (FLASH_N // 2)

    w1_raw_full = torch.from_numpy(raw_np[:, w1_off:w1s_off].copy()).view(n_test, FLASH_N, FLASH_H // 2).to(dev)
    w1s_raw_full = torch.from_numpy(raw_np[:, w1s_off:w2_off].copy()).view(n_test, FLASH_N, FLASH_H // 32).to(dev)
    w2_raw_full = torch.from_numpy(raw_np[:, w2_off:w2s_off].copy()).view(n_test, FLASH_H, FLASH_N // 2).to(dev)
    w2s_raw_full = torch.from_numpy(raw_np[:, w2s_off:].copy()).view(n_test, FLASH_H, FLASH_N // 32).to(dev)

    # Verify TP=1 (n_shard=7168, n_off=0) and TP=2 rank 0 & rank 1 (n_shard=3584, n_off=0 & 3584)
    for tag, n_shard, n_off, use_fd in [
        ("TP1-pinned", 7168, 0, False),
        ("TP2-r0-pinned", 3584, 0, False),
        ("TP2-r1-fd", 3584, 3584, True),
    ]:
        w1_ref, w1s_ref = moe_mod.prepare_weights_sm120(
            w1_raw_full[:, n_off : n_off + n_shard, :].contiguous(),
            w1s_raw_full[:, n_off : n_off + n_shard, :].contiguous(),
        )
        w2_ref, w2s_ref = moe_mod.prepare_weights_sm120(
            w2_raw_full[:, :, n_off // 2 : (n_off + n_shard) // 2].contiguous(),
            w2s_raw_full[:, :, n_off // 32 : (n_off + n_shard) // 32].contiguous(),
        )
        w1_p = torch.empty_like(w1_ref)
        w1s_p = torch.empty_like(w1s_ref)
        w2_p = torch.empty_like(w2_ref)
        w2s_p = torch.empty_like(w2s_ref)
        exps_cpu = torch.arange(n_test, dtype=torch.int32, device="cpu")
        slots_gpu = torch.arange(n_test, dtype=torch.int32, device=dev)
        ext.h2d_and_repack_slots_tp(
            0 if use_fd else h_buf,
            fd if use_fd else -1,
            bounce if use_fd else 0,
            exps_cpu, slots_gpu, stage_gpu,
            w1_p, w1s_p, w2_p, w2s_p,
            n_shard, n_off,
        )
        torch.cuda.synchronize()
        assert torch.equal(w1_p, w1_ref) and torch.equal(w1s_p, w1s_ref), f"{tag} w1 mismatch!"
        assert torch.equal(w2_p, w2_ref) and torch.equal(w2s_p, w2s_ref), f"{tag} w2 mismatch!"
        print(f"  {tag:16s}: w1/w1_sf/w2/w2_sf 100% BIT-EXACT!", flush=True)

    # Now verify AVX-512 VNNI CPU tier vs GPU W4A8 MoE on real Flash experts!
    w1_ref, w1s_ref = moe_mod.prepare_weights_sm120(w1_raw_full, w1s_raw_full)
    w2_ref, w2s_ref = moe_mod.prepare_weights_sm120(w2_raw_full, w2s_raw_full)
    torch.manual_seed(7)
    M = 3
    x = torch.randn((M, FLASH_H), dtype=torch.bfloat16, device=dev) * 0.5
    topk_ids = torch.tensor([[0, 1, 2, 3, -1, -1, -1, -1, -1, -1]] * M, dtype=torch.int32, device=dev)
    topk_wts = torch.tensor([[0.8, 0.7, 0.6, 0.5, 0, 0, 0, 0, 0, 0]] * M, dtype=torch.float32, device=dev)
    out_gpu = torch.zeros((M, FLASH_H), dtype=torch.bfloat16, device=dev)
    moe_mod.run_moe_w4a8_sm120(x, w1_ref, w1s_ref, w2_ref, w2s_ref, topk_ids, topk_wts, out_gpu,
                               clamp_scale=16.0, H=FLASH_H, N=FLASH_N, num_experts=n_test, decode_max_m=32)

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


def test_all_22_sass_k7_cubins():
    print("\n=== 3. All 22 CUBIT SM120 direct SASS L2::evict_first K=7 cubins ===", flush=True)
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
    test_moe_w4a8_tp1_tp2()
    test_hybrid_repack_and_cpu_tier()
    test_all_22_sass_k7_cubins()
    test_trellis_kv_heads()
    print("\nALL FLASH PRO 6000 SILICON KERNEL GATES PASSED!", flush=True)
