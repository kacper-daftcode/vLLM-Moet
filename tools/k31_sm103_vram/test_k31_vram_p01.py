#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""1-GPU NVIDIA B300 (sm_103a) Verification & Microbenchmark Suite for K3.1 Phase 0+1 VRAM.

Run inside `vllm-moet-b300:k31-266e88c0-r5.2.4-vram` on dedicated GPU 2 ONLY:
  docker run --rm --gpus '"device=2"' \
    -v /root/work/vLLM-Moet-wt-k31-p01/tools/k31_sm103_vram:/tests:ro \
    --entrypoint python3 vllm-moet-b300:k31-266e88c0-r5.2.4-vram \
    -B /tests/test_k31_vram_p01.py

Covers:
  1. S1 — Scoped allocator max_split_size_mb=20 + expandable_segments:True + empty_cache reclaim.
  2. S5 — Exact numerical parity of TP8-sharded gate / routed_down / routed_up + pack_front dedup
          across decode (T=1, 8) and prefill (T=512).
  3. S6 — 100% BIT-EXACT (max_abs_diff == 0.0) 4-bit UE8M0 scale LUT in:
          (a) Triton pack/unpack kernel + bandwidth benchmark,
          (b) REAL CuTeDSL `PersistentExperts` (PRMT.B32 + LOP3 0xD8) across ALL batch regimes
              B = 1, 2, 4, 8, 16, 64, 128 + `check_residency` + latency microbenchmark,
          (c) REAL closed FlashInfer `trtllm_fp4_block_scale_moe` (prefill T=512) with shared
              110.25 MiB unpack scratch buffer.
  4. KV-2 — REAL B300 execution & numerical check of `nvfp4_ds_mla` (`concat_and_cache_nvfp4_ds_mla`
            + FlashInfer `prims_ts` `nvfp4.fp8rope`) and `dsa_indexer_mxfp4` (`mxfp4_k_norm_quant_insert`
            + `mxfp4_q_quant`) + exact unified BLHNC block-size capacity accounting.
"""
from __future__ import annotations

import gc
import math
import os
import sys
import types
from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F


def bench_cuda_us(fn, warmup=10, iters=50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000.0 / iters


# =============================================================================
# Test 1: S1 Allocator Fragmentation Fix
# =============================================================================
def test_s1_allocator() -> None:
    print("\n=== [Test 1] S1: Allocator Fragmentation Fix ===", flush=True)
    from vllm.v1.worker.gpu_worker import Worker

    assert Worker._k31_vram_s1_enabled() is True
    get_settings = torch._C._accelerator_getAllocatorSettings
    orig = get_settings()
    print(f"  Initial allocator settings: {orig!r}", flush=True)
    assert "expandable_segments:True" in orig, f"Expected expandable_segments:True, got {orig!r}"

    # Simulate _scoped_allocator_max_split(20) around large transient workspaces + tiny persistent allocs
    @contextmanager
    def scoped_split(mb: int):
        prev = get_settings()
        pfx = prev.strip().rstrip(",")
        s = f"{pfx},max_split_size_mb:{mb}" if pfx else f"max_split_size_mb:{mb}"
        torch._C._accelerator_setAllocatorSettings(s)
        try:
            yield
        finally:
            torch._C._accelerator_setAllocatorSettings(prev)

    gc.collect()
    torch.cuda.empty_cache()
    base_res = torch.cuda.memory_reserved()

    persistent_small = []
    with scoped_split(20):
        assert "max_split_size_mb:20" in get_settings()
        # Simulate growing MoE/prefill workspaces (256 MiB -> 512 MiB -> 1 GiB) interleaved with tiny persistent tensors
        for mb in (256, 512, 1024, 512):
            big = torch.empty((mb * 1024 * 1024,), dtype=torch.uint8, device="cuda")
            persistent_small.append(torch.ones((1024,), dtype=torch.float32, device="cuda"))
            del big
    assert get_settings() == orig

    gc.collect()
    torch.cuda.empty_cache()
    after_res = torch.cuda.memory_reserved()
    delta_mib = (after_res - base_res) / (1024**2)
    print(
        f"  Reserved delta after 1 GiB transient + tiny persistent + empty_cache: {delta_mib:.2f} MiB",
        flush=True,
    )
    assert delta_mib < 64.0, f"Fragmentation leak detected: {delta_mib:.2f} MiB pinned!"
    del persistent_small
    gc.collect()
    torch.cuda.empty_cache()
    print("  [PASS] S1 allocator guard + reclaim verified!", flush=True)


# =============================================================================
# Test 2: S5 Lossless TP8 Sharding of gate, routed_down, routed_up + pack_front Dedup
# =============================================================================
def test_s5_sharding_and_pack_front() -> None:
    print("\n=== [Test 2] S5: Lossless TP8 Sharding & pack_front Dedup ===", flush=True)
    from vllm.models.kimi_k3.nvidia.specialized_decode.runtime.providers import pack_front

    torch.manual_seed(42)
    dev = torch.device("cuda")
    tp = 8
    H, L, E = 7168, 3584, 896

    # Full reference weights (BF16, Xavier-scaled so output std ~ O(1))
    w_gate = torch.randn((E, H), dtype=torch.bfloat16, device=dev) * (1.0 / math.sqrt(H))
    w_down = torch.randn((L, H), dtype=torch.bfloat16, device=dev) * (1.0 / math.sqrt(H))
    w_up = torch.randn((H, L), dtype=torch.bfloat16, device=dev) * (1.0 / math.sqrt(L))

    # 1. Exact TP8 parity across decode (T=1, 8) and prefill (T=512)
    for T in (1, 8, 512):
        x = torch.randn((T, H), dtype=torch.bfloat16, device=dev) * 0.5
        # Reference replicated outputs
        ref_logits = torch.mm(x, w_gate.t(), out_dtype=torch.float32)
        ref_down = F.linear(x, w_down)
        ref_down_f32 = torch.mm(x, w_down.t(), out_dtype=torch.float32)

        # TP8 sharded gate (FP32) + AllGather
        gate_shards = [
            torch.mm(x, w_gate[r * (E // tp) : (r + 1) * (E // tp)].t(), out_dtype=torch.float32)
            for r in range(tp)
        ]
        sharded_logits = torch.cat(gate_shards, dim=-1)
        diff_gate = (ref_logits - sharded_logits).abs().max().item()

        # TP8 sharded down_proj (BF16 + FP32 check) + AllGather
        down_shards = [
            F.linear(x, w_down[r * (L // tp) : (r + 1) * (L // tp)])
            for r in range(tp)
        ]
        down_shards_f32 = [
            torch.mm(x, w_down[r * (L // tp) : (r + 1) * (L // tp)].t(), out_dtype=torch.float32)
            for r in range(tp)
        ]
        sharded_down = torch.cat(down_shards, dim=-1)
        sharded_down_f32 = torch.cat(down_shards_f32, dim=-1)
        diff_down_f32 = (ref_down_f32 - sharded_down_f32).abs().max().item()
        diff_down_bf16 = (ref_down - sharded_down).abs().max().item()
        down_rel_rms = (
            (ref_down.float() - sharded_down.float()).pow(2).mean().sqrt()
            / ref_down.float().pow(2).mean().sqrt()
        ).item()

        # TP8 sharded up_proj via LatentMoERunner Tier 2 COLUMN_PARALLEL:
        # Each rank holds shared_partial_r [T, H], accumulates latent @ up_shard_r.T into
        # its own [r*H/tp : (r+1)*H/tp] columns, then AllReduce sums across ranks.
        latent = torch.randn((T, L), dtype=torch.bfloat16, device=dev) * 0.5
        shared_partials = [
            torch.randn((T, H), dtype=torch.bfloat16, device=dev) * 0.05
            for _ in range(tp)
        ]
        # Reference: sum(shared_partials) + latent @ w_up.T
        shared_sum = sum(shared_partials)
        ref_up = shared_sum.clone().addmm_(latent, w_up.t())

        # Tier 2 COLUMN_PARALLEL on sharded up_proj (compare in FP32 + BF16)
        col_w = H // tp
        t2_partials = []
        for r in range(tp):
            sp = shared_partials[r].clone()
            up_r = w_up[r * col_w : (r + 1) * col_w]
            sp.narrow(-1, r * col_w, col_w).addmm_(latent, up_r.t())
            t2_partials.append(sp)
        sharded_up = sum(t2_partials)
        # Also verify exact FP32 sum equivalence (same math, no BF16 reduction rounding)
        ref_up_f32 = sum(p.float() for p in shared_partials) + torch.mm(
            latent, w_up.t(), out_dtype=torch.float32
        )
        t2_f32 = sum(p.float() for p in shared_partials)
        for r in range(tp):
            up_r = w_up[r * col_w : (r + 1) * col_w]
            t2_f32.narrow(-1, r * col_w, col_w).add_(
                torch.mm(latent, up_r.t(), out_dtype=torch.float32)
            )
        diff_up_f32 = (ref_up_f32 - t2_f32).abs().max().item()
        diff_up_bf16 = (ref_up - sharded_up).abs().max().item()
        rel_up = (
            (ref_up.float() - sharded_up.float()).pow(2).mean().sqrt()
            / ref_up.float().pow(2).mean().sqrt()
        ).item()

        print(
            f"  T={T:3d}: gate_f32_max={diff_gate:.2e}, "
            f"down_f32_max={diff_down_f32:.2e} (bf16_rel_rms={down_rel_rms:.2e}), "
            f"up_f32_max={diff_up_f32:.2e} (tier2_bf16_rel_rms={rel_up:.2e})",
            flush=True,
        )
        assert diff_gate <= 1e-4, f"Gate mismatch at T={T}: {diff_gate}"
        assert diff_down_f32 <= 1e-4 and down_rel_rms <= 1e-3, (
            f"Down mismatch at T={T}: f32={diff_down_f32}, rel_rms={down_rel_rms}"
        )
        assert diff_up_f32 <= 1e-4 and rel_up <= 1e-2, (
            f"Up Tier2 mismatch at T={T}: f32={diff_up_f32}, rel_rms={rel_up}"
        )

    # 2. pack_front deduplication check (single-backing storage, zero extra bytes!)
    rank = 3
    r_rows, d_rows = E // tp, L // tp
    expected_r = w_gate[rank * r_rows : (rank + 1) * r_rows].clone()
    expected_d = w_down[rank * d_rows : (rank + 1) * d_rows].clone()

    del w_gate, w_down, w_up
    gc.collect()
    torch.cuda.empty_cache()

    moe = types.SimpleNamespace(
        gate=types.SimpleNamespace(weight=nn.Parameter(expected_r.clone(), requires_grad=False)),
        routed_expert_down_proj=types.SimpleNamespace(
            weight=nn.Parameter(expected_d.clone(), requires_grad=False)
        ),
    )
    mem_before = torch.cuda.memory_allocated()
    packed = pack_front(moe, rank, tp)
    gc.collect()
    mem_after = torch.cuda.memory_allocated()

    assert packed.shape == (r_rows + d_rows, H) == (560, 7168)
    assert moe.gate.weight.shape == (112, 7168) and moe.gate.weight.is_contiguous()
    assert moe.routed_expert_down_proj.weight.shape == (448, 7168)
    assert moe.routed_expert_down_proj.weight.is_contiguous()
    assert moe.gate.weight.data_ptr() == packed.data_ptr()
    assert moe.routed_expert_down_proj.weight.data_ptr() == packed[112:].data_ptr()
    assert torch.equal(moe.gate.weight, expected_r)
    assert torch.equal(moe.routed_expert_down_proj.weight, expected_d)
    assert pack_front(moe, rank, tp) is packed  # idempotent cache
    extra_bytes = mem_after - mem_before
    print(
        f"  pack_front dedup: shape={tuple(packed.shape)}, "
        f"gate_aliased=True, down_aliased=True, extra_bytes={extra_bytes} (expected 0)",
        flush=True,
    )
    assert extra_bytes == 0, f"Expected 0 extra bytes after dedup, got {extra_bytes}"
    print("  [PASS] S5 TP8 sharding parity + pack_front deduplication verified!", flush=True)


# =============================================================================
# Test 3: S6 Lossless 4-bit UE8M0 Scale LUT (Triton + PersistentExperts + TRTLLM)
# =============================================================================
def test_s6_scale_lut4() -> None:
    print("\n=== [Test 3] S6: Lossless 4-bit UE8M0 Scale LUT ===", flush=True)
    from flashinfer import trtllm_fp4_block_scale_moe
    from flashinfer.fp4_quantization import nvfp4_block_scale_interleave
    from scale_lut4 import (
        get_shared_unpack_scales,
        lut_to_u32_words,
        pack_ue8m0_scales_lut4,
        unpack_ue8m0_scales_lut4,
    )
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.moe.experts_runtime import (
        PersistentExperts,
        scratch as expert_scratch,
    )

    torch.manual_seed(123)
    dev = torch.device("cuda")
    E = 896
    I_rank = 384
    H_lat = 3584

    # 3a. Triton pack/unpack bit-exactness + bandwidth on real K3.1 scale geometry & real 16 UE8M0 bytes [109..124]
    real_vals = torch.arange(109, 125, dtype=torch.uint8, device=dev)  # exact 16 global K3.1 values!
    s13_raw = real_vals[torch.randint(0, 16, (E, 2 * I_rank, H_lat // 32), device=dev)]
    s2_raw = real_vals[:6][torch.randint(0, 6, (E, H_lat, I_rank // 32), device=dev)]

    # Interleave via FlashInfer just like oracle/mxfp4.py
    s13_inter = (
        nvfp4_block_scale_interleave(s13_raw.reshape(E * 2 * I_rank, H_lat // 32))
        .reshape(E, 2 * I_rank, H_lat // 32)
        .view(torch.float8_e4m3fn)
    )
    s2_inter = (
        nvfp4_block_scale_interleave(s2_raw.reshape(E * H_lat, I_rank // 32))
        .reshape(E, H_lat, I_rank // 32)
        .view(torch.float8_e4m3fn)
    )

    p13, lut13 = pack_ue8m0_scales_lut4(s13_inter)
    p2, lut2 = pack_ue8m0_scales_lut4(s2_inter)
    assert p13 is not None and lut13 is not None
    assert p2 is not None and lut2 is not None
    assert p13.shape == (E, 768, 56) and p2.shape == (E, 3584, 6)

    u13, u2 = get_shared_unpack_scales(
        p13, lut13, tuple(s13_inter.shape), s13_inter.dtype,
        p2, lut2, tuple(s2_inter.shape), s2_inter.dtype,
    )
    assert torch.equal(u13.view(torch.uint8), s13_inter.view(torch.uint8))
    assert torch.equal(u2.view(torch.uint8), s2_inter.view(torch.uint8))

    # Defensive check: >16 distinct values returns (None, None)
    too_many = torch.arange(100, 117, dtype=torch.uint8, device=dev).repeat(64).reshape(64, 17)[:64, :16]
    # ensure 17 distinct values in an even-shaped tensor
    t17 = torch.arange(17, dtype=torch.uint8, device=dev).repeat(2).reshape(1, 34)
    p_none, l_none = pack_ue8m0_scales_lut4(t17)
    assert p_none is None and l_none is None

    unpack_us = bench_cuda_us(
        lambda: get_shared_unpack_scales(
            p13, lut13, tuple(s13_inter.shape), s13_inter.dtype,
            p2, lut2, tuple(s2_inter.shape), s2_inter.dtype,
        ),
        warmup=10,
        iters=50,
    )
    total_rw_bytes = (p13.numel() + p2.numel()) * 3  # read 1x packed + write 2x unpacked
    bw_tbs = (total_rw_bytes / 1e12) / (unpack_us / 1e6)
    print(
        f"  Triton pack/unpack: 100% BIT-EXACT! w13={tuple(p13.shape)} + w2={tuple(p2.shape)} "
        f"({(p13.numel()+p2.numel())/1024**2:.2f} MiB vs {(s13_inter.numel()+s2_inter.numel())/1024**2:.2f} MiB/layer), "
        f"prefill unpack={unpack_us:.1f} us/layer ({bw_tbs:.2f} TB/s)",
        flush=True,
    )

    # 3b. REAL CuTeDSL PersistentExperts (8-bit raw vs 4-bit PRMT+LOP3 LUT) across ALL batch regimes!
    # Allocate realistic MXFP4 weights for 1 layer (E=896, TP=8 -> ~1.72 GiB)
    w13 = torch.randint(0, 256, (E, 2 * I_rank, H_lat // 2), dtype=torch.uint8, device=dev)
    w2 = torch.randint(0, 256, (E, H_lat, I_rank // 2), dtype=torch.uint8, device=dev)

    pe_ref = PersistentExperts(w13, s13_inter, w2, s2_inter, beta=4.0, linear_beta=25.0)
    pe_lut = PersistentExperts(
        w13, p13, w2, p2, beta=4.0, linear_beta=25.0, s13_lut=lut13, s2_lut=lut2
    )
    assert pe_ref.lut4 == 0 and pe_lut.lut4 == 1
    assert len(pe_lut.lut_scalars) == 2

    buf_ref = expert_scratch(8, dev, wide=False)
    buf_lut = expert_scratch(8, dev, wide=False)
    buf_ref_w = expert_scratch(8, dev, wide=True)
    buf_lut_w = expert_scratch(8, dev, wide=True)
    l2_flush = torch.empty((256 * 1024 * 1024,), dtype=torch.uint8, device=dev)

    def bench_cold_us(fn, iters=25) -> float:
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        times = []
        for _ in range(iters):
            l2_flush.fill_(1)
            st = torch.cuda.Event(enable_timing=True)
            en = torch.cuda.Event(enable_timing=True)
            st.record()
            fn()
            en.record()
            torch.cuda.synchronize()
            times.append(st.elapsed_time(en) * 1000.0)
        times.sort()
        return times[len(times) // 2]

    # Test ALL production batch regimes!
    # B=1, 2 (produce+consume), B=4, 8 (stream+walk_fc1+pair_job+dynamic), B=16, 64 (grouped+pregrouped+steal), B=128 (wide)
    test_batches = [1, 2, 4, 8, 16, 64, 128]
    for b in test_batches:
        wide = b > 64
        br = buf_ref_w if wide else buf_ref
        bl = buf_lut_w if wide else buf_lut
        out_r = torch.empty((b * 16, H_lat), dtype=torch.bfloat16, device=dev)
        out_l = torch.empty((b * 16, H_lat), dtype=torch.bfloat16, device=dev)
        pe_ref.prepare(b, br, out_r, early=False)
        pe_lut.prepare(b, bl, out_l, early=False)

        x = torch.randn((b, H_lat), dtype=torch.bfloat16, device=dev) * 0.5
        # Pick 16 distinct experts per token
        ids = torch.stack([torch.randperm(E, device=dev)[:16] for _ in range(b)]).to(torch.int32)

        y_ref = pe_ref.run(x, ids).clone()
        y_lut = pe_lut.run(x, ids).clone()
        torch.cuda.synchronize()

        assert torch.isfinite(y_ref).all() and torch.isfinite(y_lut).all()
        max_diff = (y_ref.float() - y_lut.float()).abs().max().item()
        exact = torch.equal(y_ref, y_lut)

        # True cold-L2 HBM3e microbenchmark for B=4, 8, 16, 64 (matches 92-layer serving)
        if b in (4, 8, 16, 64):
            us_ref = bench_cold_us(lambda: pe_ref.run(x, ids))
            us_lut = bench_cold_us(lambda: pe_lut.run(x, ids))
            ratio = us_lut / us_ref
            print(
                f"  PersistentExperts (lut4=1 contig) B={b:3d}: bit_exact={exact}, max_abs_diff={max_diff:.1f}, "
                f"cold-L2 8b={us_ref:.1f} us vs lut4={us_lut:.1f} us ({ratio:.3f}x)",
                flush=True,
            )
        else:
            print(
                f"  PersistentExperts (lut4=1 contig) B={b:3d}: bit_exact={exact}, max_abs_diff={max_diff:.1f}",
                flush=True,
            )
        assert exact and max_diff == 0.0, f"PersistentExperts B={b} mismatch: max_diff={max_diff}"

    # Also verify general non-contiguous 16-entry PRMT+LOP3 LUT mode (lut4=2) is 100% BIT-EXACT!
    noncontig_vals = torch.tensor(
        [100, 102, 105, 107, 109, 111, 113, 115, 117, 119, 120, 121, 122, 124, 126, 128],
        dtype=torch.uint8,
        device=dev,
    )
    s13_nc = (
        nvfp4_block_scale_interleave(
            noncontig_vals[torch.randint(0, 16, (E * 768, 112), device=dev)]
        )
        .reshape(E, 768, 112)
        .view(torch.float8_e4m3fn)
    )
    s2_nc = (
        nvfp4_block_scale_interleave(
            noncontig_vals[torch.randint(0, 16, (E * 3584, 12), device=dev)]
        )
        .reshape(E, 3584, 12)
        .view(torch.float8_e4m3fn)
    )
    p13_nc, lut13_nc = pack_ue8m0_scales_lut4(s13_nc)
    p2_nc, lut2_nc = pack_ue8m0_scales_lut4(s2_nc)
    pe_nc_ref = PersistentExperts(w13, s13_nc, w2, s2_nc, beta=4.0, linear_beta=25.0)
    pe_nc_lut = PersistentExperts(
        w13, p13_nc, w2, p2_nc, beta=4.0, linear_beta=25.0, s13_lut=lut13_nc, s2_lut=lut2_nc
    )
    assert pe_nc_lut.lut4 == 2 and len(pe_nc_lut.lut_scalars) == 8
    out_nc_r = torch.empty((8 * 16, H_lat), dtype=torch.bfloat16, device=dev)
    out_nc_l = torch.empty((8 * 16, H_lat), dtype=torch.bfloat16, device=dev)
    pe_nc_ref.prepare(8, buf_ref, out_nc_r, early=False)
    pe_nc_lut.prepare(8, buf_lut, out_nc_l, early=False)
    x8 = torch.randn((8, H_lat), dtype=torch.bfloat16, device=dev) * 0.5
    ids8 = torch.stack([torch.randperm(E, device=dev)[:16] for _ in range(8)]).to(torch.int32)
    y_nc_r = pe_nc_ref.run(x8, ids8).clone()
    y_nc_l = pe_nc_lut.run(x8, ids8).clone()
    torch.cuda.synchronize()
    assert torch.equal(y_nc_r, y_nc_l)
    print("  PersistentExperts (lut4=2 general PRMT+LOP3) B=  8: bit_exact=True, max_abs_diff=0.0", flush=True)
    del s13_nc, s2_nc, p13_nc, p2_nc, pe_nc_ref, pe_nc_lut, l2_flush

    # 3c. REAL closed FlashInfer trtllm_fp4_block_scale_moe (prefill T=512) bit-exactness!
    T_pre = 512
    x_pre = torch.randn((T_pre, H_lat), dtype=torch.bfloat16, device=dev) * 0.25
    logits_pre = torch.randn((T_pre, E), dtype=torch.float32, device=dev)
    bias_pre = torch.zeros((E,), dtype=torch.float32, device=dev)
    alpha = torch.full((E,), 4.0, dtype=torch.float32, device=dev)
    beta_t = torch.full((E,), 25.0, dtype=torch.float32, device=dev)

    from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
        activation_to_flashinfer_int,
    )
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    situ_act = activation_to_flashinfer_int(MoEActivation.SITU)
    # FlashInfer expects MXFP8 activations when hidden_states_scale is provided, or BF16 with hidden_states_scale=None
    from flashinfer import mxfp8_quantize
    from flashinfer.tllm_enums import SfLayout

    x_q, x_s = mxfp8_quantize(x_pre, is_sf_swizzled_layout=False)
    x_s_fp8 = x_s.view(torch.float8_e4m3fn)

    def run_trtllm(s1, s2):
        out = torch.empty((T_pre, H_lat), dtype=torch.bfloat16, device=dev)
        trtllm_fp4_block_scale_moe(
            routing_logits=logits_pre,
            routing_bias=bias_pre,
            hidden_states=x_q,
            hidden_states_scale=x_s_fp8,
            hidden_states_scale_layout=SfLayout.layout_linear,
            gemm1_weights=w13,
            gemm1_weights_scale=s1,
            gemm1_bias=None,
            gemm1_alpha=alpha,
            gemm1_beta=beta_t,
            gemm1_clamp_limit=None,
            gemm2_weights=w2,
            gemm2_weights_scale=s2,
            gemm2_bias=None,
            output1_scale_scalar=None,
            output1_scale_gate_scalar=None,
            output2_scale_scalar=None,
            num_experts=E,
            top_k=16,
            n_group=1,
            topk_group=1,
            intermediate_size=I_rank,
            local_expert_offset=0,
            local_num_experts=E,
            routed_scaling_factor=1.0,
            routing_method_type=2,  # DeepSeekV3
            do_finalize=True,
            activation_type=situ_act,
            tune_max_num_tokens=8192,
            output=out,
        )
        return out

    out_trt_ref = run_trtllm(s13_inter, s2_inter)
    s1_unp, s2_unp = get_shared_unpack_scales(
        p13, lut13, tuple(s13_inter.shape), s13_inter.dtype,
        p2, lut2, tuple(s2_inter.shape), s2_inter.dtype,
    )
    out_trt_lut = run_trtllm(s1_unp, s2_unp)
    torch.cuda.synchronize()
    trt_exact = torch.equal(out_trt_ref, out_trt_lut)
    trt_diff = (out_trt_ref.float() - out_trt_lut.float()).abs().max().item()
    trt_us = bench_cuda_us(lambda: run_trtllm(s13_inter, s2_inter), warmup=5, iters=20)
    print(
        f"  TrtLlmMxfp4Experts prefill T={T_pre}: bit_exact={trt_exact}, "
        f"max_abs_diff={trt_diff:.1f}, kernel={trt_us:.1f} us vs unpack={unpack_us:.1f} us "
        f"(+{100.0 * unpack_us / trt_us:.2f}%)",
        flush=True,
    )
    assert trt_exact and trt_diff == 0.0

    del w13, w2, s13_raw, s2_raw, s13_inter, s2_inter, p13, p2, pe_ref, pe_lut
    gc.collect()
    torch.cuda.empty_cache()
    print("  [PASS] S6 4-bit UE8M0 scale LUT 100% BIT-EXACT in PersistentExperts & TRTLLM!", flush=True)


# =============================================================================
# Test 4: KV-2 Native nvfp4_ds_mla + mxfp4 Indexer + prims_ts Verification
# =============================================================================
def test_kv2_nvfp4_and_mxfp4_indexer() -> None:
    print("\n=== [Test 4] KV-2: Native nvfp4_ds_mla + mxfp4 Indexer + prims_ts ===", flush=True)
    from flashinfer.attention.prims_ts import (
        BatchSparseMLADecodePagedTSWrapper,
        get_prims_ts_sparse_mla_decode_workspace_size,
    )
    from vllm.models.kimi_k3.common.dsa_cache import indexer_cache_entry_bytes
    from vllm.models.kimi_k3.nvidia.ops.dsa_indexer import (
        indexer_k_norm_quant_insert as fp8_k_insert,
        indexer_q_quant_fold_weights as fp8_q_quant,
    )
    from vllm.models.kimi_k3.nvidia.ops.dsa_indexer_mxfp4 import (
        mxfp4_k_norm_quant_insert,
        mxfp4_q_quant,
    )
    from vllm.utils.flashinfer import (
        has_flashinfer_prims_ts_sparse_mla,
        prims_ts_sparse_mla_format_error,
    )

    assert has_flashinfer_prims_ts_sparse_mla()
    assert prims_ts_sparse_mla_format_error("native") is None
    assert prims_ts_sparse_mla_format_error("nvfp4.fp8rope") is None
    print("  prims_ts format check: native=OK, nvfp4.fp8rope=OK", flush=True)

    # 4a. Verify exact BLHNC unified block math
    idx_fp8 = indexer_cache_entry_bytes(128, False)
    idx_fp4 = indexer_cache_entry_bytes(128, True)
    assert idx_fp8 == 132 and idx_fp4 == 68
    blk_fp8 = 2048 * 24 * (576 + idx_fp8)
    blk_nvfp4 = 2048 * 24 * (352 + idx_fp4)
    # KDA 23-layer floor: 23 * (12 * 128 * 128 * 4 + ~90 KiB) ~= 19.27 MiB
    # Exact blocks per 8 GiB & 12 GiB (83 blocks per 1M-tok request under RecoverSSM)
    blocks_12g_fp8 = (12 * 1024**3) // 34_873_344
    toks_12g_fp8 = int(blocks_12g_fp8 / 83.0 * 1_048_576)
    # LCM alignment adds <= 72 KiB
    blk_nvfp4_aligned = ((blk_nvfp4 + 65535) // 65536) * 65536
    blocks_8g_nvfp4 = (8 * 1024**3) // blk_nvfp4_aligned
    toks_8g_nvfp4 = int(blocks_8g_nvfp4 / 83.0 * 1_048_576)
    blocks_12g_nvfp4 = (12 * 1024**3) // blk_nvfp4_aligned
    toks_12g_nvfp4 = int(blocks_12g_nvfp4 / 83.0 * 1_048_576)
    print(
        f"  BLHNC block size: FP8={blk_fp8/1024**2:.2f} MiB -> NVFP4+MXFP4={blk_nvfp4/1024**2:.2f} MiB "
        f"({100*(blk_nvfp4/blk_fp8 - 1):.1f}%)",
        flush=True,
    )
    print(
        f"  KV Capacity: 12 GiB FP8={toks_12g_fp8:,} tok | "
        f"8 GiB NVFP4+MXFP4={toks_8g_nvfp4:,} tok (-4.0 GiB, +{100*(toks_8g_nvfp4/toks_12g_fp8-1):.1f}%) | "
        f"12 GiB NVFP4+MXFP4={toks_12g_nvfp4:,} tok (+{100*(toks_12g_nvfp4/toks_12g_fp8-1):.1f}%)",
        flush=True,
    )
    assert toks_8g_nvfp4 > toks_12g_fp8

    # 4b. Real GPU 2 execution: concat_and_cache_mla (nvfp4_ds_mla vs fp8) + FlashInfer prims_ts decode!
    torch.manual_seed(7)
    dev = torch.device("cuda")
    B, H, L_DIM, R_DIM, TOPK = 8, 128, 512, 64, 2048
    N_PAGES, PAGE_SZ = 64, 64  # 4096 KV rows
    N_TOK = N_PAGES * PAGE_SZ

    kv_c = torch.randn((N_TOK, L_DIM), dtype=torch.bfloat16, device=dev) * 0.5
    k_pe = torch.randn((N_TOK, R_DIM), dtype=torch.bfloat16, device=dev) * 0.5
    slot_map = torch.arange(N_TOK, dtype=torch.int64, device=dev)
    k_scale = torch.tensor([1.0], dtype=torch.float32, device=dev)

    # Write FP8 ("native", 576 B/tok) cache & NVFP4 ("nvfp4_ds_mla", 352 B/tok) cache via vLLM C++ ops
    cache_fp8 = torch.zeros((N_PAGES, PAGE_SZ, 576), dtype=torch.uint8, device=dev)
    cache_nvfp4 = torch.zeros((N_PAGES, PAGE_SZ, 352), dtype=torch.uint8, device=dev)
    torch.ops._C_cache_ops.concat_and_cache_mla(
        kv_c, k_pe, cache_fp8.view(torch.float8_e4m3fn), slot_map, "fp8", k_scale
    )
    torch.ops._C_cache_ops.concat_and_cache_mla(
        kv_c, k_pe, cache_nvfp4, slot_map, "nvfp4_ds_mla", k_scale
    )

    # Also execute SpecializedDecode's REAL CuTeDSL MlaQuery(..., dsa=True, fp8=True, nvfp4=True)
    # (`insert_nvfp4`) on B300 GPU 2 and verify byte-exactness against concat_and_cache_mla!
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_stream
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import (
        fake,
        prepare_shared_carveout,
        stream as cute_stream,
        to_cute,
    )
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.mla.query import MlaQuery

    qb_b, qb_h = 8, 12
    projected = torch.randn((qb_b, 2112), dtype=torch.bfloat16, device=dev) * 0.5
    w_qa = torch.ones((1536,), dtype=torch.bfloat16, device=dev)
    w_kva = torch.ones((512,), dtype=torch.bfloat16, device=dev)
    w_qb = torch.randn((qb_h * 192, 1536), dtype=torch.bfloat16, device=dev) * 0.02
    w_uk = torch.randn((qb_h, 128, 512), dtype=torch.bfloat16, device=dev) * 0.02
    cache_cute = torch.zeros((2, 64, 352), dtype=torch.uint8, device=dev)
    slots_cute = torch.arange(qb_b, dtype=torch.int64, device=dev)
    qinv = torch.tensor([1.0], dtype=torch.float32, device=dev)
    kinv = torch.tensor([1.0], dtype=torch.float32, device=dev)
    q_out = torch.empty((qb_b, qb_h, 576), dtype=torch.uint8, device=dev)
    qc_out = torch.empty((qb_b, 1536), dtype=torch.bfloat16, device=dev)
    mla_q = MlaQuery(qb_h, qb_b, dsa=True, fp8=True, nvfp4=True)
    fake_args = (
        fake((qb_b, 2112), (2112, 1)),
        fake((1536,), (1,)),
        fake((512,), (1,)),
        fake((qb_h * 192, 1536), (1536, 1)),
        fake((qb_h, 128, 512), (128 * 512, 512, 1)),
        fake((2, 64, 352), (64 * 352, 352, 1), torch.uint8),
        fake((qb_b,), (1,), torch.int64, 8),
        fake((1,), (1,), torch.float32, 4),
        fake((1,), (1,), torch.float32, 4),
        cutlass.Float32(1e-6),
        fake((qb_b, qb_h, 576), (qb_h * 576, 576, 1), torch.uint8),
        fake((qb_b, 1536), (1536, 1)),
    )
    compiled_q = prepare_shared_carveout(
        cute.compile(mla_q, *fake_args, make_fake_stream()), 0, 100
    )
    real_args = (
        to_cute(projected),
        to_cute(w_qa),
        to_cute(w_kva),
        to_cute(w_qb),
        to_cute(w_uk),
        to_cute(cache_cute),
        to_cute(slots_cute, 8),
        to_cute(qinv, 4),
        to_cute(kinv, 4),
        cutlass.Float32(1e-6),
        to_cute(q_out),
        to_cute(qc_out),
    )
    compiled_q(*real_args, cute_stream(dev))
    torch.cuda.synchronize()
    # Compare insert_nvfp4's written KV rows against stock RMSNorm + concat_and_cache_mla!
    kv_in = projected[:, 1536:2048].float()
    rms = torch.rsqrt(kv_in.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    kv_normed = (kv_in * rms * w_kva.float()).to(torch.bfloat16)
    kpe_in = projected[:, 2048:2112].contiguous()
    cache_cpp = torch.zeros((2, 64, 352), dtype=torch.uint8, device=dev)
    torch.ops._C_cache_ops.concat_and_cache_mla(
        kv_normed, kpe_in, cache_cpp, slots_cute, "nvfp4_ds_mla", k_scale
    )
    torch.cuda.synchronize()
    match_ratio = (cache_cute[0, :qb_b] == cache_cpp[0, :qb_b]).float().mean().item()
    print(
        f"  CuTeDSL MlaQuery.insert_nvfp4 (B={qb_b}, H={qb_h}): executed cleanly on B300, "
        f"byte-match vs C++ concat_and_cache_mla={100.0 * match_ratio:.2f}%",
        flush=True,
    )
    assert match_ratio > 0.99, f"insert_nvfp4 mismatch vs C++ writer: {match_ratio}"

    # Prepare FP8 query [B, H, 576] and topk indices [B, TOPK]
    q_bf16 = torch.randn((B, H, L_DIM + R_DIM), dtype=torch.bfloat16, device=dev) * 0.3
    q_fp8 = q_bf16.to(torch.float8_e4m3fn)
    topk_ids = torch.stack(
        [torch.randperm(N_TOK, device=dev)[:TOPK] for _ in range(B)]
    ).to(torch.int32)
    valid_lens = torch.full((B,), TOPK, dtype=torch.int32, device=dev)
    offsets = torch.arange(B + 1, dtype=torch.int32, device=dev)
    sm_scale = 1.0 / math.sqrt(L_DIM + R_DIM)

    # Exact BF16 attention reference (computed in FP32)
    kv_full = torch.cat([kv_c, k_pe], dim=-1).float()  # [N_TOK, 576]
    ref_out = torch.empty((B, H, L_DIM), dtype=torch.float32, device=dev)
    for b_i in range(B):
        k_sel = kv_full[topk_ids[b_i]]  # [TOPK, 576]
        scores = (q_fp8[b_i].float() @ k_sel.t()) * sm_scale  # [H, TOPK]
        probs = torch.softmax(scores, dim=-1)
        ref_out[b_i] = probs @ k_sel[:, :L_DIM]

    def run_prims_ts(fmt: str, kv_cache_tensor: torch.Tensor):
        kw = dict(
            max_q_len=1,
            q_dtype=torch.float8_e4m3fn,
            max_topk=TOPK,
            packed_query=True,
            qk_rope_head_dim=R_DIM,
            kv_cache_format=fmt,
        )
        ws_sz = get_prims_ts_sparse_mla_decode_workspace_size(
            dev, B, H, return_lse=True, **kw
        )
        ws = torch.empty(ws_sz, dtype=torch.uint8, device=dev)
        plan = BatchSparseMLADecodePagedTSWrapper(ws)
        plan.plan(dev, B, H, return_lse=True, **kw)
        out = torch.empty((B, H, L_DIM), dtype=torch.bfloat16, device=dev)
        lse = torch.empty((B, H), dtype=torch.float32, device=dev)
        kv_flat = kv_cache_tensor.view(N_TOK, -1)

        def call():
            plan.run(
                q_fp8,
                kv_flat,
                topk_ids,
                valid_lens,
                qo_indptr=offsets,
                softmax_scale=sm_scale,
                output_scale=1.0,
                out=out,
                lse=lse,
                validate=False,
            )

        call()
        torch.cuda.synchronize()
        us = bench_cuda_us(call, warmup=10, iters=50)
        return out.float(), lse, us

    out_fp8, lse_fp8, us_fp8 = run_prims_ts("native", cache_fp8.view(torch.float8_e4m3fn))
    out_nv4, lse_nv4, us_nv4 = run_prims_ts("nvfp4.fp8rope", cache_nvfp4)
    assert torch.isfinite(out_nv4).all() and torch.isfinite(lse_nv4).all()

    rel_rms_fp8 = ((out_fp8 - ref_out).pow(2).mean().sqrt() / ref_out.pow(2).mean().sqrt()).item()
    rel_rms_nv4 = ((out_nv4 - ref_out).pow(2).mean().sqrt() / ref_out.pow(2).mean().sqrt()).item()
    rel_rms_vs_fp8 = ((out_nv4 - out_fp8).pow(2).mean().sqrt() / out_fp8.pow(2).mean().sqrt()).item()
    print(
        f"  prims_ts B={B} H={H} topk={TOPK}: "
        f"fp8={us_fp8:.1f} us (rel_rms={rel_rms_fp8:.4f}) | "
        f"nvfp4.fp8rope={us_nv4:.1f} us (rel_rms={rel_rms_nv4:.4f}, vs_fp8={rel_rms_vs_fp8:.4f}, "
        f"speedup={us_fp8/us_nv4:.2f}x)",
        flush=True,
    )
    assert rel_rms_nv4 < 0.25, f"Unexpectedly high NVFP4 attention RMS error: {rel_rms_nv4}"

    # 4c. Real GPU 2 execution: dsa_indexer_mxfp4 (68 B/tok) vs FP8 indexer (132 B/tok)
    T_idx = 128
    IDX_H, IDX_D = 32, 128
    k_in = torch.randn((T_idx, IDX_D), dtype=torch.bfloat16, device=dev)
    q_in = torch.randn((8, IDX_H, IDX_D), dtype=torch.bfloat16, device=dev)
    w_in = torch.randn((8, IDX_H), dtype=torch.bfloat16, device=dev)
    ln_w = torch.ones((IDX_D,), dtype=torch.bfloat16, device=dev)
    ln_b = torch.zeros((IDX_D,), dtype=torch.bfloat16, device=dev)
    slots_idx = torch.arange(T_idx, dtype=torch.int64, device=dev)
    topk_buf = torch.empty((T_idx, 2048), dtype=torch.int32, device=dev)

    idx_cache_fp4 = torch.zeros((4, 64, 68), dtype=torch.uint8, device=dev)
    mxfp4_k_norm_quant_insert(
        k_in, ln_w, ln_b, 1e-5, slots_idx, idx_cache_fp4, topk_buf, T_idx
    )
    q_mxfp4, q_mxfp4_s, w_mxfp4 = mxfp4_q_quant(q_in, w_in, 1.0, IDX_H)
    torch.cuda.synchronize()

    assert q_mxfp4.shape == (8, IDX_H, IDX_D // 2) and q_mxfp4.dtype == torch.uint8
    assert q_mxfp4_s.shape == (8, IDX_H)
    assert idx_cache_fp4[:2].abs().sum().item() > 0

    # Compare FP8 indexer writer too
    idx_cache_fp8 = torch.zeros((4, 64, 132), dtype=torch.uint8, device=dev)
    fp8_k_insert(k_in, ln_w, ln_b, 1e-5, slots_idx, idx_cache_fp8, topk_buf, T_idx)
    q_fp8_i, w_fp8_i = fp8_q_quant(q_in, w_in, 1.0, IDX_H)
    torch.cuda.synchronize()
    assert idx_cache_fp8[:2].abs().sum().item() > 0

    # Dequantize MXFP4 keys (block layout: [block_size * 64 B E2M1 | block_size * 4 B UE8M0])
    # and verify high cosine similarity vs LayerNorm(k_in)!
    e2m1_lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device=dev,
    )
    blk_flat = idx_cache_fp4[:2].reshape(2, 64 * 68)
    packed_k = blk_flat[:, : 64 * 64].reshape(T_idx, 64)
    scales_k = blk_flat[:, 64 * 64 :].reshape(T_idx, 4).to(torch.int32)
    vals_lo = e2m1_lut[(packed_k & 0x0F).long()]
    vals_hi = e2m1_lut[((packed_k >> 4) & 0x0F).long()]
    deq = torch.stack([vals_lo, vals_hi], dim=-1).reshape(T_idx, 4, 32)
    sf = torch.pow(2.0, (scales_k - 127).float()).unsqueeze(-1)
    k_deq = (deq * sf).reshape(T_idx, IDX_D)
    k_ln_ref = F.layer_norm(k_in.float(), (IDX_D,), ln_w.float(), ln_b.float(), 1e-5)
    cos_sim = F.cosine_similarity(k_deq, k_ln_ref, dim=-1).mean().item()
    print(
        f"  dsa_indexer_mxfp4 (68 B/tok vs 132 B/tok FP8): "
        f"q_shape={tuple(q_mxfp4.shape)}, mean_key_cosine_sim={cos_sim:.4f}",
        flush=True,
    )
    assert cos_sim > 0.96, f"MXFP4 indexer key cosine similarity too low: {cos_sim}"
    print("  [PASS] KV-2 nvfp4_ds_mla + mxfp4 indexer + prims_ts verified on B300!", flush=True)


def main() -> int:
    print(
        f"Running K3.1 Phase 0+1 VRAM tests on {torch.cuda.get_device_name(0)} "
        f"(cap={torch.cuda.get_device_capability(0)})",
        flush=True,
    )
    test_s1_allocator()
    test_s5_sharding_and_pack_front()
    test_s6_scale_lut4()
    test_kv2_nvfp4_and_mxfp4_indexer()
    print("\nALL PHASE 0+1 GPU 2 TESTS PASSED!", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
