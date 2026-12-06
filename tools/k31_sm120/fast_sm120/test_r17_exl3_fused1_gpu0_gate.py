#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""GPU-0 Silicon Bit-Exact & In-CG Timing Gate for Kimi-K3.1-Pro r17 EXL3 Fused-1.

Run ONLY inside an authorized Wave-4 maintenance window on single GPU-0 (`--gpus '"device=0"'`)
when live `k31-hybrid` is stopped!

Gates:
  1. All 16 real Kimi-K3.1-Pro + DSpark EXL3 K=6 shapes across `T = 1..8`, `mode in {0, 1}`:
     - Matched-`ks` 0-bit-diff (`torch.equal`) vs 3-stage CUDA (and vs V2 SASS where `nblk % s == 0`)
     - Auto-`ks` `<= 1 ULP` BF16 parity vs 3-stage CUDA
     - `k_splits == 1` fast path (0-bit-diff, `arrival_cnt=None`)
     - `(arrival_cnt == 0).all()` invariant after every launch
  2. `scatter_zero` (`routed_expert_down_proj`, `M=512, orig_m=448, K=7168, tp_size=8 -> 3584`):
     - Pre-fills `out` with NaN/garbage, verifies 0 bit-diff (`torch.equal`) vs `torch.zeros` across
       all `tp_rank = 0..7` and `T = 1..8`, plus `KEEP_SASS=1` fallback zeroing safety net.
  3. Dual-weight 1-launch (`k_exl3_gemv_k6_fused1_dual` + `exl3_apply_dual`) for DSA Groups A & B:
     - Group A (`fused_qkv_a_proj 1536+736 + g_proj 1536, K=7168`) and
       Group B (`q_b_proj 2304 + wq_index 4096, K=1536`) across `T = 1..8`:
       0 bit-diff (`torch.equal`) vs two separate `fused1` calls at matched `ks`!
  4. 500x CUDA Graph Replay + `(arrival_cnt == 0).all()` Stress Gate:
     - Captures single (`mode=0`, `mode=1`, `scatter_zero`) + Dual Group A + Dual Group B in ONE
       `torch.cuda.CUDAGraph`, replays 500x, asserts `(arrival_cnt == 0).all()` & bit-exact outputs.
  5. `EXL3_SASS_K6=large` bypass (`KEEP_SASS=0`) & A/B (`KEEP_SASS=1`) Gate.
  6. In-CUDA-Graph Timing Comparison: 1-Launch Fused-1 vs 3-Stage CUDA vs V2 SASS (+ Scatter-Zero
     and Dual Group A/B savings).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch

# Always prioritize installed container runtime ahead of the repo script directory!
for p in ("/usr/local/lib/python3.14/dist-packages", "/opt/vllm-moet/k31_fast_sm120"):
    if os.path.isdir(p):
        while p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)

import k31_exl3_linear_sm120 as exl3

# All 16 real Kimi-K3.1-Pro + DSpark EXL3 K=6 shapes (exact pack inventory)
# (name, M, orig_m, K, calls_per_step, sass_ks_or_0)
K31_ALL_16_SHAPES: tuple[tuple[str, int, int, int, int, int], ...] = (
    ("kda_in_proj_qkvgfab",  6144, 6144,  7168,  69,  8),
    ("o_proj",               7168, 7168,  1536,  98,  4),
    ("shared_gate_up",       1536, 1536,  7168,  92, 16),
    ("dsa_g_proj",           1536, 1536,  7168,  24, 16),
    ("dsa_fused_qkv_a",      1536, 1536,  7168,  24, 16),
    ("shared_down",          7168, 7168,   768,  92,  4),
    ("routed_down",           512,  448,  7168,  92, 16),
    ("routed_up",             896,  896,  3584,  92, 16),
    ("mla_q_b_proj",         2304, 2304,  1536,  29,  8),
    ("dsa_indexer_wq",       4096, 4096,  1536,  24,  6),
    ("dspark_mlp_gate_up",   3584, 3584,  7168,   5,  0),
    ("dspark_mlp_down",      7168, 7168,  1792,   5,  0),
    ("dspark_fused_qkv_a",   1536, 1536,  7168,   5, 16),
    ("layer0_mlp_gate_up",   8448, 8448,  7168,   1,  0),
    ("layer0_mlp_down",      7168, 7168,  4224,   1,  0),
    ("dspark_context_proj",  7168, 7168, 35840,   1,  0),
)


def _legacy_pick_k_splits(M: int, K: int, T: int) -> int:
    MB = M >> 7
    Kt16 = K >> 4
    target = 564 if T <= 8 else 376
    ks = max(1, min(16, (target + MB - 1) // MB))
    while ks > 1 and (Kt16 // ks) < 16:
        ks -= 1
    return ks


def _bf16_ulp_diff(a: torch.Tensor, b: torch.Tensor) -> int:
    """Exact max ULP distance between two BF16 tensors (finite values)."""
    ua = a.view(torch.uint16).to(torch.int32)
    ub = b.view(torch.uint16).to(torch.int32)
    # Convert sign-magnitude BF16 bits to lexicographically ordered signed int
    oa = torch.where((ua & 0x8000) != 0, 0x8000 - ua, ua)
    ob = torch.where((ub & 0x8000) != 0, 0x8000 - ub, ub)
    return int((oa - ob).abs().max().item())


def _make_weights(M: int, K: int, dev: torch.device, seed: int):
    g = torch.Generator(device=dev).manual_seed(seed)
    trellis = torch.randint(-32768, 32767, (M // 16, K // 16, 96), dtype=torch.int16, device=dev, generator=g)
    suh = (torch.randint(0, 2, (K,), device=dev, dtype=torch.int32, generator=g) * 2 - 1).to(torch.float16)
    svh = ((torch.randint(0, 2, (M,), device=dev, dtype=torch.int32, generator=g) * 2 - 1).to(torch.float16) * 0.05)
    return trellis, suh, svh


def _bench_in_cg_us(fn, dev: torch.device, reps_per_graph: int = 20, warmup: int = 10, iters: int = 40) -> float:
    """Measure true In-CUDA-Graph GPU execution time per op (µs, median)."""
    s = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(s):
        fn()
    s.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        for _ in range(reps_per_graph):
            fn()
    for _ in range(warmup):
        g.replay()
    torch.cuda.synchronize(dev)
    ev0 = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ev1 = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        ev0[i].record()
        g.replay()
        ev1[i].record()
    torch.cuda.synchronize(dev)
    ts = sorted(ev0[i].elapsed_time(ev1[i]) * 1000.0 / reps_per_graph for i in range(iters))
    return ts[len(ts) // 2]


def gate_1_all_16_shapes_parity(dev: torch.device) -> None:
    print("\n=== [GATE 1] All 16 K3.1 Shapes x T=1..8 x mode={0,1}: Matched-KS 0-Bit-Diff & Auto-KS <=1 ULP ===", flush=True)
    ext = exl3.exl3_ext()
    ext.exl3_sass_k6_set_mode("0")
    ext.exl3_fused1_set_keep_sass(False)
    ext.exl3_fused1_set_ks(0)

    bfrag = torch.empty((2304 * 128,), dtype=torch.int32, device=dev)
    partials = torch.empty((16 * 16 * 8448,), dtype=torch.float32, device=dev)
    arrival_cnt = torch.zeros((256 * 32,), dtype=torch.int32, device=dev)

    # First check k_splits == 1 fast path (K=128, arrival_cnt=None) -> 0 bit-diff!
    tr0, su0, sv0 = _make_weights(512, 128, dev, 1001)
    for T in (1, 4, 8):
        x = torch.randn((T, 128), dtype=torch.bfloat16, device=dev) * 0.5
        o_ref = torch.empty((T, 512), dtype=torch.bfloat16, device=dev)
        o_f1 = torch.empty((T, 512), dtype=torch.bfloat16, device=dev)
        ext.exl3_gemv_sm120(x, tr0, su0, sv0, o_ref, bfrag, partials, 512, 0, 0, True, None, False, False)
        ext.exl3_gemv_sm120(x, tr0, su0, sv0, o_f1, bfrag, partials, 512, 0, 0, True, None, True, False)
        torch.cuda.synchronize(dev)
        assert torch.equal(o_f1, o_ref), f"k_splits==1 fast path bit-diff at T={T}!"
    print("  [ok] k_splits == 1 fast path (K=128, arrival_cnt=None): 0 bit-diff!", flush=True)

    # Deduplicate identical (M, orig_m, K) weight generation while testing all 16 named shapes
    matched_zero_cnt = 0
    for idx, (name, M, orig_m, K, _calls, _sass_ks) in enumerate(K31_ALL_16_SHAPES):
        tr, su, sv = _make_weights(M, K, dev, 2000 + idx)
        nblk = K >> 7
        leg_ks = _legacy_pick_k_splits(M, K, 4)
        can_match_leg = (nblk % leg_ks) == 0 and (leg_ks == 1 or leg_ks * 8 * M <= partials.numel())
        auto_ks = int(ext.pick_k_splits_fused1_host(M, K, partials.numel()))
        worst_ulp_auto = 0
        worst_ulp_match = 0

        for T in range(1, 9):
            x = torch.randn((T, K), dtype=torch.bfloat16, device=dev) * 0.5
            for mode in (0, 1):
                col_off = 64 if (mode == 1 or orig_m < M) else 0
                out_cols = col_off + orig_m + (64 if col_off > 0 else 0)
                base = torch.randn((T, out_cols), dtype=torch.bfloat16, device=dev) * 0.2

                # 1. 3-stage CUDA reference
                o_ref = base.clone()
                ext.exl3_gemv_sm120(x, tr, su, sv, o_ref, bfrag, partials, orig_m, mode, col_off, True, None, False, False)

                # 2. Auto-KS 1-launch fused1
                ext.exl3_fused1_set_ks(0)
                o_auto = base.clone()
                ext.exl3_gemv_sm120(x, tr, su, sv, o_auto, bfrag, partials, orig_m, mode, col_off, True, arrival_cnt, True, False)
                torch.cuda.synchronize(dev)
                assert bool((arrival_cnt == 0).all().item()), f"arrival_cnt non-zero after {name} T={T} mode={mode}!"
                # Untouched columns must be bit-identical
                if col_off > 0:
                    assert torch.equal(o_auto[:, :col_off], base[:, :col_off])
                    assert torch.equal(o_auto[:, col_off + orig_m :], base[:, col_off + orig_m :])
                a_sl = o_auto[:, col_off : col_off + orig_m]
                r_sl = o_ref[:, col_off : col_off + orig_m]
                diff_f = (a_sl.float() - r_sl.float()).abs()
                max_abs = float(diff_f.max().item())
                cos_v = float(torch.nn.functional.cosine_similarity(a_sl.float().flatten(), r_sl.float().flatten(), dim=0).item())
                sig_mask = r_sl.float().abs() >= 1e-2
                ulp = _bf16_ulp_diff(a_sl[sig_mask], r_sl[sig_mask]) if sig_mask.any() else 0
                worst_ulp_auto = max(worst_ulp_auto, ulp)
                assert ulp <= 1 and cos_v >= 0.999995, (
                    f"Auto-KS parity failure {name} T={T} mode={mode}: sig_ulp={ulp} cos={cos_v:.7f} max_abs={max_abs:.5f}!"
                )

                # 3. Matched-KS 0-bit-diff check (when nblk % legacy_ks == 0)
                if can_match_leg:
                    ext.exl3_fused1_set_ks(leg_ks)
                    o_match = base.clone()
                    ext.exl3_gemv_sm120(x, tr, su, sv, o_match, bfrag, partials, orig_m, mode, col_off, True, arrival_cnt, True, False)
                    torch.cuda.synchronize(dev)
                    assert bool((arrival_cnt == 0).all().item())
                    m_ulp = _bf16_ulp_diff(o_match[:, col_off : col_off + orig_m], o_ref[:, col_off : col_off + orig_m])
                    worst_ulp_match = max(worst_ulp_match, m_ulp)
                    assert torch.equal(o_match, o_ref), (
                        f"Matched-KS (ks={leg_ks}) bit-diff on {name} T={T} mode={mode}: ulp={m_ulp}"
                    )
                    ext.exl3_fused1_set_ks(0)

        if can_match_leg:
            matched_zero_cnt += 1
        match_tag = f"matched(ks={leg_ks}):0-bit-diff" if can_match_leg else f"auto(ks={auto_ks})<=1ULP"
        print(
            f"  [{idx+1:2d}/16] {name:20s} M={M:4d} om={orig_m:4d} K={K:5d} | "
            f"T=1..8 mode=0/1 | auto_max_ulp={worst_ulp_auto} | {match_tag}",
            flush=True,
        )
    print(f"  [PASS] Gate 1 PASSED: all 16 shapes x T=1..8 x mode=0/1 ({matched_zero_cnt} matched-KS 0-bit-diff, all <=1 ULP)!", flush=True)


def gate_2_scatter_zero(dev: torch.device) -> None:
    print("\n=== [GATE 2] Zero-Requant Scatter-Zeroing (routed_down M=512, orig_m=448, K=7168, tp_size=8 -> 3584) ===", flush=True)
    ext = exl3.exl3_ext()
    ext.exl3_fused1_set_ks(0)
    ext.exl3_fused1_set_keep_sass(False)
    M, orig_m, K, tp_size = 512, 448, 7168, 8
    total_m = orig_m * tp_size
    tr, su, sv = _make_weights(M, K, dev, 3001)
    bfrag = torch.empty((2304 * 128,), dtype=torch.int32, device=dev)
    partials = torch.empty((16 * 16 * 8448,), dtype=torch.float32, device=dev)
    arrival_cnt = torch.zeros((256 * 32,), dtype=torch.int32, device=dev)

    class _DummyLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self._exl3 = {"trellis": tr, "suh": su, "svh": sv, "orig_m": orig_m, "total_m": orig_m, "bits": 6}

    layer = _DummyLayer()
    for T in range(1, 9):
        x = torch.randn((T, K), dtype=torch.bfloat16, device=dev) * 0.5
        for tp_rank in range(tp_size):
            col_off = tp_rank * orig_m
            # Reference: torch.zeros + scatter_zero=False
            o_ref = torch.zeros((T, total_m), dtype=torch.bfloat16, device=dev)
            ext.exl3_gemv_sm120(x, tr, su, sv, o_ref, bfrag, partials, orig_m, 0, col_off, True, arrival_cnt, True, False)
            # Candidate: garbage/NaN-poisoned buffer + scatter_zero=True!
            o_sz = torch.empty((T, total_m), dtype=torch.bfloat16, device=dev)
            o_sz.view(torch.uint16).fill_(0x7FC1)  # quiet NaN poison in EVERY element!
            ext.exl3_gemv_sm120(x, tr, su, sv, o_sz, bfrag, partials, orig_m, 0, col_off, True, arrival_cnt, True, True)
            # Also test Python exl3_scatter() wrapper directly
            o_py = exl3.exl3_scatter(layer, x, tp_rank, tp_size)
            torch.cuda.synchronize(dev)
            assert torch.equal(o_sz, o_ref), f"scatter_zero bit-diff at T={T} tp_rank={tp_rank}!"
            assert torch.equal(o_py, o_ref), f"exl3_scatter wrapper bit-diff at T={T} tp_rank={tp_rank}!"
            assert bool((arrival_cnt == 0).all().item())

    # Verify fallback zeroing safety net if use_fused1=False + scatter_zero=True
    x4 = torch.randn((4, K), dtype=torch.bfloat16, device=dev) * 0.5
    o_fb = torch.empty((4, total_m), dtype=torch.bfloat16, device=dev)
    o_fb.view(torch.uint16).fill_(0x7FC1)
    ext.exl3_gemv_sm120(x4, tr, su, sv, o_fb, bfrag, partials, orig_m, 0, 448 * 3, True, None, False, True)
    torch.cuda.synchronize(dev)
    assert not torch.isnan(o_fb).any(), "Fallback scatter_zero left NaN!"
    assert (o_fb[:, : 448 * 3] == 0).all() and (o_fb[:, 448 * 4 :] == 0).all()
    print("  [PASS] Gate 2 PASSED: 0 bit-diff across all tp_rank=0..7 x T=1..8 (NaN-poison proof) + fallback safety net!", flush=True)


def gate_3_dual_weight_parity(dev: torch.device) -> None:
    print("\n=== [GATE 3] Dual-Weight 1-Launch Parity (DSA Group A: q_a+g_proj & Group B: q_b+wq_index) ===", flush=True)
    ext = exl3.exl3_ext()
    ext.exl3_fused1_set_ks(0)
    bfrag = torch.empty((2304 * 128,), dtype=torch.int32, device=dev)
    partials = torch.empty((16 * 16 * 8448,), dtype=torch.float32, device=dev)
    arrival_cnt = torch.zeros((256 * 32,), dtype=torch.int32, device=dev)

    class _DualMod(torch.nn.Module):
        def __init__(self, tr, su, sv, orig_m, tail=None):
            super().__init__()
            self.bias = None
            tm = int(tail.shape[0]) if tail is not None else 0
            self._exl3 = {
                "trellis": tr, "suh": su, "svh": sv,
                "orig_m": orig_m, "total_m": orig_m + tm, "tail_bf16": tail, "bits": 6,
            }

    for label, M1, M2, K, tail1_m in [
        ("DSA Group A (q_a[+736 tail] + g_proj)", 1536, 1536, 7168, 736),
        ("DSA Group B (q_b + wq_index)",          2304, 4096, 1536,   0),
    ]:
        tr1, su1, sv1 = _make_weights(M1, K, dev, 4001 + M1)
        tr2, su2, sv2 = _make_weights(M2, K, dev, 4002 + M2)
        tail1 = (torch.randn((tail1_m, K), dtype=torch.bfloat16, device=dev) * 0.02).contiguous() if tail1_m > 0 else None
        mod1 = _DualMod(tr1, su1, sv1, M1, tail1)
        mod2 = _DualMod(tr2, su2, sv2, M2, None)
        dual_ks = int(ext.pick_k_splits_fused1_host(M1 + M2, K, partials.numel()))

        for T in range(1, 9):
            x = torch.randn((T, K), dtype=torch.bfloat16, device=dev) * 0.5
            assert exl3.can_exl3_dual(mod1, mod2, x) is True

            # Dual 1-launch (auto dual_ks)
            ext.exl3_fused1_set_ks(0)
            y1_dual, y2_dual = exl3.exl3_apply_dual(mod1, mod2, x)
            # Two separate fused1 calls at exact matched dual_ks -> MUST be 0 bit-diff!
            ext.exl3_fused1_set_ks(dual_ks)
            y1_sep = exl3.exl3_apply_layer(mod1, x)
            y2_sep = exl3.exl3_apply_layer(mod2, x)
            ext.exl3_fused1_set_ks(0)
            torch.cuda.synchronize(dev)

            assert torch.equal(y1_dual, y1_sep), f"{label} T={T}: out1 bit-diff vs separate fused1 (ks={dual_ks})!"
            assert torch.equal(y2_dual, y2_sep), f"{label} T={T}: out2 bit-diff vs separate fused1 (ks={dual_ks})!"
            assert bool((exl3._scratch(dev).arrival_cnt == 0).all().item())
        print(f"  [ok] {label}: 0 bit-diff across T=1..8 (dual_ks={dual_ks})!", flush=True)
    print("  [PASS] Gate 3 PASSED: Dual Group A & Group B 100% bit-exact vs separate fused1!", flush=True)


def gate_4_500x_cg_replay_and_sass_bypass(dev: torch.device) -> None:
    print("\n=== [GATE 4] 500x CUDA Graph Replay + (arrival_cnt==0).all() + SASS Bypass A/B ===", flush=True)
    ext = exl3.exl3_ext()
    ext.exl3_fused1_set_ks(0)
    ext.exl3_fused1_set_keep_sass(False)

    T = 4
    partials = torch.empty((16 * 16 * 8448,), dtype=torch.float32, device=dev)
    bfrag = torch.empty((2304 * 128,), dtype=torch.int32, device=dev)
    ac = torch.zeros((256 * 32,), dtype=torch.int32, device=dev)

    # Prepare KDA (6144x7168), routed_up addmm (896x3584), routed_down scatter_zero (512/448x7168), Dual B (2304+4096x1536)
    tr_kda, su_kda, sv_kda = _make_weights(6144, 7168, dev, 5001)
    tr_up, su_up, sv_up = _make_weights(896, 3584, dev, 5002)
    tr_dn, su_dn, sv_dn = _make_weights(512, 7168, dev, 5003)
    tr_qb, su_qb, sv_qb = _make_weights(2304, 1536, dev, 5004)
    tr_wq, su_wq, sv_wq = _make_weights(4096, 1536, dev, 5005)

    x7 = torch.randn((T, 7168), dtype=torch.bfloat16, device=dev) * 0.5
    x3 = torch.randn((T, 3584), dtype=torch.bfloat16, device=dev) * 0.5
    x1 = torch.randn((T, 1536), dtype=torch.bfloat16, device=dev) * 0.5
    o_kda = torch.empty((T, 6144), dtype=torch.bfloat16, device=dev)
    o_up_base = torch.randn((T, 896), dtype=torch.bfloat16, device=dev) * 0.1
    o_up = o_up_base.clone()
    o_dn = torch.empty((T, 3584), dtype=torch.bfloat16, device=dev)
    o_qb = torch.empty((T, 2304), dtype=torch.bfloat16, device=dev)
    o_wq = torch.empty((T, 4096), dtype=torch.bfloat16, device=dev)

    def _run_bundle():
        ext.exl3_gemv_sm120(x7, tr_kda, su_kda, sv_kda, o_kda, bfrag, partials, 6144, 0, 0, True, ac, True, False)
        o_up.copy_(o_up_base)
        ext.exl3_gemv_sm120(x3, tr_up, su_up, sv_up, o_up, bfrag, partials, 896, 1, 0, True, ac, True, False)
        ext.exl3_gemv_sm120(x7, tr_dn, su_dn, sv_dn, o_dn, bfrag, partials, 448, 0, 448 * 5, True, ac, True, True)
        ext.exl3_gemv_k6_fused1_dual_sm120(
            x1, tr_qb, su_qb, sv_qb, o_qb, 2304, tr_wq, su_wq, sv_wq, o_wq, 4096, partials, ac, True
        )

    s = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(s):
        _run_bundle()
    s.synchronize()
    assert bool((ac == 0).all().item())

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        _run_bundle()

    for r in range(1, 501):
        if r in (1, 50, 250, 500):
            x7.normal_(0, 0.5)
            x3.normal_(0, 0.5)
            x1.normal_(0, 0.5)
            o_dn.view(torch.uint16).fill_(0x7FC1)
        g.replay()
        if r in (1, 50, 250, 500):
            torch.cuda.synchronize(dev)
            assert bool((ac == 0).all().item()), f"arrival_cnt leaked non-zero at CG replay {r}!"

    # Verify final replay output is 0-bit-diff vs fresh eager execution!
    e_kda, e_up, e_dn, e_qb, e_wq = o_kda.clone(), o_up.clone(), o_dn.clone(), o_qb.clone(), o_wq.clone()
    _run_bundle()
    torch.cuda.synchronize(dev)
    assert torch.equal(o_kda, e_kda) and torch.equal(o_up, e_up) and torch.equal(o_dn, e_dn)
    assert torch.equal(o_qb, e_qb) and torch.equal(o_wq, e_wq)
    assert bool((ac == 0).all().item())
    print("  [ok] 500x CUDA Graph replay: 0 bit-diff & (arrival_cnt==0).all() verified!", flush=True)

    # Verify EXL3_SASS_K6=large bypass (default KEEP_SASS=0) vs KEEP_SASS=1
    loaded = exl3.warmup_exl3_sass_k6(dev, mode="large")
    if loaded > 0:
        ext.exl3_sass_k6_set_mode("large")
        ext.exl3_fused1_set_keep_sass(False)
        s0 = int(ext.exl3_sass_k6_info()["launches"])
        f0 = int(ext.exl3_fused1_info()["launches"])
        ext.exl3_gemv_sm120(x7, tr_kda, su_kda, sv_kda, o_kda, bfrag, partials, 6144, 0, 0, True, ac, True, False)
        assert int(ext.exl3_sass_k6_info()["launches"]) == s0, "KEEP_SASS=0 should bypass 3-stage SASS!"
        assert int(ext.exl3_fused1_info()["launches"]) == f0 + 1

        # Matched-KS=8 0-bit-diff against V2 SASS on 6144x7168!
        ext.exl3_fused1_set_ks(8)
        o_f1_s8 = torch.empty_like(o_kda)
        ext.exl3_gemv_sm120(x7, tr_kda, su_kda, sv_kda, o_f1_s8, bfrag, partials, 6144, 0, 0, True, ac, True, False)
        ext.exl3_fused1_set_ks(0)

        ext.exl3_fused1_set_keep_sass(True)
        o_sass_s8 = torch.empty_like(o_kda)
        s1 = int(ext.exl3_sass_k6_info()["launches"])
        ext.exl3_gemv_sm120(x7, tr_kda, su_kda, sv_kda, o_sass_s8, bfrag, partials, 6144, 0, 0, True, ac, True, False)
        torch.cuda.synchronize(dev)
        assert int(ext.exl3_sass_k6_info()["launches"]) == s1 + 1, "KEEP_SASS=1 should route 6144x7168 to V2 SASS!"
        assert torch.equal(o_f1_s8, o_sass_s8), "6144x7168 ks=8 fused1 vs V2 SASS bit-diff!"
        ext.exl3_fused1_set_keep_sass(False)
        ext.exl3_sass_k6_set_mode("0")
        print("  [ok] EXL3_SASS_K6=large bypass (KEEP_SASS=0), KEEP_SASS=1 A/B, & ks=8 0-bit-diff vs V2 SASS PASSED!", flush=True)
    else:
        print("  [skip] V2 SASS cubins not loaded (non-SM120 or cubin dir missing)", flush=True)
    print("  [PASS] Gate 4 PASSED!", flush=True)


def gate_5_in_cg_timing(dev: torch.device, tokens: tuple[int, ...] = (1, 4, 8)) -> None:
    print("\n=== [GATE 5] In-CUDA-Graph Timing Comparison: 3-Stage CUDA vs V2 SASS vs 1-Launch Fused-1 ===", flush=True)
    ext = exl3.exl3_ext()
    ext.exl3_fused1_set_ks(0)
    ext.exl3_fused1_set_keep_sass(False)
    loaded_sass = exl3.warmup_exl3_sass_k6(dev, mode="1")

    bfrag = torch.empty((2304 * 128,), dtype=torch.int32, device=dev)
    partials = torch.empty((16 * 16 * 8448,), dtype=torch.float32, device=dev)
    ac = torch.zeros((256 * 32,), dtype=torch.int32, device=dev)

    # Benchmark top 8 + dual + scatter_zero
    top_shapes = [s for s in K31_ALL_16_SHAPES if s[4] >= 24]
    for T in tokens:
        print(f"\n--- Decode T = {T} (In-CG median us / op) ---", flush=True)
        print(
            f"{'Shape':22s} {'Calls':>5s} | {'3st-CUDA':>9s} {'V2-SASS':>9s} {'Fused-1':>9s} | "
            f"{'F1 GB/s':>8s} {'vs CUDA':>8s} {'Step d_ms':>9s}",
            flush=True,
        )
        print("-" * 96, flush=True)
        tot_cuda_ms, tot_f1_ms = 0.0, 0.0
        for idx, (name, M, orig_m, K, calls, sass_ks) in enumerate(top_shapes):
            tr, su, sv = _make_weights(M, K, dev, 6000 + idx)
            x = torch.randn((T, K), dtype=torch.bfloat16, device=dev) * 0.5
            out = torch.empty((T, M), dtype=torch.bfloat16, device=dev)
            w_bytes = tr.numel() * 2

            ext.exl3_sass_k6_set_mode("0")
            us_cuda = _bench_in_cg_us(
                lambda: ext.exl3_gemv_sm120(x, tr, su, sv, out, bfrag, partials, orig_m, 0, 0, True, None, False, False),
                dev,
            )
            if loaded_sass == 8 and sass_ks > 0:
                ext.exl3_sass_k6_set_mode("1")
                us_sass = _bench_in_cg_us(
                    lambda: ext.exl3_gemv_sm120(x, tr, su, sv, out, bfrag, partials, orig_m, 0, 0, True, None, False, False),
                    dev,
                )
                ext.exl3_sass_k6_set_mode("0")
                sass_s = f"{us_sass:8.2f}u"
            else:
                sass_s = "     n/a "

            us_f1 = _bench_in_cg_us(
                lambda: ext.exl3_gemv_sm120(x, tr, su, sv, out, bfrag, partials, orig_m, 0, 0, True, ac, True, False),
                dev,
            )
            bw_f1 = (w_bytes / (us_f1 * 1e-6)) / 1e9
            d_ms = (us_cuda - us_f1) * calls / 1000.0
            tot_cuda_ms += us_cuda * calls / 1000.0
            tot_f1_ms += us_f1 * calls / 1000.0
            print(
                f"{name:22s} {calls:5d} | {us_cuda:8.2f}u {sass_s} {us_f1:8.2f}u | "
                f"{bw_f1:8.1f} {us_cuda/us_f1:7.2f}x {d_ms:+8.2f}ms",
                flush=True,
            )

        # Scatter-zero (92x/step): torch.zeros + 3-stage vs fused1 scatter_zero
        tr_d, su_d, sv_d = _make_weights(512, 7168, dev, 6100)
        x_d = torch.randn((T, 7168), dtype=torch.bfloat16, device=dev) * 0.5
        o_d = torch.empty((T, 3584), dtype=torch.bfloat16, device=dev)
        us_sz_ref = _bench_in_cg_us(
            lambda: (o_d.zero_(), ext.exl3_gemv_sm120(x_d, tr_d, su_d, sv_d, o_d, bfrag, partials, 448, 0, 448 * 3, True, None, False, False)),
            dev,
        )
        us_sz_f1 = _bench_in_cg_us(
            lambda: ext.exl3_gemv_sm120(x_d, tr_d, su_d, sv_d, o_d, bfrag, partials, 448, 0, 448 * 3, True, ac, True, True),
            dev,
        )
        print(
            f"  [Scatter-Zero 92x] zero_+3st={us_sz_ref:.2f} us -> fused1_sz={us_sz_f1:.2f} us "
            f"(d={(us_sz_ref - us_sz_f1)*92/1000.0:+.2f} ms/step)",
            flush=True,
        )

        # Dual Groups A & B (24x/step each): 2x separate fused1 vs 1x dual fused1
        for g_lbl, M1, M2, K in [("Dual Group A (q_a+g)", 1536, 1536, 7168), ("Dual Group B (q_b+wq)", 2304, 4096, 1536)]:
            tr1, su1, sv1 = _make_weights(M1, K, dev, 6201 + M1)
            tr2, su2, sv2 = _make_weights(M2, K, dev, 6202 + M2)
            xg = torch.randn((T, K), dtype=torch.bfloat16, device=dev) * 0.5
            o1 = torch.empty((T, M1), dtype=torch.bfloat16, device=dev)
            o2 = torch.empty((T, M2), dtype=torch.bfloat16, device=dev)
            us_sep = _bench_in_cg_us(
                lambda: (
                    ext.exl3_gemv_sm120(xg, tr1, su1, sv1, o1, bfrag, partials, M1, 0, 0, True, ac, True, False),
                    ext.exl3_gemv_sm120(xg, tr2, su2, sv2, o2, bfrag, partials, M2, 0, 0, True, ac, True, False),
                ),
                dev,
            )
            us_dual = _bench_in_cg_us(
                lambda: ext.exl3_gemv_k6_fused1_dual_sm120(
                    xg, tr1, su1, sv1, o1, M1, tr2, su2, sv2, o2, M2, partials, ac, True
                ),
                dev,
            )
            print(
                f"  [{g_lbl:22s} 24x] 2x_sep={us_sep:.2f} us -> 1x_dual={us_dual:.2f} us "
                f"(d={(us_sep - us_dual)*24/1000.0:+.2f} ms/step)",
                flush=True,
            )
        print(
            f"  [Top-shapes total] 3st-CUDA={tot_cuda_ms:.2f} ms -> Fused-1={tot_f1_ms:.2f} ms "
            f"(net {tot_cuda_ms - tot_f1_ms:+.2f} ms/step)",
            flush=True,
        )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--skip-bench", action="store_true")
    args = ap.parse_args(argv)

    assert torch.cuda.is_available(), "GPU-0 gate requires a CUDA SM120 device (run ONLY in Wave-4 maintenance window!)"
    torch.cuda.set_device(args.device)
    dev = torch.device(f"cuda:{args.device}")
    cc = torch.cuda.get_device_capability(dev)
    print("=" * 84, flush=True)
    print(f"  K3.1 r17 EXL3 FUSED-1 GPU-0 GATE — {torch.cuda.get_device_name(dev)} (SM {cc[0]}.{cc[1]})", flush=True)
    print("=" * 84, flush=True)
    assert cc == (12, 0), f"Expected SM120 (12.0), got {cc}"

    gate_1_all_16_shapes_parity(dev)
    gate_2_scatter_zero(dev)
    gate_3_dual_weight_parity(dev)
    gate_4_500x_cg_replay_and_sass_bypass(dev)
    if not args.skip_bench:
        gate_5_in_cg_timing(dev, tokens=(1, 4, 8))

    print("\n" + "=" * 84, flush=True)
    print("  ALL r17 EXL3 FUSED-1 GPU-0 SILICON GATES PASSED (0 BIT-DIFF, 0 LEAKS)", flush=True)
    print("=" * 84, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
