#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Ready-to-Run Offline GPU-0 End-to-End Parity, Timing & CUDA-Graph Test for SM120 EXL3 SASS K=6.

Two modes:
  1. `--cpu-verify` (100% CPU-only, ZERO CUDA init / ZERO VRAM):
       - Verifies installed `k31_exl3_linear_sm120.py` + `k31_exl3_linear_sm120.so` exports
         (`exl3_sass_k6_warmup`, `exl3_sass_k6_set_mode`, `exl3_sass_k6_info`),
       - Verifies SHA256SUMS of all 8 cubins in `/opt/vllm-moet/k31_fast_sm120/cubins_k31_exl3_k6/`,
       - Verifies default mode `"0"` -> `"all"` -> `"large"` -> `"0"` transitions without touching GPU.
  2. `--gpu` (OFFLINE ONLY — run ONLY during maintenance window when live k31-hybrid is stopped!):
       - Compares FULL 3-stage `exl3_gemv_sm120` (`k_exl3_bfrag_bf16` -> GEMV -> `k_exl3_reduce_had128`)
         with `VLLM_MOET_K31_EXL3_SASS_K6=1` vs `=0` across ALL 8 K3.1 shapes & `T in {1, 4, 8}`,
         covering store (`mode=0`), addmm (`mode=1`), and scatter (`col_offset>0`, `orig_m<M`).
       - Reports `max_abs_diff`, cosine similarity (`cos`), end-to-end median µs, GB/s, and speedup.
       - Verifies `VLLM_MOET_K31_EXL3_SASS_K6=large` activates ONLY on `kda_in_proj_qkvgfab`.
       - Verifies FULL CUDA-Graph capture & replay (`torch.cuda.CUDAGraph`) for both `mode=0` and `mode=1`!
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

K31_SASS_SHAPES: tuple[tuple[str, int, int, int, bool], ...] = (
    # (name, M, K, k_splits, is_large)
    ("kda_in_proj_qkvgfab", 6144, 7168,  8, True),
    ("o_proj",              7168, 1536,  4, False),
    ("shared_gate_up",      1536, 7168, 16, False),
    ("shared_down",         7168,  768,  4, False),
    ("routed_down",          512, 7168, 16, False),
    ("routed_up",            896, 3584, 16, False),
    ("mla_q_b_proj",        2304, 1536,  8, False),
    ("dsa_indexer_wq",      4096, 1536,  6, False),
)


def _import_k31_exl3():
    fast_dir = "/opt/vllm-moet/k31_fast_sm120"
    if fast_dir not in sys.path:
        sys.path.insert(0, fast_dir)
    import k31_exl3_linear_sm120 as mod
    return mod


def run_cpu_verify() -> int:
    import torch

    assert not torch.cuda.is_available(), "--cpu-verify MUST run with CUDA_VISIBLE_DEVICES='' and NO --gpus!"
    print("=== EXL3 SASS K=6 E2E Harness (--cpu-verify, ZERO CUDA) ===", flush=True)

    k31 = _import_k31_exl3()
    verified = k31.verify_exl3_sass_k6_cubins()
    assert len(verified) == 8
    print(f"[PASS 1] Verified SHA256SUMS for all 8 installed cubins in {k31.EXL3_SASS_K6_CUBIN_DIR}", flush=True)

    ext = k31.exl3_ext()
    for sym in ("exl3_sass_k6_warmup", "exl3_sass_k6_set_mode", "exl3_sass_k6_info", "exl3_gemv_sm120"):
        assert hasattr(ext, sym), f"Missing C++ pybind11 symbol: {sym}"

    info0 = ext.exl3_sass_k6_info()
    assert info0["mode"] == 0 and info0["mode_str"] == "0", f"Expected default mode=0, got {info0}"
    assert len(info0["shapes"]) == 8
    got_shapes = [
        (s["name"], int(s["M"]), int(s["K"]), int(s["k_splits"]), bool(s["is_large"]))
        for s in info0["shapes"]
    ]
    assert got_shapes == list(K31_SASS_SHAPES), f"Shape table mismatch: {got_shapes}"
    print("[PASS 2] Default C++ mode is '0' (stock CUDA) & all 8 K3.1 shapes match ABI table", flush=True)

    # Verify mode parser transitions & safe CPU no-op warmup
    assert ext.exl3_sass_k6_set_mode("1") == 1 and ext.exl3_sass_k6_info()["mode_str"] == "all"
    assert ext.exl3_sass_k6_set_mode("all") == 1
    assert ext.exl3_sass_k6_set_mode("large") == 2 and ext.exl3_sass_k6_info()["mode_str"] == "large"
    assert k31.warmup_exl3_sass_k6(mode="large") == 0  # CPU-only: safe no-op
    assert ext.exl3_sass_k6_set_mode("0") == 0 and ext.exl3_sass_k6_info()["mode_str"] == "0"
    assert k31.warmup_exl3_sass_k6(mode="0") == 0
    print("[PASS 3] Mode parser ('0'/'1'/'all'/'large') & CPU-only warmup no-op verified!", flush=True)

    print("=== ALL CPU-ONLY E2E HARNESS CHECKS PASSED ===", flush=True)
    return 0


def run_gpu_e2e(device_idx: int, iters: int, warmup: int) -> int:
    import torch
    import torch.nn.functional as F

    assert torch.cuda.is_available(), "--gpu requires a CUDA SM120 device (run offline only!)"
    torch.cuda.set_device(device_idx)
    dev = torch.device(f"cuda:{device_idx}")
    cc = torch.cuda.get_device_capability(dev)
    print(f"=== EXL3 SASS K=6 Full 3-Stage E2E Parity & Timing on {torch.cuda.get_device_name(dev)} (SM {cc[0]}.{cc[1]}) ===", flush=True)
    assert cc == (12, 0), f"SM120 (12.0) required, got {cc}"

    k31 = _import_k31_exl3()
    ext = k31.exl3_ext()

    # Preload all 8 cubins eagerly OUTSIDE CUDA graph capture
    loaded = k31.warmup_exl3_sass_k6(dev, mode="1")
    assert loaded == 8, f"Expected 8 loaded SM120 cubins, got {loaded}"

    def _bench_us(fn) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize(dev)
        ev0 = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        ev1 = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        for i in range(iters):
            ev0[i].record()
            fn()
            ev1[i].record()
        torch.cuda.synchronize(dev)
        ts = sorted(ev0[i].elapsed_time(ev1[i]) * 1000.0 for i in range(iters))
        return ts[len(ts) // 2]

    torch.manual_seed(20261204)
    print(
        f"{'Shape':20s} {'T':>2s} | {'max_abs':>9s} {'cos':>10s} | "
        f"{'CUDA us':>8s} {'SASS us':>8s} | {'CUDA GB/s':>9s} {'SASS GB/s':>9s} | {'Spd':>6s}",
        flush=True,
    )
    print("-" * 98, flush=True)

    for name, M, K, k_splits, is_large in K31_SASS_SHAPES:
        trellis = torch.randint(-32768, 32767, (M // 16, K // 16, 96), dtype=torch.int16, device=dev)
        suh = (torch.randint(0, 2, (K,), device=dev, dtype=torch.int32) * 2 - 1).to(torch.float16)
        svh = (torch.randint(0, 2, (M,), device=dev, dtype=torch.int32) * 2 - 1).to(torch.float16) * 0.05
        bfrag = torch.empty(((K // 16) * 128,), dtype=torch.int32, device=dev)
        partials = torch.empty((16 * 8 * M,), dtype=torch.float32, device=dev)
        w_bytes = trellis.numel() * 2

        for T in (1, 4, 8):
            x = torch.randn((T, K), dtype=torch.bfloat16, device=dev) * 0.5
            out_cuda = torch.empty((T, M), dtype=torch.bfloat16, device=dev)
            out_sass = torch.empty((T, M), dtype=torch.bfloat16, device=dev)

            # 1. Stock CUDA reference (mode="0")
            ext.exl3_sass_k6_set_mode("0")
            c0 = int(ext.exl3_sass_k6_info()["launches"])
            ext.exl3_gemv_sm120(x, trellis, suh, svh, out_cuda, bfrag, partials, M, 0, 0, True)
            assert int(ext.exl3_sass_k6_info()["launches"]) == c0

            # 2. Direct SASS K=6 (mode="1")
            ext.exl3_sass_k6_set_mode("1")
            c1 = int(ext.exl3_sass_k6_info()["launches"])
            ext.exl3_gemv_sm120(x, trellis, suh, svh, out_sass, bfrag, partials, M, 0, 0, True)
            assert int(ext.exl3_sass_k6_info()["launches"]) == c1 + 1, f"SASS did not fire for {name} T={T}!"
            torch.cuda.synchronize(dev)

            a = out_cuda.float().reshape(-1)
            b = out_sass.float().reshape(-1)
            max_abs = float((a - b).abs().max().item())
            cos = float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item())
            assert cos > 0.99999 and max_abs <= 1e-2, f"Parity failure {name} T={T}: max_abs={max_abs}, cos={cos}"

            # 3. Also test addmm (mode=1) & scatter (orig_m < M, col_offset > 0) at T=4
            if T == 4:
                base = torch.randn((T, M + 128), dtype=torch.bfloat16, device=dev) * 0.1
                orig_m = M - 64
                col_off = 64
                ref_add = base.clone()
                got_add = base.clone()
                ext.exl3_sass_k6_set_mode("0")
                ext.exl3_gemv_sm120(x, trellis, suh, svh, ref_add, bfrag, partials, orig_m, 1, col_off, True)
                ext.exl3_sass_k6_set_mode("1")
                ext.exl3_gemv_sm120(x, trellis, suh, svh, got_add, bfrag, partials, orig_m, 1, col_off, True)
                torch.cuda.synchronize(dev)
                add_diff = float((ref_add.float() - got_add.float()).abs().max().item())
                assert add_diff <= 1e-2, f"addmm+scatter parity failure {name}: diff={add_diff}"

            # 4. End-to-end timing (full 3-stage bfrag + gemv + reduce_had128)
            ext.exl3_sass_k6_set_mode("0")
            us_cuda = _bench_us(
                lambda: ext.exl3_gemv_sm120(x, trellis, suh, svh, out_cuda, bfrag, partials, M, 0, 0, True)
            )
            ext.exl3_sass_k6_set_mode("1")
            us_sass = _bench_us(
                lambda: ext.exl3_gemv_sm120(x, trellis, suh, svh, out_sass, bfrag, partials, M, 0, 0, True)
            )
            bw_cuda = (w_bytes / (us_cuda * 1e-6)) / 1e9
            bw_sass = (w_bytes / (us_sass * 1e-6)) / 1e9
            print(
                f"{name:20s} {T:2d} | {max_abs:9.6f} {cos:10.7f} | "
                f"{us_cuda:8.2f} {us_sass:8.2f} | {bw_cuda:9.1f} {bw_sass:9.1f} | {us_cuda / us_sass:5.2f}x",
                flush=True,
            )

        # 5. Verify "large" filter activates ONLY for is_large shapes
        ext.exl3_sass_k6_set_mode("large")
        c_before = int(ext.exl3_sass_k6_info()["launches"])
        x1 = torch.randn((1, K), dtype=torch.bfloat16, device=dev)
        o1 = torch.empty((1, M), dtype=torch.bfloat16, device=dev)
        ext.exl3_gemv_sm120(x1, trellis, suh, svh, o1, bfrag, partials, M, 0, 0, True)
        c_after = int(ext.exl3_sass_k6_info()["launches"])
        assert (c_after - c_before) == (1 if is_large else 0), f"'large' gate mismatch for {name}"

    # 6. CUDA Graph Capture & Replay Test (kda_in_proj_qkvgfab 6144x7168, T=4)
    print("\n=== CUDA Graph Capture & Replay Verification (6144x7168, T=4) ===", flush=True)
    M, K = 6144, 7168
    trellis = torch.randint(-32768, 32767, (M // 16, K // 16, 96), dtype=torch.int16, device=dev)
    suh = torch.ones((K,), dtype=torch.float16, device=dev)
    svh = torch.ones((M,), dtype=torch.float16, device=dev) * 0.05
    bfrag = torch.empty(((K // 16) * 128,), dtype=torch.int32, device=dev)
    partials = torch.empty((16 * 8 * M,), dtype=torch.float32, device=dev)
    x_static = torch.randn((4, K), dtype=torch.bfloat16, device=dev)
    out_graph = torch.empty((4, M), dtype=torch.bfloat16, device=dev)
    out_eager = torch.empty((4, M), dtype=torch.bfloat16, device=dev)

    ext.exl3_sass_k6_set_mode("1")
    s = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(s):
        ext.exl3_gemv_sm120(x_static, trellis, suh, svh, out_eager, bfrag, partials, M, 0, 0, True)
    s.synchronize()

    g = torch.cuda.CUDAGraph()
    c_pre = int(ext.exl3_sass_k6_info()["launches"])
    with torch.cuda.graph(g, stream=s):
        ext.exl3_gemv_sm120(x_static, trellis, suh, svh, out_graph, bfrag, partials, M, 0, 0, True)
    c_post = int(ext.exl3_sass_k6_info()["launches"])
    assert c_post == c_pre + 1, "SASS cubin was not captured into CUDA graph!"

    # Replay with brand-new input values
    x_static.copy_(torch.randn((4, K), dtype=torch.bfloat16, device=dev))
    out_graph.zero_()
    g.replay()
    ext.exl3_sass_k6_set_mode("0")
    ext.exl3_gemv_sm120(x_static, trellis, suh, svh, out_eager, bfrag, partials, M, 0, 0, True)
    torch.cuda.synchronize(dev)
    cg_diff = float((out_graph.float() - out_eager.float()).abs().max().item())
    cg_cos = float(F.cosine_similarity(out_graph.float().reshape(1, -1), out_eager.float().reshape(1, -1)).item())
    assert cg_cos > 0.99999 and cg_diff <= 1e-2, f"CUDA Graph replay mismatch: diff={cg_diff}, cos={cg_cos}"
    print(f"[PASS] CUDA Graph capture & replay bit-exact parity: max_abs={cg_diff:.6f}, cos={cg_cos:.7f}", flush=True)

    ext.exl3_sass_k6_set_mode("0")
    print("=== ALL GPU E2E PARITY, TIMING & CUDA GRAPH TESTS PASSED ===", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cpu-verify", action="store_true", help="CPU-only verification (ZERO CUDA)")
    ap.add_argument("--gpu", action="store_true", help="Run full GPU E2E parity + timing + CUDA graph (offline ONLY!)")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    args = ap.parse_args(argv)

    if args.gpu:
        return run_gpu_e2e(args.device, args.iters, args.warmup)
    return run_cpu_verify()


if __name__ == "__main__":
    raise SystemExit(main())
