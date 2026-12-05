#!/usr/bin/env python3
"""Wave 4 GPU-0 Gate for Kimi-K3.1-Pro r17 EXL3 MoE Decode 3-Fusion Suite.

Tests real Layer 1 `/data/packs/k31-exl3-moe-m3d_573` on GPU 0 (sm_120):
  1. Bit-exact parity (0 ULP / 0 bit-diffs) of Fusion 1+2 (`6->3` & `6->4`) vs baseline `6`-launch
     unified `k31_exl3_wide_layer_k3k4_c` across `T = 1, 2, 4, 7, 8`, all-cold zero check,
     duplicate `(e, t)` check, and `ws.act_done == 0` self-reset verification!
  2. Full Fusion 1+2+3 end-to-end GPU kernel test (`k31_exl3_wide_layer_k3k4_fused_c(skip_out_gather=1)`
     + `wait_inject_split_reduce_add_exl3_kernel`) vs baseline (`k31_exl3_wide_layer_k3k4_c`
     + `wait_inject_split_reduce_add_kernel`) on mocked mapped host mailbox (`ack`/`req`/`staging`)
     with NaN-poisoned unused `c_down`/`route`/`pcie_route`/`output` rows -> 0 / <=1 ULP BF16 parity, 0 NaNs!
  3. CUDA Graph capture & 100x replay bit-exactness (`bit_diff == 0`, `act_done == 0`) at `T = 2` and `T = 8`!
  4. Exact median GPU `us/L` latency & projected 92-layer `ms/step` speedup across `T = 1, 2, 4, 7, 8`!

Run in Wave 4 maintenance / GPU-0 gate container ONLY (NEVER while live k31-hybrid is running):
  docker run --rm --gpus '"device=0"' --ipc host --entrypoint python3 \
    -v /data/packs/k31-exl3-moe-m3d_573:/data/packs/k31-exl3-moe-m3d_573:ro \
    -v /data/cache/k31-moe-acts-m3:/data/cache/k31-moe-acts-m3:ro \
    <r17-image> -B /opt/vllm-moet/k31/cpu_tier/test_r17_exl3_moe_fusion_gpu0_gate.py
"""
from __future__ import annotations

import argparse
import ctypes
import importlib.util
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

CPU_TIER_DIR = Path("/opt/vllm-moet/k31/cpu_tier")
sys.path.insert(0, str(CPU_TIER_DIR))
from k31_exl3_moe_runtime import HIDDEN, K31Exl3MoERuntime, TOPK  # noqa: E402


def _load_cpu_tier_ext():
    so_path = CPU_TIER_DIR / "torch_ext" / "moet_cpu_tier_cuda_k31_tp8" / "moet_cpu_tier_cuda_k31_tp8.so"
    spec = importlib.util.spec_from_file_location("moet_cpu_tier_cuda_k31_tp8", str(so_path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _bf16_max_ulp(a: torch.Tensor, b: torch.Tensor) -> tuple[int, int]:
    """Return `(max_ulp_diff, num_bit_diffs)` for two finite BF16 tensors."""
    au = a.view(torch.uint16).to(torch.int32)
    bu = b.view(torch.uint16).to(torch.int32)
    bit_diffs = int((au != bu).sum().item())
    # Ordered signed-magnitude -> monotone integer key for exact ULP distance
    def _ord(u: torch.Tensor) -> torch.Tensor:
        return torch.where((u & 0x8000) != 0, 0x8000 - u, u + 0x8000)
    ulp = int((_ord(au) - _ord(bu)).abs().max().item())
    return ulp, bit_diffs


def _bench_us(dev: torch.device, fn, warmup: int = 20, iters: int = 200) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(dev)
    e0 = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    e1 = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        e0[i].record()
        fn()
        e1[i].record()
    torch.cuda.synchronize(dev)
    ts = sorted(e0[i].elapsed_time(e1[i]) * 1000.0 for i in range(iters))
    return ts[len(ts) // 2]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack-dir", type=Path, default=Path("/data/packs/k31-exl3-moe-m3d_573"))
    ap.add_argument("--acts-path", type=Path, default=Path("/data/cache/k31-moe-acts-m3/L1.moe_latent_test.pt"))
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--iters", type=int, default=200)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    print(f"=== r17 EXL3 MoE 3-Fusion GPU-0 Gate on {torch.cuda.get_device_name(dev)} ===", flush=True)

    rt = K31Exl3MoERuntime(args.pack_dir, prefill_backend="grouped_mm", verify_cubins=False)
    st = rt.load_layer(0, args.layer, rank=args.rank, device=dev)
    rt.warmup(dev, max_decode_tokens=8)
    ws = rt.get_decode_workspace(dev)
    up_act_ok = rt.fused_up_act_supported()
    print(
        f"Loaded L{args.layer} (rank {args.rank}): k3={st.counts_by_hk.get(6, 0)}, "
        f"k4={st.counts_by_hk.get(8, 0)}, cold={len(st.cold_ids)}, fused_up_act_supported={up_act_ok}",
        flush=True,
    )

    if args.acts_path.is_file():
        x_obj = torch.load(args.acts_path, map_location="cpu", weights_only=True)
        x_real = (x_obj["X"] if isinstance(x_obj, dict) else x_obj).to(dtype=torch.bfloat16, device=dev).contiguous()
        print(f"Loaded real L{args.layer} test activations: {tuple(x_real.shape)}", flush=True)
    else:
        g_x = torch.Generator(device="cpu").manual_seed(20261205)
        x_real = (torch.randn((64, HIDDEN), generator=g_x) * 0.5).to(dtype=torch.bfloat16, device=dev).contiguous()
        print(f"Using synthetic activations (acts file not found at {args.acts_path})", flush=True)

    k_row = st.k_row_cpu
    k4_ids = [i for i, k in enumerate(k_row) if k == 4]
    k3_ids = [i for i, k in enumerate(k_row) if k == 3]
    cold_ids = [i for i, k in enumerate(k_row) if k == 0]
    mix_pool = k4_ids[:16] + k3_ids[:48] + cold_ids[:16]

    g = torch.Generator(device="cpu").manual_seed(20261205)

    def make_routing(T: int, pool_ids: list[int]):
        pool = torch.tensor(pool_ids, dtype=torch.int32)
        ids = torch.empty((T, TOPK), dtype=torch.int32)
        for t in range(T):
            perm = torch.randperm(len(pool), generator=g)[:TOPK]
            ids[t] = pool[perm]
        w = torch.softmax(torch.randn((T, TOPK), generator=g), dim=-1).to(torch.float32)
        return ids.to(dev), w.to(dev)

    # -------------------------------------------------------------------------
    # 1. Parity: Fusion 1+2 (6->4 and 6->3) vs Baseline 6-launch Unified
    # -------------------------------------------------------------------------
    print("\n--- 1. Parity: Fusion 1+2 vs Baseline 6-Launch Unified (T=1,2,4,7,8) ---", flush=True)
    routings: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for T in (1, 2, 4, 7, 8):
        x = x_real[:T].contiguous()
        ids, w = make_routing(T, mix_pool)
        routings[T] = (x, ids, w)

        out_base = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
        rt.decode(0, x, ids, w, out_base, add_to_out=False, use_unified=True, use_fused3=False)

        out_f4 = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
        rt.decode(0, x, ids, w, out_f4, add_to_out=False, use_unified=True, use_fused3=True, fuse_up_act=False, skip_out_gather=False)

        torch.cuda.synchronize(dev)
        assert not torch.isnan(out_f4).any(), f"NaN in 6->4 output T={T}"
        ulp4, bdiff4 = _bf16_max_ulp(out_f4, out_base)
        assert bdiff4 == 0, f"6->4 bit_diff={bdiff4} (ulp={ulp4}) at T={T}"

        msg = f"  T={T}: 6->4 bit_diff={bdiff4} (ulp={ulp4})"
        if up_act_ok:
            out_f3 = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
            rt.decode(0, x, ids, w, out_f3, add_to_out=False, use_unified=True, use_fused3=True, fuse_up_act=True, skip_out_gather=False)
            torch.cuda.synchronize(dev)
            assert not torch.isnan(out_f3).any(), f"NaN in 6->3 output T={T}"
            ulp3, bdiff3 = _bf16_max_ulp(out_f3, out_base)
            act_nz = int(ws.act_done.abs().sum().item())
            assert bdiff3 == 0, f"6->3 bit_diff={bdiff3} (ulp={ulp3}) at T={T}"
            assert act_nz == 0, f"act_done failed self-reset at T={T}: sum={act_nz}"
            msg += f" | 6->3 bit_diff={bdiff3} (ulp={ulp3}) | act_done_sum={act_nz}"
        print(msg, flush=True)

    # Edge cases: all-cold (n_live=0) and duplicate (e, t)
    ids_cold, w_cold = make_routing(4, cold_ids)
    out_cold = torch.full((4, HIDDEN), 123.0, dtype=torch.bfloat16, device=dev)
    rt.decode(0, x_real[:4], ids_cold, w_cold, out_cold, add_to_out=False, use_unified=True, use_fused3=True, fuse_up_act=up_act_ok)
    torch.cuda.synchronize(dev)
    assert float(out_cold.abs().max().item()) == 0.0, "Cold-only fused decode leak!"
    assert int(ws.act_done.abs().sum().item()) == 0

    ids_dup, w_dup = make_routing(2, k4_ids[:8] + k3_ids[:8])
    ids_dup[0, 1] = ids_dup[0, 0]
    ids_dup[0, 5] = ids_dup[0, 0]
    o_db = torch.empty((2, HIDDEN), dtype=torch.bfloat16, device=dev)
    o_df = torch.empty((2, HIDDEN), dtype=torch.bfloat16, device=dev)
    rt.decode(0, x_real[:2], ids_dup, w_dup, o_db, add_to_out=False, use_unified=True, use_fused3=False)
    rt.decode(0, x_real[:2], ids_dup, w_dup, o_df, add_to_out=False, use_unified=True, use_fused3=True, fuse_up_act=up_act_ok)
    torch.cuda.synchronize(dev)
    _, bd_dup = _bf16_max_ulp(o_df, o_db)
    assert bd_dup == 0, f"Duplicate (e, t) bit_diff={bd_dup}"
    print("  Edge cases (all-cold zero leak + duplicate (e, t)): PASS (0 bit-diffs)", flush=True)

    # -------------------------------------------------------------------------
    # 2. Full Fusion 1+2+3 End-to-End GPU Parity (`wait_inject_split_reduce_add_exl3`)
    # -------------------------------------------------------------------------
    print("\n--- 2. Full Fusion 1+2+3 GPU Kernel Parity (`wait_inject_split_reduce_add_exl3`) ---", flush=True)
    ext = _load_cpu_tier_ext()
    rb, ab, sb = ext.request_bytes(), ext.ack_bytes(), ext.staging_bytes()
    req_h = ext.alloc_mapped(rb)
    ack_h = ext.alloc_mapped(ab)
    stg_h = ext.alloc_mapped(sb)
    err_h = ext.alloc_mapped(64)
    try:
        req_d = ext.device_ptr(req_h)
        ack_d = ext.device_ptr(ack_h)
        stg_d = ext.device_ptr(stg_h)
        err_d = ext.device_ptr(err_h)
        # Configure immediate ack (step=1, status=0), req->n_pairs=0, err=0
        ctypes.memset(req_h, 0, rb)
        ctypes.memset(ack_h, 0, ab)
        ctypes.memset(err_h, 0, 64)
        ctypes.c_uint32.from_address(ack_h).value = 1  # ack->step = 1
        seq_dev = torch.ones((1,), dtype=torch.int32, device=dev)

        D = 48
        for T in (1, 2, 4, 7, 8):
            x, ids, w = routings[T]
            N = T * TOPK
            # Poison unused route rows with NaN; populate only dynamic rows (remapped in [0..D-1])
            route = torch.full((N, HIDDEN), float("nan"), dtype=torch.bfloat16, device=dev)
            remapped = torch.full((N,), -1, dtype=torch.int32, device=dev)
            ids_cpu = ids.cpu()
            for t in range(T):
                for j in range(TOPK):
                    p = t * TOPK + j
                    eid = int(ids_cpu[t, j].item())
                    if int(k_row[eid]) > 0:
                        remapped[p] = D + (eid % 400)  # static EXL3
                    elif j % 2 == 0:
                        remapped[p] = j % D  # dynamic MXFP4
                        route[p] = (torch.randn((HIDDEN,), device=dev) * 0.1).to(torch.bfloat16)

            # Baseline: 6-launch unified -> output, then wait_inject_split_reduce_add
            out_base = torch.full((T, HIDDEN), float("nan"), dtype=torch.bfloat16, device=dev)
            rt.decode(0, x, ids, w, out_base, add_to_out=False, use_unified=True, use_fused3=False)
            ext.wait_inject_split_reduce_add(
                ack_d, req_d, stg_d, seq_dev, out_base, route, remapped,
                route, remapped, remapped, D, T, False, err_d, int(500e6),
            )

            # Fused 1+2+3: skip_out_gather=True + wait_inject_split_reduce_add_exl3
            out_f3 = torch.full((T, HIDDEN), float("nan"), dtype=torch.bfloat16, device=dev)
            c_down, tok_cnt, tok_src = rt.get_decode_exl3_buffers(dev)
            c_down.fill_(float("nan"))  # poison all c_down rows before run!
            rt.decode(
                0, x, ids, w, out_f3, add_to_out=False, use_unified=True,
                use_fused3=True, fuse_up_act=up_act_ok, skip_out_gather=True,
            )
            ext.wait_inject_split_reduce_add_exl3(
                ack_d, req_d, stg_d, seq_dev, out_f3, route, remapped,
                route, remapped, remapped, c_down, tok_cnt, tok_src,
                D, T, False, err_d, int(500e6),
            )
            torch.cuda.synchronize(dev)
            assert not torch.isnan(out_f3).any(), f"NaN in Fusion 1+2+3 output at T={T}!"
            ulp, bdiff = _bf16_max_ulp(out_f3, out_base)
            max_abs = float((out_f3.float() - out_base.float()).abs().max().item())
            cos = float(F.cosine_similarity(out_f3.float().reshape(1, -1), out_base.float().reshape(1, -1)).item())
            # Also check exact 0-bit-diff against single-round FP32 reference!
            out_fp32_ref = torch.zeros((T, HIDDEN), dtype=torch.float32, device=dev)
            tc_cpu = tok_cnt[:T].cpu().tolist()
            ts_cpu = tok_src[:T].cpu().tolist()
            rem_cpu = remapped.cpu().tolist()
            c_down_2d = c_down.view(-1, HIDDEN)
            for t_i in range(T):
                for j_i in range(tc_cpu[t_i]):
                    out_fp32_ref[t_i] += c_down_2d[ts_cpu[t_i][j_i]].float()
                for j_i in range(TOPK):
                    p_i = t_i * TOPK + j_i
                    if 0 <= rem_cpu[p_i] < D:
                        out_fp32_ref[t_i] += route[p_i].float()
            exact_ulp, exact_bdiff = _bf16_max_ulp(out_f3, out_fp32_ref.to(torch.bfloat16))
            print(
                f"  T={T}: Fusion1+2+3 vs FP32-ref -> bit_diffs={exact_bdiff}/{out_f3.numel()} (ulp={exact_ulp}) | "
                f"vs 2-round base: cos={cos:.7f}, max_abs={max_abs:.5f}",
                flush=True,
            )
            assert exact_bdiff == 0, f"Fusion1+2+3 differed from exact single-round FP32 ref at T={T}: bdiff={exact_bdiff}"
            assert cos >= 0.99999, f"Cosine too low vs 2-round baseline at T={T}: cos={cos}"

        # ---------------------------------------------------------------------
        # 3. CUDA Graph Capture & 100x Replay Bit-Exactness (T=2 and T=8)
        # ---------------------------------------------------------------------
        print("\n--- 3. CUDA Graph Capture & 100x Replay (T=2, T=8) ---", flush=True)
        for T in (2, 8):
            x_cg = x_real[:T].clone()
            ids_cg, w_cg = make_routing(T, mix_pool)
            out_cg = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
            out_eg = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
            c_down, tok_cnt, tok_src = rt.get_decode_exl3_buffers(dev)
            route_cg = torch.zeros((T * TOPK, HIDDEN), dtype=torch.bfloat16, device=dev)
            rem_cg = torch.full((T * TOPK,), D + 1, dtype=torch.int32, device=dev)  # n_src=0 test inside CG!

            s = torch.cuda.Stream(device=dev)
            with torch.cuda.stream(s):
                rt.decode(0, x_cg, ids_cg, w_cg, out_eg, add_to_out=False, use_unified=True,
                          use_fused3=True, fuse_up_act=up_act_ok, skip_out_gather=True)
                ext.wait_inject_split_reduce_add_exl3(
                    ack_d, req_d, stg_d, seq_dev, out_eg, route_cg, rem_cg,
                    route_cg, rem_cg, rem_cg, c_down, tok_cnt, tok_src,
                    D, T, False, err_d, int(500e6),
                )
            s.synchronize()

            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg, stream=s):
                rt.decode(0, x_cg, ids_cg, w_cg, out_cg, add_to_out=False, use_unified=True,
                          use_fused3=True, fuse_up_act=up_act_ok, skip_out_gather=True)
                ext.wait_inject_split_reduce_add_exl3(
                    ack_d, req_d, stg_d, seq_dev, out_cg, route_cg, rem_cg,
                    route_cg, rem_cg, rem_cg, c_down, tok_cnt, tok_src,
                    D, T, False, err_d, int(500e6),
                )

            x_cg.copy_(x_real[8 : 8 + T])
            out_cg.fill_(float("nan"))
            for _ in range(100):
                cg.replay()
            rt.decode(0, x_cg, ids_cg, w_cg, out_eg, add_to_out=False, use_unified=True, use_fused3=False)
            torch.cuda.synchronize(dev)
            ulp, bdiff = _bf16_max_ulp(out_cg, out_eg)
            act_nz = int(ws.act_done.abs().sum().item())
            print(f"  CG 100x replay T={T}: bit_diff={bdiff}/{out_cg.numel()} (ulp={ulp}), act_done_sum={act_nz}", flush=True)
            assert bdiff == 0 and act_nz == 0, f"CG replay mismatch T={T}: bdiff={bdiff}, act_nz={act_nz}"

        # ---------------------------------------------------------------------
        # 4. Exact GPU Latency Benchmark (us/L & projected 92-layer ms/step)
        # ---------------------------------------------------------------------
        print(f"\n--- 4. Decode Latency Benchmark (median of {args.iters} iters, us/L) ---", flush=True)
        for T in (1, 2, 4, 7, 8):
            x, ids, w = routings[T]
            out_b = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
            c_down, tok_cnt, tok_src = rt.get_decode_exl3_buffers(dev)
            route_b = torch.zeros((T * TOPK, HIDDEN), dtype=torch.bfloat16, device=dev)
            rem_b = torch.full((T * TOPK,), D + 1, dtype=torch.int32, device=dev)

            def run_base():
                rt.decode(0, x, ids, w, out_b, add_to_out=False, use_unified=True, use_fused3=False)
                ext.wait_inject_split_reduce_add(
                    ack_d, req_d, stg_d, seq_dev, out_b, route_b, rem_b,
                    route_b, rem_b, rem_b, D, T, False, err_d, int(500e6),
                )

            def run_f4():
                rt.decode(0, x, ids, w, out_b, add_to_out=False, use_unified=True,
                          use_fused3=True, fuse_up_act=False, skip_out_gather=True)
                ext.wait_inject_split_reduce_add_exl3(
                    ack_d, req_d, stg_d, seq_dev, out_b, route_b, rem_b,
                    route_b, rem_b, rem_b, c_down, tok_cnt, tok_src,
                    D, T, False, err_d, int(500e6),
                )

            us_base = _bench_us(dev, run_base, iters=args.iters)
            us_f4 = _bench_us(dev, run_f4, iters=args.iters)
            line = f"  T={T}: base(7L)={us_base:6.1f} us/L | fused(4L)={us_f4:6.1f} us/L (save={(us_base-us_f4)*92/1000:+.2f} ms/step)"
            if up_act_ok:
                def run_f3():
                    rt.decode(0, x, ids, w, out_b, add_to_out=False, use_unified=True,
                              use_fused3=True, fuse_up_act=True, skip_out_gather=True)
                    ext.wait_inject_split_reduce_add_exl3(
                        ack_d, req_d, stg_d, seq_dev, out_b, route_b, rem_b,
                        route_b, rem_b, rem_b, c_down, tok_cnt, tok_src,
                        D, T, False, err_d, int(500e6),
                    )
                us_f3 = _bench_us(dev, run_f3, iters=args.iters)
                line += f" | fused(3L)={us_f3:6.1f} us/L ({us_base/us_f3:.2f}x, save={(us_base-us_f3)*92/1000:+.2f} ms/step)"
            print(line, flush=True)
    finally:
        for h in (req_h, ack_h, stg_h, err_h):
            ext.free_mapped(h)

    print("\n=== ALL r17 EXL3 MoE 3-FUSION GPU-0 GATE TESTS PASSED ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
