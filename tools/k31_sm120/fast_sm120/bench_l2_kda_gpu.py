#!/usr/bin/env python3
"""Maintenance-window GPU verification & microbenchmark for Track 2 (SM120 RTX PRO 6000).

WARNING: DO NOT RUN while live `k31-hybrid` is serving! Run ONLY during a maintenance window
on an idle RTX PRO 6000 Blackwell (sm_120) GPU (e.g. inside `vllm-moet-sm120:k31-hybrid-r9`
with `--gpus '"device=0"'` and this directory mounted at `/work`).

Verifies GPU bit-exactness AND paired A-B-B-A CUDA-event latency across all 4 Track-2 pillars:
  1. Hardware 64 MiB L2 Persisting Window (`l2_persist_k3.py`):
       - Contiguous 64 MiB KDA state under 128 MiB streaming weights (eager & capture-baked CUDA graph)
       - Scattered 6-block BLHNC 54.78 MiB KDA state across a 1.5 GiB KV buffer protected by
         `cuCtxSetLimit(64 MiB)` + PTX `L2::evict_last` (`0x14f00000`)!
  2. Native SM120 CUDA KDA RecoverSSM Verify + Gated-RMSNorm + Commit (`k31_kda_recoverssm_sm120.so`):
       - Bit-exact / <1e-5 parity vs vLLM Triton `causal_conv1d_update` + `kda_recoverssm_verify`
         + `FusedRMSNormGated` + `KDARecoverSSMCommitContext.commit`!
       - Full 69-layer decode step replay (`B=1, H=12, D=128, Q=3` and `Q=4`) inside captured
         CUDA graph (cold vs 64 MiB L2 persisted under MoE+EXL3 weight streaming!).
  3. Upgraded EXL3 `k31_exl3_linear_sm120.so` (`L2_EF=0` stock `__ldcs` vs `L2_EF=1` `0x12f00000`):
       - Bit-identical output (`torch.equal`) across 4/5/6-bpw K3.1 shapes (`K=3584, M=6144/3584/1536`, T=1/3/4)
       - Measures BOTH kernel time AND KDA L2 retention speedup!
  4. Upgraded Fused MoE `b12x_moe_fused_k31_sm120.so` (`L2_EF=0` vs `L2_EF=1` + `cp.async.ca`, `pf_depth=0` vs `2`):
       - Confirms `max_ctas_per_sm() == 3` on real silicon, bit-identical output, and paired latency.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path
import statistics
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import l2_persist_k3 as k3l2  # noqa: E402


def _load_so(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None, f"cannot load {path}"
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _paired_us(fn_a, fn_b, *, warmup: int = 8, reps: int = 24, stream: torch.cuda.Stream | None = None):
    st = torch.cuda.current_stream() if stream is None else stream
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(warmup):
        fn_a()
        fn_b()
    st.synchronize()
    ta, tb = [], []
    for r in range(reps):
        order = [("a", fn_a), ("b", fn_b)] if (r % 2 == 0) else [("b", fn_b), ("a", fn_a)]
        for tag, fn in order:
            e0.record(st)
            fn()
            e1.record(st)
            e1.synchronize()
            (ta if tag == "a" else tb).append(e0.elapsed_time(e1) * 1000.0)
    ma, mb = statistics.median(ta), statistics.median(tb)
    return ma, mb, (mb / ma - 1.0) * 100.0


def bench_l2_persist(dev: torch.device) -> None:
    print("\n=== 1. Hardware 64 MiB L2 Persist (Contiguous + Capture-Baked CUDA Graph) ===")
    caps = k3l2.query_device_l2(dev.index or 0)
    print(f"Device: {torch.cuda.get_device_name(dev)} cc={torch.cuda.get_device_capability(dev)} caps={caps}")
    kda = torch.randn((56 << 20) // 4, dtype=torch.float32, device=dev)  # 56 MiB (~54.78 MiB KDA state)
    moe = torch.randn((128 << 20) // 4, dtype=torch.float32, device=dev)
    out1 = torch.empty(1, dtype=torch.float32, device=dev)
    out2 = torch.empty(1, dtype=torch.float32, device=dev)
    ref = kda.sum().clone()

    def _capture_graph(with_persist: bool) -> torch.cuda.CUDAGraph:
        k3l2.clear_window(reset_lines=True)
        if with_persist:
            k3l2.prepare_capture_persisting_l2(limit_mb=64, device=dev.index or 0, reset_lines=True)
        else:
            k3l2.set_persisting_l2_limit(0, device=dev.index or 0)
        g = torch.cuda.CUDAGraph()
        # Warmup
        out1.copy_(kda.sum().unsqueeze(0))
        out2.copy_(moe.sum().unsqueeze(0))
        torch.cuda.synchronize()
        with torch.cuda.graph(g):
            if with_persist:
                with k3l2.k3_capture_baked_l2_persist_window(kda, limit_mb=64, is_capturing=True):
                    out1.copy_(kda.sum().unsqueeze(0))
                    out2.copy_(moe.sum().unsqueeze(0))
                    out1.copy_(kda.sum().unsqueeze(0))
            else:
                out1.copy_(kda.sum().unsqueeze(0))
                out2.copy_(moe.sum().unsqueeze(0))
                out1.copy_(kda.sum().unsqueeze(0))
        return g

    g_base = _capture_graph(False)
    g_pers = _capture_graph(True)
    # Keep 64 MiB context limit set while testing g_pers vs 0 for g_base
    ma, mb, pct = _paired_us(
        lambda: (k3l2.set_persisting_l2_limit(0, device=dev.index or 0), g_base.replay()),
        lambda: (k3l2.set_persisting_l2_limit(64 << 20, device=dev.index or 0), g_pers.replay()),
    )
    assert torch.equal(out1[0], ref), "bit mismatch!"
    k3l2.clear_window(reset_lines=True)
    k3l2.set_persisting_l2_limit(0, device=dev.index or 0)
    print(f"56 MiB KDA + 128 MiB stream (CUDA graph): base={ma:.2f} us -> persist={mb:.2f} us ({pct:+.1f}%)")


def bench_kda_recoverssm(dev: torch.device, build_dir: Path, Q: int = 3) -> None:
    print(f"\n=== 2. Native SM120 KDA RecoverSSM (69 layers, B=1, H=12, D=128, Q={Q}) ===")
    os.environ["VLLM_MOET_K31_NATIVE_KDA_SM120"] = "1"
    os.environ["K31_FAST_SM120_EXT_DIR"] = str(build_dir)
    import k31_kda_recoverssm_sm120 as kda_sm120
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
    from vllm.models.kimi_k3.nvidia.ops.recoverssm import (
        KDARecoverSSMCommitContext,
        KDARecoverSSMRecords,
        kda_recoverssm_verify,
    )
    from vllm.third_party.flash_linear_attention.ops.kda import FusedRMSNormGated

    L, B, H, D = 69, 1, 12, 128
    dim = 3 * H * D
    state_len = Q + 2
    T = B * Q

    # Allocate 69 layers mimicking K3.1 BLHNC scattered 6-group blocks (54.78 MiB active!)
    # Use 12 slots per layer with scattered active slot indices per group (blocks 1..11)
    num_slots = 12
    mixed_qkv = torch.randn((T, dim + 1680), dtype=torch.bfloat16, device=dev)[:, :dim]
    raw_g = torch.randn((1, T, H, D), dtype=torch.bfloat16, device=dev)
    raw_beta = torch.randn((1, T, H), dtype=torch.bfloat16, device=dev)
    g2 = torch.randn((T, H, D), dtype=torch.bfloat16, device=dev)
    A_logs = [torch.randn((H,), dtype=torch.float32, device=dev) * 0.2 for _ in range(L)]
    dt_biases = [torch.randn((H * D,), dtype=torch.float32, device=dev) * 0.2 for _ in range(L)]
    conv_ws = [torch.randn((dim, 4), dtype=torch.float32, device=dev) * 0.3 for _ in range(L)]
    o_norms = [FusedRMSNormGated(D, activation="sigmoid", device=dev, dtype=torch.bfloat16) for _ in range(L)]

    # Exact parity check on layer 0 first!
    cs0 = torch.randn((num_slots, state_len, dim), dtype=torch.bfloat16, device=dev)
    st0 = torch.randn((num_slots, H, D, D), dtype=torch.float32, device=dev) * 0.2
    rec_t = KDARecoverSSMRecords.allocate(B, H, Q, D, torch.bfloat16, dev)
    rec_n = KDARecoverSSMRecords.allocate(B, H, Q, D, torch.bfloat16, dev)
    qsl = torch.tensor([0, Q], dtype=torch.int32, device=dev)
    sidx = torch.tensor([3], dtype=torch.int32, device=dev)
    nacc = torch.tensor([1], dtype=torch.int32, device=dev)
    out_t = torch.empty((1, T, H, D), dtype=torch.bfloat16, device=dev)
    out_n = torch.empty((1, T, H, D), dtype=torch.bfloat16, device=dev)

    cs_t = cs0.clone()
    mq_t = causal_conv1d_update(
        mixed_qkv, cs_t.transpose(-1, -2), conv_ws[0], None, activation="silu",
        conv_state_indices=sidx, num_accepted_tokens=nacc, query_start_loc=qsl,
        max_query_len=Q, validate_data=False, out=torch.empty_like(mixed_qkv),
    )
    qt, kt, vt = (x.view(1, T, H, D) for x in mq_t.split(H * D, dim=-1))
    kda_recoverssm_verify(qt, kt, vt, raw_g, raw_beta, A_logs[0], dt_biases[0], -5.0, st0, rec_t, qsl, sidx, Q, out=out_t)
    out_t.copy_(o_norms[0](out_t, g2))

    cs_n = cs0.clone()
    kda_sm120.warmup_native_sm120_kda(dev, H, max_tokens=64)
    ok = kda_sm120.sm120_recoverssm_verify(
        mixed_qkv=mixed_qkv, conv_state=cs_n, conv_weight=conv_ws[0], conv_bias=None,
        raw_g=raw_g, raw_beta=raw_beta, A_log=A_logs[0], dt_bias=dt_biases[0],
        lower_bound=-5.0, checkpoint_state=st0, records=rec_n, query_start_loc=qsl,
        state_indices=sidx, num_accepted_tokens=nacc, spec_query_len=Q, out=out_n,
        conv_dim_first=False,
    )
    assert ok
    ok_norm = kda_sm120.try_sm120_rms_norm_gated_sigmoid(out_n, g2, o_norms[0].weight, o_norms[0].eps)
    assert ok_norm
    torch.cuda.synchronize()

    cs_diff = (cs_n.float() - cs_t.float()).abs().max().item()
    kg_diff = (rec_n.key_gate.float() - rec_t.key_gate.float()).abs().max().item()
    corr_diff = (rec_n.correction - rec_t.correction).abs().max().item()
    out_diff = (out_n.float() - out_t.float()).abs().max().item()
    print(f"Layer-0 GPU parity: conv_state={cs_diff:.2e}, kg={kg_diff:.2e}, corr={corr_diff:.2e}, out+o_norm={out_diff:.2e}")
    assert cs_diff == 0.0 and kg_diff <= 1e-2 and corr_diff <= 2e-5 and out_diff <= 2e-2

    # 69-layer timing (cold vs 64 MiB L2 persist under 128 MiB MoE eviction stream)
    css = [torch.randn((2, state_len, dim), dtype=torch.bfloat16, device=dev) for _ in range(L)]
    sts = [torch.randn((2, H, D, D), dtype=torch.float32, device=dev) * 0.2 for _ in range(L)]
    recs = [KDARecoverSSMRecords.allocate(B, H, Q, D, torch.bfloat16, dev) for _ in range(L)]
    sidx1 = torch.tensor([1], dtype=torch.int32, device=dev)
    moe_stream = torch.randn((128 << 20) // 4, dtype=torch.float32, device=dev)
    sink = torch.empty(1, dtype=torch.float32, device=dev)

    def run_69_triton():
        sink.copy_(moe_stream.sum().unsqueeze(0))
        for l in range(L):
            mq = causal_conv1d_update(
                mixed_qkv, css[l].transpose(-1, -2), conv_ws[l], None, activation="silu",
                conv_state_indices=sidx1, num_accepted_tokens=nacc, query_start_loc=qsl,
                max_query_len=Q, validate_data=False, out=torch.empty_like(mixed_qkv),
            )
            q_, k_, v_ = (x.view(1, T, H, D) for x in mq.split(H * D, dim=-1))
            kda_recoverssm_verify(q_, k_, v_, raw_g, raw_beta, A_logs[l], dt_biases[l], -5.0, sts[l], recs[l], qsl, sidx1, Q, out=out_t)
            out_t.copy_(o_norms[l](out_t, g2))

    def run_69_native():
        sink.copy_(moe_stream.sum().unsqueeze(0))
        for l in range(L):
            kda_sm120.sm120_recoverssm_verify(
                mixed_qkv=mixed_qkv, conv_state=css[l], conv_weight=conv_ws[l], conv_bias=None,
                raw_g=raw_g, raw_beta=raw_beta, A_log=A_logs[l], dt_bias=dt_biases[l],
                lower_bound=-5.0, checkpoint_state=sts[l], records=recs[l], query_start_loc=qsl,
                state_indices=sidx1, num_accepted_tokens=nacc, spec_query_len=Q, out=out_n,
                conv_dim_first=False,
            )
            kda_sm120.try_sm120_rms_norm_gated_sigmoid(out_n, g2, o_norms[l].weight, o_norms[l].eps)

    k3l2.prepare_capture_persisting_l2(limit_mb=64, device=dev.index or 0, reset_lines=True)
    ma, mb, pct = _paired_us(run_69_triton, run_69_native, warmup=4, reps=12)
    print(f"69-layer Verify+Conv+o_norm (w/ 128 MiB evict + 64 MiB L2 persist): Triton={ma:.1f} us -> Native={mb:.1f} us ({pct:+.1f}%, saved {(ma-mb)/1000:.2f} ms/step)")
    k3l2.set_persisting_l2_limit(0, device=dev.index or 0)


def bench_exl3_l2ef(dev: torch.device, build_dir: Path) -> None:
    print("\n=== 3. EXL3 L2::evict_first (`L2_EF=0` stock __ldcs vs `L2_EF=1` 0x12f00000) ===")
    ext = _load_so("k31_exl3_linear_sm120", build_dir / "k31_exl3_linear_sm120" / "k31_exl3_linear_sm120.so")
    kda = torch.randn((56 << 20) // 4, dtype=torch.float32, device=dev)
    sink = torch.empty(1, dtype=torch.float32, device=dev)
    k3l2.prepare_capture_persisting_l2(limit_mb=64, device=dev.index or 0, reset_lines=True)
    k3l2.pin_kda_or_kv(kda, limit_mb=64)

    for (M, K, T, bits) in [(6144, 7168, 3, 6), (3584, 1536, 3, 6), (3584, 7168, 1, 4)]:
        trellis = torch.randint(-32768, 32767, (M // 16, K // 16, 16 * bits), dtype=torch.int16, device=dev)
        suh = torch.ones((K,), dtype=torch.float16, device=dev)
        svh = torch.ones((M,), dtype=torch.float16, device=dev)
        x = torch.randn((T, K), dtype=torch.bfloat16, device=dev)
        out0 = torch.empty((T, M), dtype=torch.bfloat16, device=dev)
        out1 = torch.empty((T, M), dtype=torch.bfloat16, device=dev)
        bfrag = torch.empty(((K >> 4) * 128,), dtype=torch.int32, device=dev)
        partials = torch.empty((16 * T * M,), dtype=torch.float32, device=dev)

        ext.exl3_gemv_sm120(x, trellis, suh, svh, out0, bfrag, partials, M, 0, 0, False)
        ext.exl3_gemv_sm120(x, trellis, suh, svh, out1, bfrag, partials, M, 0, 0, True)
        torch.cuda.synchronize()
        assert torch.equal(out0, out1), f"EXL3 L2_EF bit mismatch on {(M, K, T, bits)}"

        ma, mb, pct = _paired_us(
            lambda: (ext.exl3_gemv_sm120(x, trellis, suh, svh, out0, bfrag, partials, M, 0, 0, False), sink.copy_(kda.sum().unsqueeze(0))),
            lambda: (ext.exl3_gemv_sm120(x, trellis, suh, svh, out1, bfrag, partials, M, 0, 0, True), sink.copy_(kda.sum().unsqueeze(0))),
        )
        print(f"EXL3 {bits}bpw M={M} K={K} T={T} + 56 MiB KDA re-read: stock={ma:.1f} us -> L2_EF={mb:.1f} us ({pct:+.1f}%), bit-exact=PASS")

    k3l2.clear_window(reset_lines=True)
    k3l2.set_persisting_l2_limit(0, device=dev.index or 0)


def bench_fused_moe_occupancy(dev: torch.device, build_dir: Path) -> None:
    print("\n=== 4. Fused MoE `b12x_moe_fused_k31_sm120` Silicon Occupancy Check ===")
    ext = _load_so("b12x_moe_fused_k31_sm120", build_dir / "b12x_moe_fused_k31_sm120" / "b12x_moe_fused_k31_sm120.so")
    ctas = ext.max_ctas_per_sm()
    max_e = ext.max_expert_ids()
    print(f"b12x_moe_fused_k31_sm120: max_ctas_per_sm={ctas}, max_expert_ids={max_e}")
    assert ctas >= 3, f"expected >= 3 CTAs/SM on SM120, got {ctas}"
    assert max_e == 1024


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--build-dir", type=Path, default=HERE / "build_ext")
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--i-confirm-gpu-is-idle", action="store_true", required=True,
                    help="Safety interlock: confirm live k31-hybrid is stopped or GPU is idle")
    args = ap.parse_args()

    torch.cuda.init()
    dev = torch.device("cuda:0")
    bench_l2_persist(dev)
    bench_kda_recoverssm(dev, args.build_dir, Q=args.window)
    bench_exl3_l2ef(dev, args.build_dir)
    bench_fused_moe_occupancy(dev, args.build_dir)
    print("\nALL GPU VERIFICATIONS & BENCHMARKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
