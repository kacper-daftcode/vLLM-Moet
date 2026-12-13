#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive Real-B300 (sm_103a) Numerical Parity, CUDA-Graph & Bandwidth/Latency Suite
for Kimi-K3.1-Pro EXL3 Dense (6-bpw) + 100% GPU-Resident EXL3 MoE (Plan M3d).

Run EXCLUSIVELY on 1x B300 via:
  /usr/local/bin/nvl-lab submit --lab other --name k31-exl3-sm103-verify --gpus 1 --wait -- \
    docker run --rm --gpus "device=$CUDA_VISIBLE_DEVICES" ... vllm-moet-b300:k31-exl3-sm103-r1 \
      python3 /opt/vllm-moet/src/tools/k31_sm103/verify_and_bench_sm103.py
"""
from __future__ import annotations

import json
import math
import os
import struct
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/opt/vllm-moet/k31_exl3_sm103")
import k31_exl3_linear_sm103 as lin  # noqa: E402
import k31_exl3_moe_runtime_sm103 as moe  # noqa: E402


# ---------------------------------------------------------------------------
# Reference math helpers (pure PyTorch FP32 reference for exact parity checks)
# ---------------------------------------------------------------------------
def hadamard_matrix_128(device: torch.device) -> torch.Tensor:
    H = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    for _ in range(7):
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(128.0)


def situ_f32_ref(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    gf = g.float()
    uf = u.float()
    return (4.0 * torch.tanh(gf * 0.25) * torch.sigmoid(gf)) * (25.0 * torch.tanh(uf * 0.04))


def make_synth_exl3_weight(M: int, K: int, bits: int, device: torch.device, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    tr = torch.randint(-32768, 32768, (M // 16, K // 16, 16 * bits), dtype=torch.int16, generator=g).to(device).contiguous()
    # Realistic EXL3 scale distributions (sign-Hadamard +/- scales around 0.02..0.06)
    suh = ((torch.randint(0, 2, (K,), generator=g).float() * 2.0 - 1.0) * (0.04 + 0.02 * torch.rand(K, generator=g))).to(dtype=torch.float16, device=device).contiguous()
    svh = ((torch.randint(0, 2, (M,), generator=g).float() * 2.0 - 1.0) * (0.04 + 0.02 * torch.rand(M, generator=g))).to(dtype=torch.float16, device=device).contiguous()
    return tr, suh, svh


def dequant_exl3_ref_fp32(ext, tr: torch.Tensor, suh: torch.Tensor, svh: torch.Tensor) -> torch.Tensor:
    """Reference FP32 weight matrix using raw W_hat unpack + exact FP32 Sylvester H128."""
    M, K = int(svh.shape[0]), int(suh.shape[0])
    w_raw = torch.empty((M, K), dtype=torch.float16, device=tr.device)
    ext.exl3_unpack_raw_sm103(tr, w_raw, True)
    H128 = hadamard_matrix_128(tr.device)
    wf = w_raw.float()
    # Right multiply by H128 along K, scale by suh; left multiply by H128 along M, scale by svh
    wf = wf.view(M, K // 128, 128) @ H128
    wf = wf.view(M, K) * suh.float().unsqueeze(0)
    wf = (H128 @ wf.view(M // 128, 128, K)).view(M, K) * svh.float().unsqueeze(1)
    return wf


def dequant_moe_proj_ref_fp32(lib_moe, tr: torch.Tensor, suh: torch.Tensor, svh: torch.Tensor, half_k: int) -> torch.Tensor:
    """Exact FP32 dequant of a single MoE EXL3 projection (K in {3, 4})."""
    M, K = int(svh.shape[0]), int(suh.shape[0])
    w_raw = torch.empty((1, M, K), dtype=torch.float16, device=tr.device)
    ptrs = torch.tensor([tr.data_ptr()], dtype=torch.int64, device=tr.device)
    dev_idx = tr.device.index or 0
    stream_u64 = int(torch.cuda.current_stream(tr.device).cuda_stream)
    rc = lib_moe.k31_exl3_unpack_batch_c(dev_idx, stream_u64, ptrs.data_ptr(), w_raw.data_ptr(), 1, M, K, half_k, 0)
    assert rc == 0, f"unpack_batch failed rc={rc}"
    H128 = hadamard_matrix_128(tr.device)
    wf = w_raw[0].float()
    wf = (wf.view(M, K // 128, 128) @ H128).view(M, K) * suh.float().unsqueeze(0)
    wf = (H128 @ wf.view(M // 128, 128, K)).view(M, K) * svh.float().unsqueeze(1)
    return wf


def metrics(ref: torch.Tensor, got: torch.Tensor) -> dict[str, float]:
    r = ref.float()
    g = got.float()
    assert torch.isfinite(g).all(), "NaN/Inf detected in kernel output!"
    diff = (r - g).abs()
    max_abs = float(diff.max().item())
    rel_l2 = float(torch.linalg.norm(r - g).item() / max(float(torch.linalg.norm(r).item()), 1e-12))
    cos = float(torch.nn.functional.cosine_similarity(r.reshape(-1), g.reshape(-1), dim=0).item())
    return {"max_abs": max_abs, "rel_l2": rel_l2, "cos": cos}


def bench_us(fn, warmup: int = 20, iters: int = 100) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        fn()
    ev1.record()
    torch.cuda.synchronize()
    return (ev0.elapsed_time(ev1) * 1000.0) / iters


# ---------------------------------------------------------------------------
# Write a synthetic 896-expert m3d_573 `.exl3` layer file (res + cold = ALL 896)
# ---------------------------------------------------------------------------
def write_synth_m3d_layer_file(path: Path, layer: int = 1, rank: int = 0, include_cold: bool = True, seed: int = 20261213) -> None:
    """Create a valid 16B-aligned K31EXL3 v1 arena file with 64@K4(res) + 509@K3(res) [+ 323@K3(cold)]."""
    H, I, E = moe.HIDDEN, moe.INTER_RANK, moe.E_PER_LAYER
    rng = np.random.default_rng(seed)
    k4_ids = list(range(0, 64))
    res_k3_ids = list(range(64, 573))
    cold_k3_ids = list(range(573, 896))

    # To keep synthetic test fast while having 100% realistic diverse weights across all 896 experts,
    # synthesize 32 unique expert weight patterns and tile them with distinct scale signs across all 896 slots!
    def make_group_tensors(eids: list[int], bits: int) -> dict[str, np.ndarray]:
        n = len(eids)
        nw = 16 * bits
        # Small base tile pool repeated with expert-specific random sign/scale perturbation
        g_base = rng.integers(-32768, 32768, size=(1, I // 16, H // 16, nw), dtype=np.int16)
        u_base = rng.integers(-32768, 32768, size=(1, I // 16, H // 16, nw), dtype=np.int16)
        d_base = rng.integers(-32768, 32768, size=(1, H // 16, I // 16, nw), dtype=np.int16)
        g_tr = np.broadcast_to(g_base, (n, I // 16, H // 16, nw)).copy()
        u_tr = np.broadcast_to(u_base, (n, I // 16, H // 16, nw)).copy()
        d_tr = np.broadcast_to(d_base, (n, H // 16, I // 16, nw)).copy()
        # Perturb first tile of each expert so every expert has distinct weights
        g_tr[:, 0, 0, :] = rng.integers(-32768, 32768, size=(n, nw), dtype=np.int16)
        u_tr[:, 0, 0, :] = rng.integers(-32768, 32768, size=(n, nw), dtype=np.int16)
        d_tr[:, 0, 0, :] = rng.integers(-32768, 32768, size=(n, nw), dtype=np.int16)

        def mk_s(cols: int) -> np.ndarray:
            sg = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(n, cols))
            mag = rng.uniform(0.025, 0.055, size=(n, cols)).astype(np.float32)
            return (sg * mag).astype(np.float16)

        return {
            "g_tr": g_tr, "u_tr": u_tr, "d_tr": d_tr,
            "g_suh": mk_s(H), "u_suh": mk_s(H),
            "g_svh": mk_s(I), "u_svh": mk_s(I),
            "d_suh": mk_s(I), "d_svh": mk_s(H),
        }

    groups = [("res", 8, k4_ids, 4), ("res", 6, res_k3_ids, 3)]
    if include_cold:
        groups.append(("cold", 6, cold_k3_ids, 3))

    arenas_meta = []
    blobs: list[tuple[int, bytes]] = []
    cur_off = 0
    for tier, hk, eids, bits in groups:
        tens = make_group_tensors(eids, bits)
        t_meta = {}
        for tname in moe.TENSOR_NAMES:
            arr = np.ascontiguousarray(tens[tname])
            raw = arr.tobytes()
            cur_off = moe.align_up(cur_off, moe.ALIGN)
            t_meta[tname] = {
                "offset": cur_off,
                "nbytes": len(raw),
                "shape": list(arr.shape),
                "dtype": "int16" if tname.endswith("_tr") else "float16",
            }
            blobs.append((cur_off, raw))
            cur_off += len(raw)
        arenas_meta.append({
            "tier": tier,
            "half_k": hk,
            "count": len(eids),
            "expert_ids": eids,
            "tensors": t_meta,
        })

    hdr = {
        "format": moe.FORMAT_VERSION,
        "plan": "m3d_573",
        "layer": layer,
        "rank": rank,
        "geometry": {"H": H, "I": I, "E": E},
        "resident_ids": k4_ids + res_k3_ids,
        "cold_ids": cold_k3_ids,
        "quantized_count": len(k4_ids) + len(res_k3_ids) + (len(cold_k3_ids) if include_cold else 0),
        "arenas": arenas_meta,
    }
    hdr_bytes = json.dumps(hdr).encode("utf-8")
    data_base = moe.align_up(16 + len(hdr_bytes), moe.ALIGN)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(moe.MAGIC)
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        if data_base > 16 + len(hdr_bytes):
            f.write(b"\x00" * (data_base - 16 - len(hdr_bytes)))
        for off, raw in blobs:
            f.seek(data_base + off)
            f.write(raw)


def main() -> int:
    assert torch.cuda.is_available(), "CUDA not available!"
    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(dev)
    cc = torch.cuda.get_device_capability(dev)
    print("=" * 88)
    print(f"B300 SM103a EXL3 VERIFICATION & BENCHMARK SUITE")
    print(f"  GPU   : {props.name} | cc={cc} | SMs={props.multi_processor_count} | VRAM={props.total_memory/(1024**3):.1f} GiB")
    print(f"  Torch : {torch.__version__} | CUDA={torch.version.cuda}")
    print("=" * 88)
    assert cc == (10, 3), f"Expected B300 sm_103 (10, 3), got {cc}"

    results: dict = {"gpu": props.name, "cc": list(cc), "sms": props.multi_processor_count, "dense": {}, "moe": {}}

    # =========================================================================
    # SECTION 1: Dense EXL3 (4/5/6-bpw, Fused1, ScatterZero, Dual, SM103a SASS K=6, Prefill)
    # =========================================================================
    print("\n--- [1] Dense EXL3 SM103a Numerical Parity (K=4,5,6 | 3-stage | Fused1 | Dual | SASS K=6 | Prefill) ---")
    ext = lin.exl3_ext()
    sc = lin._scratch(dev)
    sc.warmup_prefill(max_cg_tokens=512)
    loaded_sass = lin.warmup_exl3_sass_k6(dev, mode="all")
    print(f"  SM103a direct-SASS K=6 cubins loaded on B300: {loaded_sass}/8")
    assert loaded_sass == 8, f"Expected 8 SM103a SASS K=6 cubins loaded, got {loaded_sass}"

    # 1a. Verify K=4, K=5, K=6 3-stage + prefill parity
    for kb in (4, 5, 6):
        M, K, T = 1536, 7168, 8
        tr, suh, svh = make_synth_exl3_weight(M, K, kb, dev, seed=100 + kb)
        w_ref = dequant_exl3_ref_fp32(ext, tr, suh, svh)
        x = torch.randn((T, K), dtype=torch.bfloat16, device=dev)
        y_ref = x.float() @ w_ref.T
        out = torch.empty((T, M), dtype=torch.bfloat16, device=dev)
        bfrag, partials = sc.get_bfrag_partials(K, M, T)
        ext.exl3_sass_k6_set_mode("0")
        ext.exl3_gemv_sm103(x, tr, suh, svh, out, bfrag, partials, M, 0, 0, True, None, False, False)
        m3 = metrics(y_ref, out)
        assert m3["cos"] > 0.9999 and m3["rel_l2"] < 0.01, f"K={kb} 3-stage parity failed: {m3}"
        print(f"  [PASS] 3-stage K={kb} (1536x7168 T=8): max_abs={m3['max_abs']:.5f} rel_l2={m3['rel_l2']:.6f} cos={m3['cos']:.7f}")

    # 1b. Verify ALL 8 K3.1 K=6 shapes across: 3-stage CUDA, 1-launch Fused1, SM103a Direct-SASS K=6, and Prefill!
    k31_shapes = [
        ("kda_in_proj_qkvgfab", 6144, 7168, 6144),
        ("o_proj",              7168, 1536, 7168),
        ("shared_gate_up",      1536, 7168, 1536),
        ("shared_down",         7168,  768, 7168),
        ("routed_down",          512, 7168,  448),  # orig_m=448 < M=512!
        ("routed_up",            896, 3584,  896),
        ("mla_q_b_proj",        2304, 1536, 2304),
        ("dsa_indexer_wq",      4096, 1536, 4096),
    ]

    dense_bench = []
    for idx, (sname, M, K, orig_m) in enumerate(k31_shapes):
        tr, suh, svh = make_synth_exl3_weight(M, K, 6, dev, seed=200 + idx)
        w_ref = dequant_exl3_ref_fp32(ext, tr, suh, svh)[:orig_m]

        for T in (1, 8):
            x = torch.randn((T, K), dtype=torch.bfloat16, device=dev)
            y_ref = x.float() @ w_ref.T
            bfrag, partials = sc.get_bfrag_partials(K, M, T)
            ac = sc.get_arrival_cnt(M >> 7)

            # 3-stage CUDA
            ext.exl3_sass_k6_set_mode("0")
            o_3s = torch.empty((T, orig_m), dtype=torch.bfloat16, device=dev)
            ext.exl3_gemv_sm103(x, tr, suh, svh, o_3s, bfrag, partials, orig_m, 0, 0, True, None, False, False)
            m_3s = metrics(y_ref, o_3s)

            # 1-launch Fused1
            o_f1 = torch.empty((T, orig_m), dtype=torch.bfloat16, device=dev)
            ext.exl3_gemv_sm103(x, tr, suh, svh, o_f1, bfrag, partials, orig_m, 0, 0, True, ac, True, False)
            m_f1 = metrics(y_ref, o_f1)

            # SM103a Direct-SASS K=6
            ext.exl3_sass_k6_set_mode("all")
            o_sass = torch.empty((T, orig_m), dtype=torch.bfloat16, device=dev)
            ext.exl3_gemv_sm103(x, tr, suh, svh, o_sass, bfrag, partials, orig_m, 0, 0, True, None, False, False)
            m_sass = metrics(y_ref, o_sass)
            ext.exl3_sass_k6_set_mode("0")

            assert m_3s["cos"] > 0.9999 and m_f1["cos"] > 0.9999 and m_sass["cos"] > 0.9999, (sname, T, m_3s, m_f1, m_sass)
            # Also verify Fused1 vs 3-stage close parity
            mf1_vs_3s = metrics(o_3s, o_f1)
            msass_vs_3s = metrics(o_3s, o_sass)
            assert mf1_vs_3s["rel_l2"] < 0.005 and msass_vs_3s["rel_l2"] < 0.005

        # Verify ZERO_SCATTER on routed_down (448 * 8 = 3584, rank=3 -> col_offset=1344)
        if sname == "routed_down":
            x8 = torch.randn((8, K), dtype=torch.bfloat16, device=dev)
            y8_ref = x8.float() @ w_ref.T
            o_sc = torch.full((8, 448 * 8), 123.0, dtype=torch.bfloat16, device=dev)
            bfrag, partials = sc.get_bfrag_partials(K, M, 8)
            ac = sc.get_arrival_cnt(M >> 7)
            ext.exl3_gemv_sm103(x8, tr, suh, svh, o_sc, bfrag, partials, 448, 0, 3 * 448, True, ac, True, True)
            assert (o_sc[:, : 3 * 448] == 0).all() and (o_sc[:, 4 * 448 :] == 0).all(), "ZERO_SCATTER non-owned cols not zero!"
            msc = metrics(y8_ref, o_sc[:, 3 * 448 : 4 * 448])
            assert msc["cos"] > 0.9999, msc
            print(f"  [PASS] ZERO_SCATTER routed_down (448->3584, rank=3): non-owned==0.0 exact, cos={msc['cos']:.7f}")

        # Verify mode=1 addmm on routed_up
        if sname == "routed_up":
            x8 = torch.randn((8, K), dtype=torch.bfloat16, device=dev)
            base_out = torch.randn((8, orig_m), dtype=torch.bfloat16, device=dev)
            y_add_ref = base_out.float() + (x8.float() @ w_ref.T)
            o_add = base_out.clone()
            bfrag, partials = sc.get_bfrag_partials(K, M, 8)
            ac = sc.get_arrival_cnt(M >> 7)
            ext.exl3_gemv_sm103(x8, tr, suh, svh, o_add, bfrag, partials, orig_m, 1, 0, True, ac, True, False)
            madd = metrics(y_add_ref, o_add)
            assert madd["cos"] > 0.9999, madd
            print(f"  [PASS] Fused1 addmm (mode=1) routed_up (896x3584 T=8): cos={madd['cos']:.7f} rel_l2={madd['rel_l2']:.6f}")

        # Verify Prefill (T=128)
        xp = torch.randn((128, K), dtype=torch.bfloat16, device=dev)
        yp_ref = xp.float() @ w_ref.T
        op = torch.empty((128, orig_m), dtype=torch.bfloat16, device=dev)
        xh, wr, yh, inv_s = sc.get_prefill_bufs(128, M, K)
        ext.exl3_prefill_sm103(xp, tr, suh, svh, op, xh, wr, yh, orig_m, 0, 0, inv_s)
        mp = metrics(yp_ref, op)
        assert mp["cos"] > 0.9999, (sname, mp)

        # Benchmark T=1 and T=8 on real B300!
        w_bf16 = w_ref.to(torch.bfloat16).contiguous()
        exl3_bytes = tr.numel() * 2 + suh.numel() * 2 + svh.numel() * 2
        bf16_bytes = orig_m * K * 2
        for T in (1, 8):
            xb = torch.randn((T, K), dtype=torch.bfloat16, device=dev)
            ob = torch.empty((T, orig_m), dtype=torch.bfloat16, device=dev)
            bfrag, partials = sc.get_bfrag_partials(K, M, T)
            ac = sc.get_arrival_cnt(M >> 7)

            ext.exl3_sass_k6_set_mode("0")
            us_f1 = bench_us(lambda: ext.exl3_gemv_sm103(xb, tr, suh, svh, ob, bfrag, partials, orig_m, 0, 0, True, ac, True, False))
            us_3s = bench_us(lambda: ext.exl3_gemv_sm103(xb, tr, suh, svh, ob, bfrag, partials, orig_m, 0, 0, True, None, False, False))
            ext.exl3_sass_k6_set_mode("all")
            us_sass = bench_us(lambda: ext.exl3_gemv_sm103(xb, tr, suh, svh, ob, bfrag, partials, orig_m, 0, 0, True, None, False, False))
            ext.exl3_sass_k6_set_mode("0")
            us_bf16 = bench_us(lambda: torch.mm(xb, w_bf16.t(), out=ob))

            tb_f1 = (exl3_bytes / 1e12) / (us_f1 * 1e-6)
            tb_sass = (exl3_bytes / 1e12) / (us_sass * 1e-6)
            tb_bf16 = (bf16_bytes / 1e12) / (us_bf16 * 1e-6)
            dense_bench.append({
                "shape": sname, "M": M, "K": K, "orig_m": orig_m, "T": T,
                "exl3_MB": round(exl3_bytes / 1e6, 2),
                "us_fused1": round(us_f1, 2), "tb_fused1": round(tb_f1, 2),
                "us_sass_k6": round(us_sass, 2), "tb_sass_k6": round(tb_sass, 2),
                "us_3stage": round(us_3s, 2),
                "us_bf16": round(us_bf16, 2), "tb_bf16": round(tb_bf16, 2),
                "speedup_vs_bf16": round(us_bf16 / min(us_f1, us_sass), 2),
            })
        print(
            f"  [PASS] {sname:20s} ({M:4d}x{K:4d}): 3s/f1/sass/pre128 cos>0.9999 | "
            f"T=1: f1={dense_bench[-2]['us_fused1']:5.2f}us ({dense_bench[-2]['tb_fused1']:.2f} TB/s) "
            f"sass={dense_bench[-2]['us_sass_k6']:5.2f}us bf16={dense_bench[-2]['us_bf16']:5.2f}us ({dense_bench[-2]['speedup_vs_bf16']:.2f}x) | "
            f"T=8: f1={dense_bench[-1]['us_fused1']:5.2f}us ({dense_bench[-1]['tb_fused1']:.2f} TB/s) "
            f"sass={dense_bench[-1]['us_sass_k6']:5.2f}us bf16={dense_bench[-1]['us_bf16']:5.2f}us"
        )

    # 1c. Dual-Weight 1-Launch parity + speed (DSA Group A: 1536+1536 x 7168, Group B: 2304+4096 x 1536)
    dual_bench = []
    for gname, M1, M2, K in (("DSA_GroupA_qkv_g", 1536, 1536, 7168), ("DSA_GroupB_qb_wq", 2304, 4096, 1536)):
        tr1, su1, sv1 = make_synth_exl3_weight(M1, K, 6, dev, seed=500)
        tr2, su2, sv2 = make_synth_exl3_weight(M2, K, 6, dev, seed=501)
        w1_ref = dequant_exl3_ref_fp32(ext, tr1, su1, sv1)
        w2_ref = dequant_exl3_ref_fp32(ext, tr2, su2, sv2)
        x = torch.randn((8, K), dtype=torch.bfloat16, device=dev)
        o1 = torch.empty((8, M1), dtype=torch.bfloat16, device=dev)
        o2 = torch.empty((8, M2), dtype=torch.bfloat16, device=dev)
        _, partials = sc.get_bfrag_partials(K, M1 + M2, 8)
        ac = sc.get_arrival_cnt((M1 + M2) >> 7)
        ext.exl3_gemv_k6_fused1_dual_sm103(x, tr1, su1, sv1, o1, M1, tr2, su2, sv2, o2, M2, partials, ac, True)
        m1 = metrics(x.float() @ w1_ref.T, o1)
        m2 = metrics(x.float() @ w2_ref.T, o2)
        assert m1["cos"] > 0.9999 and m2["cos"] > 0.9999, (gname, m1, m2)
        us_dual = bench_us(lambda: ext.exl3_gemv_k6_fused1_dual_sm103(x, tr1, su1, sv1, o1, M1, tr2, su2, sv2, o2, M2, partials, ac, True))
        bfrag, _ = sc.get_bfrag_partials(K, max(M1, M2), 8)
        us_sep = bench_us(lambda: (
            ext.exl3_gemv_sm103(x, tr1, su1, sv1, o1, bfrag, partials, M1, 0, 0, True, ac, True, False),
            ext.exl3_gemv_sm103(x, tr2, su2, sv2, o2, bfrag, partials, M2, 0, 0, True, ac, True, False),
        ))
        dual_bench.append({"group": gname, "us_dual": round(us_dual, 2), "us_sep": round(us_sep, 2), "speedup": round(us_sep / us_dual, 2)})
        print(f"  [PASS] Dual 1-Launch {gname:18s}: cos=({m1['cos']:.7f}, {m2['cos']:.7f}) | dual={us_dual:.2f}us vs sep={us_sep:.2f}us ({us_sep/us_dual:.2f}x)")

    # 1d. CUDA Graph Capture + Replay of Fused1 + SM103a SASS K=6
    tr_cg, su_cg, sv_cg = make_synth_exl3_weight(6144, 7168, 6, dev, seed=777)
    x_cg = torch.randn((8, 7168), dtype=torch.bfloat16, device=dev)
    o_cg1 = torch.empty((8, 6144), dtype=torch.bfloat16, device=dev)
    o_cg2 = torch.empty((8, 6144), dtype=torch.bfloat16, device=dev)
    bfrag_cg, part_cg = sc.get_bfrag_partials(7168, 6144, 8)
    ac_cg = sc.get_arrival_cnt(6144 >> 7)
    ext.exl3_sass_k6_set_mode("0")
    ext.exl3_gemv_sm103(x_cg, tr_cg, su_cg, sv_cg, o_cg1, bfrag_cg, part_cg, 6144, 0, 0, True, ac_cg, True, False)
    o_ref_f1 = o_cg1.clone()
    ext.exl3_sass_k6_set_mode("all")
    ext.exl3_gemv_sm103(x_cg, tr_cg, su_cg, sv_cg, o_cg2, bfrag_cg, part_cg, 6144, 0, 0, True, None, False, False)
    o_ref_sass = o_cg2.clone()
    g_dense = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_dense):
        ext.exl3_sass_k6_set_mode("0")
        ext.exl3_gemv_sm103(x_cg, tr_cg, su_cg, sv_cg, o_cg1, bfrag_cg, part_cg, 6144, 0, 0, True, ac_cg, True, False)
        ext.exl3_sass_k6_set_mode("all")
        ext.exl3_gemv_sm103(x_cg, tr_cg, su_cg, sv_cg, o_cg2, bfrag_cg, part_cg, 6144, 0, 0, True, None, False, False)
    o_cg1.zero_()
    o_cg2.zero_()
    g_dense.replay()
    torch.cuda.synchronize()
    assert torch.equal(o_cg1, o_ref_f1) and torch.equal(o_cg2, o_ref_sass), "Dense CUDA graph replay mismatch!"
    ext.exl3_sass_k6_set_mode("0")
    print("  [PASS] Dense FULL CUDA Graph Capture + Replay: bit-identical for BOTH Fused1 & SM103a SASS K=6!")

    # Prefill benchmark (T=512, 6144x7168)
    xp512 = torch.randn((512, 7168), dtype=torch.bfloat16, device=dev)
    op512 = torch.empty((512, 6144), dtype=torch.bfloat16, device=dev)
    xh, wr, yh, inv_s = sc.get_prefill_bufs(512, 6144, 7168)
    w_bf_big = torch.randn((6144, 7168), dtype=torch.bfloat16, device=dev)
    us_pre_exl3 = bench_us(lambda: ext.exl3_prefill_sm103(xp512, tr_cg, su_cg, sv_cg, op512, xh, wr, yh, 6144, 0, 0, inv_s), warmup=10, iters=40)
    us_pre_bf16 = bench_us(lambda: torch.mm(xp512, w_bf_big.t(), out=op512), warmup=10, iters=40)
    print(f"  [BENCH] Dense Prefill 6144x7168 T=512: EXL3={us_pre_exl3:.1f}us vs BF16={us_pre_bf16:.1f}us")

    results["dense"] = {
        "sass_cubins_loaded": loaded_sass,
        "shapes": dense_bench,
        "dual": dual_bench,
        "prefill_6144x7168_T512_us": {"exl3": round(us_pre_exl3, 1), "bf16": round(us_pre_bf16, 1)},
        "cudagraph_bit_exact": True,
    }

    # =========================================================================
    # SECTION 2: 100% GPU-Resident EXL3 MoE SM103a (Decode mixed4/k3k4/fused + x4c Prefill + grouped_mm)
    # =========================================================================
    print("\n--- [2] 100% GPU-Resident EXL3 MoE SM103a (ALL 896 Experts: Decode + SM103a x4c Prefill) ---")
    with tempfile.TemporaryDirectory() as td:
        pack_dir = Path(td) / "m3d_synth"
        layer_file = pack_dir / "rank0" / "layer01.exl3"
        write_synth_m3d_layer_file(layer_file, layer=1, rank=0, include_cold=True)

        # Verify plan inspection reports 100% all_resident (896/896)
        plan_all = moe.K31Exl3MoEArenaLoader.inspect_layer_plan(pack_dir, 0, 1, include_cold=True)
        assert plan_all["all_resident"] and len(plan_all["resident_ids"]) == 896 and len(plan_all["cold_ids"]) == 0
        plan_res_only = moe.K31Exl3MoEArenaLoader.inspect_layer_plan(pack_dir, 0, 1, include_cold=False)
        assert not plan_res_only["all_resident"] and len(plan_res_only["resident_ids"]) == 573 and len(plan_res_only["cold_ids"]) == 323
        print(f"  [PASS] Arena plan inspection: all_resident=896/896 (0 cold) | res_only=573/896 (323 cold)")

        rt = moe.K31Exl3MoERuntimeSM103(pack_dir, prefill_backend="auto", include_cold_on_gpu=True)
        st = rt.load_layer(0, 1, rank=0, device=dev)
        warm = rt.warmup(dev)
        assert st.all_resident and len(st.resident_ids) == 896 and st.counts_by_hk[8] == 64 and st.counts_by_hk[6] == 832
        assert warm["x4c_ready"], f"SM103a x4c cubins failed to load on B300: {warm}"
        print(
            f"  [PASS] Loaded 100% GPU-resident layer 1: 896/896 experts (64@K4 + 832@K3), "
            f"{st.device_bytes/(1024**3):.3f} GiB/layer (~{st.device_bytes*92/(1024**3):.2f} GiB / 92 layers) | "
            f"SM103a x4c cubins ready={warm['x4c_ready']}"
        )

        # Build exact FP32 reference for active routed experts (mix of K=4 hot [0..63], K=3 res [64..572], K=3 cold [573..895]!)
        lib_moe = rt._ensure_moe_lib()
        assert lib_moe.k31_exl3_fused_up_act_supported_c() == 1
        active_pool = [0, 3, 17, 63, 64, 128, 255, 572, 573, 600, 750, 895, 12, 45, 310, 811, 21, 99, 444, 701]
        ref_weights: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        # Read expert tensors via ptab back into FP32 reference weights
        for eid in active_pool:
            hk = int(st.expert_hk[eid].item())
            kb = hk // 2
            # Reconstruct exact tensor views from arenas by matching ptab pointer
            def find_tensor(row_idx: int, shape: tuple[int, ...], dt: torch.dtype) -> torch.Tensor:
                ptr = int(st.ptab[row_idx, eid].item())
                for ar in st.arenas_device:
                    base = ar.data_ptr()
                    nbytes = ar.numel() * ar.element_size()
                    if base <= ptr < base + nbytes:
                        stride_b = ar.stride(0) * ar.element_size()
                        idx_e = (ptr - base) // stride_b
                        return ar[idx_e].contiguous()
                raise RuntimeError(f"Pointer not found for eid={eid} row={row_idx}")

            wg = dequant_moe_proj_ref_fp32(lib_moe, find_tensor(0, (), torch.int16), find_tensor(2, (), torch.float16), find_tensor(4, (), torch.float16), hk)
            wu = dequant_moe_proj_ref_fp32(lib_moe, find_tensor(1, (), torch.int16), find_tensor(3, (), torch.float16), find_tensor(5, (), torch.float16), hk)
            wd = dequant_moe_proj_ref_fp32(lib_moe, find_tensor(6, (), torch.int16), find_tensor(7, (), torch.float16), find_tensor(8, (), torch.float16), hk)
            ref_weights[eid] = (wg, wu, wd)

        def moe_ref_fp32(x_in: torch.Tensor, ids_in: torch.Tensor, wts_in: torch.Tensor) -> torch.Tensor:
            T_r = int(x_in.shape[0])
            out_r = torch.zeros((T_r, moe.HIDDEN), dtype=torch.float32, device=dev)
            xf = x_in.float()
            for t in range(T_r):
                for j in range(int(ids_in.shape[1])):
                    e = int(ids_in[t, j].item())
                    w = float(wts_in[t, j].item())
                    wg, wu, wd = ref_weights[e]
                    h = situ_f32_ref(xf[t : t + 1] @ wg.T, xf[t : t + 1] @ wu.T)
                    out_r[t] += w * (h @ wd.T)[0]
            return out_r

        # 2a. Decode Parity (T=1, 4, 8): mixed4, k3k4, k3k4_fused (4 launches/layer with up_act!)
        pool_t = torch.tensor(active_pool, dtype=torch.int32, device=dev)
        for T in (1, 4, 8):
            x = torch.randn((T, moe.HIDDEN), dtype=torch.bfloat16, device=dev) * 0.5
            # Select 16 distinct experts per token spanning K=4 hot, K=3 res, AND K=3 cold (all resident on B300!)
            ids = torch.stack([pool_t[torch.randperm(len(active_pool), device=dev)[:16]] for _ in range(T)], dim=0).to(torch.int32).contiguous()
            wts = torch.softmax(torch.randn((T, 16), dtype=torch.float32, device=dev), dim=-1).contiguous()
            y_ref = moe_ref_fp32(x, ids, wts)

            o_m4 = torch.empty((T, moe.HIDDEN), dtype=torch.bfloat16, device=dev)
            o_u = torch.empty((T, moe.HIDDEN), dtype=torch.bfloat16, device=dev)
            o_f = torch.empty((T, moe.HIDDEN), dtype=torch.bfloat16, device=dev)
            rt.decode(0, x, ids, wts, o_m4, use_unified=False, use_fused3=False)
            rt.decode(0, x, ids, wts, o_u, use_unified=True, use_fused3=False)
            rt.decode(0, x, ids, wts, o_f, use_unified=True, use_fused3=True, fuse_up_act=True)

            mm4 = metrics(y_ref, o_m4)
            mu = metrics(y_ref, o_u)
            mf = metrics(y_ref, o_f)
            mf_vs_u = metrics(o_u, o_f)
            assert mm4["cos"] > 0.9998 and mu["cos"] > 0.9998 and mf["cos"] > 0.9998, (T, mm4, mu, mf)
            assert mf_vs_u["max_abs"] == 0.0, f"k3k4_fused vs k3k4 not bit-exact: {mf_vs_u}"
            print(
                f"  [PASS] MoE Decode T={T}: mixed4/k3k4/fused4 cos={mf['cos']:.7f} rel_l2={mf['rel_l2']:.6f} "
                f"| fused4 vs k3k4 BIT-EXACT (max_abs=0.0)!"
            )

        # 2b. Prefill Parity (T=32): Native SM103a x4c SASS cubins vs grouped_mm vs FP32 ref!
        T_pre = 32
        x_p = torch.randn((T_pre, moe.HIDDEN), dtype=torch.bfloat16, device=dev) * 0.5
        ids_p = torch.stack([pool_t[torch.randperm(len(active_pool), device=dev)[:16]] for _ in range(T_pre)], dim=0).to(torch.int32).contiguous()
        wts_p = torch.softmax(torch.randn((T_pre, 16), dtype=torch.float32, device=dev), dim=-1).contiguous()
        y_pre_ref = moe_ref_fp32(x_p, ids_p, wts_p)

        o_x4c = torch.empty((T_pre, moe.HIDDEN), dtype=torch.bfloat16, device=dev)
        o_gmm = torch.empty((T_pre, moe.HIDDEN), dtype=torch.bfloat16, device=dev)
        rt.prefill_backend = "x4c"
        be_x4c = rt.prefill(0, x_p, ids_p, wts_p, o_x4c)
        assert be_x4c == "x4c"
        rt.prefill_backend = "grouped_mm"
        be_gmm = rt.prefill(0, x_p, ids_p, wts_p, o_gmm)
        assert be_gmm == "grouped_mm"
        rt.prefill_backend = "auto"

        mx4c = metrics(y_pre_ref, o_x4c)
        mgmm = metrics(y_pre_ref, o_gmm)
        assert mx4c["cos"] > 0.9998 and mgmm["cos"] > 0.9998, (mx4c, mgmm)
        print(
            f"  [PASS] MoE Prefill T=32 SM103a x4c SASS cubins (uk3/uk4/dk3/dk4): cos={mx4c['cos']:.7f} rel_l2={mx4c['rel_l2']:.6f} | "
            f"grouped_mm fallback: cos={mgmm['cos']:.7f} rel_l2={mgmm['rel_l2']:.6f}"
        )

        # 2c. FULL CUDA Graph Capture + Replay for T=8 AND T=16 (chunked capture-safe!)
        for T_cg in (8, 16):
            x_c = torch.randn((T_cg, moe.HIDDEN), dtype=torch.bfloat16, device=dev) * 0.5
            ids_c = torch.stack([pool_t[torch.randperm(len(active_pool), device=dev)[:16]] for _ in range(T_cg)], dim=0).to(torch.int32).contiguous()
            wts_c = torch.softmax(torch.randn((T_cg, 16), dtype=torch.float32, device=dev), dim=-1).contiguous()
            o_c = torch.empty((T_cg, moe.HIDDEN), dtype=torch.bfloat16, device=dev)
            # Eager reference (using decode chunks)
            o_e = torch.empty((T_cg, moe.HIDDEN), dtype=torch.bfloat16, device=dev)
            for t0 in range(0, T_cg, 8):
                rt.decode(0, x_c[t0 : t0 + 8], ids_c[t0 : t0 + 8], wts_c[t0 : t0 + 8], o_e[t0 : t0 + 8])
            g_moe = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_moe):
                rt.forward_b300(0, x_c, ids_c, wts_c, o_c)
            o_c.zero_()
            g_moe.replay()
            torch.cuda.synchronize()
            assert torch.equal(o_c, o_e), f"MoE CUDA graph T={T_cg} replay mismatch!"
        print("  [PASS] MoE FULL CUDA Graph Capture + Replay: bit-identical for BOTH T=8 & chunked T=16!")

        # 2d. Real B300 MoE Decode & Prefill Benchmarks (realistic routing distribution over all 896 experts)
        moe_decode_bench = []
        for T in (1, 4, 8):
            xb = torch.randn((T, moe.HIDDEN), dtype=torch.bfloat16, device=dev) * 0.5
            # Realistic K3.1 routing: ~30% hot K=4 experts [0..63], ~70% K=3 experts [64..895]
            ids_b = torch.empty((T, 16), dtype=torch.int32, device=dev)
            for t in range(T):
                hot_e = torch.randperm(64, device=dev)[:5]
                warm_e = torch.randperm(832, device=dev)[:11] + 64
                ids_b[t] = torch.cat([hot_e, warm_e]).to(torch.int32)
            wts_b = torch.softmax(torch.randn((T, 16), dtype=torch.float32, device=dev), dim=-1).contiguous()
            ob = torch.empty((T, moe.HIDDEN), dtype=torch.bfloat16, device=dev)

            # Unique active experts determine actual weight traffic read from HBM3e!
            uniq = torch.unique(ids_b)
            n_k4 = int((uniq < 64).sum().item())
            n_k3 = int((uniq >= 64).sum().item())
            bytes_exl3 = n_k4 * (4 * 516096 + 23808) + n_k3 * (3 * 516096 + 23808)

            us_f4 = bench_us(lambda: rt.decode(0, xb, ids_b, wts_b, ob, use_unified=True, use_fused3=True, fuse_up_act=True))
            us_k6 = bench_us(lambda: rt.decode(0, xb, ids_b, wts_b, ob, use_unified=True, use_fused3=False))
            us_m4 = bench_us(lambda: rt.decode(0, xb, ids_b, wts_b, ob, use_unified=False, use_fused3=False))
            tb_f4 = (bytes_exl3 / 1e12) / (us_f4 * 1e-6)
            moe_decode_bench.append({
                "T": T, "uniq_experts": int(uniq.numel()), "n_k4": n_k4, "n_k3": n_k3,
                "weight_MB": round(bytes_exl3 / 1e6, 2),
                "us_fused4": round(us_f4, 2), "ms_92L_fused4": round(us_f4 * 92 / 1000.0, 2), "tb_fused4": round(tb_f4, 2),
                "us_k3k4_6L": round(us_k6, 2), "us_mixed4_8L": round(us_m4, 2),
            })
            print(
                f"  [BENCH] MoE Decode T={T} ({int(uniq.numel()):3d} uniq experts = {bytes_exl3/1e6:5.1f} MB): "
                f"fused4={us_f4:6.2f}us ({us_f4*92/1000:.2f} ms/92L, {tb_f4:.2f} TB/s) | "
                f"k3k4(6L)={us_k6:6.2f}us | mixed4(8L)={us_m4:6.2f}us"
            )

        moe_prefill_bench = []
        for T in (64, 256, 1024):
            xb = torch.randn((T, moe.HIDDEN), dtype=torch.bfloat16, device=dev) * 0.5
            ids_b = torch.randint(0, 896, (T, 16), dtype=torch.int32, device=dev)
            wts_b = torch.softmax(torch.randn((T, 16), dtype=torch.float32, device=dev), dim=-1).contiguous()
            ob = torch.empty((T, moe.HIDDEN), dtype=torch.bfloat16, device=dev)
            rt.prefill_backend = "x4c"
            us_x4c = bench_us(lambda: rt.prefill(0, xb, ids_b, wts_b, ob), warmup=5, iters=20)
            rt.prefill_backend = "grouped_mm"
            us_gmm = bench_us(lambda: rt.prefill(0, xb, ids_b, wts_b, ob), warmup=5, iters=20)
            rt.prefill_backend = "auto"
            moe_prefill_bench.append({
                "T": T, "us_x4c_sm103": round(us_x4c, 1), "us_grouped_mm": round(us_gmm, 1),
                "x4c_speedup": round(us_gmm / us_x4c, 2),
            })
            print(
                f"  [BENCH] MoE Prefill T={T:4d}: SM103a x4c={us_x4c:7.1f}us ({T/(us_x4c*1e-6)/1e3:.1f}K tok/s/layer) "
                f"vs grouped_mm={us_gmm:7.1f}us ({us_gmm/us_x4c:.2f}x)"
            )

        results["moe"] = {
            "all_resident_verified": True,
            "layer_gib": round(st.device_bytes / (1024 ** 3), 4),
            "full_92L_gib": round(st.device_bytes * 92 / (1024 ** 3), 2),
            "x4c_sm103_parity": mx4c,
            "grouped_mm_parity": mgmm,
            "decode_bench": moe_decode_bench,
            "prefill_bench": moe_prefill_bench,
            "cudagraph_T8_T16_bit_exact": True,
        }

    # =========================================================================
    # SECTION 3: Real Production Pack Verification (if mounted at /packs_real)
    # =========================================================================
    real_root = Path(os.environ.get("REAL_PACKS_DIR", "/packs_real"))
    real_dense = real_root / "k31-exl3-6bpw"
    real_moe = real_root / "k31-exl3-moe-m3d_573"
    if (real_dense / "rank0.safetensors").is_file() or (real_moe / "rank0" / "layer01.exl3").is_file():
        print("\n--- [3] Real Kimi-K3.1-Pro Production Pack Verification on B300 (sm_103a) ---")
        real_res: dict = {}
        if (real_dense / "rank0.safetensors").is_file():
            from safetensors import safe_open
            r0_meta = json.loads((real_dense / "rank0_meta.json").read_text())
            with safe_open(str(real_dense / "rank0.safetensors"), framework="pt", device="cuda:0") as sf:
                test_keys = [
                    "language_model.model.layers.1.self_attn.in_proj_qkvgfab",
                    "language_model.model.layers.1.self_attn.o_proj",
                    "language_model.model.layers.1.block_sparse_moe.routed_expert_down_proj",
                    "language_model.model.layers.1.block_sparse_moe.routed_expert_up_proj",
                ]
                dense_real_checks = []
                for k in test_keys:
                    me = r0_meta[k]
                    tr = sf.get_tensor(f"{k}.trellis").contiguous()
                    suh = sf.get_tensor(f"{k}.suh").contiguous()
                    svh = sf.get_tensor(f"{k}.svh").contiguous()
                    M, K = int(svh.shape[0]), int(suh.shape[0])
                    orig_m = int(me["orig_m"])
                    w_ref = dequant_exl3_ref_fp32(ext, tr, suh, svh)[:orig_m]
                    x8 = torch.randn((8, K), dtype=torch.bfloat16, device=dev)
                    y_ref = x8.float() @ w_ref.T
                    bfrag, partials = sc.get_bfrag_partials(K, M, 8)
                    ac = sc.get_arrival_cnt(M >> 7)
                    o_f1 = torch.empty((8, orig_m), dtype=torch.bfloat16, device=dev)
                    ext.exl3_sass_k6_set_mode("0")
                    ext.exl3_gemv_sm103(x8, tr, suh, svh, o_f1, bfrag, partials, orig_m, 0, 0, True, ac, True, False)
                    o_sass = torch.empty((8, orig_m), dtype=torch.bfloat16, device=dev)
                    ext.exl3_sass_k6_set_mode("all")
                    ext.exl3_gemv_sm103(x8, tr, suh, svh, o_sass, bfrag, partials, orig_m, 0, 0, True, None, False, False)
                    ext.exl3_sass_k6_set_mode("0")
                    mf1 = metrics(y_ref, o_f1)
                    msass = metrics(y_ref, o_sass)
                    assert mf1["cos"] > 0.9999 and msass["cos"] > 0.9999, (k, mf1, msass)
                    dense_real_checks.append({"key": k, "M": M, "K": K, "orig_m": orig_m, "f1_cos": mf1["cos"], "sass_cos": msass["cos"]})
                    print(f"  [PASS] REAL 6bpw {k.split('layers.1.')[-1]:42s} ({orig_m}x{K}): f1_cos={mf1['cos']:.7f} sass_cos={msass['cos']:.7f}")
                real_res["dense_rank0"] = dense_real_checks

        if (real_moe / "rank0" / "layer01.exl3").is_file():
            rt_real = moe.K31Exl3MoERuntimeSM103(real_moe, prefill_backend="auto", include_cold_on_gpu=True)
            st_r = rt_real.load_layer(0, 1, rank=0, device=dev)
            rt_real.warmup(dev)
            # Test real Layer 1 resident experts (mix of K=4 [first 8] and K=3 [next 8])
            res_k4 = [e for e in st_r.resident_ids if int(st_r.expert_hk[e].item()) == 8][:8]
            res_k3 = [e for e in st_r.resident_ids if int(st_r.expert_hk[e].item()) == 6][:8]
            sel = res_k4 + res_k3
            ids_r = torch.tensor(sel, dtype=torch.int32, device=dev).unsqueeze(0).repeat(8, 1).contiguous()
            wts_r = torch.softmax(torch.randn((8, 16), dtype=torch.float32, device=dev), dim=-1).contiguous()
            xr = torch.randn((8, moe.HIDDEN), dtype=torch.bfloat16, device=dev) * 0.5
            o_f = torch.empty((8, moe.HIDDEN), dtype=torch.bfloat16, device=dev)
            o_u = torch.empty((8, moe.HIDDEN), dtype=torch.bfloat16, device=dev)
            rt_real.decode(0, xr, ids_r, wts_r, o_u, use_unified=True, use_fused3=False)
            rt_real.decode(0, xr, ids_r, wts_r, o_f, use_unified=True, use_fused3=True, fuse_up_act=True)
            assert torch.isfinite(o_f).all() and torch.equal(o_f, o_u), "REAL L1 MoE decode mismatch!"
            # Also test real L1 SM103a x4c prefill vs grouped_mm!
            xr32 = torch.randn((32, moe.HIDDEN), dtype=torch.bfloat16, device=dev) * 0.5
            ids_r32 = ids_r[:1].repeat(32, 1).contiguous()
            wts_r32 = torch.softmax(torch.randn((32, 16), dtype=torch.float32, device=dev), dim=-1).contiguous()
            o_rx4c = torch.empty((32, moe.HIDDEN), dtype=torch.bfloat16, device=dev)
            o_rgmm = torch.empty((32, moe.HIDDEN), dtype=torch.bfloat16, device=dev)
            rt_real.prefill_backend = "x4c"
            rt_real.prefill(0, xr32, ids_r32, wts_r32, o_rx4c)
            rt_real.prefill_backend = "grouped_mm"
            rt_real.prefill(0, xr32, ids_r32, wts_r32, o_rgmm)
            mr = metrics(o_rgmm, o_rx4c)
            assert mr["cos"] > 0.9999, mr
            real_res["moe_rank0_L1"] = {
                "resident": len(st_r.resident_ids), "cold": len(st_r.cold_ids),
                "k4": st_r.counts_by_hk.get(8, 0), "k3": st_r.counts_by_hk.get(6, 0),
                "layer_gib": round(st_r.device_bytes / (1024 ** 3), 4),
                "decode_fused4_vs_k3k4_bit_exact": True,
                "prefill_x4c_vs_gmm_cos": mr["cos"],
            }
            print(
                f"  [PASS] REAL m3d_573 rank0/L1 ({len(st_r.resident_ids)}/896 EXL3 = {st_r.device_bytes/(1024**3):.3f} GiB, "
                f"K4={st_r.counts_by_hk.get(8,0)}, K3={st_r.counts_by_hk.get(6,0)}, cold={len(st_r.cold_ids)}): "
                f"decode fused4==k3k4 BIT-EXACT, x4c vs grouped_mm cos={mr['cos']:.7f}"
            )
        results["real_packs"] = real_res

    print("\n=== ALL REAL-B300 SM103a NUMERICAL PARITY, CUDA-GRAPH & BENCHMARK GATES PASSED! ===")
    print("JSON_SUMMARY:" + json.dumps(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
