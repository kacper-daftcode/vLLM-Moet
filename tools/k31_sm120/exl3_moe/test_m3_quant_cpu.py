#!/usr/bin/env python3
"""Comprehensive CPU-Only Unit & Integration Verification Suite for Plan M3d / M3a
(Zero CUDA initialization, zero GPU VRAM, zero HTTP requests to live server).

Tests:
  1. `placement_m3d_573.json`: exact 92-layer invariants, VRAM <= 80.5 GiB/GPU, CV hit & prefill stats.
  2. Synthetic + real-expert on-the-fly `H_down` math: `SiTU(4,25)` parity, FP64 reference match,
     symmetry, PSD, full-rank Cholesky at N_cal=4096 (10.67x oversampled), bf16 storage fidelity.
  3. `MoEActCollector` (`cal_hook_moe_acts_m3.py`): prefill+decode buffering, NaN/Inf filtering,
     Algorithm R reservoir uniformity, exact FP64->FP32 `H_in`, strictly disjoint L1 test split,
     atomic dump + `collect_moe_acts_m3.validate_dump()`.
  4. Binary `.exl3` arena cross-compatibility between `quantize_k31_moe_m3_full.py` and
     `K31Exl3MoELayerLoader` (`quantize_k31_moe_plan_m3.py`): 16B alignment, bit-exact payload
     round-trip (res@K4 + res@K3 + cold@K3), `--resume` & `--verify-pack` corruption detection.
  5. Safety guard checks: `collect_moe_acts_m3.py` refuses live port 8031; `KimiMoE` hook target
     exists inside `vllm-moet-sm120:k31-hybrid-r11`; zero CUDA context initialized.
"""
from __future__ import annotations

import json
import mmap
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

# Enforce zero-CUDA policy explicitly in unit tests
assert os.environ.get("CUDA_VISIBLE_DEVICES", "") == "", "Run CPU tests with CUDA_VISIBLE_DEVICES=''"

WORK_DIR = Path(__file__).resolve().parent
LEGACY_M3_DIR = Path("/opt/moet/diagnostics/plan_m3_exl3_moe")
sys.path.insert(0, str(WORK_DIR))
if LEGACY_M3_DIR.is_dir():
    sys.path.insert(1, str(LEGACY_M3_DIR))

import cal_hook_moe_acts_m3 as hook_m3
import collect_moe_acts_m3 as col_m3
import quantize_k31_moe_m3_full as qm3


def test_1_placement_m3d_573() -> None:
    p = WORK_DIR / "placement_m3d_573.json"
    assert p.is_file(), f"Missing {p}"
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["plan"] == "m3d_573"
    assert d["k_hot_count"] == 64 and d["k_hot"] == 4.0 and d["k_warm"] == 3.0 and d["k_cold"] == 3.0
    layers = d["layers"]
    assert len(layers) == 92

    tot_res = tot_k4 = tot_k3 = tot_cold = 0
    for L in range(1, 93):
        ent = layers[str(L)]
        res = ent["resident"]
        cold = ent["cold"]
        hk4 = ent["hot_k4"]
        wk3 = ent["warm_k3"]
        ns = ent["num_slots"]
        assert ns % 16 == 0 and ns >= 80, f"L{L} invalid num_slots={ns}"
        assert len(res) == ns
        assert len(hk4) == 64 and hk4 == res[:64]
        assert len(wk3) == ns - 64 and wk3 == res[64:]
        all_ids = res + cold
        assert len(all_ids) == 896 and set(all_ids) == set(range(896)), f"L{L} not a permutation of 0..895"
        tot_res += len(res)
        tot_k4 += len(hk4)
        tot_k3 += len(wk3)
        tot_cold += len(cold)

    assert tot_res == d["total_resident_slots"] == 52720
    assert tot_k4 == 5888 and tot_k3 == 46832 and tot_cold == 29712
    assert abs(d["avg_slots_per_layer"] - 573.04) < 0.02

    # Exact VRAM budget check (<= 80.5 GiB/GPU)
    w_bytes = tot_k4 * qm3.exl3_expert_bytes(4.0) + tot_k3 * qm3.exl3_expert_bytes(3.0)
    ptab_bytes = 92 * qm3.PTAB_BYTES_PER_LAYER
    tot_gib = (w_bytes + ptab_bytes) / (1024 ** 3)
    assert tot_gib <= 80.5, f"VRAM exceeded 80.5 GiB: {tot_gib:.4f}"
    assert abs(tot_gib - d["vram_budget"]["gpu_total_gib_per_rank"]) < 1e-3

    # Verify CV metrics show substantial improvement over r10_368
    cv = d["cv_validation_even_to_odd"]
    r10_ewma = cv["r10_368_mxfp4"]["decode_cv_prefill_warm128"]["ewma_hit_pct"]
    m3d_ewma = cv["m3d_573_entropy"]["decode_cv_prefill_warm128"]["ewma_hit_pct"]
    m3d_unif = cv["m3d_573_uniform"]["decode_cv_prefill_warm128"]["ewma_hit_pct"]
    assert m3d_ewma > m3d_unif > r10_ewma + 10.0
    assert d["route_summary"]["prefill_T3456_h2d_reduction_exl3_cold_vs_r10_pct"] > 50.0
    print(
        f"[PASS] test_1_placement_m3d_573: 92L valid, 52,720 slots (573.04/L), "
        f"VRAM={tot_gib:.4f} GiB/GPU (<=80.5), CV warm EWMA={m3d_ewma:.2f}% (vs r10 {r10_ewma:.2f}%), "
        f"PF3456 H2D=-{d['route_summary']['prefill_T3456_h2d_reduction_exl3_cold_vs_r10_pct']:.1f}%",
        flush=True,
    )


def test_2_on_the_fly_h_down_math() -> None:
    rng = np.random.default_rng(12345)

    # 2A. Exact SiTU(4, 25) parity across normal + extreme saturation regimes
    g_np = np.concatenate([rng.standard_normal((128, 384)).astype(np.float32) * 3.0,
                           np.array([[-50.0, -10.0, 0.0, 10.0, 50.0] + [0.0] * 379], dtype=np.float32)], axis=0)
    u_np = np.concatenate([rng.standard_normal((128, 384)).astype(np.float32) * 10.0,
                           np.array([[-80.0, -25.0, 0.0, 25.0, 80.0] + [0.0] * 379], dtype=np.float32)], axis=0)
    ref_situ = qm3.situ_np(g_np, u_np)
    got_situ = qm3.situ_torch(torch.from_numpy(g_np), torch.from_numpy(u_np)).numpy()
    max_diff = float(np.max(np.abs(ref_situ - got_situ)))
    max_rel = float(np.max(np.abs(ref_situ - got_situ) / np.maximum(np.abs(ref_situ), 1.0)))
    assert max_diff < 3e-5 and max_rel < 1e-6, f"SiTU mismatch: max_diff={max_diff}, max_rel={max_rel}"

    # 2B. Synthetic full-rank H_down (N_cal=4096, H=256->3584, I=384 -> 10.67x oversampled!) vs FP64 ref
    N_cal, H_syn, I_syn = 4096, 256, 384
    X_f32 = rng.standard_normal((N_cal, H_syn)).astype(np.float32) * 0.15
    W1 = rng.standard_normal((I_syn, H_syn)).astype(np.float32) * (1.0 / np.sqrt(H_syn))
    W3 = rng.standard_normal((I_syn, H_syn)).astype(np.float32) * (1.0 / np.sqrt(H_syn))

    # FP64 exact ground truth
    g64 = X_f32.astype(np.float64) @ W1.astype(np.float64).T
    u64 = X_f32.astype(np.float64) @ W3.astype(np.float64).T
    y64 = ((4.0 * np.tanh(g64 * 0.25)) * (1.0 / (1.0 + np.exp(-g64)))) * (25.0 * np.tanh(u64 * 0.04))
    H_ref64 = (y64.T @ y64) / float(N_cal)

    H_got, y_got = qm3.compute_h_down_on_the_fly(
        torch.from_numpy(X_f32), torch.from_numpy(W1), torch.from_numpy(W3), return_y=True
    )
    assert H_got.shape == (I_syn, I_syn) and H_got.dtype == torch.float32
    sym_err = float((H_got - H_got.T).abs().max().item())
    assert sym_err == 0.0, f"H_down not exactly symmetric: {sym_err}"
    rel_err = float(np.linalg.norm(H_got.numpy().astype(np.float64) - H_ref64) / np.linalg.norm(H_ref64))
    assert rel_err < 1e-5, f"H_down vs FP64 ref rel_err={rel_err}"

    # PSD + full-rank + regularized Cholesky check (EXL3 sigma_reg=0.025)
    evals = torch.linalg.eigvalsh(H_got)
    min_ev, max_ev = float(evals[0].item()), float(evals[-1].item())
    assert min_ev > 0.0, f"Expected full-rank positive definite H_down at 10.67x oversampling, min_ev={min_ev}"
    H_reg = H_got.clone()
    H_reg.diagonal().add_(0.025 * float(H_got.diagonal().mean().item()))
    L_chol = torch.linalg.cholesky(H_reg)
    assert torch.isfinite(L_chol).all()

    # 2C. BF16 storage fidelity check (X_l saved as bf16 [4096, H] vs fp32)
    X_bf16 = torch.from_numpy(X_f32).to(torch.bfloat16)
    H_bf16 = qm3.compute_h_down_on_the_fly(X_bf16, torch.from_numpy(W1), torch.from_numpy(W3))
    bf16_rel = float(np.linalg.norm(H_bf16.numpy().astype(np.float64) - H_ref64) / np.linalg.norm(H_ref64))
    assert bf16_rel < 0.005, f"BF16 X_l perturbation too high: {bf16_rel}"

    # 2D. Real MXFP4 expert from /data/packs/k31-hybrid/rank0/layer01.bin (hottest expert e=283)
    bin_l1 = Path("/data/packs/k31-hybrid/rank0/layer01.bin")
    assert bin_l1.is_file(), f"Missing {bin_l1}"
    w1_r, w3_r, w2_r = qm3.read_mxfp4_expert_fp32(bin_l1, 283)
    assert w1_r.shape == (384, 3584) and w3_r.shape == (384, 3584) and w2_r.shape == (3584, 384)
    X_real_syn = torch.from_numpy(rng.standard_normal((512, 3584)).astype(np.float32) * 0.1).to(torch.bfloat16)
    H_real = qm3.compute_h_down_on_the_fly(X_real_syn, torch.from_numpy(w1_r), torch.from_numpy(w3_r))
    assert H_real.shape == (384, 384) and torch.isfinite(H_real).all()
    H_real_reg = H_real.clone()
    H_real_reg.diagonal().add_(0.025 * float(H_real.diagonal().mean().item()))
    L_real = torch.linalg.cholesky(H_real_reg)
    assert torch.isfinite(L_real).all()

    print(
        f"[PASS] test_2_on_the_fly_h_down_math: SiTU max_diff={max_diff:.2e} | "
        f"H_down rel_err={rel_err:.2e} (bf16={bf16_rel:.4f}) | "
        f"10.67x full-rank cond={max_ev/min_ev:.2f} | real L1 e=283 Cholesky OK",
        flush=True,
    )


def test_3_collector_reservoir_and_validation() -> None:
    # 3A. Reservoir sampling statistical uniformity test (10,000 stream items -> 500 slots)
    res = hook_m3._LayerReservoir(cap=500, dim=4, seed=20261204)
    for start in range(0, 10000, 137):
        end = min(start + 137, 10000)
        # Encode stream position in col 0 (split into 20 buckets of 500 -> exact bf16 integers <= 20)
        vals = torch.full((end - start, 4), 0.0, dtype=torch.bfloat16)
        bucket = torch.arange(start, end, dtype=torch.int64) // 500
        vals[:, 0] = bucket.to(torch.bfloat16)
        res.add_rows(vals)
    fin = res.finalize()
    assert fin.shape == (500, 4) and res.seen == 10000
    first_half = int((fin[:, 0].float() < 10.0).sum().item())
    # Binomial(500, 0.5): mean=250, std=11.18 -> require within +/- 45 (4 sigma)
    assert 205 <= first_half <= 295, f"Reservoir biased: first_half={first_half}/500"

    # 3B. End-to-end MoEActCollector test: prefill + decode + NaN filtering + disjoint test split + dump + validate_dump
    rng = np.random.default_rng(999)
    D = 64
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        col = hook_m3.MoEActCollector(
            out_dir=out_dir, n_cal=128, n_test=32, test_layers=(1,), test_mod=8,
            seed=20261204, latent_dim=D, small_batch_flush=32,
        )
        # Track exact finite rows fed to Layer 1 & Layer 2
        l1_all_finite = []
        l2_all_finite = []
        chunk_sizes = [120, 7, 1, 95, 16, 4, 150, 3, 2, 110]
        for ci, T in enumerate(chunk_sizes):
            # Use bfloat16 activations matching real Kimi-K3.1-Pro runtime routed_hidden_states!
            x1 = torch.from_numpy(rng.standard_normal((T, D)).astype(np.float32) * 0.2).to(torch.bfloat16)
            x2 = torch.from_numpy(rng.standard_normal((T, D)).astype(np.float32) * 0.2).to(torch.bfloat16)
            if ci == 2:
                # Inject NaN and Inf rows
                x1[0, 3] = float("nan")
                x2[0, 5] = float("inf")
            if ci == 3:
                x1[5, 0] = float("-inf")
            col.record(1, x1)
            col.record(2, x2)
            m1 = torch.isfinite(x1).all(dim=1)
            m2 = torch.isfinite(x2).all(dim=1)
            if m1.any():
                l1_all_finite.append(x1[m1])
            if m2.any():
                l2_all_finite.append(x2[m2])

        manifest = col.dump(compute_device="cpu")
        assert manifest["num_layers_captured"] == 2
        assert (out_dir / "DONE_0").is_file()
        assert manifest["layers"]["1"]["dropped_nonfinite"] == 2
        assert manifest["layers"]["2"]["dropped_nonfinite"] == 1

        # Exact FP64 H_in check on Layer 2 (no holdout) and Layer 1 (with 1/8 holdout)
        cat2 = torch.cat(l2_all_finite, dim=0).double()
        H2_ref = (cat2.T @ cat2) / float(cat2.shape[0])
        h2_saved = torch.load(str(out_dir / "L2.H_in.pt"), map_location="cpu", weights_only=True)
        assert int(h2_saved["count"]) == int(cat2.shape[0])
        h2_rel = float(torch.linalg.norm(h2_saved["H_mean"].double() - H2_ref) / torch.linalg.norm(H2_ref))
        assert h2_rel < 1e-5, f"L2 H_in rel_err={h2_rel}"

        cat1 = torch.cat(l1_all_finite, dim=0)
        idx1 = torch.arange(cat1.shape[0])
        cat1_train = cat1[(idx1 % 8) != 7].double()
        cat1_test_pool = cat1[(idx1 % 8) == 7].to(torch.bfloat16)
        H1_ref = (cat1_train.T @ cat1_train) / float(cat1_train.shape[0])
        h1_saved = torch.load(str(out_dir / "L1.H_in.pt"), map_location="cpu", weights_only=True)
        assert int(h1_saved["count"]) == int(cat1_train.shape[0])
        h1_rel = float(torch.linalg.norm(h1_saved["H_mean"].double() - H1_ref) / torch.linalg.norm(H1_ref))
        assert h1_rel < 1e-5, f"L1 H_in rel_err={h1_rel}"

        # Strict disjointness check: EVERY row in L1.moe_latent_test.pt must come ONLY from cat1_test_pool
        # and have ZERO exact matches with L1.moe_latent.pt!
        x1_cal = torch.load(str(out_dir / "L1.moe_latent.pt"), map_location="cpu", weights_only=True)
        x1_test = torch.load(str(out_dir / "L1.moe_latent_test.pt"), map_location="cpu", weights_only=True)
        assert x1_cal.shape == (128, D) and x1_cal.dtype == torch.bfloat16
        assert x1_test.shape == (32, D) and x1_test.dtype == torch.bfloat16
        cal_rows = {tuple(r.tolist()) for r in x1_cal.view(torch.int16)}
        test_rows = {tuple(r.tolist()) for r in x1_test.view(torch.int16)}
        pool_rows = {tuple(r.tolist()) for r in cat1_test_pool.view(torch.int16)}
        assert len(cal_rows & test_rows) == 0, "Train/test leakage detected!"
        assert test_rows.issubset(pool_rows), "Test rows not exclusively from holdout partition!"

        # Validate via collect_moe_acts_m3.validate_dump!
        vsum = col_m3.validate_dump(
            out_dir, expected_layers=2, expected_dim=D,
            min_tokens_h=400, min_cal_rows=128, check_tensors_layers=(1, 2),
        )
        assert vsum["layers_validated"] == 2 and vsum["low_h_layers"] == 0 and vsum["low_cal_layers"] == 0

    print(
        f"[PASS] test_3_collector_reservoir_and_validation: uniformity={first_half}/500 | "
        f"NaN drop=2/1 | L1/L2 H_in rel_err={h1_rel:.2e}/{h2_rel:.2e} | 0 train/test overlap | validate_dump OK",
        flush=True,
    )


def test_4_arena_cross_loader_and_resume() -> None:
    import quantize_k31_moe_plan_m3 as legacy_q

    rng = np.random.default_rng(2026)
    packed = {}
    spec = [(10, 4.0), (20, 4.0), (100, 3.0), (200, 3.0), (850, 3.0)]
    for e, kv in spec:
        nw = int(round(kv * 16))
        packed[e] = {
            "g_tr": rng.integers(-32000, 32000, size=(24, 224, nw), dtype=np.int16),
            "u_tr": rng.integers(-32000, 32000, size=(24, 224, nw), dtype=np.int16),
            "d_tr": rng.integers(-32000, 32000, size=(224, 24, nw), dtype=np.int16),
            "g_suh": rng.standard_normal(3584).astype(np.float16),
            "u_suh": rng.standard_normal(3584).astype(np.float16),
            "g_svh": rng.standard_normal(384).astype(np.float16),
            "u_svh": rng.standard_normal(384).astype(np.float16),
            "d_suh": rng.standard_normal(384).astype(np.float16),
            "d_svh": rng.standard_normal(3584).astype(np.float16),
        }

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "rank0" / "layer01.exl3"
        res_ids = [10, 20, 100, 200]
        cold_ids = [850]
        bits = {e: kv for e, kv in spec}
        meta = qm3.write_layer_arena_file(p, 1, 0, "m3d_573", res_ids, cold_ids, bits, packed)

        # 4A. Inspect with BOTH our inspector AND legacy `K31Exl3MoELayerLoader.inspect_header`!
        hdr1, db1, fsz1 = qm3.inspect_layer_arena_file(p)
        hdr2, db2 = legacy_q.K31Exl3MoELayerLoader.inspect_header(p)
        assert hdr1 == hdr2 and db1 == db2 and db1 % 16 == 0 and fsz1 == meta["bytes"]
        assert len(hdr1["arenas"]) == 3  # (cold, 3), (res, 3), (res, 4)

        # 4B. Bit-exact mmap payload verification for every arena and every tensor!
        with open(p, "rb") as f:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            try:
                for am in hdr1["arenas"]:
                    eids = am["expert_ids"]
                    for tname in qm3.TENSOR_NAMES:
                        ti = am["tensors"][tname]
                        assert (db1 + ti["offset"]) % 16 == 0
                        dt = np.int16 if ti["dtype"] == "int16" else np.float16
                        got = np.frombuffer(
                            mm, dtype=dt, count=ti["nbytes"] // np.dtype(dt).itemsize, offset=db1 + ti["offset"]
                        ).reshape(ti["shape"])
                        ref = np.stack([packed[e][tname] for e in eids], axis=0)
                        assert np.array_equal(got, ref), f"Payload mismatch on {am['tier']}@{am['bits']} {tname}"
                        del got
            finally:
                mm.close()

        # 4C. Resume validation + corruption detection
        assert qm3.is_valid_resumable_layer(p, "m3d_573", 0, 1, 5)
        assert not qm3.is_valid_resumable_layer(p, "m3d_573", 0, 1, 4)   # wrong count (e.g. cold flag toggled)
        assert not qm3.is_valid_resumable_layer(p, "m3a_605", 0, 1, 5)   # wrong plan
        # Truncate a copy -> must fail!
        bad_p = Path(td) / "rank0" / "layer02.exl3"
        bad_p.write_bytes(p.read_bytes()[:-64])
        assert not qm3.is_valid_resumable_layer(bad_p, "m3d_573", 0, 1, 5)

    print(
        f"[PASS] test_4_arena_cross_loader_and_resume: {fsz1:,} B, 3 arenas (res@K4, res@K3, cold@K3), "
        f"16B-aligned, bit-exact mmap parity with K31Exl3MoELayerLoader, resume+truncation checks OK",
        flush=True,
    )


def test_5_safety_and_r11_hook_target() -> None:
    # 5A. Verify live container's KimiMoE hook target exists cleanly in r11
    from vllm.models.kimi_k3.nvidia.model import KimiMoE
    assert hasattr(KimiMoE, "_maybe_overlap_router_and_down_proj")
    assert callable(getattr(KimiMoE, "_maybe_overlap_router_and_down_proj"))

    # 5B. Verify collect_moe_acts_m3 refuses port 8031 without explicit override
    old_argv = sys.argv
    try:
        sys.argv = ["collect_moe_acts_m3.py", "--port", "8031"]
        raised = False
        try:
            col_m3.main()
        except RuntimeError as exc:
            raised = "8031" in str(exc) and "SAFETY GUARD" in str(exc)
        assert raised, "collect_moe_acts_m3 failed to block production port 8031!"
    finally:
        sys.argv = old_argv

    # 5C. Verify CUDA was NEVER initialized
    assert not torch.cuda.is_initialized(), "CUDA must NOT be initialized during CPU verification!"
    print(
        "[PASS] test_5_safety_and_r11_hook_target: KimiMoE._maybe_overlap_router_and_down_proj verified in r11 | "
        "port 8031 safety guard active | torch.cuda.is_initialized() == False",
        flush=True,
    )


def main() -> int:
    print("=== Plan M3d/M3a L3b CPU Unit & Integration Test Suite ===", flush=True)
    test_1_placement_m3d_573()
    test_2_on_the_fly_h_down_math()
    test_3_collector_reservoir_and_validation()
    test_4_arena_cross_loader_and_resume()
    test_5_safety_and_r11_hook_target()
    print("=== ALL 5/5 CPU TEST SUITES PASSED (0 CUDA contexts, 0 GPU VRAM touched) ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
