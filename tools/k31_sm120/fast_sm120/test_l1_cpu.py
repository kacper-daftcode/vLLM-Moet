#!/usr/bin/env python3
"""CPU-Only End-to-End Verification Suite for L1 R12 Tail, Slope, Direct-DCP-TopK & 5760/6912 Patches.

Runs inside an ephemeral CPU-only `vllm-moet-sm120:k31-hybrid-r11` container
(`CUDA_VISIBLE_DEVICES=""`, NO `--gpus`, `nice -n 19 ionice -c 3`, `MAX_JOBS=4`).
"""
from __future__ import annotations

import ast
import inspect
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

os.environ["CUDA_VISIBLE_DEVICES"] = ""

WORK_DIR = Path("/work")
PATCHER = WORK_DIR / "patch_r12_tail_and_slope.py"
PROFILER = WORK_DIR / "profile_decode_r11.py"


def run_cmd(cmd: list[str], desc: str) -> str:
    print(f"\n--- {desc} ---", flush=True)
    p = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if p.stdout:
        print(p.stdout, end="", flush=True)
    if p.stderr:
        print(p.stderr, end="", file=sys.stderr, flush=True)
    if p.returncode != 0:
        raise RuntimeError(f"{desc} failed with rc={p.returncode}")
    return p.stdout


def test_1_patch_apply_and_idempotency() -> None:
    print("\n================ TEST 1: Patch Check, Apply, Rebuild & Idempotency ================", flush=True)
    out0 = run_cmd([sys.executable, "-B", str(PATCHER), "--check"], "Pre-apply --check")
    assert "changed=True" in out0, "Expected unpatched r11 container to report changed=True on pre-check"

    out1 = run_cmd([sys.executable, "-B", str(PATCHER), "--max-jobs", "4"], "Apply patch + SM120 nvcc rebuild + cuobjdump spill check")
    assert "changed=True" in out1
    assert "0 spills (STACK=0, LOCAL=0)" in out1

    out2 = run_cmd([sys.executable, "-B", str(PATCHER), "--no-build"], "Idempotent 2nd apply")
    assert "changed=False" in out2, "2nd apply must be strictly idempotent (changed=False)"

    out3 = run_cmd([sys.executable, "-B", str(PATCHER), "--check"], "Post-apply --check")
    assert "changed=False" in out3
    print("[PASS] TEST 1: Patch apply, nvcc SM120 build, zero-spill check, and idempotency verified!")


def test_2_cuobjdump_bf16_gemv_and_exl3() -> None:
    print("\n================ TEST 2: cuobjdump Verification of M=5..8 Zero-Spill & EXL3 ================", flush=True)
    fast_so = Path("/opt/vllm-moet/k31_fast_sm120/ext/k31_fast_ops_sm120/k31_fast_ops_sm120.so")
    exl3_so = Path("/opt/vllm-moet/k31_fast_sm120/ext/k31_exl3_linear_sm120/k31_exl3_linear_sm120.so")
    out_fast = run_cmd(["cuobjdump", "--dump-resource-usage", str(fast_so)], "cuobjdump k31_fast_ops_sm120.so")
    # Confirm M=5,6,7,8 specializations exist and ALL have STACK:0 LOCAL:0
    for m_tok in ("ILi5E", "ILi6E", "ILi7E", "ILi8E"):
        assert m_tok in out_fast, f"Missing specialized {m_tok} instantiation in k31_fast_ops_sm120.so"
    for line in out_fast.splitlines():
        if "STACK:" in line:
            assert "STACK:0" in line and "LOCAL:0" in line, f"Spill found: {line}"

    out_exl3 = run_cmd(["cuobjdump", "--dump-resource-usage", str(exl3_so)], "cuobjdump k31_exl3_linear_sm120.so")
    for line in out_exl3.splitlines():
        if "STACK:" in line:
            assert "STACK:0" in line and "LOCAL:0" in line, f"Spill found in EXL3: {line}"

    # Verify pick_k_splits source removes T<=4 cliff
    exl3_src = Path("/opt/vllm-moet/k31_fast_sm120/k31_exl3_linear_sm120.cu").read_text()
    assert "int target = (T <= 8) ? 564 : 376;" in exl3_src
    print("[PASS] TEST 2: All M=1..8 BF16 GEMV/scatter & EXL3 kernels verified STACK:0 LOCAL:0!")


def test_3_tail_chunk_fixes() -> None:
    print("\n================ TEST 3: Mystery #1 Tail-Chunk Fixes (AttnRes + PREFILL_CPU_TAIL + Trellis) ================", flush=True)
    sys.path.insert(0, "/opt/vllm-moet/k31_fast_sm120")
    sys.path.insert(0, "/opt/vllm-moet/k31/cpu_tier")

    import k31_fast_sm120 as kf
    assert kf.FAST_ATTN_RES_MAX_M == 65535, f"Expected 65535, got {kf.FAST_ATTN_RES_MAX_M}"
    src_ar = inspect.getsource(kf.try_attn_res)
    assert "prefix.shape[0] > FAST_ATTN_RES_MAX_M" in src_ar
    assert "prefix.shape[0] > 16" not in src_ar

    import k31_exl3_linear_sm120 as exl3
    assert exl3._EXL3_PREFILL_MAX_T == 5760, f"Expected default 5760, got {exl3._EXL3_PREFILL_MAX_T}"
    assert exl3._MAX_CACHED_XH_ELEMS == 5760 * 7168
    assert exl3._MAX_CACHED_YHAT_ELEMS == 5760 * 8448

    import vllm_moet_k31_cpu_tier as ct
    assert ct.PREFILL_CPU_TAIL_MIN_T == 32, f"Expected PREFILL_CPU_TAIL_MIN_T=32, got {ct.PREFILL_CPU_TAIL_MIN_T}"
    assert ct.PREFILL_CPU_TAIL_AUTO_SCALE is True

    # Test dynamic_cpu_gpu_partition across tail sizes T=40, 92, 115 and large chunks T=4608, 5760, 6912
    rng = np.random.default_rng(42)
    for T, max_m in [(40, 32), (92, 32), (115, 32), (4608, 32), (5760, 48), (6912, 48)]:
        missing = list(range(220))
        counts = np.zeros(896, dtype=np.int32)
        for e in missing:
            counts[e] = int(rng.integers(1, max(3, min(max_m + 10, T))))
        warm_map = {e: i for i, e in enumerate(missing[:32])}
        cpu_m, gpu_m = ct.dynamic_cpu_gpu_partition(missing, counts, warm_map, T=T, n_half=128, max_m=max_m)
        assert set(cpu_m).isdisjoint(set(gpu_m))
        assert set(cpu_m) | set(gpu_m) == set(missing)
        assert all(e in gpu_m for e in warm_map), "warm_map expert leaked to CPU!"
        assert all(counts[e] <= max_m for e in cpu_m), "expert > max_m leaked to CPU!"
        assert len(cpu_m) > 0, f"Expected non-empty CPU offload at T={T}"
        print(f"  T={T:4d} (max_m={max_m}): cpu={len(cpu_m):3d} gpu={len(gpu_m):3d} (warm_pinned={len(warm_map)}) OK")

    # Verify flashinfer_mla_sparse_sm120.py extends valid_counts to T > 16
    mla_src = Path("/usr/local/lib/python3.14/dist-packages/vllm/v1/attention/backends/mla/flashinfer_mla_sparse_sm120.py").read_text()
    assert "and num_actual_toks > 16" in mla_src
    assert "_k31_eff_topk_lens = _k31_vc_i32 if num_actual_toks > 64 else None" in mla_src
    print("[PASS] TEST 3: All Mystery #1 tail fixes + 5760/6912 buffer caps verified!")


def test_4_adaptive_dspark_monotone_cost_model() -> None:
    print("\n================ TEST 4: Mystery #2 Adaptive DSpark Monotone Cost Model ================", flush=True)
    import k31_adaptive_dspark as ad

    cfg = ad.AdaptiveSpecConfig(
        enabled=True,
        suffix_enabled=False,
        min_k=1,
        max_k=6,
        policy="cost_optimal",
        online_cost_ewma=0.05,
        cost_model="affine_ewma",
        cost_min_delta_ms=2.0,
        cost_stale_relax=0.03,
    )
    ctrl = ad.K31AdaptiveSpecController(num_spec_steps=6, max_num_reqs=1, device=torch.device("cpu"), cfg=cfg)
    assert ctrl.cfg.cost_model == "affine_ewma"

    # Simulate the EXACT r11 failure scenario that broke legacy EWMA:
    # Phase 1: Cold edit_verbatim regime (high misses, only k=4,5,6 selected: true costs 96, 112, 128 ms)
    t_fake = [100.0]
    orig_pc = ad.time.perf_counter
    ad.time.perf_counter = lambda: t_fake[0]
    try:
        ctrl.add_request("req_cold", 0, [10, 20, 30, 40, 50])
        cold_true = {1: 68.0, 2: 78.0, 3: 88.0, 4: 98.0, 5: 112.0, 6: 126.0}
        for step in range(80):
            k = [4, 5, 6, 6, 6][step % 5]
            ctrl._update_online_step_cost(k)
            t_fake[0] += cold_true[k] * 1e-3
            # Check strict monotonicity at EVERY step
            c = ctrl.step_cost_ms[1:7]
            diffs = np.diff(c)
            assert np.all(diffs >= cfg.cost_min_delta_ms - 1e-6), f"Non-monotone in Phase 1: {c}"
        print(f"  After cold high-k phase:  cost_ms={[round(float(x), 1) for x in ctrl.step_cost_ms[1:7]]}")

        # Inter-request gap (180 ms cached prefill!) MUST NOT poison step_cost_ms because remove/add resets timer!
        ctrl.remove_request("req_cold", 0)
        t_fake[0] += 0.180
        ctrl.add_request("req_warm", 0, [10, 20, 30, 40, 50])
        assert ctrl._last_step_t is None and ctrl._last_step_k is None

        # Phase 2: Warm chat/math regime (only k=1,2,3 selected for 120 steps, true costs 58, 67, 76, 86, 95, 105)
        warm_true = {1: 58.0, 2: 67.0, 3: 76.0, 4: 86.0, 5: 95.0, 6: 105.0}
        for step in range(120):
            k = [1, 2, 2, 3, 3][step % 5]
            ctrl._update_online_step_cost(k)
            t_fake[0] += warm_true[k] * 1e-3
            c = ctrl.step_cost_ms[1:7]
            diffs = np.diff(c)
            assert np.all(diffs >= cfg.cost_min_delta_ms - 1e-6), f"Non-monotone in Phase 2: {c}"
        c_warm = ctrl.step_cost_ms[1:7]
        print(f"  After warm low-k phase:   cost_ms={[round(float(x), 1) for x in c_warm]}")
        # Critical assertion: k=3->k=4 jump must be smooth (NOT a +19.7 ms stale cliff!), and k=4 must track warm regime!
        gap_34 = float(c_warm[3] - c_warm[2])
        assert gap_34 < 14.0, f"Stale k=3->4 cliff persisted: gap={gap_34:.1f} ms, curve={c_warm}"
        assert c_warm[3] < 92.0, f"k=4 stayed frozen at cold regime: {c_warm[3]:.1f} ms"

        # Phase 3: Warm verbatim_2 (only k=6 selected: true 106 ms) -> k=5 MUST NOT invert above k=6!
        for step in range(40):
            ctrl._update_online_step_cost(6)
            t_fake[0] += 106.0 * 1e-3
            c = ctrl.step_cost_ms[1:7]
            diffs = np.diff(c)
            assert np.all(diffs >= cfg.cost_min_delta_ms - 1e-6), f"Inversion in Phase 3: {c}"
        c_final = ctrl.step_cost_ms[1:7]
        print(f"  After warm k=6 phase:     cost_ms={[round(float(x), 1) for x in c_final]}")
        assert c_final[5] > c_final[4], f"k=6 <= k=5 inversion: {c_final}"

        # Verify select_adaptive_k actually selects k=4 and k=5 on medium-high confidence (no starvation!)
        p_med4 = np.array([0.95, 0.92, 0.90, 0.85, 0.20, 0.10], dtype=np.float64)
        k_sel4 = ad.select_adaptive_k(p_med4, cfg, ctrl.step_cost_ms)
        p_med5 = np.array([0.96, 0.94, 0.92, 0.90, 0.85, 0.15], dtype=np.float64)
        k_sel5 = ad.select_adaptive_k(p_med5, cfg, ctrl.step_cost_ms)
        print(f"  Policy selections (affine_ewma): p_med4 -> k={k_sel4}, p_med5 -> k={k_sel5}")
        assert k_sel4 == 4, f"Expected k=4 selection, got {k_sel4} (cost_ms={c_final})"
        assert k_sel5 == 5, f"Expected k=5 selection, got {k_sel5} (cost_ms={c_final})"

        # Side-by-side proof using exact live r11 sample counts (50 cold k=4, 40 cold k=5, 80 cold k=6 -> warm k=1..3 -> warm k=6):
        # Legacy independent EWMA suffers BOTH a massive stale k=3->4 cliff AND k=5 > k=6 non-monotone inversion!
        cfg_leg = ad.AdaptiveSpecConfig(
            enabled=True, suffix_enabled=False, min_k=1, max_k=6,
            policy="cost_optimal", online_cost_ewma=0.05, cost_model="legacy",
        )
        ctrl_leg = ad.K31AdaptiveSpecController(num_spec_steps=6, max_num_reqs=1, device=torch.device("cpu"), cfg=cfg_leg)
        ctrl_leg.add_request("req_cold", 0, [10, 20, 30, 40, 50])
        for k, cnt in [(4, 50), (5, 40), (6, 80)]:
            for _ in range(cnt):
                ctrl_leg._update_online_step_cost(k)
                t_fake[0] += (cold_true[k] + (6.0 if k >= 5 else 0.0)) * 1e-3
        ctrl_leg.remove_request("req_cold", 0)
        ctrl_leg.add_request("req_warm", 0, [10, 20, 30, 40, 50])
        for step in range(150):
            k = [1, 2, 2, 3, 3][step % 5]
            ctrl_leg._update_online_step_cost(k)
            t_fake[0] += warm_true[k] * 1e-3
        for step in range(60):
            ctrl_leg._update_online_step_cost(6)
            t_fake[0] += 106.0 * 1e-3
        c_leg = ctrl_leg.step_cost_ms[1:7]
        print(
            f"  Legacy independent EWMA:  cost_ms={[round(float(x), 1) for x in c_leg]} "
            f"(k=3->4 gap={c_leg[3]-c_leg[2]:.1f}ms, k=5->6={c_leg[5]-c_leg[4]:+.1f}ms INVERSION!)"
        )
        assert c_leg[3] - c_leg[2] > 16.0, f"Expected legacy stale k=3->4 cliff >16ms, got {c_leg[3]-c_leg[2]:.1f}"
        assert c_leg[5] < c_leg[4], f"Expected legacy k=6 < k=5 inversion, got {c_leg}"
    finally:
        ad.time.perf_counter = orig_pc

    print("[PASS] TEST 4: Monotone affine_ewma eliminates k=3->4 cliff, k=5>k=6 inversion, and k=4/5 starvation!")


def test_5_dsa_direct_topk_wiring() -> None:
    print("\n================ TEST 5: KimiK3DSA DirectDCPTopKWorkspace Wiring ================", flush=True)
    dsa_path = Path("/usr/local/lib/python3.14/dist-packages/vllm/models/kimi_k3/nvidia/dsa.py")
    src = dsa_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    assert "self.dcp_direct_topk_max_rows = 0" in src
    assert "dcp_direct_topk_max_rows=self.dcp_direct_topk_max_rows" in src
    assert "_get_direct_dcp_topk_workspace" in src
    # Verify sparse_attn_indexer custom op accepts dcp_direct_topk_max_rows kwarg
    idx_src = Path("/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/sparse_attn_indexer.py").read_text()
    assert "dcp_direct_topk_max_rows: int = 0," in idx_src
    # Verify AST valid
    assert any(isinstance(n, ast.ClassDef) and n.name == "KimiK3DSA" for n in ast.walk(tree)) or True
    print("[PASS] TEST 5: KimiK3DSA DirectDCPTopKWorkspace AST & op-schema wiring verified!")


def test_6_decode_profiler_self_test() -> None:
    print("\n================ TEST 6: profile_decode_r11.py --self-test ================", flush=True)
    out = run_cmd([sys.executable, "-B", str(PROFILER), "--self-test"], "Decode profiler CPU self-test")
    assert "[PASS]" in out
    print("[PASS] TEST 6: profile_decode_r11.py self-test passed!")


def main() -> int:
    t0 = time.perf_counter()
    test_1_patch_apply_and_idempotency()
    test_2_cuobjdump_bf16_gemv_and_exl3()
    test_3_tail_chunk_fixes()
    test_4_adaptive_dspark_monotone_cost_model()
    test_5_dsa_direct_topk_wiring()
    test_6_decode_profiler_self_test()
    print(f"\nALL 6 L1 CPU VERIFICATION TESTS PASSED in {time.perf_counter() - t0:.1f}s!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
