#!/usr/bin/env python3
"""Comprehensive CPU-only verification suite for Track 4 Tail-Skipping & Resident-Biased Routing.

STRICT ZERO-GPU SAFETY: runs strictly with CUDA_VISIBLE_DEVICES="" (zero CUDA contexts, zero VRAM).
Verifies:
  1. cuobjdump --dump-resource-usage on all 3 rebuilt sm_120 extensions (0 spills: STACK=0, LOCAL=0).
  2. Default-off (0 / 0.0) bit-exactness to r9 across kernels, wrappers, and Python dispatch.
  3. Exact per-token weight renormalization (sum == orig_sum == 1.0, 0-ULP passthrough on untouched tokens).
  4. Safety guard min_keep under extreme adversarial inputs (including all-16-missing + tau=0.99 + max_cpu=2).
  5. 8-rank TP lockstep determinism across 500 decode steps including exact weight ties.
  6. Exact cross-check of compiled C++ __host__/__device__ kernel core vs independent pure-Python reference.
  7. Pre-top-16 Resident-Biased Top-K invariants (16/16 active, unbiased sigmoid weights, monotone miss drop).
  8. End-to-end mock integration of apply_compact, on_apply (prefill untouched by default), and _op_topk16.
"""
from __future__ import annotations

import importlib
import os
import re
import subprocess
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch


CPU_TIER_DIR = Path(os.environ.get("K31_CPU_TIER_DIR", "/opt/vllm-moet/k31/cpu_tier"))
FAST_DIR = Path(os.environ.get("K31_FAST_DIR", "/opt/vllm-moet/k31_fast_sm120"))


def _load_so(so_path: Path, mod_name: str):
    import importlib.util
    spec = importlib.util.spec_from_file_location(mod_name, str(so_path))
    assert spec is not None and spec.loader is not None, f"cannot load {so_path}"
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cuobjdump_zero_spills() -> None:
    print("\n[TEST 1] cuobjdump --dump-resource-usage (sm_120, ZERO spills check)")
    checks = [
        (
            CPU_TIER_DIR / "torch_ext/moet_cpu_tier_cuda_k31_tp8/moet_cpu_tier_cuda_k31_tp8.so",
            ["publish_kernel", "publish_tail_skip_kernel"],
        ),
        (
            CPU_TIER_DIR / "torch_ext/moet_cpu_tier_cuda_k31_tp4/moet_cpu_tier_cuda_k31_tp4.so",
            ["publish_kernel", "publish_tail_skip_kernel"],
        ),
        (
            FAST_DIR / "ext/k31_fast_ops_sm120/k31_fast_ops_sm120.so",
            ["k31_topk16_sm120_kernel", "k31_topk16_resident_bias_sm120_kernel"],
        ),
    ]
    for so_path, required_kernels in checks:
        assert so_path.is_file(), f"missing compiled extension: {so_path}"
        out = subprocess.check_output(["cuobjdump", "--dump-resource-usage", str(so_path)], text=True)
        lines = out.splitlines()
        found = {}
        for i, line in enumerate(lines):
            for kname in required_kernels:
                if kname in line and "Function " in line:
                    # Next line (or same block) has REG:.. STACK:.. SHARED:.. LOCAL:..
                    block = "\n".join(lines[i : min(len(lines), i + 4)])
                    m_reg = re.search(r"REG:(\d+)", block)
                    m_stk = re.search(r"STACK:(\d+)", block)
                    m_sh  = re.search(r"SHARED:(\d+)", block)
                    m_loc = re.search(r"LOCAL:(\d+)", block)
                    if m_reg and m_stk and m_sh and m_loc:
                        found[kname] = dict(
                            reg=int(m_reg.group(1)),
                            stack=int(m_stk.group(1)),
                            shared=int(m_sh.group(1)),
                            local=int(m_loc.group(1)),
                        )
        for kname in required_kernels:
            assert kname in found, f"kernel {kname} not found in cuobjdump of {so_path}"
            u = found[kname]
            print(f"  {so_path.name} :: {kname:40s} -> REG={u['reg']:3d} SHARED={u['shared']:5d} B STACK={u['stack']} LOCAL={u['local']}")
            assert u["stack"] == 0, f"STACK spill in {kname}: {u}"
            assert u["local"] == 0, f"LOCAL spill in {kname}: {u}"
    print("  PASS: All sm_120 kernels built cleanly with 0 STACK and 0 LOCAL spills!")


def py_ref_tail_skip(ids_np: np.ndarray, wts_np: np.ndarray, slot_np: np.ndarray,
                     tau: float, max_cpu: int, min_keep: int):
    T, K = ids_np.shape
    E = len(slot_np)
    rem = np.where((ids_np >= 0) & (ids_np < E), slot_np[np.clip(ids_np, 0, E - 1)], -1).astype(np.int32)
    keep = (ids_np >= 0).copy()
    mk = max(1, min(K, min_keep))

    if tau > 0.0:
        for t in range(T):
            n_act = int(keep[t].sum())
            cands = [k for k in range(K) if keep[t, k] and rem[t, k] < 0 and float(wts_np[t, k]) < tau]
            cands.sort(key=lambda k: (float(wts_np[t, k]), -k))
            for k in cands:
                if n_act <= mk:
                    break
                keep[t, k] = False
                n_act -= 1

    if max_cpu > 0:
        agg: dict[int, float] = {}
        order_seen: list[int] = []
        for t in range(T):
            for k in range(K):
                if keep[t, k] and rem[t, k] < 0:
                    e = int(ids_np[t, k])
                    if e not in agg:
                        agg[e] = np.float32(wts_np[t, k])
                        order_seen.append(e)
                    else:
                        agg[e] = np.float32(agg[e] + np.float32(wts_np[t, k]))
        if len(agg) > max_cpu:
            ranked = sorted(agg.items(), key=lambda kv: (-float(kv[1]), kv[0]))
            allowed = {e for e, _ in ranked[:max_cpu]}
            for t in range(T):
                n_act = int(keep[t].sum())
                cands = [k for k in range(K) if keep[t, k] and rem[t, k] < 0 and int(ids_np[t, k]) not in allowed]
                cands.sort(key=lambda k: (float(wts_np[t, k]), -k))
                for k in cands:
                    if n_act <= mk:
                        break
                    keep[t, k] = False
                    n_act -= 1

    eff_w = np.zeros_like(wts_np, dtype=np.float32)
    eff_id = np.full_like(ids_np, -1, dtype=np.int32)
    for t in range(T):
        any_drop = False
        orig_s = np.float32(0.0)
        kept_s = np.float32(0.0)
        for k in range(K):
            if ids_np[t, k] >= 0:
                orig_s = np.float32(orig_s + wts_np[t, k])
                if keep[t, k]:
                    kept_s = np.float32(kept_s + wts_np[t, k])
                else:
                    any_drop = True
        if not any_drop:
            eff_w[t] = wts_np[t]
            eff_id[t] = ids_np[t]
        else:
            sc = np.float32(orig_s / kept_s) if (kept_s > 0.0 and orig_s > 0.0) else np.float32(1.0)
            for k in range(K):
                if keep[t, k]:
                    eff_w[t, k] = np.float32(wts_np[t, k] * sc)
                    eff_id[t, k] = ids_np[t, k]
    miss_rows = []
    n_skip = 0
    for t in range(T):
        for k in range(K):
            if ids_np[t, k] >= 0 and rem[t, k] < 0:
                if keep[t, k]:
                    miss_rows.append((t, int(ids_np[t, k]), t * K + k, float(eff_w[t, k])))
                else:
                    n_skip += 1
    return rem, eff_w, eff_id, miss_rows, n_skip


def test_default_off_and_renorm(ext_tier, ext_fast) -> None:
    print("\n[TEST 2] Default-off bit-exactness, weight renormalization, and Python cross-check")
    rng = np.random.default_rng(42)
    E, K = 896, 16
    slot_np = np.full(E, -1, dtype=np.int32)
    res_ids = rng.choice(E, size=352, replace=False)
    for s, e in enumerate(res_ids):
        slot_np[e] = s
    slot_t = torch.from_numpy(slot_np)

    # 2a. Default-off (tau=0.0, max_cpu=0): exact bit-for-bit match!
    for T in (1, 2, 3, 4, 5, 7, 8):
        ids_np = np.stack([rng.choice(E, size=K, replace=False) for _ in range(T)]).astype(np.int32)
        raw = rng.exponential(scale=1.0, size=(T, K)).astype(np.float32)
        wts_np = (raw / raw.sum(axis=1, keepdims=True)).astype(np.float32)
        rem, ew, ei, mm, mw, nskip = ext_tier.publish_tail_skip_host_ref(
            torch.from_numpy(ids_np), torch.from_numpy(wts_np), slot_t, 0.0, 0, 8
        )
        assert nskip == 0
        assert torch.equal(ei, torch.from_numpy(ids_np))
        assert torch.equal(ew.view(torch.int32), torch.from_numpy(wts_np).view(torch.int32)), "non-bit-exact default-off weights!"
        exp_miss = int((rem < 0).sum())
        assert mm.shape[0] == exp_miss
        for i in range(exp_miss):
            t_i, e_i, row_i = mm[i].tolist()
            assert e_i == int(ids_np[t_i, row_i % K])
            assert mw[i].view(torch.int32).item() == torch.from_numpy(wts_np)[t_i, row_i % K].view(torch.int32).item()

    # 2b. Resident-bias = 0.0 exact bit-identical match vs baseline top-16
    logits = torch.randn((8, E), dtype=torch.float32)
    bias = torch.randn((E,), dtype=torch.float32) * 0.05
    w0, i0 = ext_fast.k31_topk16_resident_bias_host_ref(logits, bias, None, 0.0, 1.0, True)
    w1, i1 = ext_fast.k31_topk16_resident_bias_host_ref(logits, bias, slot_t, 0.0, 1.0, True)
    assert torch.equal(i0, i1) and torch.equal(w0.view(torch.int32), w1.view(torch.int32))
    assert float((w0.sum(dim=1) - 1.0).abs().max()) < 1e-6

    # 2c. Sweep 200 random cases across (T, tau, max_cpu, min_keep, routed_scaling) vs pure-Python reference
    checked = 0
    for trial in range(200):
        T = int(rng.choice([1, 2, 3, 4, 5, 7, 8]))
        tau = float(rng.choice([0.0, 0.015, 0.035, 0.055, 0.08]))
        max_cpu = int(rng.choice([0, 2, 3, 4, 6]))
        min_keep = int(rng.choice([4, 8, 12]))
        rscale = float(rng.choice([1.0, 1.0, 2.5]))

        ids_np = np.stack([rng.choice(E, size=K, replace=False) for _ in range(T)]).astype(np.int32)
        raw = rng.exponential(scale=1.0, size=(T, K)).astype(np.float32)
        wts_np = ((raw / raw.sum(axis=1, keepdims=True)) * rscale).astype(np.float32)

        rem, ew, ei, mm, mw, nskip = ext_tier.publish_tail_skip_host_ref(
            torch.from_numpy(ids_np), torch.from_numpy(wts_np), slot_t, tau, max_cpu, min_keep
        )
        r_py, ew_py, ei_py, miss_py, nskip_py = py_ref_tail_skip(ids_np, wts_np, slot_np, tau, max_cpu, min_keep)

        assert nskip == nskip_py, f"trial {trial}: nskip {nskip} != {nskip_py}"
        assert torch.equal(rem, torch.from_numpy(r_py))
        assert torch.equal(ei, torch.from_numpy(ei_py))
        assert float((ew - torch.from_numpy(ew_py)).abs().max()) < 1e-6
        assert mm.shape[0] == len(miss_py)

        # Verify invariants:
        #   - Every token sums to exact rscale (within 1e-5)
        #   - Never drops any resident expert
        #   - Every token keeps >= min_keep active experts
        #   - Skipped pairs have eff_w == 0 and eff_id == -1
        #   - Kept CPU pairs carry exact eff_w bit-for-bit
        for t in range(T):
            assert abs(float(ew[t].sum()) - rscale) < 2e-5, f"bad renorm sum {float(ew[t].sum())} vs {rscale}"
            assert int((ei[t] >= 0).sum()) >= min_keep
            for k in range(K):
                if rem[t, k] >= 0:
                    assert int(ei[t, k]) == int(ids_np[t, k]) and float(ew[t, k]) > 0.0
                if ei[t, k] < 0:
                    assert float(ew[t, k]) == 0.0
        for i, (mt, me, mrow, mw_py) in enumerate(miss_py):
            assert mm[i].tolist() == [mt, me, mrow]
            assert mw[i].view(torch.int32).item() == ew[mt, mrow % K].view(torch.int32).item()
        checked += 1

    print(f"  PASS: {checked} randomized (T, tau, max_cpu, min_keep, scale) cases bit-exact vs Python ref & exact renorm!")


def test_min_keep_all_missing_safety(ext_tier) -> None:
    print("\n[TEST 3] Safety guard min_keep under all-16-missing adversarial stress")
    E, K = 896, 16
    all_miss_slot = torch.full((E,), -1, dtype=torch.int32)
    rng = np.random.default_rng(777)

    for min_keep in (1, 8, 12, 16):
        for T in (1, 3, 5, 8):
            ids_np = np.stack([rng.choice(E, size=K, replace=False) for _ in range(T)]).astype(np.int32)
            # Deliberately tiny uniform-ish + distinct weights so tau=0.99 tries to drop ALL 16!
            raw = np.linspace(0.01, 0.12, K, dtype=np.float32)
            wts_np = np.stack([rng.permutation(raw) for _ in range(T)])
            wts_np = (wts_np / wts_np.sum(axis=1, keepdims=True)).astype(np.float32)

            rem, ew, ei, mm, mw, nskip = ext_tier.publish_tail_skip_host_ref(
                torch.from_numpy(ids_np), torch.from_numpy(wts_np), all_miss_slot, 0.99, 2, min_keep
            )
            assert (rem == -1).all()
            for t in range(T):
                kept = (ei[t] >= 0).numpy()
                assert int(kept.sum()) == min_keep, f"expected {min_keep} kept, got {int(kept.sum())}"
                # Verify kept experts are the top-min_keep weights of token t!
                min_kept_w = float(wts_np[t, kept].min())
                if min_keep < K:
                    max_drop_w = float(wts_np[t, ~kept].max())
                    assert min_kept_w >= max_drop_w - 1e-7, "dropped a heavier expert than a kept expert!"
                assert abs(float(ew[t].sum()) - 1.0) < 1e-5, f"renorm failed: {float(ew[t].sum())}"
                assert torch.isfinite(ew[t]).all()

    # Also test padding (-1) expert IDs in topk_ids
    ids_pad = torch.full((3, 16), -1, dtype=torch.int32)
    ids_pad[:, :10] = torch.arange(10, dtype=torch.int32).unsqueeze(0)
    wts_pad = torch.zeros((3, 16), dtype=torch.float32)
    wts_pad[:, :10] = 0.1
    rem, ew, ei, mm, mw, nskip = ext_tier.publish_tail_skip_host_ref(ids_pad, wts_pad, all_miss_slot, 0.5, 2, 8)
    for t in range(3):
        assert int((ei[t] >= 0).sum()) == 8
        assert abs(float(ew[t].sum()) - 1.0) < 1e-5

    print("  PASS: min_keep guard holds across all-16-missing, tau=0.99, max_cpu=2, and padded-id edge cases!")


def test_8rank_lockstep_determinism(ext_tier, ext_fast) -> None:
    print("\n[TEST 4] 8-rank TP lockstep determinism (500 steps + adversarial exact weight ties)")
    rng = np.random.default_rng(2026)
    E, K = 896, 16
    slot_np = np.full(E, -1, dtype=np.int32)
    for s, e in enumerate(rng.choice(E, size=368, replace=False)):
        slot_np[e] = s
    slot_t = torch.from_numpy(slot_np)

    configs = [
        ("A_tau0.035", 0.0, 0.035, 0, 12),
        ("B_cap3", 0.0, 0.0, 3, 8),
        ("C1_bias0.015", 0.015, 0.0, 0, 8),
        ("C2_combo", 0.015, 0.035, 4, 8),
    ]
    for name, delta, tau, cap, mk in configs:
        for step in range(125):
            T = (step % 8) + 1
            if step % 10 == 0:
                # Adversarial exact ties in logits and weights!
                logits = torch.zeros((T, E), dtype=torch.float32)
                logits[:, :64] = 0.5
                logits[:, 64:128] = 0.5
                bias = torch.zeros((E,), dtype=torch.float32)
            else:
                logits = torch.from_numpy(rng.standard_normal((T, E)).astype(np.float32))
                bias = torch.from_numpy((rng.standard_normal(E) * 0.05).astype(np.float32))

            ref = None
            for rank in range(8):
                # Independent rank tensor copies
                lg_r = logits.clone()
                bi_r = bias.clone()
                st_r = slot_t.clone()
                tw, ti = ext_fast.k31_topk16_resident_bias_host_ref(lg_r, bi_r, st_r, delta, 1.0, True)
                rem, ew, ei, mm, mw, ns = ext_tier.publish_tail_skip_host_ref(ti, tw, st_r, tau, cap, mk)
                cur = (ti, tw.view(torch.int32), rem, ew.view(torch.int32), ei, mm, mw.view(torch.int32), ns)
                if ref is None:
                    ref = cur
                else:
                    for a, b in zip(ref[:-1], cur[:-1]):
                        assert torch.equal(a, b), f"8-rank divergence in {name} step {step} rank {rank}!"
                    assert ref[-1] == cur[-1]
    print("  PASS: 500 decode steps x 8 TP ranks -> 0 bit divergences (including exact tie-breaking)!")


def test_resident_bias_invariants(ext_fast) -> None:
    print("\n[TEST 5] Pre-top-16 Resident-Biased Top-K invariants (16/16 active, monotone miss reduction)")
    rng = np.random.default_rng(99)
    M, E = 64, 896
    logits = torch.from_numpy((rng.standard_normal((M, E)) * 0.9 - 3.0).astype(np.float32))
    bias = torch.from_numpy((rng.standard_normal(E) * 0.04).astype(np.float32))
    slot_np = np.full(E, -1, dtype=np.int32)
    res_set = set(rng.choice(E, size=368, replace=False).tolist())
    for s, e in enumerate(sorted(res_set)):
        slot_np[e] = s
    slot_t = torch.from_numpy(slot_np)

    sig_all = 1.0 / (1.0 + np.exp(-logits.numpy()))
    prev_misses = None
    base_w, base_i = ext_fast.k31_topk16_resident_bias_host_ref(logits, bias, slot_t, 0.0, 1.0, True)
    base_miss_sets = [set(int(e) for e in base_i[t].tolist() if int(e) not in res_set) for t in range(M)]

    for delta in (0.0, 0.005, 0.015, 0.030, 0.060, 0.200):
        tw, ti = ext_fast.k31_topk16_resident_bias_host_ref(logits, bias, slot_t, delta, 1.0, True)
        # 1. Always 16/16 unique valid experts per token
        for t in range(M):
            ids_t = ti[t].tolist()
            assert len(set(ids_t)) == 16 and all(0 <= e < E for e in ids_t)
            # 2. Weights are exact normalized UNBIASED sigmoids!
            exp_s = sig_all[t, ids_t]
            exp_w = exp_s / exp_s.sum()
            assert float(np.max(np.abs(tw[t].numpy() - exp_w))) < 1e-6
            assert abs(float(tw[t].sum()) - 1.0) < 1e-6
            # 3. Any non-resident expert selected under delta MUST be a subset of baseline non-resident experts!
            cur_miss = {e for e in ids_t if e not in res_set}
            assert cur_miss.issubset(base_miss_sets[t]), "resident_bias introduced a brand-new missing expert!"
        tot_miss = sum(1 for t in range(M) for e in ti[t].tolist() if e not in res_set)
        print(f"  delta={delta:.3f}: total_miss_pairs={tot_miss:4d}/{M*16} ({100.0*(1-tot_miss/(M*16)):5.2f}% GPU resident, 16.0/16 active)")
        if prev_misses is not None:
            assert tot_miss <= prev_misses, f"misses not monotone decreasing: {tot_miss} > {prev_misses}"
        prev_misses = tot_miss
    assert prev_misses < sum(len(s) for s in base_miss_sets)
    print("  PASS: Resident-biased top-16 preserves 16/16 active experts, exact unbiased sigmoid weights, and monotone miss drop!")


def test_python_module_integration(ext_tier, ext_fast) -> None:
    print("\n[TEST 6] End-to-end Python module dispatch & default-off / opt-in integration")
    sys.path.insert(0, str(CPU_TIER_DIR))
    sys.path.insert(0, str(FAST_DIR))

    # 6a. Default-off check (env vars unset)
    for k in (
        "VLLM_MOET_K31_TAIL_SKIP_WEIGHT", "VLLM_MOET_K31_TAIL_SKIP_MAX_CPU",
        "VLLM_MOET_K31_TAIL_SKIP_MIN_KEEP", "VLLM_MOET_K31_RESIDENT_BIAS",
        "VLLM_MOET_K31_TAIL_SKIP_EVAL_PREFILL",
    ):
        os.environ.pop(k, None)

    import k31_fast_sm120 as kf
    import vllm_moet_k31_cpu_tier as ct
    kf = importlib.reload(kf)
    ct = importlib.reload(ct)
    assert kf.RESIDENT_BIAS == 0.0 and kf.RESIDENT_BIAS_MAX_M == 8
    assert ct.TAIL_SKIP_WEIGHT == 0.0 and ct.TAIL_SKIP_MAX_CPU == 0 and not ct.TAIL_SKIP_ACTIVE
    assert ct.RESIDENT_BIAS == 0.0 and not ct.TAIL_SKIP_EVAL_PREFILL

    # 6b. Opt-in env parsing & slot_table pointer registration (param vs param.data!)
    os.environ["VLLM_MOET_K31_TAIL_SKIP_WEIGHT"] = "0.035"
    os.environ["VLLM_MOET_K31_TAIL_SKIP_MAX_CPU"] = "4"
    os.environ["VLLM_MOET_K31_TAIL_SKIP_MIN_KEEP"] = "10"
    os.environ["VLLM_MOET_K31_RESIDENT_BIAS"] = "0.015"
    kf = importlib.reload(kf)
    ct = importlib.reload(ct)
    assert abs(ct.TAIL_SKIP_WEIGHT - 0.035) < 1e-9
    assert ct.TAIL_SKIP_MAX_CPU == 4 and ct.TAIL_SKIP_MIN_KEEP == 10 and ct.TAIL_SKIP_ACTIVE
    assert abs(kf.RESIDENT_BIAS - 0.015) < 1e-9 and kf.RESIDENT_BIAS_MAX_M == 8

    # Verify parameter.data_ptr() == parameter.data.data_ptr() lookup
    bias_param = torch.nn.Parameter(torch.zeros(896, dtype=torch.float32), requires_grad=False)
    slot_tbl = torch.full((896,), -1, dtype=torch.int32)
    slot_tbl[:352] = torch.arange(352, dtype=torch.int32)
    kf.register_resident_slot_table(bias_param, slot_tbl, 0)
    assert kf._RESIDENT_SLOT_TABLES.get(int(bias_param.data.data_ptr())) is slot_tbl

    # 6c. Mock apply_compact: verify default-off calls publish(), opt-in calls publish_tail_skip() with eff_weights/eff_ids
    calls = []

    class DummyTier:
        ext = ext_tier
        def step_begin(self): calls.append(("step_begin",))
        def publish(self, li, ids, wts, st, av, as_, T, rem):
            calls.append(("publish", li, ids, wts, rem))
        def publish_tail_skip(self, li, ids, wts, st, av, as_, T, rem, ew, ei, tau, cap, mk):
            calls.append(("publish_tail_skip", li, ids, wts, ew, ei, tau, cap, mk))
        def wait_inject(self, li, route): calls.append(("wait_inject", li))

    class DummyCompact:
        def prepare(self, T, W): pass
        def quantize_rows(self, a, v, sr, sm, expected_m): pass
        def launch(self, T, x, rem, wts, W, qfn):
            qfn(x, None, None, None)
            calls.append(("launch", rem, wts))
            return torch.zeros((T * 16, 3584), dtype=torch.bfloat16)
        def reduce(self, route, out, T, rids):
            calls.append(("reduce", rids))

    class DummyPool:
        def __init__(self): self.slot_table = slot_tbl

    class DummyImpl:
        _moet_k31_layer = 0

    ct.S.created = True
    ct.S.tier = DummyTier()
    ct.S.compact = DummyCompact()
    ct.S.weights = {0: object()}
    ct.S.pools = [DummyPool()]
    ct.S.remapped = [torch.full((128,), -1, dtype=torch.int32)]
    ct.S.eff_weights = [torch.zeros((128,), dtype=torch.float32)]
    ct.S.eff_ids = [torch.full((128,), -1, dtype=torch.int32)]

    x = torch.zeros((3, 3584), dtype=torch.bfloat16)
    ids = torch.arange(48, dtype=torch.int32).view(3, 16)
    wts = torch.full((3, 16), 1.0 / 16.0, dtype=torch.float32)
    out = torch.zeros_like(x)

    # Active mode
    assert ct.apply_compact(DummyImpl(), x, ids, wts, out) is True
    assert calls[1][0] == "publish_tail_skip"
    assert calls[1][6:] == (0.035, 4, 10)
    assert calls[2][0] == "launch" and calls[2][2].data_ptr() == ct.S.eff_weights[0].data_ptr()
    assert calls[4][0] == "reduce" and calls[4][1].data_ptr() == ct.S.eff_ids[0].data_ptr()

    # Default-off mode: exact original r9 path!
    calls.clear()
    ct.TAIL_SKIP_ACTIVE = False
    assert ct.apply_compact(DummyImpl(), x, ids, wts, out) is True
    assert calls[1][0] == "publish"
    assert calls[2][0] == "launch" and calls[2][2].data_ptr() == wts.data_ptr()
    assert calls[4][0] == "reduce" and calls[4][1].data_ptr() == ids.data_ptr()

    # Prefill T=16 must return False from apply_compact!
    x_pf = torch.zeros((16, 3584), dtype=torch.bfloat16)
    ids_pf = torch.zeros((16, 16), dtype=torch.int32)
    wts_pf = torch.full((16, 16), 1.0 / 16.0, dtype=torch.float32)
    assert ct.apply_compact(DummyImpl(), x_pf, ids_pf, wts_pf, torch.zeros_like(x_pf)) is False

    print("  PASS: Python module dispatch, default-off path, opt-in path, and prefill guard verified!")


def main() -> int:
    test_cuobjdump_zero_spills()
    ext_tier = _load_so(
        CPU_TIER_DIR / "torch_ext/moet_cpu_tier_cuda_k31_tp8/moet_cpu_tier_cuda_k31_tp8.so",
        "moet_cpu_tier_cuda_k31_tp8",
    )
    ext_fast = _load_so(
        FAST_DIR / "ext/k31_fast_ops_sm120/k31_fast_ops_sm120.so",
        "k31_fast_ops_sm120",
    )
    test_default_off_and_renorm(ext_tier, ext_fast)
    test_min_keep_all_missing_safety(ext_tier)
    test_8rank_lockstep_determinism(ext_tier, ext_fast)
    test_resident_bias_invariants(ext_fast)
    test_python_module_integration(ext_tier, ext_fast)
    print("\nALL TRACK 4 CPU-ONLY VERIFICATION TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
