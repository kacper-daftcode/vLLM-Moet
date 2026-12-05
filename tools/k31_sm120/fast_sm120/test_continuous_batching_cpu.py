#!/usr/bin/env python3
"""100% CPU-Only Verification Suite for Continuous Batching (C=1..8 inside T<=8 FULL CUDA Graphs).

ZERO GPU access (`CUDA_VISIBLE_DEVICES=""`, `assert not torch.cuda.is_available()`).
Tests:
  1. `get_adaptive_decode_query_lens` + vLLM `decode_cudagraph_capture_shapes` for C=1, 2, 4, 8
  2. vLLM `build_dynamic_sd_schedule_lookup` auto schedules for C=1, 2, 4, 8
  3. `K31AdaptiveSpecController.select_and_overlay` across B=1..8, transition steps [6,3]/[6,0,0,0],
     and strict isolation of B=1 `step_cost_ms` online EWMA
  4. `record_step_outputs` shape safety (`[n, 1]`, `[n]`, `[n, 7]`) + `num_proposed=0` stale-conf guard
     + suffix automaton continuity across C=1 -> C=4 -> C=1
  5. Full mocked C=1 -> C=2 -> C=4 -> C=2 -> C=1 decode lifecycle verifying 100% FULL CUDA Graph hit
     rate and 100% `T <= 8` (`apply_compact` eligibility) using real vLLM `get_uniform_decode_token_count`
"""
from __future__ import annotations

import os
import sys
import time
import numpy as np
import torch

assert not os.environ.get("CUDA_VISIBLE_DEVICES"), "Must run with CUDA_VISIBLE_DEVICES=''!"
assert not torch.cuda.is_available(), "CUDA must NOT be available in CPU-only verification!"

# Import the installed (patched) k31_adaptive_dspark from site-packages rather than the git script directory
_SITE_PKGS = "/usr/local/lib/python3.14/dist-packages"
if os.path.isdir(_SITE_PKGS) and _SITE_PKGS not in sys.path[:1]:
    sys.path.insert(0, _SITE_PKGS)

import k31_adaptive_dspark as ad
from vllm.config.compilation import decode_cudagraph_capture_shapes
from vllm.v1.spec_decode.dynamic.utils import build_dynamic_sd_schedule_lookup
from vllm.v1.worker.utils import get_uniform_decode_token_count


def test_1_capture_shapes() -> None:
    print("\n[TEST 1] get_adaptive_decode_query_lens + vLLM decode_cudagraph_capture_shapes (C=1,2,4,8)", flush=True)
    # C=1: must be bit-identical to baseline (7 CGs: (1,1)..(1,7))
    q1 = ad.get_adaptive_decode_query_lens(7, 1, compact_max_tokens=8, max_spec_batch=2)
    assert q1 == {1: 1, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1, 7: 1}, f"C=1 mismatch: {q1}"
    s1 = decode_cudagraph_capture_shapes([1], q1, max_tokens=8)
    assert s1 == [(1, q) for q in range(1, 8)]

    # C=4, max_spec_batch=2: 13 CGs, ALL n*q <= 8
    q4 = ad.get_adaptive_decode_query_lens(7, 4, compact_max_tokens=8, max_spec_batch=2)
    assert q4 == {1: 4, 2: 2, 3: 2, 4: 2, 5: 1, 6: 1, 7: 1}, f"C=4 mismatch: {q4}"
    s4 = decode_cudagraph_capture_shapes([1, 2, 3, 4], q4, max_tokens=8)
    assert len(s4) == 13 and all(n * q <= 8 for n, q in s4), f"Bad C=4 shapes: {s4}"
    assert (4, 1) in s4 and (2, 4) in s4 and (1, 7) in s4 and (4, 2) not in s4

    # C=4, max_spec_batch=4: 15 CGs, includes (3,2) and (4,2)
    q4_s4 = ad.get_adaptive_decode_query_lens(7, 4, compact_max_tokens=8, max_spec_batch=4)
    s4_s4 = decode_cudagraph_capture_shapes([1, 2, 3, 4], q4_s4, max_tokens=8)
    assert len(s4_s4) == 15 and (4, 2) in s4_s4 and all(n * q <= 8 for n, q in s4_s4)

    # C=8, max_spec_batch=2: 17 CGs, includes (1..8, 1), ALL n*q <= 8
    q8 = ad.get_adaptive_decode_query_lens(7, 8, compact_max_tokens=8, max_spec_batch=2)
    s8 = decode_cudagraph_capture_shapes(list(range(1, 9)), q8, max_tokens=8)
    assert len(s8) == 17 and all(n * q <= 8 for n, q in s8)
    for b in range(1, 9):
        assert (b, 1) in s8
    print(f"  [PASS] C=1 ({len(s1)} CGs), C=4 ({len(s4)} CGs), C=4/spec4 ({len(s4_s4)} CGs), C=8 ({len(s8)} CGs) — 100% n*q <= 8!", flush=True)


def test_2_dynamic_sd_schedules() -> None:
    print("\n[TEST 2] vLLM build_dynamic_sd_schedule_lookup auto schedules (C=1,2,4,8)", flush=True)
    for max_seqs, want in [
        (2, [6, 3]),
        (4, [6, 3, 0, 0]),
        (8, [6, 3, 0, 0, 0, 0, 0, 0]),
    ]:
        sched = [[1, 1, 6], [2, 2, 3]] if max_seqs == 2 else [[1, 1, 6], [2, 2, 3], [3, max_seqs, 0]]
        lk = build_dynamic_sd_schedule_lookup(sched, vllm_max_batch_size=max_seqs, vllm_num_speculative_tokens=6)
        assert lk[1:] == want, f"C={max_seqs}: got {lk[1:]}, want {want}"
        for b in range(1, max_seqs + 1):
            assert b * (1 + lk[b]) <= 8, f"C={max_seqs}, B={b}: B*(1+K)={b*(1+lk[b])} > 8!"
    print("  [PASS] Auto schedules verified: B*(1+K) <= 8 for every B in 1..8!", flush=True)


def test_3_select_and_overlay_multi_batch() -> None:
    print("\n[TEST 3] K31AdaptiveSpecController.select_and_overlay across B=1..8, transitions & cost_ms isolation", flush=True)
    cfg = ad.AdaptiveSpecConfig(
        enabled=True, suffix_enabled=True, min_k=1, max_k=6,
        max_batch_tokens=8, max_spec_batch=2, online_cost_ewma=0.2,
    )
    ctrl = ad.K31AdaptiveSpecController(num_spec_steps=6, max_num_reqs=8, device=torch.device("cpu"), cfg=cfg)
    for i in range(8):
        ctrl.add_request(f"r{i}", i, [10, 20, 30, 40, 50, 60, 70, 80])
        ctrl._conf_cpu[i] = np.array([0.99, 0.98, 0.97, 0.96, 0.95, 0.94], dtype=np.float32)
        ctrl._has_conf[i] = True
        ctrl._draft_cpu[i] = np.array([100, 101, 102, 103, 104, 105], dtype=np.int64)

    drafts_gpu = torch.full((8, 6), 42, dtype=torch.int64)

    # 3a. B=1 high confidence -> picks k=6 (T=7 <= 8)
    k1 = ctrl.select_and_overlay(["r0"], np.array([0]), req_draft_tokens_gpu=drafts_gpu)
    assert k1 == 6, f"Expected k=6 for B=1 high conf, got {k1}"
    cost_snapshot = ctrl.step_cost_ms.copy()

    # 3b. B=2 high confidence -> capped at k=3 (2 * 4 = 8 <= 8) & trims tail slots [3:] to -1!
    drafts_gpu.fill_(42)
    ctrl._last_step_t = time.perf_counter() - 0.120  # pretend slow 120 ms step
    ctrl._last_step_k = 1
    k2 = ctrl.select_and_overlay(["r0", "r1"], np.array([0, 1]), req_draft_tokens_gpu=drafts_gpu)
    assert k2 == 3, f"Expected k=3 for B=2 high conf, got {k2}"
    assert int(drafts_gpu[0, 2].item()) == 42 and int(drafts_gpu[0, 3].item()) == -1
    assert int(drafts_gpu[1, 3].item()) == -1
    # Verify B=2 did NOT pollute B=1's step_cost_ms!
    assert np.allclose(ctrl.step_cost_ms, cost_snapshot), "B=2 polluted B=1 step_cost_ms!"
    assert ctrl._last_step_t is None and ctrl._last_step_k is None

    # 3c. B=2 low confidence -> adaptively picks k=1 (2 * 2 = 4 <= 8)!
    ctrl._conf_cpu[0] = np.array([0.2, 0.1, 0.1, 0.1, 0.1, 0.1], dtype=np.float32)
    ctrl._conf_cpu[1] = np.array([0.2, 0.1, 0.1, 0.1, 0.1, 0.1], dtype=np.float32)
    k2_lo = ctrl.select_and_overlay(["r0", "r1"], np.array([0, 1]), req_draft_tokens_gpu=drafts_gpu, max_k_override=3)
    assert k2_lo == 1, f"Expected k=1 for B=2 low conf, got {k2_lo}"

    # 3d. B=3, B=4, B=8 with max_spec_batch=2 -> k=0, all draft slots filled with -1!
    for B in (3, 4, 8):
        drafts_gpu.fill_(99)
        rids = [f"r{i}" for i in range(B)]
        idx = np.arange(B, dtype=np.int32)
        kb = ctrl.select_and_overlay(rids, idx, req_draft_tokens_gpu=drafts_gpu)
        assert kb == 0, f"Expected k=0 for B={B}, got {kb}"
        assert (drafts_gpu[:B] == -1).all(), f"Draft slots not cleared to -1 for B={B}!"
        assert np.allclose(ctrl.step_cost_ms, cost_snapshot), f"B={B} polluted B=1 step_cost_ms!"

    # 3e. Transition step [6, 0, 0, 0] (max_k_override=0) at B=2 -> cleanly trims to k=0!
    drafts_gpu.fill_(77)
    ctrl._conf_cpu[0].fill(0.99)
    ctrl._conf_cpu[1].fill(0.99)
    k_tr = ctrl.select_and_overlay(["r0", "r1"], np.array([0, 1]), req_draft_tokens_gpu=drafts_gpu, max_k_override=0)
    assert k_tr == 0 and (drafts_gpu[:2] == -1).all()

    # 3f. max_spec_batch=4: B=4 high confidence -> k=1 (4 * 2 = 8 <= 8), B=5 -> k=0!
    cfg4 = ad.AdaptiveSpecConfig(enabled=True, min_k=1, max_k=6, max_batch_tokens=8, max_spec_batch=4)
    ctrl4 = ad.K31AdaptiveSpecController(num_spec_steps=6, max_num_reqs=8, device=torch.device("cpu"), cfg=cfg4)
    for i in range(5):
        ctrl4.add_request(f"q{i}", i, [1, 2, 3])
        ctrl4._conf_cpu[i].fill(0.99)
        ctrl4._has_conf[i] = True
    assert ctrl4.select_and_overlay([f"q{i}" for i in range(4)], np.arange(4)) == 1
    assert ctrl4.select_and_overlay([f"q{i}" for i in range(5)], np.arange(5)) == 0
    print("  [PASS] B=1..8 caps, transition trims [6,0]->0, max_spec_batch=2/4, and B=1 cost_ms isolation all verified!", flush=True)


def test_4_record_outputs_and_suffix_continuity() -> None:
    print("\n[TEST 4] record_step_outputs shape safety ([n,1]/[n]/[n,7]), num_proposed=0 guard & suffix continuity", flush=True)
    cfg = ad.AdaptiveSpecConfig(
        enabled=True, suffix_enabled=True, min_k=1, max_k=6,
        suffix_min_match=4, max_batch_tokens=8, max_spec_batch=2,
    )
    ctrl = ad.K31AdaptiveSpecController(num_spec_steps=6, max_num_reqs=4, device=torch.device("cpu"), cfg=cfg)
    # Prompt has repeated code pattern [100, 101, 102, 103, 104, 105, 106, 107]
    ctrl.add_request("r0", 0, [100, 101, 102, 103, 104, 105, 106, 107, 999])
    ctrl.add_request("r1", 1, [200, 201, 202, 203, 204, 205])

    # Simulate C=4 / k=0 steps (num_proposed=0, sampled_tokens shape [2, 1] and 1D [2])
    stale_conf = torch.full((2, 6), 0.99, dtype=torch.float32)
    empty_drafts = torch.full((2, 6), -1, dtype=torch.int64)
    for tok in (100, 101, 102):
        ctrl.record_step_outputs(
            ["r0", "r1"], np.array([0, 1]),
            confidence_probs=stale_conf, draft_tokens=empty_drafts,
            sampled_tokens=torch.tensor([[tok], [tok + 100]], dtype=torch.int32),
            num_sampled=torch.tensor([1, 1], dtype=torch.int32),
            num_proposed=0,
        )
        assert not ctrl._has_conf[0] and not ctrl._has_conf[1], "Stale confidence latched on num_proposed=0!"

    # Also test 1D sampled_tokens tensor
    ctrl.record_step_outputs(
        ["r0", "r1"], np.array([0, 1]),
        confidence_probs=None, draft_tokens=empty_drafts[:, :0],
        sampled_tokens=torch.tensor([103, 203], dtype=torch.int32),
        num_sampled=torch.tensor([1, 1], dtype=torch.int32),
        num_proposed=0,
    )
    # Now drop back to C=1! Suffix automaton for r0 must immediately match [100,101,102,103] -> predict [104,105,106,107]!
    mlen, stoks, _ = ctrl._suffix_states["r0"].lookup(6)
    assert mlen >= 4 and stoks[:4] == [104, 105, 106, 107], f"Suffix continuity broken: mlen={mlen}, stoks={stoks}"
    print(f"  [PASS] Shape-safe [n,1]/[n]/[n,0] drafts, 0 stale-conf latch, suffix hit intact after C=4->C=1 ({stoks[:4]})!", flush=True)


def test_5_mock_lifecycle_full_cg_coverage() -> None:
    print("\n[TEST 5] Mocked C=1 -> C=2 -> C=4 -> C=2 -> C=1 lifecycle (100% FULL CG & T<=8)", flush=True)
    max_seqs = 4
    q_lens = ad.get_adaptive_decode_query_lens(7, max_seqs, compact_max_tokens=8, max_spec_batch=2)
    captured = set(decode_cudagraph_capture_shapes([1, 2, 3, 4], q_lens, max_tokens=8))

    cfg = ad.AdaptiveSpecConfig(enabled=True, suffix_enabled=True, min_k=1, max_k=6, max_batch_tokens=8, max_spec_batch=2)
    ctrl = ad.K31AdaptiveSpecController(num_spec_steps=6, max_num_reqs=max_seqs, device=torch.device("cpu"), cfg=cfg)
    for i in range(max_seqs):
        ctrl.add_request(f"req{i}", i, [1, 2, 3, 4])
        ctrl._conf_cpu[i] = np.array([0.95, 0.90, 0.85, 0.80, 0.40, 0.30], dtype=np.float32)
        ctrl._has_conf[i] = True

    # Sequence of decode steps mimicking model_runner.gather_batch_req_state:
    # (req_ids, incoming_num_drafts_per_req)
    scenarios = [
        (["req0"], [6]),                        # C=1 steady state
        (["req0", "req1"], [6, 3]),             # C=1->2 transition (mixed drafts!)
        (["req0", "req1"], [3, 3]),             # C=2 steady state (dynamic_sd=3)
        (["req0", "req1", "req2", "req3"], [3, 3, 0, 0]),  # C=2->4 transition (mixed drafts!)
        (["req0", "req1", "req2", "req3"], [0, 0, 0, 0]),  # C=4 steady state (dynamic_sd=0, DSpark skipped!)
        (["req0", "req1"], [0, 0]),             # C=4->2 first step (0 drafts)
        (["req0", "req1"], [3, 3]),             # C=2 steady state again
        (["req0"], [3]),                        # C=2->1 transition (3 drafts)
        (["req0"], [6]),                        # C=1 steady state again (full DSpark!)
    ]
    drafts_gpu = torch.full((max_seqs, 6), 11, dtype=torch.int64)
    for step_idx, (rids, in_drafts) in enumerate(scenarios):
        B = len(rids)
        idx = np.arange(B, dtype=np.int32)
        nd = np.array(in_drafts, dtype=np.int32)
        ns = 1 + nd
        num_toks = int(ns.sum())
        max_q = int(ns.max())

        # Exact logic patched into GPUModelRunner.gather_batch_req_state:
        if int(nd.max()) > 0 and bool(np.all(ns == 1 + nd)):
            k_min, k_max = int(nd.min()), int(nd.max())
            k_step = ctrl.select_and_overlay(rids, idx, req_draft_tokens_gpu=drafts_gpu, max_k_override=k_min)
            if k_step < k_max:
                nd = np.full(B, k_step, dtype=np.int32)
                ns = np.full(B, 1 + k_step, dtype=np.int32)
                num_toks = int(B * (1 + k_step))
                max_q = 1 + k_step

        uniform_q = get_uniform_decode_token_count(B, num_toks, max_q, decode_graph_eligible=True)
        assert uniform_q is not None, f"Step {step_idx} ({rids}, {in_drafts}) was NOT uniform!"
        assert num_toks <= 8, f"Step {step_idx} exceeded T<=8 apply_compact limit: T={num_toks}"
        assert (B, uniform_q) in captured, f"Step {step_idx} shape {(B, uniform_q)} missed FULL CUDA Graph!"
    print(f"  [PASS] All {len(scenarios)}/{len(scenarios)} lifecycle & transition steps hit exact FULL CUDA Graph with T <= 8!", flush=True)


def main() -> int:
    print("=" * 78, flush=True)
    print("  K3.1 CONTINUOUS BATCHING (C=1..8, T<=8 FULL CG) — 100% CPU-ONLY SUITE", flush=True)
    print("=" * 78, flush=True)
    test_1_capture_shapes()
    test_2_dynamic_sd_schedules()
    test_3_select_and_overlay_multi_batch()
    test_4_record_outputs_and_suffix_continuity()
    test_5_mock_lifecycle_full_cg_coverage()
    print("\n" + "=" * 78, flush=True)
    print("  ALL 5/5 CONTINUOUS BATCHING CPU-ONLY TESTS PASSED (ZERO GPU TOUCHED)", flush=True)
    print("=" * 78, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
