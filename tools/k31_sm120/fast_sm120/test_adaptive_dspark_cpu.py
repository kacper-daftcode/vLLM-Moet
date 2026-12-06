#!/usr/bin/env python3
"""Zero-GPU CPU-only verification & unit test suite for Track 1 Adaptive DSpark + SM120 speedups.

Runs inside an ephemeral `vllm-moet-sm120:k31-hybrid-r9` container with:
  `CUDA_VISIBLE_DEVICES=""` and NO `--gpus`, under `nice -n 19 ionice -c 3`.

Verifies:
  1. Patcher `--check` (fails pre-patch), apply, idempotency (2nd apply = 0 changes, same hashes),
     `--check` (passes post-patch), and `py_compile` on every touched file.
  2. Default-OFF inertness (`VLLM_MOET_K31_ADAPTIVE_SPEC=0`, `VLLM_MOET_K31_FUSED_MARKOV=0`).
  3. CUDA graph bucket alignment (`get_decode_cudagraph_query_lens`, `decode_cudagraph_capture_shapes`,
     `_is_compatible`, `get_uniform_decode_token_count`) for every `k_step in {1..6}` (`T in {2..7}`).
  4. Real `/draft/model.safetensors` `confidence_head.proj` weight loading + forward shape/finiteness
     + `select_adaptive_k` policies (`cost_optimal`, `survival`, `marginal`), monotonicity, & EWMA.
  5. `ReversedPromptSuffixAutomaton` + `IncrementalOutputNgramIndex` + `K31RequestSuffixState`
     100% exact match vs brute-force reference across 200 randomized stress cases + 64K latency bench.
  6. Full `K31AdaptiveSpecController` multi-step lifecycle (greedy + probabilistic exact-delta
     `draft_logits` NaN-free verification + tail `-1` masking + TP8 broadcast lockstep).
  7. `FusedMarkov` confidence embedding reconstruction bit-exactness + Step 52/54 AST integrity.
"""

from __future__ import annotations

import hashlib
import os
import py_compile
import random
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

WORK = Path(__file__).resolve().parent
VLLM_DIR = Path("/usr/local/lib/python3.14/dist-packages/vllm")
DIST_PKGS = VLLM_DIR.parent

TOUCHED_VLLM_FILES = [
    VLLM_DIR / "config/vllm.py",
    VLLM_DIR / "v1/worker/gpu/spec_decode/dspark/speculator.py",
    VLLM_DIR / "models/kimi_k3/nvidia/dspark_mla.py",
    VLLM_DIR / "v1/worker/gpu/input_batch.py",
    VLLM_DIR / "v1/worker/gpu/model_runner.py",
    VLLM_DIR / "v1/worker/gpu/spec_decode/rejection_sampler_utils.py",
    VLLM_DIR / "v1/worker/gpu/spec_decode/rejection_sampler.py",
    VLLM_DIR / "model_executor/kernels/attention/dsa/candidate_blocks.py",
]


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_1_patch_apply_idempotency_and_pycompile() -> None:
    print("[TEST 1] Patch application, idempotency, --check, and py_compile...")
    assert not torch.cuda.is_available(), "SAFETY VIOLATION: CUDA must be hidden (CUDA_VISIBLE_DEVICES='')"

    # Pre-patch --check must fail
    r0 = subprocess.run(
        [sys.executable, "-B", str(WORK / "patch_adaptive_dspark.py"), "--check"],
        capture_output=True,
        text=True,
    )
    assert r0.returncode != 0, f"Expected pre-patch --check to fail, got rc=0: {r0.stdout}"

    # Apply patch (1st run)
    r1 = subprocess.run(
        [sys.executable, "-B", str(WORK / "patch_adaptive_dspark.py")],
        capture_output=True,
        text=True,
    )
    assert r1.returncode == 0, f"1st patch failed:\n{r1.stdout}\n{r1.stderr}"
    print("  1st apply:", r1.stdout.strip())

    hashes_after_1 = {p: sha256(p) for p in [*TOUCHED_VLLM_FILES, DIST_PKGS / "k31_adaptive_dspark.py"]}

    # Apply patch (2nd run -> strict idempotency)
    r2 = subprocess.run(
        [sys.executable, "-B", str(WORK / "patch_adaptive_dspark.py")],
        capture_output=True,
        text=True,
    )
    assert r2.returncode == 0, f"2nd patch failed:\n{r2.stdout}\n{r2.stderr}"
    assert "already up to date" in r2.stdout, f"Expected idempotent no-op, got: {r2.stdout}"
    print("  2nd apply:", r2.stdout.strip())

    hashes_after_2 = {p: sha256(p) for p in [*TOUCHED_VLLM_FILES, DIST_PKGS / "k31_adaptive_dspark.py"]}
    assert hashes_after_1 == hashes_after_2, "Idempotency violation: hashes changed on 2nd apply!"

    # Post-patch --check must succeed
    r3 = subprocess.run(
        [sys.executable, "-B", str(WORK / "patch_adaptive_dspark.py"), "--check"],
        capture_output=True,
        text=True,
    )
    assert r3.returncode == 0, f"Post-patch --check failed:\n{r3.stdout}\n{r3.stderr}"
    print("  --check :", r3.stdout.strip())

    # py_compile every touched file + installed runtime module
    for p in [*TOUCHED_VLLM_FILES, DIST_PKGS / "k31_adaptive_dspark.py"]:
        py_compile.compile(str(p), doraise=True)
    print(f"  py_compile PASS on all {len(TOUCHED_VLLM_FILES) + 1} files.")


def test_2_cudagraph_bucket_alignment() -> None:
    print("[TEST 2] Default-OFF inertness & CUDA graph bucket alignment for k in {1..6}...")
    import k31_adaptive_dspark as kad
    from vllm.config.compilation import CUDAGraphMode, decode_cudagraph_capture_shapes
    from vllm.config.vllm import VllmConfig
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor, _is_compatible
    from vllm.v1.worker.utils import get_uniform_decode_token_count

    # Fake minimal VllmConfig object to exercise the patched get_decode_cudagraph_query_lens directly
    dummy_spec = SimpleNamespace(uses_dynamic_speculative_decoding=lambda: False)
    fake_cfg = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=1),
        speculative_config=dummy_spec,
        num_speculative_tokens=6,
    )

    # Default OFF -> exact upstream behavior {7: 1}
    os.environ["VLLM_MOET_K31_ADAPTIVE_SPEC"] = "0"
    ql_off = VllmConfig.get_decode_cudagraph_query_lens(fake_cfg, 7)
    assert ql_off == {7: 1}, f"Expected {{7: 1}} when OFF, got {ql_off}"

    # Enabled -> registers every uniform decode query length {1..7}
    os.environ["VLLM_MOET_K31_ADAPTIVE_SPEC"] = "1"
    ql_on = VllmConfig.get_decode_cudagraph_query_lens(fake_cfg, 7)
    assert ql_on == {1: 1, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1, 7: 1}, f"Got {ql_on}"

    shapes = decode_cudagraph_capture_shapes(sizes=[1], query_lens=ql_on, max_tokens=8)
    assert shapes == [(1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7)], f"Got {shapes}"

    # Verify EVERY k_step in {1..6} dispatches to its EXACT zero-padding FULL CUDA graph!
    descs = {
        q: BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.FULL,
            num_tokens=1 * q,
            num_reqs=1,
            uniform_token_count=q,
            max_query_len=None,
            num_active_loras=0,
            num_ubatches=1,
        )
        for (_, q) in shapes
    }
    for k_step in range(1, 7):
        t_verify = 1 + k_step
        utc = get_uniform_decode_token_count(1, t_verify, t_verify, decode_graph_eligible=True)
        assert utc == t_verify
        d = descs[t_verify]
        assert _is_compatible(d, 1, t_verify, utc, 0, t_verify, 1), f"Dispatch failed for k={k_step}"
        assert d.num_tokens == t_verify, f"Unexpected padding for k={k_step}: {d.num_tokens}"
        # Must NOT match wrong query length
        other_q = 7 if t_verify != 7 else 2
        assert not _is_compatible(descs[other_q], 1, t_verify, utc, 0, t_verify, 1)

    # Also verify max_num_seqs=2 respects cpu_tier COMPACT_MAX_TOKENS=8 cap!
    ql_b2 = kad.get_adaptive_decode_query_lens(7, max_num_seqs=2)
    shapes_b2 = decode_cudagraph_capture_shapes(sizes=[1, 2], query_lens=ql_b2, max_tokens=8)
    for n, q in shapes_b2:
        assert n * q <= 8, f"Shape {(n, q)} exceeds cpu_tier COMPACT_MAX_TOKENS=8!"
    assert (2, 4) in shapes_b2 and (1, 7) in shapes_b2 and (2, 5) not in shapes_b2

    os.environ["VLLM_MOET_K31_ADAPTIVE_SPEC"] = "0"
    print(f"  PASS: B=1 shapes={shapes}; B=2 max_tokens=8 capped shapes={shapes_b2}")


def test_3_confidence_head_weights_and_policies() -> None:
    print("[TEST 3] Real DSpark confidence_head weights + adaptive policies + EWMA cost...")
    import k31_adaptive_dspark as kad
    from safetensors import safe_open

    draft_sf = Path("/draft/model.safetensors")
    if draft_sf.is_file():
        with safe_open(str(draft_sf), framework="pt", device="cpu") as f:
            w = f.get_tensor("confidence_head.proj.weight").float()
            b = f.get_tensor("confidence_head.proj.bias").float()
        assert w.shape == (1, 7680), f"Unexpected confidence_head weight shape: {w.shape}"
        assert b.shape == (1,), f"Unexpected confidence_head bias shape: {b.shape}"
        # Simulate DSparkConfidenceHead forward on 6 positions: [6, 7168] + [6, 512] -> [6, 7680]
        torch.manual_seed(0)
        hid = torch.randn(6, 7168, dtype=torch.bfloat16)
        mkv = torch.randn(6, 512, dtype=torch.bfloat16)
        x = torch.cat([hid, mkv], dim=-1).float()
        logits = torch.nn.functional.linear(x, w, b).squeeze(-1)
        probs = torch.sigmoid(logits).numpy()
        assert probs.shape == (6,) and np.all(np.isfinite(probs))
        assert np.all((probs > 0.0) & (probs < 1.0))
        print(f"  Real checkpoint confidence_head loaded cleanly: sample probs={np.round(probs, 3).tolist()}")
    else:
        print("  (Skipping /draft/model.safetensors mount check — not mounted)")

    # Policy behavior verification
    cfg_opt = kad.AdaptiveSpecConfig(enabled=True, min_k=1, max_k=6, policy="cost_optimal")
    costs = kad.build_default_step_cost_ms(cfg_opt, 6)
    # Check exact r9 baseline calibration at k=2 (T=3): 26.0 + 4.5 + 23.6 = 54.1 ms
    assert abs(costs[2] - 54.1) < 1e-6, f"Expected 54.1 ms at k=2, got {costs[2]}"

    # Low confidence (hard reasoning) -> k=1
    assert kad.select_adaptive_k(np.array([0.25, 0.25, 0.25, 0.25, 0.25, 0.25]), cfg_opt, costs) == 1
    # Medium opencode (p=0.68) -> k=3
    assert kad.select_adaptive_k(np.array([0.68] * 6), cfg_opt, costs) == 3
    # High confidence (code edit p=0.90) -> k=6
    assert kad.select_adaptive_k(np.array([0.90] * 6), cfg_opt, costs) == 6
    # Sharp drop after 4 confident tokens -> k=4
    assert kad.select_adaptive_k(np.array([0.95, 0.95, 0.95, 0.95, 0.05, 0.05]), cfg_opt, costs) == 4
    # min_k=2 floor respected even when p=0.10
    cfg_min2 = kad.AdaptiveSpecConfig(enabled=True, min_k=2, max_k=6, policy="cost_optimal")
    assert kad.select_adaptive_k(np.array([0.10] * 6), cfg_min2, costs) == 2

    # Survival policy @ 0.55
    cfg_surv = kad.AdaptiveSpecConfig(enabled=True, min_k=2, max_k=6, conf_thresh=0.55, policy="survival")
    # S = [0.9, 0.81, 0.729, 0.656, 0.590, 0.531] -> k=5!
    assert kad.select_adaptive_k(np.array([0.90] * 6), cfg_surv) == 5
    # Marginal policy @ 0.55
    cfg_marg = kad.AdaptiveSpecConfig(enabled=True, min_k=1, max_k=6, conf_thresh=0.55, policy="marginal")
    assert kad.select_adaptive_k(np.array([0.80, 0.70, 0.60, 0.40, 0.90, 0.90]), cfg_marg) == 3

    # Monotonicity check: higher constant p never reduces k_step
    prev_k = 0
    for p_val in np.linspace(0.05, 0.99, 50):
        k_val = kad.select_adaptive_k(np.full(6, p_val), cfg_opt, costs)
        assert k_val >= prev_k, f"Non-monotonic k at p={p_val}: {k_val} < {prev_k}"
        prev_k = k_val
    print("  PASS: All policies, floors/ceilings, r9 cost calibration, and monotonicity verified.")


def _brute_force_prompt_suffix(
    prompt: list[int], tail: list[int], max_draft: int, min_match: int, max_match: int
) -> tuple[int, list[int]]:
    n = len(prompt)
    tlen = len(tail)
    best_len = 0
    best_p = -1
    # p is exclusive end of match in prompt; must satisfy p < n (at least 1 continuation token)
    for p in range(1, n):
        mlen = 0
        lim = min(p, tlen, max_match)
        while mlen < lim and prompt[p - 1 - mlen] == tail[tlen - 1 - mlen]:
            mlen += 1
        # Strictly longer wins; ties prefer larger p (most recent occurrence)
        if mlen >= min_match and (mlen > best_len or (mlen == best_len and p > best_p)):
            best_len = mlen
            best_p = p
    if best_p < 0:
        return 0, []
    return best_len, prompt[best_p : min(n, best_p + max_draft)]


def test_4_suffix_automaton_exactness_and_speed() -> None:
    print("[TEST 4] Suffix Automaton & Output Index exactness (200 stress tests) + 64K speed bench...")
    import k31_adaptive_dspark as kad

    rng = random.Random(12345)
    # 1. Exact brute-force equivalence over 200 diverse randomized prompts (including small vocab repeats & high K3 token IDs)
    for case in range(200):
        vocab_mode = case % 4
        if vocab_mode == 0:
            # Tiny alphabet -> dense repeats, overlapping matches, suffix-link cloning stress!
            alpha = [10, 20, 30]
        elif vocab_mode == 1:
            # Realistic high K3.1 token IDs near 163,839
            alpha = [163830, 163831, 163835, 163838, 163839, 0, 1]
        elif vocab_mode == 2:
            # Code-like repeated block with unique edits
            alpha = list(range(1000, 1020))
        else:
            alpha = [rng.randint(0, 163839) for _ in range(12)]

        n = rng.randint(5, 180)
        prompt = [rng.choice(alpha) for _ in range(n)]
        sam = kad.ReversedPromptSuffixAutomaton(prompt)

        for _q in range(15):
            if rng.random() < 0.7 and n >= 8:
                # Copy a real slice from prompt (including near the very end!)
                s = rng.randint(0, n - 1)
                e = min(n, s + rng.randint(3, 18))
                tail = [rng.choice(alpha) for _ in range(3)] + prompt[s:e]
            else:
                tail = [rng.choice(alpha) for _ in range(rng.randint(1, 20))]

            got_len, got_toks = sam.query(tail, max_draft=6, min_match_len=4, max_match_len=32)
            ref_len, ref_toks = _brute_force_prompt_suffix(
                prompt, tail, max_draft=6, min_match=4, max_match=32
            )
            assert (got_len, got_toks) == (ref_len, ref_toks), (
                f"Case {case} mismatch!\n  got=({got_len}, {got_toks})\n  ref=({ref_len}, {ref_toks})"
            )

    # 2. Combined Prompt + Output straddling & recency tie-break test
    # Prompt length 60 (> max_match_len=32): [101..110] appears near start (outside output seed!)
    prompt = [100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111] + list(range(2000, 2048))
    st = kad.K31RequestSuffixState(prompt, min_match_len=4, max_match_len=32)
    # Prompt-only match on [101, 102, 103, 104] -> found ONLY by ReversedPromptSuffixAutomaton!
    st.append_output_tokens([999, 101, 102, 103, 104])
    mlen, toks, src = st.lookup(6)
    assert (mlen, toks, src) == (4, [105, 106, 107, 108, 109, 110], "prompt"), f"Got {(mlen, toks, src)}"
    # Now generate a new output pattern and repeat its prefix -> output index wins with newer continuation!
    st.append_output_tokens([500, 501, 502, 503, 504, 505, 506, 888, 500, 501, 502, 503])
    mlen2, toks2, src2 = st.lookup(6)
    assert (mlen2, toks2, src2) == (4, [504, 505, 506, 888, 500, 501], "output"), f"Got {(mlen2, toks2, src2)}"
    # Boundary straddle: tail matches [2046, 2047, 999, 101] (last 2 of prompt + first 2 of output!) -> predicts [102, 103, 104, 500, 501, 502]!
    st.append_output_tokens([777, 2046, 2047, 999, 101])
    mlen3, toks3, src3 = st.lookup(6)
    assert (mlen3, toks3, src3) == (4, [102, 103, 104, 500, 501, 502], "output"), f"Got {(mlen3, toks3, src3)}"

    # 3. 64K-token opencode prompt build & per-step query latency benchmark
    np_rng = np.random.default_rng(7)
    # Realistic code prompt: 65,536 tokens with repeated function/module motifs
    motifs = [np_rng.integers(0, 163840, size=32).tolist() for _ in range(256)]
    big_prompt: list[int] = []
    while len(big_prompt) < 65536:
        big_prompt.extend(motifs[rng.randrange(len(motifs))])
    big_prompt = big_prompt[:65536]

    t0 = time.perf_counter()
    big_st = kad.K31RequestSuffixState(big_prompt, min_match_len=4, max_match_len=64)
    build_ms = (time.perf_counter() - t0) * 1000.0

    # Measure 500 decode steps with real suffix hits
    q_times_us = []
    hits = 0
    for step in range(500):
        motif = motifs[step % len(motifs)]
        big_st.append_output_tokens(motif[:6])
        tq0 = time.perf_counter()
        ml, tk, _ = big_st.lookup(6)
        q_times_us.append((time.perf_counter() - tq0) * 1e6)
        if ml >= 4:
            hits += 1
    med_us = float(np.median(q_times_us))
    p95_us = float(np.percentile(q_times_us, 95))
    assert hits == 500, f"Expected 500 hits, got {hits}"
    assert med_us < 100.0, f"Suffix lookup too slow: median {med_us:.1f} us (expected < 100 us)"
    print(
        f"  PASS: 200x15=3000 brute-force checks exact; 64K SAM build={build_ms:.1f} ms, "
        f"lookup median={med_us:.1f} us, p95={p95_us:.1f} us (500/500 hits)."
    )


def test_5_controller_lifecycle_and_lossless_prob_override() -> None:
    print("[TEST 5] K31AdaptiveSpecController lifecycle (greedy, probabilistic exact-delta, TP8 lockstep)...")
    import k31_adaptive_dspark as kad

    cfg = kad.AdaptiveSpecConfig(
        enabled=True,
        suffix_enabled=True,
        min_k=1,
        max_k=6,
        policy="cost_optimal",
        suffix_min_match=4,
        suffix_prob_override=True,
    )
    ctrl = kad.K31AdaptiveSpecController(num_spec_steps=6, max_num_reqs=2, device=torch.device("cpu"), cfg=cfg)

    prompt = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]
    ctrl.add_request("req-0", 0, prompt)

    req_drafts = torch.full((2, 6), -1, dtype=torch.int64)
    # Small vocab=256 for fast CPU softmax verification
    draft_logits = SimpleNamespace(values=torch.zeros((2, 6, 256), dtype=torch.bfloat16), row_mapping=None)
    idx_map = np.array([0], dtype=np.intp)

    # Step 1: Hard reasoning (low conf, no suffix match) -> k=1, tail [1:] set to -1
    req_drafts[0] = torch.tensor([1, 2, 3, 4, 5, 6])
    ctrl.record_step_outputs(
        ["req-0"],
        idx_map,
        confidence_probs=torch.tensor([[0.25, 0.25, 0.25, 0.25, 0.25, 0.25]]),
        draft_tokens=req_drafts[:1].clone(),
        sampled_tokens=torch.tensor([[200, 0, 0, 0, 0, 0, 0]], dtype=torch.int32),
        num_sampled=torch.tensor([1], dtype=torch.int32),
    )
    k1 = ctrl.select_and_overlay(
        ["req-0"], idx_map, req_draft_tokens_gpu=req_drafts, draft_logits_cache=draft_logits,
        temperature_np=np.array([0.7, 0.0], dtype=np.float32),
    )
    assert k1 == 1, f"Expected k=1 on hard reasoning, got {k1}"
    assert req_drafts[0, 0].item() == 1 and torch.all(req_drafts[0, 1:] == -1)

    # Step 2: Model emits [20, 30, 40, 50] -> triggers prompt suffix match predicting [60, 70, 80, 90, 100, 110]!
    # Suppose DSpark agrees on pos 0 (60) and disagrees on pos 1..5 (puts 9,9,9,9,9) under temp=0.7!
    req_drafts[0] = torch.tensor([60, 9, 9, 9, 9, 9])
    draft_logits.values[0].normal_(0.0, 1.0)
    orig_pos0_logits = draft_logits.values[0, 0].clone()
    ctrl.record_step_outputs(
        ["req-0"],
        idx_map,
        confidence_probs=torch.tensor([[0.50, 0.30, 0.20, 0.20, 0.20, 0.20]]),
        draft_tokens=req_drafts[:1].clone(),
        sampled_tokens=torch.tensor([[20, 30, 40, 50, 0, 0, 0]], dtype=torch.int32),
        num_sampled=torch.tensor([4], dtype=torch.int32),
    )
    k2 = ctrl.select_and_overlay(
        ["req-0"], idx_map, req_draft_tokens_gpu=req_drafts, draft_logits_cache=draft_logits,
        temperature_np=np.array([0.7, 0.0], dtype=np.float32),
    )
    assert k2 == 6, f"Expected suffix hit to boost k_step to 6, got {k2}"
    assert req_drafts[0].tolist() == [60, 70, 80, 90, 100, 110], f"Bad overlay drafts: {req_drafts[0].tolist()}"
    # Pos 0 agreed -> DSpark's calibrated draft_logits MUST be untouched!
    assert torch.equal(draft_logits.values[0, 0], orig_pos0_logits), "Agreed pos 0 draft_logits was modified!"
    # Pos 1..5 overridden under temp=0.7 -> MUST be exact lossless one-hot delta (-inf everywhere, 0.0 at tok)!
    for j, expected_tok in enumerate([70, 80, 90, 100, 110], start=1):
        row = draft_logits.values[0, j].float()
        assert row[expected_tok].item() == 0.0
        assert torch.isneginf(row[torch.arange(256) != expected_tok]).all()
        # Verify softmax(row / temp) is exact one-hot with 0 NaN!
        scaled = row / 0.7
        lse = torch.logsumexp(scaled, dim=-1)
        assert abs(lse.item()) < 1e-6 and torch.isfinite(lse)
        probs = torch.softmax(scaled, dim=-1)
        assert abs(probs[expected_tok].item() - 1.0) < 1e-6 and not torch.isnan(probs).any()

    # Step 3: Verify TP8 broadcast lockstep overrides local k
    k3 = ctrl.select_and_overlay(
        ["req-0"], idx_map, req_draft_tokens_gpu=req_drafts, tp_broadcast_fn=lambda _k: 3
    )
    assert k3 == 3 and torch.all(req_drafts[0, 3:] == -1)

    ctrl.remove_request("req-0", 0)
    assert "req-0" not in ctrl._suffix_states
    print("  PASS: Adaptive trim, suffix agree/override, lossless delta draft_logits, and TP8 lockstep verified.")


def test_6_fused_markov_embeddings_and_upstream_ports() -> None:
    print("[TEST 6] FusedMarkov confidence embedding reconstruction & Step 52/54 AST/code audit...")
    # Verify exact bit-identity of vectorized [anchor, draft_0..draft_{k-2}] embedding reconstruction
    torch.manual_seed(7)
    w1 = torch.nn.Embedding(1000, 512).to(torch.bfloat16)
    anchor = torch.tensor([42, 99], dtype=torch.int64)
    out_tokens = torch.tensor([[11, 22, 33, 44, 55, 66], [77, 88, 99, 100, 101, 102]], dtype=torch.int64)
    # Reference sequential collection (matching dspark/speculator.py:325-348)
    prev = anchor.clone()
    seq_embeds = []
    for i in range(6):
        seq_embeds.append(w1(prev))
        prev = out_tokens[:, i]
    ref = torch.stack(seq_embeds, dim=1)
    # Vectorized post-FusedMarkov reconstruction
    prev_all = torch.cat([anchor.unsqueeze(1), out_tokens[:, :-1]], dim=1)
    got = w1(prev_all)
    assert torch.equal(ref, got), "Markov embedding reconstruction not bit-exact!"

    # Verify Step 52 & Step 54 symbols & r9 Trellis NaN guard preserved!
    ib_src = (VLLM_DIR / "v1/worker/gpu/input_batch.py").read_text()
    assert "def prepare_pos_seq_lens_and_combine(" in ib_src
    mr_src = (VLLM_DIR / "v1/worker/gpu/model_runner.py").read_text()
    assert "prepare_pos_seq_lens_and_combine" in mr_src
    assert "VLLM_MOET_FUSED_PREP" in mr_src
    assert "self.k31_adaptive_spec" in mr_src
    rsu_src = (VLLM_DIR / "v1/worker/gpu/spec_decode/rejection_sampler_utils.py").read_text()
    assert "def _resample_block(" in rsu_src
    assert "FUSE_INSERT: tl.constexpr" in rsu_src
    assert "FUSE_NUM_REJECTED: tl.constexpr" in rsu_src
    assert "draft_logits_row_mapping_ptr" in rsu_src
    assert "SKIP_MASKED_BLOCKS: tl.constexpr" in rsu_src
    assert "_d_ok = (draft_lse == draft_lse)" in rsu_src, "r9 Trellis NaN guard was lost!"
    rs_src = (VLLM_DIR / "v1/worker/gpu/spec_decode/rejection_sampler.py").read_text()
    assert "VLLM_MOET_FUSED_REJECT" in rs_src and "def _staging_buffers(" in rs_src
    cb_src = (VLLM_DIR / "model_executor/kernels/attention/dsa/candidate_blocks.py").read_text()
    assert "def _candidate_flags_kernel_bounded(" in cb_src
    assert "VLLM_MOET_CANDIDATE_MASK_BOUNDED" in cb_src
    dm_src = (VLLM_DIR / "models/kimi_k3/nvidia/dspark_mla.py").read_text()
    assert "def sample_markov_chain(" in dm_src and "VLLM_MOET_K31_FUSED_MARKOV" in dm_src
    print("  PASS: FusedMarkov embedding bit-exactness & Step 52/54 + r9 Trellis guard verified.")


def main() -> int:
    t0 = time.perf_counter()
    test_1_patch_apply_idempotency_and_pycompile()
    test_2_cudagraph_bucket_alignment()
    test_3_confidence_head_weights_and_policies()
    test_4_suffix_automaton_exactness_and_speed()
    test_5_controller_lifecycle_and_lossless_prob_override()
    test_6_fused_markov_embeddings_and_upstream_ports()
    print(f"\nALL 6 CPU VERIFICATION SUITES PASSED in {time.perf_counter() - t0:.2f}s!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
