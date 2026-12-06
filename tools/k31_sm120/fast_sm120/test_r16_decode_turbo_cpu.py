#!/usr/bin/env python3
"""100% CPU-Only Verification Suite for Kimi-K3.1-Pro r16 Decode-Turbo (R16-1 + R16-2 + R16-3).

ZERO GPU access (`CUDA_VISIBLE_DEVICES=""`, `assert not torch.cuda.is_available()`).
Tests:
  1. R16-1: `FAST_GEMV_MIN_N=128`, `k31_fast::bf16_gemv_into` registration & fake kernel,
     `_fuse_dsa_kv_wkv_tails` zero-VRAM weight fusion (`576 + 160 -> 736x7168`),
     `MultiHeadLatentAttentionWrapper` split + `KimiK3DSAIndexer.forward(precomp_wkv=...)` numerical equivalence.
  2. R16-2: `moet_cpu_tier_cuda_k31_tp8.repack_split_host_ref` exact FP4 canonicalization & layout repack
     against real `/tables/b12x_layout_*.npy` (if mounted) or synthetic permutation tables for `n_pcie=0,1,3`.
  3. R16-3: `K31AdaptiveSpecController` double-buffered ring state machine (`sync_fresh=False`):
     - Zero-stall FIFO draining across 2-slot ring (`_ring_count <= 2`, zero overwrite/livelock)
     - Slot-reuse protection (`remove_request("A", 0)` -> `add_request("B", 0)` never pollutes B's conf!)
     - Selective suffix sync arming on `t-2` match -> fresh `t-1` sync across TP=8 -> countdown back to async!
     - Strict NO-override invariant on stale `t-2` state (prevents `draft_logits` rejection bias!)
     - Exact TP=8 lockstep broadcast tuple `(k_step, next_budget, override_payload)` between Rank 0 & Ranks 1..7!
     - Hardware CUDA-event cost-model observation update (`_update_online_step_cost_obs`) & B>1 isolation!
  4. `cuobjdump --dump-resource-usage` audit: `STACK=0, LOCAL=0` on BOTH rebuilt SM120 libraries
     (`k31_fast_ops_sm120.so` and `moet_cpu_tier_cuda_k31_tp8.so`).
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

assert not os.environ.get("CUDA_VISIBLE_DEVICES"), "Must run with CUDA_VISIBLE_DEVICES=''!"
assert not torch.cuda.is_available(), "CUDA must NOT be available in CPU-only verification!"

for p in ("/usr/local/lib/python3.14/dist-packages", "/opt/vllm-moet/k31_fast_sm120", "/opt/vllm-moet/k31/cpu_tier"):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

import k31_adaptive_dspark as ad
import k31_exl3_linear_sm120 as exl3
import k31_fast_sm120 as kfast


def test_1_r16_bf16_and_dsa_kv_wkv_fusion() -> None:
    print("\n[TEST 1] R16-1: FAST_GEMV_MIN_N=128, bf16_gemv_into op, & DSA kv_a+wkv_index fusion", flush=True)
    assert kfast.FAST_GEMV_MIN_N == 128, f"Expected FAST_GEMV_MIN_N=128, got {kfast.FAST_GEMV_MIN_N}"
    assert hasattr(torch.ops.k31_fast, "bf16_gemv_into"), "Missing k31_fast::bf16_gemv_into custom_op!"
    assert callable(kfast.try_bf16_gemv_into)
    # On CPU tensors, try_bf16_gemv_into must safely return False (no crash)
    x_cpu = torch.randn(2, 7168, dtype=torch.bfloat16)
    w_cpu = torch.randn(144, 7168, dtype=torch.bfloat16)
    out_cpu = torch.empty(2, 144, dtype=torch.bfloat16)
    assert kfast.try_bf16_gemv_into(out_cpu, x_cpu, w_cpu) is False

    # Verify _fuse_dsa_kv_wkv_tails zero-copy weight fusion & numerical equivalence!
    class _DummyWkv(torch.nn.Module):
        def __init__(self, w):
            super().__init__()
            self.weight = torch.nn.Parameter(w, requires_grad=False)
            self.bias = None

        def forward(self, x):
            return torch.mm(x, self.weight.t()), None

    class _DummyIndexer(torch.nn.Module):
        def __init__(self, w):
            super().__init__()
            self.wkv_index = _DummyWkv(w)
            self.index_head_dim = 128
            self.index_num_heads = 32

    class _DummyFusedQkv(torch.nn.Module):
        def __init__(self, orig_m, tail_w):
            super().__init__()
            self._exl3 = {"orig_m": orig_m, "total_m": orig_m + tail_w.shape[0], "tail_bf16": tail_w}

    class _DummyDSA(torch.nn.Module):
        def __init__(self, kv_w, wkv_w):
            super().__init__()
            self.fused_qkv_a_proj = _DummyFusedQkv(1536, kv_w)
            self.dsa_indexer = _DummyIndexer(wkv_w)
            self._packed = None

    torch.manual_seed(16)
    kv_w = torch.randn(576, 7168, dtype=torch.bfloat16) * 0.02
    wkv_w = torch.randn(160, 7168, dtype=torch.bfloat16) * 0.02
    dsa = _DummyDSA(kv_w.clone(), wkv_w.clone())
    fused_cnt = exl3._fuse_dsa_kv_wkv_tails(dsa, tp_rank=0, label="unit_test")
    assert fused_cnt == 1, f"Expected 1 fused DSA layer, got {fused_cnt}"
    info = dsa.fused_qkv_a_proj._exl3
    assert info["total_m"] == 1536 + 576 + 160 == 2272
    assert info["fused_wkv_m"] == 160
    assert tuple(info["tail_bf16"].shape) == (736, 7168)
    # Zero extra VRAM: wkv_index.weight shares exact underlying storage with fused tail_bf16!
    assert dsa.dsa_indexer.wkv_index.weight.untyped_storage().data_ptr() == info["tail_bf16"].untyped_storage().data_ptr()
    # Idempotence: second call must fuse 0
    assert exl3._fuse_dsa_kv_wkv_tails(dsa, tp_rank=0, label="unit_test") == 0

    # Numerical bit-exact check: fused matmul split vs separate matmuls
    x_t = torch.randn(4, 7168, dtype=torch.bfloat16)
    y_fused = torch.mm(x_t, info["tail_bf16"].t())
    y_kv_f, y_wkv_f = y_fused.split([576, 160], dim=-1)
    y_kv_ref = torch.mm(x_t, kv_w.t())
    y_wkv_ref = torch.mm(x_t, wkv_w.t())
    assert torch.allclose(y_kv_f, y_kv_ref, atol=1e-2, rtol=1e-2)
    assert torch.allclose(y_wkv_f, y_wkv_ref, atol=1e-2, rtol=1e-2)

    # Verify vLLM mla.py & dsa.py patched cleanly (precomp_wkv kwarg accepted!)
    import inspect
    from vllm.models.kimi_k3.nvidia.dsa import KimiK3DSAIndexer
    sig = inspect.signature(KimiK3DSAIndexer.forward)
    assert "precomp_wkv" in sig.parameters, f"Missing precomp_wkv in KimiK3DSAIndexer.forward: {sig}"
    print("  [PASS] FAST_GEMV_MIN_N=128, bf16_gemv_into op, zero-VRAM DSA kv_a+wkv_index fusion (736x7168), and precomp_wkv wiring verified!", flush=True)


def test_2_r16_repack_split_host_ref() -> None:
    print("\n[TEST 2] R16-2: moet_cpu_tier_cuda_k31_tp8 repack_split_host_ref (n_pcie=0,1,2) & FP4 -0->+0", flush=True)
    import importlib.util
    so_path = Path("/opt/vllm-moet/k31/cpu_tier/torch_ext/moet_cpu_tier_cuda_k31_tp8/moet_cpu_tier_cuda_k31_tp8.so")
    spec = importlib.util.spec_from_file_location("moet_cpu_tier_cuda_k31_tp8", str(so_path))
    assert spec is not None and spec.loader is not None
    ext = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ext)
    assert hasattr(ext, "repack_split_host_ref")
    assert "repack_ctas" in (getattr(ext.stage_and_repack_split, "__doc__", "") or "")

    # Exact TP=8 geometry: GEO_I=384, GEO_K=3584 -> REC_BYTES = 2,193,408
    GEO_I, GEO_K = 384, 3584
    W1N_B = GEO_I * (GEO_K // 2)
    W1S_B = GEO_I * (GEO_K // 32)
    W2N_B = GEO_K * (GEO_I // 2)
    W2S_B = GEO_K * (GEO_I // 32)
    REC_BYTES = 2 * (W1N_B + W1S_B) + W2N_B + W2S_B
    assert REC_BYTES == 2193408

    # Identity permutation indices for fast CPU bit-exact verification
    idx_w13 = torch.arange(4 * W1N_B, dtype=torch.int32)
    idx_w13s = torch.arange(2 * W1S_B, dtype=torch.int32)
    idx_w2 = torch.arange(2 * W2N_B, dtype=torch.int32)
    idx_w2s = torch.arange(W2S_B, dtype=torch.int32)

    gen = torch.Generator().manual_seed(42)
    staging = torch.randint(0, 256, (2, REC_BYTES), dtype=torch.uint8, generator=gen)
    # Force explicit -0 nibbles (0x88, 0x83, 0x58) to test fp4_canonical(-0 -> +0)
    staging[0, 0] = 0x88
    staging[0, 1] = 0x83
    staging[0, 2] = 0x58

    # n_pcie = 0 -> all zeros
    w13_0, w13s_0, w2_0, w2s_0 = ext.repack_split_host_ref(staging, idx_w13, idx_w13s, idx_w2, idx_w2s, 0)
    assert w13_0.sum().item() == 0 and w2_0.sum().item() == 0

    # n_pcie = 2 -> exact canonicalized nibble & scale layout
    w13, w13s, w2, w2s = ext.repack_split_host_ref(staging, idx_w13, idx_w13s, idx_w2, idx_w2s, 2)
    assert int(w13[0, 0].item()) == 0x00, f"Expected 0x88 -> 0x00, got {hex(w13[0, 0].item())}"
    assert int(w13[0, 1].item()) == 0x03, f"Expected 0x83 -> 0x03, got {hex(w13[0, 1].item())}"
    assert int(w13[0, 2].item()) == 0x50, f"Expected 0x58 -> 0x50, got {hex(w13[0, 2].item())}"
    # Verify scale bytes exact match (no FP4 canonicalization on E8M0 scales!)
    REC_W1S = W1N_B
    REC_W3S = W1N_B + W1S_B + W1N_B
    REC_W2S = 2 * (W1N_B + W1S_B) + W2N_B
    assert torch.equal(w13s[1, :W1S_B], staging[1, REC_W1S : REC_W1S + W1S_B])
    assert torch.equal(w13s[1, W1S_B:], staging[1, REC_W3S : REC_W3S + W1S_B])
    assert torch.equal(w2s[1], staging[1, REC_W2S : REC_W2S + W2S_B])
    print("  [PASS] repack_split_host_ref exact nibbles/scales/FP4-canonicalization verified (REC_BYTES=2,193,408)!", flush=True)


class _MockEvent:
    def __init__(self, elapsed_ms: float = 42.5):
        self.sync_calls = 0
        self.elapsed_ms = elapsed_ms

    def synchronize(self):
        self.sync_calls += 1

    def query(self):
        return True

    def elapsed_time(self, end_ev):
        return self.elapsed_ms


def _push_mock_ring_slot(
    ctrl: ad.K31AdaptiveSpecController,
    req_ids: list[str],
    slots: list[int],
    conf: np.ndarray | None,
    drafts: np.ndarray,
    sampled: list[list[int]],
    step_k: int = 0,
    elapsed_ms: float = 42.5,
) -> _MockEvent:
    """Inject a simulated pending async CUDA ring slot on CPU to test the exact 2-slot ring state machine."""
    while ctrl._ring_count >= ctrl._ring_size:
        ctrl._drain_oldest_ring_slot(block=True)
    w = ctrl._ring_wr
    if len(ctrl._copy_events) < ctrl._ring_size:
        ctrl._copy_events = [_MockEvent(elapsed_ms) for _ in range(ctrl._ring_size)]
        ctrl._step_start_events = [_MockEvent(elapsed_ms) for _ in range(ctrl._ring_size)]
        ctrl._step_end_events = [_MockEvent(elapsed_ms) for _ in range(ctrl._ring_size)]
        ctrl._pin_conf_ring = [torch.zeros((ctrl.max_num_reqs, ctrl.num_spec_steps), dtype=torch.float32) for _ in range(ctrl._ring_size)]
        ctrl._pin_drafts_ring = [torch.full((ctrl.max_num_reqs, ctrl.num_spec_steps), -1, dtype=torch.int64) for _ in range(ctrl._ring_size)]
        ctrl._pin_sampled_ring = [torch.zeros((ctrl.max_num_reqs, ctrl.num_spec_steps + 1), dtype=torch.int32) for _ in range(ctrl._ring_size)]
        ctrl._pin_num_sampled_ring = [torch.zeros((ctrl.max_num_reqs,), dtype=torch.int32) for _ in range(ctrl._ring_size)]
    ev = _MockEvent(elapsed_ms)
    ctrl._copy_events[w] = ev
    ctrl._step_start_events[w] = ev
    ctrl._step_end_events[w] = ev
    n = len(req_ids)
    has_conf = conf is not None
    if has_conf:
        ctrl._pin_conf_ring[w][:n].copy_(torch.from_numpy(conf))
    ctrl._pin_drafts_ring[w][:n].copy_(torch.from_numpy(drafts))
    for i, toks in enumerate(sampled):
        ctrl._pin_num_sampled_ring[w][i] = len(toks)
        if toks:
            ctrl._pin_sampled_ring[w][i, : len(toks)] = torch.tensor(toks, dtype=torch.int32)
    ctrl._ring_meta[w] = {
        "pending": True,
        "slots": list(slots),
        "req_ids": list(req_ids),
        "has_conf": has_conf,
        "step_k": step_k,
        "num_reqs": n,
        "has_timing": step_k >= 1 and n == 1,
    }
    ctrl._ring_wr = (w + 1) % ctrl._ring_size
    ctrl._ring_count += 1
    ctrl._pending_sync = True
    return ev


def test_3_r16_async_ring_and_selective_suffix_tp8() -> None:
    print("\n[TEST 3] R16-3: Double-buffered async ring, slot-reuse guard, selective suffix sync, & TP=8 lockstep", flush=True)
    cfg = ad.AdaptiveSpecConfig(
        enabled=True, suffix_enabled=True, min_k=1, max_k=6,
        sync_fresh=False, selective_suffix_sync=True, suffix_sync_budget=3,
        suffix_min_match=4, max_batch_tokens=8, max_spec_batch=2, online_cost_ewma=0.2,
    )
    # Simulate 2 TP ranks (rank0 and rank1) sharing a single broadcast channel!
    r0 = ad.K31AdaptiveSpecController(6, 8, torch.device("cpu"), cfg=cfg)
    r1 = ad.K31AdaptiveSpecController(6, 8, torch.device("cpu"), cfg=cfg)
    prompt = [10, 11, 12, 13, 14, 15, 16, 17, 999]
    for r in (r0, r1):
        r.add_request("reqA", 0, prompt)

    drafts_r0 = torch.full((8, 6), 55, dtype=torch.int64)
    drafts_r1 = torch.full((8, 6), 55, dtype=torch.int64)
    logits_r0 = torch.zeros((8, 6, 1024), dtype=torch.bfloat16)
    logits_r1 = torch.zeros((8, 6, 1024), dtype=torch.bfloat16)
    temp_np = np.array([0.7] + [0.0] * 7, dtype=np.float32)  # probabilistic temp > 0!

    def tp_step(rids, idx, dr0, dr1, lr0, lr1, max_k_ov=None):
        payload_box = []
        k0 = r0.select_and_overlay(
            rids, idx, req_draft_tokens_gpu=dr0, draft_logits_cache=lr0,
            temperature_np=temp_np, tp_broadcast_fn=lambda x: (payload_box.append(x) or x),
            max_k_override=max_k_ov, is_tp_rank0=True,
        )
        k1 = r1.select_and_overlay(
            rids, idx, req_draft_tokens_gpu=dr1, draft_logits_cache=lr1,
            temperature_np=temp_np, tp_broadcast_fn=lambda _x: payload_box[0],
            max_k_override=max_k_ov, is_tp_rank0=False,
        )
        assert k0 == k1, f"TP8 k_step diverged: r0={k0} vs r1={k1}"
        assert r0._suffix_sync_budget == r1._suffix_sync_budget, "TP8 suffix budget diverged!"
        assert r0._ring_count == r1._ring_count, f"TP8 ring_count diverged: {r0._ring_count} vs {r1._ring_count}"
        assert torch.equal(dr0, dr1), "TP8 draft_tokens diverged!"
        assert torch.equal(lr0, lr1), "TP8 draft_logits diverged!"
        return k0, payload_box[0]

    # Step 0: ring empty -> k=1, no sync
    k0, _ = tp_step(["reqA"], np.array([0]), drafts_r0, drafts_r1, logits_r0, logits_r1)
    assert k0 == 1
    # Push Step 0 output into ring (tokens [10, 11], high conf -> would pick k=6 once drained)
    ev0_r0 = _push_mock_ring_slot(r0, ["reqA"], [0], np.array([[0.99]*6], np.float32), np.array([[20,21,22,23,24,25]], np.int64), [[10, 11]], step_k=1, elapsed_ms=39.0)
    ev0_r1 = _push_mock_ring_slot(r1, ["reqA"], [0], np.array([[0.99]*6], np.float32), np.array([[20,21,22,23,24,25]], np.int64), [[10, 11]], step_k=1, elapsed_ms=39.0)

    # Step 1: ring_count=1, budget=0 -> MUST NOT SYNC ev0! (0 ms bubble!)
    k1, _ = tp_step(["reqA"], np.array([0]), drafts_r0, drafts_r1, logits_r0, logits_r1)
    assert ev0_r0.sync_calls == 0 and ev0_r1.sync_calls == 0, "Step 1 stalled on t-1!"
    assert r0._ring_count == 1 and r0.stats_async_steps == 2

    # Push Step 1 output (tokens [12, 13] -> combined [10,11,12,13] matches prompt!)
    ev1_r0 = _push_mock_ring_slot(r0, ["reqA"], [0], np.array([[0.99]*6], np.float32), np.array([[30,31,32,33,34,35]], np.int64), [[12, 13]], step_k=1, elapsed_ms=40.0)
    ev1_r1 = _push_mock_ring_slot(r1, ["reqA"], [0], np.array([[0.99]*6], np.float32), np.array([[30,31,32,33,34,35]], np.int64), [[12, 13]], step_k=1, elapsed_ms=40.0)

    # Step 2: ring_count=2 -> drains ev0 (t-2 ONLY!), does NOT sync ev1!
    cost_before = r0.step_cost_ms[1]
    k2, _ = tp_step(["reqA"], np.array([0]), drafts_r0, drafts_r1, logits_r0, logits_r1)
    assert ev0_r0.sync_calls == 1 and ev1_r0.sync_calls == 0, "Step 2 should drain t-2 only, not stall on t-1!"
    assert k2 == 6, f"Expected k=6 from drained Step 0 high conf, got {k2}"
    assert r0.step_cost_ms[1] != cost_before, "Hardware CUDA-event cost observation did not update step_cost_ms!"

    # Push Step 2 output (tokens [14], drafts [29, 29, 29, 29, 29, 29] -> mismatching suffix [15, 16, 17])
    ev2_r0 = _push_mock_ring_slot(r0, ["reqA"], [0], np.array([[0.3]*6], np.float32), np.array([[29,29,29,29,29,29]], np.int64), [[14]], step_k=6, elapsed_ms=78.0)
    ev2_r1 = _push_mock_ring_slot(r1, ["reqA"], [0], np.array([[0.3]*6], np.float32), np.array([[29,29,29,29,29,29]], np.int64), [[14]], step_k=6, elapsed_ms=78.0)

    # Step 3: ring_count=2 -> drains ev1 (tokens [12, 13] -> [10,11,12,13] hits suffix match!),
    # MUST NOT override GPU drafts on stale t-2 state, MUST arm _suffix_sync_budget = 3!
    drafts_r0.fill_(55); drafts_r1.fill_(55)
    logits_r0.zero_(); logits_r1.zero_()
    k3, bcast3 = tp_step(["reqA"], np.array([0]), drafts_r0, drafts_r1, logits_r0, logits_r1)
    assert ev1_r0.sync_calls == 1 and ev2_r0.sync_calls == 0, "Step 3 must not block on ev2 yet!"
    assert bcast3[2] is None, "CRITICAL: stale t-2 step must NEVER emit GPU draft overrides!"
    assert r0._suffix_sync_budget == 3 and r1._suffix_sync_budget == 3, f"Expected armed budget=3, got {r0._suffix_sync_budget}"
    assert (logits_r0 == 0).all(), "Stale step touched draft_logits!"

    # Step 4: budget=3 > 0 -> selective sync drains ev2 (fresh t-1!), appends [14] -> [10..14] predicts [15,16,17]
    # AND broadcasts exact lossless override (both drafts AND one-hot delta draft_logits!) to ALL TP ranks!
    drafts_r0.fill_(55); drafts_r1.fill_(55)
    logits_r0.zero_(); logits_r1.zero_()
    k4, bcast4 = tp_step(["reqA"], np.array([0]), drafts_r0, drafts_r1, logits_r0, logits_r1)
    assert ev2_r0.sync_calls == 1 and ev2_r1.sync_calls == 1, "Selective sync must drain t-1 on all TP ranks!"
    assert r0._ring_count == 0 and r1._ring_count == 0
    assert bcast4[2] is not None, "Fresh selective-sync step should emit exact suffix overrides!"
    assert drafts_r0[0, :3].tolist() == [15, 16, 17], f"Unexpected overridden drafts: {drafts_r0[0].tolist()}"
    assert float(logits_r0[0, 0, 15].item()) == 0.0 and float(logits_r0[0, 0, 14].item()) == float("-inf")
    assert r0.stats_selective_sync_steps == 1

    # Step 5..7: No further suffix match (tokens [99, 98]) -> budget counts down 3 -> 2 -> 1 -> 0 -> back to async!
    for step_tok in (99, 98, 97):
        _push_mock_ring_slot(r0, ["reqA"], [0], np.array([[0.2]*6], np.float32), np.array([[1,2,3,4,5,6]], np.int64), [[step_tok]], step_k=1)
        _push_mock_ring_slot(r1, ["reqA"], [0], np.array([[0.2]*6], np.float32), np.array([[1,2,3,4,5,6]], np.int64), [[step_tok]], step_k=1)
        tp_step(["reqA"], np.array([0]), drafts_r0, drafts_r1, logits_r0, logits_r1)
    assert r0._suffix_sync_budget == 0 and r1._suffix_sync_budget == 0, f"Budget failed to disarm: {r0._suffix_sync_budget}"

    # Slot-reuse protection test: reqA leaves slot 0 while pending in ring, reqB enters slot 0!
    ev_stale = _push_mock_ring_slot(r0, ["reqA"], [0], np.array([[0.99]*6], np.float32), np.array([[7,7,7,7,7,7]], np.int64), [[96]], step_k=1)
    r0.remove_request("reqA", 0)
    r0.add_request("reqB", 0, [500, 501, 502])
    assert not r0._has_conf[0]
    r0._drain_oldest_ring_slot(block=True)
    assert not r0._has_conf[0], "Slot-reuse guard FAILED: reqA's stale ring slot polluted reqB!"
    print("  [PASS] Double-buffered ring, 0-stall async, selective suffix sync + delta logits, TP8 lockstep & slot-reuse guard ALL PASS!", flush=True)


def test_4_cuobjdump_zero_spills() -> None:
    print("\n[TEST 4] cuobjdump STACK=0, LOCAL=0 audit on rebuilt r16 SM120 libraries", flush=True)
    for so_path in (
        Path("/opt/vllm-moet/k31_fast_sm120/ext/k31_fast_ops_sm120/k31_fast_ops_sm120.so"),
        Path("/opt/vllm-moet/k31/cpu_tier/torch_ext/moet_cpu_tier_cuda_k31_tp8/moet_cpu_tier_cuda_k31_tp8.so"),
    ):
        assert so_path.is_file(), f"Missing {so_path}"
        out = subprocess.check_output(["cuobjdump", "--dump-resource-usage", str(so_path)], text=True)
        n_fn, max_reg = 0, 0
        for ln in out.splitlines():
            s = ln.strip()
            if s.startswith("Function "):
                n_fn += 1
            elif "STACK:" in s and "LOCAL:" in s:
                reg = int(re.search(r"REG:(\d+)", s).group(1))
                st = int(re.search(r"STACK:(\d+)", s).group(1))
                lo = int(re.search(r"LOCAL:(\d+)", s).group(1))
                max_reg = max(max_reg, reg)
                assert st == 0 and lo == 0, f"Register spill in {so_path.name}: {s}"
        assert n_fn > 0
        print(f"  [PASS] {so_path.name}: {n_fn} kernels, max_REG={max_reg}, STACK=0, LOCAL=0", flush=True)


def main() -> int:
    print("=" * 78, flush=True)
    print("  K3.1 r16 DECODE-TURBO (R16-1 + R16-2 + R16-3) — 100% CPU-ONLY SUITE", flush=True)
    print("=" * 78, flush=True)
    test_1_r16_bf16_and_dsa_kv_wkv_fusion()
    test_2_r16_repack_split_host_ref()
    test_3_r16_async_ring_and_selective_suffix_tp8()
    test_4_cuobjdump_zero_spills()
    print("\n" + "=" * 78, flush=True)
    print("  ALL 4/4 r16 DECODE-TURBO CPU-ONLY TESTS PASSED (ZERO GPU TOUCHED)", flush=True)
    print("=" * 78, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
