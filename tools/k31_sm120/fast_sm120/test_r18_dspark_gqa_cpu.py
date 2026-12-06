#!/usr/bin/env python3
"""100% CPU-Only Verification Suite for r18 DSpark GQA Support (`Inferact/Kimi-K3.1-Pro-DSpark`)."""
from __future__ import annotations

import os
import sys
import torch

assert not os.environ.get("CUDA_VISIBLE_DEVICES"), "Must run with CUDA_VISIBLE_DEVICES=''!"
assert not torch.cuda.is_available(), "CUDA must NOT be available!"

for p in ("/usr/local/lib/python3.14/dist-packages", "/opt/vllm-moet/k31_fast_sm120"):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

import k31_adaptive_dspark as ad
import k31_exl3_linear_sm120 as exl3
from vllm.config.compilation import decode_cudagraph_capture_shapes
from vllm.model_executor.models.qwen3_dspark import Qwen3DSparkForCausalLM


def main() -> int:
    print("=== r18 DSpark GQA CPU-Only Verification ===", flush=True)
    # 1. EXL3_SKIP_DRAFT guard
    class _DummyMod(torch.nn.Module):
        def __init__(self, prefix):
            super().__init__()
            self.prefix = prefix

    os.environ["VLLM_MOET_K31_EXL3_SKIP_DRAFT"] = "1"
    exl3.EXL3_ENABLED = True
    exl3.EXL3_SKIP_DRAFT = True
    assert exl3.try_create_exl3_weights(_DummyMod("model.layers.93.mlp.gate_up_proj"), 7168, [3584], torch.bfloat16, {}) is False
    assert exl3.try_create_exl3_weights(_DummyMod("model.context_proj"), 35840, [7168], torch.bfloat16, {}) is False
    print("  [PASS] EXL3_SKIP_DRAFT=1 blocks non-language_model.* draft prefixes cleanly!", flush=True)

    # 2. Qwen3DSparkForCausalLM FusedMarkov bridge
    assert hasattr(Qwen3DSparkForCausalLM, "sample_markov_chain"), "Missing sample_markov_chain on Qwen3DSparkForCausalLM!"
    print("  [PASS] Qwen3DSparkForCausalLM.sample_markov_chain FusedMarkov bridge present!", flush=True)

    # 3. Adaptive max_k=7 inside T <= 8 FULL CUDA Graphs
    os.environ["VLLM_MOET_K31_ADAPTIVE_MAX_K"] = "7"
    cfg = ad.AdaptiveSpecConfig.from_env(num_spec_steps=7)
    assert cfg.max_k == 7, f"Expected max_k=7, got {cfg.max_k}"
    q8 = ad.get_adaptive_decode_query_lens(8, 8, compact_max_tokens=8, max_spec_batch=2)
    assert q8 == {1: 8, 2: 2, 3: 2, 4: 2, 5: 1, 6: 1, 7: 1, 8: 1}, f"Unexpected q8: {q8}"
    s8 = decode_cudagraph_capture_shapes(list(range(1, 9)), q8, max_tokens=8)
    assert len(s8) == 18 and all(b * q <= 8 for b, q in s8), f"Bad shapes: {s8}"
    assert (1, 8) in s8 and (8, 1) in s8
    print(f"  [PASS] Adaptive k=1..7 + C=1..8 -> {len(s8)} FULL CUDA Graphs, 100% B*q <= 8!", flush=True)
    print("ALL 3/3 r18 DSpark GQA CPU TESTS PASSED!", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
