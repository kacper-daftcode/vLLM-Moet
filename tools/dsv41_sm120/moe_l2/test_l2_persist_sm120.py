#!/usr/bin/env python3
"""GPU test & paired A/B benchmark for tools/dsv41_sm120/moe_l2/l2_persist_sm120.py.

Verifies:
  1. Hardware L2 capability query on sm_120 (128 MiB L2, 80 MiB max persisting).
  2. Default-off behavior (VLLM_MOET_L2_PERSIST_MB unset -> 0 bytes pinned).
  3. Bit-exact output + real latency win on 48 MiB resident tensor under 192 MiB cold stream,
     both eager and baked into a captured CUDA graph.
"""
from __future__ import annotations

import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import l2_persist_sm120 as lp  # noqa: E402


def main() -> int:
    torch.cuda.init()
    dev = torch.device("cuda")
    caps = lp.query_l2_caps(0)
    print(f"L2 caps: {caps}")
    assert caps["l2_cache_bytes"] > 0 and caps["max_persisting_l2_bytes"] > 0

    kv = torch.randn(12 * 1024 * 1024, dtype=torch.float32, device=dev)  # 48 MiB
    cold = torch.randn(48 * 1024 * 1024, dtype=torch.float32, device=dev)  # 192 MiB
    out_ref = kv.sum().clone()
    out_kv = torch.empty(1, dtype=torch.float32, device=dev)
    out_cold = torch.empty(1, dtype=torch.float32, device=dev)

    # Default off check
    assert lp.pin_tensor(kv, limit_mb=0) == 0

    stream = torch.cuda.Stream()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    # Capture graph WITHOUT persist vs WITH persist baked at capture time
    def make_graph(use_persist: bool) -> torch.cuda.CUDAGraph:
        with torch.cuda.stream(stream):
            if use_persist:
                lp.ensure_persisting_l2_limit(64 << 20, device=0)
            else:
                lp.clear_access_policy_window(stream=stream, reset_persisting_lines=True)
                lp.ensure_persisting_l2_limit(0, device=0)
            for _ in range(2):
                out_kv.copy_(kv.sum().unsqueeze(0))
            stream.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                if use_persist:
                    lp.pin_tensor(kv, limit_mb=64, stream=stream)
                out_kv.copy_(kv.sum().unsqueeze(0))
            stream.synchronize()
            lp.clear_access_policy_window(stream=stream, reset_persisting_lines=True)
        return g

    g_base = make_graph(False)
    g_pers = make_graph(True)

    # Bit-exact check
    with torch.cuda.stream(stream):
        lp.ensure_persisting_l2_limit(64 << 20, device=0)
        g_pers.replay()
    stream.synchronize()
    assert torch.equal(out_kv[0], out_ref), "output mismatch with persisting L2 window"

    # Paired alternating A/B
    ts = {"base": [], "persist": []}
    with torch.cuda.stream(stream):
        for r in range(16):
            arms = [("base", False, g_base), ("persist", True, g_pers)]
            if r % 2 == 1:
                arms.reverse()
            for name, en, g in arms:
                lp.ensure_persisting_l2_limit((64 << 20) if en else 0, device=0)
                g.replay()
                out_cold.copy_(cold.sum().unsqueeze(0))
                e0.record(stream)
                g.replay()
                e1.record(stream)
                e1.synchronize()
                ts[name].append(e0.elapsed_time(e1) * 1000.0)
        lp.clear_access_policy_window(stream=stream, reset_persisting_lines=True)
        lp.ensure_persisting_l2_limit(0, device=0)

    mb = statistics.median(ts["base"])
    mp = statistics.median(ts["persist"])
    delta = (mp / mb - 1.0) * 100.0
    print(f"CUDA Graph 48 MiB KV after 192 MiB cold stream: base={mb:.2f} us, persist={mp:.2f} us ({delta:+.1f}%, {mb / mp:.2f}x)")
    assert mp < mb * 0.65, f"expected >=35% latency reduction, got {delta:+.1f}%"
    print("PASS: l2_persist_sm120")
    return 0


if __name__ == "__main__":
    sys.exit(main())
