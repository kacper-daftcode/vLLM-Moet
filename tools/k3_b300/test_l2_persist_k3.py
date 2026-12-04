#!/usr/bin/env python3
"""GPU test for tools/k3_b300/l2_persist_k3.py (works on sm_120 RTX PRO 6000 and sm_103a B300).

Simulates a 64 MiB Kimi K3 KDA recurrent state pool under a 128 MiB MoE weight stream,
verifying bit-exactness, default-off behavior, and real persisting L2 retention speedup.
"""
from __future__ import annotations

import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import l2_persist_k3 as k3l2  # noqa: E402


def main() -> int:
    torch.cuda.init()
    dev = torch.device("cuda")
    caps = k3l2.query_device_l2(0)
    cc = torch.cuda.get_device_capability(0)
    print(f"device={torch.cuda.get_device_name(0)} cc={cc} L2_caps={caps}")
    assert caps["l2_cache_bytes"] > 0 and caps["max_persisting_l2_bytes"] > 0

    kda_mb = min(64, max(16, (caps["max_persisting_l2_bytes"] >> 20) - 16))
    kda = torch.randn((kda_mb << 20) // 4, dtype=torch.float32, device=dev)
    moe = torch.randn((128 << 20) // 4, dtype=torch.float32, device=dev)
    ref = kda.sum().clone()
    out1 = torch.empty(1, dtype=torch.float32, device=dev)
    out2 = torch.empty(1, dtype=torch.float32, device=dev)

    # Default off check
    assert k3l2.pin_kda_or_kv(kda, limit_mb=0) == 0

    stream = torch.cuda.Stream()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = {"base": [], "persist": []}
    with torch.cuda.stream(stream):
        for r in range(16):
            arms = [("base", False), ("persist", True)]
            if r % 2 == 1:
                arms.reverse()
            for name, en in arms:
                if en:
                    k3l2.pin_kda_or_kv(kda, limit_mb=kda_mb, stream=stream)
                else:
                    k3l2.clear_window(stream=stream, reset_lines=True)
                    k3l2.set_persisting_l2_limit(0, device=0)
                out1.copy_(kda.sum().unsqueeze(0))
                out1.copy_(kda.sum().unsqueeze(0))
                out2.copy_(moe.sum().unsqueeze(0))
                e0.record(stream)
                out1.copy_(kda.sum().unsqueeze(0))
                e1.record(stream)
                e1.synchronize()
                ts[name].append(e0.elapsed_time(e1) * 1000.0)
        assert torch.equal(out1[0], ref), "bit mismatch with persisting L2"
        k3l2.clear_window(stream=stream, reset_lines=True)
        k3l2.set_persisting_l2_limit(0, device=0)

    mb, mp = statistics.median(ts["base"]), statistics.median(ts["persist"])
    delta = (mp / mb - 1.0) * 100.0
    print(f"K3 {kda_mb} MiB KDA state under 128 MiB MoE stream: base={mb:.2f} us, persist={mp:.2f} us ({delta:+.1f}%, {mb / mp:.2f}x)")
    assert mp < mb * 0.65, f"expected >=35% latency reduction, got {delta:+.1f}%"
    print("PASS: l2_persist_k3")
    return 0


if __name__ == "__main__":
    sys.exit(main())
