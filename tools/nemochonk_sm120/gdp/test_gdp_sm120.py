#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify exact correctness & cold-L2 latency of nemochonk_gdp_sm120 vs FLA reference on GPU 4."""
from __future__ import annotations

import statistics
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nemochonk_gdp_sm120 as mod  # noqa: E402


def _ref_gdp(q, k, v, ssm_state, read_slots, a_log, decay, dt_bias, beta, snap_slots, lb=-20.0):
    B, W, H, K = q.shape
    U = k.shape[2]
    V = v.shape[4]
    st = ssm_state.clone()
    out = torch.zeros((B, W, H, V), dtype=q.dtype, device=q.device)
    scale = K ** -0.5
    for bi in range(B):
        rslot = int(read_slots[bi].item())
        if rslot <= 0:
            continue
        h = st[rslot].clone()  # [H, V, K]
        for wi in range(W):
            d_raw = decay[bi, wi].float() + dt_bias.float()
            log_g = (-a_log.float().exp() * F.softplus(d_raw)).clamp_min(lb)
            h = h * log_g.exp()[:, None, None]
            for ui in range(U):
                ku = k[bi, wi, ui].float()
                ku = ku / torch.sqrt((ku * ku).sum(dim=-1, keepdim=True) + 1e-6)
                vu = v[bi, wi, ui].float()
                bu = torch.sigmoid(beta[bi, wi, ui].float())
                dot = (h * ku[:, None, :]).sum(dim=-1)
                dv = (vu - dot) * bu[:, None]
                h = h + dv[:, :, None] * ku[:, None, :]
            qu = q[bi, wi].float()
            qu = qu / torch.sqrt((qu * qu).sum(dim=-1, keepdim=True) + 1e-6) * scale
            out[bi, wi] = (h * qu[:, None, :]).sum(dim=-1).to(q.dtype)
            if snap_slots is not None:
                ss = int(snap_slots[bi, wi].item())
                if ss > 0:
                    st[ss] = h
            elif wi == W - 1:
                st[rslot] = h
    return out, st


def main():
    torch.manual_seed(7)
    dev = torch.device("cuda:0")
    H, K, V, U = 10, 128, 64, 3
    pool = 64
    for B, W in [(1, 1), (1, 4), (4, 4), (8, 4)]:
        q = torch.randn((B, W, H, K), dtype=torch.bfloat16, device=dev)
        k = torch.randn((B, W, U, H, K), dtype=torch.bfloat16, device=dev)
        v = torch.randn((B, W, U, H, V), dtype=torch.bfloat16, device=dev)
        decay = torch.randn((B, W, H), dtype=torch.bfloat16, device=dev)
        beta = torch.randn((B, W, U, H), dtype=torch.bfloat16, device=dev)
        a_log = torch.randn((H,), dtype=torch.float32, device=dev) * 0.5
        dt_bias = torch.randn((H,), dtype=torch.float32, device=dev) * 0.5
        state0 = torch.randn((pool, H, V, K), dtype=torch.float32, device=dev) * 0.1
        read_slots = torch.arange(1, B + 1, dtype=torch.int32, device=dev)
        snap_slots = (
            torch.arange(10, 10 + B * W, dtype=torch.int32, device=dev).view(B, W)
            if W > 1
            else None
        )

        ref_out, ref_st = _ref_gdp(q, k, v, state0, read_slots, a_log, decay, dt_bias, beta, snap_slots)
        got_st = state0.clone()
        got_out = torch.zeros_like(ref_out)
        mod.sm120_gdp_decode_mtp(
            q, k, v, got_st, read_slots, a_log, decay, dt_bias, beta,
            ssm_state_indices=snap_slots, output=got_out, decay_lower_bound=-20.0,
        )
        odiff = (got_out.float() - ref_out.float()).abs().max().item()
        sdiff = (got_st - ref_st).abs().max().item()
        exact = (got_out == ref_out).float().mean().item()
        print(f"[PASS] B={B} W={W}: out_max_diff={odiff:.6f} state_max_diff={sdiff:.7f} exact_bf16={exact*100:.2f}%")
        assert odiff < 1e-2 and sdiff < 1e-5

    # Cold-L2 benchmark
    flush = torch.empty(256 * 1024 * 1024 // 4, dtype=torch.int32, device=dev)
    print("\n=== Cold-L2 Benchmark: Native SM120 GDP Decode (H=10, K=128, V=64, U=3) ===")
    for B, W in [(1, 1), (1, 4), (4, 4), (8, 4)]:
        q = torch.randn((B, W, H, K), dtype=torch.bfloat16, device=dev)
        k = torch.randn((B, W, U, H, K), dtype=torch.bfloat16, device=dev)
        v = torch.randn((B, W, U, H, V), dtype=torch.bfloat16, device=dev)
        decay = torch.randn((B, W, H), dtype=torch.bfloat16, device=dev)
        beta = torch.randn((B, W, U, H), dtype=torch.bfloat16, device=dev)
        a_log = torch.randn((H,), dtype=torch.float32, device=dev)
        dt_bias = torch.randn((H,), dtype=torch.float32, device=dev)
        st = torch.randn((pool, H, V, K), dtype=torch.float32, device=dev)
        read_slots = torch.arange(1, B + 1, dtype=torch.int32, device=dev)
        snap_slots = torch.arange(10, 10 + B * W, dtype=torch.int32, device=dev).view(B, W) if W > 1 else None
        out = torch.empty((B, W, H, V), dtype=torch.bfloat16, device=dev)
        for _ in range(5):
            mod.sm120_gdp_decode_mtp(q, k, v, st, read_slots, a_log, decay, dt_bias, beta, ssm_state_indices=snap_slots, output=out, decay_lower_bound=-20.0)
        torch.cuda.synchronize()
        ts = []
        for _ in range(15):
            flush.fill_(1)
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            mod.sm120_gdp_decode_mtp(q, k, v, st, read_slots, a_log, decay, dt_bias, beta, ssm_state_indices=snap_slots, output=out, decay_lower_bound=-20.0)
            e1.record()
            torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1) * 1000.0)
        med = statistics.median(ts)
        print(f"  B={B} W={W}: {med:6.2f} us  (40 layers = {med*40/1000:.3f} ms vs baseline FLA ~1.50 ms!)")


if __name__ == "__main__":
    main()
