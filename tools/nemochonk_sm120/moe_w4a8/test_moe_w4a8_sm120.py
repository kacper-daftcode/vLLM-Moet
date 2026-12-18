#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Bit-exactness & cold-L2 benchmark test for nemochonk_moe_w4a8_sm120 on RTX PRO 6000 (sm_120)."""
from __future__ import annotations

import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nemochonk_moe_w4a8_sm120 as mod  # noqa: E402

_FP4_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def _dequant_mxfp4(w_u8: torch.Tensor, sf_u8: torch.Tensor) -> torch.Tensor:
    lut = _FP4_LUT.to(w_u8.device)
    lo = lut[(w_u8 & 0xF).long()]
    hi = lut[((w_u8 >> 4) & 0xF).long()]
    unpacked = torch.stack([lo, hi], dim=-1).reshape(*w_u8.shape[:-1], -1)
    scales = (sf_u8.to(torch.int32) << 23).view(torch.float32)
    return (unpacked.view(*unpacked.shape[:-1], -1, 32) * scales.unsqueeze(-1)).reshape_as(unpacked)


def _quant_mxfp8_ref(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    orig = x.shape
    y = x.float().reshape(-1, 32)
    amax = y.abs().amax(dim=-1)
    bits = (amax / 448.0).view(torch.int32)
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    round_up = (mant != 0) & ((exp != 0) | (mant > 0x400000))
    e8m0 = (exp + round_up.to(torch.int32)).clamp(max=254)
    inv = torch.where(e8m0 == 0, torch.zeros_like(amax), ((254 - e8m0) << 23).view(torch.float32))
    q = (y * inv.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    scale_f32 = torch.where(e8m0 == 0, torch.zeros_like(amax), (e8m0 << 23).view(torch.float32))
    deq = (q.float() * scale_f32.unsqueeze(-1)).reshape(orig)
    return deq, e8m0.to(torch.uint8).reshape(*orig[:-1], orig[-1] // 32)


def _ref_moe_w4a8(
    x: torch.Tensor,
    w1_u8: torch.Tensor,
    w1_sf: torch.Tensor,
    w2_u8: torch.Tensor,
    w2_sf: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    clamp_scale: float = 16.0,
) -> torch.Tensor:
    M, H = x.shape
    topk = topk_ids.shape[1]
    x_deq, _ = _quant_mxfp8_ref(x)
    out = torch.zeros((M, H), dtype=torch.bfloat16, device=x.device)
    for t in range(M):
        acc = torch.zeros(H, dtype=torch.float32, device=x.device)
        for s in range(topk):
            e = int(topk_ids[t, s].item())
            if e < 0:
                continue
            w1_f = _dequant_mxfp4(w1_u8[e], w1_sf[e])
            z = x_deq[t] @ w1_f.T
            clamped = (clamp_scale * torch.tanh(z / clamp_scale)).to(torch.bfloat16)
            act = torch.relu(clamped).square()
            act_deq, _ = _quant_mxfp8_ref(act)
            w2_f = _dequant_mxfp4(w2_u8[e], w2_sf[e])
            r = (act_deq @ w2_f.T) * float(topk_weights[t, s].item())
            acc = acc + r.to(torch.bfloat16).float()
        out[t] = acc.to(torch.bfloat16)
    return out


def main() -> None:
    torch.manual_seed(42)
    dev = torch.device("cuda:0")
    ext = mod._ext()
    info = ext.kernel_info()
    print(
        f"kernel_info: dec_smem={info[0]}B res={info[1]} regs={info[2]} | "
        f"pf1_smem={info[3]}B res={info[4]} regs={info[5]} | pf2_res={info[6]} regs={info[7]}"
    )

    # 1. Exact correctness check (both decode & prefill paths, including padding ids=-1 and duplicate experts)
    E, H, N, topk = 64, 1536, 1792, 10
    w1_u8 = torch.randint(0, 256, (E, N, H // 2), dtype=torch.uint8, device=dev)
    w1_sf = torch.randint(120, 128, (E, N, H // 32), dtype=torch.uint8, device=dev)
    w2_u8 = torch.randint(0, 256, (E, H, N // 2), dtype=torch.uint8, device=dev)
    w2_sf = torch.randint(120, 128, (E, H, N // 32), dtype=torch.uint8, device=dev)
    w1_p, w1_sf_p = mod.prepare_weights_sm120(w1_u8, w1_sf, vmm_compress=False)
    w2_p, w2_sf_p = mod.prepare_weights_sm120(w2_u8, w2_sf, vmm_compress=False)

    for M, dec_max_m, label in [
        (1, 64, "decode M=1"),
        (4, 64, "decode M=4 (MTP k=3)"),
        (16, 64, "decode M=16 (C=4 MTP)"),
        (32, 64, "decode M=32 (C=8 MTP)"),
        (4, 0, "prefill M=4"),
        (72, 64, "prefill M=72"),
    ]:
        x = (torch.randn((M, H), device=dev, dtype=torch.float32) * 0.5).to(torch.bfloat16)
        ids = torch.randint(0, E, (M, topk), dtype=torch.int32, device=dev)
        if M >= 4:
            ids[-1, :] = -1  # test padding row!
        wts = torch.rand((M, topk), dtype=torch.float32, device=dev) * 0.5
        out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
        mod.run_moe_w4a8_sm120(
            x, w1_p, w1_sf_p, w2_p, w2_sf_p, ids, wts, out,
            H=H, N=N, num_experts=E, decode_max_m=dec_max_m,
        )
        # Determinism check (2nd run must be bit-exact)
        out2 = torch.empty_like(out)
        mod.run_moe_w4a8_sm120(
            x, w1_p, w1_sf_p, w2_p, w2_sf_p, ids, wts, out2,
            H=H, N=N, num_experts=E, decode_max_m=dec_max_m,
        )
        assert torch.equal(out, out2), f"NON-DETERMINISTIC on {label}!"

        ref = _ref_moe_w4a8(x, w1_u8, w1_sf, w2_u8, w2_sf, ids, wts)
        diff = (out.float() - ref.float()).abs()
        rel = diff / (ref.float().abs() + 1e-4)
        exact_frac = (out == ref).float().mean().item()
        max_rel = (diff / (ref.float().abs() + 1.0)).max().item()
        print(
            f"[PASS] {label:24s}: max_abs={diff.max().item():7.3f} ref_max={ref.float().abs().max().item():7.1f} "
            f"p99_rel={rel.quantile(0.99).item():.5f} exact_bf16={exact_frac*100:.2f}%"
        )
        assert rel.quantile(0.99).item() < 0.015, f"Accuracy mismatch on {label}!"

    # Cross-check: decode path vs prefill path MUST be 100% bit-exact identical!
    for M_eq in [1, 4, 16, 32]:
        x = (torch.randn((M_eq, H), device=dev, dtype=torch.float32) * 0.5).to(torch.bfloat16)
        ids = torch.randint(0, E, (M_eq, topk), dtype=torch.int32, device=dev)
        if M_eq >= 4:
            ids[-1, :] = -1
        wts = torch.rand((M_eq, topk), dtype=torch.float32, device=dev) * 0.5
        out_d = torch.empty((M_eq, H), dtype=torch.bfloat16, device=dev)
        out_p = torch.empty((M_eq, H), dtype=torch.bfloat16, device=dev)
        mod.run_moe_w4a8_sm120(x, w1_p, w1_sf_p, w2_p, w2_sf_p, ids, wts, out_d, H=H, N=N, num_experts=E, decode_max_m=64)
        mod.run_moe_w4a8_sm120(x, w1_p, w1_sf_p, w2_p, w2_sf_p, ids, wts, out_p, H=H, N=N, num_experts=E, decode_max_m=0)
        assert torch.equal(out_d, out_p), f"decode != prefill on M={M_eq}: max_diff={(out_d.float()-out_p.float()).abs().max()}"
    print("[PASS] decode == prefill 100% BIT-EXACT (torch.equal) on M=1, 4, 16, 32!")

    # 2. Full NemoChonk-Flash TP4 shape benchmark (E=512, topk=10, H=1536, N=1792) with cold L2 + VMM compress!
    E_full = 512
    print("\n=== Full NemoChonk-Flash TP4 Shape (E=512, topk=10, H=1536, N=1792) ===")
    w1_u8 = torch.randint(0, 256, (E_full, N, H // 2), dtype=torch.uint8, device=dev)
    w1_sf = torch.randint(120, 126, (E_full, N, H // 32), dtype=torch.uint8, device=dev)
    w2_u8 = torch.randint(0, 256, (E_full, H, N // 2), dtype=torch.uint8, device=dev)
    w2_sf = torch.randint(120, 126, (E_full, H, N // 32), dtype=torch.uint8, device=dev)
    w1_p, w1_sf_p = mod.prepare_weights_sm120(w1_u8, w1_sf, vmm_compress=True)
    w2_p, w2_sf_p = mod.prepare_weights_sm120(w2_u8, w2_sf, vmm_compress=True)
    del w1_u8, w1_sf, w2_u8, w2_sf
    torch.cuda.empty_cache()

    flush_buf = torch.empty(256 * 1024 * 1024 // 4, dtype=torch.int32, device=dev)
    for M in [1, 4, 8, 16, 32, 64, 512, 4096]:
        x = torch.randn((M, H), device=dev, dtype=torch.bfloat16)
        ids = torch.randint(0, E_full, (M, topk), dtype=torch.int32, device=dev)
        wts = torch.full((M, topk), 0.316, dtype=torch.float32, device=dev)
        out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
        # Warmup
        for _ in range(3):
            mod.run_moe_w4a8_sm120(x, w1_p, w1_sf_p, w2_p, w2_sf_p, ids, wts, out)
        torch.cuda.synchronize()
        times = []
        n_reps = 15 if M <= 64 else 8
        for _ in range(n_reps):
            flush_buf.fill_(1)
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ev0.record()
            mod.run_moe_w4a8_sm120(x, w1_p, w1_sf_p, w2_p, w2_sf_p, ids, wts, out)
            ev1.record()
            torch.cuda.synchronize()
            times.append(ev0.elapsed_time(ev1) * 1000.0)
        uniq = int(ids.unique().numel())
        wt_bytes = uniq * 2 * H * N * (0.5 + 1.0 / 32.0)
        med_us = statistics.median(times)
        bw = wt_bytes / (med_us * 1e-6) / 1e9
        tflops = (2.0 * 2.0 * M * topk * H * N) / (med_us * 1e-6) / 1e12
        print(
            f"  M={M:4d} (uniq={uniq:3d}): {med_us:7.1f} us  |  eff_wt_BW={bw:6.1f} GB/s  |  {tflops:5.1f} TFLOPS"
        )


if __name__ == "__main__":
    main()
