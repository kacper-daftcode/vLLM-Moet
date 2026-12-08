#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exhaustive unit & GPU smoke tests for `tools/sm103a_thermo_bf16.py`."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import torch
import torch.nn as nn

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import sm103a_thermo_bf16 as tb  # noqa: E402


def _fp32_oracle_all_65536(zbits: int) -> torch.Tensor:
    """Independent FP32 mathematical RNE oracle over all 65,536 uint16 BF16 bit patterns."""
    u = torch.arange(0, 65536, dtype=torch.int32)
    if zbits == 0:
        return u.to(torch.uint16)

    sgn = u & 0x8000
    mag = u & 0x7FFF
    step = 1 << zbits
    max_finite_aligned = 0x7F80 - step

    lo = mag & ~(step - 1)
    hi = lo + step

    val = (mag << 16).view(torch.float32)
    v_lo = (lo << 16).view(torch.float32)
    # Clamp hi >= 0x7F80 before viewing as fp32 so v_hi stays finite for comparison
    hi_clamped = torch.clamp(hi, max=0x7F7F)
    v_hi = (hi_clamped << 16).view(torch.float32)

    d_lo = val - v_lo
    d_hi = v_hi - val
    lo_is_even = ((lo >> zbits) & 1) == 0

    # Normal choice when hi < 0x7F80; when hi >= 0x7F80 any finite value above max_finite_aligned
    # cannot round up to Inf and stays at max_finite_aligned.
    choose_hi = (d_hi < d_lo) | ((d_hi == d_lo) & (~lo_is_even))
    rounded_mag = torch.where(
        hi >= 0x7F80,
        torch.full_like(lo, max_finite_aligned),
        torch.where(choose_hi, hi, lo),
    )
    rounded_mag = torch.clamp(rounded_mag, max=max_finite_aligned)

    is_inf_nan = mag >= 0x7F80
    out = torch.where(is_inf_nan, u, sgn | rounded_mag)
    return out.to(torch.uint16)


class TestThermoBf16(unittest.TestCase):
    def test_exhaustive_65536_patterns_against_fp32_oracle(self) -> None:
        all_u16 = torch.arange(0, 65536, dtype=torch.int32).to(torch.uint16)
        all_bf16 = all_u16.view(torch.bfloat16)

        for zbits in (0, 1, 2, 3, 4):
            oracle = _fp32_oracle_all_65536(zbits)
            out = tb.round_bf16_mantissa_rne(all_bf16, zbits)
            out_u16 = out.view(torch.uint16)

            self.assertEqual(out.dtype, torch.bfloat16)
            self.assertTrue(
                torch.equal(out_u16, oracle),
                f"65,536-pattern oracle mismatch for zbits={zbits}",
            )

            # In-place matches out-of-place bit-for-bit
            ip = all_bf16.clone()
            ret = tb.round_bf16_mantissa_rne_(ip, zbits)
            self.assertIs(ret, ip)
            self.assertTrue(torch.equal(ip.view(torch.uint16), out_u16))

            # Idempotency: f(f(x)) == f(x) for all 65,536 bit patterns
            out2 = tb.round_bf16_mantissa_rne(out, zbits)
            self.assertTrue(torch.equal(out2.view(torch.uint16), out_u16))

            # Exact preservation of +0.0, -0.0, +Inf, -Inf, and all 254 NaN payloads
            self.assertEqual(int(out_u16[0x0000].item()), 0x0000)
            self.assertEqual(int(out_u16[0x8000].item()), 0x8000)
            self.assertEqual(int(out_u16[0x7F80].item()), 0x7F80)
            self.assertEqual(int(out_u16[0xFF80].item()), 0xFF80)
            self.assertTrue(torch.equal(out_u16[0x7F81:0x8000], all_u16[0x7F81:0x8000]))
            self.assertTrue(torch.equal(out_u16[0xFF81:0x10000], all_u16[0xFF81:0x10000]))

            # Exact sign symmetry over all 32,640 finite positive/negative pairs: q(-x) == -q(x)
            pos_fin = out_u16[:0x7F80].to(torch.int32)
            neg_fin = out_u16[0x8000:0xFF80].to(torch.int32)
            self.assertTrue(torch.equal(neg_fin, pos_fin | 0x8000))

            # Zero finite -> +-Inf overflows (explicitly checking max finite 0x7F7F and 0xFF7F)
            max_expected = 0x7F7F if zbits == 0 else (0x7F80 - (1 << zbits))
            self.assertEqual(int(out_u16[0x7F7F].item()), max_expected)
            self.assertEqual(int(out_u16[0xFF7F].item()), 0x8000 | max_expected)
            finite_mask = (all_u16.to(torch.int32) & 0x7FFF) < 0x7F80
            out_finite_mags = out_u16[finite_mask].to(torch.int32) & 0x7FFF
            self.assertTrue(bool((out_finite_mags < 0x7F80).all().item()))

            # Non-zero subnormals survive (not FTZ-flushed) for zbits=1..4
            if zbits > 0:
                step = 1 << zbits
                # Exact subnormal grid point `step` maps to itself
                self.assertEqual(int(out_u16[step].item()), step)
                self.assertEqual(int(out_u16[0x8000 | step].item()), 0x8000 | step)
                # All finite outputs have `zbits` trailing zero bits
                self.assertEqual(int((out_finite_mags & (step - 1)).sum().item()), 0)

    def test_fail_closed_invalid_zbits_and_non_bf16_untouched(self) -> None:
        bf = torch.randn(8, 8, dtype=torch.bfloat16)
        for bad in (-1, 5, 7, True, False, 1.5, "3"):
            with self.assertRaises(ValueError):
                tb.round_bf16_mantissa_rne(bf, bad)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                tb.round_bf16_mantissa_rne_(bf, bad)  # type: ignore[arg-type]

        for dtype in (torch.float32, torch.float16, torch.int32):
            t = torch.arange(16, dtype=dtype).reshape(4, 4)
            snap = t.clone()
            out = tb.round_bf16_mantissa_rne(t, 4)
            self.assertIs(out, t)
            tb.round_bf16_mantissa_rne_(t, 4)
            self.assertTrue(torch.equal(t, snap))

        # Non-contiguous BF16 view works identically to contiguous
        mat = torch.randn(32, 64, dtype=torch.bfloat16)
        trans = mat.t()
        self.assertFalse(trans.is_contiguous())
        ref = tb.round_bf16_mantissa_rne(trans.contiguous(), 3)
        out = tb.round_bf16_mantissa_rne(trans, 3)
        self.assertTrue(torch.equal(out.view(torch.uint16), ref.view(torch.uint16)))
        tb.round_bf16_mantissa_rne_(trans, 3)
        self.assertTrue(torch.equal(trans.contiguous().view(torch.uint16), ref.view(torch.uint16)))

    def test_apply_thermo_bf16_to_model_skip_patterns_and_env(self) -> None:
        class TinyBlock(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embed_tokens = nn.Linear(16, 16, bias=False, dtype=torch.bfloat16)
                self.q_proj = nn.Linear(16, 16, bias=False, dtype=torch.bfloat16)
                self.down_proj = nn.Linear(16, 16, bias=False, dtype=torch.bfloat16)
                self.router = nn.Linear(16, 4, bias=False, dtype=torch.bfloat16)
                self.gate_proj = nn.Linear(16, 16, bias=False, dtype=torch.bfloat16)
                self.norm_proj = nn.Linear(16, 16, bias=False, dtype=torch.bfloat16)
                self.fp32_proj = nn.Linear(16, 16, bias=False, dtype=torch.float32)
                self.lm_head = nn.Linear(16, 32, bias=False, dtype=torch.bfloat16)

        torch.manual_seed(42)
        m0 = TinyBlock()
        snap0 = {k: v.detach().clone() for k, v in m0.named_parameters()}

        # Default env (unset) -> zbits=0 -> 100% no-op
        rep0 = tb.apply_thermo_bf16_to_model(m0, env={})
        self.assertFalse(rep0["enabled"])
        self.assertEqual(rep0["zbits"], 0)
        self.assertEqual(rep0["layers_rounded"], 0)
        for k, v in m0.named_parameters():
            self.assertTrue(torch.equal(v.detach(), snap0[k]))

        # Opt-in via env VLLM_MOET_THERMO_BF16_ZBITS=3 (BF13)
        rep3 = tb.apply_thermo_bf16_to_model(m0, env={tb.ENV_THERMO_BF16_ZBITS: "3"})
        self.assertTrue(rep3["enabled"])
        self.assertEqual(rep3["zbits"], 3)
        self.assertEqual(set(rep3["rounded_names"]), {"q_proj", "down_proj"})

        # Skipped layers & non-BF16 layer are bit-for-bit untouched
        for untouched in ("embed_tokens", "router", "gate_proj", "norm_proj", "fp32_proj", "lm_head"):
            p_now = getattr(m0, untouched).weight.detach()
            p_ref = snap0[f"{untouched}.weight"]
            if p_now.dtype == torch.bfloat16:
                self.assertTrue(torch.equal(p_now.view(torch.uint16), p_ref.view(torch.uint16)), untouched)
            else:
                self.assertTrue(torch.equal(p_now, p_ref), untouched)

        # Rounded layers match exact round_bf16_mantissa_rne(orig, 3) with 3 zero LSBs
        for rounded in ("q_proj", "down_proj"):
            p_now = getattr(m0, rounded).weight.detach()
            want = tb.round_bf16_mantissa_rne(snap0[f"{rounded}.weight"], 3)
            self.assertTrue(torch.equal(p_now.view(torch.uint16), want.view(torch.uint16)), rounded)
            self.assertEqual(int((p_now.view(torch.uint16).to(torch.int32) & 0x7).sum().item()), 0)

        # Invalid env value fails closed
        with self.assertRaises(ValueError):
            tb.resolve_thermo_bf16_zbits(env={tb.ENV_THERMO_BF16_ZBITS: "9"})

    def test_cuda_gpu_equivalence_and_gemm_smoke(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU not available")
        dev = torch.device("cuda:0")
        all_u16_cpu = torch.arange(0, 65536, dtype=torch.int32).to(torch.uint16)
        all_bf16_cpu = all_u16_cpu.view(torch.bfloat16)
        all_bf16_gpu = all_bf16_cpu.to(dev)

        for zbits in (0, 1, 2, 3, 4):
            cpu_u16 = tb.round_bf16_mantissa_rne(all_bf16_cpu, zbits).view(torch.uint16)
            gpu_u16 = tb.round_bf16_mantissa_rne(all_bf16_gpu, zbits).view(torch.uint16).cpu()
            self.assertTrue(
                torch.equal(cpu_u16, gpu_u16),
                f"GPU vs CPU mismatch on 65,536 patterns for zbits={zbits}",
            )
            ip_gpu = all_bf16_gpu.clone()
            tb.round_bf16_mantissa_rne_(ip_gpu, zbits)
            self.assertTrue(torch.equal(ip_gpu.view(torch.uint16).cpu(), cpu_u16))

        # Smoke stock torch.mm with W-ONLY BF13 & BF12 -> zero NaNs, tiny relative diff vs BF16
        g = torch.Generator(device=dev).manual_seed(7)
        a = (torch.randn((256, 1024), device=dev, generator=g) * 0.5).to(torch.bfloat16)
        w = (torch.randn((1024, 512), device=dev, generator=g) * 0.02).to(torch.bfloat16)
        ref = torch.mm(a, w).float()
        for zbits, tol in ((3, 0.05), (4, 0.10)):
            w_q = tb.round_bf16_mantissa_rne(w, zbits)
            out = torch.mm(a, w_q).float()
            self.assertFalse(torch.isnan(out).any().item())
            self.assertFalse(torch.isinf(out).any().item())
            rel_err = (out - ref).abs().mean().item() / (ref.abs().mean().item() + 1e-8)
            self.assertLess(rel_err, tol, f"Unexpectedly high GEMM rel_err={rel_err} for zbits={zbits}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
