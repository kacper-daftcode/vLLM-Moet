#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for silicon-exact MX-E3M4 quantization in make_mxfp8_attn_checkpoint.py."""
from __future__ import annotations

import importlib.util
import math
import unittest
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


def _load_ckpt_tool():
    spec = importlib.util.spec_from_file_location(
        "make_mxfp8_attn_checkpoint_test",
        str(HERE / "make_mxfp8_attn_checkpoint.py"),
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _silicon_e3m4_value(code: int) -> float:
    """Closed-form Blackwell E3M4 ([S:1][E:3][M:4], bias=3, 0x7F/0xFF=NaN) reference."""
    if (code & 0x7F) == 0x7F:
        return float("nan")
    sign = -1.0 if (code & 0x80) else 1.0
    e = (code >> 4) & 0x7
    m = code & 0xF
    mag = (m * (2.0 ** -6)) if e == 0 else ((16 + m) * (2.0 ** (e - 7)))
    return math.copysign(mag, sign)


class TestE3M4QuantCpu(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _load_ckpt_tool()

    def test_all_256_codes_and_254_finite_roundtrip(self) -> None:
        all_codes = torch.arange(256, dtype=torch.uint8)
        decoded = self.mod.decode_e3m4_u8(all_codes)

        # 0x7F and 0xFF must decode to NaN; all other 254 codes must be finite & exact.
        self.assertTrue(torch.isnan(decoded[0x7F]).item())
        self.assertTrue(torch.isnan(decoded[0xFF]).item())

        finite_mask = torch.ones(256, dtype=torch.bool)
        finite_mask[0x7F] = False
        finite_mask[0xFF] = False
        finite_codes = all_codes[finite_mask]
        self.assertEqual(finite_codes.numel(), 254)

        finite_vals = decoded[finite_mask]
        self.assertTrue(torch.isfinite(finite_vals).all().item())
        self.assertEqual(float(finite_vals.abs().max().item()), 30.0)

        for code in range(256):
            ref = _silicon_e3m4_value(code)
            got = float(decoded[code].item())
            if math.isnan(ref):
                self.assertTrue(math.isnan(got), f"code 0x{code:02X} expected NaN, got {got}")
            else:
                self.assertEqual(got, ref, f"code 0x{code:02X}: got {got}, ref {ref}")
                self.assertEqual(
                    math.copysign(1.0, got),
                    math.copysign(1.0, ref),
                    f"sign mismatch for 0x{code:02X}",
                )

        # Exact roundtrip for all 254 finite codes (including +0.0 -> 0x00 and -0.0 -> 0x80).
        reencoded = self.mod.encode_e3m4_u8(finite_vals)
        self.assertTrue(
            torch.equal(reencoded, finite_codes),
            f"roundtrip mismatches: {(reencoded != finite_codes).sum().item()}",
        )
        self.assertEqual(int(((reencoded == 0x7F) | (reencoded == 0xFF)).sum().item()), 0)

    def test_rne_midpoints_and_subnormal_normal_carry(self) -> None:
        # Build exact sorted positive LUT (0x00..0x7E) and verify every midpoint tie-break.
        lut_codes = torch.arange(127, dtype=torch.uint8)
        lut_vals = self.mod.decode_e3m4_u8(lut_codes)
        midpoints = 0.5 * (lut_vals[:-1] + lut_vals[1:])
        # Even LSB index wins every exact tie: code i if i is even, else i + 1.
        expected_pos = torch.tensor(
            [i if (i & 1) == 0 else (i + 1) for i in range(126)],
            dtype=torch.uint8,
        )
        got_pos = self.mod.encode_e3m4_u8(midpoints)
        self.assertTrue(torch.equal(got_pos, expected_pos))

        got_neg = self.mod.encode_e3m4_u8(-midpoints)
        self.assertTrue(torch.equal(got_neg, expected_pos | 0x80))

        # Explicit check on critical boundaries:
        # 15.5/64 (subnormal->normal carry -> 0x10), 28.5 (-> 0x7C), 29.5 (-> 0x7E), 30.5 (clamp -> 0x7E).
        pts = torch.tensor([15.5 / 64.0, 28.5, 29.5, 30.5, -29.5, -30.5], dtype=torch.float32)
        exp = torch.tensor([0x10, 0x7C, 0x7E, 0x7E, 0xFE, 0xFE], dtype=torch.uint8)
        self.assertTrue(torch.equal(self.mod.encode_e3m4_u8(pts), exp))

    def test_hard_clamp_and_zero_nan_emissions(self) -> None:
        g = torch.Generator().manual_seed(42)
        adversarial = torch.cat(
            [
                torch.tensor(
                    [
                        float("-inf"),
                        -1e38,
                        -31.0,
                        -30.5,
                        -30.0001,
                        -30.0,
                        30.0,
                        30.0001,
                        30.5,
                        31.0,
                        1e38,
                        float("inf"),
                        float("nan"),
                    ],
                    dtype=torch.float32,
                ),
                torch.linspace(-35.0, 35.0, 70001, dtype=torch.float32),
                torch.randn(30000, generator=g, dtype=torch.float32) * 15.0,
            ]
        )
        codes = self.mod.encode_e3m4_u8(adversarial)
        self.assertEqual(codes.dtype, torch.uint8)
        nan_emissions = int(((codes == 0x7F) | (codes == 0xFF)).sum().item())
        self.assertEqual(nan_emissions, 0)

        decoded = self.mod.decode_e3m4_u8(codes)
        self.assertTrue(torch.isfinite(decoded).all().item())
        self.assertLessEqual(float(decoded.abs().max().item()), 30.0)
        # Verify +inf -> 0x7E (+30.0) and -inf -> 0xFE (-30.0)
        self.assertEqual(int(codes[0].item()), 0xFE)
        self.assertEqual(int(codes[11].item()), 0x7E)

    def test_mxfp8_default_e4m3_unchanged_and_e3m4_sqnr_win(self) -> None:
        g = torch.Generator().manual_seed(7)
        w = (torch.randn((64, 512), generator=g, dtype=torch.float32) * 0.04).to(torch.bfloat16)

        q_def, s_def = self.mod.mxfp8_quantize(w)
        q_e4, s_e4 = self.mod.mxfp8_quantize(w, fp8_format="e4m3")
        self.assertEqual(q_def.dtype, torch.float8_e4m3fn)
        self.assertEqual(s_def.dtype, torch.uint8)
        self.assertTrue(torch.equal(q_def.view(torch.uint8), q_e4.view(torch.uint8)))
        self.assertTrue(torch.equal(s_def, s_e4))

        q_e3, s_e3 = self.mod.mxfp8_quantize(w, fp8_format="e3m4")
        self.assertEqual(q_e3.dtype, torch.uint8)
        self.assertEqual(s_e3.dtype, torch.uint8)
        self.assertEqual(int(((q_e3 == 0x7F) | (q_e3 == 0xFF)).sum().item()), 0)
        self.assertLessEqual(int(s_e3.max().item()), 254)

        wf = w.to(torch.float32)
        d_e4 = self.mod.mxfp8_dequantize(q_e4, s_e4, fp8_format="e4m3")
        d_e3 = self.mod.mxfp8_dequantize(q_e3, s_e3, fp8_format="e3m4")
        sig = float((wf * wf).sum().item())
        sqnr_e4 = 10.0 * math.log10(sig / float(((wf - d_e4) ** 2).sum().item()))
        sqnr_e3 = 10.0 * math.log10(sig / float(((wf - d_e3) ** 2).sum().item()))
        # E3M4 provides +1 mantissa bit -> ~+6 dB (~4x lower MSE) over E4M3.
        self.assertGreater(sqnr_e3 - sqnr_e4, 5.0, f"expected >5 dB gain: e3m4={sqnr_e3:.2f}, e4m3={sqnr_e4:.2f}")


if __name__ == "__main__":
    unittest.main()
