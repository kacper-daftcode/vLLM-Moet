#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit and live CUDA tests for `tools/sm103a_port_aware_gemm.py`."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import unittest

import torch
import torch.nn.functional as F

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import sm103a_port_aware_gemm as pag  # noqa: E402


class TestPortAwareGemmPolicy(unittest.TestCase):
    def test_default_off_inert_and_env_parsing(self) -> None:
        self.assertFalse(pag.resolve_port_aware_gemm_enabled(env={}))
        self.assertFalse(pag.resolve_port_aware_gemm_enabled(env={pag.ENV_PORT_AWARE_GEMM: "0"}))
        self.assertTrue(pag.resolve_port_aware_gemm_enabled(env={pag.ENV_PORT_AWARE_GEMM: "1"}))
        with self.assertRaises(ValueError):
            pag.resolve_port_aware_gemm_enabled(env={pag.ENV_PORT_AWARE_GEMM: "maybe"})

        dec = pag.resolve_port_orientation("nvfp4", 4096, 8192, 28672, "relu2_90z", "dense", "sm_103a", env={})
        self.assertFalse(dec.enabled)
        self.assertFalse(dec.use_swap)
        self.assertEqual(dec.orientation, "standard")
        self.assertEqual(dec.reason, "disabled_default_off")

    def test_b300_bf16_forward_bit_transition_entropy_law(self) -> None:
        # Mantissa-rounded weights (w_bf12, w_bf13) swap when fused or large-K.
        for wp, lo, hi in (("w_bf12", 3.4, 5.0), ("w_bf13", 3.0, 4.0)):
            d = pag.choose_port_orientation("bf16", 4096, 8192, 28672, "dense", wp, "sm_103a", False, "fwd")
            self.assertTrue(d.use_swap, wp)
            self.assertEqual(d.orientation, "swap")
            self.assertGreaterEqual(d.expected_gemm_gain_pct, lo)
            self.assertLessEqual(d.expected_gemm_gain_pct, hi)
            self.assertGreater(d.expected_net_gain_pct, 0.5)

        # Exponent-toggle anomaly: unstructured 35-50% zero BF16 swaps X off Port B.
        for xp in ("swiglu_pruned", "bernoulli_50z"):
            d = pag.choose_port_orientation("bf16", 4096, 8192, 28672, xp, "dense", "sm_103a", False, "fwd")
            self.assertTrue(d.use_swap, xp)
            self.assertGreaterEqual(d.expected_gemm_gain_pct, 4.2)

        # Structured 2:4 / even-odd / ReLU^2 90%Z stay standard (X on Port B).
        for xp, min_gain in (("relu2_90z", 10.0), ("structured_2_4", 5.4), ("structured_even_odd", 5.3)):
            d = pag.choose_port_orientation("bf16", 8192, 8192, 8192, xp, "dense", "sm_103a", True, "fwd")
            self.assertFalse(d.use_swap, xp)
            self.assertEqual(d.orientation, "standard")
            self.assertGreaterEqual(d.expected_gemm_gain_pct, min_gain)

        # Dense control stays standard.
        d_dense = pag.choose_port_orientation("bf16", 8192, 8192, 8192, "dense", "dense", "sm_103a", True, "fwd")
        self.assertFalse(d_dense.use_swap)
        self.assertEqual(d_dense.orientation, "standard")

    def test_b300_bf16_backward_dw_and_dx(self) -> None:
        # dW_Down: sparse X x dense dY -> NT swap produces dW^T with zero transpose overhead.
        d_dw = pag.choose_port_orientation("bf16", 8192, 8192, 8192, "relu2_90z", "dense", "sm_103a", False, "bwd_dw")
        self.assertTrue(d_dw.use_swap)
        self.assertFalse(d_dw.transpose_needed)
        self.assertEqual(d_dw.estimated_transpose_cost_pct, 0.0)
        self.assertGreaterEqual(d_dw.expected_net_gain_pct, 8.2)

        # dW_Up: dense X x sparse dY -> keep standard NT.
        d_dw_up = pag.choose_port_orientation(
            "bf16", 8192, 8192, 8192, "dense", "dense", "sm_103a", False, "bwd_dw", dy_profile="relu2_90z"
        )
        self.assertFalse(d_dw_up.use_swap)

        # dX: w_bf12 -> TT swap (+3.0% when fused); sparse dY -> standard NN (+10.2%).
        d_dx_w = pag.choose_port_orientation("bf16", 8192, 8192, 8192, "dense", "w_bf12", "sm_103a", True, "bwd_dx")
        self.assertTrue(d_dx_w.use_swap)
        self.assertAlmostEqual(d_dx_w.expected_gemm_gain_pct, 3.0)

        d_dx_sp = pag.choose_port_orientation(
            "bf16", 8192, 8192, 8192, "dense", "w_bf12", "sm_103a", True, "bwd_dx", dy_profile="relu2_90z"
        )
        self.assertFalse(d_dx_sp.use_swap)
        self.assertGreaterEqual(d_dx_sp.expected_gemm_gain_pct, 10.0)

    def test_b300_fp8_standard_and_double_cold_warning(self) -> None:
        d_sq = pag.choose_port_orientation("fp8", 8192, 8192, 8192, "relu2_90z", "dense", "sm_103a", False, "fwd")
        self.assertFalse(d_sq.use_swap)
        self.assertGreaterEqual(d_sq.expected_gemm_gain_pct, 16.9)
        self.assertEqual(d_sq.warning, "")

        # Tall-K down-projection (4096 x 8192 x 28672) warns on cuBLASLt double-cold heuristic.
        d_down = pag.choose_port_orientation("fp8", 4096, 8192, 28672, "relu2_90z", "dense", "sm_103a", False, "fwd")
        self.assertFalse(d_down.use_swap)
        self.assertEqual(d_down.hot_port_operand, "double_cold")
        self.assertIn("tcgen05", d_down.warning)

    def test_b300_nvfp4_shape_polarity_flip_and_transpose_guard(self) -> None:
        # M <= N with large K (4096 x 8192 x 28672): swap wins even with standalone transpose!
        d_down = pag.choose_port_orientation("nvfp4", 4096, 8192, 28672, "relu2_90z", "dense", "sm_103a", False, "fwd")
        self.assertTrue(d_down.use_swap)
        self.assertGreaterEqual(d_down.expected_gemm_gain_pct, 15.0)
        self.assertGreater(d_down.expected_net_gain_pct, 5.0)

        # M <= N with shorter K (8192^3 or 4096 x 28672 x 8192): standalone transpose guard rejects swap,
        # while transpose_fused=True unlocks +12.8% / +15.1%!
        for m, n, k in ((8192, 8192, 8192), (4096, 28672, 8192)):
            d_unfused = pag.choose_port_orientation("nvfp4", m, n, k, "relu2_90z", "dense", "sm_103a", False, "fwd")
            self.assertFalse(d_unfused.use_swap, (m, n, k))
            self.assertEqual(d_unfused.reason, "transpose_overhead_exceeds_gemm_gain")
            self.assertLess(d_unfused.expected_net_gain_pct, 0.0)

            d_fused = pag.choose_port_orientation("nvfp4", m, n, k, "relu2_90z", "dense", "sm_103a", True, "fwd")
            self.assertTrue(d_fused.use_swap, (m, n, k))
            self.assertGreaterEqual(d_fused.expected_net_gain_pct, 12.0)

        # M > N polarity flip (8192 x 4096 x 12288): standard wins (+12.9%).
        d_flip = pag.choose_port_orientation("nvfp4", 8192, 4096, 12288, "relu2_90z", "dense", "sm_103a", True, "fwd")
        self.assertFalse(d_flip.use_swap)
        self.assertEqual(d_flip.orientation, "standard")
        self.assertGreaterEqual(d_flip.expected_gemm_gain_pct, 12.5)

        # Small unthrottled NVFP4 MoE stays standard.
        d_small = pag.choose_port_orientation("nvfp4", 1024, 2048, 7168, "relu2_90z", "dense", "sm_103a", True, "fwd")
        self.assertFalse(d_small.use_swap)
        self.assertEqual(d_small.reason, "sm103a_nvfp4_unthrottled_small_shape")

    def test_sm120_all_formats_standard(self) -> None:
        for dt, min_gain in (("fp8", 10.5), ("nvfp4", 5.5), ("bf16", 1.0)):
            d = pag.choose_port_orientation(dt, 8192, 8192, 8192, "relu2_90z", "dense", "sm_120a", True, "fwd")
            self.assertFalse(d.use_swap, dt)
            self.assertEqual(d.orientation, "standard")
            self.assertGreaterEqual(d.expected_gemm_gain_pct, min_gain)

    def test_cpu_wrapper_exact_and_default_off(self) -> None:
        g = torch.Generator().manual_seed(99)
        x = torch.randn((2, 16, 64), generator=g, dtype=torch.bfloat16)
        w = torch.randn((48, 64), generator=g, dtype=torch.bfloat16)
        b = torch.randn((48,), generator=g, dtype=torch.bfloat16)

        ref = F.linear(x, w, b)
        # Default OFF returns exact F.linear output.
        out_off = pag.port_aware_linear(x, w, b, w_profile="w_bf12", arch="sm_103a", transpose_fused=True, env={})
        self.assertTrue(torch.equal(out_off.view(torch.uint16), ref.view(torch.uint16)))

        # Enabled swap matches reference and return_transposed matches transpose of output.
        out_on = pag.port_aware_linear(
            x, w, b, w_profile="w_bf12", arch="sm_103a", transpose_fused=True, enabled=True
        )
        out_t = pag.port_aware_linear(
            x, w, b, w_profile="w_bf12", arch="sm_103a", transpose_fused=True, return_transposed=True, enabled=True
        )
        self.assertEqual(tuple(out_on.shape), (2, 16, 48))
        self.assertEqual(tuple(out_t.shape), (48, 32))
        self.assertTrue(torch.allclose(out_on.float(), ref.float(), atol=1e-2, rtol=1e-2))
        self.assertTrue(torch.equal(out_on.reshape(32, 48).t().contiguous().view(torch.uint16), out_t.view(torch.uint16)))

        # Backward dW helper
        dy = torch.randn((32, 48), generator=g, dtype=torch.bfloat16)
        x2 = x.reshape(32, 64)
        dw_ref = torch.matmul(dy.t(), x2)
        dw_t, dec = pag.port_aware_bwd_dw(
            dy, x2, x_profile="relu2_90z", arch="sm_103a", return_transposed=True, enabled=True
        )
        self.assertTrue(dec.use_swap)
        self.assertEqual(tuple(dw_t.shape), (64, 48))
        self.assertTrue(torch.allclose(dw_t.t().float(), dw_ref.float(), atol=1e-2, rtol=1e-2))

    def test_cuda_live_parity(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU not available")
        dev = torch.device("cuda:0")
        torch.backends.cuda.matmul.allow_tf32 = False
        g = torch.Generator(device=dev).manual_seed(1234)
        for m, n, k in ((256, 512, 512), (512, 512, 1024)):
            x = (torch.randn((m, k), device=dev, generator=g, dtype=torch.float32) * 0.5).to(torch.bfloat16)
            w = (torch.randn((n, k), device=dev, generator=g, dtype=torch.float32) * 0.02).to(torch.bfloat16)
            b = (torch.randn((n,), device=dev, generator=g, dtype=torch.float32) * 0.05).to(torch.bfloat16)
            ref = F.linear(x, w, b)
            out_swp = pag.port_aware_linear(
                x, w, b, w_profile="w_bf12", arch="sm_103a", transpose_fused=True, enabled=True
            )
            torch.cuda.synchronize(dev)
            self.assertTrue(torch.allclose(out_swp.float(), ref.float(), atol=2e-2, rtol=1e-2))
            if m == n:
                # Square matrix without bias: cuBLASLt TN(A=X, B=W) vs TN(A=W, B=X)
                ref_nb = F.linear(x, w)
                swp_nb = pag.port_aware_linear(
                    x, w, w_profile="w_bf12", arch="sm_103a", transpose_fused=True, enabled=True
                )
                torch.cuda.synchronize(dev)
                self.assertEqual(
                    int((ref_nb.view(torch.uint16) != swp_nb.view(torch.uint16)).sum().item()),
                    0,
                    f"Expected 0 bit diffs on square {m}x{n}x{k} BF16 swap",
                )

        # Live backward dW parity
        dy = (torch.randn((512, 512), device=dev, generator=g, dtype=torch.float32) * 0.1).to(torch.bfloat16)
        x_sp = torch.relu(torch.randn((512, 512), device=dev, generator=g, dtype=torch.float32)).square().to(torch.bfloat16)
        dw_ref = torch.matmul(dy.t(), x_sp)
        dw_t, dec = pag.port_aware_bwd_dw(
            dy, x_sp, x_profile="relu2_90z", arch="sm_103a", return_transposed=True, enabled=True
        )
        torch.cuda.synchronize(dev)
        self.assertTrue(dec.use_swap)
        self.assertEqual(int((dw_ref.t().contiguous().view(torch.uint16) != dw_t.view(torch.uint16)).sum().item()), 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--bench-cuda", action="store_true")
    known, rest = parser.parse_known_args()
    if known.bench_cuda:
        pag.run_bench_cuda()
    unittest.main(argv=[sys.argv[0], *rest], verbosity=2)
