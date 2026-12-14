#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""100% CPU-Only Unit Tests for Kimi-K3.1-Pro Phase 2/3 (`r5.2.5-q3mx`) Runtime & Shims."""

from __future__ import annotations

import asyncio
import math
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import d1_dense_runtime as d1  # noqa: E402
import p0_activity_middleware as p0  # noqa: E402
import q3mx_vllm_runtime as q3r  # noqa: E402


def _unpack_e3m2_6bit_cpu(packed: torch.Tensor, k: int) -> torch.Tensor:
    n = packed.shape[0]
    p = packed.to(torch.int32).view(n, k // 4, 3)
    b0, b1, b2 = p[..., 0], p[..., 1], p[..., 2]
    c0 = b0 & 0x3F
    c1 = ((b0 >> 6) & 0x03) | ((b1 & 0x0F) << 2)
    c2 = ((b1 >> 4) & 0x0F) | ((b2 & 0x03) << 4)
    c3 = (b2 >> 2) & 0x3F
    return torch.stack((c0, c1, c2, c3), dim=-1).reshape(n, k)


def _sqnr_db(ref: torch.Tensor, approx: torch.Tensor) -> float:
    sig = float(ref.float().square().sum().item())
    err = float((ref.float() - approx.float()).square().sum().item())
    return 10.0 * math.log10(sig / max(err, 1e-30))


class TestK31VramPhase2Cpu(unittest.TestCase):
    def test_d1_mxfp6_and_mxfp8_cpu_quantization_sqnr_and_tmem_swizzle(self) -> None:
        torch.manual_seed(42)
        # Include non-128-multiple N like KDA `in_proj_qkvgfab` (6288 % 128 == 16)
        w = torch.randn((144, 512), dtype=torch.bfloat16) * 0.05

        q6 = d1.D1QuantWeight.from_bf16(w, fmt="mxfp6")
        self.assertEqual(q6.n_orig, 144)
        self.assertEqual(q6.n_pad, 256)
        self.assertEqual(q6.k_orig, 512)
        self.assertEqual(q6.k_pad, 512)
        self.assertEqual(tuple(q6.w_q.shape), (256, 384))
        self.assertEqual(tuple(q6.sfa_tmem.shape), (2, 4, 512))

        # Reconstruct MXFP6 and check SQNR matches silicon audit (~25.5 dB!)
        w_q6, sf6 = d1.quantize_weight_mxfp6_e3m2(torch.cat([w, torch.zeros((112, 512), dtype=torch.bfloat16)]))
        codes = _unpack_e3m2_6bit_cpu(w_q6, 512)[:144]
        lut = d1.build_e3m2_lut(torch.device("cpu"))
        recon6 = lut[codes].view(144, 16, 32) * torch.pow(2.0, sf6[:144].float() - 127.0).unsqueeze(-1)
        sqnr6 = _sqnr_db(w, recon6.view(144, 512))
        self.assertGreater(sqnr6, 24.5, f"Expected MXFP6 SQNR > 24.5 dB, got {sqnr6:.2f}")

        # Reconstruct MXFP8 and check SQNR matches silicon audit (~31.5 dB!)
        q8 = d1.D1QuantWeight.from_bf16(w, fmt="mxfp8")
        self.assertEqual(tuple(q8.w_q.shape), (256, 512))
        w_q8, sf8 = d1.quantize_weight_mxfp8(torch.cat([w, torch.zeros((112, 512), dtype=torch.bfloat16)]))
        recon8 = w_q8[:144].view(torch.float8_e4m3fn).float().view(144, 16, 32) * torch.pow(
            2.0, sf8[:144].float() - 127.0
        ).unsqueeze(-1)
        sqnr8 = _sqnr_db(w, recon8.view(144, 512))
        self.assertGreater(sqnr8, 30.0, f"Expected MXFP8 SQNR > 30.0 dB, got {sqnr8:.2f}")

        # Compression check: MXFP6 <= 42% of padded BF16 (6.25 bpw / 16 bpw = 39.06%)
        bf16_pad_bytes = 256 * 512 * 2
        self.assertLess(q6.vram_bytes(), int(bf16_pad_bytes * 0.42))

    def test_d1_mode_selection_across_decode_and_prefill(self) -> None:
        m1, sk1 = d1.select_d1_mode_and_split_k(1, 6400, 7168, sms=148)
        self.assertEqual(m1, 0)
        self.assertGreaterEqual(sk1, 1)
        m8, _ = d1.select_d1_mode_and_split_k(8, 1536, 7168, sms=148)
        self.assertEqual(m8, 0)
        m16, sk16 = d1.select_d1_mode_and_split_k(16, 6400, 7168, sms=148)
        self.assertEqual((m16, sk16), (3, 1))
        m512, sk512 = d1.select_d1_mode_and_split_k(512, 6400, 7168, sms=148)
        self.assertEqual((m512, sk512), (2, 1))

    def test_q3mx_prefix_parsing_and_shard_paths(self) -> None:
        self.assertEqual(
            q3r.extract_layer_idx_from_prefix("language_model.model.layers.45.block_sparse_moe.experts"),
            45,
        )
        self.assertIsNone(q3r.extract_layer_idx_from_prefix("lm_head"))
        self.assertEqual(
            q3r.shard_path_for(Path("/q3mx"), 5, 3),
            Path("/q3mx/layer_05_rank3.q3mx.safetensors"),
        )

    def test_p0_activity_asgi_middleware_nvp0_abi(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            shm = Path(td) / "p0_activity.shm"
            seen: list[tuple[str, int, int]] = []

            async def app(scope, receive, send):
                raw = shm.read_bytes()
                magic, ver, inflight, phase = struct.unpack_from("<IIII", raw, 0)
                self.assertEqual(magic, p0.P0_ACTIVITY_SHM_MAGIC)
                self.assertEqual(ver, p0.P0_ACTIVITY_SHM_VERSION)
                seen.append((scope["path"], inflight, phase))

            mw = p0.P0ActivityAsgiMiddleware(app, shm_path=shm)

            async def run():
                await mw({"type": "http", "path": "/health"}, None, None)
                await mw({"type": "http", "path": "/v1/chat/completions"}, None, None)

            asyncio.run(run())
            self.assertEqual(
                seen,
                [
                    ("/health", 0, p0.PHASE_IDLE),
                    ("/v1/chat/completions", 1, p0.PHASE_PREFILL),
                ],
            )
            _, _, end_inflight, end_phase = struct.unpack_from("<IIII", shm.read_bytes(), 0)
            self.assertEqual((end_inflight, end_phase), (0, p0.PHASE_IDLE))
            assert mw.writer is not None
            mw.writer.close()

    def test_d1_env_toggle_parsing(self) -> None:
        old = os.environ.get("VLLM_K31_D1_DENSE")
        try:
            for val, want in (("off", "off"), ("0", "off"), ("mxfp6", "mxfp6"), ("MXFP8", "mxfp8")):
                os.environ["VLLM_K31_D1_DENSE"] = val
                self.assertEqual(d1.d1_dense_mode(), want)
        finally:
            if old is None:
                os.environ.pop("VLLM_K31_D1_DENSE", None)
            else:
                os.environ["VLLM_K31_D1_DENSE"] = old


if __name__ == "__main__":
    unittest.main()
