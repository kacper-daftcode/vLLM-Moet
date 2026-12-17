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
from unittest import mock

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import d1_dense_runtime as d1  # noqa: E402
import p0_activity_middleware as p0  # noqa: E402
import persistent_experts_hook as experts  # noqa: E402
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

    def test_p0_activity_asgi_middleware_sse_decode_phase_and_p99_itl(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            shm = Path(td) / "p0_activity.shm"
            phases: list[int] = []
            forwarded: list[dict] = []

            async def sse_app(scope, receive, send):
                phases.append(struct.unpack_from("<I", shm.read_bytes(), 0x0C)[0])
                await send({"type": "http.response.start", "status": 200, "headers": []})
                for idx in range(10):
                    if idx > 0:
                        await asyncio.sleep(0.002)
                    await send(
                        {
                            "type": "http.response.body",
                            "body": f"data: {{\"tok\": {idx}}}\n\n".encode("utf-8"),
                            "more_body": True,
                        }
                    )
                    if idx == 0:
                        phases.append(struct.unpack_from("<I", shm.read_bytes(), 0x0C)[0])
                await send({"type": "http.response.body", "body": b"", "more_body": False})

            async def sink_send(msg):
                forwarded.append(msg)

            mw = p0.P0ActivityAsgiMiddleware(sse_app, shm_path=shm, target_itl_us=15_000)
            # Pre-seed Layer-2 fields (last_gpu_launch_ns + launch_seq) to ensure Layer-1 preserves them.
            raw = bytearray(shm.read_bytes())
            struct.pack_into("<Q", raw, 0x10, 777_666_555)
            struct.pack_into("<Q", raw, 0x30, 1234)
            shm.write_bytes(raw)

            asyncio.run(mw({"type": "http", "path": "/v1/chat/completions"}, None, sink_send))

            snap = struct.unpack_from("<IIIIQQQQQQ", shm.read_bytes(), 0)
            _, _, end_inflight, end_phase, last_gpu, p99_us, target_us, updated_ns, seq, pad = snap
            phases.append(end_phase)
            self.assertEqual(phases, [p0.PHASE_PREFILL, p0.PHASE_DECODE, p0.PHASE_IDLE])
            self.assertEqual(end_inflight, 0)
            self.assertGreater(p99_us, 0)
            self.assertEqual(target_us, 15_000)
            self.assertGreater(updated_ns, 0)
            self.assertEqual(pad, p0.ITL_SOURCE_LAYER1)
            self.assertEqual(last_gpu, 777_666_555)
            self.assertEqual(seq, 1234)
            self.assertEqual(len(forwarded), 12)
            assert mw.writer is not None
            mw.writer.close()

    def test_p0_activity_asgi_middleware_filters_non_decode_stalls_and_control_frames(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            shm = Path(td) / "p0_activity.shm"

            async def sse_with_stalls(scope, receive, send):
                await send({"type": "http.response.start", "status": 200, "headers": []})
                # Keepalive before first token must not flip phase or skew timing
                await send({"type": "http.response.body", "body": b": ping\n\n", "more_body": True})
                await send({"type": "http.response.body", "body": b'data: {"tok": 0}\n\n', "more_body": True})
                for idx in range(1, 10):
                    if idx == 5:
                        # Simulate a 60 ms chunked-prefill / disk-KV stall above max_itl_us=40 ms
                        await asyncio.sleep(0.060)
                    else:
                        await asyncio.sleep(0.002)
                    await send(
                        {
                            "type": "http.response.body",
                            "body": f'data: {{"tok": {idx}}}\n\n'.encode("utf-8"),
                            "more_body": True,
                        }
                    )
                await asyncio.sleep(0.060)
                await send({"type": "http.response.body", "body": b"data: [DONE]\n\n", "more_body": True})
                await send({"type": "http.response.body", "body": b"", "more_body": False})

            mw = p0.P0ActivityAsgiMiddleware(
                sse_with_stalls,
                shm_path=shm,
                target_itl_us=15_000,
                min_itl_us=500,
                max_itl_us=40_000,
            )
            asyncio.run(mw({"type": "http", "path": "/v1/chat/completions"}, None, None))
            p99_us = struct.unpack_from("<Q", shm.read_bytes(), 0x18)[0]
            self.assertGreater(p99_us, 0)
            self.assertLessEqual(p99_us, 40_000)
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

    def test_d1_scratch_layer0_capacity_and_split_k_partials(self) -> None:
        # Kimi-K3.1-Pro Layer-0 dense MLP at TP8: gate_up_proj N=8448, down_proj K=4224 -> k_pad=4352.
        # Scratch must accommodate both WITHOUT reallocation during CUDA Graph capture, and `partials`
        # must hold `split_k * T * N` for worst-case `split_k=12, T=24, N=max_n`.
        ws = d1.D1Scratch(torch.device("cpu"), max_t=64, max_n=8576, max_k=7168)
        self.assertGreaterEqual(ws.max_n, 8448)
        self.assertGreaterEqual(ws.max_k, 7168)
        self.assertGreaterEqual(ws.partials.numel(), 12 * 24 * 8576)
        self.assertGreaterEqual(ws.shared_bf16.shape[1], 8448)
        self.assertGreaterEqual(ws.x_pad_decode.shape[1], 4352)
        orig_out_ptr = ws.out_pad.data_ptr()
        ws.ensure_capacity(64, 8448, 7168)
        self.assertEqual(ws.out_pad.data_ptr(), orig_out_ptr)

    def test_d1_workspace_matches_packed_cuda_rows(self) -> None:
        # The native ABI only takes pointers and dimensions, not PyTorch strides.
        t, n, k = 4, 144, 300
        q = d1.D1QuantWeight.from_bf16(torch.zeros(n, k, dtype=torch.bfloat16), fmt="mxfp8")
        ws = d1.D1Scratch(torch.device("cpu"), max_t=8, max_n=1024, max_k=1024)
        x = torch.arange(t, dtype=torch.bfloat16)[:, None].expand(t, k)
        ref = torch.arange(t * q.n_pad, dtype=torch.bfloat16).view(t, q.n_pad)
        ws.out_pad.fill_(float("nan"))

        def gemm(_map, _sf, xp, _xs, _sfb, yp, *_args):
            self.assertEqual(xp.value, ws.x_pad_decode.data_ptr())
            self.assertEqual(yp.value, ws.out_pad.data_ptr())
            packed_x = ws.x_pad_decode.view(-1)[:t * q.k_pad].view(t, q.k_pad)
            torch.testing.assert_close(packed_x[:, :k], x)
            self.assertEqual(packed_x[:, k:].count_nonzero().item(), 0)
            ws.out_pad.view(-1)[:ref.numel()].copy_(ref.flatten())
            return 0

        q.lib = mock.Mock()
        q.lib.d1_gemm_run.side_effect = gemm
        with mock.patch.object(d1, "get_d1_scratch", return_value=ws), \
                mock.patch.object(torch.cuda, "current_stream", return_value=mock.Mock(cuda_stream=0)):
            torch.testing.assert_close(q.run(x), ref[:, :n])
            dest = torch.empty((n, t), dtype=torch.float32).t()
            self.assertIs(q.run(x, dest), dest)
            torch.testing.assert_close(dest, ref[:, :n].float())

    def test_q3mx_prebuilt_needs_neither_source_nor_nvcc(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            so = Path(td) / "libq3mx_persistent_moe.so"
            so.write_bytes(b"stub")
            lib = mock.Mock()
            lib.q3mx_init_kernels.return_value = 0
            with mock.patch.object(experts, "CU_SRC", Path(td) / "missing.cu"), \
                    mock.patch.dict(experts._LIB_CACHE, {}, clear=True), \
                    mock.patch.dict(os.environ, {"VLLM_K31_Q3MX_SO": str(so)}), \
                    mock.patch.object(experts.ctypes, "CDLL", return_value=lib) as load, \
                    mock.patch.object(experts.subprocess, "run") as compile_lib:
                self.assertIs(experts.load_q3mx_lib(so), lib)
                self.assertIs(experts.load_q3mx_lib(), lib)
                load.assert_called_once_with(str(so))
                compile_lib.assert_not_called()
                lib.q3mx_init_kernels.assert_called_once()

    def test_q3mx_ensure_bf16_activations_mxfp8_dequant(self) -> None:
        torch.manual_seed(7)
        x_ref = torch.randn((4, 64), dtype=torch.bfloat16) * 2.5
        # Quantize via D1's MXFP8 helper -> (e4m3_u8 [4, 64], sf_u8 [4, 2])
        x_q_u8, sf_u8 = d1.quantize_weight_mxfp8(x_ref)
        x_deq = q3r.ensure_bf16_activations(x_q_u8, sf_u8)
        self.assertEqual(x_deq.dtype, torch.bfloat16)
        self.assertEqual(tuple(x_deq.shape), (4, 64))
        sqnr = _sqnr_db(x_ref, x_deq)
        self.assertGreater(sqnr, 29.0, f"Expected MXFP8 activation dequant SQNR > 29 dB, got {sqnr:.2f}")
        # Mismatched / swizzled scale shape must fail loudly instead of silently dropping scales
        with self.assertRaises(RuntimeError):
            q3r.ensure_bf16_activations(x_q_u8, torch.zeros((1, 8), dtype=torch.uint8))

    def test_q3mx_run_tiered_moe_expanded_and_chunked_cpu_mock(self) -> None:
        class _MockPE:
            def __init__(self) -> None:
                self.device = torch.device("cpu")
                self.sms = 148
                self.calls = 0
                self.grids: list[int | None] = []

            def prepare(self, max_batch, scratch, out) -> None:
                self._out = out

            def run(self, x, ids, out=None, grid=None) -> torch.Tensor:
                self.calls += 1
                self.grids.append(grid)
                buf = out if out is not None else self._out
                # Write deterministic value = (token_idx + 1) per row across 16 experts
                ct = int(x.shape[0])
                for ti in range(ct):
                    buf[ti * 16 : (ti + 1) * 16].fill_(float(x[ti, 0].item()))
                return buf

        pe = _MockPE()
        x = torch.zeros((70, 3584), dtype=torch.bfloat16)
        x[:, 0] = torch.arange(1, 71, dtype=torch.bfloat16)
        ids = torch.zeros((70, 16), dtype=torch.int32)
        weights = torch.full((70, 16), 1.0 / 16.0, dtype=torch.float32)

        exp = q3r.run_tiered_moe_expanded(pe, x, ids, chunk_size=64)
        self.assertEqual(tuple(exp.shape), (70 * 16, 3584))
        self.assertEqual(pe.calls, 2)  # 64 + 6 chunks
        self.assertAlmostEqual(float(exp[69 * 16, 0].item()), 70.0, places=2)

        reduced = q3r.run_tiered_moe_chunked(pe, x, ids, weights, chunk_size=64)
        self.assertEqual(tuple(reduced.shape), (70, 3584))
        self.assertAlmostEqual(float(reduced[69, 0].item()), 70.0, places=2)
        # Uniform decode grid (min(136, sms)) matches TieredPersistentExpertsAdapter on 148-SM GPUs
        self.assertEqual(pe.grids, [136, 136, 136, 136])

    def test_q3mx_adapter_publishes_latent_for_wavemoetail_batches(self) -> None:
        published_calls: list[tuple] = []

        class _MockPE:
            def __init__(self) -> None:
                self.device = torch.device("cpu")
                self.sms = 128
                self.run_grids: list[int | None] = []

            def prepare(self, max_batch, scratch, out) -> None:
                self._out = out

            def run(self, x, ids, out=None, grid=None) -> torch.Tensor:
                self.run_grids.append(grid)
                return out if out is not None else self._out

            def publish_latent(self, expanded, weights, latent_mc, parity, rank, *, tp=8, capacity=64) -> None:
                published_calls.append((int(weights.shape[0]), latent_mc, parity, rank, tp))

        pe = _MockPE()
        with mock.patch.object(q3r, "get_shared_tiered_scratch", return_value={}):
            adapter = q3r.TieredPersistentExpertsAdapter(pe, tp=8)

        out1 = torch.empty((16, 3584), dtype=torch.bfloat16)
        out4 = torch.empty((64, 3584), dtype=torch.bfloat16)
        adapter.prepare(1, {}, out1, publish=())
        adapter.prepare(4, {}, out4, publish=(0x7F0010000000, 2, 3))

        adapter.run(torch.zeros((1, 3584), dtype=torch.bfloat16), torch.zeros((1, 16), dtype=torch.int32), torch.ones((1, 16), dtype=torch.bfloat16))
        self.assertEqual(published_calls, [])

        adapter.run(torch.zeros((4, 3584), dtype=torch.bfloat16), torch.zeros((4, 16), dtype=torch.int32), torch.ones((4, 16), dtype=torch.bfloat16))
        self.assertEqual(published_calls, [(4, 0x7F0010000000, 2, 3, 8)])
        self.assertEqual(pe.run_grids, [128, 128])

    def test_q3mx_prefill_scratch_aliasing_and_vram_budget(self) -> None:
        ws = experts.allocate_prefill_scratch(max_tokens=128, need_h32=False, device="cpu")
        # X_su, SFB_su, and Out_exp must alias the single disjoint-lifetime slab_u8!
        slab_ptr = ws["slab_u8"].untyped_storage().data_ptr()
        self.assertEqual(ws["X_su"].untyped_storage().data_ptr(), slab_ptr)
        self.assertEqual(ws["SFB_su"].untyped_storage().data_ptr(), slab_ptr)
        self.assertEqual(ws["Out_exp"].untyped_storage().data_ptr(), slab_ptr)
        self.assertEqual(ws["X_su"].data_ptr() + ws["X_su"].numel(), ws["SFB_su"].data_ptr())
        self.assertEqual(ws["X_fp8_h32"].numel(), 1)

        # Verify shared scratch size at T=8192 stays well below 4 GiB (~0.95 GiB M1, ~0.98 GiB M2)
        max_m = 8192 * 16
        max_t64 = experts.E_TOTAL + (max_m + 63) // 64 + 64
        slab_b = max(max_t64 * 14 * (16384 + 1024), max_m * experts.K_HID * 2)
        est_total_gib = (slab_b + 8192 * (3584 + 112) * 2 + max_m * (384 + 12)) / (1024 ** 3)
        self.assertLess(est_total_gib, 1.1)

        # Verify lazy H32 upgrade in get_shared_prefill_scratch
        dev = torch.device("cpu")
        with mock.patch.dict(q3r._PREFILL_SCRATCH_BY_DEVICE, {}, clear=True):
            ws1 = q3r.get_shared_prefill_scratch(dev, min_tokens=100, need_h32=False)
            self.assertEqual(ws1["X_fp8_h32"].numel(), 1)
            ws2 = q3r.get_shared_prefill_scratch(dev, min_tokens=100, need_h32=True)
            self.assertIs(ws1, ws2)
            self.assertEqual(ws2["X_fp8_h32"].shape[1], 3584)
            self.assertGreaterEqual(ws2["X_fp8_h32"].shape[0], 100)

    def test_q3mx_fast_prefill_dispatch_threshold_toggle_and_multichunk_cpu_mock(self) -> None:
        class _MockPrefillPE:
            def __init__(self) -> None:
                self.device = torch.device("cpu")
                self.sms = 128
                self.q3_use_h32 = 0
                self.q2_use_h32 = 0
                self.decode_calls = 0
                self.prefill_calls: list[tuple[int, bool]] = []

            def has_prefill_kernel(self) -> bool:
                return True

            def prepare(self, max_batch, scratch, out) -> None:
                self._out = out

            def run(self, x, ids, out=None, grid=None) -> torch.Tensor:
                self.decode_calls += 1
                buf = out if out is not None else self._out
                for ti in range(int(x.shape[0])):
                    buf[ti * 16 : (ti + 1) * 16].fill_(float(x[ti, 0].item()))
                return buf

            def run_prefill(self, x, ids, weights=None, *, scratch, out, expanded=False, grid=None) -> torch.Tensor:
                ct = int(x.shape[0])
                self.prefill_calls.append((ct, expanded))
                if expanded:
                    for ti in range(ct):
                        out[ti * 16 : (ti + 1) * 16].fill_(float(x[ti, 0].item()))
                else:
                    assert weights is not None
                    for ti in range(ct):
                        out[ti].fill_(float(x[ti, 0].item()) * float(weights[ti].sum().item()))
                return out

        pe = _MockPrefillPE()
        x = torch.zeros((70, 3584), dtype=torch.bfloat16)
        x[:, 0] = torch.arange(1, 71, dtype=torch.bfloat16)
        ids = torch.zeros((70, 16), dtype=torch.int32)
        weights = torch.full((70, 16), 1.0 / 16.0, dtype=torch.float32)

        with mock.patch.dict(q3r._PREFILL_SCRATCH_BY_DEVICE, {}, clear=True), \
                mock.patch.object(q3r, "get_shared_prefill_scratch", return_value={"X_fp8": torch.empty((128, 3584), dtype=torch.uint8)}):
            # 1) T=64 (< default min_t=65) stays on decode chunked path
            out64 = q3r.run_tiered_moe_chunked(pe, x[:64], ids[:64], weights[:64], chunk_size=64)
            self.assertEqual(pe.decode_calls, 1)
            self.assertEqual(pe.prefill_calls, [])
            self.assertAlmostEqual(float(out64[63, 0].item()), 64.0, places=2)

            # 2) T=70 (>= 65) dispatches to fast prefill for BOTH chunked & expanded
            out70 = q3r.run_tiered_moe_chunked(pe, x, ids, weights, chunk_size=64)
            exp70 = q3r.run_tiered_moe_expanded(pe, x, ids, chunk_size=64)
            self.assertEqual(pe.prefill_calls, [(70, False), (70, True)])
            self.assertAlmostEqual(float(out70[69, 0].item()), 70.0, places=2)
            self.assertAlmostEqual(float(exp70[69 * 16, 0].item()), 70.0, places=2)

            # 3) Multi-chunking when T > PREFILL_MAX_CHUNK
            pe.prefill_calls.clear()
            with mock.patch.object(q3r, "PREFILL_MAX_CHUNK", 32):
                out_mc = q3r.run_tiered_moe_chunked(pe, x, ids, weights, chunk_size=64)
            self.assertEqual(pe.prefill_calls, [(32, False), (32, False), (6, False)])
            self.assertAlmostEqual(float(out_mc[69, 0].item()), 70.0, places=2)

            # 4) VLLM_K31_Q3MX_PREFILL_FAST=0 forces legacy chunked fallback
            pe.prefill_calls.clear()
            pe.decode_calls = 0
            with mock.patch.dict(os.environ, {"VLLM_K31_Q3MX_PREFILL_FAST": "0"}):
                out_fb = q3r.run_tiered_moe_chunked(pe, x, ids, weights, chunk_size=64)
            self.assertEqual(pe.prefill_calls, [])
            self.assertEqual(pe.decode_calls, 2)
            self.assertAlmostEqual(float(out_fb[69, 0].item()), 70.0, places=2)

    def test_m2_q2_h32_prefill_dispatch_and_scratch_validation(self) -> None:
        seen_need_h32: list[bool] = []

        class _MockM2PE:
            def __init__(self) -> None:
                self.device = torch.device("cpu")
                self.sms = 128
                self.q3_use_h32 = 0
                self.q2_use_h32 = 1
                self.prefill_calls: list[tuple[int, bool, int]] = []

            def has_prefill_kernel(self) -> bool:
                return True

            def run_prefill(self, x, ids, weights=None, *, scratch, out, expanded=False, grid=None) -> torch.Tensor:
                ct = int(x.shape[0])
                h32_numel = int(scratch["X_fp8_h32"].numel())
                assert h32_numel >= ct * experts.K_HID
                assert int(scratch["XSF_h32"].numel()) >= ct * (experts.K_HID // 32)
                self.prefill_calls.append((ct, expanded, h32_numel))
                out.fill_(1.0)
                return out

        pe = _MockM2PE()
        x = torch.randn((70, 3584), dtype=torch.bfloat16)
        ids = torch.zeros((70, 16), dtype=torch.int32)
        weights = torch.full((70, 16), 1.0 / 16.0, dtype=torch.float32)

        orig_get = q3r.get_shared_prefill_scratch

        def _spy_get(dev, min_tokens, *, need_h32=False):
            seen_need_h32.append(bool(need_h32))
            return orig_get(dev, min_tokens, need_h32=need_h32)

        with mock.patch.dict(q3r._PREFILL_SCRATCH_BY_DEVICE, {}, clear=True), \
                mock.patch.object(q3r, "get_shared_prefill_scratch", side_effect=_spy_get):
            out = q3r.run_tiered_moe_chunked(pe, x, ids, weights)
            exp = q3r.run_tiered_moe_expanded(pe, x, ids)
            self.assertEqual(seen_need_h32, [True, True])
            self.assertEqual(len(pe.prefill_calls), 2)
            self.assertEqual(tuple(out.shape), (70, 3584))
            self.assertEqual(tuple(exp.shape), (70 * 16, 3584))

        # TieredPersistentExperts.run_prefill must reject missing H32 scratch when q2_use_h32=1
        pe_real = object.__new__(experts.TieredPersistentExperts)
        pe_real.q3_use_h32 = 0
        pe_real.q2_use_h32 = 1
        ws_no_h32 = experts.allocate_prefill_scratch(max_tokens=128, need_h32=False, device="cpu")
        with self.assertRaises(ValueError):
            pe_real.run_prefill(
                x, ids, weights, scratch=ws_no_h32, out=torch.empty((70, 3584), dtype=torch.bfloat16)
            )

    def test_m2_q2_h32_quant_roundtrip_and_placement_tier_map(self) -> None:
        import q3_mx_quantize as q3q
        import quantize_k31_tiered_checkpoint as qk

        # 1) Verify Q2_MX H32 pack/unpack round-trip is bit-exact against dequantized rotated weights
        torch.manual_seed(13)
        w = torch.randn((256, 384), dtype=torch.float32) * 0.03
        qt, w_deq = q3q.quantize_q_mx(w, bits=2, use_h32=True)
        self.assertTrue(qt.use_h32)
        self.assertEqual(qt.bits, 2)
        self.assertEqual(tuple(qt.packed_weights.shape), (2, 3, 4096))
        self.assertEqual(tuple(qt.packed_scales_4b.shape), (2, 3, 256))
        unpacked_fp8 = q3q.unpack_q2_tiles(qt.packed_weights, qt.codebook_u8).view(torch.float8_e4m3fn).float()
        sf_tmem = q3q.unpack_scales_4b_tmem(qt.packed_scales_4b, qt.scale_lut)
        sf_lin = sf_tmem.view(2, 3, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(256, 12)
        recon_rot = unpacked_fp8 * torch.pow(2.0, sf_lin.float() - 127.0).repeat_interleave(32, dim=1)
        recon = q3q.apply_h32(recon_rot)
        self.assertLess((recon - w_deq).abs().max().item(), 1e-6)
        self.assertGreater(_sqnr_db(w, w_deq), 8.5)

        # 2) Verify M2 tier partition preserves BOTH resident and cold descending hotness ordering
        #    (critical for the 45/92 layers where len(resident) < 573, e.g. Layer 12 with 352 slots!)
        fake_res = list(range(895, 895 - 352, -1))
        fake_cold = list(range(895 - 352, -1, -1))
        fake_pl = {"layers": {"12": {"resident": fake_res, "cold": fake_cold}}}
        fp4, q3, q2 = qk.resolve_layer_tier_map("m2", 12, fake_pl)
        self.assertEqual((len(fp4), len(q3), len(q2)), (64, 509, 323))
        self.assertEqual(len(set(fp4) | set(q3) | set(q2)), 896)
        self.assertEqual(fp4, fake_res[:64])
        self.assertEqual(q3, fake_res[64:] + fake_cold[: 573 - 352])
        self.assertEqual(q2, fake_cold[573 - 352 :])

        # 3) Verify real placement_m3d_573.json produces valid disjoint 64/509/323 maps across all 92 layers
        if qk.DEFAULT_PLACEMENT.is_file():
            import json

            pl = json.loads(qk.DEFAULT_PLACEMENT.read_text())
            for layer_idx in range(1, 93):
                fp4_l, q3_l, q2_l = qk.resolve_layer_tier_map("m2", layer_idx, pl)
                self.assertEqual((len(fp4_l), len(q3_l), len(q2_l)), (64, 509, 323))
                self.assertEqual(len(set(fp4_l) | set(q3_l) | set(q2_l)), 896)


if __name__ == "__main__":
    unittest.main()
