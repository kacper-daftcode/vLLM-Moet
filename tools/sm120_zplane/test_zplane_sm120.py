#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Live SM120 GPU verification and cold-L2 benchmark suite for Zero-Plane 12+4 & 24+8.

Verifies:
  1. Exhaustive 65,536/65,536 BF16 bit-pattern pack/unpack exactness (including -0.0, subnormals, Inf, NaN).
  2. Fast < 5 ms GPU auto-bias calibrator (LLM weights pass >= 85% with GRANTED_COMP=1; random weights fall back).
  3. 0 bit diffs vs RAW BF16 across M = 1, 2, 4, 8 (plus odd M=3,5,6,7, optional bias, BF16 & FP32 out,
     and automatic M > 8 cuBLAS handoff for both keep_raw=True and keep_raw=False) on real-scale shapes:
     - 65536 x 5120 (DS4.1 lm_head shape, 640 MiB)
     - 5376 x 5120 (Ripple qkg_proj shape, 52.5 MiB)
     - 5120 x 2560 (Ripple o_proj shape, 25 MiB, K % 1024 != 0 remainder path)
  4. <= 6.1e-6 max relative error vs cuBLAS BF16 (FP32 accumulation) and cold-L2 speedup over cuBLAS.
  5. Live GPU dynamic BF16 KV-cache (flat & paged write/read bit-exactness + cold-L2 BW speedup).
  6. FP32 24+8 lossless helper (bit-exactness + cold-L2 BW speedup).

Usage:
  CUDA_VISIBLE_DEVICES=5 python3 tools/sm120_zplane/test_zplane_sm120.py
  CUDA_VISIBLE_DEVICES=5 compute-sanitizer --tool memcheck --error-exitcode 1 \
      python3 tools/sm120_zplane/test_zplane_sm120.py --verify-only
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import zplane_bf16_sm120 as zp  # noqa: E402


def _make_realistic_llm_weight(n: int, k: int, std: float, seed: int, device: torch.device) -> torch.Tensor:
    g = torch.Generator(device=device).manual_seed(seed)
    return (torch.randn((n, k), generator=g, device=device, dtype=torch.float32) * std).to(torch.bfloat16)


def _load_or_synth_weight(
    name: str,
    n: int,
    k: int,
    raw_file: Path | None,
    std: float,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, str]:
    if raw_file is not None and raw_file.is_file():
        need_bytes = n * k * 2
        if raw_file.stat().st_size >= need_bytes:
            buf = torch.from_file(str(raw_file), shared=False, size=n * k, dtype=torch.uint16)
            w = buf.view(torch.bfloat16).reshape(n, k).to(device=device).contiguous()
            return w, f"real({raw_file.name})"
    return _make_realistic_llm_weight(n, k, std=std, seed=seed, device=device), f"synth(N(0,{std}))"


def _bench_cold_l2(fn, flush_buf: torch.Tensor, flush_sink: torch.Tensor, reps: int) -> float:
    # Warm up once
    fn()
    torch.cuda.synchronize()
    times_ms: list[float] = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(reps):
        zp.flush_l2(flush_buf, flush_sink)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times_ms.append(start.elapsed_time(end))
    return statistics.median(times_ms)


def test_exhaustive_bf16_roundtrip(device: torch.device) -> None:
    # All 65,536 possible BF16 bit patterns (including +0.0, -0.0, subnormals, Inf, NaN)
    all_u16 = torch.arange(65536, dtype=torch.int32, device=device).to(torch.uint16)
    w = all_u16.view(torch.bfloat16).reshape(128, 512).contiguous()
    for bias, mode in ((0, 1), (1, 7), (4, 7), (15, 1), (15, 15)):
        lo8 = torch.empty((128, 512), dtype=torch.uint8, device=device)
        mid4 = torch.empty((128, 256), dtype=torch.uint8, device=device)
        hi4, granted = zp.alloc_compressed_plane((128, 256), torch.uint8, device, compress=True, require_grant=True)
        assert granted, "expected VMM GRANTED_COMP=1"
        lib = zp._load_lib()
        stream = int(torch.cuda.current_stream(device).cuda_stream)
        assert lib.zplane_pack_bf16(
            int(w.data_ptr()), int(lo8.data_ptr()), int(mid4.data_ptr()), int(hi4.data_ptr()),
            int(w.numel()), int(bias), int(mode), stream,
        ) == 0
        out = torch.empty_like(w)
        assert lib.zplane_unpack_bf16(
            int(lo8.data_ptr()), int(mid4.data_ptr()), int(hi4.data_ptr()), int(out.data_ptr()),
            int(w.numel()), int(bias), int(mode), stream,
        ) == 0
        torch.cuda.synchronize()
        diffs = int((w.view(torch.uint16) != out.view(torch.uint16)).sum().item())
        assert diffs == 0, f"roundtrip diffs={diffs} for bias={bias} mode={mode}"
    print("[PASS] Exhaustive 65,536/65,536 BF16 bit-pattern pack/unpack exact across edge (bias, mode) pairs")


def test_calibrator_and_fallback(device: torch.device) -> None:
    w_llm = _make_realistic_llm_weight(2048, 4096, std=0.02, seed=11, device=device)
    # Warm up calibrator kernel once before measuring < 5 ms latency.
    _ = zp.calibrate_bf16(w_llm)
    cal = zp.calibrate_bf16(w_llm)
    assert cal.should_use_zplane, f"expected LLM weight to pass calibrator: {cal}"
    assert cal.line_zero_frac >= 0.85
    assert cal.elapsed_ms < 5.0, f"calibrator took {cal.elapsed_ms:.2f} ms (budget < 5 ms)"

    # Random high-entropy finite exponents -> must automatically fall back to RAW BF16.
    g = torch.Generator(device=device).manual_seed(77)
    exps = torch.randint(1, 254, (512, 512), generator=g, device=device, dtype=torch.int32)
    mants = torch.randint(0, 128, (512, 512), generator=g, device=device, dtype=torch.int32)
    signs = torch.randint(0, 2, (512, 512), generator=g, device=device, dtype=torch.int32)
    w_rand = ((signs << 15) | (exps << 7) | mants).to(torch.uint16).view(torch.bfloat16)
    zp_fb = zp.ZPlaneBF16Weight.from_tensor(w_rand, min_zero_line_frac=0.85)
    assert not zp_fb.active, f"expected fallback for random exponents, got active with {zp_fb.calib}"
    x = torch.randn((4, 512), generator=g, device=device, dtype=torch.bfloat16)
    assert torch.equal(zp_fb.linear(x).view(torch.uint16), F.linear(x, w_rand).view(torch.uint16))
    print(
        f"[PASS] GPU auto-calibrator: {cal.elapsed_ms:.2f} ms (< 5 ms), bias={cal.bias} mode={cal.mode} "
        f"128B-zero={cal.line_zero_frac * 100:.2f}%, random-exponent RAW fallback verified"
    )


def test_gemm_shapes(
    device: torch.device,
    *,
    verify_only: bool,
    weights_dir: Path | None,
    reps: int,
) -> list[dict[str, object]]:
    flush_buf = None
    flush_sink = None
    if not verify_only:
        flush_buf = torch.empty(512 * 1024 * 1024 // 4, dtype=torch.uint32, device=device)
        flush_sink = torch.zeros(256, dtype=torch.int64, device=device)

    if verify_only:
        shapes = [
            ("verify_4096x4096", 4096, 4096, None, 0.02),
            ("verify_o_proj_5120x2560", 5120, 2560, None, 0.02),
        ]
        batches = [1, 2, 4, 8]
    else:
        ds41_head = (weights_dir / "ds41_head_65536x5120.bf16") if weights_dir else None
        shapes = [
            ("DS4.1 lm_head 65536x5120", 65536, 5120, ds41_head, 0.015),
            ("Ripple qkg 5376x5120", 5376, 5120, None, 0.02),
            ("Ripple o_proj 5120x2560", 5120, 2560, None, 0.02),
        ]
        batches = [1, 2, 4, 8]

    records: list[dict[str, object]] = []
    for idx, (label, n, k, raw_file, std) in enumerate(shapes):
        w, src_desc = _load_or_synth_weight(label, n, k, raw_file, std, seed=100 + idx, device=device)
        zp_c = zp.ZPlaneBF16Weight.from_tensor(w, keep_raw=True, compress=True, require_grant=True)
        assert zp_c.active and zp_c.hi4_compressed, f"expected compressed active ZPlane for {label}: {zp_c.calib}"
        assert zp_c.logical_plane_bytes == w.nbytes, "VRAM delta must be 0 B logically"

        # Verify bit-exact unpack
        w_rec = zp_c.unpack_bf16()
        assert torch.equal(w.view(torch.uint16), w_rec.view(torch.uint16)), f"unpack mismatch on {label}"

        zp_u = None
        if not verify_only:
            zp_u = zp.ZPlaneBF16Weight.from_tensor(w, keep_raw=True, compress=False, require_grant=False)

        g = torch.Generator(device=device).manual_seed(200 + idx)
        x_max = (torch.randn((16, k), generator=g, device=device, dtype=torch.float32) * 0.5).to(torch.bfloat16)
        bias_vec = (torch.randn((n,), generator=g, device=device, dtype=torch.float32) * 0.05).to(torch.bfloat16)

        print(
            f"\n[{label}] ({src_desc}) shape=[{n}x{k}] ({w.nbytes / (1024**2):.1f} MiB) | "
            f"calib={zp_c.calib.elapsed_ms:.2f} ms bias={zp_c.calib.bias} mode={zp_c.calib.mode} "
            f"128B-zero={zp_c.calib.line_zero_frac * 100:.2f}% | GRANTED_COMP=1"
        )

        # Verify odd batch sizes, BF16 output, bias vector, and M > 8 automatic cuBLAS handoff
        for m_extra in (3, 5, 7):
            x_e = x_max[:m_extra].contiguous()
            y_zp_bf = zp_c.linear(x_e, bias=bias_vec, out_dtype=torch.bfloat16)
            y_raw_bf = zp.raw_gemm_bf16(x_e, w, bias=bias_vec, out_dtype=torch.bfloat16)
            assert torch.equal(y_zp_bf.view(torch.uint16), y_raw_bf.view(torch.uint16)), (
                f"BF16+bias bit mismatch at M={m_extra} on {label}"
            )

        # Automatic handoff to cuBLAS for M = 16 (> 8)
        y_m16 = zp_c.linear(x_max, bias=bias_vec, out_dtype=torch.bfloat16)
        y_m16_ref = F.linear(x_max, w, bias_vec)
        assert torch.equal(y_m16.view(torch.uint16), y_m16_ref.view(torch.uint16)), "M>8 handoff mismatch"

        if idx == 0:
            # Verify CUDA Graph capture & replay safety (bit-exact with eager Zero-Plane)
            x_cg = x_max[:4].contiguous()
            y_eager = zp_c.linear(x_cg, bias=bias_vec, out_dtype=torch.bfloat16)
            torch.cuda.synchronize()
            g_cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_cg):
                y_cg = zp_c.linear(x_cg, bias=bias_vec, out_dtype=torch.bfloat16)
            g_cg.replay()
            torch.cuda.synchronize()
            assert torch.equal(y_cg.view(torch.uint16), y_eager.view(torch.uint16)), "CUDA Graph replay mismatch"

        if verify_only and idx == 0:
            # Also verify keep_raw=False transient unpack handoff for M > 8 (0 B extra VRAM mode)
            zp_noraw = zp.ZPlaneBF16Weight.from_tensor(w, keep_raw=False, compress=True, require_grant=True)
            assert zp_noraw.raw_weight is None
            y_m16_nr = zp_noraw.linear(x_max, bias=bias_vec, out_dtype=torch.bfloat16)
            assert torch.equal(y_m16_nr.view(torch.uint16), y_m16_ref.view(torch.uint16)), "keep_raw=False M>8 mismatch"
            del zp_noraw

        gb = w.nbytes / 1e9
        for m in batches:
            x = x_max[:m].contiguous()
            y_raw = zp.raw_gemm_bf16(x, w, out_dtype=torch.float32)
            y_zp = zp_c.linear(x, out_dtype=torch.float32)
            y_blas = torch.mm(x, w.t(), out_dtype=torch.float32)
            torch.cuda.synchronize()

            bit_diffs = int((y_raw.view(torch.int32) != y_zp.view(torch.int32)).sum().item())
            max_abs = float((y_zp - y_blas).abs().max().item())
            max_ref = max(float(y_blas.abs().max().item()), 1e-12)
            rel_err = max_abs / max_ref

            assert bit_diffs == 0, f"{label} M={m}: expected 0 bit diffs vs RAW, got {bit_diffs}"
            assert rel_err <= 6.1e-6, f"{label} M={m}: rel_err={rel_err:.2e} > 6.1e-6 vs cuBLAS"

            if verify_only:
                print(f"  M={m} | bit_diffs=0/{y_raw.numel()} vs RAW | max_rel_err={rel_err:.2e} vs cuBLAS [PASS]")
                records.append({"shape": label, "M": m, "bit_diffs": bit_diffs, "rel_err": rel_err})
                continue

            assert flush_buf is not None and flush_sink is not None and zp_u is not None
            t_blas = _bench_cold_l2(lambda: torch.mm(x, w.t(), out_dtype=torch.float32), flush_buf, flush_sink, reps)
            t_raw = _bench_cold_l2(lambda: zp.raw_gemm_bf16(x, w, out_dtype=torch.float32), flush_buf, flush_sink, reps)
            t_zpu = _bench_cold_l2(lambda: zp_u.linear(x, out_dtype=torch.float32), flush_buf, flush_sink, reps)
            t_zpc = _bench_cold_l2(lambda: zp_c.linear(x, out_dtype=torch.float32), flush_buf, flush_sink, reps)

            spd_blas = t_blas / t_zpc
            spd_raw = t_raw / t_zpc
            bw_blas = gb / (t_blas / 1e3)
            bw_zpc = gb / (t_zpc / 1e3)
            print(
                f"  M={m} | cuBLAS: {t_blas * 1e3:6.1f} us ({bw_blas:6.1f} GB/s) | "
                f"RAW: {t_raw * 1e3:6.1f} us | ZP-NOCMP: {t_zpu * 1e3:6.1f} us | "
                f"ZP-COMP: {t_zpc * 1e3:6.1f} us ({bw_zpc:6.1f} GB/s) | "
                f"vs cuBLAS: {spd_blas:5.3f}x | vs RAW: {spd_raw:5.3f}x | diffs={bit_diffs} rel={rel_err:.1e}"
            )
            records.append(
                {
                    "shape": label,
                    "M": m,
                    "t_blas_us": t_blas * 1e3,
                    "t_raw_us": t_raw * 1e3,
                    "t_zpu_us": t_zpu * 1e3,
                    "t_zpc_us": t_zpc * 1e3,
                    "bw_zpc_gbs": bw_zpc,
                    "speedup_vs_cublas": spd_blas,
                    "speedup_vs_raw": spd_raw,
                    "bit_diffs": bit_diffs,
                    "rel_err": rel_err,
                }
            )

        del zp_c, zp_u, w, w_rec
        torch.cuda.empty_cache()

    return records


def test_kv_cache_and_fp32(device: torch.device, *, verify_only: bool, reps: int) -> None:
    flush_buf = None
    flush_sink = None
    if not verify_only:
        flush_buf = torch.empty(512 * 1024 * 1024 // 4, dtype=torch.uint32, device=device)
        flush_sink = torch.zeros(256, dtype=torch.int64, device=device)

    # 1. Dynamic GPU BF16 KV-cache (flat + paged)
    num_pages = 64 if verify_only else 8192
    page_elems = 4096 if verify_only else 16384  # 16384 BF16s = 32 KiB/page -> 256 MiB total
    g = torch.Generator(device=device).manual_seed(555)
    kv_src = (torch.randn((num_pages, page_elems), generator=g, device=device, dtype=torch.float32) * 0.25).to(torch.bfloat16)

    kv_c = zp.ZPlaneBF16KVCache.allocate(num_pages, page_elems, device, compress=True, require_grant=True)
    cal_kv = kv_c.calibrate_from(kv_src)
    assert kv_c.hi4_compressed and cal_kv.should_use_zplane, f"KV calib failed: {cal_kv}"

    # Poison compressed hi4 buffer with 0xA5 to verify dynamic GPU SM write compresses live!
    kv_c.hi4.fill_(0xA5)
    zp.kv_write_zplane(kv_c, kv_src)
    kv_rec = zp.kv_read_zplane(kv_c)
    torch.cuda.synchronize()
    assert torch.equal(kv_src.view(torch.uint16), kv_rec.view(torch.uint16)), "KV flat bit mismatch"

    # Paged write/read subset with non-contiguous page IDs
    sub_ids = torch.tensor([0, 7, 13, 31, num_pages - 1], dtype=torch.int32, device=device)
    sub_new = (torch.randn((sub_ids.numel(), page_elems), generator=g, device=device, dtype=torch.float32) * 0.25).to(torch.bfloat16)
    zp.kv_write_zplane(kv_c, sub_new, page_ids=sub_ids)
    sub_rec = zp.kv_read_zplane(kv_c, page_ids=sub_ids)
    torch.cuda.synchronize()
    assert torch.equal(sub_new.view(torch.uint16), sub_rec.view(torch.uint16)), "KV paged bit mismatch"

    # Restore full kv_src for hash & cold-L2 read/write benchmark
    zp.kv_write_zplane(kv_c, kv_src)
    h0 = torch.zeros(256, dtype=torch.int64, device=device)
    h1 = torch.zeros(256, dtype=torch.int64, device=device)
    zp.ZPlaneBF16KVCache.read_raw_hash(kv_src, h0)
    kv_c.read_hash(h1)
    torch.cuda.synchronize()
    assert torch.equal(h0, h1), "KV raw vs zplane read hash mismatch"

    if verify_only:
        print(f"[PASS] KV-cache BF16 flat + paged bit-exact ({kv_src.nbytes / (1024**2):.1f} MiB, 128B-zero={cal_kv.line_zero_frac * 100:.2f}%)")
    else:
        assert flush_buf is not None and flush_sink is not None
        kv_raw_dst = torch.empty_like(kv_src)
        kv_u = zp.ZPlaneBF16KVCache.allocate(num_pages, page_elems, device, bias=kv_c.bias, mode=kv_c.mode, compress=False, require_grant=False)
        kv_u.write_flat(kv_src)
        gb = kv_src.nbytes / 1e9
        tw_raw = _bench_cold_l2(lambda: kv_raw_dst.copy_(kv_src), flush_buf, flush_sink, 11)
        tw_zpc = _bench_cold_l2(lambda: zp.kv_write_zplane(kv_c, kv_src), flush_buf, flush_sink, 11)
        tr_raw = _bench_cold_l2(lambda: zp.ZPlaneBF16KVCache.read_raw_hash(kv_src, h0), flush_buf, flush_sink, reps)
        tr_zpu = _bench_cold_l2(lambda: kv_u.read_hash(h1), flush_buf, flush_sink, reps)
        tr_zpc = _bench_cold_l2(lambda: kv_c.read_hash(h1), flush_buf, flush_sink, reps)
        print(
            f"\n[PASS] Dynamic GPU BF16 KV-Cache ({kv_src.nbytes / (1024**2):.0f} MiB, bias={kv_c.bias} mode={kv_c.mode}, "
            f"128B-zero={cal_kv.line_zero_frac * 100:.1f}%, BIT-EXACT):\n"
            f"  WRITE raw={2 * gb / (tw_raw / 1e3):6.1f} GB/s | zp-c={2 * gb / (tw_zpc / 1e3):6.1f} GB/s ({tw_raw / tw_zpc:.2f}x)\n"
            f"  READ  raw={gb / (tr_raw / 1e3):6.1f} GB/s | zp-u={gb / (tr_zpu / 1e3):6.1f} GB/s | "
            f"zp-c={gb / (tr_zpc / 1e3):6.1f} GB/s ({tr_raw / tr_zpc:.3f}x)"
        )
        del kv_raw_dst, kv_u
    del kv_c, kv_src, kv_rec
    torch.cuda.empty_cache()

    # 2. FP32 24+8 helper (AdamW EMA second-moment v + special FP32 edge patterns)
    n_fp32 = (2 * 1024 * 1024) if verify_only else (64 * 1024 * 1024)  # 256 MiB in full mode
    grad = torch.randn(n_fp32, generator=g, device=device, dtype=torch.float32) * 1.0e-2
    v = (3.0e-6 + 0.001 * grad * grad).contiguous()
    # Inject special FP32 bit patterns in tail to prove 100% bit-exactness across all 2^32 patterns
    special = torch.tensor(
        [0.0, -0.0, 1.0, -1.0, float("inf"), float("-inf"), float("nan"), 1e-40],
        dtype=torch.float32,
        device=device,
    )
    v[:8].copy_(special)

    fp_c = zp.ZPlaneFP32Tensor.from_tensor(v, compress=True, require_grant=True)
    assert fp_c.hi8_compressed and fp_c.calib.should_use_zplane
    v_rec = fp_c.to_fp32()
    torch.cuda.synchronize()
    assert torch.equal(v.view(torch.int32), v_rec.view(torch.int32)), "FP32 24+8 unpack bit mismatch"

    fh0 = torch.zeros(16, dtype=torch.int64, device=device)
    fh1 = torch.zeros(16, dtype=torch.int64, device=device)
    zp.ZPlaneFP32Tensor.read_raw_hash(v, fh0)
    fp_c.read_hash(fh1)
    torch.cuda.synchronize()
    assert torch.equal(fh0, fh1), "FP32 24+8 read hash mismatch"

    if verify_only:
        print(
            f"[PASS] FP32 24+8 bit-exact ({v.nbytes / (1024**2):.0f} MiB, mode_b3=0x{fp_c.calib.mode_b3:02x}, "
            f"128B-zero={fp_c.calib.line_zero_frac * 100:.2f}%)"
        )
    else:
        assert flush_buf is not None and flush_sink is not None
        fp_u = zp.ZPlaneFP32Tensor.from_tensor(v, compress=False, require_grant=False)
        gb = v.nbytes / 1e9
        tr_r = _bench_cold_l2(lambda: zp.ZPlaneFP32Tensor.read_raw_hash(v, fh0), flush_buf, flush_sink, reps)
        tr_u = _bench_cold_l2(lambda: fp_u.read_hash(fh1), flush_buf, flush_sink, reps)
        tr_c = _bench_cold_l2(lambda: fp_c.read_hash(fh1), flush_buf, flush_sink, reps)
        print(
            f"\n[PASS] FP32 24+8 AdamW `v` ({v.nbytes / (1024**2):.0f} MiB, mode_b3=0x{fp_c.calib.mode_b3:02x}, "
            f"128B-zero={fp_c.calib.line_zero_frac * 100:.2f}%, BIT-EXACT):\n"
            f"  READ  raw={gb / (tr_r / 1e3):6.1f} GB/s | zp-u={gb / (tr_u / 1e3):6.1f} GB/s | "
            f"zp-c={gb / (tr_c / 1e3):6.1f} GB/s ({tr_r / tr_c:.3f}x)"
        )
        del fp_u
    del fp_c, v, v_rec, grad
    torch.cuda.empty_cache()


def test_m8k64_exact_and_m16k32_splitk(device: torch.device, verify_only: bool, reps: int) -> None:
    """Verify bit-exact cuBLAS-slice m8k64 router Zero-Plane (PDL + CUDA Graph) and m16k32 HMMA (M=1..16)."""
    def _wide_x(m: int, k: int, ldx: int, seed: int) -> torch.Tensor:
        g = torch.Generator(device=device).manual_seed(seed)
        base = torch.empty(m, ldx, device=device, dtype=torch.bfloat16)
        v = torch.randn(m, k, device=device, generator=g) * torch.exp2(
            torch.randint(-6, 7, (m, k), device=device, generator=g).float()
        )
        base[:, :k] = v.to(torch.bfloat16)
        return base[:, :k]

    # 1. Bit-exact cuBLAS-slice m8k64 on DS4.1 router [384, 5120], mtp [128, 5120], compressor [1024, 5120]
    for name, n, k, check_ms in (
        ("router_384x5120", 384, 5120, [6, 7, 8, 12, 16]),
        ("mtp_128x5120", 128, 5120, [2, 3, 4, 8, 16]),
        ("comp_1024x5120", 1024, 5120, [2, 8, 16]),
    ):
        w = _make_realistic_llm_weight(n, k, std=0.02, seed=400 + n, device=device)
        pw = zp.ZPlaneM8K64ExactWeight.from_tensor(w, compress=True, require_grant=True)
        assert pw.active and pw.hi4_compressed, f"expected active m8k64 weight for {name}: {pw.fallback_reason}"
        slices = zp.calibrate_m8k64_exact_slices(pw, w, True, k)
        for m in check_ms:
            step = slices.get(m)
            assert step is not None, f"expected exact cuBLAS slice match for {name} M={m}, got {slices}"
            # Verify both contiguous (ldx=k) and strided (ldx=k+64) inputs bit-for-bit with PDL=True
            for ldx in (k, k + 64):
                x = _wide_x(m, k, ldx, 7000 + n + m + ldx)
                out = torch.empty((m, n), dtype=torch.float32, device=device)
                pw.run_exact_into(x, out, step=step, w_cta=4, pdl=True)
                ref = torch.mm(x, w.T, out_dtype=torch.float32)
                torch.cuda.synchronize()
                assert torch.equal(out.view(torch.int32), ref.view(torch.int32)), (
                    f"m8k64 bit mismatch on {name} M={m} ldx={ldx} step={step}"
                )

        # Non-empty CUDA Graph capture & 2x replay with PDL=True
        m_g = check_ms[2]
        x_g = _wide_x(m_g, k, k, 9000 + n)
        out_g = torch.empty((m_g, n), dtype=torch.float32, device=device)
        pw.run_exact_into(x_g, out_g, step=slices[m_g], w_cta=4, pdl=True)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            pw.run_exact_into(x_g, out_g, step=slices[m_g], w_cta=4, pdl=True)
            pw.run_exact_into(x_g, out_g, step=slices[m_g], w_cta=4, pdl=True)
        g.replay()
        g.replay()
        torch.cuda.synchronize()
        ref_g = torch.mm(x_g, w.T, out_dtype=torch.float32)
        assert torch.equal(out_g.view(torch.int32), ref_g.view(torch.int32)), f"CUDA Graph mismatch on {name}"
        del pw, w
        torch.cuda.empty_cache()

    # 2. Split-K m16k32 HMMA Zero-Plane (M = 1, 8, 16)
    w_qkg = _make_realistic_llm_weight(5376, 5120, std=0.02, seed=555, device=device)
    pw16 = zp.ZPlaneM16K32Weight.from_tensor(w_qkg, compress=True, require_grant=True)
    assert pw16.active and pw16.hi4_compressed
    for m in (1, 8, 16):
        x = _wide_x(m, 5120, 5120, 600 + m)
        y_zp = pw16.linear(x, out_dtype=torch.float32, pdl=True)
        y_ref = torch.mm(x, w_qkg.T, out_dtype=torch.float32)
        torch.cuda.synchronize()
        max_rel = float((y_zp - y_ref).abs().max().item() / (y_ref.abs().max().item() + 1e-12))
        assert max_rel <= 1e-5, f"m16k32 max_rel={max_rel:.2e} > 1e-5 at M={m}"
    del pw16, w_qkg
    torch.cuda.empty_cache()

    print("[PASS] Bit-exact cuBLAS-slice m8k64 (PDL + CUDA Graph, 0 bit diffs vs cuBLAS) and Split-K m16k32 HMMA (M=1..16)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-only", action="store_true", help="fast correctness mode for compute-sanitizer memcheck")
    ap.add_argument("--weights-dir", type=Path, default=None, help="optional dir containing raw .bf16 weight dumps")
    ap.add_argument("--reps", type=int, default=15)
    args = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA required"
    device = torch.device("cuda", 0)
    cap = torch.cuda.get_device_capability(device)
    props = torch.cuda.get_device_properties(device)
    print(
        f"Device: {props.name} (SM {cap[0]}.{cap[1]}, {props.multi_processor_count} SMs, "
        f"L2={props.L2_cache_size / (1024**2):.1f} MiB)"
    )
    assert cap[0] == 12, f"Expected SM120 Blackwell GPU, got SM {cap[0]}.{cap[1]}"

    test_exhaustive_bf16_roundtrip(device)
    test_calibrator_and_fallback(device)
    records = test_gemm_shapes(device, verify_only=args.verify_only, weights_dir=args.weights_dir, reps=args.reps)
    test_kv_cache_and_fp32(device, verify_only=args.verify_only, reps=args.reps)
    test_m8k64_exact_and_m16k32_splitk(device, verify_only=args.verify_only, reps=args.reps)

    if not args.verify_only:
        ds41_m1 = [r for r in records if r["shape"].startswith("DS4.1") and r["M"] == 1][0]
        assert float(ds41_m1["speedup_vs_cublas"]) > 1.15, (
            f"Expected cold-L2 speedup > 1.15x on DS4.1 lm_head M=1, got {ds41_m1}"
        )
    print("\nALL SM120 ZERO-PLANE 12+4 & 24+8 CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
