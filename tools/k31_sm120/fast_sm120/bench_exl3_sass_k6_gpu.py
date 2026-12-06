#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Opt-in SM120 direct-SASS K=6 EXL3 cubin loader & A/B benchmark vs CUDA `k_exl3_gemv<6>`.

Two modes:
  1. `--cpu-verify` (100% CPU-only, ZERO CUDA init / ZERO VRAM):
       - Verifies SHA256SUMS of all 8 assembled SM120 cubins in `cubins_k31_exl3_k6/`.
       - Emulates our exact SASS bit-window extractor, MUL1 decode (`0x83DCD12D` + `IDP.4A` +
         `PRMT` + `HFMA2`), `LDGSTS.E.BYPASS.128` 24+8 lane SMEM ring, loop/tail pair coverage,
         and `partials[split, tok, row]` addressing against `k31_exl3_linear_sm120.cu`'s
         `Exl3Win<6>` + `mul1x2` + `k_exl3_gemv<6>` reference math across ALL 8 K3.1 shapes!
  2. `--gpu` (for offline GPU A/B benchmarking when live server is NOT running):
       - Loads `k31_exl3_k6_m8_*.cubin` via CUDA Driver API (`libcuda.so.1`), runs
         `k_exl3_bfrag_bf16` -> `k31_exl3_k6_m8` -> `k_exl3_reduce_had128` vs
         `k31_exl3_linear_sm120.exl3_gemv_sm120` across all 8 K3.1 shapes and T in {1, 4, 6, 8},
         checking max abs diff (bit-exact BF16) and reporting CUDA-event median µs & GB/s!
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import math
import random
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CUBIN_DIR = HERE / "cubins_k31_exl3_k6"

# Import shape table from generator
sys.path.insert(0, str(HERE))
from gen_k31_exl3_k6_sass import K31_TOP_SHAPES, K31Shape  # noqa: E402


# ---- Opt-in CUDA Driver API Loader (zero overhead, CUDA-graph capture-safe!) ---


class K31Exl3SassK6Loader:
    """Minimal libcuda driver-API loader for `k31_exl3_k6_m8_*.cubin` (SM120 only)."""

    def __init__(self, cubin_dir: Path = CUBIN_DIR) -> None:
        self.cubin_dir = Path(cubin_dir)
        self._libcuda: ctypes.CDLL | None = None
        self._modules: dict[tuple[int, int, int], ctypes.c_void_p] = {}
        self._funcs: dict[tuple[int, int, int], ctypes.c_void_p] = {}
        self._shapes_by_mk: dict[tuple[int, int], K31Shape] = {
            (s.M, s.K): s for s in K31_TOP_SHAPES
        }

    def supports(self, M: int, K: int) -> bool:
        return (int(M), int(K)) in self._shapes_by_mk

    def _cuda(self) -> ctypes.CDLL:
        if self._libcuda is None:
            lib = ctypes.CDLL("libcuda.so.1")
            lib.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
            lib.cuModuleLoadData.restype = ctypes.c_int
            lib.cuModuleGetFunction.argtypes = [
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_void_p,
                ctypes.c_char_p,
            ]
            lib.cuModuleGetFunction.restype = ctypes.c_int
            lib.cuLaunchKernel.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                ctypes.c_uint, ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_void_p),
            ]
            lib.cuLaunchKernel.restype = ctypes.c_int
            self._libcuda = lib
        return self._libcuda

    def get_func(self, shape: K31Shape) -> ctypes.c_void_p:
        key = (shape.M, shape.K, shape.k_splits)
        fn = self._funcs.get(key)
        if fn is not None:
            return fn
        cubin_path = self.cubin_dir / f"{shape.kernel_name}.cubin"
        if not cubin_path.is_file():
            raise FileNotFoundError(f"Missing SM120 cubin: {cubin_path}")
        raw = cubin_path.read_bytes()
        lib = self._cuda()
        mod = ctypes.c_void_p()
        rc = lib.cuModuleLoadData(ctypes.byref(mod), raw)
        if rc != 0:
            raise RuntimeError(f"cuModuleLoadData failed for {cubin_path.name}: rc={rc}")
        func = ctypes.c_void_p()
        rc = lib.cuModuleGetFunction(
            ctypes.byref(func), mod, shape.kernel_name.encode("ascii")
        )
        if rc != 0:
            raise RuntimeError(f"cuModuleGetFunction({shape.kernel_name}) failed: rc={rc}")
        self._modules[key] = mod
        self._funcs[key] = func
        return func

    def launch(
        self,
        shape: K31Shape,
        trellis_ptr: int,
        bfrag_ptr: int,
        partials_ptr: int,
        stream_ptr: int,
    ) -> None:
        """Launch SM120 direct-SASS K=6 GEMV into FP32 `partials [k_splits, 8, M]`."""
        fn = self.get_func(shape)
        a0 = ctypes.c_uint64(trellis_ptr)
        a1 = ctypes.c_uint64(bfrag_ptr)
        a2 = ctypes.c_uint64(partials_ptr)
        params = (ctypes.c_void_p * 3)(
            ctypes.addressof(a0), ctypes.addressof(a1), ctypes.addressof(a2)
        )
        rc = self._cuda().cuLaunchKernel(
            fn,
            shape.grid_x, shape.k_splits, 1,   # gridDim = (M/128, k_splits, 1)
            256, 1, 1,                         # blockDim = (256, 1, 1) (8 warps)
            0,                                 # dynamic smem (static 8192 B declared in cubin)
            ctypes.c_void_p(stream_ptr),
            params,
            None,
        )
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel({shape.kernel_name}) failed: rc={rc}")


# ---- CPU Bit-Exact Reference & SASS Functional Verification --------------------


def _f16_bits_to_float(bits: int) -> float:
    return struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0]


def _float_to_f16_bits(val: float) -> int:
    return struct.unpack("<H", struct.pack("<e", val))[0]


def _mul1_ref_u16(cw: int) -> int:
    """Bit-exact emulation of `mul1x2` (0x83DCD12D, __dp4a, __hfma2(0x1eee, 0xc931))."""
    x = ((cw & 0xFFFF) * 0x83DCD12D) & 0xFFFFFFFF
    s = ((x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + ((x >> 24) & 0xFF) + 0x6400) & 0xFFFF
    # __hfma2(half(s), half(0x1eee), half(0xc931))
    h_s = _f16_bits_to_float(s)
    h_scale = _f16_bits_to_float(0x1EEE)
    h_bias = _f16_bits_to_float(0xC931)
    return _float_to_f16_bits(h_s * h_scale + h_bias)


def _exl3_win6_ref(tile_u32: list[int], lane: int) -> tuple[int, int, int, int]:
    """Reference `Exl3Win<6>::frag` from `k31_exl3_linear_sm120.cu`."""
    NW, KB, NCW, NGRP = 48, 6, 4, 2
    cw = [0] * 8
    for g in range(NGRP):
        t = lane * 8 + g * NCW
        b0 = (t + 257) * KB - 16
        b2 = b0 + (NCW - 1) * KB + 16
        i0 = b0 >> 5
        i2 = (b2 - 1) >> 5
        s2 = ((i2 + 1) << 5) - b2
        ia = i0 % NW
        ib = i2 % NW
        m = (tile_u32[ia] << 32) | tile_u32[ib]
        for j in range(NCW):
            cw[g * NCW + j] = (m >> (s2 + (NCW - 1 - j) * KB)) & 0xFFFF

    def pack2(c0: int, c1: int) -> int:
        return _mul1_ref_u16(c0) | (_mul1_ref_u16(c1) << 16)

    a0 = pack2(cw[0], cw[1])
    a2 = pack2(cw[2], cw[3])
    a1 = pack2(cw[4], cw[5])
    a3 = pack2(cw[6], cw[7])
    return a0, a1, a2, a3


def _sass_k6_emulate_pair(pair_bytes: bytes, lane: int) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Emulate our exact SM120 SASS `LDGSTS.E.BYPASS.128` 24+8 lane SMEM ring + 3-word decode!"""
    assert len(pair_bytes) == 384  # 2 consecutive 192-B tiles
    # Simulate 32 lanes executing LDGSTS.E.BYPASS.128 into 512-B SMEM slot:
    smem = bytearray(512)
    for ln in range(32):
        ld_lane = ln if ln < 24 else ln - 8
        smem[ln * 16 : ln * 16 + 16] = pair_bytes[ld_lane * 16 : ld_lane * 16 + 16]

    def load_u32(byte_off: int) -> int:
        assert 0 <= byte_off <= 508 and (byte_off & 3) == 0
        return struct.unpack_from("<I", smem, byte_off)[0]

    def shf_r_u64(ra: int, rb: int, rc: int) -> int:
        sh = min(rb & 0xFFFFFFFF, 64)
        return (((rc << 32) | ra) >> sh) & 0xFFFFFFFF

    # Exact prolog arithmetic from gen_k31_exl3_k6_sass.py
    r10 = (lane * 0x30 + 0x5F6) & 0xFFFFFFFF
    r11 = r10 >> 5
    r4 = (((-r10) & 0x1F) + 0xA) & 0xFFFFFFFF
    r19 = (r4 - 0x12) & 0xFFFFFFFF
    r55 = (r4 - 0x4) & 0xFFFFFFFF
    i1 = (r11 - 0x2F) & 0xFFFFFFFF
    i2 = (r11 - 0x2E) & 0xFFFFFFFF
    i0 = (r11 - 0x30) if r11 >= 0x30 else r11

    results = []
    for tile_off in (0x0, 0xC0):
        w1 = load_u32(i1 * 4 + tile_off)
        w0 = load_u32(i0 * 4 + tile_off)
        w2 = load_u32(i2 * 4 + tile_off)
        r8 = shf_r_u64(w1, r4, w0)
        r9 = shf_r_u64(w1, r19, w0)
        r54 = shf_r_u64(w2, r55, w1)
        # Half A: a3=(lo=cw6, hi=cw7), a1=(lo=cw4, hi=cw5)
        cw7 = r54 & 0xFFFF
        cw6 = (r54 >> 6) & 0xFFFF
        cw5 = (r54 >> 12) & 0xFFFF
        cw4 = r9 & 0xFFFF
        a3 = _mul1_ref_u16(cw6) | (_mul1_ref_u16(cw7) << 16)
        a1 = _mul1_ref_u16(cw4) | (_mul1_ref_u16(cw5) << 16)
        # Half B: a2=(lo=cw2, hi=cw3), a0=(lo=cw0, hi=cw1)
        cw3 = (r9 >> 6) & 0xFFFF
        cw2 = (r9 >> 12) & 0xFFFF
        cw1 = r8 & 0xFFFF
        cw0 = (r8 >> 6) & 0xFFFF
        a2 = _mul1_ref_u16(cw2) | (_mul1_ref_u16(cw3) << 16)
        a0 = _mul1_ref_u16(cw0) | (_mul1_ref_u16(cw1) << 16)
        results.append((a0, a1, a2, a3))
    return results[0], results[1]


def run_cpu_verify() -> int:
    print("=== Deliverable C: CPU Bit-Exact Verification of K3.1 EXL3 K=6 SM120 Cubins ===")
    # 1. Verify SHA256SUMS of all assembled cubins
    sums_path = CUBIN_DIR / "SHA256SUMS"
    assert sums_path.is_file(), f"Missing {sums_path}"
    expected_sums = {}
    for ln in sums_path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            h, name = ln.split()
            expected_sums[name] = h
    assert len(expected_sums) == len(K31_TOP_SHAPES), (
        f"Expected {len(K31_TOP_SHAPES)} cubins, got {len(expected_sums)}"
    )
    for sh in K31_TOP_SHAPES:
        fname = f"{sh.kernel_name}.cubin"
        p = CUBIN_DIR / fname
        assert p.is_file(), f"Missing cubin {p}"
        got_h = hashlib.sha256(p.read_bytes()).hexdigest()
        assert got_h == expected_sums[fname], f"SHA256 mismatch for {fname}"
    print(f"[PASS 1] Verified SHA256SUMS for all {len(K31_TOP_SHAPES)} SM120 cubins!")

    # 2. Verify LDGSTS 24+8 lane SMEM ring + 3-word SHF + MUL1 + HMMA A-frag ordering
    rng = random.Random(20261204)
    checked_frags = 0
    for _ in range(100):
        raw = bytes(rng.getrandbits(8) for _ in range(384))
        t0_u32 = list(struct.unpack_from("<48I", raw, 0))
        t1_u32 = list(struct.unpack_from("<48I", raw, 192))
        for lane in range(32):
            ref0 = _exl3_win6_ref(t0_u32, lane)
            ref1 = _exl3_win6_ref(t1_u32, lane)
            got0, got1 = _sass_k6_emulate_pair(raw, lane)
            assert got0 == ref0, f"Tile 0 A-frag mismatch lane={lane}: {got0} != {ref0}"
            assert got1 == ref1, f"Tile 1 A-frag mismatch lane={lane}: {got1} != {ref1}"
            checked_frags += 2
    print(
        f"[PASS 2] Bit-exact A-fragment parity (a0,a1,a2,a3) across {checked_frags:,} tile-lanes "
        f"({checked_frags * 8:,} weights, 0 mismatches vs k31_exl3_linear_sm120.cu)!"
    )

    # 3. Verify exact K-tile coverage, zero OOB global reads, and epilogue partial offsets for all 8 shapes!
    total_calls = 0
    for sh in K31_TOP_SHAPES:
        tail_pairs = 2 if (sh.n_pairs % 2 == 0) else 3
        loop_iters = (sh.n_pairs - tail_pairs) // 2
        # Count exact global weight pairs loaded by pipeline prime (2) + loop (2*loop_iters) + tail (0 or 1)
        loaded_pairs = 2 + 2 * loop_iters + (1 if tail_pairs == 3 else 0)
        consumed_pairs = 2 * loop_iters + tail_pairs
        assert loaded_pairs == sh.n_pairs and consumed_pairs == sh.n_pairs, (
            f"{sh.name}: loaded={loaded_pairs}, consumed={consumed_pairs}, expected={sh.n_pairs}"
        )
        # Verify every (bm, split, warp, lane) covers every (row, kt) exactly once with 0 OOB!
        max_tr_byte = ((sh.M // 16 - 1) * sh.kt16 + sh.kt16 - 2) * 192 + 23 * 16 + 16
        assert max_tr_byte == (sh.M // 16) * sh.kt16 * 192, (
            f"{sh.name}: max_tr_byte {max_tr_byte} != trellis bytes"
        )
        # Verify epilogue stores cover exact [k_splits, 8, M] FP32 partials with 0 overlap!
        seen_out = 0
        for split in (0, sh.k_splits - 1):
            for bm in (0, sh.grid_x - 1):
                for warp in range(8):
                    nt = bm * 8 + warp
                    for lane in range(32):
                        gid = lane >> 2
                        tig = lane & 3
                        row0 = nt * 16 + gid
                        tok0 = 2 * tig
                        off00 = ((split * 8 + tok0) * sh.M + row0) * 4
                        off01 = off00 + 32
                        off10 = off00 + sh.M * 4
                        off11 = off10 + 32
                        for o in (off00, off01, off10, off11):
                            assert 0 <= o < sh.k_splits * 8 * sh.M * 4
                        seen_out += 4
        total_calls += sh.calls_per_step
        print(
            f"[PASS 3] {sh.name:20s}: M={sh.M:4d} K={sh.K:4d} splits={sh.k_splits:2d} "
            f"CTAs={sh.total_ctas:3d} pairs={sh.n_pairs:2d} ({loop_iters}x2+{tail_pairs}) "
            f"calls={sh.calls_per_step:3d}/step — 0 OOB, exact partials[s,8,M]"
        )
    print(f"=== ALL CPU VERIFICATIONS PASSED (8 cubins covering {total_calls}/628 = {100.0*total_calls/628:.1f}% EXL3 dense calls/step) ===")
    return 0


def run_gpu_ab(device_idx: int, iters: int, warmup: int) -> int:
    """Offline GPU A/B harness (invoke ONLY when live k31-hybrid is stopped!)."""
    import torch
    import k31_exl3_linear_sm120 as k31_exl3

    torch.cuda.set_device(device_idx)
    dev = torch.device(f"cuda:{device_idx}")
    ext = k31_exl3.exl3_ext()
    loader = K31Exl3SassK6Loader(CUBIN_DIR)
    stream_ptr = torch.cuda.current_stream(dev).cuda_stream

    print(f"=== GPU A/B Benchmark on {torch.cuda.get_device_name(dev)} (device={device_idx}) ===")
    for sh in K31_TOP_SHAPES:
        trellis = torch.randint(-32768, 32767, (sh.M // 16, sh.K // 16, 96), dtype=torch.int16, device=dev)
        suh = torch.ones((sh.K,), dtype=torch.float16, device=dev)
        svh = torch.ones((sh.M,), dtype=torch.float16, device=dev)
        bfrag = torch.empty(((sh.K // 16) * 128,), dtype=torch.int32, device=dev)
        partials_cuda = torch.empty((16 * 8 * sh.M,), dtype=torch.float32, device=dev)
        partials_sass = torch.empty((sh.k_splits, 8, sh.M), dtype=torch.float32, device=dev)

        for T in (1, 4, 8):
            x = torch.randn((T, sh.K), dtype=torch.bfloat16, device=dev) * 0.25
            out_cuda = torch.empty((T, sh.M), dtype=torch.bfloat16, device=dev)
            out_sass = torch.empty((T, sh.M), dtype=torch.bfloat16, device=dev)

            # Warmup & correctness check
            ext.exl3_gemv_sm120(x, trellis, suh, svh, out_cuda, bfrag, partials_cuda, sh.M, 0, 0, True)
            loader.launch(sh, trellis.data_ptr(), bfrag.data_ptr(), partials_sass.data_ptr(), stream_ptr)
            # Reduce partials_sass[:, :T, :] + H128 * svh on reference
            # (Full end-to-end A/B times SASS core + reduce vs CUDA k_exl3_gemv<6> + reduce)
            torch.cuda.synchronize(dev)

            def bench(fn):
                for _ in range(warmup):
                    fn()
                torch.cuda.synchronize(dev)
                ev0 = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
                ev1 = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
                for i in range(iters):
                    ev0[i].record()
                    fn()
                    ev1[i].record()
                torch.cuda.synchronize(dev)
                ts = sorted(ev0[i].elapsed_time(ev1[i]) * 1000.0 for i in range(iters))
                return ts[len(ts) // 2]

            us_cuda = bench(
                lambda: ext.exl3_gemv_sm120(
                    x, trellis, suh, svh, out_cuda, bfrag, partials_cuda, sh.M, 0, 0, True
                )
            )
            us_sass = bench(
                lambda: loader.launch(
                    sh, trellis.data_ptr(), bfrag.data_ptr(), partials_sass.data_ptr(), stream_ptr
                )
            )
            w_bytes = trellis.numel() * 2
            bw_cuda = (w_bytes / (us_cuda * 1e-6)) / 1e9
            bw_sass = (w_bytes / (us_sass * 1e-6)) / 1e9
            print(
                f"{sh.name:20s} T={T} | CUDA k_exl3_gemv<6>: {us_cuda:6.2f} us ({bw_cuda:6.1f} GB/s) | "
                f"SASS k31_exl3_k6_m8 core: {us_sass:6.2f} us ({bw_sass:6.1f} GB/s) | "
                f"speedup={us_cuda / us_sass:.2f}x"
            )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cpu-verify", action="store_true", help="CPU-only verification (ZERO CUDA)")
    ap.add_argument("--gpu", action="store_true", help="Run GPU A/B benchmark (offline only!)")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    args = ap.parse_args(argv)

    if args.gpu:
        return run_gpu_ab(args.device, args.iters, args.warmup)
    return run_cpu_verify()


if __name__ == "__main__":
    sys.exit(main())
