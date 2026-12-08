#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests and optional live dual-GPU SM120 verification for `tma_p2p_allreduce_sm120.cuh`.

Default (CPU-only, safe with `CUDA_VISIBLE_DEVICES=""`):
    python3 tools/sm120_perf/test_tma_p2p_allreduce_sm120.py

Live dual-GPU SM120 verification (requires 2 P2P-capable SM120 GPUs):
    CUDA_VISIBLE_DEVICES=5,6 python3 tools/sm120_perf/test_tma_p2p_allreduce_sm120.py --gpu
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import test_host_tma_sm120 as host_tma_test  # noqa: E402

HEADER_PATH = _THIS_DIR / "tma_p2p_allreduce_sm120.cuh"

SM120_GDDR7_CAMPING_MIN_STRIDE = 256 * 1024
SM120_GDDR7_CAMPING_MAX_STRIDE = 512 * 1024
SM120_GDDR7_STRIDE_PAD_BYTES = 128
SM120_TLB_CLIFF_STRIDE = 4 * 1024 * 1024


def sm120_needs_gddr7_stride_pad(row_stride_bytes: int) -> bool:
    """Mirror `moet_sm120::sm120_needs_gddr7_stride_pad` for CPU unit verification."""
    return (
        SM120_GDDR7_CAMPING_MIN_STRIDE <= row_stride_bytes <= SM120_GDDR7_CAMPING_MAX_STRIDE
        and (row_stride_bytes % SM120_GDDR7_CAMPING_MIN_STRIDE) == 0
    )


def sm120_gddr7_padded_stride_bytes(
    row_stride_bytes: int,
    pad_bytes: int = SM120_GDDR7_STRIDE_PAD_BYTES,
) -> int:
    """Return `+128 B` padded stride for 256-512 KiB GDDR7 camping strides; untouched otherwise."""
    return (row_stride_bytes + pad_bytes) if sm120_needs_gddr7_stride_pad(row_stride_bytes) else row_stride_bytes


class TestTmaP2pAllreduceCpu(unittest.TestCase):
    def test_header_symbols_and_comp_none_guard(self) -> None:
        text = HEADER_PATH.read_text(encoding="utf-8")
        for sym in (
            "tma_p2p_allreduce_bf16_two_shot_kernel",
            "launch_tma_p2p_allreduce_bf16_two_shot",
            "assert_p2p_allreduce_comp_none",
            "sm120_gddr7_padded_stride_bytes",
            "sm120_needs_gddr7_stride_pad",
            "sm120_hits_tlb_stride_cliff",
            "cp.async.bulk.global.shared::cta.bulk_group",
            "ld.acquire.sys.global.u32",
            "st.relaxed.sys.global.u32",
        ):
            self.assertIn(sym, text, f"missing expected symbol {sym}")

        # Fail-closed COMP_NONE guard (delegates to shared host_tma_sm120 guard).
        host_tma_test.assert_no_comp_generic_for_pcie_tma(compression_type=0, context="TMA P2P AllReduce")
        with self.assertRaises(RuntimeError) as ctx:
            host_tma_test.assert_no_comp_generic_for_pcie_tma(compression_type=1, context="TMA P2P AllReduce")
        self.assertIn("COMP_GENERIC=1", str(ctx.exception))

    def test_gddr7_stride_padding_policy(self) -> None:
        # 4 KiB..64 KiB and 128 KiB strides are flat under SM120 GDDR7 XOR-hashing -> unpadded.
        for s in (4096, 8192, 16384, 32768, 65536, 131072):
            self.assertFalse(sm120_needs_gddr7_stride_pad(s), f"unexpected pad for {s}")
            self.assertEqual(sm120_gddr7_padded_stride_bytes(s), s)

        # 256 KiB and 512 KiB camping cliffs -> padded +128 B (+24.0% recovery at 512 KiB).
        for s in (256 * 1024, 512 * 1024):
            self.assertTrue(sm120_needs_gddr7_stride_pad(s), f"expected pad for {s}")
            self.assertEqual(sm120_gddr7_padded_stride_bytes(s), s + 128)

        # Already padded strides are idempotent.
        self.assertEqual(sm120_gddr7_padded_stride_bytes(512 * 1024 + 128), 512 * 1024 + 128)

    def test_host_cpp_syntax_and_constexpr_evaluation(self) -> None:
        gxx = shutil.which("g++")
        if gxx is None:
            self.skipTest("g++ not available")
        probe_cpp = """
#include <cassert>
#include "tma_p2p_allreduce_sm120.cuh"
static_assert(!moet_sm120::sm120_needs_gddr7_stride_pad(16384u), "16 KiB flat");
static_assert(!moet_sm120::sm120_needs_gddr7_stride_pad(65536u), "64 KiB flat");
static_assert(moet_sm120::sm120_needs_gddr7_stride_pad(262144u), "256 KiB camps");
static_assert(moet_sm120::sm120_needs_gddr7_stride_pad(524288u), "512 KiB camps");
static_assert(moet_sm120::sm120_gddr7_padded_stride_bytes(524288u) == 524416u, "+128 B pad");
static_assert(moet_sm120::sm120_hits_tlb_stride_cliff(4194304u), "4 MiB TLB cliff");
int main() {
    moet_sm120::assert_p2p_allreduce_comp_none(moet_sm120::kCuMemAllocationCompNone);
    bool threw = false;
    try {
        moet_sm120::assert_p2p_allreduce_comp_none(moet_sm120::kCuMemAllocationCompGeneric);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    assert(threw);
    return 0;
}
"""
        with tempfile.TemporaryDirectory(prefix="tma_p2p_cpu_") as td:
            src = Path(td) / "probe.cpp"
            exe = Path(td) / "probe"
            src.write_text(probe_cpp, encoding="utf-8")
            comp = subprocess.run(
                [gxx, "-std=c++17", "-Wall", "-Wextra", f"-I{_THIS_DIR}", str(src), "-o", str(exe)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(comp.returncode, 0, f"g++ failed:\n{comp.stderr}")
            run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
            self.assertEqual(run.returncode, 0, f"probe failed:\n{run.stderr}")


_LIVE_HARNESS_CU = r"""
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "tma_p2p_allreduce_sm120.cuh"

#define CK(c) do { cudaError_t e = (c); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %d (%s) at L%d\n", (int)e, cudaGetErrorString(e), __LINE__); exit(1); } } while (0)
#define CK_CU(c) do { CUresult e = (c); if (e != CUDA_SUCCESS) { \
    const char* s = nullptr; cuGetErrorString(e, &s); \
    fprintf(stderr, "CU error %d (%s) at L%d\n", (int)e, s ? s : "?", __LINE__); exit(1); } } while (0)

static uint16_t f32_to_bf16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}
static float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static bool test_live_comp_generic_guard() {
    CK(cudaSetDevice(0));
    CK_CU(cuInit(0));
    int comp_sup = 0;
    CK_CU(cuDeviceGetAttribute(&comp_sup, CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED, 0));
    if (!comp_sup) {
        printf("COMP_GUARD_SKIP=1\n");
        return true;
    }
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = 0;
    prop.allocFlags.compressionType = CU_MEM_ALLOCATION_COMP_GENERIC;
    size_t gran = 0;
    CK_CU(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    CUmemGenericAllocationHandle handle = 0;
    CK_CU(cuMemCreate(&handle, gran, &prop, 0));
    CUdeviceptr dptr = 0;
    CK_CU(cuMemAddressReserve(&dptr, gran, gran, 0, 0));
    CK_CU(cuMemMap(dptr, gran, 0, handle, 0));
    CUmemAccessDesc acc{};
    acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    acc.location.id = 0;
    acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    CK_CU(cuMemSetAccess(dptr, gran, &acc, 1));

    bool refused = false;
    try {
        moet_sm120::assert_p2p_allreduce_comp_none(reinterpret_cast<const void*>(dptr), "live_vmm_probe");
    } catch (const std::runtime_error&) {
        refused = true;
    }
    CK_CU(cuMemUnmap(dptr, gran));
    CK_CU(cuMemAddressFree(dptr, gran));
    CK_CU(cuMemRelease(handle));
    printf("COMP_GUARD_REFUSED=%d\n", refused ? 1 : 0);
    return refused;
}

int main(int argc, char** argv) {
    const bool memcheck_mode = (argc > 1 && std::strcmp(argv[1], "--memcheck") == 0);
    int dev_count = 0;
    CK(cudaGetDeviceCount(&dev_count));
    if (dev_count < 2) {
        fprintf(stderr, "Need >= 2 visible GPUs for P2P AllReduce test, found %d\n", dev_count);
        return 1;
    }
    for (int i = 0; i < 2; ++i) {
        CK(cudaSetDevice(i));
        int can = 0;
        CK(cudaDeviceCanAccessPeer(&can, i, 1 - i));
        if (!can) {
            fprintf(stderr, "No P2P access between visible GPU %d and GPU %d\n", i, 1 - i);
            return 1;
        }
        cudaError_t pe = cudaDeviceEnablePeerAccess(1 - i, 0);
        if (pe != cudaErrorPeerAccessAlreadyEnabled) CK(pe);
    }

    if (!memcheck_mode) {
        if (!test_live_comp_generic_guard()) {
            fprintf(stderr, "FAIL: COMP_GENERIC=1 guard did not refuse compressed VMM pointer\n");
            return 1;
        }
    }

    const size_t max_bytes = memcheck_mode ? (4u << 20) : (64u << 20);
    const int ctas = 64;
    uint8_t *d_in[2], *d_scr[2], *d_out[2];
    uint32_t *d_flg[2];
    cudaStream_t st[2];
    for (int i = 0; i < 2; ++i) {
        CK(cudaSetDevice(i));
        CK(cudaMalloc(&d_in[i], max_bytes));
        CK(cudaMalloc(&d_scr[i], max_bytes / 2u));
        CK(cudaMalloc(&d_out[i], max_bytes));
        CK(cudaMalloc(&d_flg[i], static_cast<size_t>(ctas) * sizeof(uint32_t)));
        CK(cudaMemset(d_flg[i], 0, static_cast<size_t>(ctas) * sizeof(uint32_t)));
        CK(cudaStreamCreate(&st[i]));
    }

    const size_t n_bf16 = max_bytes / 2u;
    std::vector<uint16_t> h0(n_bf16), h1(n_bf16), href(n_bf16), hout0(n_bf16), hout1(n_bf16);
    for (size_t i = 0; i < n_bf16; ++i) {
        float v0 = static_cast<float>(static_cast<int>((i * 17u + 3u) % 251u) - 125) * 0.03125f;
        float v1 = static_cast<float>(static_cast<int>((i * 31u + 7u) % 257u) - 128) * 0.03125f;
        h0[i] = f32_to_bf16_bits(v0);
        h1[i] = f32_to_bf16_bits(v1);
        href[i] = f32_to_bf16_bits(bf16_bits_to_f32(h0[i]) + bf16_bits_to_f32(h1[i]));
    }
    CK(cudaSetDevice(0)); CK(cudaMemcpy(d_in[0], h0.data(), max_bytes, cudaMemcpyHostToDevice));
    CK(cudaSetDevice(1)); CK(cudaMemcpy(d_in[1], h1.data(), max_bytes, cudaMemcpyHostToDevice));
    CK(cudaSetDevice(0)); CK(cudaDeviceSynchronize());
    CK(cudaSetDevice(1)); CK(cudaDeviceSynchronize());

    std::vector<size_t> sizes = memcheck_mode
        ? std::vector<size_t>{1u << 20, 4u << 20}
        : std::vector<size_t>{1u << 20, 4u << 20, 16u << 20, 64u << 20};

    uint32_t seq = 0u;
    double wire_bw_64m = 0.0;
    for (size_t sz : sizes) {
        const size_t elems = sz / 2u;
        CK(cudaSetDevice(0)); CK(cudaMemsetAsync(d_out[0], 0, sz, st[0]));
        CK(cudaSetDevice(1)); CK(cudaMemsetAsync(d_out[1], 0, sz, st[1]));
        CK(cudaSetDevice(0)); CK(cudaStreamSynchronize(st[0]));
        CK(cudaSetDevice(1)); CK(cudaStreamSynchronize(st[1]));

        ++seq;
        for (int i = 0; i < 2; ++i) {
            CK(cudaSetDevice(i));
            CK(moet_sm120::launch_tma_p2p_allreduce_bf16_two_shot(
                d_in[i], d_scr[i], d_scr[1 - i], d_out[i], d_out[1 - i],
                d_flg[i], d_flg[1 - i], sz, i, seq, ctas, 256, st[i], /*verify_comp_none=*/(i == 0 && !memcheck_mode)
            ));
        }
        CK(cudaSetDevice(0)); CK(cudaStreamSynchronize(st[0]));
        CK(cudaSetDevice(1)); CK(cudaStreamSynchronize(st[1]));

        CK(cudaSetDevice(0)); CK(cudaMemcpy(hout0.data(), d_out[0], sz, cudaMemcpyDeviceToHost));
        CK(cudaSetDevice(1)); CK(cudaMemcpy(hout1.data(), d_out[1], sz, cudaMemcpyDeviceToHost));
        size_t bad0 = 0u, bad1 = 0u;
        for (size_t i = 0; i < elems; ++i) {
            if (hout0[i] != href[i]) ++bad0;
            if (hout1[i] != href[i]) ++bad1;
        }
        if (bad0 != 0u || bad1 != 0u) {
            fprintf(stderr, "FAIL bit mismatch at %zu MiB: bad0=%zu bad1=%zu\n", sz >> 20, bad0, bad1);
            return 1;
        }

        double med_ms = 0.0;
        if (!memcheck_mode) {
            const int warmup = 4;
            const int reps = (sz >= (32u << 20)) ? 11 : 15;
            for (int w = 0; w < warmup; ++w) {
                ++seq;
                for (int i = 0; i < 2; ++i) {
                    CK(cudaSetDevice(i));
                    CK(moet_sm120::launch_tma_p2p_allreduce_bf16_two_shot(
                        d_in[i], d_scr[i], d_scr[1 - i], d_out[i], d_out[1 - i],
                        d_flg[i], d_flg[1 - i], sz, i, seq, ctas, 256, st[i], false
                    ));
                }
            }
            CK(cudaSetDevice(0)); CK(cudaStreamSynchronize(st[0]));
            CK(cudaSetDevice(1)); CK(cudaStreamSynchronize(st[1]));

            std::vector<double> ts;
            ts.reserve(reps);
            for (int r = 0; r < reps; ++r) {
                ++seq;
                auto t0 = std::chrono::high_resolution_clock::now();
                for (int i = 0; i < 2; ++i) {
                    CK(cudaSetDevice(i));
                    CK(moet_sm120::launch_tma_p2p_allreduce_bf16_two_shot(
                        d_in[i], d_scr[i], d_scr[1 - i], d_out[i], d_out[1 - i],
                        d_flg[i], d_flg[1 - i], sz, i, seq, ctas, 256, st[i], false
                    ));
                }
                CK(cudaSetDevice(0)); CK(cudaStreamSynchronize(st[0]));
                CK(cudaSetDevice(1)); CK(cudaStreamSynchronize(st[1]));
                auto t1 = std::chrono::high_resolution_clock::now();
                ts.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            }
            std::sort(ts.begin(), ts.end());
            med_ms = ts[reps / 2];
        }
        const double wire_gbs = (med_ms > 0.0) ? ((2.0 * static_cast<double>(sz) / 1e9) / (med_ms / 1e3)) : 0.0;
        if (sz == (64u << 20)) wire_bw_64m = wire_gbs;
        printf("SIZE_MIB=%zu DIFF0=%zu DIFF1=%zu MED_MS=%.4f WIRE_GBS=%.2f ALGBW_GBS=%.2f\n",
               sz >> 20, bad0, bad1, med_ms, wire_gbs, wire_gbs * 0.5);
    }

    printf("SUMMARY_WIRE_64M_GBS=%.2f\n", wire_bw_64m);
    for (int i = 0; i < 2; ++i) {
        CK(cudaSetDevice(i));
        CK(cudaStreamDestroy(st[i]));
        CK(cudaFree(d_in[i]));
        CK(cudaFree(d_scr[i]));
        CK(cudaFree(d_out[i]));
        CK(cudaFree(d_flg[i]));
    }
    return 0;
}
"""


def run_live_gpu_verification(
    *,
    nvcc_bin: str | None = None,
    sanitizer_bin: str | None = None,
    min_wire_bw_gbs: float = 95.0,
    run_memcheck: bool = True,
) -> dict[str, object]:
    """Compile and execute live dual-GPU SM120 TMA P2P AllReduce + memcheck verification."""
    nvcc = host_tma_test.find_nvcc(nvcc_bin)
    if nvcc is None:
        raise FileNotFoundError("nvcc not found (pass --nvcc or set NVCC env var)")

    with tempfile.TemporaryDirectory(prefix="tma_p2p_ar_sm120_") as td:
        cu_path = Path(td) / "live_p2p_ar.cu"
        exe_path = Path(td) / "live_p2p_ar"
        cu_path.write_text(_LIVE_HARNESS_CU, encoding="utf-8")

        cmd = [
            nvcc,
            "-O3",
            "-std=c++17",
            "-arch=sm_120a",
            f"-I{_THIS_DIR}",
            *host_tma_test.find_cuda_toolkit_flags(nvcc),
            str(cu_path),
            "-o",
            str(exe_path),
            "-lcuda",
        ]
        comp = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if comp.returncode != 0:
            raise RuntimeError(f"nvcc compile failed (rc={comp.returncode}):\n{comp.stderr}\n{comp.stdout}")

        run = subprocess.run([str(exe_path)], capture_output=True, text=True, check=False)
        if run.returncode != 0:
            raise RuntimeError(f"live P2P AllReduce run failed (rc={run.returncode}):\n{run.stderr}\n{run.stdout}")
        print(run.stdout.strip())

        m_bw = re.search(r"SUMMARY_WIRE_64M_GBS=([0-9.]+)", run.stdout)
        wire_bw = float(m_bw.group(1)) if m_bw else 0.0
        if wire_bw < min_wire_bw_gbs:
            raise AssertionError(f"64 MiB wire BW {wire_bw:.2f} GB/s < threshold {min_wire_bw_gbs:.1f} GB/s")

        memcheck_status = "skipped"
        if run_memcheck:
            san = host_tma_test.find_compute_sanitizer(sanitizer_bin)
            if san is None:
                raise FileNotFoundError("compute-sanitizer not found (pass --sanitizer or --no-memcheck)")
            mc = subprocess.run(
                [san, "--tool", "memcheck", "--error-exitcode", "1", str(exe_path), "--memcheck"],
                capture_output=True,
                text=True,
                check=False,
            )
            if mc.returncode != 0:
                raise RuntimeError(f"compute-sanitizer memcheck failed:\n{mc.stdout}\n{mc.stderr}")
            memcheck_status = "0_errors"
            print("compute-sanitizer --tool memcheck: PASS (0 errors)")

        return {
            "wire_bw_64m_gbs": wire_bw,
            "algbw_64m_gbs": wire_bw * 0.5,
            "memcheck": memcheck_status,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Unit tests and live dual-GPU SM120 verification for tma_p2p_allreduce_sm120.cuh."
    )
    parser.add_argument("--gpu", action="store_true", help="Compile and run live dual-GPU P2P verification")
    parser.add_argument("--nvcc", default=None, help="Path to nvcc binary")
    parser.add_argument("--sanitizer", default=None, help="Path to compute-sanitizer binary")
    parser.add_argument("--min-wire-bw", type=float, default=95.0, help="Min 64 MiB full-duplex wire BW (GB/s)")
    parser.add_argument("--no-memcheck", action="store_true", help="Skip compute-sanitizer memcheck")
    args, remaining = parser.parse_known_args(argv)

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestTmaP2pAllreduceCpu)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    if not res.wasSuccessful():
        return 1

    if args.gpu:
        summary = run_live_gpu_verification(
            nvcc_bin=args.nvcc,
            sanitizer_bin=args.sanitizer,
            min_wire_bw_gbs=args.min_wire_bw,
            run_memcheck=not args.no_memcheck,
        )
        print(f"Live SM120 TMA P2P AllReduce verification PASS: {summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
