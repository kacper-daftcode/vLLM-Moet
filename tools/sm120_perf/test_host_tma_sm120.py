#!/usr/bin/env python3
"""Unit tests & optional live SM120 GPU verification for `host_tma_sm120.cuh`.

Default (CPU-only, safe with `CUDA_VISIBLE_DEVICES=""`):
    python3 tools/sm120_perf/test_host_tma_sm120.py

Live SM120 verification (run on a single dedicated SM120 GPU):
    CUDA_VISIBLE_DEVICES=6 python3 tools/sm120_perf/test_host_tma_sm120.py --gpu

Exposes the fail-closed Python host guard `assert_no_comp_generic_for_pcie_tma` enforcing
`CU_MEM_ALLOCATION_COMP_NONE` (`0`) before any PCIe P2P TMA / `UBLKRED` destination.
"""
from __future__ import annotations

import argparse
import ctypes
import importlib.util
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

CU_MEM_ALLOCATION_COMP_NONE = 0x0
CU_MEM_ALLOCATION_COMP_GENERIC = 0x1

CU_MEMORYTYPE_HOST = 0x01
CU_MEMORYTYPE_DEVICE = 0x02
CU_MEMORYTYPE_UNIFIED = 0x04
CU_POINTER_ATTRIBUTE_MEMORY_TYPE = 2
CUDA_SUCCESS = 0
CUDA_ERROR_INVALID_VALUE = 1

_THIS_DIR = Path(__file__).resolve().parent
HEADER_PATH = _THIS_DIR / "host_tma_sm120.cuh"


class _CuMemLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _CuMemAllocFlags(ctypes.Structure):
    _fields_ = [
        ("compressionType", ctypes.c_ubyte),
        ("gpuDirectRDMACapable", ctypes.c_ubyte),
        ("usage", ctypes.c_ushort),
        ("reserved", ctypes.c_uint * 4),
    ]


class _CuMemAllocationProp(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("requestedHandleTypes", ctypes.c_int),
        ("location", _CuMemLocation),
        ("win32HandleMetaData", ctypes.c_void_p),
        ("allocFlags", _CuMemAllocFlags),
    ]


_CU_DRIVER: ctypes.CDLL | None = None


def _cuda_driver() -> ctypes.CDLL:
    global _CU_DRIVER
    if _CU_DRIVER is None:
        cu = ctypes.CDLL("libcuda.so.1")
        cu.cuPointerGetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64]
        cu.cuPointerGetAttribute.restype = ctypes.c_int
        cu.cuMemRetainAllocationHandle.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p]
        cu.cuMemRetainAllocationHandle.restype = ctypes.c_int
        cu.cuMemGetAllocationPropertiesFromHandle.argtypes = [
            ctypes.POINTER(_CuMemAllocationProp),
            ctypes.c_uint64,
        ]
        cu.cuMemGetAllocationPropertiesFromHandle.restype = ctypes.c_int
        cu.cuMemRelease.argtypes = [ctypes.c_uint64]
        cu.cuMemRelease.restype = ctypes.c_int
        _CU_DRIVER = cu
    return _CU_DRIVER


def assert_no_comp_generic_for_pcie_tma(
    ptr_or_tensor: object = None,
    *,
    compression_type: int | None = None,
    context: str = "PCIe TMA/UBLKRED",
    driver: object | None = None,
) -> None:
    """Fail-closed guard enforcing `CU_MEM_ALLOCATION_COMP_NONE` (`0`) before PCIe TMA / UBLKRED.

    Either pass `compression_type` directly (pure CPU check) or pass a device/host pointer (or
    tensor exposing `.data_ptr()`) to inspect live CUDA VMM allocation properties. Any non-zero
    compression type (`CU_MEM_ALLOCATION_COMP_GENERIC = 1`) raises `RuntimeError` to prevent the
    silent `CUDA_ERROR_ILLEGAL_ADDRESS (700)` PCIe P2P fault.
    """
    if compression_type is not None:
        ct = int(compression_type)
        if ct != CU_MEM_ALLOCATION_COMP_NONE:
            raise RuntimeError(
                f"host_tma_sm120: REFUSING {context} on compressed allocation "
                f"(compressionType={ct} != CU_MEM_ALLOCATION_COMP_NONE=0); PCIe P2P TMA/UBLKRED "
                "to COMP_GENERIC=1 hard-faults CUDA_ERROR_ILLEGAL_ADDRESS (700)."
            )
        return

    if ptr_or_tensor is None:
        raise RuntimeError(f"host_tma_sm120: REFUSING {context} on None pointer.")
    ptr = int(ptr_or_tensor.data_ptr()) if hasattr(ptr_or_tensor, "data_ptr") else int(ptr_or_tensor)
    if ptr == 0:
        raise RuntimeError(f"host_tma_sm120: REFUSING {context} on null pointer (0x0).")

    cu = _cuda_driver() if driver is None else driver
    mem_type = ctypes.c_uint(0)
    rc = int(cu.cuPointerGetAttribute(ctypes.byref(mem_type), CU_POINTER_ATTRIBUTE_MEMORY_TYPE, ctypes.c_uint64(ptr)))
    if rc != CUDA_SUCCESS:
        raise RuntimeError(
            f"host_tma_sm120: REFUSING {context} on unrecognized pointer {ptr:#x} "
            f"(cuPointerGetAttribute rc={rc})."
        )
    if int(mem_type.value) == CU_MEMORYTYPE_HOST:
        return
    if int(mem_type.value) not in (CU_MEMORYTYPE_DEVICE, CU_MEMORYTYPE_UNIFIED):
        raise RuntimeError(
            f"host_tma_sm120: REFUSING {context} on unsupported memory type {mem_type.value} at {ptr:#x}."
        )

    handle = ctypes.c_uint64(0)
    rc = int(cu.cuMemRetainAllocationHandle(ctypes.byref(handle), ctypes.c_void_p(ptr)))
    if rc == CUDA_ERROR_INVALID_VALUE:
        return  # Non-VMM allocation (`cudaMalloc`), always CU_MEM_ALLOCATION_COMP_NONE
    if rc != CUDA_SUCCESS:
        raise RuntimeError(
            f"host_tma_sm120: REFUSING {context}: cuMemRetainAllocationHandle failed (rc={rc}) for {ptr:#x}."
        )

    prop = _CuMemAllocationProp()
    prop_rc = int(cu.cuMemGetAllocationPropertiesFromHandle(ctypes.byref(prop), handle))
    cu.cuMemRelease(handle)
    if prop_rc != CUDA_SUCCESS:
        raise RuntimeError(
            f"host_tma_sm120: REFUSING {context}: cuMemGetAllocationPropertiesFromHandle failed (rc={prop_rc})."
        )
    assert_no_comp_generic_for_pcie_tma(
        compression_type=int(prop.allocFlags.compressionType),
        context=context,
    )


def find_nvcc(explicit: str | None = None) -> str | None:
    candidates = [
        explicit,
        os.environ.get("NVCC"),
        shutil.which("nvcc"),
        "/usr/local/cuda/bin/nvcc",
    ]
    for c in candidates:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return None


def find_compute_sanitizer(explicit: str | None = None) -> str | None:
    candidates = [
        explicit,
        os.environ.get("COMPUTE_SANITIZER"),
        shutil.which("compute-sanitizer"),
        "/usr/local/cuda/bin/compute-sanitizer",
    ]
    for c in candidates:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return None


class _MockCudaDriver:
    """Pure-CPU mock of CUDA Driver VMM query functions for fail-closed guard tests."""

    def __init__(
        self,
        *,
        mem_type: int = CU_MEMORYTYPE_DEVICE,
        attr_rc: int = CUDA_SUCCESS,
        retain_rc: int = CUDA_SUCCESS,
        prop_rc: int = CUDA_SUCCESS,
        compression_type: int = CU_MEM_ALLOCATION_COMP_NONE,
    ) -> None:
        self.mem_type = mem_type
        self.attr_rc = attr_rc
        self.retain_rc = retain_rc
        self.prop_rc = prop_rc
        self.compression_type = compression_type
        self.released = 0

    def cuPointerGetAttribute(self, out_ptr, attr, dptr) -> int:
        if self.attr_rc != CUDA_SUCCESS:
            return self.attr_rc
        ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_uint))[0] = self.mem_type
        return CUDA_SUCCESS

    def cuMemRetainAllocationHandle(self, out_handle, ptr) -> int:
        if self.retain_rc != CUDA_SUCCESS:
            return self.retain_rc
        ctypes.cast(out_handle, ctypes.POINTER(ctypes.c_uint64))[0] = 0x1234
        return CUDA_SUCCESS

    def cuMemGetAllocationPropertiesFromHandle(self, out_prop, handle) -> int:
        if self.prop_rc != CUDA_SUCCESS:
            return self.prop_rc
        prop = ctypes.cast(out_prop, ctypes.POINTER(_CuMemAllocationProp)).contents
        prop.allocFlags.compressionType = self.compression_type
        return CUDA_SUCCESS

    def cuMemRelease(self, handle) -> int:
        self.released += 1
        return CUDA_SUCCESS


class TestHostTmaSm120Cpu(unittest.TestCase):
    """CPU-only unit tests verifying header invariants, syntax, and fail-closed COMP_NONE guard."""

    def test_header_exists_and_exposes_required_sm120_primitives(self) -> None:
        self.assertTrue(HEADER_PATH.is_file(), f"Missing {HEADER_PATH}")
        src = HEADER_PATH.read_text(encoding="utf-8")
        required_tokens = (
            "#pragma once",
            "namespace moet_sm120",
            "tma_host_load_1d",
            "tma_host_store_1d",
            "ublkred_host_add_bf16",
            "ublkred_host_add_f32",
            "HostTmaDoubleBuffer",
            "assert_no_comp_generic_for_pcie_tma",
            "mbarrier.try_wait.parity.shared::cta.b64",
            "10000000",
            "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes",
            "cp.async.bulk.global.shared::cta.bulk_group",
            "cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.bf16",
            "cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32",
            "p2p_allreduce_sm120.cu",
        )
        for tok in required_tokens:
            self.assertIn(tok, src, f"Missing expected symbol/PTX token {tok!r} in {HEADER_PATH.name}")

    def test_fail_closed_guard_compression_type_and_mock_driver(self) -> None:
        # Pure CPU compressionType checks
        assert_no_comp_generic_for_pcie_tma(compression_type=CU_MEM_ALLOCATION_COMP_NONE)
        with self.assertRaises(RuntimeError):
            assert_no_comp_generic_for_pcie_tma(compression_type=CU_MEM_ALLOCATION_COMP_GENERIC)
        with self.assertRaises(RuntimeError):
            assert_no_comp_generic_for_pcie_tma(compression_type=2)
        with self.assertRaises(RuntimeError):
            assert_no_comp_generic_for_pcie_tma(None)
        with self.assertRaises(RuntimeError):
            assert_no_comp_generic_for_pcie_tma(0)

        # Host-pinned pointer passes without VMM retain
        drv_host = _MockCudaDriver(mem_type=CU_MEMORYTYPE_HOST)
        assert_no_comp_generic_for_pcie_tma(0x7F001000, driver=drv_host)
        self.assertEqual(drv_host.released, 0)

        # Non-VMM cudaMalloc pointer (`CUDA_ERROR_INVALID_VALUE` from retain) passes
        drv_nonvmm = _MockCudaDriver(mem_type=CU_MEMORYTYPE_DEVICE, retain_rc=CUDA_ERROR_INVALID_VALUE)
        assert_no_comp_generic_for_pcie_tma(0x7F002000, driver=drv_nonvmm)
        self.assertEqual(drv_nonvmm.released, 0)

        # VMM COMP_NONE passes and releases handle
        drv_vmm_ok = _MockCudaDriver(
            mem_type=CU_MEMORYTYPE_DEVICE,
            compression_type=CU_MEM_ALLOCATION_COMP_NONE,
        )
        assert_no_comp_generic_for_pcie_tma(0x7F003000, driver=drv_vmm_ok)
        self.assertEqual(drv_vmm_ok.released, 1)

        # VMM COMP_GENERIC fails closed and still releases handle
        drv_vmm_bad = _MockCudaDriver(
            mem_type=CU_MEMORYTYPE_DEVICE,
            compression_type=CU_MEM_ALLOCATION_COMP_GENERIC,
        )
        with self.assertRaises(RuntimeError):
            assert_no_comp_generic_for_pcie_tma(0x7F004000, driver=drv_vmm_bad)
        self.assertEqual(drv_vmm_bad.released, 1)

        # Driver query error fails closed
        drv_err = _MockCudaDriver(attr_rc=CUDA_ERROR_INVALID_VALUE)
        with self.assertRaises(RuntimeError):
            assert_no_comp_generic_for_pcie_tma(0x7F005000, driver=drv_err)

    def test_host_cpp_syntax_and_optional_nvcc_dryrun(self) -> None:
        gxx = shutil.which("g++")
        if gxx is not None:
            with tempfile.TemporaryDirectory() as td:
                probe_cpp = Path(td) / "probe.cpp"
                probe_cpp.write_text(
                    f'#include "{HEADER_PATH}"\n'
                    "int main() {\n"
                    "  moet_sm120::assert_no_comp_generic_for_pcie_tma(moet_sm120::kCuMemAllocationCompNone);\n"
                    "  return moet_sm120::is_pcie_tma_comp_none(0u) ? 0 : 1;\n"
                    "}\n",
                    encoding="utf-8",
                )
                r = subprocess.run([gxx, "-std=c++17", "-Wall", "-Wextra", "-fsyntax-only", str(probe_cpp)],
                                   capture_output=True, text=True, check=False)
                self.assertEqual(r.returncode, 0, f"g++ syntax check failed:\n{r.stderr}")

        nvcc = find_nvcc()
        if nvcc is not None:
            with tempfile.TemporaryDirectory() as td:
                probe_cu = Path(td) / "probe.cu"
                probe_cu.write_text(f'#include "{HEADER_PATH}"\n__global__ void k() {{}}\n', encoding="utf-8")
                r = subprocess.run(
                    [nvcc, "-arch=sm_120a", "--dryrun", "-c", str(probe_cu), "-o", str(Path(td) / "probe.o")],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(r.returncode, 0, f"nvcc --dryrun failed:\n{r.stderr}")


_GPU_TEST_CU = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "host_tma_sm120.cuh"

static inline uint16_t f32_to_bf16_exact(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return static_cast<uint16_t>(u >> 16);
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float x = 0.0f;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

#define CK_RT(expr) do {                                                        \
    cudaError_t _e = (expr);                                                    \
    if (_e != cudaSuccess) {                                                    \
        std::fprintf(stderr, "CUDA RT error %d (%s) at %s:%d\n",                \
                     (int)_e, cudaGetErrorString(_e), __FILE__, __LINE__);      \
        std::exit(2);                                                           \
    }                                                                           \
} while (0)

#define CK_DRV(expr) do {                                                       \
    CUresult _r = (expr);                                                       \
    if (_r != CUDA_SUCCESS) {                                                   \
        std::fprintf(stderr, "CUDA DRV error %d at %s:%d\n",                    \
                     (int)_r, __FILE__, __LINE__);                              \
        std::exit(3);                                                           \
    }                                                                           \
} while (0)

constexpr uint32_t kRoundtripTileBytes = 16384u;  // 16 KiB per stage (32 KiB double-buffered)
constexpr uint32_t kBwTileBytes        = 32768u;  // 32 KiB per stage (64 KiB double-buffered)

// 1. Double-buffered 1-thread Host-Pinned DDR5 -> SMEM -> Host-Pinned DDR5 round-trip
__global__ void k_tma_host_roundtrip(
    const uint8_t* __restrict__ h_src,
    uint8_t* __restrict__ h_dst,
    uint32_t tiles_per_cta
) {
    __shared__ alignas(128) uint8_t smem_buf[2][kRoundtripTileBytes];
    __shared__ alignas(16) uint64_t mbar[2];

    moet_sm120::HostTmaDoubleBuffer pipe;
    pipe.init(smem_buf[0], smem_buf[1], mbar);

    const size_t cta_base = static_cast<size_t>(blockIdx.x) * tiles_per_cta * kRoundtripTileBytes;
    if (tiles_per_cta == 0u) {
        pipe.finalize();
        return;
    }

    pipe.issue_load(0, h_src + cta_base, kRoundtripTileBytes);
    for (uint32_t t = 0; t < tiles_per_cta; ++t) {
        const int cur = static_cast<int>(t & 1u);
        const int nxt = static_cast<int>((t + 1u) & 1u);
        const uint32_t parity = (t >> 1u) & 1u;

        if (t + 1u < tiles_per_cta) {
            if (t >= 1u) {
                // Ensure the previous TMA store from `nxt` has finished reading SMEM.
                if (threadIdx.x == 0) {
                    moet_sm120::tma_bulk_group_wait_read_all();
                }
                __syncthreads();
            }
            const size_t nxt_off = cta_base + static_cast<size_t>(t + 1u) * kRoundtripTileBytes;
            pipe.issue_load(nxt, h_src + nxt_off, kRoundtripTileBytes);
        }

        pipe.wait_load(cur, parity);
        __syncthreads();

        const size_t cur_off = cta_base + static_cast<size_t>(t) * kRoundtripTileBytes;
        pipe.issue_store(cur, h_dst + cur_off, kRoundtripTileBytes);
    }
    pipe.finalize();
}

// 2. Sustained Host-Pinned DDR5 -> SMEM TMA 1D read bandwidth benchmark (1 thread per CTA)
__global__ void k_tma_host_bw_read(
    const uint8_t* __restrict__ h_src,
    uint64_t* __restrict__ d_sink,
    uint32_t tiles_per_cta
) {
    __shared__ alignas(128) uint8_t smem_buf[2][kBwTileBytes];
    __shared__ alignas(16) uint64_t mbar[2];

    moet_sm120::HostTmaDoubleBuffer pipe;
    pipe.init(smem_buf[0], smem_buf[1], mbar);

    const size_t cta_base = static_cast<size_t>(blockIdx.x) * tiles_per_cta * kBwTileBytes;
    uint64_t acc = 0ull;

    if (tiles_per_cta > 0u) {
        pipe.issue_load(0, h_src + cta_base, kBwTileBytes);
        for (uint32_t t = 0; t < tiles_per_cta; ++t) {
            const int cur = static_cast<int>(t & 1u);
            const int nxt = static_cast<int>((t + 1u) & 1u);
            const uint32_t parity = (t >> 1u) & 1u;

            if (t + 1u < tiles_per_cta) {
                const size_t nxt_off = cta_base + static_cast<size_t>(t + 1u) * kBwTileBytes;
                pipe.issue_load(nxt, h_src + nxt_off, kBwTileBytes);
            }
            pipe.wait_load(cur, parity);
            if (threadIdx.x == 0) {
                acc ^= *reinterpret_cast<const uint64_t*>(smem_buf[cur]);
            }
            __syncthreads();
        }
    }
    pipe.finalize();
    if (threadIdx.x == 0) {
        d_sink[blockIdx.x] = acc;
    }
}

// 3a. UBLKRED BF16 atomic reduction into Host-Pinned DDR5 RAM (4 CTAs x +1.0 to 2.0 == 6.0)
__global__ void k_ublkred_host_bf16(uint16_t* h_dst, uint32_t n_elems) {
    __shared__ alignas(128) uint16_t smem_vals[4096];
    constexpr uint16_t kBf16One = 0x3F80u;  // +1.0 in BF16
    for (uint32_t i = threadIdx.x; i < n_elems; i += blockDim.x) {
        smem_vals[i] = kBf16One;
    }
    __syncthreads();
    moet_sm120::fence_proxy_async_shared_cta();
    if (threadIdx.x == 0) {
        moet_sm120::ublkred_host_add_bf16(h_dst, smem_vals, n_elems * sizeof(uint16_t));
        moet_sm120::tma_bulk_group_wait_all();
    }
}

// 3b. UBLKRED FP32 atomic reduction into Host-Pinned DDR5 RAM (4 CTAs x +1.0 to 2.0 == 6.0)
__global__ void k_ublkred_host_f32(float* h_dst, uint32_t n_elems) {
    __shared__ alignas(128) float smem_vals[4096];
    for (uint32_t i = threadIdx.x; i < n_elems; i += blockDim.x) {
        smem_vals[i] = 1.0f;
    }
    __syncthreads();
    moet_sm120::fence_proxy_async_shared_cta();
    if (threadIdx.x == 0) {
        moet_sm120::ublkred_host_add_f32(h_dst, smem_vals, n_elems * sizeof(float));
        moet_sm120::tma_bulk_group_wait_all();
    }
}

static bool test_vmm_comp_guard_live(void* h_pinned_dev_ptr) {
    // Host-pinned pointer must pass.
    moet_sm120::assert_no_comp_generic_for_pcie_tma(h_pinned_dev_ptr, "host-pinned TMA");

    CUdevice dev = 0;
    CK_DRV(cuDeviceGet(&dev, 0));
    int vmm_sup = 0, comp_sup = 0;
    CK_DRV(cuDeviceGetAttribute(&vmm_sup, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev));
    CK_DRV(cuDeviceGetAttribute(&comp_sup, CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED, dev));
    if (!vmm_sup) {
        std::fprintf(stderr, "VMM unsupported on device\n");
        return false;
    }

    auto test_one = [&](unsigned char comp_type, bool expect_throw) -> bool {
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_NONE;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = dev;
        prop.allocFlags.compressionType = comp_type;

        size_t gran = 0;
        CK_DRV(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
        size_t sz = gran;
        CUdeviceptr va = 0;
        CUmemGenericAllocationHandle handle = 0;
        CK_DRV(cuMemAddressReserve(&va, sz, gran, 0, 0));
        CK_DRV(cuMemCreate(&handle, sz, &prop, 0));
        CK_DRV(cuMemMap(va, sz, 0, handle, 0));
        CUmemAccessDesc acc{};
        acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        acc.location.id = dev;
        acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        CK_DRV(cuMemSetAccess(va, sz, &acc, 1));

        CUmemAllocationProp granted{};
        CK_DRV(cuMemGetAllocationPropertiesFromHandle(&granted, handle));
        bool threw = false;
        try {
            moet_sm120::assert_no_comp_generic_for_pcie_tma(va, "VMM guard check");
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CK_DRV(cuMemUnmap(va, sz));
        CK_DRV(cuMemRelease(handle));
        CK_DRV(cuMemAddressFree(va, sz));

        const bool want_throw = expect_throw && (granted.allocFlags.compressionType != 0);
        return threw == want_throw;
    };

    if (!test_one(CU_MEM_ALLOCATION_COMP_NONE, false)) {
        std::fprintf(stderr, "FAIL: COMP_NONE VMM buffer was rejected!\n");
        return false;
    }
    if (comp_sup && !test_one(CU_MEM_ALLOCATION_COMP_GENERIC, true)) {
        std::fprintf(stderr, "FAIL: COMP_GENERIC=1 VMM buffer was NOT rejected!\n");
        return false;
    }
    return true;
}

int main(int argc, char** argv) {
    const bool sanitize_mode = (argc > 1 && std::strcmp(argv[1], "--sanitize") == 0);
    CK_RT(cudaSetDevice(0));
    CK_DRV(cuInit(0));

    cudaDeviceProp prop{};
    CK_RT(cudaGetDeviceProperties(&prop, 0));
    std::printf("DEVICE: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    // 1. Bit-exact Host Pinned DDR5 -> SMEM -> Host Pinned DDR5 TMA 1D round-trip
    const uint32_t rt_ctas = sanitize_mode ? 8u : 64u;
    const uint32_t rt_tiles_per_cta = 4u;
    const size_t rt_bytes = static_cast<size_t>(rt_ctas) * rt_tiles_per_cta * kRoundtripTileBytes;
    uint32_t* h_rt_src = nullptr;
    uint32_t* h_rt_dst = nullptr;
    void* d_rt_src = nullptr;
    void* d_rt_dst = nullptr;
    CK_RT(cudaHostAlloc(&h_rt_src, rt_bytes, cudaHostAllocMapped));
    CK_RT(cudaHostAlloc(&h_rt_dst, rt_bytes, cudaHostAllocMapped));
    CK_RT(cudaHostGetDevicePointer(&d_rt_src, h_rt_src, 0));
    CK_RT(cudaHostGetDevicePointer(&d_rt_dst, h_rt_dst, 0));

    const size_t rt_words = rt_bytes / sizeof(uint32_t);
    for (size_t i = 0; i < rt_words; ++i) {
        h_rt_src[i] = static_cast<uint32_t>((i * 2654435761u) ^ 0xA5A55A5Au);
        h_rt_dst[i] = 0u;
    }

    if (!test_vmm_comp_guard_live(d_rt_dst)) {
        return 10;
    }
    std::printf("GUARD_PASS: COMP_NONE allowed, COMP_GENERIC rejected\n");

    k_tma_host_roundtrip<<<rt_ctas, 32>>>(
        static_cast<const uint8_t*>(d_rt_src),
        static_cast<uint8_t*>(d_rt_dst),
        rt_tiles_per_cta);
    CK_RT(cudaGetLastError());
    CK_RT(cudaDeviceSynchronize());

    size_t rt_diffs = 0;
    for (size_t i = 0; i < rt_words; ++i) {
        if (h_rt_dst[i] != h_rt_src[i]) {
            ++rt_diffs;
        }
    }
    std::printf("ROUNDTRIP_DIFFS: %zu / %zu words (%zu KiB)\n", rt_diffs, rt_words, rt_bytes / 1024);
    CK_RT(cudaFreeHost(h_rt_src));
    CK_RT(cudaFreeHost(h_rt_dst));
    if (rt_diffs != 0) {
        return 11;
    }

    // 2. Sustained Host -> GPU TMA 1D bandwidth (32 MiB; 4 MiB in sanitize mode)
    const uint32_t bw_ctas = sanitize_mode ? 16u : 128u;
    const uint32_t bw_tiles_per_cta = sanitize_mode ? 8u : 8u;  // 128 * 8 * 32 KiB = 32 MiB
    const size_t bw_bytes = static_cast<size_t>(bw_ctas) * bw_tiles_per_cta * kBwTileBytes;
    uint8_t* h_bw_src = nullptr;
    void* d_bw_src = nullptr;
    uint64_t* d_sink = nullptr;
    CK_RT(cudaHostAlloc(&h_bw_src, bw_bytes, cudaHostAllocMapped));
    CK_RT(cudaHostGetDevicePointer(&d_bw_src, h_bw_src, 0));
    CK_RT(cudaMalloc(&d_sink, bw_ctas * sizeof(uint64_t)));
    std::memset(h_bw_src, 0x5A, bw_bytes);

    const int warmup = sanitize_mode ? 0 : 4;
    const int iters = sanitize_mode ? 1 : 24;
    for (int w = 0; w < warmup; ++w) {
        k_tma_host_bw_read<<<bw_ctas, 32>>>(
            static_cast<const uint8_t*>(d_bw_src), d_sink, bw_tiles_per_cta);
    }
    CK_RT(cudaDeviceSynchronize());

    cudaEvent_t ev0, ev1;
    CK_RT(cudaEventCreate(&ev0));
    CK_RT(cudaEventCreate(&ev1));
    CK_RT(cudaEventRecord(ev0));
    for (int it = 0; it < iters; ++it) {
        k_tma_host_bw_read<<<bw_ctas, 32>>>(
            static_cast<const uint8_t*>(d_bw_src), d_sink, bw_tiles_per_cta);
    }
    CK_RT(cudaEventRecord(ev1));
    CK_RT(cudaGetLastError());
    CK_RT(cudaEventSynchronize(ev1));

    float ms = 0.0f;
    CK_RT(cudaEventElapsedTime(&ms, ev0, ev1));
    const double avg_sec = (static_cast<double>(ms) / 1000.0) / static_cast<double>(iters);
    const double gbs = (static_cast<double>(bw_bytes) / avg_sec) / 1e9;
    std::printf("HOST_TMA_BW_GBS: %.2f (size=%.1f MiB, iters=%d, avg_ms=%.3f)\n",
                gbs, static_cast<double>(bw_bytes) / (1024.0 * 1024.0), iters, avg_sec * 1000.0);
    CK_RT(cudaEventDestroy(ev0));
    CK_RT(cudaEventDestroy(ev1));
    CK_RT(cudaFree(d_sink));
    CK_RT(cudaFreeHost(h_bw_src));

    // 3. Bit-exact UBLKRED BF16 & FP32 into Host-Pinned DDR5 RAM (4 CTAs x +1.0 to 2.0 == 6.0)
    constexpr uint32_t kRedElems = 4096u;
    uint16_t* h_bf16 = nullptr;
    void* d_bf16 = nullptr;
    CK_RT(cudaHostAlloc(&h_bf16, kRedElems * sizeof(uint16_t), cudaHostAllocMapped));
    CK_RT(cudaHostGetDevicePointer(&d_bf16, h_bf16, 0));
    const uint16_t bf_two = f32_to_bf16_exact(2.0f);
    const uint16_t bf_six = f32_to_bf16_exact(6.0f);
    for (uint32_t i = 0; i < kRedElems; ++i) {
        h_bf16[i] = bf_two;
    }

    k_ublkred_host_bf16<<<4, 128>>>(static_cast<uint16_t*>(d_bf16), kRedElems);
    CK_RT(cudaGetLastError());
    CK_RT(cudaDeviceSynchronize());

    size_t bf16_diffs = 0;
    for (uint32_t i = 0; i < kRedElems; ++i) {
        if (h_bf16[i] != bf_six) {
            ++bf16_diffs;
        }
    }
    std::printf("UBLKRED_BF16_DIFFS: %zu / %u (sample=%.1f)\n",
                bf16_diffs, kRedElems, bf16_to_f32(h_bf16[0]));
    CK_RT(cudaFreeHost(h_bf16));
    if (bf16_diffs != 0) {
        return 12;
    }

    float* h_f32 = nullptr;
    void* d_f32 = nullptr;
    CK_RT(cudaHostAlloc(&h_f32, kRedElems * sizeof(float), cudaHostAllocMapped));
    CK_RT(cudaHostGetDevicePointer(&d_f32, h_f32, 0));
    for (uint32_t i = 0; i < kRedElems; ++i) {
        h_f32[i] = 2.0f;
    }

    k_ublkred_host_f32<<<4, 128>>>(static_cast<float*>(d_f32), kRedElems);
    CK_RT(cudaGetLastError());
    CK_RT(cudaDeviceSynchronize());

    size_t f32_diffs = 0;
    const float f32_six = 6.0f;
    for (uint32_t i = 0; i < kRedElems; ++i) {
        uint32_t got = 0, want = 0;
        std::memcpy(&got, &h_f32[i], sizeof(uint32_t));
        std::memcpy(&want, &f32_six, sizeof(uint32_t));
        if (got != want) {
            ++f32_diffs;
        }
    }
    std::printf("UBLKRED_F32_DIFFS: %zu / %u (sample=%.1f)\n", f32_diffs, kRedElems, h_f32[0]);
    CK_RT(cudaFreeHost(h_f32));
    if (f32_diffs != 0) {
        return 13;
    }

    std::printf("ALL_SM120_HOST_TMA_TESTS_PASS\n");
    return 0;
}
"""


def find_cuda_toolkit_flags(nvcc_path: str) -> list[str]:
    """Return extra `-I` / `-L` flags when `nvcc` lacks bundled `cuda_runtime.h` / `libcudart`."""
    nvcc_unresolved_root = Path(nvcc_path).parent.parent
    nvcc_resolved_root = Path(nvcc_path).resolve().parent.parent
    flags: list[str] = []
    if (nvcc_unresolved_root / "include" / "cuda_runtime.h").is_file():
        return flags

    inc_dirs: list[Path] = []
    lib_dirs: list[Path] = []
    if (nvcc_resolved_root / "include").is_dir():
        inc_dirs.append(nvcc_resolved_root / "include")
    for pkg in ("nvidia.cu13", "nvidia.cuda_runtime"):
        spec = importlib.util.find_spec(pkg)
        if spec and spec.submodule_search_locations:
            base = Path(list(spec.submodule_search_locations)[0])
            if (base / "include" / "cuda_runtime.h").is_file():
                inc_dirs.append(base / "include")
            if (base / "lib").is_dir():
                lib_dirs.append(base / "lib")
    for env_inc in (os.environ.get("CUDA_INCLUDE_DIR"), "/usr/local/cuda/include"):
        if env_inc and (Path(env_inc) / "cuda_runtime.h").is_file():
            inc_dirs.append(Path(env_inc))
    for env_lib in (os.environ.get("CUDA_LIB_DIR"), "/usr/local/cuda/lib64", "/usr/local/lib"):
        if env_lib and Path(env_lib).is_dir():
            lib_dirs.append(Path(env_lib))

    seen_inc: set[Path] = set()
    for d in inc_dirs:
        if d not in seen_inc:
            seen_inc.add(d)
            flags.append(f"-I{d}")
            if (d / "cccl").is_dir():
                flags.append(f"-I{d / 'cccl'}")
    seen_lib: set[Path] = set()
    for d in lib_dirs:
        if d not in seen_lib:
            seen_lib.add(d)
            flags.append(f"-L{d}")
    return flags


def run_live_gpu_verification(
    *,
    nvcc_bin: str | None = None,
    sanitizer_bin: str | None = None,
    min_bw_gbs: float = 45.0,
    run_memcheck: bool = True,
) -> dict[str, object]:
    """Compile and execute live SM120 Host-RAM TMA 1D + UBLKRED + memcheck verification."""
    nvcc = find_nvcc(nvcc_bin)
    if nvcc is None:
        raise FileNotFoundError("nvcc not found (pass --nvcc or set NVCC env var)")

    with tempfile.TemporaryDirectory(prefix="host_tma_sm120_") as td:
        cu_path = Path(td) / "host_tma_sm120_test.cu"
        bin_path = Path(td) / "host_tma_sm120_test"
        cu_path.write_text(_GPU_TEST_CU, encoding="utf-8")

        compile_cmd = [
            nvcc,
            "-O3",
            "-std=c++17",
            "-arch=sm_120a",
            f"-I{HEADER_PATH.parent}",
            *find_cuda_toolkit_flags(nvcc),
            str(cu_path),
            "-lcuda",
            "-o",
            str(bin_path),
        ]
        comp = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
        if comp.returncode != 0:
            raise RuntimeError(f"nvcc compile failed (rc={comp.returncode}):\n{comp.stderr}\n{comp.stdout}")

        run_proc = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False)
        print(run_proc.stdout, end="")
        if run_proc.stderr:
            print(run_proc.stderr, file=sys.stderr, end="")
        if run_proc.returncode != 0:
            raise RuntimeError(f"SM120 Host-RAM TMA binary failed with rc={run_proc.returncode}")

        m_bw = re.search(r"HOST_TMA_BW_GBS:\s*([0-9.]+)", run_proc.stdout)
        if not m_bw:
            raise RuntimeError("Could not parse HOST_TMA_BW_GBS from GPU test output")
        bw_gbs = float(m_bw.group(1))
        if bw_gbs < min_bw_gbs:
            raise RuntimeError(
                f"Host->GPU TMA 1D bandwidth {bw_gbs:.2f} GB/s below threshold {min_bw_gbs:.2f} GB/s"
            )
        if "ALL_SM120_HOST_TMA_TESTS_PASS" not in run_proc.stdout:
            raise RuntimeError("GPU binary did not report ALL_SM120_HOST_TMA_TESTS_PASS")

        memcheck_status = "skipped"
        if run_memcheck:
            cs = find_compute_sanitizer(sanitizer_bin)
            if cs is None:
                raise FileNotFoundError(
                    "compute-sanitizer not found (pass --compute-sanitizer or set COMPUTE_SANITIZER)"
                )
            cs_cmd = [cs, "--tool", "memcheck", "--error-exitcode", "1", str(bin_path), "--sanitize"]
            cs_proc = subprocess.run(cs_cmd, capture_output=True, text=True, check=False)
            print(cs_proc.stdout, end="")
            if cs_proc.stderr:
                print(cs_proc.stderr, file=sys.stderr, end="")
            if cs_proc.returncode != 0 or "ERROR SUMMARY: 0 errors" not in cs_proc.stdout:
                raise RuntimeError(
                    f"compute-sanitizer memcheck failed (rc={cs_proc.returncode})"
                )
            memcheck_status = "0 errors"

        return {
            "bw_gbs": bw_gbs,
            "memcheck": memcheck_status,
            "nvcc": nvcc,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="CPU unit tests and optional live SM120 GPU verification for host_tma_sm120.cuh."
    )
    parser.add_argument("--gpu", action="store_true", help="Run live SM120 GPU verification & memcheck")
    parser.add_argument("--nvcc", default=None, help="Path to nvcc binary (or set NVCC env var)")
    parser.add_argument(
        "--compute-sanitizer",
        dest="compute_sanitizer",
        default=None,
        help="Path to compute-sanitizer binary (or set COMPUTE_SANITIZER env var)",
    )
    parser.add_argument("--min-bw-gbs", type=float, default=45.0, help="Minimum Host->GPU TMA 1D GB/s")
    parser.add_argument("--skip-memcheck", action="store_true", help="Skip compute-sanitizer pass")
    args, remaining = parser.parse_known_args(argv)

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestHostTmaSm120Cpu)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if not result.wasSuccessful():
        return 1

    if args.gpu:
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if vis == "":
            print("Refusing --gpu with empty CUDA_VISIBLE_DEVICES; export a single SM120 GPU index.", file=sys.stderr)
            return 2
        summary = run_live_gpu_verification(
            nvcc_bin=args.nvcc,
            sanitizer_bin=args.compute_sanitizer,
            min_bw_gbs=args.min_bw_gbs,
            run_memcheck=not args.skip_memcheck,
        )
        print(
            f"SM120_LIVE_SUMMARY: host_tma_bw={summary['bw_gbs']:.2f} GB/s, "
            f"memcheck={summary['memcheck']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
