// SM120 (`sm_120a`) 1-Thread-per-CTA Async Host-Pinned DDR5 RAM TMA 1D & UBLKRED Helper.
//
// Standalone header-only CUDA `sm_120a` helper providing:
//   1. 1-thread-per-CTA async `cp.async.bulk` (`TMA 1D`) Host-Pinned DDR5 RAM <-> SMEM
//      double-buffered pipeline (`tma_host_load_1d`, `tma_host_store_1d`, `HostTmaDoubleBuffer`)
//      using 3-operand hardware-sleeping `mbarrier.try_wait.parity ..., 10000000`.
//      Targeted at GPU-driven fine-grained zero-copy fetches directly from host DDR5 into SMEM
//      (Engram embeddings, Top-K sparse KV blocks, on-demand cold MoE experts) with zero VRAM
//      staging and zero host stream synchronization. Multi-MB bulk KV swaps should still use
//      Copy Engine DMA (`cudaMemcpyAsync`).
//   2. Optional background `cp.reduce.async.bulk` (`UBLKRED`) Host-Pinned RAM atomic reductions
//      (`ublkred_host_add_bf16`, `ublkred_host_add_f32`).
//      NOTE: NOT a replacement for deterministic TP4 `p2p_allreduce_sm120.cu` (lower bandwidth
//      over PCIe P2P and non-deterministic floating-point add order across CTAs); intended for
//      background host / data-parallel gradient accumulation.
//   3. Fail-closed host-side guard (`assert_no_comp_generic_for_pcie_tma`) enforcing
//      `CU_MEM_ALLOCATION_COMP_NONE` (`0`) before any PCIe P2P TMA / `UBLKRED` destination,
//      preventing the silent `CUDA_ERROR_ILLEGAL_ADDRESS (700)` fault caused by remote PCIe
//      access to `CU_MEM_ALLOCATION_COMP_GENERIC = 1` GDDR7 allocations.
//
// Alignment requirements (PTX `cp.async.bulk` 1D / `cp.reduce.async.bulk`):
//   - `smem_*` pointers: 16-byte aligned.
//   - `host_*` pointers (device-mapped pinned RAM from `cudaHostAllocMapped`): 16-byte aligned.
//   - `n_bytes`: positive multiple of 16 bytes.
#pragma once

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace moet_sm120 {

// ---------------------------------------------------------------------------
// Constants & fail-closed host guard (CU_MEM_ALLOCATION_COMP_NONE == 0)
// ---------------------------------------------------------------------------

constexpr unsigned char kCuMemAllocationCompNone = 0u;
constexpr unsigned char kCuMemAllocationCompGeneric = 1u;
constexpr uint32_t kHostTmaAlignBytes = 16u;
constexpr uint32_t kMbarrierSleepHintNs = 10000000u;  // 10 ms hardware sleep hint

inline bool is_pcie_tma_comp_none(unsigned char compression_type) noexcept {
    return compression_type == kCuMemAllocationCompNone;
}

inline bool is_host_tma_1d_aligned(const void* ptr, uint32_t n_bytes) noexcept {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    return (addr != 0u) && ((addr & (kHostTmaAlignBytes - 1u)) == 0u) && (n_bytes > 0u)
        && ((n_bytes & (kHostTmaAlignBytes - 1u)) == 0u);
}

// Fail-closed guard accepting a raw `CUmemAllocationProp::allocFlags.compressionType` byte.
inline void assert_no_comp_generic_for_pcie_tma(
    unsigned char compression_type,
    const char* context = "PCIe TMA/UBLKRED"
) {
    if (!is_pcie_tma_comp_none(compression_type)) {
        char buf[320];
        std::snprintf(
            buf,
            sizeof(buf),
            "host_tma_sm120: REFUSING %s on compressed allocation (compressionType=%u != "
            "CU_MEM_ALLOCATION_COMP_NONE=0); PCIe P2P TMA/UBLKRED to COMP_GENERIC=1 "
            "silently passes mapping then hard-faults CUDA_ERROR_ILLEGAL_ADDRESS (700).",
            context ? context : "PCIe TMA/UBLKRED",
            static_cast<unsigned>(compression_type));
        throw std::runtime_error(buf);
    }
}

#if defined(__cuda_cuda_h__) && defined(CUDA_VERSION)
// Fail-closed CUDA Driver API guard querying a live `CUdeviceptr` before PCIe TMA / UBLKRED.
// Host-pinned (`CU_MEMORYTYPE_HOST`) and standard non-VMM (`cudaMalloc`) pointers are always
// uncompressed (`COMP_NONE`). CUDA VMM allocations are inspected via
// `cuMemRetainAllocationHandle` + `cuMemGetAllocationPropertiesFromHandle` (and released).
inline void assert_no_comp_generic_for_pcie_tma(
    CUdeviceptr ptr,
    const char* context = "PCIe TMA/UBLKRED"
) {
    const char* ctx = context ? context : "PCIe TMA/UBLKRED";
    if (ptr == 0) {
        throw std::runtime_error(std::string("host_tma_sm120: REFUSING ") + ctx + " on null pointer.");
    }
    unsigned int mem_type = 0u;
    const CUresult attr_rc = cuPointerGetAttribute(&mem_type, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, ptr);
    if (attr_rc != CUDA_SUCCESS) {
        char buf[256];
        std::snprintf(
            buf,
            sizeof(buf),
            "host_tma_sm120: REFUSING %s on unrecognized pointer 0x%llx (cuPointerGetAttribute rc=%d).",
            ctx,
            static_cast<unsigned long long>(ptr),
            static_cast<int>(attr_rc));
        throw std::runtime_error(buf);
    }
    if (mem_type == CU_MEMORYTYPE_HOST) {
        return;  // Host-pinned DDR5 RAM never uses GDDR7 COMP_GENERIC.
    }
    if (mem_type != CU_MEMORYTYPE_DEVICE && mem_type != CU_MEMORYTYPE_UNIFIED) {
        char buf[256];
        std::snprintf(
            buf,
            sizeof(buf),
            "host_tma_sm120: REFUSING %s on unsupported memory type %u at 0x%llx.",
            ctx,
            mem_type,
            static_cast<unsigned long long>(ptr));
        throw std::runtime_error(buf);
    }

    CUmemGenericAllocationHandle handle = 0;
    const CUresult retain_rc =
        cuMemRetainAllocationHandle(&handle, reinterpret_cast<void*>(static_cast<uintptr_t>(ptr)));
    if (retain_rc == CUDA_ERROR_INVALID_VALUE) {
        return;  // Non-VMM device allocation (`cudaMalloc`), always CU_MEM_ALLOCATION_COMP_NONE.
    }
    if (retain_rc != CUDA_SUCCESS) {
        char buf[256];
        std::snprintf(
            buf,
            sizeof(buf),
            "host_tma_sm120: REFUSING %s: cuMemRetainAllocationHandle failed (rc=%d) for 0x%llx.",
            ctx,
            static_cast<int>(retain_rc),
            static_cast<unsigned long long>(ptr));
        throw std::runtime_error(buf);
    }

    CUmemAllocationProp prop{};
    const CUresult prop_rc = cuMemGetAllocationPropertiesFromHandle(&prop, handle);
    (void)cuMemRelease(handle);
    if (prop_rc != CUDA_SUCCESS) {
        char buf[256];
        std::snprintf(
            buf,
            sizeof(buf),
            "host_tma_sm120: REFUSING %s: cuMemGetAllocationPropertiesFromHandle failed (rc=%d).",
            ctx,
            static_cast<int>(prop_rc));
        throw std::runtime_error(buf);
    }
    assert_no_comp_generic_for_pcie_tma(prop.allocFlags.compressionType, ctx);
}

inline void assert_no_comp_generic_for_pcie_tma(
    const void* ptr,
    const char* context = "PCIe TMA/UBLKRED"
) {
    assert_no_comp_generic_for_pcie_tma(
        static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(ptr)), context);
}
#endif  // defined(__cuda_cuda_h__) && defined(CUDA_VERSION)

// ---------------------------------------------------------------------------
// Device primitives (`sm_120a` / `sm_90a+` async bulk TMA 1D & UBLKRED)
// ---------------------------------------------------------------------------
#if defined(__CUDACC__)

__device__ __forceinline__ uint32_t smem_u32_addr(const void* smem_ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
}

__device__ __forceinline__ void mbarrier_init(uint64_t* bar, uint32_t arrive_count = 1u) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t bar_addr = smem_u32_addr(bar);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
                 :: "r"(bar_addr), "r"(arrive_count)
                 : "memory");
#else
    (void)bar;
    (void)arrive_count;
#endif
}

__device__ __forceinline__ void mbarrier_invalidate(uint64_t* bar) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t bar_addr = smem_u32_addr(bar);
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(bar_addr) : "memory");
#else
    (void)bar;
#endif
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx(uint64_t* bar, uint32_t tx_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t bar_addr = smem_u32_addr(bar);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(bar_addr), "r"(tx_bytes)
                 : "memory");
#else
    (void)bar;
    (void)tx_bytes;
#endif
}

// 3-operand hardware-sleeping mbarrier wait (eliminates SMEM/SMSP spin contention).
__device__ __forceinline__ void mbarrier_wait_parity(uint64_t* bar, uint32_t parity) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t bar_addr = smem_u32_addr(bar);
    uint32_t complete = 0u;
    while (!complete) {
        asm volatile(
            "{\n"
            "  .reg .pred p;\n"
            "  mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, 10000000;\n"
            "  selp.u32 %0, 1, 0, p;\n"
            "}\n"
            : "=r"(complete)
            : "r"(bar_addr), "r"(parity)
            : "memory");
    }
#else
    (void)bar;
    (void)parity;
#endif
}

// Make CTA generic SMEM stores visible to the async TMA proxy before store / UBLKRED.
__device__ __forceinline__ void fence_proxy_async_shared_cta() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
}

// 1-thread-per-CTA async 1D TMA load: Host-Pinned DDR5 RAM -> SMEM.
// Caller invokes from a single elected thread per CTA (`threadIdx.x == 0`); `mbar` must be
// initialized with `arrive_count = 1`.
__device__ __forceinline__ void tma_host_load_1d(
    void* smem_dst,
    const void* host_src,
    uint32_t n_bytes,
    uint64_t* mbar
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t smem_addr = smem_u32_addr(smem_dst);
    const uint32_t mbar_addr = smem_u32_addr(mbar);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(mbar_addr), "r"(n_bytes)
                 : "memory");
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
        :: "r"(smem_addr), "l"(host_src), "r"(n_bytes), "r"(mbar_addr)
        : "memory");
#else
    (void)smem_dst;
    (void)host_src;
    (void)n_bytes;
    (void)mbar;
#endif
}

// 1-thread-per-CTA async 1D TMA store: SMEM -> Host-Pinned DDR5 RAM.
// Caller must execute `__syncthreads()` + `fence_proxy_async_shared_cta()` before invoking
// from 1 thread per CTA so all generic SMEM writes are visible to the async proxy.
__device__ __forceinline__ void tma_host_store_1d(
    void* host_dst,
    const void* smem_src,
    uint32_t n_bytes
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t smem_addr = smem_u32_addr(smem_src);
    asm volatile(
        "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
        :: "l"(host_dst), "r"(smem_addr), "r"(n_bytes)
        : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
#else
    (void)host_dst;
    (void)smem_src;
    (void)n_bytes;
#endif
}

// Optional background TMA BF16 atomic reduction into Host-Pinned DDR5 RAM (`UBLKRED`).
// NOT a replacement for deterministic TP4 `p2p_allreduce_sm120.cu` (lower bandwidth over
// PCIe P2P and non-deterministic add order); intended for background host/DP gradient sums.
// Caller must execute `__syncthreads()` + `fence_proxy_async_shared_cta()` before invoking
// from 1 thread per CTA.
__device__ __forceinline__ void ublkred_host_add_bf16(
    void* host_dst,
    const void* smem_src,
    uint32_t n_bytes
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t smem_addr = smem_u32_addr(smem_src);
    asm volatile(
        "cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.bf16 [%0], [%1], %2;"
        :: "l"(host_dst), "r"(smem_addr), "r"(n_bytes)
        : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
#else
    (void)host_dst;
    (void)smem_src;
    (void)n_bytes;
#endif
}

// Optional background TMA FP32 atomic reduction into Host-Pinned DDR5 RAM (`UBLKRED`).
// NOT a replacement for deterministic TP4 `p2p_allreduce_sm120.cu` (lower bandwidth over
// PCIe P2P and non-deterministic add order); intended for background host/DP gradient sums.
// Caller must execute `__syncthreads()` + `fence_proxy_async_shared_cta()` before invoking
// from 1 thread per CTA.
__device__ __forceinline__ void ublkred_host_add_f32(
    void* host_dst,
    const void* smem_src,
    uint32_t n_bytes
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t smem_addr = smem_u32_addr(smem_src);
    asm volatile(
        "cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;"
        :: "l"(host_dst), "r"(smem_addr), "r"(n_bytes)
        : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
#else
    (void)host_dst;
    (void)smem_src;
    (void)n_bytes;
#endif
}

template <int kPendingGroups>
__device__ __forceinline__ void tma_bulk_group_wait_prior() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("cp.async.bulk.wait_group %0;" :: "n"(kPendingGroups) : "memory");
#endif
}

template <int kPendingGroups>
__device__ __forceinline__ void tma_bulk_group_wait_read_prior() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("cp.async.bulk.wait_group.read %0;" :: "n"(kPendingGroups) : "memory");
#endif
}

__device__ __forceinline__ void tma_bulk_group_wait_all() {
    tma_bulk_group_wait_prior<0>();
}

__device__ __forceinline__ void tma_bulk_group_wait_read_all() {
    tma_bulk_group_wait_read_prior<0>();
}

// Double-buffered 2-stage Host-Pinned DDR5 RAM <-> SMEM TMA 1D pipeline controller.
// Holds two 16B-aligned SMEM stage pointers and two CTA mbarriers.
struct HostTmaDoubleBuffer {
    uint8_t* stage_buf[2];
    uint64_t* mbar;  // Pointer to 2-element aligned `__shared__ uint64_t mbar[2]`

    __device__ __forceinline__ void init(
        void* smem_stage0,
        void* smem_stage1,
        uint64_t* mbar_pair
    ) {
        stage_buf[0] = static_cast<uint8_t*>(smem_stage0);
        stage_buf[1] = static_cast<uint8_t*>(smem_stage1);
        mbar = mbar_pair;
        if (threadIdx.x == 0) {
            mbarrier_init(&mbar[0], 1u);
            mbarrier_init(&mbar[1], 1u);
        }
        __syncthreads();
    }

    __device__ __forceinline__ void issue_load(int stage, const void* host_src, uint32_t n_bytes) {
        if (threadIdx.x == 0) {
            tma_host_load_1d(stage_buf[stage & 1], host_src, n_bytes, &mbar[stage & 1]);
        }
    }

    __device__ __forceinline__ void wait_load(int stage, uint32_t parity) {
        mbarrier_wait_parity(&mbar[stage & 1], parity & 1u);
    }

    __device__ __forceinline__ void issue_store(int stage, void* host_dst, uint32_t n_bytes) {
        __syncthreads();
        fence_proxy_async_shared_cta();
        if (threadIdx.x == 0) {
            tma_host_store_1d(host_dst, stage_buf[stage & 1], n_bytes);
        }
    }

    __device__ __forceinline__ void finalize() {
        __syncthreads();
        if (threadIdx.x == 0) {
            tma_bulk_group_wait_all();
            mbarrier_invalidate(&mbar[0]);
            mbarrier_invalidate(&mbar[1]);
        }
        __syncthreads();
    }
};

#endif  // defined(__CUDACC__)

}  // namespace moet_sm120
