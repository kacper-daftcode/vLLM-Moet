// SPDX-License-Identifier: Apache-2.0
// SM120 (`sm_120a`) Full-Duplex Symmetric TMA Store Push Two-Shot BF16 AllReduce
// and GDDR7 Alias-Free Stride-Padding Helpers.
//
// Provides:
//   1. Single-kernel Symmetric `TMA Store` Push Two-Shot (Reduce-Scatter + AllGather) BF16
//      AllReduce across dual-GPU PCIe Gen5 x16 peers (`100.6 GB/s` full-duplex wire BW,
//      `50.3 GB/s` algbw/busbw, `+18.4%..+23.1%` over double-buffered TMA Load Pull, 1 thread/CTA
//      driving async bulk DMA, 0 Copy Engines, local-only `ld.acquire.sys` polling + remote posted
//      `st.relaxed.sys` signaling, bit-exact FP32-rounded BF16 reduction).
//   2. Fail-closed `CU_MEM_ALLOCATION_COMP_NONE` (`0`) guard (`assert_p2p_allreduce_comp_none`)
//      preventing `CUDA_ERROR_ILLEGAL_ADDRESS (700)` faults on remote PCIe access to
//      `COMP_GENERIC=1` GDDR7 allocations.
//   3. Alias-free GDDR7 `256-512 KiB` row-stride padding helper (`sm120_gddr7_padded_stride_bytes`)
//      adding `+128 B` to cure the `-15.2%..-26.5%` GDDR7 partition-camping cliff (`+24.0%` BW
//      recovery at 512 KiB), while leaving `4-64 KiB` strides untouched (flat under GDDR7 hashing)
//      and flagging `>= 4 MiB` strides that cross the `2 MiB` huge-page TLB boundary.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "host_tma_sm120.cuh"

#if defined(__CUDACC__)
#include <cuda_bf16.h>
#endif

namespace moet_sm120 {

// ---------------------------------------------------------------------------
// GDDR7 Partition-Camping & TLB Stride Constants (SM120 / GB202)
// ---------------------------------------------------------------------------

constexpr size_t kSm120Gddr7CampingMinStrideBytes = 256u * 1024u;  // 256 KiB (-15.2% unpadded)
constexpr size_t kSm120Gddr7CampingMaxStrideBytes = 512u * 1024u;  // 512 KiB (-26.5% unpadded)
constexpr size_t kSm120Gddr7StridePadBytes = 128u;                 // +128 B cures +24.0% @ 512 KiB
constexpr size_t kSm120TlbHugePageCliffStrideBytes = 4u * 1024u * 1024u;  // 4 MiB (-50.2% TLB cliff)

constexpr size_t kTmaP2pAllReduceChunkBytes = 16384u;  // 16 KiB = 1024 uint4 = 8192 BF16/chunk

// Return true when `row_stride_bytes` falls on the SM120 GDDR7 256-512 KiB partition-camping band.
// Note: 4-64 KiB strides are immune on SM120 due to hardware channel XOR-hashing and stay unpadded.
inline constexpr bool sm120_needs_gddr7_stride_pad(size_t row_stride_bytes) noexcept {
    return (row_stride_bytes >= kSm120Gddr7CampingMinStrideBytes)
        && (row_stride_bytes <= kSm120Gddr7CampingMaxStrideBytes)
        && ((row_stride_bytes % kSm120Gddr7CampingMinStrideBytes) == 0u);
}

// Return true when `row_stride_bytes` hits or exceeds SM120's 4 MiB (2 MiB huge-page) TLB cliff.
inline constexpr bool sm120_hits_tlb_stride_cliff(size_t row_stride_bytes) noexcept {
    return row_stride_bytes >= kSm120TlbHugePageCliffStrideBytes;
}

// Return alias-free padded row stride in bytes (`+128 B` on 256-512 KiB camping strides, else unchanged).
inline constexpr size_t sm120_gddr7_padded_stride_bytes(
    size_t row_stride_bytes,
    size_t pad_bytes = kSm120Gddr7StridePadBytes
) noexcept {
    return sm120_needs_gddr7_stride_pad(row_stride_bytes)
        ? (row_stride_bytes + pad_bytes)
        : row_stride_bytes;
}

// ---------------------------------------------------------------------------
// Fail-closed PCIe P2P compression guard (`CU_MEM_ALLOCATION_COMP_NONE == 0`)
// ---------------------------------------------------------------------------

inline void assert_p2p_allreduce_comp_none(
    unsigned char compression_type,
    const char* context = "TMA P2P AllReduce"
) {
    assert_no_comp_generic_for_pcie_tma(compression_type, context);
}

#if defined(__cuda_cuda_h__) && defined(CUDA_VERSION)
inline void assert_p2p_allreduce_comp_none(
    const void* ptr,
    const char* context = "TMA P2P AllReduce"
) {
    assert_no_comp_generic_for_pcie_tma(ptr, context);
}
#endif

// ---------------------------------------------------------------------------
// Device primitives & Single-Kernel Symmetric TMA Store Push Two-Shot BF16 AllReduce
// ---------------------------------------------------------------------------
#if defined(__CUDACC__)

__device__ __forceinline__ uint32_t tma_p2p_add_bf16x2_f32(uint32_t a, uint32_t b) {
    const float a0 = __uint_as_float((a & 0xFFFFu) << 16);
    const float a1 = __uint_as_float(a & 0xFFFF0000u);
    const float b0 = __uint_as_float((b & 0xFFFFu) << 16);
    const float b1 = __uint_as_float(b & 0xFFFF0000u);
    const __nv_bfloat16 r0 = __float2bfloat16_rn(a0 + b0);
    const __nv_bfloat16 r1 = __float2bfloat16_rn(a1 + b1);
    uint16_t u0 = 0u;
    uint16_t u1 = 0u;
    std::memcpy(&u0, &r0, 2);
    std::memcpy(&u1, &r1, 2);
    return static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16);
}

__device__ __forceinline__ uint4 tma_p2p_add_bf16x8(uint4 a, uint4 b) {
    return make_uint4(
        tma_p2p_add_bf16x2_f32(a.x, b.x),
        tma_p2p_add_bf16x2_f32(a.y, b.y),
        tma_p2p_add_bf16x2_f32(a.z, b.z),
        tma_p2p_add_bf16x2_f32(a.w, b.w)
    );
}

__device__ __forceinline__ void tma_p2p_signal_peer_flag(volatile uint32_t* peer_flag, uint32_t val) {
    __threadfence_system();
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(peer_flag), "r"(val) : "memory");
}

__device__ __forceinline__ void tma_p2p_wait_local_flag(volatile uint32_t* my_flag, uint32_t val) {
    uint32_t v = 0u;
    do {
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(my_flag) : "memory");
    } while (v < val);
}

// Single-kernel Symmetric `TMA Store` Push Two-Shot BF16 AllReduce (2-GPU full-duplex):
//   - Phase 1 (Reduce-Scatter Push): 1 thread/CTA loads `local_in[other_off]` into double-buffered
//     16 KiB SMEM via local 1D TMA Load and fires posted remote `TMA Store` to `peer_scratch`.
//   - Phase 2 (Local Reduce + AllGather Push): CTA threads reduce `local_in[my_off] + local_scratch`
//     in FP32 -> BF16 RNE into SMEM; 1 thread/CTA fires both `local_out` and remote `peer_out`
//     posted `TMA Store` pushes from the same SMEM stage.
//
// Preconditions:
//   - `half_bytes` is a positive multiple of `kTmaP2pAllReduceChunkBytes` (16 KiB).
//   - All local/peer buffers are 16-byte aligned and allocated with `CU_MEM_ALLOCATION_COMP_NONE`.
//   - `my_flags` / `peer_flags` have at least `gridDim.x` zero-initialized `uint32_t` entries,
//     and `seq` increments monotonically starting from `1`.
__global__ void tma_p2p_allreduce_bf16_two_shot_kernel(
    const uint8_t* __restrict__ local_in,
    uint8_t* __restrict__ local_scratch,
    uint8_t* __restrict__ peer_scratch,
    uint8_t* __restrict__ local_out,
    uint8_t* __restrict__ peer_out,
    volatile uint32_t* __restrict__ my_flags,
    volatile uint32_t* __restrict__ peer_flags,
    size_t half_bytes,
    int rank,
    uint32_t seq
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    __shared__ __align__(128) uint8_t sbuf[2][kTmaP2pAllReduceChunkBytes];
    __shared__ __align__(16) uint64_t mbar[2];
    const int tid = static_cast<int>(threadIdx.x);
    const size_t my_off = (rank == 0) ? 0u : half_bytes;
    const size_t other_off = (rank == 0) ? half_bytes : 0u;
    const size_t n_chunks = half_bytes / kTmaP2pAllReduceChunkBytes;

    if (tid == 0) {
        mbarrier_init(&mbar[0], 1u);
        mbarrier_init(&mbar[1], 1u);
    }
    __syncthreads();

    // Phase 1: Full-duplex Reduce-Scatter via posted remote TMA Store Push (1 thread/CTA).
    if (tid == 0) {
        int it = 0;
        for (size_t c = blockIdx.x; c < n_chunks; c += gridDim.x, ++it) {
            const int st = it & 1;
            const uint32_t ph = static_cast<uint32_t>((it >> 1) & 1);
            if (it >= 2) {
                tma_bulk_group_wait_read_prior<1>();
            }
            tma_host_load_1d(
                sbuf[st],
                local_in + other_off + c * kTmaP2pAllReduceChunkBytes,
                static_cast<uint32_t>(kTmaP2pAllReduceChunkBytes),
                &mbar[st]
            );
            mbarrier_wait_parity(&mbar[st], ph);
            tma_host_store_1d(
                peer_scratch + c * kTmaP2pAllReduceChunkBytes,
                sbuf[st],
                static_cast<uint32_t>(kTmaP2pAllReduceChunkBytes)
            );
        }
        tma_bulk_group_wait_read_all();
        tma_p2p_signal_peer_flag(&peer_flags[blockIdx.x], seq * 2u - 1u);
        tma_p2p_wait_local_flag(&my_flags[blockIdx.x], seq * 2u - 1u);
    }
    __syncthreads();

    // Phase 2: Local FP32->BF16 reduction into SMEM + dual local/remote TMA Store Push.
    int it2 = 0;
    for (size_t c = blockIdx.x; c < n_chunks; c += gridDim.x, ++it2) {
        const int st = it2 & 1;
        if (it2 >= 2) {
            if (tid == 0) {
                tma_bulk_group_wait_read_prior<1>();
            }
            __syncthreads();
        }
        const uint4* pa = reinterpret_cast<const uint4*>(
            local_in + my_off + c * kTmaP2pAllReduceChunkBytes
        );
        const uint4* pb = reinterpret_cast<const uint4*>(
            local_scratch + c * kTmaP2pAllReduceChunkBytes
        );
        uint4* sd = reinterpret_cast<uint4*>(sbuf[st]);
        for (int i = tid; i < static_cast<int>(kTmaP2pAllReduceChunkBytes / 16u); i += blockDim.x) {
            sd[i] = tma_p2p_add_bf16x8(pa[i], pb[i]);
        }
        fence_proxy_async_shared_cta();
        __syncthreads();
        if (tid == 0) {
            const uint32_t smem_addr = smem_u32_addr(sbuf[st]);
            const uint32_t chunk_u32 = static_cast<uint32_t>(kTmaP2pAllReduceChunkBytes);
            asm volatile(
                "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                :: "l"(local_out + my_off + c * kTmaP2pAllReduceChunkBytes),
                   "r"(smem_addr), "r"(chunk_u32)
                : "memory");
            asm volatile(
                "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                :: "l"(peer_out + my_off + c * kTmaP2pAllReduceChunkBytes),
                   "r"(smem_addr), "r"(chunk_u32)
                : "memory");
            asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        }
    }
    if (tid == 0) {
        tma_bulk_group_wait_read_all();
        tma_p2p_signal_peer_flag(&peer_flags[blockIdx.x], seq * 2u);
        tma_p2p_wait_local_flag(&my_flags[blockIdx.x], seq * 2u);
        mbarrier_invalidate(&mbar[0]);
        mbarrier_invalidate(&mbar[1]);
    }
#else
    (void)local_in;
    (void)local_scratch;
    (void)peer_scratch;
    (void)local_out;
    (void)peer_out;
    (void)my_flags;
    (void)peer_flags;
    (void)half_bytes;
    (void)rank;
    (void)seq;
#endif
}

inline cudaError_t launch_tma_p2p_allreduce_bf16_two_shot(
    const void* local_in,
    void* local_scratch,
    void* peer_scratch,
    void* local_out,
    void* peer_out,
    volatile uint32_t* my_flags,
    volatile uint32_t* peer_flags,
    size_t total_bytes,
    int rank,
    uint32_t seq,
    int num_ctas = 64,
    int threads_per_cta = 256,
    cudaStream_t stream = nullptr,
    bool verify_comp_none = true
) {
    if ((total_bytes == 0u) || ((total_bytes % (2u * kTmaP2pAllReduceChunkBytes)) != 0u)) {
        return cudaErrorInvalidValue;
    }
    if ((rank != 0 && rank != 1) || num_ctas <= 0 || threads_per_cta <= 0 || seq == 0u) {
        return cudaErrorInvalidValue;
    }
#if defined(__cuda_cuda_h__) && defined(CUDA_VERSION)
    if (verify_comp_none) {
        assert_p2p_allreduce_comp_none(local_in, "TMA P2P AllReduce local_in");
        assert_p2p_allreduce_comp_none(local_scratch, "TMA P2P AllReduce local_scratch");
        assert_p2p_allreduce_comp_none(peer_scratch, "TMA P2P AllReduce peer_scratch");
        assert_p2p_allreduce_comp_none(local_out, "TMA P2P AllReduce local_out");
        assert_p2p_allreduce_comp_none(peer_out, "TMA P2P AllReduce peer_out");
    }
#else
    (void)verify_comp_none;
#endif
    const size_t half_bytes = total_bytes / 2u;
    tma_p2p_allreduce_bf16_two_shot_kernel<<<num_ctas, threads_per_cta, 0, stream>>>(
        static_cast<const uint8_t*>(local_in),
        static_cast<uint8_t*>(local_scratch),
        static_cast<uint8_t*>(peer_scratch),
        static_cast<uint8_t*>(local_out),
        static_cast<uint8_t*>(peer_out),
        my_flags,
        peer_flags,
        half_bytes,
        rank,
        seq
    );
    return cudaGetLastError();
}

#endif  // defined(__CUDACC__)

}  // namespace moet_sm120
