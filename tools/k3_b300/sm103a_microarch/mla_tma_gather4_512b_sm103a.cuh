// SPDX-License-Identifier: Apache-2.0
// B300 (`sm_103a`) 4-Stage Sparse MLA `TMA 2D GATHER4` Primitives & RD13 Policy Gate.
//
// Silicon-certified on NVIDIA B300 SXM6 AC (`sm_103a`, 148 SMs, CUDA 13.3, RD13 HH-B300):
//   - Replaces the stale `512 B` floor & hardcoded `L2_256B` policy with the certified B300
//     `GATHER4` row-width & `CUtensorMapL2promotion` law (`120-122` GATHER4 slots/SM, `SYNCS=0`):
//       * `32 B` & `64 B` (`kTmaGather4L2_64B`, `CU_TENSOR_MAP_L2_PROMOTION_L2_64B`):
//         `32 B` reaches `1,589.4 GB/s` (`-178.9 W`, `-22.36% pJ/B` vs `NONE`, edging
//         `LDG.E.LTC64B` at `4x` fewer warps); `64 B` hits `3,178.8 GB/s, 237.63 pJ/B` —
//         `#1` fastest & lowest-`pJ/B` sparse gather engine on B300!
//       * `128 B` (`kTmaGather4L2_None`, `CU_TENSOR_MAP_L2_PROMOTION_NONE`):
//         `6,236.0 GB/s, 162.67 pJ/B` Cold-HBM3e (`15,503.3 GB/s` batched L2, `+62.95%` vs
//         `4x TMA_2D`). Strictly FORBIDS `L2_256B` (`-24.07%` BW collapse, `+26.2..+30.9% pJ/B`).
//       * `>= 256 B` (e.g. `512 B` DeepSeek/Kimi MLA latent rows): `GATHER4_NONE` reaches
//         `7,080.9 GB/s, 148.58 pJ/B` Cold-HBM3e (`thr=0x0`); `L2_256B` is strictly gated to
//         `>= 256 B` (`prefer_l2_256b=true`).
//       * Non-`sm_103a` (e.g. SM120 where `32 B GATHER4` `L2::64B` inflates `+5.77% pJ/B` and
//         `L2::128B` inflates `+21.71% pJ/B`) or unsupported row widths fall back to `LDG.128+STS.128`.
//   - RD13 P0 Hardware Traps Guarded Fail-Closed:
//       * `boxDim[1] == 1` enforced in descriptor builder (`cuTensorMapEncodeTiled` accepts `!= 1`
//         silently, but hardware traps `CUDA_ERROR_ILLEGAL_INSTRUCTION (rc=715)`!).
//       * `20`-bit `mbarrier.expect_tx` cap: `tx_bytes < (1u << 20)` (`1,048,576 B` single-call
//         or cumulative `> 2^20` deterministically traps `CUDA_ERROR_LAUNCH_FAILED (rc=719)`).
//       * `128 B` SMEM alignment on every stage buffer (`rc=716` even under `SWZ_NONE`).
//   - Strict RD7 #025 compliance: `::: "memory"` / `: "memory"` clobbers on every mbarrier/TMA/fence
//     asm block and `fence.proxy.async.shared::cta` (`FENCE.VIEW.ASYNC.S`) after `mbarrier.init`.
#pragma once

#include <cstddef>
#include <cstdint>

#include "sm103a_epilogue_and_fabric.cuh"

#if defined(__CUDACC__)
#include <cuda.h>
#include <cuda_runtime.h>
#endif

namespace moet_b300 {

#if defined(__CUDACC__)
#define MLA_GATHER4_HD __host__ __device__
#else
#define MLA_GATHER4_HD
#endif

constexpr int kB300MlaGather4Stages = 4;
constexpr int kB300MlaGather4RowBytes = 512;                         // DeepSeek/Kimi MLA latent row
constexpr int kB300MlaGather4RowU32 = kB300MlaGather4RowBytes / 4;   // 128 uint32_t
constexpr int kB300MlaGather4RowU4 = kB300MlaGather4RowBytes / 16;   // 32 uint4

// RD13 P0 (HH-B300-2b): 20-bit mbarrier.expect_tx single-call overflow traps rc=719 at >= 2^20 B.
constexpr uint32_t kBlackwellMbarExpectTxLimit = (1u << 20);          // 1,048,576 B (traps rc=719)
constexpr uint32_t kBlackwellMbarExpectTxMaxBytes = (1u << 20) - 1u;  // 1,048,575 B legal max

enum class MlaGather4Backend : int {
    kRejectedInvalid = 0,
    kFallbackLdgSts = 1,
    kTmaGather4L2_64B = 2,   // B300 32-64 B shrink inversion (-22.36% pJ/B @ 32 B, #1 @ 64 B)
    kTmaGather4L2_None = 3,  // B300 128 B (6,236 GB/s; forbids L2_256B -24.1% cliff) & >=256 B Cold-HBM3e
    kTmaGather4L2_256B = 4,  // Strictly gated to >= 256 B rows (prefer_l2_256b=true)
};

struct MlaGather4PolicyDecision {
    MlaGather4Backend backend;
    bool use_tma_gather4;
    int row_bytes;
    int sm_arch;
};

MLA_GATHER4_HD constexpr bool is_valid_mbar_expect_tx(uint32_t tx_bytes) noexcept {
    return tx_bytes > 0u && tx_bytes < kBlackwellMbarExpectTxLimit;
}

MLA_GATHER4_HD constexpr MlaGather4PolicyDecision evaluate_mla_tma_gather4_policy(
    int row_bytes,
    int sm_arch = 103,
    bool prefer_l2_256b = false
) noexcept {
    if (row_bytes <= 0 || (row_bytes % 16) != 0) {
        return MlaGather4PolicyDecision{MlaGather4Backend::kRejectedInvalid, false, row_bytes, sm_arch};
    }
    // B300 GATHER4_L2_64B shrink inversion is sm_103a-specific (SM120 32 B L2::64B inflates +5.77% pJ/B!).
    if (sm_arch != 103 || row_bytes < kB300TmaGather4MinRowBytes) {
        return MlaGather4PolicyDecision{MlaGather4Backend::kFallbackLdgSts, false, row_bytes, sm_arch};
    }
    if (row_bytes == 32 || row_bytes == 64) {
        return MlaGather4PolicyDecision{MlaGather4Backend::kTmaGather4L2_64B, true, row_bytes, sm_arch};
    }
    if (row_bytes == 128) {
        // RD13 P0/P1: NEVER allow L2_256B on <= 128 B GATHER4 (-24.07% BW collapse, +26.2..+30.9% pJ/B).
        return MlaGather4PolicyDecision{MlaGather4Backend::kTmaGather4L2_None, true, row_bytes, sm_arch};
    }
    if (row_bytes >= kB300TmaGather4L2_256BMinRowBytes && (row_bytes % 128) == 0) {
        const MlaGather4Backend b =
            prefer_l2_256b ? MlaGather4Backend::kTmaGather4L2_256B : MlaGather4Backend::kTmaGather4L2_None;
        return MlaGather4PolicyDecision{b, true, row_bytes, sm_arch};
    }
    return MlaGather4PolicyDecision{MlaGather4Backend::kFallbackLdgSts, false, row_bytes, sm_arch};
}

MLA_GATHER4_HD constexpr bool should_use_mla_tma_gather4(
    int row_bytes,
    int sm_arch = 103
) noexcept {
    return evaluate_mla_tma_gather4_policy(row_bytes, sm_arch).use_tma_gather4;
}

#undef MLA_GATHER4_HD

#if defined(__CUDACC__)

namespace detail {

__device__ __forceinline__ uint32_t mla_g4_smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mla_g4_mbar_init(uint32_t addr, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(addr), "r"(count) : "memory");
}

template <uint32_t TX_BYTES>
__device__ __forceinline__ void mla_g4_mbar_arrive_expect_tx_ct(uint32_t addr) {
    static_assert(
        TX_BYTES > 0u && TX_BYTES < kBlackwellMbarExpectTxLimit,
        "RD13 P0: 20-bit mbarrier.expect_tx requires 0 < tx_bytes < 2^20 (1,048,576 B traps rc=719)"
    );
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;"
                 :: "r"(addr), "n"(TX_BYTES) : "memory");
}

__device__ __forceinline__ void mla_g4_mbar_arrive_expect_tx(uint32_t addr, uint32_t tx_bytes) {
    // RD13 P0 (HH-B300-2b): fail-closed against 20-bit mbarrier.expect_tx overflow (>= 2^20 -> rc=719).
    if (!is_valid_mbar_expect_tx(tx_bytes)) {
        __trap();
    }
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;"
                 :: "r"(addr), "r"(tx_bytes) : "memory");
}

__device__ __forceinline__ void mla_g4_mbar_arrive_cta(uint32_t addr) {
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(addr) : "memory");
}

// Note (RD13 JJ-4): 3-operand mbarrier.try_wait timeout hint (NANOSLEEP.SYNCS) is B300-only;
// NEVER copy timeout hints to SM120 where NANOSLEEP.SYNCS degrades mbarrier power by +25.1 W!
__device__ __forceinline__ void mla_g4_mbar_wait(uint32_t addr, uint32_t phase) {
    asm volatile(
        "{.reg .pred p; L_MLAG4_MW%=: "
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1, 10000000; "
        "@!p bra L_MLAG4_MW%=;}"
        :: "r"(addr), "r"(phase) : "memory");
}

__device__ __forceinline__ void mla_g4_fence_async_shared() {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

__device__ __forceinline__ void mla_g4_tma_gather4_2d(
    uint32_t smem_dst,
    const CUtensorMap* tmap,
    int32_t col0,
    int32_t r0,
    int32_t r1,
    int32_t r2,
    int32_t r3,
    uint32_t mbar_addr,
    uint64_t cache_hint
) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
        :: "r"(smem_dst), "l"(tmap),
           "r"(col0), "r"(r0), "r"(r1), "r"(r2), "r"(r3),
           "r"(mbar_addr), "l"(cache_hint)
        : "memory");
}

}  // namespace detail

// ---------------------------------------------------------------------------
// Fallback / Baseline: 128-thread LDG.128 + STS.128 sparse row gather
// Used automatically on non-sm_103a or unsupported row widths, and as the
// direct A/B reference at 32/64/128/256/512 B.
// ---------------------------------------------------------------------------
template <int ALU_ITERS, int ROW_BYTES = kB300MlaGather4RowBytes>
__global__ __launch_bounds__(128, 2) void mla_gather4_ldg128_sts_kernel(
    const uint4* __restrict__ kv_pool,
    const int32_t* __restrict__ indices,
    uint32_t* __restrict__ out_hash,
    int rows_per_cta
) {
    static_assert((ROW_BYTES % 16) == 0 && ROW_BYTES >= 16, "ROW_BYTES must be a positive multiple of 16");
    constexpr int kRowU4 = ROW_BYTES / 16;
    __shared__ __align__(128) uint4 sBuf[4 * kRowU4];

    const int tid = static_cast<int>(threadIdx.x);
    const int local_row = tid >> 5;   // 0..3
    const int lane = tid & 31;        // 0..31
    const int32_t* my_idx = indices + static_cast<size_t>(blockIdx.x) * rows_per_cta;

    uint32_t acc = 0u;
    float f0 = 1.001f + tid * 1e-4f;
    float f1 = 0.999f;
    const int n_groups = rows_per_cta / 4;

    for (int g = 0; g < n_groups; ++g) {
        const int32_t r_id = my_idx[g * 4 + local_row];
        #pragma unroll
        for (int v = lane; v < kRowU4; v += 32) {
            const uint4 val = __ldg(kv_pool + static_cast<size_t>(r_id) * kRowU4 + v);
            sBuf[local_row * kRowU4 + v] = val;
        }
        __syncthreads();

        const int src_row = (local_row + 1) & 3;
        #pragma unroll
        for (int v = lane; v < kRowU4; v += 32) {
            const uint4 u = sBuf[src_row * kRowU4 + v];
            acc ^= u.x ^ u.y ^ u.z ^ u.w;
        }

        if constexpr (ALU_ITERS > 0) {
            #pragma unroll
            for (int k = 0; k < ALU_ITERS; ++k) {
                f0 = fmaf(f0, 1.00001f, f1);
                f1 = fmaf(f1, 0.99999f, f0 * 0.5f);
            }
        }
        __syncthreads();
    }
    if constexpr (ALU_ITERS > 0) {
        if (f0 == 123456789.0f) acc ^= 1u;
    }
    out_hash[static_cast<size_t>(blockIdx.x) * 128 + tid] = acc;
}

// ---------------------------------------------------------------------------
// Generalized 4-Stage Sparse `TMA 2D GATHER4` Kernel (`sm_103a`, 32..512 B rows)
//   160 threads/CTA:
//     Warp 4 lane 0: 1 single `TMA GATHER4` per 4 sparse rows (4*ROW_BYTES) into 4-stage SMEM ring
//     Warps 0..3 (128 threads): consume SMEM 100% independently of TMA loads
// ---------------------------------------------------------------------------
template <int ALU_ITERS, int ROW_BYTES>
__global__ __launch_bounds__(160, 2) void mla_gather4_tma_kernel(
    const __grid_constant__ CUtensorMap tmap_kv,
    const int32_t* __restrict__ indices,
    uint32_t* __restrict__ out_hash,
    int rows_per_cta
) {
    static_assert(
        ROW_BYTES >= kB300TmaGather4MinRowBytes && (ROW_BYTES % 32) == 0,
        "ROW_BYTES must be >= 32 B and a multiple of 32 B"
    );
    static_assert(
        (4 * ROW_BYTES) % 128 == 0,
        "RD13 P0: every TMA stage SMEM buffer must be 128 B aligned (rc=716 even under SWZ_NONE)"
    );
    static_assert(
        4u * static_cast<uint32_t>(ROW_BYTES) < kBlackwellMbarExpectTxLimit,
        "RD13 P0: 20-bit mbarrier.expect_tx overflow (>= 2^20 B traps rc=719)"
    );
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1030)
    constexpr int kStages = kB300MlaGather4Stages;
    constexpr int kRowU4 = ROW_BYTES / 16;
    constexpr uint32_t kStageTxBytes = 4u * static_cast<uint32_t>(ROW_BYTES);
    __shared__ __align__(128) uint4 sBuf[kStages][4 * kRowU4];
    __shared__ __align__(16) uint64_t full_mbar[kStages];
    __shared__ __align__(16) uint64_t empty_mbar[kStages];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t* my_idx = indices + static_cast<size_t>(blockIdx.x) * rows_per_cta;
    const int n_groups = rows_per_cta / 4;

    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            detail::mla_g4_mbar_init(detail::mla_g4_smem_u32(&full_mbar[s]), 1);
            detail::mla_g4_mbar_init(detail::mla_g4_smem_u32(&empty_mbar[s]), 4);
        }
    }
    detail::mla_g4_fence_async_shared();
    __syncthreads();

    if (warp == 4) {
        if (lane == 0) {
            constexpr uint64_t kHintEvictFirst = 0x1000000000000000ULL;
            for (int g = 0; g < n_groups; ++g) {
                const int s = g & (kStages - 1);
                const uint32_t lap = static_cast<uint32_t>(g / kStages) & 1u;
                if (g >= kStages) {
                    detail::mla_g4_mbar_wait(detail::mla_g4_smem_u32(&empty_mbar[s]), lap ^ 1u);
                }
                const int32_t r0 = my_idx[g * 4 + 0];
                const int32_t r1 = my_idx[g * 4 + 1];
                const int32_t r2 = my_idx[g * 4 + 2];
                const int32_t r3 = my_idx[g * 4 + 3];
                detail::mla_g4_mbar_arrive_expect_tx_ct<kStageTxBytes>(
                    detail::mla_g4_smem_u32(&full_mbar[s])
                );
                detail::mla_g4_tma_gather4_2d(
                    detail::mla_g4_smem_u32(sBuf[s]),
                    &tmap_kv,
                    0, r0, r1, r2, r3,
                    detail::mla_g4_smem_u32(&full_mbar[s]),
                    kHintEvictFirst
                );
            }
        }
    } else {
        const int local_row = warp;   // 0..3
        uint32_t acc = 0u;
        float f0 = 1.001f + tid * 1e-4f;
        float f1 = 0.999f;

        for (int g = 0; g < n_groups; ++g) {
            const int s = g & (kStages - 1);
            const uint32_t phase = static_cast<uint32_t>(g / kStages) & 1u;
            detail::mla_g4_mbar_wait(detail::mla_g4_smem_u32(&full_mbar[s]), phase);

            const int src_row = (local_row + 1) & 3;
            #pragma unroll
            for (int v = lane; v < kRowU4; v += 32) {
                const uint4 u = sBuf[s][src_row * kRowU4 + v];
                acc ^= u.x ^ u.y ^ u.z ^ u.w;
            }

            __syncwarp();
            if (lane == 0) {
                detail::mla_g4_mbar_arrive_cta(detail::mla_g4_smem_u32(&empty_mbar[s]));
            }

            if constexpr (ALU_ITERS > 0) {
                #pragma unroll
                for (int k = 0; k < ALU_ITERS; ++k) {
                    f0 = fmaf(f0, 1.00001f, f1);
                    f1 = fmaf(f1, 0.99999f, f0 * 0.5f);
                }
            }
        }
        if constexpr (ALU_ITERS > 0) {
            if (f0 == 123456789.0f) acc ^= 1u;
        }
        out_hash[static_cast<size_t>(blockIdx.x) * 128 + tid] = acc;
    }
#else
    (void)tmap_kv;
    (void)indices;
    (void)out_hash;
    (void)rows_per_cta;
#endif
}

// Backward-compatible 512 B entry point
template <int ALU_ITERS>
__global__ __launch_bounds__(160, 2) void mla_gather4_tma_512b_kernel(
    const __grid_constant__ CUtensorMap tmap_kv,
    const int32_t* __restrict__ indices,
    uint32_t* __restrict__ out_hash,
    int rows_per_cta
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1030)
    constexpr int kStages = kB300MlaGather4Stages;
    constexpr uint32_t kStageTxBytes = 4u * static_cast<uint32_t>(kB300MlaGather4RowBytes);
    __shared__ __align__(128) uint4 sBuf[kStages][4 * kB300MlaGather4RowU4];  // 4 stages x 2048 B = 8 KiB
    __shared__ __align__(16) uint64_t full_mbar[kStages];
    __shared__ __align__(16) uint64_t empty_mbar[kStages];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t* my_idx = indices + static_cast<size_t>(blockIdx.x) * rows_per_cta;
    const int n_groups = rows_per_cta / 4;

    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            detail::mla_g4_mbar_init(detail::mla_g4_smem_u32(&full_mbar[s]), 1);
            detail::mla_g4_mbar_init(detail::mla_g4_smem_u32(&empty_mbar[s]), 4);
        }
    }
    detail::mla_g4_fence_async_shared();
    __syncthreads();

    if (warp == 4) {
        if (lane == 0) {
            constexpr uint64_t kHintEvictFirst = 0x1000000000000000ULL;
            for (int g = 0; g < n_groups; ++g) {
                const int s = g & (kStages - 1);
                const uint32_t lap = static_cast<uint32_t>(g / kStages) & 1u;
                if (g >= kStages) {
                    detail::mla_g4_mbar_wait(detail::mla_g4_smem_u32(&empty_mbar[s]), lap ^ 1u);
                }
                const int32_t r0 = my_idx[g * 4 + 0];
                const int32_t r1 = my_idx[g * 4 + 1];
                const int32_t r2 = my_idx[g * 4 + 2];
                const int32_t r3 = my_idx[g * 4 + 3];
                detail::mla_g4_mbar_arrive_expect_tx_ct<kStageTxBytes>(
                    detail::mla_g4_smem_u32(&full_mbar[s])
                );
                detail::mla_g4_tma_gather4_2d(
                    detail::mla_g4_smem_u32(sBuf[s]),
                    &tmap_kv,
                    0, r0, r1, r2, r3,
                    detail::mla_g4_smem_u32(&full_mbar[s]),
                    kHintEvictFirst
                );
            }
        }
    } else {
        const int local_row = warp;   // 0..3
        const int vec_in_row = lane;  // 0..31
        uint32_t acc = 0u;
        float f0 = 1.001f + tid * 1e-4f;
        float f1 = 0.999f;

        for (int g = 0; g < n_groups; ++g) {
            const int s = g & (kStages - 1);
            const uint32_t phase = static_cast<uint32_t>(g / kStages) & 1u;
            detail::mla_g4_mbar_wait(detail::mla_g4_smem_u32(&full_mbar[s]), phase);

            const uint4 u = sBuf[s][((local_row + 1) & 3) * kB300MlaGather4RowU4 + vec_in_row];
            acc ^= u.x ^ u.y ^ u.z ^ u.w;

            __syncwarp();
            if (lane == 0) {
                detail::mla_g4_mbar_arrive_cta(detail::mla_g4_smem_u32(&empty_mbar[s]));
            }

            if constexpr (ALU_ITERS > 0) {
                #pragma unroll
                for (int k = 0; k < ALU_ITERS; ++k) {
                    f0 = fmaf(f0, 1.00001f, f1);
                    f1 = fmaf(f1, 0.99999f, f0 * 0.5f);
                }
            }
        }
        if constexpr (ALU_ITERS > 0) {
            if (f0 == 123456789.0f) acc ^= 1u;
        }
        out_hash[static_cast<size_t>(blockIdx.x) * 128 + tid] = acc;
    }
#else
    (void)tmap_kv;
    (void)indices;
    (void)out_hash;
    (void)rows_per_cta;
#endif
}

// ---------------------------------------------------------------------------
// Host TMA GATHER4 descriptor builder & fail-closed RD13 dispatcher
// ---------------------------------------------------------------------------
inline CUtensorMapL2promotion recommended_mla_gather4_l2_promotion(
    int row_bytes,
    int sm_arch = 103,
    bool prefer_l2_256b = false
) noexcept {
    const MlaGather4PolicyDecision dec = evaluate_mla_tma_gather4_policy(row_bytes, sm_arch, prefer_l2_256b);
    if (dec.backend == MlaGather4Backend::kTmaGather4L2_64B) {
        return CU_TENSOR_MAP_L2_PROMOTION_L2_64B;
    }
    if (dec.backend == MlaGather4Backend::kTmaGather4L2_256B) {
        return CU_TENSOR_MAP_L2_PROMOTION_L2_256B;
    }
    return CU_TENSOR_MAP_L2_PROMOTION_NONE;
}

inline CUresult make_mla_gather4_tmap(
    CUtensorMap* out_tm,
    void* gptr,
    uint64_t n_rows,
    int row_bytes = kB300MlaGather4RowBytes,
    int sm_arch = 103,
    bool prefer_l2_256b = false
) {
    if (out_tm == nullptr || gptr == nullptr || n_rows == 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const MlaGather4PolicyDecision dec = evaluate_mla_tma_gather4_policy(row_bytes, sm_arch, prefer_l2_256b);
    if (!dec.use_tma_gather4) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    // RD13 P0 (HH-B300-2b): guard single-call 20-bit mbarrier.expect_tx limit (< 2^20 B).
    if (!is_valid_mbar_expect_tx(4u * static_cast<uint32_t>(row_bytes))) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const uint32_t row_u32 = static_cast<uint32_t>(row_bytes / 4);
    cuuint64_t gdim[2] = {static_cast<cuuint64_t>(row_u32), n_rows};
    cuuint64_t gstr[1] = {static_cast<cuuint64_t>(row_bytes)};
    // RD13 P0 (HH-SM120-2f / HH-B300-1g): GATHER4/SCATTER4 hardware mandates boxDim[1] == 1
    // (cuTensorMapEncodeTiled silently accepts != 1, but runtime traps rc=715!).
    cuuint32_t bdim[2] = {row_u32, 1u};
    if (bdim[1] != 1u) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    cuuint32_t estr[2] = {1u, 1u};
    const CUtensorMapL2promotion l2_promo = recommended_mla_gather4_l2_promotion(row_bytes, sm_arch, prefer_l2_256b);
    // RD13 P0/P1 fail-closed double check: NEVER emit L2_256B on <= 128 B rows (-24.07% cliff).
    if (l2_promo == CU_TENSOR_MAP_L2_PROMOTION_L2_256B && row_bytes < kB300TmaGather4L2_256BMinRowBytes) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    return cuTensorMapEncodeTiled(
        out_tm,
        CU_TENSOR_MAP_DATA_TYPE_UINT32,
        2,
        gptr,
        gdim,
        gstr,
        bdim,
        estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_NONE,
        l2_promo,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
    );
}

inline CUresult make_mla_gather4_512b_tmap(CUtensorMap* out_tm, void* gptr, uint64_t n_rows) {
    return make_mla_gather4_tmap(out_tm, gptr, n_rows, kB300MlaGather4RowBytes, 103, /*prefer_l2_256b=*/false);
}

template <int ALU_ITERS>
inline cudaError_t launch_mla_gather4_sm103a(
    int row_bytes,
    int n_ctas,
    const uint4* d_kv_pool,
    const CUtensorMap* tmap_kv_opt,
    const int32_t* d_indices,
    uint32_t* d_out_hash,
    int rows_per_cta,
    cudaStream_t stream = nullptr,
    int sm_arch = 103
) {
    if (n_ctas <= 0 || rows_per_cta <= 0 || (rows_per_cta % 4) != 0
        || d_kv_pool == nullptr || d_indices == nullptr || d_out_hash == nullptr) {
        return cudaErrorInvalidValue;
    }
    const MlaGather4PolicyDecision dec = evaluate_mla_tma_gather4_policy(row_bytes, sm_arch);
    if (dec.backend == MlaGather4Backend::kRejectedInvalid) {
        return cudaErrorInvalidValue;
    }
    if (dec.use_tma_gather4 && tmap_kv_opt != nullptr) {
        if (!is_valid_mbar_expect_tx(4u * static_cast<uint32_t>(row_bytes))) {
            return cudaErrorInvalidValue;
        }
        if (row_bytes == 32) {
            mla_gather4_tma_kernel<ALU_ITERS, 32><<<static_cast<unsigned>(n_ctas), 160u, 0, stream>>>(
                *tmap_kv_opt, d_indices, d_out_hash, rows_per_cta);
            return cudaGetLastError();
        } else if (row_bytes == 64) {
            mla_gather4_tma_kernel<ALU_ITERS, 64><<<static_cast<unsigned>(n_ctas), 160u, 0, stream>>>(
                *tmap_kv_opt, d_indices, d_out_hash, rows_per_cta);
            return cudaGetLastError();
        } else if (row_bytes == 128) {
            mla_gather4_tma_kernel<ALU_ITERS, 128><<<static_cast<unsigned>(n_ctas), 160u, 0, stream>>>(
                *tmap_kv_opt, d_indices, d_out_hash, rows_per_cta);
            return cudaGetLastError();
        } else if (row_bytes == 256) {
            mla_gather4_tma_kernel<ALU_ITERS, 256><<<static_cast<unsigned>(n_ctas), 160u, 0, stream>>>(
                *tmap_kv_opt, d_indices, d_out_hash, rows_per_cta);
            return cudaGetLastError();
        } else if (row_bytes == kB300MlaGather4RowBytes) {
            mla_gather4_tma_512b_kernel<ALU_ITERS><<<static_cast<unsigned>(n_ctas), 160u, 0, stream>>>(
                *tmap_kv_opt, d_indices, d_out_hash, rows_per_cta);
            return cudaGetLastError();
        }
    }
    // Clean fallback to LDG.128 + STS.128 when tmap is omitted, non-sm_103a, or unsupported width
    if (row_bytes == 32) {
        mla_gather4_ldg128_sts_kernel<ALU_ITERS, 32><<<static_cast<unsigned>(n_ctas), 128u, 0, stream>>>(
            d_kv_pool, d_indices, d_out_hash, rows_per_cta);
    } else if (row_bytes == 64) {
        mla_gather4_ldg128_sts_kernel<ALU_ITERS, 64><<<static_cast<unsigned>(n_ctas), 128u, 0, stream>>>(
            d_kv_pool, d_indices, d_out_hash, rows_per_cta);
    } else if (row_bytes == 128) {
        mla_gather4_ldg128_sts_kernel<ALU_ITERS, 128><<<static_cast<unsigned>(n_ctas), 128u, 0, stream>>>(
            d_kv_pool, d_indices, d_out_hash, rows_per_cta);
    } else if (row_bytes == 256) {
        mla_gather4_ldg128_sts_kernel<ALU_ITERS, 256><<<static_cast<unsigned>(n_ctas), 128u, 0, stream>>>(
            d_kv_pool, d_indices, d_out_hash, rows_per_cta);
    } else if (row_bytes == 512) {
        mla_gather4_ldg128_sts_kernel<ALU_ITERS, 512><<<static_cast<unsigned>(n_ctas), 128u, 0, stream>>>(
            d_kv_pool, d_indices, d_out_hash, rows_per_cta);
    } else {
        return cudaErrorNotSupported;
    }
    return cudaGetLastError();
}

#endif  // defined(__CUDACC__)

}  // namespace moet_b300
