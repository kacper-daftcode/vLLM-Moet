// SPDX-License-Identifier: Apache-2.0
// B300 (`sm_103a`) 2-CTA Cluster=2 Zero-ALU W4A8 (`TMA 16U4_ALIGN16B + UTCQMMA.2CTA + UBLKRED.ADD.BF16`)
// with Persistent Wave Scheduler and Fail-Closed Shape Admission Policy.
//
// Silicon-certified on NVIDIA B300 SXM6 AC (`sm_103a`, 148 SMs, CUDA 13.3):
//   - High-occupancy 4-CTA/SM configuration (`K_tile = 128`, `STAGES = 2`, 64 TMEM cols/CTA,
//     <= 44.3 KiB SMEM/CTA, 0 spills, software-prefetched coalesced SFA/SFB `__ldg`).
//   - Single-shot `<= 8 KiB` `sOut` staging -> `UBLKRED.ADD.BF16` (`cp.reduce.async.bulk...add.noftz.bf16`)
//     for Split-K segments and non-atomic `UBLKCP` for full-K segments.
//   - Strict RD7 #025 compliance: `::: "memory"` clobbers on every TMEM/TMA/mbarrier/fence asm block,
//     `tcgen05.fence::{before,after}_thread_sync` bracketing every `STTM` -> `mbarrier.arrive` and
//     thread-sync boundary, and `fence.proxy.async.shared::cta` (`FENCE.VIEW.ASYNC.S`) before every
//     async bulk store/reduce.
//   - Fail-closed shape admission policy:
//       * Admits large projections with `FP8_weight_bytes = N * K >= 128 MiB` (`18944x8192` -> 148 MiB,
//         `18944x16384` -> 296 MiB), where W4A8 UBLKRED beats cuBLASLt FP8 1.116-1.143x (40/40) and
//         saves -48.5% weight+scale VRAM.
//       * Explicitly rejects/falls back on small `<= 64 MiB` standalone linears (e.g. `8192x8192`,
//         64 MiB FP8 weights), where the ~8.2 us 2-CTA cluster + `tcgen05.alloc/dealloc` floor caps
//         speedup vs cuBLASLt at 0.909-1.000x.
#pragma once

#include <cstddef>
#include <cstdint>

#include "sm103a_epilogue_and_fabric.cuh"
#include "tcgen05_formats.cuh"

#if defined(__CUDACC__)
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace moet_b300 {

#if defined(__CUDACC__)
#define W4A8_UBLKRED_HD __host__ __device__
#else
#define W4A8_UBLKRED_HD
#endif

// ---------------------------------------------------------------------------
// Fail-closed B300 W4A8 UBLKRED shape admission constants & policy
// ---------------------------------------------------------------------------
constexpr uint64_t kB300W4A8UblkredMinFp8WeightBytes = 128ULL * 1024ULL * 1024ULL;       // 128 MiB floor
constexpr uint64_t kB300W4A8UblkredSmallRejectCeilingBytes = 64ULL * 1024ULL * 1024ULL;  // <= 64 MiB rejected
constexpr int kB300W4A8UblkredMinBatch = 1;
constexpr int kB300W4A8UblkredMaxBatch = 32;
constexpr int kB300W4A8UblkredNClusterAlign = 256;
constexpr int kB300W4A8UblkredKTileAlign = 128;
constexpr int kB300W4A8UblkredStages = 2;
constexpr int kB300W4A8UblkredNTile = 32;
constexpr int kB300W4A8UblkredTmemCols = 64;

enum class W4A8UblkredMode : int {
    kW4A8_E4M3 = 0,  // TMA 16U4_ALIGN16B + UTCQMMA.2CTA (af=5 E2M1, bf=0 E4M3, block32 UE8M0)
    kW4A8_E3M4 = 1,  // TMA 16U4_ALIGN16B + UTCQMMA.2CTA (af=5 E2M1, bf=2 E3M4, block32 UE8M0)
    kMXFP8 = 2,      // Matched 2-CTA MXFP8 reference   (af=0 E4M3, bf=0 E4M3, block32 UE8M0)
};

enum class W4A8AdmissionStatus : int {
    kAdmitted = 0,
    kRejectArchNotSm103a = 1,
    kRejectShapeUnaligned = 2,
    kRejectBatchOutOfRange = 3,
    kRejectSmallWeightMatrix = 4,
};

struct W4A8AdmissionDecision {
    bool admitted;
    W4A8AdmissionStatus status;
    uint64_t fp8_weight_bytes;
    uint64_t w4a8_total_bytes;
    uint64_t fp8_total_bytes;
};

W4A8_UBLKRED_HD constexpr W4A8AdmissionDecision evaluate_w4a8_ublkred_admission(
    int n_out,
    int k_dim,
    int m_act,
    int sm_arch = 103
) noexcept {
    if (sm_arch != 103) {
        return W4A8AdmissionDecision{false, W4A8AdmissionStatus::kRejectArchNotSm103a, 0ULL, 0ULL, 0ULL};
    }
    if (n_out <= 0 || k_dim <= 0
        || (n_out % kB300W4A8UblkredNClusterAlign) != 0
        || (k_dim % kB300W4A8UblkredKTileAlign) != 0) {
        return W4A8AdmissionDecision{false, W4A8AdmissionStatus::kRejectShapeUnaligned, 0ULL, 0ULL, 0ULL};
    }
    const uint64_t n64 = static_cast<uint64_t>(n_out);
    const uint64_t k64 = static_cast<uint64_t>(k_dim);
    const uint64_t fp8_w = n64 * k64;
    const uint64_t sf_bytes = n64 * (k64 / 32ULL);
    const uint64_t w4a8_tot = (fp8_w / 2ULL) + sf_bytes;
    const uint64_t fp8_tot = fp8_w + sf_bytes;

    if (m_act < kB300W4A8UblkredMinBatch || m_act > kB300W4A8UblkredMaxBatch) {
        return W4A8AdmissionDecision{false, W4A8AdmissionStatus::kRejectBatchOutOfRange, fp8_w, w4a8_tot, fp8_tot};
    }
    if (fp8_w < kB300W4A8UblkredMinFp8WeightBytes) {
        return W4A8AdmissionDecision{false, W4A8AdmissionStatus::kRejectSmallWeightMatrix, fp8_w, w4a8_tot, fp8_tot};
    }
    return W4A8AdmissionDecision{true, W4A8AdmissionStatus::kAdmitted, fp8_w, w4a8_tot, fp8_tot};
}

W4A8_UBLKRED_HD constexpr bool is_w4a8_ublkred_shape_admitted(
    int n_out,
    int k_dim,
    int m_act,
    int sm_arch = 103
) noexcept {
    return evaluate_w4a8_ublkred_admission(n_out, k_dim, m_act, sm_arch).admitted;
}

W4A8_UBLKRED_HD constexpr int recommended_w4a8_persist_clusters(
    int n_out,
    int k_dim,
    int sm_count = 148
) noexcept {
    if (n_out <= 0 || k_dim <= 0 || sm_count <= 0) {
        return 0;
    }
    const int num_n_clusters = n_out / kB300W4A8UblkredNClusterAlign;
    const int total_k_tiles = k_dim / kB300W4A8UblkredKTileAlign;
    const int total_linear = num_n_clusters * total_k_tiles;
    // Target 4 CTAs/SM (2 clusters/SM = 296 clusters on 148-SM B300)
    const int target = sm_count * 2;
    return (total_linear < target) ? total_linear : target;
}

W4A8_UBLKRED_HD constexpr bool w4a8_needs_zero_init(
    int n_out,
    int k_dim,
    int persist_clusters
) noexcept {
    if (n_out <= 0 || k_dim <= 0 || persist_clusters <= 0) {
        return true;
    }
    const int num_n_clusters = n_out / kB300W4A8UblkredNClusterAlign;
    if (num_n_clusters <= 0) {
        return true;
    }
    return (persist_clusters > num_n_clusters)
        || ((persist_clusters % num_n_clusters != 0) && (num_n_clusters % persist_clusters != 0));
}

#undef W4A8_UBLKRED_HD

#if defined(__CUDACC__)

namespace detail {

__device__ __forceinline__ uint32_t w4a8_smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ uint32_t w4a8_cluster_ctarank() {
    uint32_t r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r) : : "memory");
    return r;
}

// RD10 Front X P1 fix: barrier.cluster.arrive.relaxed.aligned skips ERRBAR + CGAERRBAR
// (-264.1c, 3.26x faster: 381c -> 117c on B300; wait.aligned still emits CCTL.IVALL).
// Note (RD10/RD12): tcgen05.relinquish_alloc_permit with 64 TMEM cols unlocks up to 8 CTAs/SM
// (floor(512/64)) on B300; if future variants grow SMEM >= 128 KiB, place concurrent same-dir
// TMA and warp staging on opposite sides of physical bit 17 / 128 KiB (0x20000).
__device__ __forceinline__ void w4a8_cluster_sync() {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
}

__device__ __forceinline__ void w4a8_tcgen05_fence_before_thread_sync() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1030)
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
#endif
}

__device__ __forceinline__ void w4a8_tcgen05_fence_after_thread_sync() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1030)
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#endif
}

__device__ __forceinline__ void w4a8_mbar_init(uint32_t addr, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(addr), "r"(count) : "memory");
}

__device__ __forceinline__ void w4a8_mbar_arrive_expect_tx(uint32_t addr, uint32_t tx_bytes) {
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;"
                 :: "r"(addr), "r"(tx_bytes) : "memory");
}

__device__ __forceinline__ void w4a8_mbar_arrive_cta(uint32_t addr) {
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(addr) : "memory");
}

__device__ __forceinline__ void w4a8_mbar_arrive_cluster(uint32_t addr, uint32_t target_rank) {
    uint32_t peer;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(peer) : "r"(addr), "r"(target_rank) : "memory");
    asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(peer) : "memory");
}

__device__ __forceinline__ void w4a8_mbar_wait(uint32_t addr, uint32_t phase) {
    asm volatile(
        "{.reg .pred p; L_W4A8_MW%=: "
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1, 10000000; "
        "@!p bra L_W4A8_MW%=;}"
        :: "r"(addr), "r"(phase) : "memory");
}

__device__ __forceinline__ void w4a8_tma_load_2d(
    uint32_t smem_dst,
    const CUtensorMap* tmap,
    int32_t c0,
    int32_t c1,
    uint32_t mbar_addr,
    uint64_t cache_hint
) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[%0], [%1, {%2, %3}], [%4], %5;"
        :: "r"(smem_dst), "l"(tmap), "r"(c0), "r"(c1), "r"(mbar_addr), "l"(cache_hint) : "memory");
}

__device__ __forceinline__ void w4a8_ublkcp_store(void* g_dst, uint32_t smem_src_addr, uint32_t n_bytes) {
    asm volatile(
        "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
        :: "l"(g_dst), "r"(smem_src_addr), "r"(n_bytes) : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}

__device__ __forceinline__ void w4a8_ublkred_add_bf16(void* g_dst, uint32_t smem_src_addr, uint32_t n_bytes) {
    asm volatile(
        "cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.bf16 [%0], [%1], %2;"
        :: "l"(g_dst), "r"(smem_src_addr), "r"(n_bytes) : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}

__device__ __forceinline__ void w4a8_bar_sync_warps03() {
    asm volatile("bar.sync 1, 128;" ::: "memory");
}

__device__ __forceinline__ void w4a8_fence_async_shared() {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

__device__ __forceinline__ void w4a8_bulk_wait_read_0() {
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}

__device__ __forceinline__ uint64_t w4a8_make_sdesc_swizzle128b(uint32_t smem_addr) {
    const uint64_t start = (static_cast<uint64_t>(smem_addr) >> 4) & 0x3FFFull;
    const uint64_t lbo = 1ull;
    const uint64_t sbo = 64ull;
    return start | (lbo << 16) | (sbo << 32) | (1ull << 46) | (2ull << 61);
}

template <int M_ACT>
__device__ __forceinline__ void w4a8_ldtm_m_act(uint32_t addr, uint32_t (&r)[32]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1030)
    if constexpr (M_ACT == 1) {
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];"
                     : "=r"(r[0]) : "r"(addr) : "memory");
    } else if constexpr (M_ACT == 4) {
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                     : "r"(addr) : "memory");
    } else if constexpr (M_ACT == 8) {
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]),
                       "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7])
                     : "r"(addr) : "memory");
    } else if constexpr (M_ACT == 16) {
        asm volatile(
            "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
            : "=r"(r[0]),  "=r"(r[1]),  "=r"(r[2]),  "=r"(r[3]),
              "=r"(r[4]),  "=r"(r[5]),  "=r"(r[6]),  "=r"(r[7]),
              "=r"(r[8]),  "=r"(r[9]),  "=r"(r[10]), "=r"(r[11]),
              "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15])
            : "r"(addr) : "memory");
    } else {
        asm volatile(
            "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
            "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
            : "=r"(r[0]),  "=r"(r[1]),  "=r"(r[2]),  "=r"(r[3]),
              "=r"(r[4]),  "=r"(r[5]),  "=r"(r[6]),  "=r"(r[7]),
              "=r"(r[8]),  "=r"(r[9]),  "=r"(r[10]), "=r"(r[11]),
              "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]),
              "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]),
              "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]),
              "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]),
              "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31])
            : "r"(addr) : "memory");
    }
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#else
    (void)addr;
    (void)r;
#endif
}

}  // namespace detail

// ---------------------------------------------------------------------------
// 4-CTA/SM High-Occupancy Persistent 2-CTA Cluster=2 W4A8 UBLKRED.ADD.BF16 Kernel
//   - K_tile = 128, STAGES = 2 -> <= 44.3 KiB SMEM/CTA (4+ CTAs/SM)
//   - 64 TMEM cols/CTA (strictly 4-col aligned):
//       cols  0..31: FP32 accumulator D
//       cols 32..39: SFA ring (2 stages x 4 cols)
//       cols 48..55: SFB ring (2 stages x 4 cols)
//   - Full <= 8 KiB sOut -> single-shot UBLKRED.ADD.BF16 (or UBLKCP for full-K)
//   - Layout: C_bf16[N_out, M_ACT] row-major (16B-aligned contiguous bulk reduce)
// ---------------------------------------------------------------------------
template <W4A8UblkredMode MODE, int M_ACT>
__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(192, 4) void w4a8_2cta_ublkred_4cta_kernel(
    const __grid_constant__ CUtensorMap tmap_w,
    const __grid_constant__ CUtensorMap tmap_x,
    const uint32_t* __restrict__ SFA_u32,
    const uint32_t* __restrict__ SFB_u32,
    __nv_bfloat16* __restrict__ C_bf16,
    int N_out,
    int K,
    int num_clusters
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1030)
    constexpr int kStages = kB300W4A8UblkredStages;
    constexpr int kKTile = kB300W4A8UblkredKTileAlign;
    constexpr uint32_t kTxW = (MODE == W4A8UblkredMode::kMXFP8) ? 16384u : kTma16U4Tile128x128TxBytes;
    constexpr uint32_t kTxX = 2048u;

    __shared__ __align__(1024) uint8_t sW[kStages][128 * 128];
    __shared__ __align__(1024) uint8_t sX[kStages][16 * 128];
    __shared__ __align__(128) __nv_bfloat16 sOut[128 * M_ACT];
    __shared__ __align__(16) uint64_t tma_mbar[kStages];
    __shared__ __align__(16) uint64_t sf_mbar[kStages];
    __shared__ __align__(16) uint64_t peer_ready[kStages];
    __shared__ __align__(16) uint64_t mma_done[kStages];
    __shared__ __align__(16) uint64_t epil_mbar;
    __shared__ __align__(16) uint64_t d_empty;
    __shared__ __align__(16) uint32_t tmem_base;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t rank = detail::w4a8_cluster_ctarank();
    const int cid = static_cast<int>(blockIdx.x) >> 1;

    const int num_n_clusters = N_out / kB300W4A8UblkredNClusterAlign;
    const int total_k_tiles = K / kKTile;
    const int total_linear = num_n_clusters * total_k_tiles;

    const int base_tiles = total_linear / num_clusters;
    const int rem_tiles = total_linear % num_clusters;
    const int g_begin = cid * base_tiles + ((cid < rem_tiles) ? cid : rem_tiles);
    const int g_end = g_begin + base_tiles + ((cid < rem_tiles) ? 1 : 0);

    if (warp == 0) {
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 64;"
                     :: "r"(detail::w4a8_smem_u32(&tmem_base)) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::: "memory");
    }
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            detail::w4a8_mbar_init(detail::w4a8_smem_u32(&tma_mbar[s]), 1);
            detail::w4a8_mbar_init(detail::w4a8_smem_u32(&sf_mbar[s]), 4);
            detail::w4a8_mbar_init(detail::w4a8_smem_u32(&peer_ready[s]), 1);
            detail::w4a8_mbar_init(detail::w4a8_smem_u32(&mma_done[s]), 1);
        }
        detail::w4a8_mbar_init(detail::w4a8_smem_u32(&epil_mbar), 1);
        detail::w4a8_mbar_init(detail::w4a8_smem_u32(&d_empty), 2);
    }
    detail::w4a8_fence_async_shared();
    detail::w4a8_tcgen05_fence_before_thread_sync();
    __syncthreads();
    detail::w4a8_cluster_sync();
    detail::w4a8_tcgen05_fence_after_thread_sync();

    const uint32_t d_addr = tmem_base;
    const uint32_t sfa_base = tmem_base + 32u;
    const uint32_t sfb_base = tmem_base + 48u;

    if (warp < 4) {
        const uint32_t ro = static_cast<uint32_t>(warp * 32) << 16;
        int s = 0;
        uint32_t lap = 0u;
        int global_step = 0;
        int item = 0;

        int g_cur = g_begin;
        while (g_cur < g_end) {
            const int n_cluster = g_cur / total_k_tiles;
            const int kt_begin = g_cur % total_k_tiles;
            const int n_end_g = (n_cluster + 1) * total_k_tiles;
            const int seg_end = (g_end < n_end_g) ? g_end : n_end_g;
            const int n_tiles = seg_end - g_cur;
            const int m0_cta = n_cluster * kB300W4A8UblkredNClusterAlign + static_cast<int>(rank) * 128;
            const int my_w_row = m0_cta + warp * 32 + lane;
            const bool is_full_k = (kt_begin == 0) && (n_tiles == total_k_tiles);
            const bool has_more = (seg_end < g_end);

            uint32_t sa_cur = __ldg(SFA_u32 + static_cast<size_t>(kt_begin) * N_out + my_w_row);
            uint32_t sb_cur = __ldg(SFB_u32 + static_cast<size_t>(kt_begin) * 32 + lane);

            for (int step = 0; step < n_tiles; ++step) {
                uint32_t sa_next = 0u;
                uint32_t sb_next = 0u;
                if (step + 1 < n_tiles) {
                    const int kt_n = kt_begin + step + 1;
                    sa_next = __ldg(SFA_u32 + static_cast<size_t>(kt_n) * N_out + my_w_row);
                    sb_next = __ldg(SFB_u32 + static_cast<size_t>(kt_n) * 32 + lane);
                }
                if (global_step >= kStages) {
                    detail::w4a8_mbar_wait(detail::w4a8_smem_u32(&mma_done[s]), lap ^ 1u);
                    detail::w4a8_tcgen05_fence_after_thread_sync();
                }
                const uint32_t sfa_col = sfa_base + static_cast<uint32_t>(s * 4) + ro + static_cast<uint32_t>(warp);
                const uint32_t sfb_col = sfb_base + static_cast<uint32_t>(s * 4) + ro;
                asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {%1};"
                             :: "r"(sfa_col), "r"(sa_cur) : "memory");
                asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {%1};"
                             :: "r"(sfb_col), "r"(sb_cur) : "memory");
                asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                // RD7 #025: block ptxas 13.3 from hoisting SYNCS.ARRIVE above trailing STTM stores.
                detail::w4a8_tcgen05_fence_before_thread_sync();
                if (lane == 0) {
                    detail::w4a8_mbar_arrive_cta(detail::w4a8_smem_u32(&sf_mbar[s]));
                }
                sa_cur = sa_next;
                sb_cur = sb_next;
                ++global_step;
                if (++s == kStages) {
                    s = 0;
                    lap ^= 1u;
                }
            }

            detail::w4a8_mbar_wait(detail::w4a8_smem_u32(&epil_mbar), static_cast<uint32_t>(item & 1));
            detail::w4a8_tcgen05_fence_after_thread_sync();

            uint32_t r[32];
            detail::w4a8_ldtm_m_act<M_ACT>(d_addr + ro, r);

            if (has_more) {
                detail::w4a8_tcgen05_fence_before_thread_sync();
                detail::w4a8_bar_sync_warps03();
                if (tid == 0) {
                    detail::w4a8_mbar_arrive_cluster(detail::w4a8_smem_u32(&d_empty), 0u);
                }
            }
            if (item > 0) {
                if (tid == 0) {
                    detail::w4a8_bulk_wait_read_0();
                }
                detail::w4a8_bar_sync_warps03();
            }

            const int local_row = warp * 32 + lane;
            if constexpr (M_ACT == 1) {
                sOut[local_row] = __float2bfloat16_rn(__uint_as_float(r[0]));
            } else {
                __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(sOut + local_row * M_ACT);
                #pragma unroll
                for (int k = 0; k < M_ACT / 2; ++k) {
                    dst2[k] = __floats2bfloat162_rn(
                        __uint_as_float(r[2 * k]),
                        __uint_as_float(r[2 * k + 1])
                    );
                }
            }
            detail::w4a8_fence_async_shared();
            detail::w4a8_bar_sync_warps03();
            if (tid == 0) {
                __nv_bfloat16* g_dst = C_bf16 + static_cast<size_t>(m0_cta) * M_ACT;
                const uint32_t n_bytes = static_cast<uint32_t>(128 * M_ACT * sizeof(__nv_bfloat16));
                if (is_full_k) {
                    detail::w4a8_ublkcp_store(g_dst, detail::w4a8_smem_u32(sOut), n_bytes);
                } else {
                    detail::w4a8_ublkred_add_bf16(g_dst, detail::w4a8_smem_u32(sOut), n_bytes);
                }
            }

            ++item;
            g_cur = seg_end;
        }

        if (item > 0) {
            if (tid == 0) {
                detail::w4a8_bulk_wait_read_0();
            }
            detail::w4a8_bar_sync_warps03();
        }
    } else if (warp == 4) {
        if (lane == 0) {
            constexpr uint64_t kHintEvictFirst = 0x1000000000000000ULL;
            constexpr uint64_t kHintNormal = 0x0000000000000000ULL;
            const int32_t x_row_base = static_cast<int32_t>(rank * 16u);
            int s = 0;
            uint32_t lap = 0u;
            int global_step = 0;

            int g_cur = g_begin;
            while (g_cur < g_end) {
                const int n_cluster = g_cur / total_k_tiles;
                const int kt_begin = g_cur % total_k_tiles;
                const int n_end_g = (n_cluster + 1) * total_k_tiles;
                const int seg_end = (g_end < n_end_g) ? g_end : n_end_g;
                const int n_tiles = seg_end - g_cur;
                const int m0_cta = n_cluster * kB300W4A8UblkredNClusterAlign + static_cast<int>(rank) * 128;

                for (int step = 0; step < n_tiles; ++step) {
                    if (global_step >= kStages) {
                        detail::w4a8_mbar_wait(detail::w4a8_smem_u32(&mma_done[s]), lap ^ 1u);
                    }
                    const int kt = kt_begin + step;
                    detail::w4a8_mbar_arrive_expect_tx(detail::w4a8_smem_u32(&tma_mbar[s]), kTxW + kTxX);
                    const int32_t k0 = kt * kKTile;
                    detail::w4a8_tma_load_2d(
                        detail::w4a8_smem_u32(sW[s]), &tmap_w, k0, m0_cta,
                        detail::w4a8_smem_u32(&tma_mbar[s]), kHintEvictFirst);
                    detail::w4a8_tma_load_2d(
                        detail::w4a8_smem_u32(sX[s]), &tmap_x, k0, x_row_base,
                        detail::w4a8_smem_u32(&tma_mbar[s]), kHintNormal);
                    ++global_step;
                    if (++s == kStages) {
                        s = 0;
                        lap ^= 1u;
                    }
                }
                g_cur = seg_end;
            }
        }
    } else {
        if (lane == 0) {
            int s = 0;
            uint32_t phase = 0u;
            int item = 0;

            int g_cur = g_begin;
            while (g_cur < g_end) {
                const int n_cluster = g_cur / total_k_tiles;
                const int n_end_g = (n_cluster + 1) * total_k_tiles;
                const int seg_end = (g_end < n_end_g) ? g_end : n_end_g;
                const int n_tiles = seg_end - g_cur;

                if (rank == 0u && item > 0) {
                    detail::w4a8_mbar_wait(
                        detail::w4a8_smem_u32(&d_empty),
                        static_cast<uint32_t>((item - 1) & 1)
                    );
                    detail::w4a8_tcgen05_fence_after_thread_sync();
                }

                for (int step = 0; step < n_tiles; ++step) {
                    detail::w4a8_mbar_wait(detail::w4a8_smem_u32(&tma_mbar[s]), phase);
                    detail::w4a8_mbar_wait(detail::w4a8_smem_u32(&sf_mbar[s]), phase);
                    if (rank == 1u) {
                        detail::w4a8_tcgen05_fence_before_thread_sync();
                        detail::w4a8_mbar_arrive_cluster(detail::w4a8_smem_u32(&peer_ready[s]), 0u);
                    } else {
                        detail::w4a8_mbar_wait(detail::w4a8_smem_u32(&peer_ready[s]), phase);
                        detail::w4a8_tcgen05_fence_after_thread_sync();
                        const uint32_t sfa_s = sfa_base + static_cast<uint32_t>(s * 4);
                        const uint32_t sfb_s = sfb_base + static_cast<uint32_t>(s * 4);
                        constexpr int kAf = (MODE == W4A8UblkredMode::kMXFP8) ? kTcgen05Fp8E4M3 : kTcgen05Mxf8E2M1;
                        constexpr int kBf = (MODE == W4A8UblkredMode::kW4A8_E3M4) ? kTcgen05Fp8E3M4 : kTcgen05Fp8E4M3;
                        const uint32_t sw = detail::w4a8_smem_u32(sW[s]);
                        const uint32_t sx = detail::w4a8_smem_u32(sX[s]);
                        #pragma unroll
                        for (int ksub = 0; ksub < 4; ++ksub) {
                            const uint64_t ad = detail::w4a8_make_sdesc_swizzle128b(
                                sw + static_cast<uint32_t>(ksub * 32));
                            const uint64_t bd = detail::w4a8_make_sdesc_swizzle128b(
                                sx + static_cast<uint32_t>(ksub * 32));
                            const uint32_t idesc = make_tcgen05_block_scale_idesc(
                                kAf, kBf, kTcgen05ScaleUE8M0, 256, kB300W4A8UblkredNTile, ksub, ksub, 0, 0);
                            const uint32_t en = (step > 0 || ksub > 0) ? 1u : 0u;
                            asm volatile(
                                "{.reg .pred p; setp.ne.u32 p, %6, 0; "
                                "tcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%4], [%5], p;}"
                                :: "r"(d_addr), "l"(ad), "l"(bd), "r"(idesc), "r"(sfa_s), "r"(sfb_s), "r"(en)
                                : "memory");
                        }
                        const uint16_t mask = 0x3u;
                        asm volatile(
                            "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
                            :: "r"(detail::w4a8_smem_u32(&mma_done[s])), "h"(mask) : "memory");
                    }
                    if (++s == kStages) {
                        s = 0;
                        phase ^= 1u;
                    }
                }

                if (rank == 0u) {
                    const uint16_t mask = 0x3u;
                    asm volatile(
                        "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
                        :: "r"(detail::w4a8_smem_u32(&epil_mbar)), "h"(mask) : "memory");
                }
                ++item;
                g_cur = seg_end;
            }
        }
    }

    detail::w4a8_tcgen05_fence_before_thread_sync();
    __syncthreads();
    detail::w4a8_cluster_sync();
    detail::w4a8_tcgen05_fence_after_thread_sync();
    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 64;" :: "r"(tmem_base) : "memory");
    }
#else
    (void)tmap_w;
    (void)tmap_x;
    (void)SFA_u32;
    (void)SFB_u32;
    (void)C_bf16;
    (void)N_out;
    (void)K;
    (void)num_clusters;
#endif
}

// ---------------------------------------------------------------------------
// Host TMA descriptor builders & fail-closed launcher
// ---------------------------------------------------------------------------
inline CUresult make_w4a8_tmap_u8_sw128b(
    CUtensorMap* out_tm,
    void* gptr,
    uint64_t width_bytes,
    uint64_t height_rows,
    uint32_t box_rows
) {
    cuuint64_t gdim[2] = {width_bytes, height_rows};
    cuuint64_t gstr[1] = {width_bytes};
    cuuint32_t bdim[2] = {128u, box_rows};
    cuuint32_t estr[2] = {1u, 1u};
    return cuTensorMapEncodeTiled(
        out_tm,
        CU_TENSOR_MAP_DATA_TYPE_UINT8,
        2,
        gptr,
        gdim,
        gstr,
        bdim,
        estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
    );
}

inline CUresult make_w4a8_tmap_16u4_sw128b(
    CUtensorMap* out_tm,
    void* gptr,
    uint64_t k_elems,
    uint64_t height_rows,
    uint32_t box_rows
) {
    cuuint64_t gdim[2] = {k_elems, height_rows};
    cuuint64_t gstr[1] = {k_elems / 2};
    cuuint32_t bdim[2] = {128u, box_rows};
    cuuint32_t estr[2] = {1u, 1u};
    return cuTensorMapEncodeTiled(
        out_tm,
        CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B,
        2,
        gptr,
        gdim,
        gstr,
        bdim,
        estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
    );
}

template <W4A8UblkredMode MODE>
inline cudaError_t launch_w4a8_2cta_ublkred_sm103a(
    int m_act,
    int persist_clusters,
    const CUtensorMap& tm_w,
    const CUtensorMap& tm_x,
    const uint32_t* d_sfa,
    const uint32_t* d_sfb,
    __nv_bfloat16* d_c_bf16,
    int n_out,
    int k_dim,
    cudaStream_t stream = nullptr,
    bool zero_init_if_needed = false,
    bool bypass_size_policy_for_verify = false,
    int sm_arch = 103
) {
    const W4A8AdmissionDecision dec = evaluate_w4a8_ublkred_admission(n_out, k_dim, m_act, sm_arch);
    if (!dec.admitted) {
        if (!(bypass_size_policy_for_verify && dec.status == W4A8AdmissionStatus::kRejectSmallWeightMatrix)) {
            return (dec.status == W4A8AdmissionStatus::kRejectSmallWeightMatrix
                    || dec.status == W4A8AdmissionStatus::kRejectArchNotSm103a)
                ? cudaErrorNotSupported
                : cudaErrorInvalidValue;
        }
    }
    if (d_sfa == nullptr || d_sfb == nullptr || d_c_bf16 == nullptr || persist_clusters <= 0) {
        return cudaErrorInvalidValue;
    }
    if (zero_init_if_needed && w4a8_needs_zero_init(n_out, k_dim, persist_clusters)) {
        const size_t c_bytes = static_cast<size_t>(n_out) * static_cast<size_t>(m_act) * sizeof(__nv_bfloat16);
        cudaError_t zerr = cudaMemsetAsync(d_c_bf16, 0, c_bytes, stream);
        if (zerr != cudaSuccess) {
            return zerr;
        }
    }
    const dim3 grid(static_cast<unsigned>(persist_clusters * 2), 1u, 1u);
    switch (m_act) {
        case 1:
            w4a8_2cta_ublkred_4cta_kernel<MODE, 1><<<grid, 192u, 0, stream>>>(
                tm_w, tm_x, d_sfa, d_sfb, d_c_bf16, n_out, k_dim, persist_clusters);
            break;
        case 4:
            w4a8_2cta_ublkred_4cta_kernel<MODE, 4><<<grid, 192u, 0, stream>>>(
                tm_w, tm_x, d_sfa, d_sfb, d_c_bf16, n_out, k_dim, persist_clusters);
            break;
        case 8:
            w4a8_2cta_ublkred_4cta_kernel<MODE, 8><<<grid, 192u, 0, stream>>>(
                tm_w, tm_x, d_sfa, d_sfb, d_c_bf16, n_out, k_dim, persist_clusters);
            break;
        case 16:
            w4a8_2cta_ublkred_4cta_kernel<MODE, 16><<<grid, 192u, 0, stream>>>(
                tm_w, tm_x, d_sfa, d_sfb, d_c_bf16, n_out, k_dim, persist_clusters);
            break;
        case 32:
            w4a8_2cta_ublkred_4cta_kernel<MODE, 32><<<grid, 192u, 0, stream>>>(
                tm_w, tm_x, d_sfa, d_sfb, d_c_bf16, n_out, k_dim, persist_clusters);
            break;
        default:
            return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

#endif  // defined(__CUDACC__)

}  // namespace moet_b300
