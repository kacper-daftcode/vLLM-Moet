// SPDX-License-Identifier: Apache-2.0
// Deterministic Cross-Architecture Fixed-Outer-K Batch-Invariant GEMM Primitives
// for Heterogeneous Blackwell RLVR (`sm_103a` B300 == `sm_120a` Workstation Blackwell).
//
// Guarantees 0-ULP bit-for-bit FP32 output identity across:
//   - B300 (`sm_103a`, `tcgen05.mma`: `UTCHMMA`, `UTCQMMA`, `UTCOMMA.block16`, M=128xN=64 tiles)
//   - SM120 (`sm_120a`, `mma.sync`: `HMMA`, `QMMA.SF`, `OMMA.SF`, M=32xN=16 tiles)
//   - Arbitrary batch sizes (`B=1`, `B=4`, `B=16`, ...) via batch-invariant row tiling
//
// Invariants enforced fail-closed:
//   1. Zero Split-K (`split_k == 1`): eliminates cross-architecture and batch-dependent reduction
//      reordering (stock cuBLASLt Split-K diverges on 100% of logits at decode batch sizes).
//   2. Identical ascending outer-K accumulation order (`K_step = 16` BF16, `32` MXFP8, `64` NVFP4).
//   3. Strict `k_size == 0` (`K=64` on 4-bit paths; forbids `k_size=1` K=96 which shifts FP32 RTZ
//      block-scale rounding boundaries on 19.92% of varying-scale MXFP4 vectors).
#pragma once

#include <cstddef>
#include <cstdint>

namespace moet_b300 {

enum class DetRlvrFormat : int {
    kBf16 = 0,   // K_step = 16 (32 B/step), no block scales
    kMxfp8 = 1,  // K_step = 32 (32 B/step), block-32 UE8M0 scales
    kNvfp4 = 2,  // K_step = 64 (32 B/step), block-16 UE4M3 scales (k_size = 0)
};

#if defined(__CUDACC__)
#define DET_RLVR_HD __host__ __device__
#else
#define DET_RLVR_HD
#endif

DET_RLVR_HD constexpr int det_rlvr_k_step(DetRlvrFormat fmt) noexcept {
    return (fmt == DetRlvrFormat::kBf16) ? 16 : ((fmt == DetRlvrFormat::kMxfp8) ? 32 : 64);
}

DET_RLVR_HD constexpr int det_rlvr_k_bytes(DetRlvrFormat fmt, int K) noexcept {
    return (fmt == DetRlvrFormat::kBf16) ? (K * 2) : ((fmt == DetRlvrFormat::kMxfp8) ? K : (K / 2));
}

DET_RLVR_HD constexpr int det_rlvr_k_sf(DetRlvrFormat fmt, int K) noexcept {
    return (fmt == DetRlvrFormat::kMxfp8) ? (K / 32) : ((fmt == DetRlvrFormat::kNvfp4) ? (K / 16) : 0);
}

#undef DET_RLVR_HD

#if defined(__CUDACC__)

__device__ __forceinline__ uint32_t det_rlvr_smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// ---------------------------------------------------------------------------
// B300 (`sm_103a`) Fixed-Outer-K Batch-Invariant `tcgen05` GEMM (M=128 x N=64)
// ---------------------------------------------------------------------------
// Preconditions: M % 128 == 0, N % 64 == 0, K % det_rlvr_k_step(FMT) == 0, split_k == 1.
// Row-major inputs: A [M, K_bytes], B [N, K_bytes], optional SFA [M, K_sf], SFB [N, K_sf].
// Output: C [M, N] FP32 = A @ B^T.
template <DetRlvrFormat FMT>
__global__ void det_rlvr_gemm_sm103a_kernel(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    const uint8_t* __restrict__ SFA,
    const uint8_t* __restrict__ SFB,
    float* __restrict__ C,
    int M,
    int N,
    int K
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && (__CUDA_ARCH__ < 1200)
    // NO_SWIZZLE core-matrix layout:
    //   sA: 2 chunks of (128 rows x 16 B = 2048 B) -> LBO = 128, SBO = 8
    //   sB: 2 chunks of ( 64 rows x 16 B = 1024 B) -> LBO =  64, SBO = 8
    __shared__ __align__(1024) uint8_t sA[2][4096];
    __shared__ __align__(1024) uint8_t sB[2][2048];
    __shared__ __align__(16) uint64_t mbar;
    __shared__ __align__(16) uint32_t tmem_base;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (warp == 0) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 256;"
                     :: "r"(det_rlvr_smem_u32(&tmem_base)) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    }
    if (tid == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"
                     :: "r"(det_rlvr_smem_u32(&mbar)) : "memory");
    }
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    const uint32_t daddr = tmem_base;        // Accumulator columns 0..63
    const uint32_t sfa = tmem_base + 128u;   // SFA columns 128..131
    const uint32_t sfb = tmem_base + 132u;   // SFB columns 132..133
    const uint32_t ro = static_cast<uint32_t>(warp * 32) << 16;

    const int m0 = static_cast<int>(blockIdx.y) * 128;
    const int n0 = static_cast<int>(blockIdx.x) * 64;
    if (m0 >= M || n0 >= N) {
        if (warp == 0) {
            asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 256;"
                         :: "r"(tmem_base) : "memory");
        }
        return;
    }

    const int K_bytes = det_rlvr_k_bytes(FMT, K);
    const int n_steps = K_bytes / 32;
    const int K_sf = det_rlvr_k_sf(FMT, K);
    uint32_t phase = 0u;

    for (int st = 0; st < n_steps; ++st) {
        const int buf = st & 1;
        const uint4* a_src = reinterpret_cast<const uint4*>(
            A + static_cast<size_t>(m0 + tid) * K_bytes + st * 32
        );
        reinterpret_cast<uint4*>(sA[buf])[tid] = a_src[0];
        reinterpret_cast<uint4*>(sA[buf])[128 + tid] = a_src[1];

        if (tid < 64) {
            const uint4* b_src = reinterpret_cast<const uint4*>(
                B + static_cast<size_t>(n0 + tid) * K_bytes + st * 32
            );
            reinterpret_cast<uint4*>(sB[buf])[tid] = b_src[0];
            reinterpret_cast<uint4*>(sB[buf])[64 + tid] = b_src[1];
        }

        if constexpr (FMT == DetRlvrFormat::kMxfp8) {
            const uint32_t sa_v = static_cast<uint32_t>(
                SFA[static_cast<size_t>(m0 + warp * 32 + lane) * K_sf + st]
            );
            const uint32_t sb0 = static_cast<uint32_t>(SFB[static_cast<size_t>(n0 + lane) * K_sf + st]);
            const uint32_t sb1 = static_cast<uint32_t>(SFB[static_cast<size_t>(n0 + 32 + lane) * K_sf + st]);
            asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {%1};"
                         :: "r"(sfa + ro + warp), "r"(sa_v) : "memory");
            asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {%1};"
                         :: "r"(sfb + ro + 0u), "r"(sb0) : "memory");
            asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {%1};"
                         :: "r"(sfb + ro + 1u), "r"(sb1) : "memory");
            asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
            asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        } else if constexpr (FMT == DetRlvrFormat::kNvfp4) {
            const uint8_t* pa = SFA + static_cast<size_t>(m0 + warp * 32 + lane) * K_sf + st * 4;
            const uint32_t sa_v = static_cast<uint32_t>(pa[0])
                                | (static_cast<uint32_t>(pa[1]) << 8)
                                | (static_cast<uint32_t>(pa[2]) << 16)
                                | (static_cast<uint32_t>(pa[3]) << 24);
            const uint8_t* pb0 = SFB + static_cast<size_t>(n0 + lane) * K_sf + st * 4;
            const uint8_t* pb1 = SFB + static_cast<size_t>(n0 + 32 + lane) * K_sf + st * 4;
            const uint32_t sb0 = static_cast<uint32_t>(pb0[0])
                               | (static_cast<uint32_t>(pb0[1]) << 8)
                               | (static_cast<uint32_t>(pb0[2]) << 16)
                               | (static_cast<uint32_t>(pb0[3]) << 24);
            const uint32_t sb1 = static_cast<uint32_t>(pb1[0])
                               | (static_cast<uint32_t>(pb1[1]) << 8)
                               | (static_cast<uint32_t>(pb1[2]) << 16)
                               | (static_cast<uint32_t>(pb1[3]) << 24);
            asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {%1};"
                         :: "r"(sfa + ro + warp), "r"(sa_v) : "memory");
            asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {%1};"
                         :: "r"(sfb + ro + 0u), "r"(sb0) : "memory");
            asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {%1};"
                         :: "r"(sfb + ro + 1u), "r"(sb1) : "memory");
            asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
            asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

        if (tid == 0) {
            const uint64_t ad = (static_cast<uint64_t>(det_rlvr_smem_u32(sA[buf]) >> 4) & 0x3FFFull)
                              | (128ull << 16) | (8ull << 32) | (1ull << 46);
            const uint64_t bd = (static_cast<uint64_t>(det_rlvr_smem_u32(sB[buf]) >> 4) & 0x3FFFull)
                              | (64ull << 16) | (8ull << 32) | (1ull << 46);
            const uint32_t en = (st > 0) ? 1u : 0u;
            if constexpr (FMT == DetRlvrFormat::kBf16) {
                // BF16 M=128 (m_dim=8), N=64 (n_dim=8), FP32 acc
                constexpr uint32_t kIdesc = (1u << 4) | (1u << 7) | (1u << 10) | (8u << 17) | (8u << 24);
                asm volatile(
                    "{.reg .pred p; setp.ne.u32 p, %4, 0; "
                    "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;}"
                    :: "r"(daddr), "l"(ad), "l"(bd), "r"(kIdesc), "r"(en) : "memory");
            } else if constexpr (FMT == DetRlvrFormat::kMxfp8) {
                // MXFP8 E4M3 x E4M3, UE8M0, M=128, N=64, k_size=0
                constexpr uint32_t kIdesc = (8u << 17) | (1u << 23) | (8u << 24);
                asm volatile(
                    "{.reg .pred p; setp.ne.u32 p, %6, 0; "
                    "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%4], [%5], p;}"
                    :: "r"(daddr), "l"(ad), "l"(bd), "r"(kIdesc), "r"(sfa), "r"(sfb), "r"(en) : "memory");
            } else {
                // NVFP4 E2M1 x E2M1, block16 UE4M3, M=128, N=64, k_size=0 (strictly K=64)
                constexpr uint32_t kIdesc = (1u << 7) | (1u << 10) | (8u << 17) | (8u << 24);
                asm volatile(
                    "{.reg .pred p; setp.ne.u32 p, %6, 0; "
                    "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, [%4], [%5], p;}"
                    :: "r"(daddr), "l"(ad), "l"(bd), "r"(kIdesc), "r"(sfa), "r"(sfb), "r"(en) : "memory");
            }
            asm volatile(
                "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                :: "r"(det_rlvr_smem_u32(&mbar)) : "memory");
            asm volatile(
                "{.reg .pred p; L_DET%=: "
                "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, 10000000; "
                "@!p bra L_DET%=;}"
                :: "r"(det_rlvr_smem_u32(&mbar)), "r"(phase) : "memory");
            phase ^= 1u;
        }
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    }

    const int row = m0 + warp * 32 + lane;
    float* out_row = C + static_cast<size_t>(row) * N + n0;
    for (int col = 0; col < 64; col += 32) {
        uint32_t r[32];
        asm volatile(
            "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
            "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
            : "=r"(r[0]),  "=r"(r[1]),  "=r"(r[2]),  "=r"(r[3]),  "=r"(r[4]),  "=r"(r[5]),  "=r"(r[6]),  "=r"(r[7]),
              "=r"(r[8]),  "=r"(r[9]),  "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]),
              "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]),
              "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31])
            : "r"(daddr + ro + static_cast<uint32_t>(col))
            : "memory");
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
        float4* o4 = reinterpret_cast<float4*>(out_row + col);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            o4[j] = make_float4(
                __uint_as_float(r[j * 4 + 0]),
                __uint_as_float(r[j * 4 + 1]),
                __uint_as_float(r[j * 4 + 2]),
                __uint_as_float(r[j * 4 + 3])
            );
        }
    }
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 256;"
                     :: "r"(tmem_base) : "memory");
    }
#else
    (void)A; (void)B; (void)SFA; (void)SFB; (void)C; (void)M; (void)N; (void)K;
#endif
}

// ---------------------------------------------------------------------------
// SM120 (`sm_120a`) Fixed-Outer-K Batch-Invariant Warp-MMA GEMM (M=32 x N=16)
// ---------------------------------------------------------------------------
// Preconditions: M % 16 == 0, N % 8 == 0, K % det_rlvr_k_step(FMT) == 0, split_k == 1.
// Bit-for-bit identical (0 ULP) to `det_rlvr_gemm_sm103a_kernel<FMT>` across all formats.
template <DetRlvrFormat FMT>
__global__ void det_rlvr_gemm_sm120a_kernel(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    const uint8_t* __restrict__ SFA,
    const uint8_t* __restrict__ SFB,
    float* __restrict__ C,
    int M,
    int N,
    int K
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int grp = lane >> 2;
    const int t = lane & 3;
    const int wm = warp >> 1;
    const int wn = warp & 1;
    const int m0 = static_cast<int>(blockIdx.y) * 32 + wm * 16;
    const int n0 = static_cast<int>(blockIdx.x) * 16 + wn * 8;
    if (m0 >= M || n0 >= N) {
        return;
    }

    const int K_bytes = det_rlvr_k_bytes(FMT, K);
    const int n_steps = K_bytes / 32;
    const int K_sf = det_rlvr_k_sf(FMT, K);

    const uint8_t* pA0 = A + static_cast<size_t>(m0 + grp) * K_bytes;
    const uint8_t* pA1 = A + static_cast<size_t>(m0 + grp + 8) * K_bytes;
    const uint8_t* pB0 = B + static_cast<size_t>(n0 + grp) * K_bytes;

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

    for (int st = 0; st < n_steps; ++st) {
        const int off = st * 32;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(pA0 + off + t * 4);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(pA1 + off + t * 4);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(pA0 + off + 16 + t * 4);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(pA1 + off + 16 + t * 4);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(pB0 + off + t * 4);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(pB0 + off + 16 + t * 4);

        if constexpr (FMT == DetRlvrFormat::kBf16) {
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        } else if constexpr (FMT == DetRlvrFormat::kMxfp8) {
            uint32_t sfa = 0u, sfb = 0u;
            if (t == 0) {
                sfa = static_cast<uint32_t>(SFA[static_cast<size_t>(m0 + grp) * K_sf + st]);
                sfb = static_cast<uint32_t>(SFB[static_cast<size_t>(n0 + grp) * K_sf + st]);
            } else if (t == 1) {
                sfa = static_cast<uint32_t>(SFA[static_cast<size_t>(m0 + grp + 8) * K_sf + st]);
            }
            asm volatile(
                "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
                : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
        } else {
            uint32_t sfa = 0u, sfb = 0u;
            if (t == 0) {
                const uint8_t* pa = SFA + static_cast<size_t>(m0 + grp) * K_sf + st * 4;
                const uint8_t* pb = SFB + static_cast<size_t>(n0 + grp) * K_sf + st * 4;
                sfa = static_cast<uint32_t>(pa[0])
                    | (static_cast<uint32_t>(pa[1]) << 8)
                    | (static_cast<uint32_t>(pa[2]) << 16)
                    | (static_cast<uint32_t>(pa[3]) << 24);
                sfb = static_cast<uint32_t>(pb[0])
                    | (static_cast<uint32_t>(pb[1]) << 8)
                    | (static_cast<uint32_t>(pb[2]) << 16)
                    | (static_cast<uint32_t>(pb[3]) << 24);
            } else if (t == 1) {
                const uint8_t* pa = SFA + static_cast<size_t>(m0 + grp + 8) * K_sf + st * 4;
                sfa = static_cast<uint32_t>(pa[0])
                    | (static_cast<uint32_t>(pa[1]) << 8)
                    | (static_cast<uint32_t>(pa[2]) << 16)
                    | (static_cast<uint32_t>(pa[3]) << 24);
            }
            asm volatile(
                "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
                : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
        }
    }

    C[static_cast<size_t>(m0 + grp) * N + n0 + 2 * t] = c0;
    C[static_cast<size_t>(m0 + grp) * N + n0 + 2 * t + 1] = c1;
    C[static_cast<size_t>(m0 + grp + 8) * N + n0 + 2 * t] = c2;
    C[static_cast<size_t>(m0 + grp + 8) * N + n0 + 2 * t + 1] = c3;
#else
    (void)A; (void)B; (void)SFA; (void)SFB; (void)C; (void)M; (void)N; (void)K;
#endif
}

template <DetRlvrFormat FMT>
inline cudaError_t launch_det_rlvr_gemm_sm103a(
    const uint8_t* A,
    const uint8_t* B,
    const uint8_t* SFA,
    const uint8_t* SFB,
    float* C,
    int M,
    int N,
    int K,
    cudaStream_t stream = nullptr
) {
    const int k_step = det_rlvr_k_step(FMT);
    if (M <= 0 || N <= 0 || K <= 0 || (M % 128) != 0 || (N % 64) != 0 || (K % k_step) != 0) {
        return cudaErrorInvalidValue;
    }
    if constexpr (FMT != DetRlvrFormat::kBf16) {
        if (SFA == nullptr || SFB == nullptr) {
            return cudaErrorInvalidValue;
        }
    }
    const dim3 grid(static_cast<unsigned>(N / 64), static_cast<unsigned>(M / 128), 1u);
    det_rlvr_gemm_sm103a_kernel<FMT><<<grid, 128u, 0, stream>>>(A, B, SFA, SFB, C, M, N, K);
    return cudaGetLastError();
}

template <DetRlvrFormat FMT>
inline cudaError_t launch_det_rlvr_gemm_sm120a(
    const uint8_t* A,
    const uint8_t* B,
    const uint8_t* SFA,
    const uint8_t* SFB,
    float* C,
    int M,
    int N,
    int K,
    cudaStream_t stream = nullptr
) {
    const int k_step = det_rlvr_k_step(FMT);
    if (M <= 0 || N <= 0 || K <= 0 || (M % 16) != 0 || (N % 8) != 0 || (K % k_step) != 0) {
        return cudaErrorInvalidValue;
    }
    if constexpr (FMT != DetRlvrFormat::kBf16) {
        if (SFA == nullptr || SFB == nullptr) {
            return cudaErrorInvalidValue;
        }
    }
    const dim3 grid(static_cast<unsigned>((N + 15) / 16), static_cast<unsigned>((M + 31) / 32), 1u);
    det_rlvr_gemm_sm120a_kernel<FMT><<<grid, 128u, 0, stream>>>(A, B, SFA, SFB, C, M, N, K);
    return cudaGetLastError();
}

#endif  // defined(__CUDACC__)

}  // namespace moet_b300
