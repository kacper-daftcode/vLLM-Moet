// SPDX-License-Identifier: Apache-2.0
// GLM-5.4 SM120 (RTX PRO 6000 Blackwell, sm_120a) Fused MoE Router GEMV/GEMM
// + Split-K Reduce + FP32 Sigmoid + e_score_correction_bias + Exact Top-8 + Renorm + Scale.
//
// Replaces 3 separate kernels per MoE layer (103 MoE layers/step):
//   1. cutlass_80_wmma_tensorop_s161616gemm_bf16 / s16816gemm_bf16
//   2. cublasLt::splitKreduce_kernel
//   3. vllm::moe::single_group_topk_block_kernel<float, float, int, SIGMOID, 256, 8>
//
// v5 SM120 Silicon Architecture (0 register spills across all kernels):
//   - Early SM120 PDL: Producer issues `griddepcontrol.launch_dependents` at kernel entry
//     so consumer CTA launch/scheduling + `bias`/`is_padding` preloads completely overlap
//     with the GEMV/GEMM K-loop; consumer executes `griddepcontrol.wait` right before
//     reading `workspace_partials`.
//   - T = 1: Zero-spill Split-K BF16->FP32 GEMV with L2::evict_first on W_gate.
//   - T = 2..64: 4-stage 1-barrier cp.async + XOR-swizzled SMEM + ldmatrix + mma.m16n8k16
//     (16x32 & 32x32 tiles) with conditional L2::evict_first on W when m_tiles == 1.
//   - T = 64..4096: High-reuse 64x64 (64 KB dyn SMEM) & 64x128 (96 KB dyn SMEM) 4-stage
//     BK=64 Tensor-Core tiles cutting L2 traffic by 2x-4x.
//   - 256-Thread-Per-Token Bitonic Top-8 Epilogue (1 thread/expert, 0 spills, 40 regs).
//   - Zero atomicAdd on floats, zero cudaMemsetAsync, 100% deterministic & CUDA-Graph safe.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace glm54_router_sm120 {

static constexpr int kExperts = 256;
static constexpr int kTopK = 8;
static constexpr int kHidden = 6144;

// ---------------------------------------------------------------------------
// PTX helpers (SM120 / Blackwell, CUDA 13)
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint64_t make_l2_evict_first_policy() {
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
}

__device__ __forceinline__ uint4 ld_global_nc_evict_first_u4(const uint4* ptr, uint64_t policy) {
    uint4 v;
    asm volatile(
        "ld.global.nc.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(policy));
    return v;
}

__device__ __forceinline__ uint4 ld_global_nc_u4(const uint4* ptr) {
    uint4 v;
    asm volatile(
        "ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

template <bool L2_EF>
__device__ __forceinline__ void cp_async_cg_16_w(
    uint32_t smem_addr, const void* gmem_ptr, uint64_t policy) {
    if constexpr (L2_EF) {
        asm volatile(
            "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
            :: "r"(smem_addr), "l"(gmem_ptr), "l"(policy));
    } else {
        asm volatile(
            "cp.async.cg.shared.global [%0], [%1], 16;"
            :: "r"(smem_addr), "l"(gmem_ptr));
    }
}

__device__ __forceinline__ void cp_async_cg_16_zero(
    uint32_t smem_addr, const void* gmem_ptr, bool valid) {
    int src_size = valid ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N));
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, uint32_t smem_addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
        : "=r"(r0), "=r"(r1)
        : "r"(smem_addr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float fast_sigmoid_f32(float x) {
    return __fdividef(1.0f, 1.0f + __expf(-x));
}

__device__ __forceinline__ float dot_bf16x8_f32(uint4 a, uint4 b, float acc) {
    __nv_bfloat162 a0 = *reinterpret_cast<const __nv_bfloat162*>(&a.x);
    __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&b.x);
    float2 fa0 = __bfloat1622float2(a0), fb0 = __bfloat1622float2(b0);
    acc = fmaf(fa0.x, fb0.x, acc);
    acc = fmaf(fa0.y, fb0.y, acc);

    __nv_bfloat162 a1 = *reinterpret_cast<const __nv_bfloat162*>(&a.y);
    __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&b.y);
    float2 fa1 = __bfloat1622float2(a1), fb1 = __bfloat1622float2(b1);
    acc = fmaf(fa1.x, fb1.x, acc);
    acc = fmaf(fa1.y, fb1.y, acc);

    __nv_bfloat162 a2 = *reinterpret_cast<const __nv_bfloat162*>(&a.z);
    __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&b.z);
    float2 fa2 = __bfloat1622float2(a2), fb2 = __bfloat1622float2(b2);
    acc = fmaf(fa2.x, fb2.x, acc);
    acc = fmaf(fa2.y, fb2.y, acc);

    __nv_bfloat162 a3 = *reinterpret_cast<const __nv_bfloat162*>(&a.w);
    __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&b.w);
    float2 fa3 = __bfloat1622float2(a3), fb3 = __bfloat1622float2(b3);
    acc = fmaf(fa3.x, fb3.x, acc);
    acc = fmaf(fa3.y, fb3.y, acc);
    return acc;
}

__device__ __forceinline__ bool better_expert(float va, int ea, float vb, int eb) {
    return (va > vb) || (va == vb && ea < eb);
}

__device__ __forceinline__ void warp_bitonic_step(
    float& v, int& e, float& r, int stride, bool ascending_dir)
{
    float ov = __shfl_xor_sync(0xFFFFFFFFu, v, stride);
    int oe = __shfl_xor_sync(0xFFFFFFFFu, e, stride);
    float oraw = __shfl_xor_sync(0xFFFFFFFFu, r, stride);
    const bool is_hi = ((threadIdx.x & stride) != 0);
    const bool want_better = (is_hi == ascending_dir);
    const bool other_is_better = better_expert(ov, oe, v, e);
    if (want_better ? other_is_better : !other_is_better) {
        v = ov;
        e = oe;
        r = oraw;
    }
}

__device__ __forceinline__ void warp_bitonic_sort32_desc(float& v, int& e, float& r) {
    const int lane = threadIdx.x & 31;
    warp_bitonic_step(v, e, r, 1, (lane & 2) != 0);
    warp_bitonic_step(v, e, r, 2, (lane & 4) != 0);
    warp_bitonic_step(v, e, r, 1, (lane & 4) != 0);
    warp_bitonic_step(v, e, r, 4, (lane & 8) != 0);
    warp_bitonic_step(v, e, r, 2, (lane & 8) != 0);
    warp_bitonic_step(v, e, r, 1, (lane & 8) != 0);
    warp_bitonic_step(v, e, r, 8, (lane & 16) != 0);
    warp_bitonic_step(v, e, r, 4, (lane & 16) != 0);
    warp_bitonic_step(v, e, r, 2, (lane & 16) != 0);
    warp_bitonic_step(v, e, r, 1, (lane & 16) != 0);
    warp_bitonic_step(v, e, r, 16, false);
    warp_bitonic_step(v, e, r, 8,  false);
    warp_bitonic_step(v, e, r, 4,  false);
    warp_bitonic_step(v, e, r, 2,  false);
    warp_bitonic_step(v, e, r, 1,  false);
}

// ---------------------------------------------------------------------------
// Kernel 1: Small-Batch Split-K BF16->FP32 GEMV (Early-PDL producer, 0 spills)
// ---------------------------------------------------------------------------
template <int MAX_T, int THREADS, int SPLIT_K>
__global__ __launch_bounds__(THREADS, 4)
void k_glm54_router_gemv_pdl_sm120(
    const __nv_bfloat16* __restrict__ hidden_states,
    const __nv_bfloat16* __restrict__ weight,
    float* __restrict__ workspace_partials,
    int num_tokens)
{
    static_assert(kHidden % (8 * THREADS * SPLIT_K) == 0);
    constexpr int kVecPerThread = kHidden / (8 * THREADS * SPLIT_K);
    constexpr int kNumWarps = THREADS / 32;
    constexpr int kSliceVecs = kHidden / (8 * SPLIT_K);
    constexpr int kRowVecs = kHidden / 8;

    const int tid = threadIdx.x;
    // Early PDL: start scheduling Top-8 consumer CTAs while GEMV streams W_gate!
    if (tid == 0) pdl_launch_dependents();

    const int e = blockIdx.x;
    const int sk = blockIdx.y;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    const uint64_t l2_ef = make_l2_evict_first_policy();
    const uint4* w_row = reinterpret_cast<const uint4*>(
        weight + static_cast<int64_t>(e) * kHidden);
    const uint4* x_base = reinterpret_cast<const uint4*>(hidden_states);
    const int base_vec = sk * kSliceVecs + tid;

    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    if (num_tokens == MAX_T) {
#pragma unroll
        for (int v = 0; v < kVecPerThread; ++v) {
            const int col_vec = base_vec + v * THREADS;
            uint4 wv = ld_global_nc_evict_first_u4(w_row + col_vec, l2_ef);
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                uint4 xv = ld_global_nc_u4(x_base + t * kRowVecs + col_vec);
                acc[t] = dot_bf16x8_f32(wv, xv, acc[t]);
            }
        }
    } else {
        for (int v = 0; v < kVecPerThread; ++v) {
            const int col_vec = base_vec + v * THREADS;
            uint4 wv = ld_global_nc_evict_first_u4(w_row + col_vec, l2_ef);
            for (int t = 0; t < num_tokens; ++t) {
                uint4 xv = ld_global_nc_u4(x_base + t * kRowVecs + col_vec);
                acc[t] = dot_bf16x8_f32(wv, xv, acc[t]);
            }
        }
    }

    __shared__ float smem_red[MAX_T][kNumWarps];
    for (int t = 0; t < num_tokens; ++t) {
        float val = acc[t];
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            val += __shfl_xor_sync(0xFFFFFFFFu, val, off);
        }
        if (lane == 0) smem_red[t][wid] = val;
    }
    __syncthreads();

    if (tid < num_tokens) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < kNumWarps; ++w) sum += smem_red[tid][w];
        float* dst = workspace_partials +
            (static_cast<int64_t>(sk) * MAX_T + tid) * kExperts + e;
        *dst = (SPLIT_K == 1) ? fast_sigmoid_f32(sum) : sum;
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: 4-Stage 1-Barrier SM120 BF16 Tensor-Core Router GEMM (Early-PDL)
//
// Uses `extern __shared__` dynamic SMEM so tiles up to 96 KB (64x128x64x4!)
// launch cleanly on SM120's 100 KB/SM shared memory!
// ---------------------------------------------------------------------------
template <int BM, int BN, int BK, int STAGES, int WARPS_M, int WARPS_N, int WARPS_K, int SPLIT_K, bool L2_EF_W, int MIN_BLKS>
__global__ __launch_bounds__(WARPS_M * WARPS_N * WARPS_K * 32, MIN_BLKS)
void k_glm54_router_tc_v5_pdl_sm120(
    const __nv_bfloat16* __restrict__ hidden_states,
    const __nv_bfloat16* __restrict__ weight,
    float* __restrict__ workspace_partials,
    int num_tokens,
    int K)
{
    static_assert(BK == 64 && STAGES == 4);
    static_assert(WARPS_K == 1 || WARPS_K == 2);
    constexpr int kThreads = WARPS_M * WARPS_N * WARPS_K * 32;
    constexpr int kWarpM = BM / WARPS_M;       // 16
    constexpr int kWarpN = BN / WARPS_N;       // 16, 32, or 64
    constexpr int kMmaN = kWarpN / 8;          // 2, 4, or 8 independent MMAs/warp
    constexpr int kChunksPerRow = BK / 8;      // 8
    constexpr int kSwzMask = 7;
    constexpr int kKSteps = (BK / 16) / WARPS_K;
    static_assert(kWarpM == 16 && kKSteps >= 1);
    static_assert((BM * kChunksPerRow) % kThreads == 0);
    static_assert((BN * kChunksPerRow) % kThreads == 0);

    const int tid = threadIdx.x;
    // Early PDL: launch dependent Top-8 grid immediately so it hides launch latency & preloads bias!
    if (tid == 0) pdl_launch_dependents();

    const int n_tile = blockIdx.x;
    const int m_tile = blockIdx.y;
    const int sk = blockIdx.z;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int warp_k = wid % WARPS_K;
    const int warp_mn = wid / WARPS_K;
    const int warp_m = warp_mn / WARPS_N;
    const int warp_n = warp_mn % WARPS_N;

    const int m0 = m_tile * BM;
    const int n0 = n_tile * BN;

    const int total_k_tiles = K / BK;
    const int k_tiles_per_split = (total_k_tiles + SPLIT_K - 1) / SPLIT_K;
    const int kt_start = sk * k_tiles_per_split;
    const int kt_end = min(kt_start + k_tiles_per_split, total_k_tiles);
    const int num_kt = max(0, kt_end - kt_start);

    extern __shared__ __align__(128) uint8_t dyn_smem[];
    auto smem_A = reinterpret_cast<__nv_bfloat16 (*)[BM][BK]>(dyn_smem);
    auto smem_B = reinterpret_cast<__nv_bfloat16 (*)[BN][BK]>(
        dyn_smem + STAGES * BM * BK * sizeof(__nv_bfloat16));

    const uint64_t l2_ef = L2_EF_W ? make_l2_evict_first_policy() : 0ULL;

    constexpr int kACopies = (BM * kChunksPerRow) / kThreads;
    constexpr int kBCopies = (BN * kChunksPerRow) / kThreads;
    constexpr int kRowsPerStep = kThreads / kChunksPerRow;
    const int cp_chunk = tid & kSwzMask;
    const int cp_row_base = tid >> 3;

    auto issue_stage = [&](int stage, int kt) {
        const int k_off = kt * BK + cp_chunk * 8;
#pragma unroll
        for (int i = 0; i < kACopies; ++i) {
            const int r = cp_row_base + i * kRowsPerStep;
            const int swz = (cp_chunk ^ (r & kSwzMask)) * 8;
            const int gm = m0 + r;
            const bool valid = gm < num_tokens;
            uint32_t sA = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_A[stage][r][swz]));
            const __nv_bfloat16* gA = hidden_states + static_cast<int64_t>(valid ? gm : 0) * K + k_off;
            cp_async_cg_16_zero(sA, gA, valid);
        }
#pragma unroll
        for (int i = 0; i < kBCopies; ++i) {
            const int r = cp_row_base + i * kRowsPerStep;
            const int swz = (cp_chunk ^ (r & kSwzMask)) * 8;
            uint32_t sB = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_B[stage][r][swz]));
            const __nv_bfloat16* gB = weight + static_cast<int64_t>(n0 + r) * K + k_off;
            cp_async_cg_16_w<L2_EF_W>(sB, gB, l2_ef);
        }
        cp_async_commit();
    };

    float d0[kMmaN], d1[kMmaN], d2[kMmaN], d3[kMmaN];
#pragma unroll
    for (int ni = 0; ni < kMmaN; ++ni) {
        d0[ni] = 0.0f; d1[ni] = 0.0f; d2[ni] = 0.0f; d3[ni] = 0.0f;
    }

    const int ldm_a_row = warp_m * 16 + (lane & 15);
    const int ldm_a_cbase = (lane >> 4) & 1;
    const int ldm_b_row_base = warp_n * kWarpN + (lane & 7);
    const int ldm_b_cbase = (lane >> 3) & 1;

    // 4-stage, 2-in-flight, 1-barrier WAR-safe pipeline
    if (num_kt > 0) issue_stage(0, kt_start);
    if (num_kt > 1) issue_stage(1, kt_start + 1);

    for (int step = 0; step < num_kt; ++step) {
        const int r_stage = step & 3;
        const int w_stage = (step + 2) & 3;
        if (step + 2 < num_kt) {
            issue_stage(w_stage, kt_start + step + 2);
            cp_async_wait<2>();
        } else if (step + 1 < num_kt) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < kKSteps; ++ks) {
            const int kk = warp_k * kKSteps + ks;
            const int a_c = (kk * 2 + ldm_a_cbase) ^ (ldm_a_row & kSwzMask);
            uint32_t sA_addr = static_cast<uint32_t>(
                __cvta_generic_to_shared(&smem_A[r_stage][ldm_a_row][a_c * 8]));
            uint32_t ra0, ra1, ra2, ra3;
            ldmatrix_x4(ra0, ra1, ra2, ra3, sA_addr);

            uint32_t rb0[kMmaN], rb1[kMmaN];
#pragma unroll
            for (int ni = 0; ni < kMmaN; ++ni) {
                const int b_r = ldm_b_row_base + ni * 8;
                const int b_c = (kk * 2 + ldm_b_cbase) ^ (b_r & kSwzMask);
                uint32_t sB_addr = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&smem_B[r_stage][b_r][b_c * 8]));
                ldmatrix_x2(rb0[ni], rb1[ni], sB_addr);
            }
#pragma unroll
            for (int ni = 0; ni < kMmaN; ++ni) {
                mma_m16n8k16_bf16_f32(
                    d0[ni], d1[ni], d2[ni], d3[ni],
                    ra0, ra1, ra2, ra3, rb0[ni], rb1[ni]);
            }
        }
    }

    if constexpr (WARPS_K == 2) {
        __syncthreads();
        float* smem_f = reinterpret_cast<float*>(dyn_smem);
        const int grp = lane >> 2;
        const int t_in_grp = lane & 3;
        const int local_r0 = warp_m * 16 + grp;
        const int local_r1 = local_r0 + 8;
        if (warp_k == 1) {
#pragma unroll
            for (int ni = 0; ni < kMmaN; ++ni) {
                const int c = warp_n * kWarpN + ni * 8 + t_in_grp * 2;
                smem_f[local_r0 * BN + c]     = d0[ni];
                smem_f[local_r0 * BN + c + 1] = d1[ni];
                smem_f[local_r1 * BN + c]     = d2[ni];
                smem_f[local_r1 * BN + c + 1] = d3[ni];
            }
        }
        __syncthreads();
        if (warp_k == 1) return;
#pragma unroll
        for (int ni = 0; ni < kMmaN; ++ni) {
            const int c = warp_n * kWarpN + ni * 8 + t_in_grp * 2;
            d0[ni] += smem_f[local_r0 * BN + c];
            d1[ni] += smem_f[local_r0 * BN + c + 1];
            d2[ni] += smem_f[local_r1 * BN + c];
            d3[ni] += smem_f[local_r1 * BN + c + 1];
        }
    }

    const int grp = lane >> 2;
    const int t_in_grp = lane & 3;
    const int local_r0 = warp_m * 16 + grp;
    const int local_r1 = local_r0 + 8;
    const int global_r0 = m0 + local_r0;
    const int global_r1 = m0 + local_r1;

    float* sk_base = workspace_partials +
        static_cast<int64_t>(m_tile * SPLIT_K + sk) * (BM * kExperts);

    if (global_r0 < num_tokens) {
        float* p0 = sk_base + local_r0 * kExperts + n0 + warp_n * kWarpN + t_in_grp * 2;
#pragma unroll
        for (int ni = 0; ni < kMmaN; ++ni) {
            float v0 = (SPLIT_K == 1) ? fast_sigmoid_f32(d0[ni]) : d0[ni];
            float v1 = (SPLIT_K == 1) ? fast_sigmoid_f32(d1[ni]) : d1[ni];
            *reinterpret_cast<float2*>(p0 + ni * 8) = make_float2(v0, v1);
        }
    }
    if (global_r1 < num_tokens) {
        float* p1 = sk_base + local_r1 * kExperts + n0 + warp_n * kWarpN + t_in_grp * 2;
#pragma unroll
        for (int ni = 0; ni < kMmaN; ++ni) {
            float v2 = (SPLIT_K == 1) ? fast_sigmoid_f32(d2[ni]) : d2[ni];
            float v3 = (SPLIT_K == 1) ? fast_sigmoid_f32(d3[ni]) : d3[ni];
            *reinterpret_cast<float2*>(p1 + ni * 8) = make_float2(v2, v3);
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: 256-Thread-Per-Token Early-PDL Split-K Reduce + Bitonic Top-8
// Preloads `is_padding[t]` and `bias[tid]` BEFORE `pdl_wait()`!
// ---------------------------------------------------------------------------
template <int BM, int SPLIT_K, bool INPUT_IS_SIGMOID>
__global__ __launch_bounds__(256, 4)
void k_glm54_router_topk8_block256_pdl_sm120(
    const float* __restrict__ workspace_partials,
    const float* __restrict__ bias,
    const bool* __restrict__ is_padding,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    int num_tokens,
    int renormalize,
    float routed_scaling_factor)
{
    const int t = blockIdx.x;
    if (t >= num_tokens) return;
    const int tid = threadIdx.x;   // expert 0..255
    const int wid = tid >> 5;
    const int lane = tid & 31;

    // Preload independent metadata BEFORE pdl_wait() (hides memory latency under GEMM!)
    const bool padded = (is_padding != nullptr) &&
        (__ldg(reinterpret_cast<const uint8_t*>(is_padding) + t) != 0);
    const float b = (bias != nullptr) ? __ldg(bias + tid) : 0.0f;

    const int m_tile = t / BM;
    const int r = t - m_tile * BM;
    constexpr int kSkStride = BM * kExperts;
    const float* base = workspace_partials +
        static_cast<int64_t>(m_tile * SPLIT_K) * kSkStride + r * kExperts + tid;

    // Wait for GEMV/TC producer to finish writing workspace_partials
    pdl_wait();

    if (padded) {
        if (tid < kTopK) {
            topk_weights[static_cast<int64_t>(t) * kTopK + tid] = 0.0f;
            topk_ids[static_cast<int64_t>(t) * kTopK + tid] = -1;
        }
        return;
    }

    float acc = 0.0f;
#pragma unroll 4
    for (int sk = 0; sk < SPLIT_K; ++sk) {
        acc += __ldg(base + sk * kSkStride);
    }

    float raw = INPUT_IS_SIGMOID ? acc : fast_sigmoid_f32(acc);
    float val = raw + b;
    int eid = tid;

    // Phase 1: 8 warps bitonic-sort 32 experts each in parallel (15 steps)
    warp_bitonic_sort32_desc(val, eid, raw);

    __shared__ float smem_val[64];
    __shared__ int smem_id[64];
    __shared__ float smem_raw[64];

    if (lane < 8) {
        const int idx = wid * 8 + lane;
        smem_val[idx] = val;
        smem_id[idx] = eid;
        smem_raw[idx] = raw;
    }
    __syncthreads();

    // Phase 2: Warps 0 & 1 sort 32 candidates each (15 steps)
    if (wid < 2) {
        const int idx = wid * 32 + lane;
        val = smem_val[idx];
        eid = smem_id[idx];
        raw = smem_raw[idx];
        warp_bitonic_sort32_desc(val, eid, raw);
        if (lane < 8) {
            smem_val[wid * 8 + lane] = val;
            smem_id[wid * 8 + lane] = eid;
            smem_raw[wid * 8 + lane] = raw;
        }
    }
    __syncthreads();

    // Phase 3: Warp 0 bitonic-merges the two sorted Top-8s (5 steps) + renorm + store!
    if (wid == 0) {
        if (lane < 16) {
            val = smem_val[lane];
            eid = smem_id[lane];
            raw = smem_raw[lane];
        } else {
            val = -INFINITY;
            eid = 999;
            raw = 0.0f;
        }
        {
            float rv = __shfl_xor_sync(0xFFFFFFFFu, val, 7);
            int re = __shfl_xor_sync(0xFFFFFFFFu, eid, 7);
            float rr = __shfl_xor_sync(0xFFFFFFFFu, raw, 7);
            if (lane >= 8 && lane < 16) {
                val = rv; eid = re; raw = rr;
            }
        }
        warp_bitonic_step(val, eid, raw, 8, false);
        warp_bitonic_step(val, eid, raw, 4, false);
        warp_bitonic_step(val, eid, raw, 2, false);
        warp_bitonic_step(val, eid, raw, 1, false);

        float scale_mult = routed_scaling_factor;
        if (renormalize) {
            float w_sum = (lane < kTopK) ? raw : 0.0f;
            w_sum += __shfl_xor_sync(0xFFFFFFFFu, w_sum, 4);
            w_sum += __shfl_xor_sync(0xFFFFFFFFu, w_sum, 2);
            w_sum += __shfl_xor_sync(0xFFFFFFFFu, w_sum, 1);
            scale_mult = (w_sum > 0.0f) ? __fdividef(routed_scaling_factor, w_sum) : 0.0f;
        }
        if (lane < kTopK) {
            topk_weights[static_cast<int64_t>(t) * kTopK + lane] = raw * scale_mult;
            topk_ids[static_cast<int64_t>(t) * kTopK + lane] = eid;
        }
    }
}

template <typename KernelFn, typename... Args>
inline cudaError_t launch_pdl(
    KernelFn kernel, dim3 grid, dim3 block, size_t dyn_smem, cudaStream_t stream, Args... args) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = dyn_smem;
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, kernel, args...);
}

template <int BM, int BN, int BK, int STAGES, int WARPS_M, int WARPS_N, int WARPS_K, int SPLIT_K, int MIN_BLKS>
inline cudaError_t dispatch_tc_v5(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    const float* bias,
    const bool* is_padding,
    float* topk_weights,
    int32_t* topk_ids,
    float* workspace_partials,
    int num_tokens,
    int K,
    int renormalize,
    float routed_scaling_factor,
    cudaStream_t stream)
{
    constexpr int kNTiles = kExperts / BN;
    constexpr int kThreads = WARPS_M * WARPS_N * WARPS_K * 32;
    constexpr size_t kSmemBytes = static_cast<size_t>(STAGES) * (BM + BN) * BK * sizeof(__nv_bfloat16);
    const int mt = (num_tokens + BM - 1) / BM;

    cudaError_t err;
    if (mt == 1) {
        auto fn = k_glm54_router_tc_v5_pdl_sm120<BM, BN, BK, STAGES, WARPS_M, WARPS_N, WARPS_K, SPLIT_K, true, MIN_BLKS>;
        if constexpr (kSmemBytes > 49152) {
            static bool set_once = false;
            if (!set_once) {
                cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmemBytes));
                set_once = true;
            }
        }
        err = launch_pdl(fn, dim3(kNTiles, 1, SPLIT_K), dim3(kThreads), kSmemBytes, stream,
                         x, w, workspace_partials, num_tokens, K);
    } else {
        auto fn = k_glm54_router_tc_v5_pdl_sm120<BM, BN, BK, STAGES, WARPS_M, WARPS_N, WARPS_K, SPLIT_K, false, MIN_BLKS>;
        if constexpr (kSmemBytes > 49152) {
            static bool set_once = false;
            if (!set_once) {
                cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmemBytes));
                set_once = true;
            }
        }
        err = launch_pdl(fn, dim3(kNTiles, mt, SPLIT_K), dim3(kThreads), kSmemBytes, stream,
                         x, w, workspace_partials, num_tokens, K);
    }
    if (err != cudaSuccess) return err;
    constexpr bool kInSig = (SPLIT_K == 1);
    return launch_pdl(
        k_glm54_router_topk8_block256_pdl_sm120<BM, SPLIT_K, kInSig>,
        dim3(num_tokens), dim3(256), 0, stream,
        workspace_partials, bias, is_padding, topk_weights, topk_ids,
        num_tokens, renormalize, routed_scaling_factor);
}

}  // namespace glm54_router_sm120

extern "C" {

cudaError_t glm54_launch_router_topk_sm120_ex(
    const void* hidden_states,
    const void* weight,
    const float* bias,
    const bool* is_padding,
    float* topk_weights,
    int32_t* topk_ids,
    float* workspace_partials,
    int32_t* workspace_counters,
    int num_tokens,
    int hidden_size,
    int num_experts,
    int top_k,
    int renormalize,
    float routed_scaling_factor,
    int mode,
    cudaStream_t stream)
{
    using namespace glm54_router_sm120;
    (void)workspace_counters;
    if (num_tokens <= 0) return cudaSuccess;
    if (num_experts != kExperts || top_k != kTopK || (hidden_size & 63) != 0) {
        return cudaErrorInvalidValue;
    }
    if (hidden_states == nullptr || weight == nullptr ||
        topk_weights == nullptr || topk_ids == nullptr ||
        workspace_partials == nullptr) {
        return cudaErrorInvalidValue;
    }

    const auto* x = reinterpret_cast<const __nv_bfloat16*>(hidden_states);
    const auto* w = reinterpret_cast<const __nv_bfloat16*>(weight);

    if (mode == 0) {
        if (hidden_size == kHidden && num_tokens <= 1) {
            mode = 1;   // GEMV_sk1 (3.97 us cold, 2.28x vs vLLM)
        } else if (num_tokens <= 16) {
            mode = 5;   // TC16x32k2_sk16 (4.54-4.57 us cold, 1.39-1.45x vs vLLM)
        } else if (num_tokens <= 64) {
            mode = 8;   // TC32x32_sk12 (4.73-5.07 us cold, 1.28-1.40x vs vLLM)
        } else if (num_tokens <= 128) {
            mode = 11;  // TC64x64_sk16 (5.77 us cold, 1.31x vs vLLM)
        } else if (num_tokens <= 256) {
            mode = 16;  // TC64x128_sk12 (8.65 us cold, 1.14x vs vLLM)
        } else if (num_tokens <= 512) {
            mode = 17;  // TC64x128_sk8
        } else {
            mode = 18;  // TC64x128_sk4 (large prefill)
        }
    }

    switch (mode) {
        case 1: {
            if (hidden_size != kHidden || num_tokens > 8) return cudaErrorInvalidValue;
            if (num_tokens == 1) {
                launch_pdl(k_glm54_router_gemv_pdl_sm120<1, 256, 1>, dim3(256, 1), dim3(256), 0, stream, x, w, workspace_partials, num_tokens);
                return launch_pdl(k_glm54_router_topk8_block256_pdl_sm120<1, 1, true>, dim3(1), dim3(256), 0, stream, workspace_partials, bias, is_padding, topk_weights, topk_ids, num_tokens, renormalize, routed_scaling_factor);
            }
            launch_pdl(k_glm54_router_gemv_pdl_sm120<8, 256, 1>, dim3(256, 1), dim3(256), 0, stream, x, w, workspace_partials, num_tokens);
            return launch_pdl(k_glm54_router_topk8_block256_pdl_sm120<8, 1, true>, dim3(num_tokens), dim3(256), 0, stream, workspace_partials, bias, is_padding, topk_weights, topk_ids, num_tokens, renormalize, routed_scaling_factor);
        }
        case 2: {
            if (hidden_size != kHidden || num_tokens > 8) return cudaErrorInvalidValue;
            if (num_tokens == 1) {
                launch_pdl(k_glm54_router_gemv_pdl_sm120<1, 128, 2>, dim3(256, 2), dim3(128), 0, stream, x, w, workspace_partials, num_tokens);
                return launch_pdl(k_glm54_router_topk8_block256_pdl_sm120<1, 2, false>, dim3(1), dim3(256), 0, stream, workspace_partials, bias, is_padding, topk_weights, topk_ids, num_tokens, renormalize, routed_scaling_factor);
            }
            launch_pdl(k_glm54_router_gemv_pdl_sm120<8, 128, 2>, dim3(256, 2), dim3(128), 0, stream, x, w, workspace_partials, num_tokens);
            return launch_pdl(k_glm54_router_topk8_block256_pdl_sm120<8, 2, false>, dim3(num_tokens), dim3(256), 0, stream, workspace_partials, bias, is_padding, topk_weights, topk_ids, num_tokens, renormalize, routed_scaling_factor);
        }
        // Small T: 16x32 (24 KB SMEM) & 16x16 (16 KB SMEM)
        case 3:  return dispatch_tc_v5<16, 32, 64, 4, 1, 2, 1, 12, 2>(x, w, bias, is_padding, topk_weights, topk_ids, workspace_partials, num_tokens, hidden_size, renormalize, routed_scaling_factor, stream);
        case 4:  return dispatch_tc_v5<16, 32, 64, 4, 1, 2, 1, 16, 2>(x, w, bias, is_padding, topk_weights, topk_ids, workspace_partials, num_tokens, hidden_size, renormalize, routed_scaling_factor, stream);
        case 5:  return dispatch_tc_v5<16, 32, 64, 4, 1, 2, 2, 16, 2>(x, w, bias, is_padding, topk_weights, topk_ids, workspace_partials, num_tokens, hidden_size, renormalize, routed_scaling_factor, stream);
        case 6:  return dispatch_tc_v5<16, 32, 64, 4, 1, 2, 1,  8, 2>(x, w, bias, is_padding, topk_weights, topk_ids, workspace_partials, num_tokens, hidden_size, renormalize, routed_scaling_factor, stream);
        case 7:  return dispatch_tc_v5<16, 16, 64, 4, 1, 1, 2, 12, 2>(x, w, bias, is_padding, topk_weights, topk_ids, workspace_partials, num_tokens, hidden_size, renormalize, routed_scaling_factor, stream);
        // Medium T: 32x32 (32 KB SMEM) & 32x64 (48 KB SMEM)
        case 8:  return dispatch_tc_v5<32, 32, 64, 4, 2, 2, 1, 12, 2>(x, w, bias, is_padding, topk_weights, topk_ids, workspace_partials, num_tokens, hidden_size, renormalize, routed_scaling_factor, stream);
        case 9:  return dispatch_tc_v5<32, 32, 64, 4, 2, 2, 1,  8, 2>(x, w, bias, is_padding, topk_weights, topk_ids, workspace_partials, num_tokens, hidden_size, renormalize, routed_scaling_factor, stream);
        case 10: return dispatch_tc_v5<32, 64, 64, 4, 2, 2, 1, 12, 2>(x, w, bias, is_padding, topk_weights, topk_ids, workspace_partials, num_tokens, hidden_size, renormalize, routed_scaling_factor, stream);
        // Large T: 64x64x64 (64 KB dyn SMEM, 1 CTA/SM, 256t = 8 warps, 4 MMAs/warp, 4-stage 1-barrier!)
        case 11: return dispatch_tc_v5<64, 64, 64, 4, 4, 2, 1, 16, 1>(x, w, bias, is_padding, topk_weights, topk_ids, workspace_partials, num_tokens, hidden_size, renormalize, routed_scaling_factor, stream);
        case 12: return dispatch_tc_v5<64, 64, 64, 4, 4, 2, 1, 12, 1>(x, w, bias, is_padding, topk_weights, topk_ids, workspace_partials, num_tokens, hidden_size, renormalize, routed_scaling_factor, stream);
        case 13: return dispatch_tc_v5<64, 64, 64, 4, 4, 2, 1,  8, 1>(x, w, bias, is_padding, topk_weights, topk_ids, workspace_partials, num_tokens, hidden_size, renormalize, routed_scaling_factor, stream);
        case 14: return dispatch_tc_v5<64, 64, 64, 4, 4, 2, 1,  6, 1>(x, w, bias, is_padding, topk_weights, topk_ids, workspace_partials, num_tokens, hidden_size, renormalize, routed_scaling_factor, stream);
        // Extra-High-Reuse Large T: 64x128x64 (96 KB dyn SMEM, 1 CTA/SM, 256t = 8 warps, 8 MMAs/warp!)
        case 15: return dispatch_tc_v5<64, 128, 64, 4, 4, 2, 1, 16, 1>(x, w, bias, is_padding, topk_weights, topk_ids, workspace_partials, num_tokens, hidden_size, renormalize, routed_scaling_factor, stream);
        case 16: return dispatch_tc_v5<64, 128, 64, 4, 4, 2, 1, 12, 1>(x, w, bias, is_padding, topk_weights, topk_ids, workspace_partials, num_tokens, hidden_size, renormalize, routed_scaling_factor, stream);
        case 17: return dispatch_tc_v5<64, 128, 64, 4, 4, 2, 1,  8, 1>(x, w, bias, is_padding, topk_weights, topk_ids, workspace_partials, num_tokens, hidden_size, renormalize, routed_scaling_factor, stream);
        case 18: return dispatch_tc_v5<64, 128, 64, 4, 4, 2, 1,  4, 1>(x, w, bias, is_padding, topk_weights, topk_ids, workspace_partials, num_tokens, hidden_size, renormalize, routed_scaling_factor, stream);
        case 19: return dispatch_tc_v5<64, 128, 64, 4, 4, 2, 1,  2, 1>(x, w, bias, is_padding, topk_weights, topk_ids, workspace_partials, num_tokens, hidden_size, renormalize, routed_scaling_factor, stream);
        case 20: return dispatch_tc_v5<64, 128, 64, 4, 4, 2, 1,  1, 1>(x, w, bias, is_padding, topk_weights, topk_ids, workspace_partials, num_tokens, hidden_size, renormalize, routed_scaling_factor, stream);
        default: return cudaErrorInvalidValue;
    }
}

cudaError_t glm54_launch_router_topk_sm120(
    const void* hidden_states,
    const void* weight,
    const float* bias,
    const bool* is_padding,
    float* topk_weights,
    int32_t* topk_ids,
    float* workspace_partials,
    int32_t* workspace_counters,
    int num_tokens,
    int hidden_size,
    int num_experts,
    int top_k,
    int renormalize,
    float routed_scaling_factor,
    cudaStream_t stream)
{
    return glm54_launch_router_topk_sm120_ex(
        hidden_states, weight, bias, is_padding,
        topk_weights, topk_ids, workspace_partials, workspace_counters,
        num_tokens, hidden_size, num_experts, top_k,
        renormalize, routed_scaling_factor, /*mode=*/0, stream);
}

}  // extern "C"
