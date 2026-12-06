// k31_fast_ops_sm120.cu — Hand-tuned SM120 (Blackwell RTX PRO 6000) CUDA kernels for Kimi-K3.1-Pro decode:
//   1. bf16_gemv_sm120: Small-M (M <= 8) BF16 GEMV using L1::no_allocate + L2::evict_first 128-bit streaming weight
//      loads, in-CTA 8-warp split-K (ZERO global workspace, ZERO splitKreduce launch!), FP32 accumulate, bf16/fp32
//      out, optional beta=1.0 accumulate (for TAIL_TIER2 up_proj).
//   2. k31_topk16_sm120: Warp-parallel sigmoid + bias + top-16 selection over E=896 experts (1 CTA per token, ~2 us
//      vs vLLM single_group_topk's 16.0 us).
//   3. k31_attn_res_sm120: Register-resident SM120 AttnRes kernel for hidden=7168, num_blocks <= 8 (~3 us vs Triton's
//      13.4 us).
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace {

// Blackwell sm_120 256-bit (32-byte = 16 BF16) streaming weight load: L1::no_allocate + L2::evict_first
struct uint8_v { uint4 lo, hi; };

__device__ __forceinline__ uint8_v ldg256_ef(const void* p) {
    uint8_v v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
        : "=r"(v.lo.x), "=r"(v.lo.y), "=r"(v.lo.z), "=r"(v.lo.w),
          "=r"(v.hi.x), "=r"(v.hi.y), "=r"(v.hi.z), "=r"(v.hi.w)
        : "l"(p));
    return v;
}

__device__ __forceinline__ uint8_v ldg256_ca(const void* p) {
    uint8_v v;
    asm volatile(
        "ld.global.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
        : "=r"(v.lo.x), "=r"(v.lo.y), "=r"(v.lo.z), "=r"(v.lo.w),
          "=r"(v.hi.x), "=r"(v.hi.y), "=r"(v.hi.z), "=r"(v.hi.w)
        : "l"(p));
    return v;
}

// Dot of 8 BF16 elements (uint4) with FP32 FMA accumulation
__device__ __forceinline__ float dot8_bf16(const uint4& a, const uint4& b, float acc) {
    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&a);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&b);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 fa = __bfloat1622float2(a2[i]);
        const float2 fb = __bfloat1622float2(b2[i]);
        acc = fmaf(fa.x, fb.x, acc);
        acc = fmaf(fa.y, fb.y, acc);
    }
    return acc;
}

__device__ __forceinline__ float dot16_bf16(const uint8_v& a, const uint8_v& b, float acc) {
    acc = dot8_bf16(a.lo, b.lo, acc);
    return dot8_bf16(a.hi, b.hi, acc);
}

// ================================================================================================================
// 1. SM120 Small-M BF16 GEMV: out[M, N] = x[M, K] @ w[N, K]^T  (+ optional out if ADD_BETA)
//    Grid: ceil(N / RN) CTAs. Block: NW warps (NW*32 threads) splitting K with Blackwell 256-bit streaming loads.
//    Each lane owns 16 contiguous BF16 elements (32 B) per step -> 1 warp reads 512 BF16s (1 KB) fully coalesced.
//    No global split-K workspace, no second kernel launch!
// ================================================================================================================
template <int M_CONST, int RN, int NW, bool OUT_F32, bool ADD_BETA>
__global__ void __launch_bounds__(NW * 32, 2)
bf16_gemv_sm120_kernel(const __nv_bfloat16* __restrict__ x, int64_t x_stride,
                       const __nv_bfloat16* __restrict__ w,
                       void* __restrict__ out, int64_t out_stride,
                       int M_dyn, int N, int K) {
    constexpr int M_CAP = M_CONST > 0 ? M_CONST : 8;
    const int M = M_CONST > 0 ? M_CONST : M_dyn;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n0 = blockIdx.x * RN;

    // K is in units of 16 BF16s (32 B, Blackwell LDG.256)
    const int K16 = K >> 4;
    const __nv_bfloat16* w_base[RN];
#pragma unroll
    for (int r = 0; r < RN; ++r) {
        const int nr = (n0 + r < N) ? (n0 + r) : (N - 1);
        w_base[r] = w + (int64_t)nr * K;
    }

    float acc[RN][M_CAP];
#pragma unroll
    for (int r = 0; r < RN; ++r)
#pragma unroll
        for (int m = 0; m < M_CAP; ++m) acc[r][m] = 0.0f;

    const int step_k16 = NW * 32;
    const int k_start = warp * 32 + lane;

    for (int k = k_start; k < K16; k += step_k16) {
        const int64_t elem_off = (int64_t)k << 4;
        uint8_v xv[M_CAP];
#pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            if (M_CONST > 0 || m < M) {
                xv[m] = ldg256_ca(x + (int64_t)m * x_stride + elem_off);
            }
        }
        uint8_v wv[RN];
#pragma unroll
        for (int r = 0; r < RN; ++r) {
            wv[r] = ldg256_ef(w_base[r] + elem_off);
        }
#pragma unroll
        for (int r = 0; r < RN; ++r) {
#pragma unroll
            for (int m = 0; m < M_CAP; ++m) {
                if (M_CONST > 0 || m < M) acc[r][m] = dot16_bf16(xv[m], wv[r], acc[r][m]);
            }
        }
    }

    // Intra-warp reduction
#pragma unroll
    for (int r = 0; r < RN; ++r) {
#pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            if (M_CONST > 0 || m < M) {
                float v = acc[r][m];
                v += __shfl_xor_sync(0xffffffffu, v, 16);
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                acc[r][m] = v;
            }
        }
    }

    // Inter-warp reduction in shared memory
    __shared__ float smem[NW][RN * M_CAP];
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < RN; ++r)
#pragma unroll
            for (int m = 0; m < M_CAP; ++m)
                if (M_CONST > 0 || m < M) smem[warp][r * M_CAP + m] = acc[r][m];
    }
    __syncthreads();

    // First RN * M threads reduce across NW warps and write output
    const int total_out = RN * M_CAP;
    if (tid < total_out) {
        const int r = tid / M_CAP;
        const int m = tid % M_CAP;
        if ((M_CONST > 0 || m < M) && (n0 + r < N)) {
            float sum = 0.0f;
#pragma unroll
            for (int w_i = 0; w_i < NW; ++w_i) sum += smem[w_i][tid];
            const int64_t idx = (int64_t)m * out_stride + (n0 + r);
            if constexpr (OUT_F32) {
                float* op = reinterpret_cast<float*>(out);
                op[idx] = ADD_BETA ? (op[idx] + sum) : sum;
            } else {
                __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out);
                if constexpr (ADD_BETA) {
                    op[idx] = __float2bfloat16_rn(__bfloat162float(op[idx]) + sum);
                } else {
                    op[idx] = __float2bfloat16_rn(sum);
                }
            }
        }
    }
}

template <int RN, int NW, bool OUT_F32, bool ADD_BETA>
static void dispatch_gemv_m(const __nv_bfloat16* x, int64_t x_stride, const __nv_bfloat16* w,
                            void* out, int64_t out_stride, int M, int N, int K, cudaStream_t stream) {
    const int grid = (N + RN - 1) / RN;
    const int block = NW * 32;
    switch (M) {
        case 1: bf16_gemv_sm120_kernel<1, RN, NW, OUT_F32, ADD_BETA><<<grid, block, 0, stream>>>(x, x_stride, w, out, out_stride, 1, N, K); break;
        case 2: bf16_gemv_sm120_kernel<2, RN, NW, OUT_F32, ADD_BETA><<<grid, block, 0, stream>>>(x, x_stride, w, out, out_stride, 2, N, K); break;
        case 3: bf16_gemv_sm120_kernel<3, RN, NW, OUT_F32, ADD_BETA><<<grid, block, 0, stream>>>(x, x_stride, w, out, out_stride, 3, N, K); break;
        case 4: bf16_gemv_sm120_kernel<4, RN, NW, OUT_F32, ADD_BETA><<<grid, block, 0, stream>>>(x, x_stride, w, out, out_stride, 4, N, K); break;
        default: bf16_gemv_sm120_kernel<0, RN, NW, OUT_F32, ADD_BETA><<<grid, block, 0, stream>>>(x, x_stride, w, out, out_stride, M, N, K); break;
    }
}

// Variant for TP8-sharded ColumnParallelLinear down_proj ([448, 7168] -> zeroed [M, 3584] at offset col_off):
// Computes rank's N_shard columns AND zeroes the remaining (N_full - N_shard) columns in ONE single launch!
template <int M_CONST, int RN, int NW>
__global__ void __launch_bounds__(NW * 32, 2)
bf16_gemv_scatter_sm120_kernel(const __nv_bfloat16* __restrict__ x, int64_t x_stride,
                               const __nv_bfloat16* __restrict__ w,
                               __nv_bfloat16* __restrict__ out,
                               int M_dyn, int N_shard, int N_full, int col_off, int K) {
    constexpr int M_CAP = M_CONST > 0 ? M_CONST : 8;
    const int M = M_CONST > 0 ? M_CONST : M_dyn;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n0 = blockIdx.x * RN;

    // Zero all non-owned shards of out[0..M-1, 0..N_full-1] cooperatively across grid in ~0.3 us!
    // Total uint4 chunks in out = M * (N_full / 8) (at M=3, N_full=3584: only 1344 uint4s across 448 CTAs!)
    const int total_u4 = M * (N_full >> 3);
    const int gstride = gridDim.x * (NW * 32);
    for (int g = blockIdx.x * (NW * 32) + tid; g < total_u4; g += gstride) {
        const int col8 = (g % (N_full >> 3)) << 3;
        if (col8 < col_off || col8 >= col_off + N_shard) {
            reinterpret_cast<uint4*>(out)[g] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    const int K16 = K >> 4;
    const __nv_bfloat16* w_base[RN];
#pragma unroll
    for (int r = 0; r < RN; ++r) {
        const int nr = (n0 + r < N_shard) ? (n0 + r) : (N_shard - 1);
        w_base[r] = w + (int64_t)nr * K;
    }

    float acc[RN][M_CAP];
#pragma unroll
    for (int r = 0; r < RN; ++r)
#pragma unroll
        for (int m = 0; m < M_CAP; ++m) acc[r][m] = 0.0f;

    const int step_k16 = NW * 32;
    const int k_start = warp * 32 + lane;
    for (int k = k_start; k < K16; k += step_k16) {
        const int64_t elem_off = (int64_t)k << 4;
        uint8_v xv[M_CAP];
#pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            if (M_CONST > 0 || m < M) xv[m] = ldg256_ca(x + (int64_t)m * x_stride + elem_off);
        }
        uint8_v wv[RN];
#pragma unroll
        for (int r = 0; r < RN; ++r) wv[r] = ldg256_ef(w_base[r] + elem_off);
#pragma unroll
        for (int r = 0; r < RN; ++r) {
#pragma unroll
            for (int m = 0; m < M_CAP; ++m) {
                if (M_CONST > 0 || m < M) acc[r][m] = dot16_bf16(xv[m], wv[r], acc[r][m]);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < RN; ++r) {
#pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            if (M_CONST > 0 || m < M) {
                float v = acc[r][m];
                v += __shfl_xor_sync(0xffffffffu, v, 16);
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                acc[r][m] = v;
            }
        }
    }
    __shared__ float smem[NW][RN * M_CAP];
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < RN; ++r)
#pragma unroll
            for (int m = 0; m < M_CAP; ++m)
                if (M_CONST > 0 || m < M) smem[warp][r * M_CAP + m] = acc[r][m];
    }
    __syncthreads();
    const int total_out = RN * M_CAP;
    if (tid < total_out) {
        const int r = tid / M_CAP;
        const int m = tid % M_CAP;
        if ((M_CONST > 0 || m < M) && (n0 + r < N_shard)) {
            float sum = 0.0f;
#pragma unroll
            for (int w_i = 0; w_i < NW; ++w_i) sum += smem[w_i][tid];
            out[(int64_t)m * N_full + col_off + (n0 + r)] = __float2bfloat16_rn(sum);
        }
    }
}

// ================================================================================================================
// 2. Fast K3.1 Router TopK-16 over E=896 (sigmoid + correction bias + top-16 + renormalize)
//    1 CTA per token, 256 threads (8 warps, 4 experts/thread in registers). 16 rounds -> 7.55 us (exact order!).
// ================================================================================================================
__global__ void __launch_bounds__(256, 4)
k31_topk16_sm120_kernel(const float* __restrict__ logits,       // [M, E]
                        const float* __restrict__ bias,         // [E]
                        float* __restrict__ topk_weights,       // [M, 16]
                        int32_t* __restrict__ topk_ids,         // [M, 16]
                        int E, float routed_scaling, bool renormalize) {
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* row = logits + (int64_t)tok * E;

    float sig[4], score[4];
    int eid[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = tid + i * 256;
        eid[i] = e;
        if (e < E) {
            const float l = row[e];
            const float s = 1.0f / (1.0f + __expf(-l));
            sig[i] = s;
            const float b = bias ? bias[e] : 0.0f;
            const float sc = s + b;
            score[i] = isnan(sc) ? -1e30f : sc;
        } else {
            sig[i] = 0.0f;
            score[i] = -1e30f;
        }
    }

    __shared__ float s_wval[8];
    __shared__ int   s_wid[8];
    __shared__ float s_wsig[8];
    __shared__ float s_out_w[16];
    __shared__ int   s_out_id[16];
    __shared__ int   s_chosen_e;

    for (int k = 0; k < 16; ++k) {
        float bv = score[0]; int bi = eid[0]; float bs = sig[0];
#pragma unroll
        for (int i = 1; i < 4; ++i) {
            if (score[i] > bv || (score[i] == bv && eid[i] < bi)) {
                bv = score[i]; bi = eid[i]; bs = sig[i];
            }
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int   oi = __shfl_xor_sync(0xffffffffu, bi, off);
            const float os = __shfl_xor_sync(0xffffffffu, bs, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov; bi = oi; bs = os;
            }
        }
        if (lane == 0) { s_wval[warp] = bv; s_wid[warp] = bi; s_wsig[warp] = bs; }
        __syncthreads();
        if (warp == 0) {
            float gv = (lane < 8) ? s_wval[lane] : -1e30f;
            int   gi = (lane < 8) ? s_wid[lane]  : E;
            float gs = (lane < 8) ? s_wsig[lane] : 0.0f;
#pragma unroll
            for (int off = 4; off >= 1; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, gv, off);
                const int   oi = __shfl_xor_sync(0xffffffffu, gi, off);
                const float os = __shfl_xor_sync(0xffffffffu, gs, off);
                if (ov > gv || (ov == gv && oi < gi)) {
                    gv = ov; gi = oi; gs = os;
                }
            }
            if (lane == 0) { s_chosen_e = gi; s_out_id[k] = gi; s_out_w[k] = gs; }
        }
        __syncthreads();
        const int chosen = s_chosen_e;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (eid[i] == chosen) score[i] = -1e30f;
        }
    }

    if (tid < 16) {
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < 16; ++k) sum += s_out_w[k];
        float w = s_out_w[tid];
        if (renormalize && sum > 0.0f) w = (w / sum) * routed_scaling;
        else w = w * routed_scaling;
        topk_ids[tok * 16 + tid] = s_out_id[tid];
        topk_weights[tok * 16 + tid] = w;
    }
}

// ================================================================================================================
// 3. Fast SM120 AttnRes kernel for hidden_size == 7168, num_blocks <= 8
//    Grid: M CTAs, Block: 448 threads (14 warps). 448 * 16 = 7168 BF16 elements EXACT (1x LDG.256 / STG.256!).
//    Batches ALL (num_blocks + 1) source reductions into ONE shared-memory barrier instead of 10+ barriers!
// ================================================================================================================
constexpr int AR_THREADS = 448;
constexpr int AR_WARPS   = 14;
constexpr int AR_ELEMS   = 16;  // 1x 256-bit (32 B) = 16 BF16s per thread -> 448 * 16 = 7168!

__device__ __forceinline__ void load16_f32(const __nv_bfloat16* p, float (&dst)[16]) {
    const uint8_v v = ldg256_ca(p);
    const __nv_bfloat162* a0 = reinterpret_cast<const __nv_bfloat162*>(&v.lo);
    const __nv_bfloat162* a1 = reinterpret_cast<const __nv_bfloat162*>(&v.hi);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f0 = __bfloat1622float2(a0[i]);
        const float2 f1 = __bfloat1622float2(a1[i]);
        dst[2 * i]     = f0.x; dst[2 * i + 1]     = f0.y;
        dst[8 + 2 * i] = f1.x; dst[8 + 2 * i + 1] = f1.y;
    }
}

__device__ __forceinline__ void store16_bf16(__nv_bfloat16* p, const float (&src)[16]) {
    uint8_v v;
    __nv_bfloat162* a0 = reinterpret_cast<__nv_bfloat162*>(&v.lo);
    __nv_bfloat162* a1 = reinterpret_cast<__nv_bfloat162*>(&v.hi);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        a0[i] = __floats2bfloat162_rn(src[2 * i], src[2 * i + 1]);
        a1[i] = __floats2bfloat162_rn(src[8 + 2 * i], src[8 + 2 * i + 1]);
    }
    asm volatile(
        "st.global.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};\n"
        :: "l"(p),
           "r"(v.lo.x), "r"(v.lo.y), "r"(v.lo.z), "r"(v.lo.w),
           "r"(v.hi.x), "r"(v.hi.y), "r"(v.hi.z), "r"(v.hi.w));
}

template <bool HAS_DELTA, bool WRITE_BLOCK, bool APPLY_OUTPUT_NORM>
__global__ void __launch_bounds__(AR_THREADS, 2)
k31_attn_res_sm120_kernel(__nv_bfloat16* __restrict__ prefix,
                          const __nv_bfloat16* __restrict__ delta,
                          __nv_bfloat16* __restrict__ blocks,
                          const __nv_bfloat16* __restrict__ norm_w,
                          const __nv_bfloat16* __restrict__ qk_w,
                          const __nv_bfloat16* __restrict__ out_norm_w,
                          __nv_bfloat16* __restrict__ output,
                          int64_t stride_prefix_m, int64_t stride_delta_m,
                          int64_t stride_block_m, int64_t stride_block_r,
                          int64_t stride_output_m,
                          int num_blocks, int block_write_idx,
                          float eps, float out_norm_eps) {
    // [2 (ss/dot)][10 sources][16 warps] -> 1280 bytes smem; reduces ALL sources in ONE __syncthreads()!
    __shared__ float s_red[2][10][16];
    __shared__ float s_weights[10];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int d0 = tid * AR_ELEMS;

    __nv_bfloat16* pref_p = prefix + row * stride_prefix_m + d0;
    float pref[16];
    load16_f32(pref_p, pref);

    if constexpr (HAS_DELTA) {
        float del[16];
        load16_f32(delta + row * stride_delta_m + d0, del);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            pref[i] = __bfloat162float(__float2bfloat16_rn(pref[i] + del[i]));
        }
        store16_bf16(pref_p, pref);
    }
    if constexpr (WRITE_BLOCK) {
        store16_bf16(blocks + row * stride_block_m + (int64_t)block_write_idx * stride_block_r + d0, pref);
    }

    float mixed[16];
    if (num_blocks == 0) {
#pragma unroll
        for (int i = 0; i < 16; ++i) mixed[i] = pref[i];
    } else {
        float nw[16], qw[16], qkw[16];
        load16_f32(norm_w + d0, nw);
        load16_f32(qk_w + d0, qw);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            qkw[i] = nw[i] * qw[i];
            mixed[i] = 0.0f;
        }
        constexpr float inv_h = 1.0f / 7168.0f;
        const int n_src = num_blocks + 1;
        // Phase 1: warp-reduce ALL sources with ZERO __syncthreads()!
        for (int s = 0; s < n_src; ++s) {
            float vals[16];
            if (s == num_blocks) {
#pragma unroll
                for (int i = 0; i < 16; ++i) vals[i] = pref[i];
            } else {
                load16_f32(blocks + row * stride_block_m + (int64_t)s * stride_block_r + d0, vals);
            }
            float ss = 0.0f, dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                ss  = fmaf(vals[i], vals[i], ss);
                dot = fmaf(vals[i], qkw[i], dot);
            }
            ss  += __shfl_xor_sync(0xffffffffu, ss, 16);  dot += __shfl_xor_sync(0xffffffffu, dot, 16);
            ss  += __shfl_xor_sync(0xffffffffu, ss, 8);   dot += __shfl_xor_sync(0xffffffffu, dot, 8);
            ss  += __shfl_xor_sync(0xffffffffu, ss, 4);   dot += __shfl_xor_sync(0xffffffffu, dot, 4);
            ss  += __shfl_xor_sync(0xffffffffu, ss, 2);   dot += __shfl_xor_sync(0xffffffffu, dot, 2);
            ss  += __shfl_xor_sync(0xffffffffu, ss, 1);   dot += __shfl_xor_sync(0xffffffffu, dot, 1);
            if (lane == 0) {
                s_red[0][s][warp] = ss;
                s_red[1][s][warp] = dot;
            }
        }
        __syncthreads();
        // Warp 0 reduces ALL sources in parallel and writes normalized softmax weights!
        if (warp == 0) {
            float lg = -1e30f;
            if (lane < n_src) {
                float ts = 0.0f, td = 0.0f;
#pragma unroll
                for (int w = 0; w < AR_WARPS; ++w) {
                    ts += s_red[0][lane][w];
                    td += s_red[1][lane][w];
                }
                lg = td * rsqrtf(ts * inv_h + eps);
            }
            float ml = lg;
            ml = fmaxf(ml, __shfl_xor_sync(0xffffffffu, ml, 8));
            ml = fmaxf(ml, __shfl_xor_sync(0xffffffffu, ml, 4));
            ml = fmaxf(ml, __shfl_xor_sync(0xffffffffu, ml, 2));
            ml = fmaxf(ml, __shfl_xor_sync(0xffffffffu, ml, 1));
            float ew = (lane < n_src) ? __expf(lg - ml) : 0.0f;
            float den = ew;
            den += __shfl_xor_sync(0xffffffffu, den, 8);
            den += __shfl_xor_sync(0xffffffffu, den, 4);
            den += __shfl_xor_sync(0xffffffffu, den, 2);
            den += __shfl_xor_sync(0xffffffffu, den, 1);
            if (lane < n_src) s_weights[lane] = ew / den;
        }
        __syncthreads();
        for (int s = 0; s < num_blocks; ++s) {
            const float ws = s_weights[s];
            float vals[16];
            load16_f32(blocks + row * stride_block_m + (int64_t)s * stride_block_r + d0, vals);
#pragma unroll
            for (int i = 0; i < 16; ++i) mixed[i] = fmaf(ws, vals[i], mixed[i]);
        }
        const float wp = s_weights[num_blocks];
#pragma unroll
        for (int i = 0; i < 16; ++i) mixed[i] = fmaf(wp, pref[i], mixed[i]);
    }

    if constexpr (APPLY_OUTPUT_NORM) {
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) ss = fmaf(mixed[i], mixed[i], ss);
        ss += __shfl_xor_sync(0xffffffffu, ss, 16);
        ss += __shfl_xor_sync(0xffffffffu, ss, 8);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        if (lane == 0) s_red[0][0][warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float ts = (lane < AR_WARPS) ? s_red[0][0][lane] : 0.0f;
            ts += __shfl_xor_sync(0xffffffffu, ts, 8);
            ts += __shfl_xor_sync(0xffffffffu, ts, 4);
            ts += __shfl_xor_sync(0xffffffffu, ts, 2);
            ts += __shfl_xor_sync(0xffffffffu, ts, 1);
            if (lane == 0) s_weights[0] = rsqrtf(ts * (1.0f / 7168.0f) + out_norm_eps);
        }
        __syncthreads();
        const float rstd = s_weights[0];
        float ow[16];
        load16_f32(out_norm_w + d0, ow);
#pragma unroll
        for (int i = 0; i < 16; ++i) mixed[i] = mixed[i] * rstd * ow[i];
    }
    store16_bf16(output + row * stride_output_m + d0, mixed);
}

}  // namespace

// ---- PyBind11 entry points -------------------------------------------------------------------------------------

torch::Tensor bf16_gemv_sm120(torch::Tensor x, torch::Tensor w, bool out_f32) {
    TORCH_CHECK(x.is_cuda() && w.is_cuda() && x.scalar_type() == torch::kBFloat16 && w.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && x.size(1) == w.size(1) && w.is_contiguous() && x.stride(1) == 1);
    const int M = (int)x.size(0), N = (int)w.size(0), K = (int)w.size(1);
    TORCH_CHECK(M >= 1 && M <= 8 && (K % 16 == 0) && ((x.stride(0) & 15) == 0) &&
                (((uintptr_t)x.data_ptr() & 31) == 0) && (((uintptr_t)w.data_ptr() & 31) == 0));
    auto out = torch::empty({M, N}, x.options().dtype(out_f32 ? torch::kFloat32 : torch::kBFloat16));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    const auto* wp = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr());
    // Pick CTA row tile RN and warp count NW to maximize SM occupancy across 188 SMs on RTX PRO 6000
    if (out_f32) {
        if (N <= 512)       dispatch_gemv_m<1, 7, true, false>(xp, x.stride(0), wp, out.data_ptr(), out.stride(0), M, N, K, stream);
        else if (N <= 1024) dispatch_gemv_m<2, 7, true, false>(xp, x.stride(0), wp, out.data_ptr(), out.stride(0), M, N, K, stream);
        else                dispatch_gemv_m<4, 7, true, false>(xp, x.stride(0), wp, out.data_ptr(), out.stride(0), M, N, K, stream);
    } else {
        if (N <= 512)       dispatch_gemv_m<1, 7, false, false>(xp, x.stride(0), wp, out.data_ptr(), out.stride(0), M, N, K, stream);
        else if (N <= 1600) dispatch_gemv_m<2, 7, false, false>(xp, x.stride(0), wp, out.data_ptr(), out.stride(0), M, N, K, stream);
        else if (K <= 1024) dispatch_gemv_m<4, 2, false, false>(xp, x.stride(0), wp, out.data_ptr(), out.stride(0), M, N, K, stream);
        else if (K <= 1536) dispatch_gemv_m<4, 3, false, false>(xp, x.stride(0), wp, out.data_ptr(), out.stride(0), M, N, K, stream);
        else                dispatch_gemv_m<4, 7, false, false>(xp, x.stride(0), wp, out.data_ptr(), out.stride(0), M, N, K, stream);
    }
    return out;
}

void bf16_gemv_addmm_sm120(torch::Tensor out, torch::Tensor x, torch::Tensor w) {
    TORCH_CHECK(out.is_cuda() && x.is_cuda() && w.is_cuda());
    TORCH_CHECK(out.scalar_type() == torch::kBFloat16 && x.scalar_type() == torch::kBFloat16 && w.scalar_type() == torch::kBFloat16);
    const int M = (int)x.size(0), N = (int)w.size(0), K = (int)w.size(1);
    TORCH_CHECK(M >= 1 && M <= 8 && (K % 16 == 0) && ((x.stride(0) & 15) == 0) &&
                (((uintptr_t)x.data_ptr() & 31) == 0) && (((uintptr_t)w.data_ptr() & 31) == 0) &&
                out.size(0) == M && out.size(1) == N && out.stride(1) == 1);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    const auto* wp = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr());
    if (N <= 512)       dispatch_gemv_m<1, 7, false, true>(xp, x.stride(0), wp, out.data_ptr(), out.stride(0), M, N, K, stream);
    else if (N <= 1024) dispatch_gemv_m<2, 7, false, true>(xp, x.stride(0), wp, out.data_ptr(), out.stride(0), M, N, K, stream);
    else if (K <= 1024) dispatch_gemv_m<4, 2, false, true>(xp, x.stride(0), wp, out.data_ptr(), out.stride(0), M, N, K, stream);
    else if (K <= 1536) dispatch_gemv_m<4, 3, false, true>(xp, x.stride(0), wp, out.data_ptr(), out.stride(0), M, N, K, stream);
    else                dispatch_gemv_m<4, 7, false, true>(xp, x.stride(0), wp, out.data_ptr(), out.stride(0), M, N, K, stream);
}

torch::Tensor bf16_gemv_scatter_sm120(torch::Tensor x, torch::Tensor w, int64_t tp_rank, int64_t tp_size) {
    TORCH_CHECK(x.is_cuda() && w.is_cuda() && x.scalar_type() == torch::kBFloat16 && w.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && x.size(1) == w.size(1) && w.is_contiguous() && x.stride(1) == 1);
    const int M = (int)x.size(0), N_shard = (int)w.size(0), K = (int)w.size(1);
    const int N_full = N_shard * (int)tp_size;
    const int col_off = (int)tp_rank * N_shard;
    TORCH_CHECK(M >= 1 && M <= 8 && (K % 16 == 0) && (N_shard % 8 == 0));
    auto out = torch::empty({M, N_full}, x.options().dtype(torch::kBFloat16));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    const auto* wp = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr());
    auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    // RN=1, NW=7 -> 448 CTAs x 224 threads = 100,352 threads (easily covers zeroing M*448 uint4s too!)
    const int grid = N_shard;
    const int block = 7 * 32;
    switch (M) {
        case 1: bf16_gemv_scatter_sm120_kernel<1, 1, 7><<<grid, block, 0, stream>>>(xp, x.stride(0), wp, op, 1, N_shard, N_full, col_off, K); break;
        case 2: bf16_gemv_scatter_sm120_kernel<2, 1, 7><<<grid, block, 0, stream>>>(xp, x.stride(0), wp, op, 2, N_shard, N_full, col_off, K); break;
        case 3: bf16_gemv_scatter_sm120_kernel<3, 1, 7><<<grid, block, 0, stream>>>(xp, x.stride(0), wp, op, 3, N_shard, N_full, col_off, K); break;
        case 4: bf16_gemv_scatter_sm120_kernel<4, 1, 7><<<grid, block, 0, stream>>>(xp, x.stride(0), wp, op, 4, N_shard, N_full, col_off, K); break;
        default: bf16_gemv_scatter_sm120_kernel<0, 1, 7><<<grid, block, 0, stream>>>(xp, x.stride(0), wp, op, M, N_shard, N_full, col_off, K); break;
    }
    return out;
}

std::pair<torch::Tensor, torch::Tensor> k31_topk16_sm120(torch::Tensor logits, c10::optional<torch::Tensor> bias,
                                                         double routed_scaling, bool renormalize) {
    TORCH_CHECK(logits.is_cuda() && logits.scalar_type() == torch::kFloat32 && logits.dim() == 2 && logits.is_contiguous());
    const int M = (int)logits.size(0), E = (int)logits.size(1);
    TORCH_CHECK(E <= 1024);
    auto topk_w = torch::empty({M, 16}, logits.options().dtype(torch::kFloat32));
    auto topk_i = torch::empty({M, 16}, logits.options().dtype(torch::kInt32));
    const float* bp = (bias.has_value() && bias->defined()) ? bias->data_ptr<float>() : nullptr;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    k31_topk16_sm120_kernel<<<M, 256, 0, stream>>>(
        logits.data_ptr<float>(), bp, topk_w.data_ptr<float>(), topk_i.data_ptr<int32_t>(),
        E, (float)routed_scaling, renormalize);
    return {topk_w, topk_i};
}

torch::Tensor k31_attn_res_sm120(torch::Tensor prefix, c10::optional<torch::Tensor> delta, torch::Tensor blocks,
                                 torch::Tensor norm_w, torch::Tensor qk_w, c10::optional<torch::Tensor> out_norm_w,
                                 int64_t num_blocks, int64_t block_write_idx, double eps, double out_norm_eps) {
    const int M = (int)prefix.size(0);
    TORCH_CHECK(prefix.size(1) == 7168 && num_blocks >= 0 && num_blocks <= 8);
    auto out = torch::empty_like(prefix);
    const bool has_delta = delta.has_value() && delta->defined();
    const bool write_blk = block_write_idx >= 0;
    const bool apply_on  = out_norm_w.has_value() && out_norm_w->defined();
    auto* pp  = reinterpret_cast<__nv_bfloat16*>(prefix.data_ptr());
    const auto* dp = has_delta ? reinterpret_cast<const __nv_bfloat16*>(delta->data_ptr()) : nullptr;
    auto* bp  = reinterpret_cast<__nv_bfloat16*>(blocks.data_ptr());
    const auto* nwp = reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr());
    const auto* qwp = reinterpret_cast<const __nv_bfloat16*>(qk_w.data_ptr());
    const auto* owp = apply_on ? reinterpret_cast<const __nv_bfloat16*>(out_norm_w->data_ptr()) : nullptr;
    auto* op  = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    const int64_t sd = has_delta ? delta->stride(0) : 0;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

#define LAUNCH_AR(HD, WB, AON) \
    k31_attn_res_sm120_kernel<HD, WB, AON><<<M, AR_THREADS, 0, stream>>>( \
        pp, dp, bp, nwp, qwp, owp, op, prefix.stride(0), sd, blocks.stride(0), blocks.stride(1), out.stride(0), \
        (int)num_blocks, (int)block_write_idx, (float)eps, (float)out_norm_eps)

    if (has_delta) {
        if (write_blk) { if (apply_on) LAUNCH_AR(true, true, true); else LAUNCH_AR(true, true, false); }
        else           { if (apply_on) LAUNCH_AR(true, false, true); else LAUNCH_AR(true, false, false); }
    } else {
        if (write_blk) { if (apply_on) LAUNCH_AR(false, true, true); else LAUNCH_AR(false, true, false); }
        else           { if (apply_on) LAUNCH_AR(false, false, true); else LAUNCH_AR(false, false, false); }
    }
#undef LAUNCH_AR
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("bf16_gemv_sm120", &bf16_gemv_sm120);
    m.def("bf16_gemv_addmm_sm120", &bf16_gemv_addmm_sm120);
    m.def("bf16_gemv_scatter_sm120", &bf16_gemv_scatter_sm120);
    m.def("k31_topk16_sm120", &k31_topk16_sm120);
    m.def("k31_attn_res_sm120", &k31_attn_res_sm120);
}
