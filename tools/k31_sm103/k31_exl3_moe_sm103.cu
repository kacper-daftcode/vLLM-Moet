// SM103a (NVIDIA B300 SXM6 AC, 148 SMs, 228 KiB smem) Per-Expert Mixed-Bitwidth EXL3 MoE Kernel Suite for Kimi-K3.1-Pro (TP8)
// Plan M3a (K=3, 605 slots) & Plan M3b (128@K3 + 557@K2.5, 685 slots) + Full Decode & Prefill
//
// Target Architecture:
//   - Hardware : NVIDIA B300 SXM6 AC Blackwell (sm_103a, 148 SMs, 228 KiB opt-in smem, 268 GiB HBM3e)
//   - Model    : Kimi-K3.1-Pro routed MoE (H = 3584, I_per_rank = 384, E = 896, top_k = 16)
//   - Activation: Exact SiTU(beta = 4.0, linear_beta = 25.0):
//       situ(g, u) = (4.0 * tanh(g * 0.25) * sigmoid(g)) * (25.0 * tanh(u * 0.04))
//   - Codebook : exllamav3 EXL3 L=16 mul1 (0x83DCD12D) + H128 Sylvester Hadamard
//   - Supported K (encoded as half_bits = 2*K in uint8 expert_bits):
//       * half_bits = 0 : CPU-tier / offloaded (skipped by GPU kernel!)
//       * half_bits = 4 : K = 2.0 (NW = 16 uint32 =  64 B/tile)
//       * half_bits = 5 : K = 2.5 (KA=2, MASK=0xAAAA, NW = 20 uint32 = 80 B/tile, 2-word exact!)
//       * half_bits = 6 : K = 3.0 (NW = 24 uint32 =  96 B/tile)
//       * half_bits = 8 : K = 4.0 (NW = 32 uint32 = 128 B/tile)
//   - Decode Path:
//       * 4-way mixed-K CUDA-Graph capture-safe WIDE decode (`k31_exl3_wide_layer_mixed4_c`)
//       * Backward-compatible 3-way wrapper (`k31_exl3_wide_layer_mixed3_c`, expert_bits in {0,2,3,4})
//       * SM120 L2::evict_first on streaming trellis weights; REG <= 64 (4 CTAs/SM); ZERO atomics!
//   - Prefill Path (Option 1A FP16 / Option 1B FP8 Grouped GEMM):
//       * `k31_exl3_unpack_batch_c`: L2-chunked batched multi-expert raw W_hat unpacker
//         supporting K in {2.0, 2.5, 3.0, 4.0} -> FP16 OR hardware FP8 E4M3 (cvt.rn.satfinite.e4m3x2)
//       * `k31_exl3_prefill_had128_gather_c`: routed token gather + H128(x * suh_e) -> FP16 or dyn FP8
//       * `k31_exl3_prefill_situ_had128_c`: fused H128(y_g)*svh_g, H128(y_u)*svh_u, SiTU(4,25), H128(*d_suh_e)
//       * `k31_exl3_prefill_out_det_gather_c`: fused H128(y_dn)*d_svh_e*w + deterministic token-major gather
//
// Build (pure CUDA runtime API, zero PyTorch header dependency):
//   nvcc -O3 -arch=sm_103a -DK31_EXL3_ENABLE_FUSED_UP_ACT=1 --shared -Xcompiler -fPIC -std=c++17 \
//     k31_exl3_moe_sm103.cu -o libk31_exl3_moe_sm103.so

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace k31_exl3_moe {

// Kimi-K3.1-Pro TP8 exact routed-MoE geometry
constexpr int kHidden    = 3584;              // 28 * 128, 224 K16-tiles
constexpr int kInter     = 384;               // 3 * 128,   24 K16-tiles
constexpr int kTopKMax   = 16;                // top_k = 16
constexpr int kSlotRows  = 8;                 // WIDE m8 decode slot height
constexpr float kRScale  = 0.08838834764831845f;  // 1 / sqrt(128)
constexpr float kSituBeta = 4.0f;
constexpr float kSituInvBeta = 0.25f;
constexpr float kSituLinBeta = 25.0f;
constexpr float kSituInvLinBeta = 0.04f;

// ============================================================================
// Low-level SM120 primitives: L2::evict_first, mul1 codebook, H128, SiTU, FP8
// ============================================================================

static __device__ __forceinline__ uint64_t create_l2_evict_first_policy() {
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

static __device__ __forceinline__ uint32_t ld_global_l2ef_u32(const uint32_t* p, uint64_t pol) {
    uint32_t v;
    asm volatile("ld.global.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(p), "l"(pol));
    return v;
}

static __device__ __forceinline__ uint32_t mul1x2(uint32_t x0, uint32_t x1) {
    x0 *= 0x83DCD12Du;
    x1 *= 0x83DCD12Du;
    const uint32_t s0 = __dp4a(x0, 0x01010101u, 0x6400u);
    const uint32_t s1 = __dp4a(x1, 0x01010101u, 0x6400u);
    const uint32_t p  = __byte_perm(s0, s1, 0x5410);
    const __half2 h = __hfma2(
        *reinterpret_cast<const __half2*>(&p),
        __halves2half2(__ushort_as_half(0x1eee), __ushort_as_half(0x1eee)),
        __halves2half2(__ushort_as_half(0xc931), __ushort_as_half(0xc931)));
    return *reinterpret_cast<const uint32_t*>(&h);
}

static __device__ __forceinline__ uint16_t f16x2_to_e4m3x2(uint32_t h2_bits) {
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2_bits));
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(f2.x), "f"(f2.y));
    return out;
}

static __device__ __forceinline__ uint16_t f32x2_to_e4m3x2(float lo, float hi) {
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(lo), "f"(hi));
    return out;
}

static __device__ __forceinline__ uint32_t pack_f16x2(__half lo, __half hi) {
    return static_cast<uint32_t>(__half_as_ushort(lo)) |
           (static_cast<uint32_t>(__half_as_ushort(hi)) << 16);
}

static __device__ __forceinline__ float fp16_bits_to_f32(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

// 128-point Sylvester Hadamard across 1 warp (4 elements/lane), matching exllamav3 shuffle_had_f4x32.
static __device__ __forceinline__ void had128_warp(float& v0, float& v1, float& v2, float& v3, int lane) {
    const float s0 = v0 + v1, d0 = v0 - v1;
    const float s1 = v2 + v3, d1 = v2 - v3;
    v0 = s0 + s1;
    v1 = d0 + d1;
    v2 = s0 - s1;
    v3 = d0 - d1;
#pragma unroll
    for (int i = 1; i < 32; i <<= 1) {
        const float p0 = __shfl_xor_sync(0xffffffffu, v0, i);
        const float p1 = __shfl_xor_sync(0xffffffffu, v1, i);
        const float p2 = __shfl_xor_sync(0xffffffffu, v2, i);
        const float p3 = __shfl_xor_sync(0xffffffffu, v3, i);
        const float sg = (lane & i) ? -1.0f : 1.0f;
        v0 = sg * v0 + p0;
        v1 = sg * v1 + p1;
        v2 = sg * v2 + p2;
        v3 = sg * v3 + p3;
    }
}

// 128-point Sylvester Hadamard across a 16-lane half-warp (8 elements/lane -> 128-bit uint4 I/O!).
// Uses exact half-warp active mask so odd N_rows / odd T / odd nblk=3 are 100% divergence-safe!
static __device__ __forceinline__ void had128_halfwarp(float v[8], int lane) {
    const uint32_t hmask = (lane < 16) ? 0x0000FFFFu : 0xFFFF0000u;
    const float a0 = v[0] + v[1], a1 = v[0] - v[1];
    const float a2 = v[2] + v[3], a3 = v[2] - v[3];
    const float a4 = v[4] + v[5], a5 = v[4] - v[5];
    const float a6 = v[6] + v[7], a7 = v[6] - v[7];

    const float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
    const float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;

    v[0] = b0 + b4; v[1] = b1 + b5; v[2] = b2 + b6; v[3] = b3 + b7;
    v[4] = b0 - b4; v[5] = b1 - b5; v[6] = b2 - b6; v[7] = b3 - b7;

#pragma unroll
    for (int i = 1; i < 16; i <<= 1) {
        const float sg = (lane & i) ? -1.0f : 1.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float p = __shfl_xor_sync(hmask, v[j], i);
            v[j] = sg * v[j] + p;
        }
    }
}

// Exact Kimi-K3.1-Pro SiTU activation (beta=4.0, linear_beta=25.0).
template <bool FAST_MATH>
static __device__ __forceinline__ float situ_f32(float g, float u) {
    float sg, tg, tu;
    if constexpr (FAST_MATH) {
        float t, e;
        asm("mul.rn.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(g));
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
        asm("add.rn.f32 %0, %1, 0f3F800000;" : "=f"(sg) : "f"(e));
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(sg) : "f"(sg));
        const float g4  = __fmul_rn(g, kSituInvBeta);
        const float u25 = __fmul_rn(u, kSituInvLinBeta);
        asm("tanh.approx.f32 %0, %1;" : "=f"(tg) : "f"(g4));
        asm("tanh.approx.f32 %0, %1;" : "=f"(tu) : "f"(u25));
    } else {
        sg = 1.0f / (1.0f + expf(-g));
        tg = tanhf(g * kSituInvBeta);
        tu = tanhf(u * kSituInvLinBeta);
    }
    const float situ_gate = __fmul_rn(__fmul_rn(kSituBeta, tg), sg);
    const float situ_up   = __fmul_rn(kSituLinBeta, tu);
    return __fmul_rn(situ_gate, situ_up);
}

// ============================================================================
// Unified Templated EXL3 Bit-Window Extractor for HALF_K in {4 (K=2), 5 (K=2.5), 6 (K=3), 8 (K=4)}
//   - HALF_K = 4 (K=2.0): NW = 16 uint32 ( 64 B/tile), span 30 bits, 1-2 words/lane
//   - HALF_K = 5 (K=2.5): NW = 20 uint32 ( 80 B/tile), KA=2 MASK=0xAAAA, span 34 bits,
//                         b0 = 20*lane + 626 (ALWAYS even -> b0%32 <= 30 -> ALWAYS <= 2 words!)
//                         bit-exact with exllamav3 exl3_dq.cuh::dq8_half<2, 2> & frac.cu!
//   - HALF_K = 6 (K=3.0): NW = 24 uint32 ( 96 B/tile), span 37 bits, 2 words/lane
//   - HALF_K = 8 (K=4.0): NW = 32 uint32 (128 B/tile), span 44 bits, 2 words/lane
// ============================================================================
template <int HALF_K>
struct Exl3WinHalfK {
    static_assert(HALF_K == 4 || HALF_K == 5 || HALF_K == 6 || HALF_K == 8,
                  "Exl3WinHalfK supports HALF_K in {4 (K=2), 5 (K=2.5), 6 (K=3), 8 (K=4)}");
    static constexpr int NW = 4 * HALF_K;  // 16, 20, 24, 32 uint32 words/tile
    static constexpr int RW = 2;

    int ia, ib, s2;

    __device__ __forceinline__ void init(int lane) {
        if constexpr (HALF_K == 5) {
            // K = 2.5 (KA=2, MASK=0xAAAA, 40 bits per 16 weights, 640 bits/tile):
            // lane owns 8 weights (20 new bits): window 0 starts at 20*lane - 14 (+640),
            // window 7 ends at 20*lane + 20 (+640). Always spans <= 2 uint32 words!
            const int b0 = 20 * lane + 626;
            const int b2 = 20 * lane + 660;
            const int i0 = b0 >> 5;
            const int i2 = (b2 - 1) >> 5;
            s2 = ((i2 + 1) << 5) - b2;
            ia = i0 % NW;
            ib = i2 % NW;
        } else {
            constexpr int KB = HALF_K / 2;
            const int t  = lane * 8;
            const int b0 = (t + 257) * KB - 16;
            const int b2 = b0 + 7 * KB + 16;
            const int i0 = b0 >> 5;
            const int i2 = (b2 - 1) >> 5;
            s2 = ((i2 + 1) << 5) - b2;
            ia = i0 % NW;
            ib = i2 % NW;
        }
    }

    __device__ __forceinline__ void load_l2ef(const uint32_t* tile, uint32_t r[2], uint64_t pol) const {
        if constexpr (HALF_K == 4) {
            const uint32_t w1 = ld_global_l2ef_u32(tile + ib, pol);
            r[1] = w1;
            r[0] = (ia == ib) ? 0u : ld_global_l2ef_u32(tile + ia, pol);
        } else {
            r[0] = ld_global_l2ef_u32(tile + ia, pol);
            r[1] = ld_global_l2ef_u32(tile + ib, pol);
        }
    }

    __device__ __forceinline__ void frag(const uint32_t r[2],
                                         uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) const {
        const uint64_t m = (static_cast<uint64_t>(r[0]) << 32) | static_cast<uint64_t>(r[1]);
        uint32_t cw[8];
        if constexpr (HALF_K == 5) {
            constexpr int kShifts[8] = {18, 15, 13, 10, 8, 5, 3, 0};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                cw[j] = static_cast<uint32_t>(m >> (s2 + kShifts[j])) & 0xFFFFu;
            }
        } else {
            constexpr int KB = HALF_K / 2;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                cw[j] = static_cast<uint32_t>(m >> (s2 + (7 - j) * KB)) & 0xFFFFu;
            }
        }
        a0 = mul1x2(cw[0], cw[1]);
        a2 = mul1x2(cw[2], cw[3]);
        a1 = mul1x2(cw[4], cw[5]);
        a3 = mul1x2(cw[6], cw[7]);
    }
};

// ============================================================================
// DECODE LAUNCH 0: 4-Way Mixed HALF_K in {4 (K=2), 5 (K=2.5), 6 (K=3), 8 (K=4)}
//                  + HALF_K = 0 (CPU-tier skip) Slot Builder — CUDA-Graph safe!
//   Region 0 (K=2.0): [0,                     c0)
//   Region 1 (K=2.5): [c0,                    c0+c1)
//   Region 2 (K=3.0): [c0+c1,                 c0+c1+c2)
//   Region 3 (K=4.0): [c0+c1+c2,              c0+c1+c2+c3)
// ============================================================================
__global__ __launch_bounds__(256, 1)
void k31_wide_build_slots_mixed4_kernel(
    const void* __restrict__ ids_v,          // [T, k] int32 or int64
    const void* __restrict__ wts_v,          // [T, k] fp32 or fp16
    const int64_t* __restrict__ ptab,        // [9, E] device pointer table
    const uint8_t* __restrict__ expert_hk,   // [E] in {0, 4 (K=2), 5 (K=2.5), 6 (K=3), 8 (K=4)}
    int* __restrict__ row_map,               // [n_tot, 8]
    float* __restrict__ row_w,               // [n_tot, 8]
    int64_t* __restrict__ stab,              // [9 * n_tot]
    int* __restrict__ n_live_out,            // [5]: {live_2, live_25, live_3, live_4, overflow_flag}
    int* __restrict__ tok_cnt,               // [T]
    int* __restrict__ tok_src,               // [T, 16] slot*8 + row
    const int T, const int k, const int E,
    const int n_cap_2, const int n_cap_25, const int n_cap_3, const int n_cap_4,
    const int anchor_2, const int anchor_25, const int anchor_3, const int anchor_4,
    const int ids32, const int wts16
) {
    extern __shared__ uint32_t sm_raw[];
    const int W = (T + 31) >> 5;
    uint32_t* mask   = sm_raw;
    int* nsl         = reinterpret_cast<int*>(mask + static_cast<size_t>(E) * W);
    int* base0       = nsl + E;
    int* base1       = base0 + (E + 1);
    int* base2       = base1 + (E + 1);
    int* base3       = base2 + (E + 1);
    uint8_t* eb_sm   = reinterpret_cast<uint8_t*>(base3 + (E + 1));

    __shared__ int s_chunk_tot[4][8];
    __shared__ int s_chunk_off[4][8];

    const int tid  = threadIdx.x;
    const int nt   = blockDim.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int N    = T * k;
    const size_t nc = static_cast<size_t>(n_cap_2 + n_cap_25 + n_cap_3 + n_cap_4);

    auto id_of = [&](int i) -> int {
        return ids32 ? reinterpret_cast<const int*>(ids_v)[i]
                     : static_cast<int>(reinterpret_cast<const int64_t*>(ids_v)[i]);
    };
    auto w_of = [&](int i) -> float {
        return wts16 ? __half2float(reinterpret_cast<const half*>(wts_v)[i])
                     : reinterpret_cast<const float*>(wts_v)[i];
    };

    for (int t = tid; t < T; t += nt) tok_cnt[t] = 0;
    for (int e = tid; e < E; e += nt) eb_sm[e] = expert_hk[e];
    for (int i = tid; i < E * W; i += nt) mask[i] = 0u;
    __syncthreads();

    for (int i = tid; i < N; i += nt) {
        const int e = id_of(i);
        if (e < 0 || e >= E) continue;
        if (eb_sm[e] == 0u || w_of(i) == 0.0f) continue;
        const int t = i / k;
        atomicOr(&mask[e * W + (t >> 5)], 1u << (t & 31));
    }
    __syncthreads();

    for (int e = tid; e < E; e += nt) {
        int c = 0;
        for (int w = 0; w < W; ++w) c += __popc(mask[e * W + w]);
        nsl[e] = (c + 7) >> 3;
    }
    __syncthreads();

    int run0 = 0, run1 = 0, run2 = 0, run3 = 0;
    for (int blk = 0; blk < E; blk += 256) {
        const int e = blk + tid;
        int v0 = 0, v1 = 0, v2 = 0, v3 = 0;
        if (e < E) {
            const uint8_t hk = eb_sm[e];
            const int s = nsl[e];
            if (hk == 4u) v0 = s;
            else if (hk == 5u) v1 = s;
            else if (hk == 6u) v2 = s;
            else if (hk == 8u) v3 = s;
        }
        int inc0 = v0, inc1 = v1, inc2 = v2, inc3 = v3;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int u0 = __shfl_up_sync(0xffffffffu, inc0, off);
            const int u1 = __shfl_up_sync(0xffffffffu, inc1, off);
            const int u2 = __shfl_up_sync(0xffffffffu, inc2, off);
            const int u3 = __shfl_up_sync(0xffffffffu, inc3, off);
            if (lane >= off) { inc0 += u0; inc1 += u1; inc2 += u2; inc3 += u3; }
        }
        if (lane == 31) {
            s_chunk_tot[0][warp] = inc0;
            s_chunk_tot[1][warp] = inc1;
            s_chunk_tot[2][warp] = inc2;
            s_chunk_tot[3][warp] = inc3;
        }
        __syncthreads();
        if (warp == 0 && lane < 8) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                int wv = s_chunk_tot[r][lane];
                int ex = wv;
                for (int off = 1; off < 8; off <<= 1) {
                    const int up = __shfl_up_sync(0xFFu, ex, off);
                    if (lane >= off) ex += up;
                }
                s_chunk_off[r][lane] = ex - wv;
            }
        }
        __syncthreads();
        if (e < E) {
            base0[e] = run0 + s_chunk_off[0][warp] + inc0 - v0;
            base1[e] = run1 + s_chunk_off[1][warp] + inc1 - v1;
            base2[e] = run2 + s_chunk_off[2][warp] + inc2 - v2;
            base3[e] = run3 + s_chunk_off[3][warp] + inc3 - v3;
        }
        run0 += s_chunk_off[0][7] + s_chunk_tot[0][7];
        run1 += s_chunk_off[1][7] + s_chunk_tot[1][7];
        run2 += s_chunk_off[2][7] + s_chunk_tot[2][7];
        run3 += s_chunk_off[3][7] + s_chunk_tot[3][7];
        __syncthreads();
    }
    if (tid == 0) {
        base0[E] = run0;
        base1[E] = run1;
        base2[E] = run2;
        base3[E] = run3;
        n_live_out[0] = run0;
        n_live_out[1] = run1;
        n_live_out[2] = run2;
        n_live_out[3] = run3;
        n_live_out[4] = (run0 > n_cap_2 || run1 > n_cap_25 ||
                         run2 > n_cap_3 || run3 > n_cap_4) ? 1 : 0;
    }
    __syncthreads();

    const int off1 = n_cap_2;
    const int off2 = off1 + n_cap_25;
    const int off3 = off2 + n_cap_3;
    const int tot_cap = off3 + n_cap_4;

    for (int e = tid; e < E; e += nt) {
        const int ns = nsl[e];
        if (ns == 0) continue;
        const uint8_t hk = eb_sm[e];
        int s0 = 0, s_lim = 0;
        if (hk == 4u)      { s0 = base0[e];        s_lim = off1; }
        else if (hk == 5u) { s0 = off1 + base1[e]; s_lim = off2; }
        else if (hk == 6u) { s0 = off2 + base2[e]; s_lim = off3; }
        else if (hk == 8u) { s0 = off3 + base3[e]; s_lim = tot_cap; }
        else continue;

        int64_t p[9];
#pragma unroll
        for (int r = 0; r < 9; ++r) p[r] = ptab[static_cast<size_t>(r) * E + e];
        for (int j = 0; j < ns; ++j) {
            const int s = s0 + j;
            if (s >= s_lim) break;
            stab[2 * static_cast<size_t>(s)]              = p[0];
            stab[2 * static_cast<size_t>(s) + 1]          = p[1];
            stab[2 * nc + 2 * static_cast<size_t>(s)]     = p[2];
            stab[2 * nc + 2 * static_cast<size_t>(s) + 1] = p[3];
            stab[4 * nc + 2 * static_cast<size_t>(s)]     = p[4];
            stab[4 * nc + 2 * static_cast<size_t>(s) + 1] = p[5];
            stab[6 * nc + s]                              = p[6];
            stab[7 * nc + s]                              = p[7];
            stab[8 * nc + s]                              = p[8];
        }

        int r = 0;
        for (int w = 0; w < W; ++w) {
            uint32_t m = mask[e * W + w];
            while (m) {
                const int t = w * 32 + (__ffs(static_cast<int>(m)) - 1);
                m &= m - 1u;
                float acc = 0.0f;
                for (int j = 0; j < k; ++j) {
                    if (id_of(t * k + j) == e) acc += w_of(t * k + j);
                }
                const int s = s0 + (r >> 3);
                const int rr = r & 7;
                if (s < s_lim) {
                    const int slot_row = s * 8 + rr;
                    row_map[slot_row] = t;
                    row_w[slot_row]   = acc;
                    const int pos = atomicAdd(tok_cnt + t, 1);
                    if (pos < kTopKMax) {
                        tok_src[t * kTopKMax + pos] = slot_row;
                    }
                }
                ++r;
            }
        }
        for (; r < ns * 8; ++r) {
            const int s = s0 + (r >> 3);
            if (s < s_lim) {
                row_map[s * 8 + (r & 7)] = -1;
                row_w[s * 8 + (r & 7)]   = 0.0f;
            }
        }
    }

    auto fill_empty_region = [&](int r_live, int r_off, int r_cap, int anc) {
        if (r_cap <= 0) return;
        int64_t p0 = ptab[0 * static_cast<size_t>(E) + anc];
        int64_t p1 = ptab[1 * static_cast<size_t>(E) + anc];
        int64_t p2 = ptab[2 * static_cast<size_t>(E) + anc];
        int64_t p3 = ptab[3 * static_cast<size_t>(E) + anc];
        int64_t p4 = ptab[4 * static_cast<size_t>(E) + anc];
        int64_t p5 = ptab[5 * static_cast<size_t>(E) + anc];
        int64_t p6 = ptab[6 * static_cast<size_t>(E) + anc];
        int64_t p7 = ptab[7 * static_cast<size_t>(E) + anc];
        int64_t p8 = ptab[8 * static_cast<size_t>(E) + anc];
        const int start_s = r_off + min(r_live, r_cap);
        const int end_s   = r_off + r_cap;
        for (int s = start_s + tid; s < end_s; s += nt) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                row_map[s * 8 + r] = -1;
                row_w[s * 8 + r]   = 0.0f;
            }
            stab[2 * static_cast<size_t>(s)]              = p0;
            stab[2 * static_cast<size_t>(s) + 1]          = p1;
            stab[2 * nc + 2 * static_cast<size_t>(s)]     = p2;
            stab[2 * nc + 2 * static_cast<size_t>(s) + 1] = p3;
            stab[4 * nc + 2 * static_cast<size_t>(s)]     = p4;
            stab[4 * nc + 2 * static_cast<size_t>(s) + 1] = p5;
            stab[6 * nc + s]                              = p6;
            stab[7 * nc + s]                              = p7;
            stab[8 * nc + s]                              = p8;
        }
    };
    fill_empty_region(run0, 0,    n_cap_2,  anchor_2);
    fill_empty_region(run1, off1, n_cap_25, anchor_25);
    fill_empty_region(run2, off2, n_cap_3,  anchor_3);
    fill_empty_region(run3, off3, n_cap_4,  anchor_4);
}

// ============================================================================
// DECODE LAUNCH 1: Input BF16 -> H128(x * suh) -> Direct FP16 MMA B-fragment
// ============================================================================
__global__ __launch_bounds__(128)
void k31_wide_stage_in_bfrag_kernel(
    const __nv_bfloat16* __restrict__ xs,
    const int* __restrict__ row_map,
    const uintptr_t* __restrict__ up_suh,
    uint32_t* __restrict__ up_bfrag,
    const int n_up_slots
) {
    constexpr int nblk = kHidden >> 7;        // 28
    constexpr int Kt16 = kHidden >> 4;        // 224
    const int total = n_up_slots * kSlotRows * nblk;
    const int warps_grid = (gridDim.x * blockDim.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int kt_local = lane >> 2;
    const int w_off = (lane & 2) ? 1 : 0;
    const int tig = (lane & 1) * 2;

    for (int task = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
         task < total; task += warps_grid) {
        const int slot = task / (kSlotRows * nblk);
        const int e = slot >> 1;
        if (row_map[e * kSlotRows] < 0) continue;
        const int rem = task - slot * (kSlotRows * nblk);
        const int row = rem / nblk;
        const int bk  = rem - row * nblk;
        const int tok = row_map[e * kSlotRows + row];

        uint32_t p0 = 0u, p1 = 0u;
        if (tok >= 0) {
            const int col = bk * 128 + lane * 4;
            const __nv_bfloat16* xp = xs + static_cast<size_t>(tok) * kHidden + col;
            const uint16_t* sp = reinterpret_cast<const uint16_t*>(up_suh[slot]) + col;
            float v0 = __bfloat162float(xp[0]) * fp16_bits_to_f32(sp[0]);
            float v1 = __bfloat162float(xp[1]) * fp16_bits_to_f32(sp[1]);
            float v2 = __bfloat162float(xp[2]) * fp16_bits_to_f32(sp[2]);
            float v3 = __bfloat162float(xp[3]) * fp16_bits_to_f32(sp[3]);
            had128_warp(v0, v1, v2, v3, lane);
            p0 = pack_f16x2(__float2half_rn(v0 * kRScale), __float2half_rn(v1 * kRScale));
            p1 = pack_f16x2(__float2half_rn(v2 * kRScale), __float2half_rn(v3 * kRScale));
        }

        const int kt = bk * 8 + kt_local;
        uint32_t* dst = up_bfrag + (((static_cast<size_t>(slot) * Kt16 + kt) * 32) + row * 4 + tig) * 2 + w_off;
        dst[0] = p0;
        dst[2] = p1;
    }
}

// ============================================================================
// DECODE LAUNCH 2: Guarded EXL3 MUL1 Up/Gate GEMM for HALF_K in {4, 5, 6, 8}
//   - REG <= 64 -> 4 CTAs/SM, 0 spills, L2::evict_first on trellis, fused H128*svh
// ============================================================================
template <int HALF_K>
__global__ __launch_bounds__(256, 4)
void k31_exl3_moe_up_kernel(
    const uintptr_t* __restrict__ up_tr,
    const uintptr_t* __restrict__ up_svh,
    const uint32_t* __restrict__ up_bfrag,
    const int* __restrict__ row_map,
    half* __restrict__ c_up
) {
    constexpr int PF   = 4;
    constexpr int Kt16 = kHidden >> 4;      // 224
    constexpr int MB   = kInter >> 7;       // 3
    constexpr int NW   = Exl3WinHalfK<HALF_K>::NW;

    const int blk  = blockIdx.x;
    const int slot = blk / MB;
    const int bm   = blk - slot * MB;
    const int e    = slot >> 1;
    if (row_map[e * kSlotRows] < 0) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;
    const int nt   = bm * 8 + warp;

    const uint32_t* tr = reinterpret_cast<const uint32_t*>(up_tr[slot]) +
                         static_cast<size_t>(nt) * Kt16 * NW;
    const uint32_t* bf_slot = up_bfrag + static_cast<size_t>(slot) * Kt16 * 32 * 2;
    const uint64_t pol = create_l2_evict_first_policy();

    Exl3WinHalfK<HALF_K> win;
    win.init(lane);

    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
    uint32_t pf[PF][2];
#pragma unroll
    for (int d = 0; d < PF; ++d) {
        win.load_l2ef(tr + static_cast<size_t>(d) * NW, pf[d], pol);
    }

    for (int kt = 0; kt < Kt16; kt += PF) {
#pragma unroll
        for (int d = 0; d < PF; ++d) {
            const uint32_t r[2] = {pf[d][0], pf[d][1]};
            if (kt + d + PF < Kt16) {
                win.load_l2ef(tr + static_cast<size_t>(kt + d + PF) * NW, pf[d], pol);
            }
            uint32_t a0, a1, a2, a3;
            win.frag(r, a0, a1, a2, a3);
            const uint2 q = __ldg(reinterpret_cast<const uint2*>(
                bf_slot + (static_cast<size_t>(kt + d) * 32 + lane) * 2));
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(q.x), "r"(q.y));
        }
    }

    __shared__ __align__(16) float s_red[kSlotRows][128];
    const int f0 = warp * 16 + gid;
    const int f1 = f0 + 8;
    s_red[2 * tig][f0]     = c0;
    s_red[2 * tig + 1][f0] = c1;
    s_red[2 * tig][f1]     = c2;
    s_red[2 * tig + 1][f1] = c3;
    __syncthreads();

    if (row_map[e * kSlotRows + warp] >= 0) {
        float4 v = *reinterpret_cast<const float4*>(&s_red[warp][lane * 4]);
        had128_warp(v.x, v.y, v.z, v.w, lane);
        const int m_base = bm * 128 + lane * 4;
        const uint16_t* sv = reinterpret_cast<const uint16_t*>(up_svh[slot]) + m_base;
        const uint32_t h01 = pack_f16x2(
            __float2half_rn(v.x * kRScale * fp16_bits_to_f32(sv[0])),
            __float2half_rn(v.y * kRScale * fp16_bits_to_f32(sv[1])));
        const uint32_t h23 = pack_f16x2(
            __float2half_rn(v.z * kRScale * fp16_bits_to_f32(sv[2])),
            __float2half_rn(v.w * kRScale * fp16_bits_to_f32(sv[3])));
        uint2* dst = reinterpret_cast<uint2*>(
            c_up + (static_cast<size_t>(slot) * kSlotRows + warp) * kInter + m_base);
        *dst = make_uint2(h01, h23);
    }
}

// ============================================================================
// DECODE LAUNCH 3: Fused SiTU(4.0, 25.0) + H128(· * dn_suh) -> Down B-fragment
// ============================================================================
template <bool FAST_MATH>
__global__ __launch_bounds__(128)
void k31_wide_act_situ_bfrag_kernel(
    const half* __restrict__ c_up,
    const int* __restrict__ row_map,
    const uintptr_t* __restrict__ dn_suh,
    uint32_t* __restrict__ dn_bfrag,
    const int n_tot
) {
    constexpr int nblk = kInter >> 7;
    constexpr int Kt16 = kInter >> 4;
    const int total = n_tot * kSlotRows * nblk;
    const int warps_grid = (gridDim.x * blockDim.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int kt_local = lane >> 2;
    const int w_off = (lane & 2) ? 1 : 0;
    const int tig = (lane & 1) * 2;

    for (int task = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
         task < total; task += warps_grid) {
        const int e = task / (kSlotRows * nblk);
        if (row_map[e * kSlotRows] < 0) continue;
        const int rem = task - e * (kSlotRows * nblk);
        const int row = rem / nblk;
        const int bk  = rem - row * nblk;

        uint32_t p0 = 0u, p1 = 0u;
        if (row_map[e * kSlotRows + row] >= 0) {
            const int col = bk * 128 + lane * 4;
            const uint2 gv = *reinterpret_cast<const uint2*>(
                c_up + (static_cast<size_t>(2 * e) * kSlotRows + row) * kInter + col);
            const uint2 uv = *reinterpret_cast<const uint2*>(
                c_up + (static_cast<size_t>(2 * e + 1) * kSlotRows + row) * kInter + col);
            const uint16_t* sd = reinterpret_cast<const uint16_t*>(dn_suh[e]) + col;

            const float2 g01 = __half22float2(*reinterpret_cast<const __half2*>(&gv.x));
            const float2 g23 = __half22float2(*reinterpret_cast<const __half2*>(&gv.y));
            const float2 u01 = __half22float2(*reinterpret_cast<const __half2*>(&uv.x));
            const float2 u23 = __half22float2(*reinterpret_cast<const __half2*>(&uv.y));

            float v0 = situ_f32<FAST_MATH>(g01.x, u01.x) * fp16_bits_to_f32(sd[0]);
            float v1 = situ_f32<FAST_MATH>(g01.y, u01.y) * fp16_bits_to_f32(sd[1]);
            float v2 = situ_f32<FAST_MATH>(g23.x, u23.x) * fp16_bits_to_f32(sd[2]);
            float v3 = situ_f32<FAST_MATH>(g23.y, u23.y) * fp16_bits_to_f32(sd[3]);

            had128_warp(v0, v1, v2, v3, lane);
            p0 = pack_f16x2(__float2half_rn(v0 * kRScale), __float2half_rn(v1 * kRScale));
            p1 = pack_f16x2(__float2half_rn(v2 * kRScale), __float2half_rn(v3 * kRScale));
        }

        const int kt = bk * 8 + kt_local;
        uint32_t* dst = dn_bfrag + (((static_cast<size_t>(e) * Kt16 + kt) * 32) + row * 4 + tig) * 2 + w_off;
        dst[0] = p0;
        dst[2] = p1;
    }
}

// ============================================================================
// DECODE LAUNCH 4: Guarded EXL3 MUL1 Down GEMM for HALF_K in {4, 5, 6, 8}
//   - REG <= 64 -> 4 CTAs/SM, 0 spills, L2::evict_first, fused H128*svh*row_w
// ============================================================================
template <int HALF_K>
__global__ __launch_bounds__(256, 4)
void k31_exl3_moe_down_kernel(
    const uintptr_t* __restrict__ dn_tr,
    const uintptr_t* __restrict__ dn_svh,
    const uint32_t* __restrict__ dn_bfrag,
    const int* __restrict__ row_map,
    const float* __restrict__ row_w,
    __nv_bfloat16* __restrict__ c_down
) {
    constexpr int PF   = 4;
    constexpr int Kt16 = kInter >> 4;       // 24
    constexpr int MB   = kHidden >> 7;      // 28
    constexpr int NW   = Exl3WinHalfK<HALF_K>::NW;

    const int blk = blockIdx.x;
    const int e   = blk / MB;
    const int bm  = blk - e * MB;
    if (row_map[e * kSlotRows] < 0) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;
    const int nt   = bm * 8 + warp;

    const uint32_t* tr = reinterpret_cast<const uint32_t*>(dn_tr[e]) +
                         static_cast<size_t>(nt) * Kt16 * NW;
    const uint32_t* bf_slot = dn_bfrag + static_cast<size_t>(e) * Kt16 * 32 * 2;
    const uint64_t pol = create_l2_evict_first_policy();

    Exl3WinHalfK<HALF_K> win;
    win.init(lane);

    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
    uint32_t pf[PF][2];
#pragma unroll
    for (int d = 0; d < PF; ++d) {
        win.load_l2ef(tr + static_cast<size_t>(d) * NW, pf[d], pol);
    }

    for (int kt = 0; kt < Kt16; kt += PF) {
#pragma unroll
        for (int d = 0; d < PF; ++d) {
            const uint32_t r[2] = {pf[d][0], pf[d][1]};
            if (kt + d + PF < Kt16) {
                win.load_l2ef(tr + static_cast<size_t>(kt + d + PF) * NW, pf[d], pol);
            }
            uint32_t a0, a1, a2, a3;
            win.frag(r, a0, a1, a2, a3);
            const uint2 q = __ldg(reinterpret_cast<const uint2*>(
                bf_slot + (static_cast<size_t>(kt + d) * 32 + lane) * 2));
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(q.x), "r"(q.y));
        }
    }

    __shared__ __align__(16) float s_red[kSlotRows][128];
    const int f0 = warp * 16 + gid;
    const int f1 = f0 + 8;
    s_red[2 * tig][f0]     = c0;
    s_red[2 * tig + 1][f0] = c1;
    s_red[2 * tig][f1]     = c2;
    s_red[2 * tig + 1][f1] = c3;
    __syncthreads();

    if (row_map[e * kSlotRows + warp] >= 0) {
        float4 v = *reinterpret_cast<const float4*>(&s_red[warp][lane * 4]);
        had128_warp(v.x, v.y, v.z, v.w, lane);
        const int m_base = bm * 128 + lane * 4;
        const uint16_t* sv = reinterpret_cast<const uint16_t*>(dn_svh[e]) + m_base;
        const float rw = kRScale * row_w[e * kSlotRows + warp];
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(
            v.x * rw * fp16_bits_to_f32(sv[0]),
            v.y * rw * fp16_bits_to_f32(sv[1]));
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(
            v.z * rw * fp16_bits_to_f32(sv[2]),
            v.w * rw * fp16_bits_to_f32(sv[3]));
        uint2* dst = reinterpret_cast<uint2*>(
            c_down + (static_cast<size_t>(e) * kSlotRows + warp) * kHidden + m_base);
        *dst = make_uint2(*reinterpret_cast<const uint32_t*>(&b01),
                          *reinterpret_cast<const uint32_t*>(&b23));
    }
}

// ============================================================================
// DECODE LAUNCH 5: Bitwise-Deterministic Token-Major Gather Epilogue (ZERO atomics!)
// ============================================================================
__global__ __launch_bounds__(256)
void k31_wide_out_det_gather_kernel(
    const __nv_bfloat16* __restrict__ c_down,
    const int* __restrict__ tok_cnt,
    const int* __restrict__ tok_src,
    __nv_bfloat16* __restrict__ out,
    const int T, const int add_to_out
) {
    constexpr int vec8_per_row = kHidden >> 3;  // 448
    __shared__ int s_idxs[2][kTopKMax];
    __shared__ int s_cnt[2];

    const int blk_base = blockIdx.x * blockDim.x;
    const int tok_lo = blk_base / vec8_per_row;
    const int ltid = threadIdx.x;

    // At most 2 distinct tokens span a 256-thread CTA (256 < 448): sort ONCE per token in SMEM (0 STACK!)
    if (ltid < 2) {
        const int tk = tok_lo + ltid;
        if (tk < T) {
            int c = tok_cnt[tk];
            if (c < 0) c = 0;
            if (c > kTopKMax) c = kTopKMax;
            s_cnt[ltid] = c;
            int* idxs = s_idxs[ltid];
            for (int i = 0; i < c; ++i) idxs[i] = tok_src[tk * kTopKMax + i];
            for (int i = 1; i < c; ++i) {
                const int key = idxs[i];
                int j = i - 1;
                while (j >= 0 && idxs[j] > key) {
                    idxs[j + 1] = idxs[j];
                    --j;
                }
                idxs[j + 1] = key;
            }
        } else {
            s_cnt[ltid] = 0;
        }
    }
    __syncthreads();

    const int tid = blk_base + ltid;
    const int total = T * vec8_per_row;
    if (tid >= total) return;

    const int tok = tid / vec8_per_row;
    const int v8  = tid - tok * vec8_per_row;
    const int slot_t = tok - tok_lo;
    const int n_use = s_cnt[slot_t];

    uint4* dst = reinterpret_cast<uint4*>(out + static_cast<size_t>(tok) * kHidden) + v8;
    if (n_use == 0) {
        if (!add_to_out) *dst = make_uint4(0u, 0u, 0u, 0u);
        return;
    }

    const int* idxs = s_idxs[slot_t];

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (add_to_out) {
        const uint4 cur = *dst;
        const float2 c0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cur.x));
        const float2 c1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cur.y));
        const float2 c2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cur.z));
        const float2 c3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cur.w));
        acc[0] = c0.x; acc[1] = c0.y; acc[2] = c1.x; acc[3] = c1.y;
        acc[4] = c2.x; acc[5] = c2.y; acc[6] = c3.x; acc[7] = c3.y;
    }

    for (int i = 0; i < n_use; ++i) {
        const uint4 v = *(reinterpret_cast<const uint4*>(
            c_down + static_cast<size_t>(idxs[i]) * kHidden) + v8);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        acc[0] += f0.x; acc[1] += f0.y; acc[2] += f1.x; acc[3] += f1.y;
        acc[4] += f2.x; acc[5] += f2.y; acc[6] += f3.x; acc[7] += f3.y;
    }

    const __nv_bfloat162 o0 = __floats2bfloat162_rn(acc[0], acc[1]);
    const __nv_bfloat162 o1 = __floats2bfloat162_rn(acc[2], acc[3]);
    const __nv_bfloat162 o2 = __floats2bfloat162_rn(acc[4], acc[5]);
    const __nv_bfloat162 o3 = __floats2bfloat162_rn(acc[6], acc[7]);
    uint4 res;
    res.x = *reinterpret_cast<const uint32_t*>(&o0);
    res.y = *reinterpret_cast<const uint32_t*>(&o1);
    res.z = *reinterpret_cast<const uint32_t*>(&o2);
    res.w = *reinterpret_cast<const uint32_t*>(&o3);
    *dst = res;
}

// ============================================================================
// UNIFIED SINGLE-PASS K=3 + K=4 DECODE PATH (r14 fast decode: L2)
//   - Packs all active K=3 (hk=6) & K=4 (hk=8) experts into ONE compact array
//     [0 .. n_live-1] with n_cap = min(T * topk, N_exl3) (2x fewer slots!)
//   - Unified Up & Down kernels run K=3 and K=4 in ONE single GPU wave each
//     (6 launches/layer instead of 8, 0 serial K3->K4 drain, REG<=64, 4 CTAs/SM)
//   - Stage-in & Act-SiTU iterate over T_rows = min(T, 8) and bound on n_live[0]
//     (8x fewer warps at T=2, zero wasted empty-slot iterations)
// ============================================================================
struct Exl3WinK3K4 {
    int nw, kb, ia, ib, s2;

    __device__ __forceinline__ void init(int lane, int hk) {
        nw = hk * 4;       // 24 (K=3) or 32 (K=4), CTA-uniform
        kb = hk >> 1;      // 3 or 4, CTA-uniform
        const int b0 = (lane * 8 + 257) * kb - 16;
        const int b2 = b0 + 7 * kb + 16;
        const int i0 = b0 >> 5;
        const int i2 = (b2 - 1) >> 5;
        s2 = ((i2 + 1) << 5) - b2;
        // Exact mod without division: for both nw=24 & nw=32 and lane in [0..31],
        // i0 in [nw-1 .. 2*nw-2] and i2 in [nw .. 2*nw-1].
        ia = (i0 >= nw) ? (i0 - nw) : i0;
        ib = i2 - nw;
    }

    __device__ __forceinline__ void load_l2ef(const uint32_t* tile, uint32_t r[2], uint64_t pol) const {
        r[0] = ld_global_l2ef_u32(tile + ia, pol);
        r[1] = ld_global_l2ef_u32(tile + ib, pol);
    }

    __device__ __forceinline__ void frag(const uint32_t r[2],
                                         uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) const {
        const uint64_t m = (static_cast<uint64_t>(r[0]) << 32) | static_cast<uint64_t>(r[1]);
        uint32_t cw[8];
        int sh = s2 + 7 * kb;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            cw[j] = static_cast<uint32_t>(m >> sh) & 0xFFFFu;
            sh -= kb;
        }
        a0 = mul1x2(cw[0], cw[1]);
        a2 = mul1x2(cw[2], cw[3]);
        a1 = mul1x2(cw[4], cw[5]);
        a3 = mul1x2(cw[6], cw[7]);
    }
};

__global__ __launch_bounds__(256, 1)
void k31_wide_build_slots_k3k4_kernel(
    const void* __restrict__ ids_v,          // [T, k] int32 or int64
    const void* __restrict__ wts_v,          // [T, k] fp32 or fp16
    const int64_t* __restrict__ ptab,        // [9, E] device pointer table
    const uint8_t* __restrict__ expert_hk,   // [E] in {0, 6 (K=3), 8 (K=4)}
    int* __restrict__ row_map,               // [n_cap, 8]
    float* __restrict__ row_w,               // [n_cap, 8]
    int64_t* __restrict__ stab,              // [9 * n_cap]
    uint8_t* __restrict__ slot_hk,           // [n_cap]
    int* __restrict__ n_live_out,            // [2]: {clamped_live, overflow_flag}
    int* __restrict__ tok_cnt,               // [T]
    int* __restrict__ tok_src,               // [T, 16] slot*8 + row
    const int T, const int k, const int E,
    const int n_cap,
    const int ids32, const int wts16
) {
    extern __shared__ uint32_t sm_raw[];
    const int W = (T + 31) >> 5;
    uint32_t* mask = sm_raw;
    int* nsl       = reinterpret_cast<int*>(mask + static_cast<size_t>(E) * W);
    int* base      = nsl + E;
    uint8_t* eb_sm = reinterpret_cast<uint8_t*>(base + (E + 1));

    __shared__ int s_chunk_tot[8];
    __shared__ int s_chunk_off[8];

    const int tid  = threadIdx.x;
    const int nt   = blockDim.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int N    = T * k;
    const size_t nc = static_cast<size_t>(n_cap);

    auto id_of = [&](int i) -> int {
        return ids32 ? reinterpret_cast<const int*>(ids_v)[i]
                     : static_cast<int>(reinterpret_cast<const int64_t*>(ids_v)[i]);
    };
    auto w_of = [&](int i) -> float {
        return wts16 ? __half2float(reinterpret_cast<const half*>(wts_v)[i])
                     : reinterpret_cast<const float*>(wts_v)[i];
    };

    for (int t = tid; t < T; t += nt) tok_cnt[t] = 0;
    for (int e = tid; e < E; e += nt) eb_sm[e] = expert_hk[e];
    for (int i = tid; i < E * W; i += nt) mask[i] = 0u;
    __syncthreads();

    for (int i = tid; i < N; i += nt) {
        const int e = id_of(i);
        if (e < 0 || e >= E) continue;
        const uint8_t hk = eb_sm[e];
        if ((hk != 6u && hk != 8u) || w_of(i) == 0.0f) continue;
        const int t = i / k;
        atomicOr(&mask[e * W + (t >> 5)], 1u << (t & 31));
    }
    __syncthreads();

    for (int e = tid; e < E; e += nt) {
        int c = 0;
        for (int w = 0; w < W; ++w) c += __popc(mask[e * W + w]);
        nsl[e] = (c + 7) >> 3;
    }
    __syncthreads();

    int running = 0;
    for (int blk = 0; blk < E; blk += 256) {
        const int e = blk + tid;
        const int v = (e < E) ? nsl[e] : 0;
        int inc = v;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, inc, off);
            if (lane >= off) inc += up;
        }
        if (lane == 31) s_chunk_tot[warp] = inc;
        __syncthreads();
        if (warp == 0 && lane < 8) {
            int wv = s_chunk_tot[lane];
            int ex = wv;
            for (int off = 1; off < 8; off <<= 1) {
                const int up = __shfl_up_sync(0xFFu, ex, off);
                if (lane >= off) ex += up;
            }
            s_chunk_off[lane] = ex - wv;
        }
        __syncthreads();
        if (e < E) base[e] = running + s_chunk_off[warp] + inc - v;
        running += s_chunk_off[7] + s_chunk_tot[7];
        __syncthreads();
    }
    if (tid == 0) {
        base[E] = running;
        n_live_out[0] = min(running, n_cap);
        n_live_out[1] = (running > n_cap) ? 1 : 0;
    }
    __syncthreads();

    for (int e = tid; e < E; e += nt) {
        const int ns = nsl[e];
        if (ns == 0) continue;
        const uint8_t hk = eb_sm[e];
        const int s0 = base[e];

        const int64_t* pt_e = ptab + e;
        const size_t Es = static_cast<size_t>(E);
        for (int j = 0; j < ns; ++j) {
            const int s = s0 + j;
            if (s >= n_cap) break;
            const size_t ss = static_cast<size_t>(s);
            slot_hk[s]                   = hk;
            stab[2 * ss]                 = pt_e[0 * Es];
            stab[2 * ss + 1]             = pt_e[1 * Es];
            stab[2 * nc + 2 * ss]        = pt_e[2 * Es];
            stab[2 * nc + 2 * ss + 1]    = pt_e[3 * Es];
            stab[4 * nc + 2 * ss]        = pt_e[4 * Es];
            stab[4 * nc + 2 * ss + 1]    = pt_e[5 * Es];
            stab[6 * nc + ss]            = pt_e[6 * Es];
            stab[7 * nc + ss]            = pt_e[7 * Es];
            stab[8 * nc + ss]            = pt_e[8 * Es];
        }

        int r = 0;
        for (int w = 0; w < W; ++w) {
            uint32_t m = mask[e * W + w];
            while (m) {
                const int t = w * 32 + (__ffs(static_cast<int>(m)) - 1);
                m &= m - 1u;
                float acc = 0.0f;
                for (int j = 0; j < k; ++j) {
                    if (id_of(t * k + j) == e) acc += w_of(t * k + j);
                }
                const int s = s0 + (r >> 3);
                const int rr = r & 7;
                if (s < n_cap) {
                    const int slot_row = s * 8 + rr;
                    row_map[slot_row] = t;
                    row_w[slot_row]   = acc;
                    const int pos = atomicAdd(tok_cnt + t, 1);
                    if (pos < kTopKMax) {
                        tok_src[t * kTopKMax + pos] = slot_row;
                    }
                }
                ++r;
            }
        }
        for (; r < ns * 8; ++r) {
            const int s = s0 + (r >> 3);
            if (s < n_cap) {
                row_map[s * 8 + (r & 7)] = -1;
                row_w[s * 8 + (r & 7)]   = 0.0f;
            }
        }
    }
}

__global__ __launch_bounds__(128)
void k31_wide_stage_in_bfrag_k3k4_kernel(
    const __nv_bfloat16* __restrict__ xs,
    const int* __restrict__ row_map,
    const uintptr_t* __restrict__ up_suh,
    const int* __restrict__ n_live,
    uint32_t* __restrict__ up_bfrag,
    const int T_rows
) {
    constexpr int nblk = kHidden >> 7;        // 28
    constexpr int Kt16 = kHidden >> 4;        // 224
    const int n_live_e = n_live[0];
    const int total = (2 * n_live_e) * T_rows * nblk;
    const int warps_grid = (gridDim.x * blockDim.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int kt_local = lane >> 2;
    const int w_off = (lane & 2) ? 1 : 0;
    const int tig = (lane & 1) * 2;
    const int stride_s = T_rows * nblk;

    for (int task = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
         task < total; task += warps_grid) {
        const int slot = task / stride_s;
        const int e = slot >> 1;
        const int rem = task - slot * stride_s;
        const int row = rem / nblk;
        const int bk  = rem - row * nblk;
        const int tok = row_map[e * kSlotRows + row];

        uint32_t p0 = 0u, p1 = 0u;
        if (tok >= 0) {
            const int col = bk * 128 + lane * 4;
            const __nv_bfloat16* xp = xs + static_cast<size_t>(tok) * kHidden + col;
            const uint16_t* sp = reinterpret_cast<const uint16_t*>(up_suh[slot]) + col;
            float v0 = __bfloat162float(xp[0]) * fp16_bits_to_f32(sp[0]);
            float v1 = __bfloat162float(xp[1]) * fp16_bits_to_f32(sp[1]);
            float v2 = __bfloat162float(xp[2]) * fp16_bits_to_f32(sp[2]);
            float v3 = __bfloat162float(xp[3]) * fp16_bits_to_f32(sp[3]);
            had128_warp(v0, v1, v2, v3, lane);
            p0 = pack_f16x2(__float2half_rn(v0 * kRScale), __float2half_rn(v1 * kRScale));
            p1 = pack_f16x2(__float2half_rn(v2 * kRScale), __float2half_rn(v3 * kRScale));
        }

        const int kt = bk * 8 + kt_local;
        uint32_t* dst = up_bfrag + (((static_cast<size_t>(slot) * Kt16 + kt) * 32) + row * 4 + tig) * 2 + w_off;
        dst[0] = p0;
        dst[2] = p1;
    }
}

__global__ __launch_bounds__(256, 4)
void k31_exl3_moe_up_k3k4_kernel(
    const uintptr_t* __restrict__ up_tr,
    const uintptr_t* __restrict__ up_svh,
    const uint32_t* __restrict__ up_bfrag,
    const int* __restrict__ row_map,
    const uint8_t* __restrict__ slot_hk,
    const int* __restrict__ n_live,
    half* __restrict__ c_up
) {
    constexpr int PF   = 4;
    constexpr int Kt16 = kHidden >> 4;      // 224
    constexpr int MB   = kInter >> 7;       // 3

    const int blk  = blockIdx.x;
    const int slot = blk / MB;
    const int bm   = blk - slot * MB;
    const int e    = slot >> 1;
    if (e >= n_live[0]) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;
    const int nt   = bm * 8 + warp;

    Exl3WinK3K4 win;
    win.init(lane, static_cast<int>(slot_hk[e]));

    const uint32_t* tr = reinterpret_cast<const uint32_t*>(up_tr[slot]) +
                         static_cast<size_t>(nt) * Kt16 * win.nw;
    const uint32_t* bf_slot = up_bfrag + static_cast<size_t>(slot) * Kt16 * 32 * 2;
    const uint64_t pol = create_l2_evict_first_policy();

    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
    uint32_t pf[PF][2];
#pragma unroll
    for (int d = 0; d < PF; ++d) {
        win.load_l2ef(tr + static_cast<size_t>(d) * win.nw, pf[d], pol);
    }

    for (int kt = 0; kt < Kt16; kt += PF) {
#pragma unroll
        for (int d = 0; d < PF; ++d) {
            const uint32_t r[2] = {pf[d][0], pf[d][1]};
            if (kt + d + PF < Kt16) {
                win.load_l2ef(tr + static_cast<size_t>(kt + d + PF) * win.nw, pf[d], pol);
            }
            uint32_t a0, a1, a2, a3;
            win.frag(r, a0, a1, a2, a3);
            const uint2 q = __ldg(reinterpret_cast<const uint2*>(
                bf_slot + (static_cast<size_t>(kt + d) * 32 + lane) * 2));
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(q.x), "r"(q.y));
        }
    }

    __shared__ __align__(16) float s_red[kSlotRows][128];
    const int f0 = warp * 16 + gid;
    const int f1 = f0 + 8;
    s_red[2 * tig][f0]     = c0;
    s_red[2 * tig + 1][f0] = c1;
    s_red[2 * tig][f1]     = c2;
    s_red[2 * tig + 1][f1] = c3;
    __syncthreads();

    if (row_map[e * kSlotRows + warp] >= 0) {
        float4 v = *reinterpret_cast<const float4*>(&s_red[warp][lane * 4]);
        had128_warp(v.x, v.y, v.z, v.w, lane);
        const int m_base = bm * 128 + lane * 4;
        const uint16_t* sv = reinterpret_cast<const uint16_t*>(up_svh[slot]) + m_base;
        const uint32_t h01 = pack_f16x2(
            __float2half_rn(v.x * kRScale * fp16_bits_to_f32(sv[0])),
            __float2half_rn(v.y * kRScale * fp16_bits_to_f32(sv[1])));
        const uint32_t h23 = pack_f16x2(
            __float2half_rn(v.z * kRScale * fp16_bits_to_f32(sv[2])),
            __float2half_rn(v.w * kRScale * fp16_bits_to_f32(sv[3])));
        uint2* dst = reinterpret_cast<uint2*>(
            c_up + (static_cast<size_t>(slot) * kSlotRows + warp) * kInter + m_base);
        *dst = make_uint2(h01, h23);
    }
}

template <bool FAST_MATH>
__global__ __launch_bounds__(128)
void k31_wide_act_situ_bfrag_k3k4_kernel(
    const half* __restrict__ c_up,
    const int* __restrict__ row_map,
    const uintptr_t* __restrict__ dn_suh,
    const int* __restrict__ n_live,
    uint32_t* __restrict__ dn_bfrag,
    const int T_rows
) {
    constexpr int nblk = kInter >> 7;
    constexpr int Kt16 = kInter >> 4;
    const int total = n_live[0] * T_rows * nblk;
    const int warps_grid = (gridDim.x * blockDim.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int kt_local = lane >> 2;
    const int w_off = (lane & 2) ? 1 : 0;
    const int tig = (lane & 1) * 2;
    const int stride_e = T_rows * nblk;

    for (int task = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
         task < total; task += warps_grid) {
        const int e = task / stride_e;
        const int rem = task - e * stride_e;
        const int row = rem / nblk;
        const int bk  = rem - row * nblk;

        if (row_map[e * kSlotRows + row] < 0) continue;
        const int col = bk * 128 + lane * 4;
        const uint2 gv = *reinterpret_cast<const uint2*>(
            c_up + (static_cast<size_t>(2 * e) * kSlotRows + row) * kInter + col);
        const uint2 uv = *reinterpret_cast<const uint2*>(
            c_up + (static_cast<size_t>(2 * e + 1) * kSlotRows + row) * kInter + col);
        const uint16_t* sd = reinterpret_cast<const uint16_t*>(dn_suh[e]) + col;

        const float2 g01 = __half22float2(*reinterpret_cast<const __half2*>(&gv.x));
        const float2 g23 = __half22float2(*reinterpret_cast<const __half2*>(&gv.y));
        const float2 u01 = __half22float2(*reinterpret_cast<const __half2*>(&uv.x));
        const float2 u23 = __half22float2(*reinterpret_cast<const __half2*>(&uv.y));

        float v0 = situ_f32<FAST_MATH>(g01.x, u01.x) * fp16_bits_to_f32(sd[0]);
        float v1 = situ_f32<FAST_MATH>(g01.y, u01.y) * fp16_bits_to_f32(sd[1]);
        float v2 = situ_f32<FAST_MATH>(g23.x, u23.x) * fp16_bits_to_f32(sd[2]);
        float v3 = situ_f32<FAST_MATH>(g23.y, u23.y) * fp16_bits_to_f32(sd[3]);

        had128_warp(v0, v1, v2, v3, lane);
        const uint32_t p0 = pack_f16x2(__float2half_rn(v0 * kRScale), __float2half_rn(v1 * kRScale));
        const uint32_t p1 = pack_f16x2(__float2half_rn(v2 * kRScale), __float2half_rn(v3 * kRScale));

        const int kt = bk * 8 + kt_local;
        uint32_t* dst = dn_bfrag + (((static_cast<size_t>(e) * Kt16 + kt) * 32) + row * 4 + tig) * 2 + w_off;
        dst[0] = p0;
        dst[2] = p1;
    }
}

__global__ __launch_bounds__(256, 4)
void k31_exl3_moe_down_k3k4_kernel(
    const uintptr_t* __restrict__ dn_tr,
    const uintptr_t* __restrict__ dn_svh,
    const uint32_t* __restrict__ dn_bfrag,
    const int* __restrict__ row_map,
    const float* __restrict__ row_w,
    const uint8_t* __restrict__ slot_hk,
    const int* __restrict__ n_live,
    __nv_bfloat16* __restrict__ c_down
) {
    constexpr int PF   = 4;
    constexpr int Kt16 = kInter >> 4;       // 24
    constexpr int MB   = kHidden >> 7;      // 28

    const int blk = blockIdx.x;
    const int e   = blk / MB;
    const int bm  = blk - e * MB;
    if (e >= n_live[0]) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;
    const int nt   = bm * 8 + warp;

    Exl3WinK3K4 win;
    win.init(lane, static_cast<int>(slot_hk[e]));

    const uint32_t* tr = reinterpret_cast<const uint32_t*>(dn_tr[e]) +
                         static_cast<size_t>(nt) * Kt16 * win.nw;
    const uint32_t* bf_slot = dn_bfrag + static_cast<size_t>(e) * Kt16 * 32 * 2;
    const uint64_t pol = create_l2_evict_first_policy();

    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
    uint32_t pf[PF][2];
#pragma unroll
    for (int d = 0; d < PF; ++d) {
        win.load_l2ef(tr + static_cast<size_t>(d) * win.nw, pf[d], pol);
    }

    for (int kt = 0; kt < Kt16; kt += PF) {
#pragma unroll
        for (int d = 0; d < PF; ++d) {
            const uint32_t r[2] = {pf[d][0], pf[d][1]};
            if (kt + d + PF < Kt16) {
                win.load_l2ef(tr + static_cast<size_t>(kt + d + PF) * win.nw, pf[d], pol);
            }
            uint32_t a0, a1, a2, a3;
            win.frag(r, a0, a1, a2, a3);
            const uint2 q = __ldg(reinterpret_cast<const uint2*>(
                bf_slot + (static_cast<size_t>(kt + d) * 32 + lane) * 2));
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(q.x), "r"(q.y));
        }
    }

    __shared__ __align__(16) float s_red[kSlotRows][128];
    const int f0 = warp * 16 + gid;
    const int f1 = f0 + 8;
    s_red[2 * tig][f0]     = c0;
    s_red[2 * tig + 1][f0] = c1;
    s_red[2 * tig][f1]     = c2;
    s_red[2 * tig + 1][f1] = c3;
    __syncthreads();

    if (row_map[e * kSlotRows + warp] >= 0) {
        float4 v = *reinterpret_cast<const float4*>(&s_red[warp][lane * 4]);
        had128_warp(v.x, v.y, v.z, v.w, lane);
        const int m_base = bm * 128 + lane * 4;
        const uint16_t* sv = reinterpret_cast<const uint16_t*>(dn_svh[e]) + m_base;
        const float rw = kRScale * row_w[e * kSlotRows + warp];
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(
            v.x * rw * fp16_bits_to_f32(sv[0]),
            v.y * rw * fp16_bits_to_f32(sv[1]));
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(
            v.z * rw * fp16_bits_to_f32(sv[2]),
            v.w * rw * fp16_bits_to_f32(sv[3]));
        uint2* dst = reinterpret_cast<uint2*>(
            c_down + (static_cast<size_t>(e) * kSlotRows + warp) * kHidden + m_base);
        *dst = make_uint2(*reinterpret_cast<const uint32_t*>(&b01),
                          *reinterpret_cast<const uint32_t*>(&b23));
    }
}

// ============================================================================
// R17 EXL3 MoE DECODE FUSION 1 + FUSION 2 (100% Opt-In, STACK=0, LOCAL=0!)
//   - Fusion 1 (`k31_wide_build_and_stage_in_k3k4_kernel`):
//       Fuses `build_slots_k3k4 + stage_in_bfrag_k3k4` into 1 launch (-92/step).
//       * Replicated L2-broadcast O(N log N) bitonic sort on N = T*k <= 128 pairs
//         (1-warp shuffle sort when T<=2 & N<=32 -> 0 barriers during sort!).
//       * Deduplicates duplicate (e, t), computes exact compact slots [0..n_live-1]
//         with ZERO E=896 scans and ZERO atomics!
//       * blockIdx.x == 0 emits n_live[0..1], tok_cnt[0..T-1], and tok_src[0..T-1, 0..15]
//         ALREADY SORTED IN STRICT ASCENDING slot_row = s*8 + rr ORDER!
//       * Gate CTA (bk_half==0) writes coalesced metadata (row_map, row_w, slot_hk, 9 stab ptrs).
//       * Phase B runs in-CTA H128(x[tok] * up_suh) -> up_bfrag ONLY for active rows [0..run_len-1].
//   - Fusion 2 (`k31_exl3_moe_up_act_k3k4_kernel`):
//       Fuses `up_k3k4 + act_situ_bfrag_k3k4` into 1 launch (-92/step) via self-resetting
//       partner-handoff epilogue (`act_done[e * 3 + bm]`), strictly gated on SM120
//       `REG <= 64, STACK == 0, LOCAL == 0` (automatic 6->4 safe fallback otherwise!).
// ============================================================================

#ifndef K31_EXL3_ENABLE_FUSED_UP_ACT
#define K31_EXL3_ENABLE_FUSED_UP_ACT 1
#endif

static __device__ __forceinline__ uint2 ld_global_cg_u2(const uint2* p) {
    uint2 v;
    asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

static __device__ __forceinline__ void st_global_cg_u2(uint2* p, uint2 v) {
    asm volatile("st.global.cg.v2.u32 [%0], {%1, %2};" : : "l"(p), "r"(v.x), "r"(v.y) : "memory");
}

static __device__ __forceinline__ int atomic_add_acq_rel_gpu_s32(int* p, int val) {
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;"
                 : "=r"(old) : "l"(p), "r"(val) : "memory");
    return old;
}

static __device__ __forceinline__ void st_global_cg_s32(int* p, int val) {
    asm volatile("st.global.cg.s32 [%0], %1;" : : "l"(p), "r"(val) : "memory");
}

template <bool FAST_N32, int SPLIT_BK>
__global__ __launch_bounds__(128, 4)
void k31_wide_build_and_stage_in_k3k4_kernel(
    const __nv_bfloat16* __restrict__ xs,    // [T, kHidden] bf16
    const void* __restrict__ ids_v,          // [T, k] int32 or int64
    const void* __restrict__ wts_v,          // [T, k] fp32 or fp16
    const int64_t* __restrict__ ptab,        // [9, E] device pointer table
    const uint8_t* __restrict__ expert_hk,   // [E] in {0, 6 (K=3), 8 (K=4)}
    int* __restrict__ row_map,               // [n_cap, 8]
    float* __restrict__ row_w,               // [n_cap, 8]
    int64_t* __restrict__ stab,              // [9 * n_cap]
    uint8_t* __restrict__ slot_hk,           // [n_cap]
    int* __restrict__ n_live_out,            // [2]: {clamped_live, overflow_flag}
    int* __restrict__ tok_cnt,               // [T]
    int* __restrict__ tok_src,               // [T, 16] sorted ascending slot_row = s*8 + rr
    uint32_t* __restrict__ up_bfrag,         // [2 * n_cap, 224, 32, 2]
    const int T, const int k, const int E,
    const int n_cap,
    const int ids32, const int wts16
) {
    const int tid     = threadIdx.x;
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int bk_half = (SPLIT_BK == 2) ? (blockIdx.x & 1) : 0;
    const int slot    = (SPLIT_BK == 2) ? (blockIdx.x >> 1) : blockIdx.x;
    const int e_slot  = slot >> 1;
    const int is_up   = slot & 1;
    const int N       = T * k;
    const size_t nc   = static_cast<size_t>(n_cap);

    auto id_of = [&](int i) -> int {
        return ids32 ? reinterpret_cast<const int*>(ids_v)[i]
                     : static_cast<int>(reinterpret_cast<const int64_t*>(ids_v)[i]);
    };
    auto w_of = [&](int i) -> float {
        return wts16 ? __half2float(reinterpret_cast<const half*>(wts_v)[i])
                     : reinterpret_cast<const float*>(wts_v)[i];
    };
    auto load_pair = [&](int i, uint32_t& key_out, float& val_out) {
        key_out = 0xFFFFFFFFu;
        val_out = 0.0f;
        if (i < N) {
            const int ex = id_of(i);
            if (ex >= 0 && ex < E) {
                const uint8_t hk = __ldg(expert_hk + ex);
                if (hk == 6u || hk == 8u) {
                    const float w = w_of(i);
                    if (w != 0.0f) {
                        const int t = i / k;
                        const int j = i - t * k;
                        key_out = (static_cast<uint32_t>(ex) << 8) |
                                  (static_cast<uint32_t>(t) << 4) |
                                  static_cast<uint32_t>(j);
                        val_out = w;
                    }
                }
            }
        }
    };

    __shared__ int   s_n_live;
    __shared__ int   s_my_exp;
    __shared__ int   s_my_run_len;
    __shared__ int   s_my_tok[kSlotRows];
    __shared__ float s_my_w[kSlotRows];

    if constexpr (FAST_N32) {
        __shared__ uint32_t s_k32[32];
        __shared__ float    s_v32[32];

        if (warp == 0) {
            uint32_t key;
            float val;
            load_pair(lane, key, val);

            // 1-warp shuffle bitonic sort on 32 pairs (0 CTA barriers!)
#pragma unroll
            for (int sz = 2; sz <= 32; sz <<= 1) {
                const bool dir = ((lane & sz) == 0);
#pragma unroll
                for (int st = sz >> 1; st > 0; st >>= 1) {
                    const uint32_t ok = __shfl_xor_sync(0xffffffffu, key, st);
                    const float    ov = __shfl_xor_sync(0xffffffffu, val, st);
                    const bool is_lo = ((lane & st) == 0);
                    const bool do_swap = (is_lo == dir) ? (key > ok) : (key < ok);
                    if (do_swap) { key = ok; val = ov; }
                }
            }

            const bool valid = (key != 0xFFFFFFFFu);
            const uint32_t et = key >> 4;
            const uint32_t prev_et = __shfl_up_sync(0xffffffffu, et, 1);
            const uint32_t dup_mask = __ballot_sync(0xffffffffu, valid && lane > 0 && et == prev_et);

            if (dup_mask == 0u) {
                const int exp_id = static_cast<int>(key >> 8);
                const int tok_id = static_cast<int>((key >> 4) & 0xFu);
                const int prev_exp = __shfl_up_sync(0xffffffffu, exp_id, 1);
                const bool is_exp_head = valid && (lane == 0 || exp_id != prev_exp);
                const uint32_t head_mask  = __ballot_sync(0xffffffffu, is_exp_head);
                const uint32_t valid_mask = __ballot_sync(0xffffffffu, valid);
                const int n_uniq  = __popc(head_mask);
                const int n_valid = __popc(valid_mask);
                const int n_live  = (n_uniq < n_cap) ? n_uniq : n_cap;
                const uint32_t lane_le = 0xFFFFFFFFu >> (31 - lane);
                const uint32_t lane_lt = (lane == 0) ? 0u : (0xFFFFFFFFu >> (32 - lane));
                const int s = valid ? (__popc(head_mask & lane_le) - 1) : -1;
                const int head_lane = valid ? (31 - __clz(head_mask & lane_le)) : 0;
                const int rr = lane - head_lane;

                if (lane == 0) {
                    s_n_live = n_live;
                    s_my_exp = -1;
                    s_my_run_len = 0;
                }
                __syncwarp();

                if (valid && s == e_slot && s < n_live) {
                    s_my_tok[rr] = tok_id;
                    s_my_w[rr]   = val;
                    if (is_exp_head) {
                        const uint32_t after_h = head_mask & (~lane_le);
                        const int end_lane = (after_h != 0u) ? (__ffs(static_cast<int>(after_h)) - 1) : n_valid;
                        s_my_exp = exp_id;
                        s_my_run_len = end_lane - lane;
                    }
                }

                if (blockIdx.x == 0) {
                    const uint32_t m0 = __ballot_sync(0xffffffffu, valid && s < n_live && tok_id == 0);
                    const uint32_t m1 = __ballot_sync(0xffffffffu, valid && s < n_live && tok_id == 1);
                    if (valid && s < n_live) {
                        const uint32_t my_tm = (tok_id == 0) ? m0 : m1;
                        const int pos = __popc(my_tm & lane_lt);
                        if (pos < kTopKMax) {
                            tok_src[tok_id * kTopKMax + pos] = (s << 3) + rr;
                        }
                    }
                    if (lane == 0) {
                        n_live_out[0] = n_live;
                        n_live_out[1] = (n_uniq > n_cap) ? 1 : 0;
                        tok_cnt[0] = __popc(m0);
                        if (T > 1) tok_cnt[1] = __popc(m1);
                    }
                }
            } else {
                // Rare duplicate (e, t) exact dedup fallback (still 0 extra CTA barriers)
                s_k32[lane] = key;
                s_v32[lane] = val;
                __syncwarp();
                if (lane == 0) {
                    int s = -1;
                    int prev_e = -1;
                    int rr = 0;
                    int tcnt0 = 0, tcnt1 = 0;
                    s_my_exp = -1;
                    s_my_run_len = 0;
                    int i = 0;
                    while (i < 32 && s_k32[i] != 0xFFFFFFFFu) {
                        const uint32_t k0 = s_k32[i];
                        const uint32_t et0 = k0 >> 4;
                        const int ex = static_cast<int>(k0 >> 8);
                        const int tk = static_cast<int>((k0 >> 4) & 0xFu);
                        float wsum = s_v32[i];
                        ++i;
                        while (i < 32 && s_k32[i] != 0xFFFFFFFFu && (s_k32[i] >> 4) == et0) {
                            wsum += s_v32[i];
                            ++i;
                        }
                        if (ex != prev_e) {
                            ++s;
                            prev_e = ex;
                            rr = 0;
                        }
                        if (s < n_cap) {
                            if (s == e_slot) {
                                s_my_exp = ex;
                                s_my_tok[rr] = tk;
                                s_my_w[rr]   = wsum;
                                s_my_run_len = rr + 1;
                            }
                            if (blockIdx.x == 0 && tk < T) {
                                const int pos = (tk == 0) ? (tcnt0++) : (tcnt1++);
                                if (pos < kTopKMax) {
                                    tok_src[tk * kTopKMax + pos] = (s << 3) + rr;
                                }
                            }
                        }
                        ++rr;
                    }
                    const int n_uniq = s + 1;
                    const int n_live = (n_uniq < n_cap) ? n_uniq : n_cap;
                    s_n_live = n_live;
                    if (blockIdx.x == 0) {
                        n_live_out[0] = n_live;
                        n_live_out[1] = (n_uniq > n_cap) ? 1 : 0;
                        tok_cnt[0] = tcnt0;
                        if (T > 1) tok_cnt[1] = tcnt1;
                    }
                }
            }
        }
        __syncthreads();
    } else {
        // 4-warp bitonic sort on N <= 128 pairs (4 barriers for sort + 2 for compact!)
        __shared__ uint32_t s_key[2][128];
        __shared__ float    s_val[2][128];
        __shared__ int      s_u_tok[128];
        __shared__ float    s_u_w[128];
        __shared__ int      s_u_slot[128];
        __shared__ int      s_slot_start[129];
        __shared__ int      s_slot_exp[128];
        __shared__ int      s_w_et[4];
        __shared__ int      s_w_exp[4];
        __shared__ int      s_n_uniq;

        uint32_t key;
        float val;
        load_pair(tid, key, val);

        // Stage 1: in-warp bitonic sort for sz = 2, 4, 8, 16, 32 (0 barriers!)
#pragma unroll
        for (int sz = 2; sz <= 32; sz <<= 1) {
            const bool dir = ((tid & sz) == 0);
#pragma unroll
            for (int st = sz >> 1; st > 0; st >>= 1) {
                const uint32_t ok = __shfl_xor_sync(0xffffffffu, key, st);
                const float    ov = __shfl_xor_sync(0xffffffffu, val, st);
                const bool is_lo = ((tid & st) == 0);
                if ((is_lo == dir) ? (key > ok) : (key < ok)) { key = ok; val = ov; }
            }
        }
        s_key[0][tid] = key;
        s_val[0][tid] = val;
        __syncthreads();

        // Stage 2: sz = 64
        {
            const bool dir = ((tid & 64) == 0);
            const int p32 = tid ^ 32;
            const uint32_t ok = s_key[0][p32];
            const float    ov = s_val[0][p32];
            const bool is_lo = ((tid & 32) == 0);
            if ((is_lo == dir) ? (key > ok) : (key < ok)) { key = ok; val = ov; }
#pragma unroll
            for (int st = 16; st > 0; st >>= 1) {
                const uint32_t wk = __shfl_xor_sync(0xffffffffu, key, st);
                const float    wv = __shfl_xor_sync(0xffffffffu, val, st);
                const bool wlo = ((tid & st) == 0);
                if ((wlo == dir) ? (key > wk) : (key < wk)) { key = wk; val = wv; }
            }
            s_key[1][tid] = key;
            s_val[1][tid] = val;
            __syncthreads();
        }

        // Stage 3: sz = 128 (ascending everywhere)
        {
            const int p64 = tid ^ 64;
            const uint32_t ok64 = s_key[1][p64];
            const float    ov64 = s_val[1][p64];
            const bool lo64 = ((tid & 64) == 0);
            if (lo64 ? (key > ok64) : (key < ok64)) { key = ok64; val = ov64; }
            s_key[0][tid] = key;
            s_val[0][tid] = val;
            __syncthreads();

            const int p32 = tid ^ 32;
            const uint32_t ok32 = s_key[0][p32];
            const float    ov32 = s_val[0][p32];
            const bool lo32 = ((tid & 32) == 0);
            if (lo32 ? (key > ok32) : (key < ok32)) { key = ok32; val = ov32; }
#pragma unroll
            for (int st = 16; st > 0; st >>= 1) {
                const uint32_t wk = __shfl_xor_sync(0xffffffffu, key, st);
                const float    wv = __shfl_xor_sync(0xffffffffu, val, st);
                const bool wlo = ((tid & st) == 0);
                if (wlo ? (key > wk) : (key < wk)) { key = wk; val = wv; }
            }
            s_key[1][tid] = key;
            s_val[1][tid] = val;
            __syncthreads();
        }

        // Deduplicate (e, t) and compute compact slot ranges via ballot prefix sum
        const uint32_t k_cur = s_key[1][tid];
        const bool valid = (k_cur != 0xFFFFFFFFu);
        const uint32_t et_cur = k_cur >> 4;
        const uint32_t ex_cur = k_cur >> 8;
        const bool is_et_head  = valid && (tid == 0 || (s_key[1][tid - 1] >> 4) != et_cur);
        const bool is_exp_head = valid && (tid == 0 || (s_key[1][tid - 1] >> 8) != ex_cur);

        float w_sum = 0.0f;
        if (is_et_head) {
            w_sum = s_val[1][tid];
            int nx = tid + 1;
            while (nx < 128 && s_key[1][nx] != 0xFFFFFFFFu && (s_key[1][nx] >> 4) == et_cur) {
                w_sum += s_val[1][nx];
                ++nx;
            }
        }

        const uint32_t lane_le = 0xFFFFFFFFu >> (31 - lane);
        const uint32_t bm_et  = __ballot_sync(0xffffffffu, is_et_head);
        const uint32_t bm_exp = __ballot_sync(0xffffffffu, is_exp_head);
        const int w_inc_et  = __popc(bm_et & lane_le);
        const int w_inc_exp = __popc(bm_exp & lane_le);
        if (lane == 31) {
            s_w_et[warp]  = __popc(bm_et);
            s_w_exp[warp] = __popc(bm_exp);
        }
        __syncthreads();

        int off_et = 0, off_exp = 0;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (w < warp) {
                off_et  += s_w_et[w];
                off_exp += s_w_exp[w];
            }
        }
        const int inc_et  = off_et  + w_inc_et;
        const int inc_exp = off_exp + w_inc_exp;
        const int tot_et  = s_w_et[0]  + s_w_et[1]  + s_w_et[2]  + s_w_et[3];
        const int tot_exp = s_w_exp[0] + s_w_exp[1] + s_w_exp[2] + s_w_exp[3];

        if (is_et_head) {
            const int u_idx = inc_et - 1;
            const int s_idx = inc_exp - 1;
            s_u_tok[u_idx]  = static_cast<int>((k_cur >> 4) & 0xFu);
            s_u_w[u_idx]    = w_sum;
            s_u_slot[u_idx] = s_idx;
            if (is_exp_head) {
                s_slot_start[s_idx] = u_idx;
                s_slot_exp[s_idx]   = static_cast<int>(ex_cur);
            }
        }
        if (tid == 0) {
            s_slot_start[tot_exp] = tot_et;
            s_n_uniq = tot_exp;
            s_n_live = (tot_exp < n_cap) ? tot_exp : n_cap;
        }
        __syncthreads();

        const int n_uniq = s_n_uniq;
        const int n_live = s_n_live;
        if (blockIdx.x == 0) {
            if (tid == 0) {
                n_live_out[0] = n_live;
                n_live_out[1] = (n_uniq > n_cap) ? 1 : 0;
            }
            if (tid < T) {
                const int n_et_live = s_slot_start[n_live];
                int cnt = 0;
                for (int u = 0; u < n_et_live; ++u) {
                    if (s_u_tok[u] == tid) {
                        if (cnt < kTopKMax) {
                            const int s = s_u_slot[u];
                            const int rr = u - s_slot_start[s];
                            tok_src[tid * kTopKMax + cnt] = (s << 3) + rr;
                        }
                        ++cnt;
                    }
                }
                tok_cnt[tid] = cnt;
            }
        }

        if (e_slot < n_live) {
            const int st_u = s_slot_start[e_slot];
            const int rl   = s_slot_start[e_slot + 1] - st_u;
            if (tid == 0) {
                s_my_exp = s_slot_exp[e_slot];
                s_my_run_len = rl;
            }
            if (tid < rl) {
                s_my_tok[tid] = s_u_tok[st_u + tid];
                s_my_w[tid]   = s_u_w[st_u + tid];
            }
        }
        __syncthreads();
    }

    // Early exit for inactive slots (AFTER blockIdx.x == 0 emitted n_live / tok_cnt / tok_src!)
    if (e_slot >= s_n_live) return;

    const int my_exp  = s_my_exp;
    const int run_len = s_my_run_len;
    const size_t Es   = static_cast<size_t>(E);

    // Coalesced metadata writes by Gate CTA (bk_half == 0) in parallel across threads 0..8
    if (is_up == 0 && bk_half == 0) {
        if (tid < kSlotRows) {
            row_map[e_slot * kSlotRows + tid] = (tid < run_len) ? s_my_tok[tid] : -1;
            row_w[e_slot * kSlotRows + tid]   = (tid < run_len) ? s_my_w[tid]   : 0.0f;
        }
        if (tid == 0) {
            slot_hk[e_slot] = __ldg(expert_hk + my_exp);
        }
        if (tid < 9) {
            const size_t ss = static_cast<size_t>(e_slot);
            const int64_t ptr_val = ptab[static_cast<size_t>(tid) * Es + static_cast<size_t>(my_exp)];
            const size_t stab_idx = (tid < 6)
                ? (static_cast<size_t>(tid >> 1) * (2 * nc) + 2 * ss + static_cast<size_t>(tid & 1))
                : (static_cast<size_t>(tid) * nc + ss);
            stab[stab_idx] = ptr_val;
        }
    }

    // Phase B (in-CTA, zero launch boundary!): H128(x[tok] * up_suh) -> up_bfrag[slot]
    // Iterates ONLY over active rows [0 .. run_len - 1] (skips all empty tok < 0 rows!)
    constexpr int kNBlk = kHidden >> 7;  // 28
    constexpr int Kt16  = kHidden >> 4;  // 224
    const int bk_beg = (SPLIT_BK == 2) ? (bk_half * (kNBlk >> 1)) : 0;
    const int n_bk   = (SPLIT_BK == 2) ? (kNBlk >> 1) : kNBlk;
    const int n_tasks = run_len * n_bk;

    const uint16_t* suh_base = reinterpret_cast<const uint16_t*>(
        ptab[static_cast<size_t>(2 + is_up) * Es + static_cast<size_t>(my_exp)]);
    const int kt_local = lane >> 2;
    const int w_off    = (lane & 2) ? 1 : 0;
    const int tig      = (lane & 1) * 2;

    for (int task = warp; task < n_tasks; task += 4) {
        const int row = task / n_bk;
        const int bk  = bk_beg + (task - row * n_bk);
        const int tok = s_my_tok[row];
        const int col = bk * 128 + lane * 4;
        const __nv_bfloat16* xp = xs + static_cast<size_t>(tok) * kHidden + col;
        const uint16_t* sp = suh_base + col;
        float v0 = __bfloat162float(xp[0]) * fp16_bits_to_f32(sp[0]);
        float v1 = __bfloat162float(xp[1]) * fp16_bits_to_f32(sp[1]);
        float v2 = __bfloat162float(xp[2]) * fp16_bits_to_f32(sp[2]);
        float v3 = __bfloat162float(xp[3]) * fp16_bits_to_f32(sp[3]);
        had128_warp(v0, v1, v2, v3, lane);
        const uint32_t p0 = pack_f16x2(__float2half_rn(v0 * kRScale), __float2half_rn(v1 * kRScale));
        const uint32_t p1 = pack_f16x2(__float2half_rn(v2 * kRScale), __float2half_rn(v3 * kRScale));

        const int kt = bk * 8 + kt_local;
        uint32_t* dst = up_bfrag + (((static_cast<size_t>(slot) * Kt16 + kt) * 32) + row * 4 + tig) * 2 + w_off;
        dst[0] = p0;
        dst[2] = p1;
    }
}

#if K31_EXL3_ENABLE_FUSED_UP_ACT
template <bool FAST_MATH>
__global__ __launch_bounds__(256, 4)
void k31_exl3_moe_up_act_k3k4_kernel(
    const uintptr_t* __restrict__ up_tr,
    const uintptr_t* __restrict__ up_svh,
    const uint32_t* __restrict__ up_bfrag,
    const int* __restrict__ row_map,
    const uint8_t* __restrict__ slot_hk,
    const int* __restrict__ n_live,
    half* __restrict__ c_up,
    const uintptr_t* __restrict__ dn_suh,
    uint32_t* __restrict__ dn_bfrag,
    int* __restrict__ act_done
) {
    constexpr int PF   = 4;
    constexpr int Kt16 = kHidden >> 4;      // 224
    constexpr int MB   = kInter >> 7;       // 3

    {
        const int blk  = blockIdx.x;
        const int slot = blk / MB;
        const int e    = slot >> 1;
        if (e >= n_live[0]) return;
    }

    __shared__ __align__(16) float s_red[kSlotRows][128];

    // Phase A: Unified K3+K4 Up/Gate EXL3 MUL1 GEMM (identical inner loop, zero extra live regs!)
    {
        const int blk  = blockIdx.x;
        const int slot = blk / MB;
        const int bm   = blk - slot * MB;
        const int e    = slot >> 1;

        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int gid  = lane >> 2;
        const int tig  = lane & 3;
        const int nt   = bm * 8 + warp;

        Exl3WinK3K4 win;
        win.init(lane, static_cast<int>(slot_hk[e]));

        const uint32_t* tr = reinterpret_cast<const uint32_t*>(up_tr[slot]) +
                             static_cast<size_t>(nt) * Kt16 * win.nw;
        const uint32_t* bf_slot = up_bfrag + static_cast<size_t>(slot) * Kt16 * 32 * 2;
        const uint64_t pol = create_l2_evict_first_policy();

        float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
        uint32_t pf[PF][2];
#pragma unroll
        for (int d = 0; d < PF; ++d) {
            win.load_l2ef(tr + static_cast<size_t>(d) * win.nw, pf[d], pol);
        }

        for (int kt = 0; kt < Kt16; kt += PF) {
#pragma unroll
            for (int d = 0; d < PF; ++d) {
                const uint32_t r[2] = {pf[d][0], pf[d][1]};
                if (kt + d + PF < Kt16) {
                    win.load_l2ef(tr + static_cast<size_t>(kt + d + PF) * win.nw, pf[d], pol);
                }
                uint32_t a0, a1, a2, a3;
                win.frag(r, a0, a1, a2, a3);
                const uint2 q = __ldg(reinterpret_cast<const uint2*>(
                    bf_slot + (static_cast<size_t>(kt + d) * 32 + lane) * 2));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(q.x), "r"(q.y));
            }
        }

        const int f0 = warp * 16 + gid;
        const int f1 = f0 + 8;
        s_red[2 * tig][f0]     = c0;
        s_red[2 * tig + 1][f0] = c1;
        s_red[2 * tig][f1]     = c2;
        s_red[2 * tig + 1][f1] = c3;
    }
    __syncthreads();

    // Phase B: Epilogue H128*up_svh -> L2-warm c_up + self-resetting partner handoff -> SiTU + H128*dn_suh -> dn_bfrag
    const int blk  = blockIdx.x;
    const int slot = blk / MB;
    const int bm   = blk - slot * MB;
    const int e    = slot >> 1;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const bool row_active = (row_map[e * kSlotRows + warp] >= 0);
    uint2 my_val = make_uint2(0u, 0u);
    if (row_active) {
        float4 v = *reinterpret_cast<const float4*>(&s_red[warp][lane * 4]);
        had128_warp(v.x, v.y, v.z, v.w, lane);
        const int m_base = bm * 128 + lane * 4;
        const uint16_t* sv = reinterpret_cast<const uint16_t*>(up_svh[slot]) + m_base;
        const uint32_t h01 = pack_f16x2(
            __float2half_rn(v.x * kRScale * fp16_bits_to_f32(sv[0])),
            __float2half_rn(v.y * kRScale * fp16_bits_to_f32(sv[1])));
        const uint32_t h23 = pack_f16x2(
            __float2half_rn(v.z * kRScale * fp16_bits_to_f32(sv[2])),
            __float2half_rn(v.w * kRScale * fp16_bits_to_f32(sv[3])));
        my_val = make_uint2(h01, h23);
        uint2* dst = reinterpret_cast<uint2*>(
            c_up + (static_cast<size_t>(slot) * kSlotRows + warp) * kInter + m_base);
        st_global_cg_u2(dst, my_val);
    }

    __syncthreads();
    __shared__ int s_is_second;
    if (threadIdx.x == 0) {
        const int idx = e * MB + bm;
        const int prev = atomic_add_acq_rel_gpu_s32(act_done + idx, 1);
        if (prev == 1) {
            st_global_cg_s32(act_done + idx, 0);
        }
        s_is_second = prev;
    }
    __syncthreads();
    if (s_is_second == 0) return;

    if (row_active) {
        const int col = bm * 128 + lane * 4;
        const int partner_slot = slot ^ 1;
        const uint2 other_val = ld_global_cg_u2(reinterpret_cast<const uint2*>(
            c_up + (static_cast<size_t>(partner_slot) * kSlotRows + warp) * kInter + col));
        const uint2 gv = (slot & 1) ? other_val : my_val;
        const uint2 uv = (slot & 1) ? my_val    : other_val;
        const uint16_t* sd = reinterpret_cast<const uint16_t*>(dn_suh[e]) + col;

        const float2 g01 = __half22float2(*reinterpret_cast<const __half2*>(&gv.x));
        const float2 g23 = __half22float2(*reinterpret_cast<const __half2*>(&gv.y));
        const float2 u01 = __half22float2(*reinterpret_cast<const __half2*>(&uv.x));
        const float2 u23 = __half22float2(*reinterpret_cast<const __half2*>(&uv.y));

        float v0 = situ_f32<FAST_MATH>(g01.x, u01.x) * fp16_bits_to_f32(sd[0]);
        float v1 = situ_f32<FAST_MATH>(g01.y, u01.y) * fp16_bits_to_f32(sd[1]);
        float v2 = situ_f32<FAST_MATH>(g23.x, u23.x) * fp16_bits_to_f32(sd[2]);
        float v3 = situ_f32<FAST_MATH>(g23.y, u23.y) * fp16_bits_to_f32(sd[3]);

        had128_warp(v0, v1, v2, v3, lane);
        const uint32_t p0 = pack_f16x2(__float2half_rn(v0 * kRScale), __float2half_rn(v1 * kRScale));
        const uint32_t p1 = pack_f16x2(__float2half_rn(v2 * kRScale), __float2half_rn(v3 * kRScale));

        constexpr int Kt16_dn = kInter >> 4;  // 24
        const int kt_local = lane >> 2;
        const int w_off    = (lane & 2) ? 1 : 0;
        const int tig_dn   = (lane & 1) * 2;
        const int kt_dn    = bm * 8 + kt_local;
        uint32_t* dst_bf = dn_bfrag + (((static_cast<size_t>(e) * Kt16_dn + kt_dn) * 32) +
                                       warp * 4 + tig_dn) * 2 + w_off;
        dst_bf[0] = p0;
        dst_bf[2] = p1;
    }
}
#endif  // K31_EXL3_ENABLE_FUSED_UP_ACT

static inline float fp16_u16_to_f32_host(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// ============================================================================
// PREFILL KERNEL 1: L2-Chunked Batched Multi-Expert EXL3 Raw W_hat Unpacker
//   Unpacks B experts [M/16, K/16, 16*K] -> contiguous [B, M, K] FP16 OR FP8 E4M3!
//   - Grid: (K/128, M/64, B), Block: 128 (4 warps), warp-private smem (0 CTA barriers!)
//   - Streaming trellis loads use SM120 L2::evict_first; normal stores keep W_hat L2-warm
//     for immediate cuBLAS / torch._grouped_mm Tensor Core consumption!
//   - FP8 E4M3 mode: W_hat is post-Hadamard unit-Gaussian (std ~ 1.0, |w| <= 4.5), so direct
//     cvt.rn.satfinite.e4m3x2 needs ZERO scale search and halves L2/DRAM traffic!
// ============================================================================
template <int HALF_K, bool TO_FP8>
__global__ __launch_bounds__(128)
void k31_exl3_unpack_batch_lowk_kernel(
    const uintptr_t* __restrict__ tr_ptrs,  // [B] -> uint16_t trellis [M/16, K/16, 8*HALF_K]
    void* __restrict__ dst_v,               // [B, M, K] fp16 (TO_FP8=false) or uint8 e4m3 (TO_FP8=true)
    const int M, const int K
) {
    constexpr int NW = Exl3WinHalfK<HALF_K>::NW;
    // Warp-private smem: FP16 -> 4*16*68*4 = 17,408 B; FP8 -> 4*16*36*4 = 9,216 B (0 bank conflicts!)
    __shared__ __align__(16) uint32_t s_tile_f16[4][16][TO_FP8 ? 1 : 68];
    __shared__ __align__(16) uint16_t s_tile_fp8[4][16][TO_FP8 ? 68 : 1];

    const int b    = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    const int bk   = blockIdx.x;
    const int nt   = blockIdx.y * 4 + warp;
    if (nt >= (M >> 4)) return;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;
    const int Kt16 = K >> 4;

    const uint64_t pol = create_l2_evict_first_policy();
    Exl3WinHalfK<HALF_K> win;
    win.init(lane);

    const uint32_t* tr_row = reinterpret_cast<const uint32_t*>(tr_ptrs[b]) +
                             static_cast<size_t>(nt) * Kt16 * NW;
    const int r0 = gid;
    const int r1 = gid + 8;

    uint32_t pf[2][2];
    win.load_l2ef(tr_row + static_cast<size_t>(bk * 8 + 0) * NW, pf[0], pol);
    win.load_l2ef(tr_row + static_cast<size_t>(bk * 8 + 1) * NW, pf[1], pol);

#pragma unroll
    for (int subk = 0; subk < 8; ++subk) {
        const int cur = subk & 1;
        const uint32_t r[2] = {pf[cur][0], pf[cur][1]};
        if (subk + 2 < 8) {
            win.load_l2ef(tr_row + static_cast<size_t>(bk * 8 + subk + 2) * NW, pf[cur], pol);
        }
        uint32_t a0, a1, a2, a3;
        win.frag(r, a0, a1, a2, a3);
        const int w0 = subk * 8 + tig;
        if constexpr (TO_FP8) {
            s_tile_fp8[warp][r0][w0]     = f16x2_to_e4m3x2(a0);
            s_tile_fp8[warp][r1][w0]     = f16x2_to_e4m3x2(a1);
            s_tile_fp8[warp][r0][w0 + 4] = f16x2_to_e4m3x2(a2);
            s_tile_fp8[warp][r1][w0 + 4] = f16x2_to_e4m3x2(a3);
        } else {
            s_tile_f16[warp][r0][w0]     = a0;
            s_tile_f16[warp][r1][w0]     = a1;
            s_tile_f16[warp][r0][w0 + 4] = a2;
            s_tile_f16[warp][r1][w0 + 4] = a3;
        }
    }
    __syncwarp();

    const int r_off = lane >> 4;
    const int c_vec = lane & 15;
    if constexpr (TO_FP8) {
        // Each half-warp lane writes 8 FP8 bytes (uint2 = 64-bit coalesced 128B/half-warp!)
        uint8_t* dst_base = reinterpret_cast<uint8_t*>(dst_v) +
                            (static_cast<size_t>(b) * M + nt * 16 + r_off) * K + bk * 128 + c_vec * 8;
#pragma unroll
        for (int rb = 0; rb < 16; rb += 2) {
            const uint2 v = *reinterpret_cast<const uint2*>(&s_tile_fp8[warp][rb + r_off][c_vec * 4]);
            *reinterpret_cast<uint2*>(dst_base + static_cast<size_t>(rb) * K) = v;
        }
    } else {
        uint16_t* dst_base = reinterpret_cast<uint16_t*>(dst_v) +
                             (static_cast<size_t>(b) * M + nt * 16 + r_off) * K + bk * 128 + c_vec * 8;
#pragma unroll
        for (int rb = 0; rb < 16; rb += 2) {
            const uint4 v = *reinterpret_cast<const uint4*>(&s_tile_f16[warp][rb + r_off][c_vec * 4]);
            *reinterpret_cast<uint4*>(dst_base + static_cast<size_t>(rb) * K) = v;
        }
    }
}

// ============================================================================
// PREFILL KERNEL 2: Batched Token Gather + H128(x[tok] * suh[exp]) -> FP16 / BF16 / FP8
//   Processes N_rows routed pairs (each with tok_ids[r] and exp_ids[r]) in 1 launch!
//   For TO_FP8=true: uses fixed static scale (or per-row amax in a 2-pass / fused warp loop).
// ============================================================================
template <int OUT_KIND>  // 0=FP16, 1=BF16, 2=FP8_E4M3 (with per-row scale_out)
__global__ __launch_bounds__(128)
void k31_prefill_had128_gather_kernel(
    const __nv_bfloat16* __restrict__ xs,     // [T, K] bf16
    const int* __restrict__ tok_ids,          // [N_rows]
    const int* __restrict__ exp_ids,          // [N_rows] local index into suh_ptrs
    const uintptr_t* __restrict__ suh_ptrs,   // [E_local] -> fp16 [K]
    void* __restrict__ dst_v,                 // [N_rows, K] fp16 / bf16 / fp8_e4m3
    float* __restrict__ row_scale_out,        // [N_rows] fp32 (only if OUT_KIND == 2; inv_scale = 1/scale)
    const int N_rows, const int K
) {
    if constexpr (OUT_KIND == 2) {
        // 1 CTA (128 thr = 8 half-warps) per row -> exact per-row amax + H128 -> FP8 E4M3!
        __shared__ float s_amax[4];
        __shared__ float s_inv;
        const int r = blockIdx.x;
        if (r >= N_rows) return;
        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int hw = tid >> 4;
        const int hlane = lane & 15;
        const int nblk = K >> 7;
        const __nv_bfloat16* x_row = xs + static_cast<size_t>(tok_ids[r]) * K;
        const uint16_t* suh = reinterpret_cast<const uint16_t*>(suh_ptrs[exp_ids[r]]);

        float lmax = 0.0f;
        for (int blk = hw; blk < nblk; blk += 8) {
            const int col = blk * 128 + hlane * 8;
            const uint4 xv = *reinterpret_cast<const uint4*>(x_row + col);
            const uint4 sv = __ldg(reinterpret_cast<const uint4*>(suh + col));
            const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
            const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
            const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
            const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
            const float2 s0 = __half22float2(*reinterpret_cast<const __half2*>(&sv.x));
            const float2 s1 = __half22float2(*reinterpret_cast<const __half2*>(&sv.y));
            const float2 s2 = __half22float2(*reinterpret_cast<const __half2*>(&sv.z));
            const float2 s3 = __half22float2(*reinterpret_cast<const __half2*>(&sv.w));
            float v[8] = {
                x0.x * s0.x * kRScale, x0.y * s0.y * kRScale,
                x1.x * s1.x * kRScale, x1.y * s1.y * kRScale,
                x2.x * s2.x * kRScale, x2.y * s2.y * kRScale,
                x3.x * s3.x * kRScale, x3.y * s3.y * kRScale,
            };
            had128_halfwarp(v, lane);
#pragma unroll
            for (int j = 0; j < 8; ++j) lmax = fmaxf(lmax, fabsf(v[j]));
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));
        if (lane == 0) s_amax[warp] = lmax;
        __syncthreads();
        if (tid == 0) {
            float am = fmaxf(fmaxf(s_amax[0], s_amax[1]), fmaxf(s_amax[2], s_amax[3]));
            float sc = (am > 1e-12f) ? (am / 448.0f) : 1.0f;
            s_inv = 1.0f / sc;
            row_scale_out[r] = sc;
        }
        __syncthreads();
        const float inv = s_inv;
        uint8_t* dst_row = reinterpret_cast<uint8_t*>(dst_v) + static_cast<size_t>(r) * K;
        for (int blk = hw; blk < nblk; blk += 8) {
            const int col = blk * 128 + hlane * 8;
            const uint4 xv = *reinterpret_cast<const uint4*>(x_row + col);
            const uint4 sv = __ldg(reinterpret_cast<const uint4*>(suh + col));
            const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
            const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
            const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
            const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
            const float2 s0 = __half22float2(*reinterpret_cast<const __half2*>(&sv.x));
            const float2 s1 = __half22float2(*reinterpret_cast<const __half2*>(&sv.y));
            const float2 s2 = __half22float2(*reinterpret_cast<const __half2*>(&sv.z));
            const float2 s3 = __half22float2(*reinterpret_cast<const __half2*>(&sv.w));
            float v[8] = {
                x0.x * s0.x * kRScale, x0.y * s0.y * kRScale,
                x1.x * s1.x * kRScale, x1.y * s1.y * kRScale,
                x2.x * s2.x * kRScale, x2.y * s2.y * kRScale,
                x3.x * s3.x * kRScale, x3.y * s3.y * kRScale,
            };
            had128_halfwarp(v, lane);
            const uint16_t p0 = f32x2_to_e4m3x2(v[0] * inv, v[1] * inv);
            const uint16_t p1 = f32x2_to_e4m3x2(v[2] * inv, v[3] * inv);
            const uint16_t p2 = f32x2_to_e4m3x2(v[4] * inv, v[5] * inv);
            const uint16_t p3 = f32x2_to_e4m3x2(v[6] * inv, v[7] * inv);
            const uint2 packed = make_uint2(
                static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
            *reinterpret_cast<uint2*>(dst_row + col) = packed;
        }
    } else {
        // 1 half-warp per (row, 128-col block) -> 8 rows per CTA!
        const int blk = blockIdx.x;
        const int hw = threadIdx.x >> 4;
        const int lane = threadIdx.x & 31;
        const int hlane = lane & 15;
        const int r = blockIdx.y * 8 + hw;
        if (r >= N_rows) return;
        const int col = blk * 128 + hlane * 8;
        const __nv_bfloat16* x_row = xs + static_cast<size_t>(tok_ids[r]) * K;
        const uint16_t* suh = reinterpret_cast<const uint16_t*>(suh_ptrs[exp_ids[r]]);
        const uint4 xv = *reinterpret_cast<const uint4*>(x_row + col);
        const uint4 sv = __ldg(reinterpret_cast<const uint4*>(suh + col));
        const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
        const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
        const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
        const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
        const float2 s0 = __half22float2(*reinterpret_cast<const __half2*>(&sv.x));
        const float2 s1 = __half22float2(*reinterpret_cast<const __half2*>(&sv.y));
        const float2 s2 = __half22float2(*reinterpret_cast<const __half2*>(&sv.z));
        const float2 s3 = __half22float2(*reinterpret_cast<const __half2*>(&sv.w));
        float v[8] = {
            x0.x * s0.x * kRScale, x0.y * s0.y * kRScale,
            x1.x * s1.x * kRScale, x1.y * s1.y * kRScale,
            x2.x * s2.x * kRScale, x2.y * s2.y * kRScale,
            x3.x * s3.x * kRScale, x3.y * s3.y * kRScale,
        };
        had128_halfwarp(v, lane);
        uint4 ov;
        if constexpr (OUT_KIND == 0) {
            const __half2 o0 = __floats2half2_rn(v[0], v[1]);
            const __half2 o1 = __floats2half2_rn(v[2], v[3]);
            const __half2 o2 = __floats2half2_rn(v[4], v[5]);
            const __half2 o3 = __floats2half2_rn(v[6], v[7]);
            ov = make_uint4(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1),
                            *reinterpret_cast<const uint32_t*>(&o2), *reinterpret_cast<const uint32_t*>(&o3));
        } else {
            const __nv_bfloat162 o0 = __floats2bfloat162_rn(v[0], v[1]);
            const __nv_bfloat162 o1 = __floats2bfloat162_rn(v[2], v[3]);
            const __nv_bfloat162 o2 = __floats2bfloat162_rn(v[4], v[5]);
            const __nv_bfloat162 o3 = __floats2bfloat162_rn(v[6], v[7]);
            ov = make_uint4(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1),
                            *reinterpret_cast<const uint32_t*>(&o2), *reinterpret_cast<const uint32_t*>(&o3));
        }
        *reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(dst_v) + static_cast<size_t>(r) * K + col) = ov;
    }
}

// ============================================================================
// PREFILL KERNEL 3: Fused H128(y_g)*svh_g, H128(y_u)*svh_u, exact SiTU(4,25), H128(*dn_suh)
//   Inputs y_g, y_u [N_rows, 384] BF16 -> Output h_dn [N_rows, 384] FP16 / BF16 / FP8!
// ============================================================================
template <int OUT_KIND>  // 0=FP16, 1=BF16, 2=FP8_E4M3
__global__ __launch_bounds__(128)
void k31_prefill_situ_had128_kernel(
    const __nv_bfloat16* __restrict__ y_g,     // [N_rows, 384] bf16
    const __nv_bfloat16* __restrict__ y_u,     // [N_rows, 384] bf16
    const int* __restrict__ exp_ids,           // [N_rows]
    const uintptr_t* __restrict__ g_svh_ptrs,  // [E_local] -> fp16 [384]
    const uintptr_t* __restrict__ u_svh_ptrs,  // [E_local] -> fp16 [384]
    const uintptr_t* __restrict__ d_suh_ptrs,  // [E_local] -> fp16 [384]
    void* __restrict__ dst_v,                  // [N_rows, 384]
    float* __restrict__ row_scale_out,         // [N_rows] fp32 (only if OUT_KIND == 2)
    const int N_rows
) {
    constexpr int nblk = kInter >> 7;  // 3
    if constexpr (OUT_KIND == 2) {
        // 1 CTA (48 active threads = 3 half-warps, 1 per 128-block) per row -> zero second pass!
        __shared__ float s_val[3][128];
        __shared__ float s_amax[3];
        const int r = blockIdx.x;
        if (r >= N_rows) return;
        const int tid = threadIdx.x;
        const int hw = tid >> 4;  // 0..7; only 0..2 active for I=384
        const int lane = tid & 31;
        const int hlane = lane & 15;
        if (hw < nblk) {
            const int e = exp_ids[r];
            const int col = hw * 128 + hlane * 8;
            const uint4 gv = *reinterpret_cast<const uint4*>(y_g + static_cast<size_t>(r) * kInter + col);
            const uint4 uv = *reinterpret_cast<const uint4*>(y_u + static_cast<size_t>(r) * kInter + col);
            const uint4 sg = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(g_svh_ptrs[e]) + col));
            const uint4 su = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(u_svh_ptrs[e]) + col));
            const uint4 sd = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(d_suh_ptrs[e]) + col));
            const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.x));
            const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.y));
            const float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.z));
            const float2 g3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.w));
            const float2 u0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uv.x));
            const float2 u1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uv.y));
            const float2 u2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uv.z));
            const float2 u3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uv.w));
            float vg[8] = {g0.x, g0.y, g1.x, g1.y, g2.x, g2.y, g3.x, g3.y};
            float vu[8] = {u0.x, u0.y, u1.x, u1.y, u2.x, u2.y, u3.x, u3.y};
            had128_halfwarp(vg, lane);
            had128_halfwarp(vu, lane);
            const float2 sg0 = __half22float2(*reinterpret_cast<const __half2*>(&sg.x));
            const float2 sg1 = __half22float2(*reinterpret_cast<const __half2*>(&sg.y));
            const float2 sg2 = __half22float2(*reinterpret_cast<const __half2*>(&sg.z));
            const float2 sg3 = __half22float2(*reinterpret_cast<const __half2*>(&sg.w));
            const float2 su0 = __half22float2(*reinterpret_cast<const __half2*>(&su.x));
            const float2 su1 = __half22float2(*reinterpret_cast<const __half2*>(&su.y));
            const float2 su2 = __half22float2(*reinterpret_cast<const __half2*>(&su.z));
            const float2 su3 = __half22float2(*reinterpret_cast<const __half2*>(&su.w));
            const float2 sd0 = __half22float2(*reinterpret_cast<const __half2*>(&sd.x));
            const float2 sd1 = __half22float2(*reinterpret_cast<const __half2*>(&sd.y));
            const float2 sd2 = __half22float2(*reinterpret_cast<const __half2*>(&sd.z));
            const float2 sd3 = __half22float2(*reinterpret_cast<const __half2*>(&sd.w));
            const float sga[8] = {sg0.x, sg0.y, sg1.x, sg1.y, sg2.x, sg2.y, sg3.x, sg3.y};
            const float sua[8] = {su0.x, su0.y, su1.x, su1.y, su2.x, su2.y, su3.x, su3.y};
            const float sda[8] = {sd0.x, sd0.y, sd1.x, sd1.y, sd2.x, sd2.y, sd3.x, sd3.y};
            float vh[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                vh[j] = situ_f32<true>(vg[j] * kRScale * sga[j], vu[j] * kRScale * sua[j]) * sda[j] * kRScale;
            }
            had128_halfwarp(vh, lane);
            float lm = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                s_val[hw][hlane * 8 + j] = vh[j];
                lm = fmaxf(lm, fabsf(vh[j]));
            }
            const uint32_t hmask = (lane < 16) ? 0x0000FFFFu : 0xFFFF0000u;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) lm = fmaxf(lm, __shfl_xor_sync(hmask, lm, off));
            if (hlane == 0) s_amax[hw] = lm;
        }
        __syncthreads();
        if (hw < nblk) {
            const float am = fmaxf(s_amax[0], fmaxf(s_amax[1], s_amax[2]));
            const float sc = (am > 1e-12f) ? (am / 448.0f) : 1.0f;
            const float inv = 1.0f / sc;
            if (tid == 0) row_scale_out[r] = sc;
            const int col = hw * 128 + hlane * 8;
            const float* vp = &s_val[hw][hlane * 8];
            const uint16_t p0 = f32x2_to_e4m3x2(vp[0] * inv, vp[1] * inv);
            const uint16_t p1 = f32x2_to_e4m3x2(vp[2] * inv, vp[3] * inv);
            const uint16_t p2 = f32x2_to_e4m3x2(vp[4] * inv, vp[5] * inv);
            const uint16_t p3 = f32x2_to_e4m3x2(vp[6] * inv, vp[7] * inv);
            *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(dst_v) + static_cast<size_t>(r) * kInter + col) =
                make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                           static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
        }
    } else {
        const int blk = blockIdx.x;  // 0..2
        const int hw = threadIdx.x >> 4;
        const int lane = threadIdx.x & 31;
        const int hlane = lane & 15;
        const int r = blockIdx.y * 8 + hw;
        if (r >= N_rows) return;
        const int e = exp_ids[r];
        const int col = blk * 128 + hlane * 8;
        const uint4 gv = *reinterpret_cast<const uint4*>(y_g + static_cast<size_t>(r) * kInter + col);
        const uint4 uv = *reinterpret_cast<const uint4*>(y_u + static_cast<size_t>(r) * kInter + col);
        const uint4 sg = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(g_svh_ptrs[e]) + col));
        const uint4 su = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(u_svh_ptrs[e]) + col));
        const uint4 sd = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(d_suh_ptrs[e]) + col));
        const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.x));
        const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.y));
        const float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.z));
        const float2 g3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.w));
        const float2 u0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uv.x));
        const float2 u1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uv.y));
        const float2 u2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uv.z));
        const float2 u3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uv.w));
        float vg[8] = {g0.x, g0.y, g1.x, g1.y, g2.x, g2.y, g3.x, g3.y};
        float vu[8] = {u0.x, u0.y, u1.x, u1.y, u2.x, u2.y, u3.x, u3.y};
        had128_halfwarp(vg, lane);
        had128_halfwarp(vu, lane);
        const float2 sg0 = __half22float2(*reinterpret_cast<const __half2*>(&sg.x));
        const float2 sg1 = __half22float2(*reinterpret_cast<const __half2*>(&sg.y));
        const float2 sg2 = __half22float2(*reinterpret_cast<const __half2*>(&sg.z));
        const float2 sg3 = __half22float2(*reinterpret_cast<const __half2*>(&sg.w));
        const float2 su0 = __half22float2(*reinterpret_cast<const __half2*>(&su.x));
        const float2 su1 = __half22float2(*reinterpret_cast<const __half2*>(&su.y));
        const float2 su2 = __half22float2(*reinterpret_cast<const __half2*>(&su.z));
        const float2 su3 = __half22float2(*reinterpret_cast<const __half2*>(&su.w));
        const float2 sd0 = __half22float2(*reinterpret_cast<const __half2*>(&sd.x));
        const float2 sd1 = __half22float2(*reinterpret_cast<const __half2*>(&sd.y));
        const float2 sd2 = __half22float2(*reinterpret_cast<const __half2*>(&sd.z));
        const float2 sd3 = __half22float2(*reinterpret_cast<const __half2*>(&sd.w));
        const float sga[8] = {sg0.x, sg0.y, sg1.x, sg1.y, sg2.x, sg2.y, sg3.x, sg3.y};
        const float sua[8] = {su0.x, su0.y, su1.x, su1.y, su2.x, su2.y, su3.x, su3.y};
        const float sda[8] = {sd0.x, sd0.y, sd1.x, sd1.y, sd2.x, sd2.y, sd3.x, sd3.y};
        float vh[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            vh[j] = situ_f32<true>(vg[j] * kRScale * sga[j], vu[j] * kRScale * sua[j]) * sda[j] * kRScale;
        }
        had128_halfwarp(vh, lane);
        uint4 ov;
        if constexpr (OUT_KIND == 0) {
            const __half2 o0 = __floats2half2_rn(vh[0], vh[1]);
            const __half2 o1 = __floats2half2_rn(vh[2], vh[3]);
            const __half2 o2 = __floats2half2_rn(vh[4], vh[5]);
            const __half2 o3 = __floats2half2_rn(vh[6], vh[7]);
            ov = make_uint4(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1),
                            *reinterpret_cast<const uint32_t*>(&o2), *reinterpret_cast<const uint32_t*>(&o3));
        } else {
            const __nv_bfloat162 o0 = __floats2bfloat162_rn(vh[0], vh[1]);
            const __nv_bfloat162 o1 = __floats2bfloat162_rn(vh[2], vh[3]);
            const __nv_bfloat162 o2 = __floats2bfloat162_rn(vh[4], vh[5]);
            const __nv_bfloat162 o3 = __floats2bfloat162_rn(vh[6], vh[7]);
            ov = make_uint4(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1),
                            *reinterpret_cast<const uint32_t*>(&o2), *reinterpret_cast<const uint32_t*>(&o3));
        }
        *reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(dst_v) + static_cast<size_t>(r) * kInter + col) = ov;
    }
}

// ============================================================================
// PREFILL KERNEL 4: Fused H128(y_dn) * d_svh * row_w -> Deterministic Token-Major Gather
// ============================================================================
__global__ __launch_bounds__(128)
void k31_prefill_out_had128_det_gather_kernel(
    const __nv_bfloat16* __restrict__ y_dn,    // [N_rows, 3584] bf16 (pre-H128)
    const int* __restrict__ exp_ids,           // [N_rows]
    const float* __restrict__ row_w,           // [N_rows]
    const uintptr_t* __restrict__ d_svh_ptrs,  // [E_local] -> fp16 [3584]
    const int* __restrict__ tok_cnt,           // [T]
    const int* __restrict__ tok_src,           // [T, 16] row index into y_dn
    __nv_bfloat16* __restrict__ out,           // [T, 3584] bf16
    const int T, const int add_to_out
) {
    __shared__ int s_idxs[8][kTopKMax];
    const int blk = blockIdx.x;  // 0..27 (H/128)
    const int hw = threadIdx.x >> 4;
    const int lane = threadIdx.x & 31;
    const int hlane = lane & 15;
    const uint32_t hmask = (lane < 16) ? 0x0000FFFFu : 0xFFFF0000u;
    const int tok = blockIdx.y * 8 + hw;
    if (tok >= T) return;

    const int col = blk * 128 + hlane * 8;
    const int cnt = tok_cnt[tok];
    uint4* dst = reinterpret_cast<uint4*>(out + static_cast<size_t>(tok) * kHidden + col);
    if (cnt == 0) {
        if (!add_to_out) *dst = make_uint4(0u, 0u, 0u, 0u);
        return;
    }

    const int n_use = cnt < kTopKMax ? cnt : kTopKMax;
    int* idxs = s_idxs[hw];
    if (hlane == 0) {
        for (int i = 0; i < n_use; ++i) idxs[i] = tok_src[tok * kTopKMax + i];
        for (int i = 1; i < n_use; ++i) {
            const int key = idxs[i];
            int j = i - 1;
            while (j >= 0 && idxs[j] > key) { idxs[j + 1] = idxs[j]; --j; }
            idxs[j + 1] = key;
        }
    }
    __syncwarp(hmask);

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (add_to_out) {
        const uint4 cur = *dst;
        const float2 c0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cur.x));
        const float2 c1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cur.y));
        const float2 c2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cur.z));
        const float2 c3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cur.w));
        acc[0] = c0.x; acc[1] = c0.y; acc[2] = c1.x; acc[3] = c1.y;
        acc[4] = c2.x; acc[5] = c2.y; acc[6] = c3.x; acc[7] = c3.y;
    }

    for (int i = 0; i < n_use; ++i) {
        const int r = idxs[i];
        const uint4 yv = *reinterpret_cast<const uint4*>(y_dn + static_cast<size_t>(r) * kHidden + col);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yv.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yv.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yv.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yv.w));
        float v[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};
        had128_halfwarp(v, lane);
        const uint4 sv = __ldg(reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint16_t*>(d_svh_ptrs[exp_ids[r]]) + col));
        const float2 s0 = __half22float2(*reinterpret_cast<const __half2*>(&sv.x));
        const float2 s1 = __half22float2(*reinterpret_cast<const __half2*>(&sv.y));
        const float2 s2 = __half22float2(*reinterpret_cast<const __half2*>(&sv.z));
        const float2 s3 = __half22float2(*reinterpret_cast<const __half2*>(&sv.w));
        const float rw = kRScale * row_w[r];
        acc[0] += v[0] * rw * s0.x; acc[1] += v[1] * rw * s0.y;
        acc[2] += v[2] * rw * s1.x; acc[3] += v[3] * rw * s1.y;
        acc[4] += v[4] * rw * s2.x; acc[5] += v[5] * rw * s2.y;
        acc[6] += v[6] * rw * s3.x; acc[7] += v[7] * rw * s3.y;
    }

    const __nv_bfloat162 o0 = __floats2bfloat162_rn(acc[0], acc[1]);
    const __nv_bfloat162 o1 = __floats2bfloat162_rn(acc[2], acc[3]);
    const __nv_bfloat162 o2 = __floats2bfloat162_rn(acc[4], acc[5]);
    const __nv_bfloat162 o3 = __floats2bfloat162_rn(acc[6], acc[7]);
    *dst = make_uint4(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1),
                      *reinterpret_cast<const uint32_t*>(&o2), *reinterpret_cast<const uint32_t*>(&o3));
}

}  // namespace k31_exl3_moe

// ============================================================================
// Pure C ABI (ctypes-compatible, zero PyTorch C++ headers, CUDA-Graph safe)
// ============================================================================

extern "C" int k31_exl3_wide_layer_mixed4_c(
    int dev, uintptr_t stream_u64,
    uintptr_t x_ptr, uintptr_t out_ptr,
    uintptr_t ids_ptr, uintptr_t wts_ptr,
    uintptr_t ptab_ptr, uintptr_t ehk_ptr,      // ehk in {0, 4(K=2), 5(K=2.5), 6(K=3), 8(K=4)}
    uintptr_t rmap_ptr, uintptr_t rw_ptr,
    uintptr_t stab_ptr, uintptr_t nlive_ptr,    // nlive[5]
    uintptr_t tok_cnt_ptr, uintptr_t tok_src_ptr,
    uintptr_t up_bfrag_ptr, uintptr_t c_up_ptr,
    uintptr_t dn_bfrag_ptr, uintptr_t c_down_ptr,
    int T, int topk, int E,
    int n_cap_2, int n_cap_25, int n_cap_3, int n_cap_4,
    int anchor_2, int anchor_25, int anchor_3, int anchor_4,
    int ids32, int wts16, int fast_math, int add_to_out
) {
    using namespace k31_exl3_moe;
    if (cudaSetDevice(dev) != cudaSuccess) return -1;
    if (T <= 0) return 0;
    const int n_tot = n_cap_2 + n_cap_25 + n_cap_3 + n_cap_4;
    if (n_tot <= 0 || E <= 0 || E > 1024 || topk <= 0 || topk > kTopKMax) return -2;

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_u64);
    const size_t nc = static_cast<size_t>(n_tot);

    int* rmap           = reinterpret_cast<int*>(rmap_ptr);
    float* rw           = reinterpret_cast<float*>(rw_ptr);
    int64_t* stab       = reinterpret_cast<int64_t*>(stab_ptr);
    int* nlive          = reinterpret_cast<int*>(nlive_ptr);
    int* tok_cnt        = reinterpret_cast<int*>(tok_cnt_ptr);
    int* tok_src        = reinterpret_cast<int*>(tok_src_ptr);
    uint32_t* up_bfrag  = reinterpret_cast<uint32_t*>(up_bfrag_ptr);
    half* c_up          = reinterpret_cast<half*>(c_up_ptr);
    uint32_t* dn_bfrag  = reinterpret_cast<uint32_t*>(dn_bfrag_ptr);
    __nv_bfloat16* c_dn = reinterpret_cast<__nv_bfloat16*>(c_down_ptr);

    const uintptr_t* up_tr  = reinterpret_cast<const uintptr_t*>(stab);
    const uintptr_t* up_suh = reinterpret_cast<const uintptr_t*>(stab + 2 * nc);
    const uintptr_t* up_svh = reinterpret_cast<const uintptr_t*>(stab + 4 * nc);
    const uintptr_t* dn_tr  = reinterpret_cast<const uintptr_t*>(stab + 6 * nc);
    const uintptr_t* dn_suh = reinterpret_cast<const uintptr_t*>(stab + 7 * nc);
    const uintptr_t* dn_svh = reinterpret_cast<const uintptr_t*>(stab + 8 * nc);

    // Launch 0: 4-way partitioned slot builder + inverse gather map
    {
        const int W = (T + 31) >> 5;
        const size_t smem = (static_cast<size_t>(E) * W + 5 * static_cast<size_t>(E) + 4) * sizeof(uint32_t)
                          + ((static_cast<size_t>(E) + 3) & ~size_t(3));
        k31_wide_build_slots_mixed4_kernel<<<1, 256, smem, stream>>>(
            reinterpret_cast<const void*>(ids_ptr), reinterpret_cast<const void*>(wts_ptr),
            reinterpret_cast<const int64_t*>(ptab_ptr), reinterpret_cast<const uint8_t*>(ehk_ptr),
            rmap, rw, stab, nlive, tok_cnt, tok_src,
            T, topk, E, n_cap_2, n_cap_25, n_cap_3, n_cap_4,
            anchor_2, anchor_25, anchor_3, anchor_4, ids32, wts16);
    }

    // Launch 1: H128(x * suh) -> direct MMA B-fragments
    {
        const int64_t tasks = static_cast<int64_t>(2 * n_tot) * kSlotRows * (kHidden >> 7);
        const int grid = static_cast<int>(std::min<int64_t>((tasks + 3) / 4, 2368));
        k31_wide_stage_in_bfrag_kernel<<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_ptr), rmap, up_suh, up_bfrag, 2 * n_tot);
    }

    // Launch 2: Guarded Up/Gate EXL3 MUL1 GEMM + fused H128*svh epilogue
    constexpr int kUpBlocksPerSlot = 2 * (kInter >> 7);  // 6 CTAs/slot
    constexpr size_t kUpBfragSlotStride = static_cast<size_t>(kHidden >> 4) * 32 * 2;
    const int off1 = n_cap_2;
    const int off2 = off1 + n_cap_25;
    const int off3 = off2 + n_cap_3;

    if (n_cap_2 > 0) {
        k31_exl3_moe_up_kernel<4><<<n_cap_2 * kUpBlocksPerSlot, 256, 0, stream>>>(
            up_tr, up_svh, up_bfrag, rmap, c_up);
    }
    if (n_cap_25 > 0) {
        k31_exl3_moe_up_kernel<5><<<n_cap_25 * kUpBlocksPerSlot, 256, 0, stream>>>(
            up_tr + 2 * static_cast<size_t>(off1),
            up_svh + 2 * static_cast<size_t>(off1),
            up_bfrag + 2 * static_cast<size_t>(off1) * kUpBfragSlotStride,
            rmap + static_cast<size_t>(off1) * kSlotRows,
            c_up + 2 * static_cast<size_t>(off1) * kSlotRows * kInter);
    }
    if (n_cap_3 > 0) {
        k31_exl3_moe_up_kernel<6><<<n_cap_3 * kUpBlocksPerSlot, 256, 0, stream>>>(
            up_tr + 2 * static_cast<size_t>(off2),
            up_svh + 2 * static_cast<size_t>(off2),
            up_bfrag + 2 * static_cast<size_t>(off2) * kUpBfragSlotStride,
            rmap + static_cast<size_t>(off2) * kSlotRows,
            c_up + 2 * static_cast<size_t>(off2) * kSlotRows * kInter);
    }
    if (n_cap_4 > 0) {
        k31_exl3_moe_up_kernel<8><<<n_cap_4 * kUpBlocksPerSlot, 256, 0, stream>>>(
            up_tr + 2 * static_cast<size_t>(off3),
            up_svh + 2 * static_cast<size_t>(off3),
            up_bfrag + 2 * static_cast<size_t>(off3) * kUpBfragSlotStride,
            rmap + static_cast<size_t>(off3) * kSlotRows,
            c_up + 2 * static_cast<size_t>(off3) * kSlotRows * kInter);
    }

    // Launch 3: Fused SiTU(4.0, 25.0) + H128(· * dn_suh) -> Down B-fragments
    {
        const int64_t tasks = static_cast<int64_t>(n_tot) * kSlotRows * (kInter >> 7);
        const int grid = static_cast<int>(std::min<int64_t>((tasks + 3) / 4, 2368));
        if (fast_math) {
            k31_wide_act_situ_bfrag_kernel<true><<<grid, 128, 0, stream>>>(c_up, rmap, dn_suh, dn_bfrag, n_tot);
        } else {
            k31_wide_act_situ_bfrag_kernel<false><<<grid, 128, 0, stream>>>(c_up, rmap, dn_suh, dn_bfrag, n_tot);
        }
    }

    // Launch 4: Guarded Down EXL3 MUL1 GEMM + fused H128*svh*row_w epilogue
    constexpr int kDnBlocksPerSlot = (kHidden >> 7);  // 28 CTAs/slot
    constexpr size_t kDnBfragSlotStride = static_cast<size_t>(kInter >> 4) * 32 * 2;

    if (n_cap_2 > 0) {
        k31_exl3_moe_down_kernel<4><<<n_cap_2 * kDnBlocksPerSlot, 256, 0, stream>>>(
            dn_tr, dn_svh, dn_bfrag, rmap, rw, c_dn);
    }
    if (n_cap_25 > 0) {
        k31_exl3_moe_down_kernel<5><<<n_cap_25 * kDnBlocksPerSlot, 256, 0, stream>>>(
            dn_tr + static_cast<size_t>(off1),
            dn_svh + static_cast<size_t>(off1),
            dn_bfrag + static_cast<size_t>(off1) * kDnBfragSlotStride,
            rmap + static_cast<size_t>(off1) * kSlotRows,
            rw + static_cast<size_t>(off1) * kSlotRows,
            c_dn + static_cast<size_t>(off1) * kSlotRows * kHidden);
    }
    if (n_cap_3 > 0) {
        k31_exl3_moe_down_kernel<6><<<n_cap_3 * kDnBlocksPerSlot, 256, 0, stream>>>(
            dn_tr + static_cast<size_t>(off2),
            dn_svh + static_cast<size_t>(off2),
            dn_bfrag + static_cast<size_t>(off2) * kDnBfragSlotStride,
            rmap + static_cast<size_t>(off2) * kSlotRows,
            rw + static_cast<size_t>(off2) * kSlotRows,
            c_dn + static_cast<size_t>(off2) * kSlotRows * kHidden);
    }
    if (n_cap_4 > 0) {
        k31_exl3_moe_down_kernel<8><<<n_cap_4 * kDnBlocksPerSlot, 256, 0, stream>>>(
            dn_tr + static_cast<size_t>(off3),
            dn_svh + static_cast<size_t>(off3),
            dn_bfrag + static_cast<size_t>(off3) * kDnBfragSlotStride,
            rmap + static_cast<size_t>(off3) * kSlotRows,
            rw + static_cast<size_t>(off3) * kSlotRows,
            c_dn + static_cast<size_t>(off3) * kSlotRows * kHidden);
    }

    // Launch 5: Bitwise-deterministic token-major gather (ZERO atomics!)
    {
        const int total_v8 = T * (kHidden >> 3);
        const int grid = (total_v8 + 255) >> 8;
        k31_wide_out_det_gather_kernel<<<grid, 256, 0, stream>>>(
            c_dn, tok_cnt, tok_src, reinterpret_cast<__nv_bfloat16*>(out_ptr), T, add_to_out);
    }

    return (cudaPeekAtLastError() == cudaSuccess) ? 0 : -6;
}

extern "C" int k31_exl3_wide_layer_k3k4_c(
    int dev, uintptr_t stream_u64,
    uintptr_t x_ptr, uintptr_t out_ptr,
    uintptr_t ids_ptr, uintptr_t wts_ptr,
    uintptr_t ptab_ptr, uintptr_t ehk_ptr,      // ehk in {0, 6(K=3), 8(K=4)}
    uintptr_t rmap_ptr, uintptr_t rw_ptr,
    uintptr_t stab_ptr, uintptr_t slot_hk_ptr,  // slot_hk[n_cap] uint8
    uintptr_t nlive_ptr,                        // nlive[2]
    uintptr_t tok_cnt_ptr, uintptr_t tok_src_ptr,
    uintptr_t up_bfrag_ptr, uintptr_t c_up_ptr,
    uintptr_t dn_bfrag_ptr, uintptr_t c_down_ptr,
    int T, int topk, int E, int n_cap,
    int ids32, int wts16, int fast_math, int add_to_out
) {
    using namespace k31_exl3_moe;
    if (cudaSetDevice(dev) != cudaSuccess) return -1;
    if (T <= 0) return 0;
    if (n_cap <= 0 || E <= 0 || E > 1024 || topk <= 0 || topk > kTopKMax) return -2;

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_u64);
    const size_t nc = static_cast<size_t>(n_cap);
    const int T_rows = (T < kSlotRows) ? T : kSlotRows;

    int* rmap           = reinterpret_cast<int*>(rmap_ptr);
    float* rw           = reinterpret_cast<float*>(rw_ptr);
    int64_t* stab       = reinterpret_cast<int64_t*>(stab_ptr);
    uint8_t* slot_hk    = reinterpret_cast<uint8_t*>(slot_hk_ptr);
    int* nlive          = reinterpret_cast<int*>(nlive_ptr);
    int* tok_cnt        = reinterpret_cast<int*>(tok_cnt_ptr);
    int* tok_src        = reinterpret_cast<int*>(tok_src_ptr);
    uint32_t* up_bfrag  = reinterpret_cast<uint32_t*>(up_bfrag_ptr);
    half* c_up          = reinterpret_cast<half*>(c_up_ptr);
    uint32_t* dn_bfrag  = reinterpret_cast<uint32_t*>(dn_bfrag_ptr);
    __nv_bfloat16* c_dn = reinterpret_cast<__nv_bfloat16*>(c_down_ptr);

    const uintptr_t* up_tr  = reinterpret_cast<const uintptr_t*>(stab);
    const uintptr_t* up_suh = reinterpret_cast<const uintptr_t*>(stab + 2 * nc);
    const uintptr_t* up_svh = reinterpret_cast<const uintptr_t*>(stab + 4 * nc);
    const uintptr_t* dn_tr  = reinterpret_cast<const uintptr_t*>(stab + 6 * nc);
    const uintptr_t* dn_suh = reinterpret_cast<const uintptr_t*>(stab + 7 * nc);
    const uintptr_t* dn_svh = reinterpret_cast<const uintptr_t*>(stab + 8 * nc);

    // Launch 0: Compact 1-region slot builder for K=3 & K=4 (0 anchor fills!)
    {
        const int W = (T + 31) >> 5;
        const size_t smem = (static_cast<size_t>(E) * W + 2 * static_cast<size_t>(E) + 1) * sizeof(uint32_t)
                          + ((static_cast<size_t>(E) + 3) & ~size_t(3));
        k31_wide_build_slots_k3k4_kernel<<<1, 256, smem, stream>>>(
            reinterpret_cast<const void*>(ids_ptr), reinterpret_cast<const void*>(wts_ptr),
            reinterpret_cast<const int64_t*>(ptab_ptr), reinterpret_cast<const uint8_t*>(ehk_ptr),
            rmap, rw, stab, slot_hk, nlive, tok_cnt, tok_src,
            T, topk, E, n_cap, ids32, wts16);
    }

    // Launch 1: T_rows-bounded H128(x * suh) -> direct MMA B-fragments (early exits at n_live[0]!)
    {
        const int64_t tasks = static_cast<int64_t>(2 * n_cap) * T_rows * (kHidden >> 7);
        const int grid = static_cast<int>(std::min<int64_t>((tasks + 3) / 4, 2368));
        k31_wide_stage_in_bfrag_k3k4_kernel<<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_ptr), rmap, up_suh, nlive, up_bfrag, T_rows);
    }

    // Launch 2: Unified K=3 + K=4 Up/Gate EXL3 MUL1 GEMM (1 single GPU wave!)
    {
        constexpr int kUpBlocksPerSlot = 2 * (kInter >> 7);  // 6 CTAs/slot
        k31_exl3_moe_up_k3k4_kernel<<<n_cap * kUpBlocksPerSlot, 256, 0, stream>>>(
            up_tr, up_svh, up_bfrag, rmap, slot_hk, nlive, c_up);
    }

    // Launch 3: T_rows-bounded Fused SiTU(4.0, 25.0) + H128(. * dn_suh) -> Down B-fragments
    {
        const int64_t tasks = static_cast<int64_t>(n_cap) * T_rows * (kInter >> 7);
        const int grid = static_cast<int>(std::min<int64_t>((tasks + 3) / 4, 2368));
        if (fast_math) {
            k31_wide_act_situ_bfrag_k3k4_kernel<true><<<grid, 128, 0, stream>>>(
                c_up, rmap, dn_suh, nlive, dn_bfrag, T_rows);
        } else {
            k31_wide_act_situ_bfrag_k3k4_kernel<false><<<grid, 128, 0, stream>>>(
                c_up, rmap, dn_suh, nlive, dn_bfrag, T_rows);
        }
    }

    // Launch 4: Unified K=3 + K=4 Down EXL3 MUL1 GEMM (1 single GPU wave!)
    {
        constexpr int kDnBlocksPerSlot = (kHidden >> 7);  // 28 CTAs/slot
        k31_exl3_moe_down_k3k4_kernel<<<n_cap * kDnBlocksPerSlot, 256, 0, stream>>>(
            dn_tr, dn_svh, dn_bfrag, rmap, rw, slot_hk, nlive, c_dn);
    }

    // Launch 5: Bitwise-deterministic token-major gather (ZERO atomics!)
    {
        const int total_v8 = T * (kHidden >> 3);
        const int grid = (total_v8 + 255) >> 8;
        k31_wide_out_det_gather_kernel<<<grid, 256, 0, stream>>>(
            c_dn, tok_cnt, tok_src, reinterpret_cast<__nv_bfloat16*>(out_ptr), T, add_to_out);
    }

    return (cudaPeekAtLastError() == cudaSuccess) ? 0 : -6;
}

extern "C" int k31_exl3_fused_up_act_supported_c() {
#if K31_EXL3_ENABLE_FUSED_UP_ACT
    return 1;
#else
    return 0;
#endif
}

extern "C" int k31_exl3_wide_layer_k3k4_fused_c(
    int dev, uintptr_t stream_u64,
    uintptr_t x_ptr, uintptr_t out_ptr,
    uintptr_t ids_ptr, uintptr_t wts_ptr,
    uintptr_t ptab_ptr, uintptr_t ehk_ptr,      // ehk in {0, 6(K=3), 8(K=4)}
    uintptr_t rmap_ptr, uintptr_t rw_ptr,
    uintptr_t stab_ptr, uintptr_t slot_hk_ptr,  // slot_hk[n_cap] uint8
    uintptr_t nlive_ptr,                        // nlive[2]
    uintptr_t tok_cnt_ptr, uintptr_t tok_src_ptr,
    uintptr_t up_bfrag_ptr, uintptr_t c_up_ptr,
    uintptr_t dn_bfrag_ptr, uintptr_t c_down_ptr,
    uintptr_t act_done_ptr,                     // int[n_cap * 3], zero-init once
    int T, int topk, int E, int n_cap,
    int ids32, int wts16, int fast_math, int add_to_out,
    int fuse_up_act, int skip_out_gather
) {
    using namespace k31_exl3_moe;
    if (cudaSetDevice(dev) != cudaSuccess) return -1;
    if (T <= 0) return 0;
    if (T > kSlotRows || n_cap <= 0 || E <= 0 || E > 1024 || topk <= 0 || topk > kTopKMax || (T * topk) > 128) {
        return -2;
    }

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_u64);
    const size_t nc = static_cast<size_t>(n_cap);
    const int T_rows = (T < kSlotRows) ? T : kSlotRows;

    const __nv_bfloat16* xs = reinterpret_cast<const __nv_bfloat16*>(x_ptr);
    int* rmap               = reinterpret_cast<int*>(rmap_ptr);
    float* rw               = reinterpret_cast<float*>(rw_ptr);
    int64_t* stab           = reinterpret_cast<int64_t*>(stab_ptr);
    uint8_t* slot_hk        = reinterpret_cast<uint8_t*>(slot_hk_ptr);
    int* nlive              = reinterpret_cast<int*>(nlive_ptr);
    int* tok_cnt            = reinterpret_cast<int*>(tok_cnt_ptr);
    int* tok_src            = reinterpret_cast<int*>(tok_src_ptr);
    uint32_t* up_bfrag      = reinterpret_cast<uint32_t*>(up_bfrag_ptr);
    half* c_up              = reinterpret_cast<half*>(c_up_ptr);
    uint32_t* dn_bfrag      = reinterpret_cast<uint32_t*>(dn_bfrag_ptr);
    __nv_bfloat16* c_dn     = reinterpret_cast<__nv_bfloat16*>(c_down_ptr);
    int* act_done           = reinterpret_cast<int*>(act_done_ptr);

    const uintptr_t* up_tr  = reinterpret_cast<const uintptr_t*>(stab);
    const uintptr_t* up_svh = reinterpret_cast<const uintptr_t*>(stab + 4 * nc);
    const uintptr_t* dn_tr  = reinterpret_cast<const uintptr_t*>(stab + 6 * nc);
    const uintptr_t* dn_suh = reinterpret_cast<const uintptr_t*>(stab + 7 * nc);
    const uintptr_t* dn_svh = reinterpret_cast<const uintptr_t*>(stab + 8 * nc);

    // Launch 1 (Fusion 1): Replicated L2-broadcast bitonic sort + slot build + active-row stage_in
    if (T <= 2 && (T * topk) <= 32) {
        k31_wide_build_and_stage_in_k3k4_kernel<true, 1><<<2 * n_cap, 128, 0, stream>>>(
            xs, reinterpret_cast<const void*>(ids_ptr), reinterpret_cast<const void*>(wts_ptr),
            reinterpret_cast<const int64_t*>(ptab_ptr), reinterpret_cast<const uint8_t*>(ehk_ptr),
            rmap, rw, stab, slot_hk, nlive, tok_cnt, tok_src, up_bfrag,
            T, topk, E, n_cap, ids32, wts16);
    } else if (T <= 2) {
        k31_wide_build_and_stage_in_k3k4_kernel<false, 1><<<2 * n_cap, 128, 0, stream>>>(
            xs, reinterpret_cast<const void*>(ids_ptr), reinterpret_cast<const void*>(wts_ptr),
            reinterpret_cast<const int64_t*>(ptab_ptr), reinterpret_cast<const uint8_t*>(ehk_ptr),
            rmap, rw, stab, slot_hk, nlive, tok_cnt, tok_src, up_bfrag,
            T, topk, E, n_cap, ids32, wts16);
    } else {
        k31_wide_build_and_stage_in_k3k4_kernel<false, 2><<<4 * n_cap, 128, 0, stream>>>(
            xs, reinterpret_cast<const void*>(ids_ptr), reinterpret_cast<const void*>(wts_ptr),
            reinterpret_cast<const int64_t*>(ptab_ptr), reinterpret_cast<const uint8_t*>(ehk_ptr),
            rmap, rw, stab, slot_hk, nlive, tok_cnt, tok_src, up_bfrag,
            T, topk, E, n_cap, ids32, wts16);
    }

    // Launch 2 (Fusion 2): Fused Up/Gate + SiTU + dn_bfrag (or automatic 6->4 safe fallback!)
    constexpr int kUpBlocksPerSlot = 2 * (kInter >> 7);  // 6 CTAs/slot
    bool ran_fused_up_act = false;
#if K31_EXL3_ENABLE_FUSED_UP_ACT
    if (fuse_up_act && act_done != nullptr) {
        if (fast_math) {
            k31_exl3_moe_up_act_k3k4_kernel<true><<<n_cap * kUpBlocksPerSlot, 256, 0, stream>>>(
                up_tr, up_svh, up_bfrag, rmap, slot_hk, nlive, c_up, dn_suh, dn_bfrag, act_done);
        } else {
            k31_exl3_moe_up_act_k3k4_kernel<false><<<n_cap * kUpBlocksPerSlot, 256, 0, stream>>>(
                up_tr, up_svh, up_bfrag, rmap, slot_hk, nlive, c_up, dn_suh, dn_bfrag, act_done);
        }
        ran_fused_up_act = true;
    }
#endif
    if (!ran_fused_up_act) {
        k31_exl3_moe_up_k3k4_kernel<<<n_cap * kUpBlocksPerSlot, 256, 0, stream>>>(
            up_tr, up_svh, up_bfrag, rmap, slot_hk, nlive, c_up);
        const int64_t tasks = static_cast<int64_t>(n_cap) * T_rows * (kInter >> 7);
        const int grid = static_cast<int>(std::min<int64_t>((tasks + 3) / 4, 2368));
        if (fast_math) {
            k31_wide_act_situ_bfrag_k3k4_kernel<true><<<grid, 128, 0, stream>>>(
                c_up, rmap, dn_suh, nlive, dn_bfrag, T_rows);
        } else {
            k31_wide_act_situ_bfrag_k3k4_kernel<false><<<grid, 128, 0, stream>>>(
                c_up, rmap, dn_suh, nlive, dn_bfrag, T_rows);
        }
    }

    // Launch 3 (or 4): Unified K=3 + K=4 Down EXL3 MUL1 GEMM (1 single GPU wave!)
    {
        constexpr int kDnBlocksPerSlot = (kHidden >> 7);  // 28 CTAs/slot
        k31_exl3_moe_down_k3k4_kernel<<<n_cap * kDnBlocksPerSlot, 256, 0, stream>>>(
            dn_tr, dn_svh, dn_bfrag, rmap, rw, slot_hk, nlive, c_dn);
    }

    // Optional Launch 4 (or 5): skipped when Fusion 3 folds out_det_gather into wait_inject_split_reduce_add_exl3!
    if (!skip_out_gather) {
        const int total_v8 = T * (kHidden >> 3);
        const int grid = (total_v8 + 255) >> 8;
        k31_wide_out_det_gather_kernel<<<grid, 256, 0, stream>>>(
            c_dn, tok_cnt, tok_src, reinterpret_cast<__nv_bfloat16*>(out_ptr), T, add_to_out);
    }

    return (cudaPeekAtLastError() == cudaSuccess) ? 0 : -6;
}

// Pure C++ CPU host reference mirroring k31_wide_build_and_stage_in_k3k4_kernel's exact
// bitonic sort network, (e, t) dedup, compact slot table, and pre-sorted ascending tok_src!
extern "C" int k31_wide_build_slots_host_ref_c(
    uintptr_t ids_ptr, uintptr_t wts_ptr,
    uintptr_t ptab_ptr, uintptr_t ehk_ptr,
    uintptr_t rmap_ptr, uintptr_t rw_ptr,
    uintptr_t stab_ptr, uintptr_t slot_hk_ptr,
    uintptr_t nlive_ptr,
    uintptr_t tok_cnt_ptr, uintptr_t tok_src_ptr,
    int T, int topk, int E, int n_cap,
    int ids32, int wts16
) {
    using namespace k31_exl3_moe;
    if (T <= 0 || T > kSlotRows || n_cap <= 0 || E <= 0 || E > 1024 || topk <= 0 || topk > kTopKMax || (T * topk) > 128) {
        return -2;
    }
    const void* ids_v         = reinterpret_cast<const void*>(ids_ptr);
    const void* wts_v         = reinterpret_cast<const void*>(wts_ptr);
    const int64_t* ptab       = reinterpret_cast<const int64_t*>(ptab_ptr);
    const uint8_t* expert_hk  = reinterpret_cast<const uint8_t*>(ehk_ptr);
    int* row_map              = reinterpret_cast<int*>(rmap_ptr);
    float* row_w              = reinterpret_cast<float*>(rw_ptr);
    int64_t* stab             = reinterpret_cast<int64_t*>(stab_ptr);
    uint8_t* slot_hk          = reinterpret_cast<uint8_t*>(slot_hk_ptr);
    int* n_live_out           = reinterpret_cast<int*>(nlive_ptr);
    int* tok_cnt              = reinterpret_cast<int*>(tok_cnt_ptr);
    int* tok_src              = reinterpret_cast<int*>(tok_src_ptr);

    const int N = T * topk;
    const int M = (T <= 2 && N <= 32) ? 32 : 128;
    uint32_t keys[128];
    float vals[128];

    for (int i = 0; i < M; ++i) {
        keys[i] = 0xFFFFFFFFu;
        vals[i] = 0.0f;
        if (i < N) {
            const int ex = ids32 ? reinterpret_cast<const int*>(ids_v)[i]
                                 : static_cast<int>(reinterpret_cast<const int64_t*>(ids_v)[i]);
            if (ex >= 0 && ex < E) {
                const uint8_t hk = expert_hk[ex];
                if (hk == 6u || hk == 8u) {
                    const float w = wts16 ? fp16_u16_to_f32_host(reinterpret_cast<const uint16_t*>(wts_v)[i])
                                          : reinterpret_cast<const float*>(wts_v)[i];
                    if (w != 0.0f) {
                        const int t = i / topk;
                        const int j = i - t * topk;
                        keys[i] = (static_cast<uint32_t>(ex) << 8) |
                                  (static_cast<uint32_t>(t) << 4) |
                                  static_cast<uint32_t>(j);
                        vals[i] = w;
                    }
                }
            }
        }
    }

    // Exact bitonic sort network matching the GPU kernel
    for (int sz = 2; sz <= M; sz <<= 1) {
        for (int st = sz >> 1; st > 0; st >>= 1) {
            for (int i = 0; i < M; ++i) {
                const int j = i ^ st;
                if (j > i) {
                    const bool dir = ((i & sz) == 0);
                    if (dir ? (keys[i] > keys[j]) : (keys[i] < keys[j])) {
                        std::swap(keys[i], keys[j]);
                        std::swap(vals[i], vals[j]);
                    }
                }
            }
        }
    }

    for (int t = 0; t < T; ++t) tok_cnt[t] = 0;

    int s = -1;
    int prev_e = -1;
    int rr = 0;
    const size_t nc = static_cast<size_t>(n_cap);
    const size_t Es = static_cast<size_t>(E);

    auto finish_slot = [&](int slot_idx, int run_len) {
        if (slot_idx < 0 || slot_idx >= n_cap) return;
        for (int r = run_len; r < kSlotRows; ++r) {
            row_map[slot_idx * kSlotRows + r] = -1;
            row_w[slot_idx * kSlotRows + r]   = 0.0f;
        }
    };

    int i = 0;
    while (i < M && keys[i] != 0xFFFFFFFFu) {
        const uint32_t k0 = keys[i];
        const uint32_t et0 = k0 >> 4;
        const int ex = static_cast<int>(k0 >> 8);
        const int tk = static_cast<int>((k0 >> 4) & 0xFu);
        float wsum = vals[i];
        ++i;
        while (i < M && keys[i] != 0xFFFFFFFFu && (keys[i] >> 4) == et0) {
            wsum += vals[i];
            ++i;
        }
        if (ex != prev_e) {
            finish_slot(s, rr);
            ++s;
            prev_e = ex;
            rr = 0;
            if (s < n_cap) {
                slot_hk[s] = expert_hk[ex];
                const size_t ss = static_cast<size_t>(s);
                for (int r = 0; r < 9; ++r) {
                    const int64_t ptr_val = ptab[static_cast<size_t>(r) * Es + static_cast<size_t>(ex)];
                    const size_t stab_idx = (r < 6)
                        ? (static_cast<size_t>(r >> 1) * (2 * nc) + 2 * ss + static_cast<size_t>(r & 1))
                        : (static_cast<size_t>(r) * nc + ss);
                    stab[stab_idx] = ptr_val;
                }
            }
        }
        if (s < n_cap) {
            const int slot_row = (s << 3) + rr;
            row_map[slot_row] = tk;
            row_w[slot_row]   = wsum;
            const int pos = tok_cnt[tk]++;
            if (pos < kTopKMax) {
                tok_src[tk * kTopKMax + pos] = slot_row;
            }
        }
        ++rr;
    }
    finish_slot(s, rr);

    const int n_uniq = s + 1;
    const int n_live = (n_uniq < n_cap) ? n_uniq : n_cap;
    n_live_out[0] = n_live;
    n_live_out[1] = (n_uniq > n_cap) ? 1 : 0;
    return 0;
}

extern "C" int k31_exl3_unpack_batch_c(
    int dev, uintptr_t stream_u64,
    uintptr_t tr_ptrs_u64, uintptr_t dst_u64,
    int B, int M, int K, int half_k, int to_fp8
) {
    using namespace k31_exl3_moe;
    if (cudaSetDevice(dev) != cudaSuccess) return -1;
    if (B <= 0) return 0;
    if ((M & 127) != 0 || (K & 127) != 0) return -2;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_u64);
    dim3 grid(K >> 7, M >> 6, B);
    const uintptr_t* tp = reinterpret_cast<const uintptr_t*>(tr_ptrs_u64);
    void* dp = reinterpret_cast<void*>(dst_u64);
    if (to_fp8) {
        if (half_k == 4)      k31_exl3_unpack_batch_lowk_kernel<4, true><<<grid, 128, 0, stream>>>(tp, dp, M, K);
        else if (half_k == 5) k31_exl3_unpack_batch_lowk_kernel<5, true><<<grid, 128, 0, stream>>>(tp, dp, M, K);
        else if (half_k == 6) k31_exl3_unpack_batch_lowk_kernel<6, true><<<grid, 128, 0, stream>>>(tp, dp, M, K);
        else if (half_k == 8) k31_exl3_unpack_batch_lowk_kernel<8, true><<<grid, 128, 0, stream>>>(tp, dp, M, K);
        else return -3;
    } else {
        if (half_k == 4)      k31_exl3_unpack_batch_lowk_kernel<4, false><<<grid, 128, 0, stream>>>(tp, dp, M, K);
        else if (half_k == 5) k31_exl3_unpack_batch_lowk_kernel<5, false><<<grid, 128, 0, stream>>>(tp, dp, M, K);
        else if (half_k == 6) k31_exl3_unpack_batch_lowk_kernel<6, false><<<grid, 128, 0, stream>>>(tp, dp, M, K);
        else if (half_k == 8) k31_exl3_unpack_batch_lowk_kernel<8, false><<<grid, 128, 0, stream>>>(tp, dp, M, K);
        else return -3;
    }
    return (cudaPeekAtLastError() == cudaSuccess) ? 0 : -4;
}

extern "C" int k31_exl3_prefill_had128_gather_c(
    int dev, uintptr_t stream_u64,
    uintptr_t xs_ptr, uintptr_t tok_ids_ptr, uintptr_t exp_ids_ptr, uintptr_t suh_ptrs_u64,
    uintptr_t dst_ptr, uintptr_t row_scale_ptr,
    int N_rows, int K, int out_kind
) {
    using namespace k31_exl3_moe;
    if (cudaSetDevice(dev) != cudaSuccess) return -1;
    if (N_rows <= 0) return 0;
    if ((K & 127) != 0) return -2;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_u64);
    const auto* xs = reinterpret_cast<const __nv_bfloat16*>(xs_ptr);
    const int* ti  = reinterpret_cast<const int*>(tok_ids_ptr);
    const int* ei  = reinterpret_cast<const int*>(exp_ids_ptr);
    const auto* sp = reinterpret_cast<const uintptr_t*>(suh_ptrs_u64);
    void* dst      = reinterpret_cast<void*>(dst_ptr);
    float* rsc     = reinterpret_cast<float*>(row_scale_ptr);
    if (out_kind == 2) {
        k31_prefill_had128_gather_kernel<2><<<N_rows, 128, 0, stream>>>(xs, ti, ei, sp, dst, rsc, N_rows, K);
    } else if (out_kind == 1) {
        dim3 grid(K >> 7, (N_rows + 7) >> 3);
        k31_prefill_had128_gather_kernel<1><<<grid, 128, 0, stream>>>(xs, ti, ei, sp, dst, nullptr, N_rows, K);
    } else {
        dim3 grid(K >> 7, (N_rows + 7) >> 3);
        k31_prefill_had128_gather_kernel<0><<<grid, 128, 0, stream>>>(xs, ti, ei, sp, dst, nullptr, N_rows, K);
    }
    return (cudaPeekAtLastError() == cudaSuccess) ? 0 : -4;
}

extern "C" int k31_exl3_prefill_situ_had128_c(
    int dev, uintptr_t stream_u64,
    uintptr_t yg_ptr, uintptr_t yu_ptr, uintptr_t exp_ids_ptr,
    uintptr_t g_svh_ptr, uintptr_t u_svh_ptr, uintptr_t d_suh_ptr,
    uintptr_t dst_ptr, uintptr_t row_scale_ptr,
    int N_rows, int out_kind
) {
    using namespace k31_exl3_moe;
    if (cudaSetDevice(dev) != cudaSuccess) return -1;
    if (N_rows <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_u64);
    const auto* yg = reinterpret_cast<const __nv_bfloat16*>(yg_ptr);
    const auto* yu = reinterpret_cast<const __nv_bfloat16*>(yu_ptr);
    const int* ei  = reinterpret_cast<const int*>(exp_ids_ptr);
    const auto* gs = reinterpret_cast<const uintptr_t*>(g_svh_ptr);
    const auto* us = reinterpret_cast<const uintptr_t*>(u_svh_ptr);
    const auto* ds = reinterpret_cast<const uintptr_t*>(d_suh_ptr);
    void* dst      = reinterpret_cast<void*>(dst_ptr);
    float* rsc     = reinterpret_cast<float*>(row_scale_ptr);
    if (out_kind == 2) {
        k31_prefill_situ_had128_kernel<2><<<N_rows, 128, 0, stream>>>(yg, yu, ei, gs, us, ds, dst, rsc, N_rows);
    } else if (out_kind == 1) {
        dim3 grid(kInter >> 7, (N_rows + 7) >> 3);
        k31_prefill_situ_had128_kernel<1><<<grid, 128, 0, stream>>>(yg, yu, ei, gs, us, ds, dst, nullptr, N_rows);
    } else {
        dim3 grid(kInter >> 7, (N_rows + 7) >> 3);
        k31_prefill_situ_had128_kernel<0><<<grid, 128, 0, stream>>>(yg, yu, ei, gs, us, ds, dst, nullptr, N_rows);
    }
    return (cudaPeekAtLastError() == cudaSuccess) ? 0 : -4;
}

extern "C" int k31_exl3_prefill_out_det_gather_c(
    int dev, uintptr_t stream_u64,
    uintptr_t ydn_ptr, uintptr_t exp_ids_ptr, uintptr_t row_w_ptr, uintptr_t d_svh_ptr,
    uintptr_t tok_cnt_ptr, uintptr_t tok_src_ptr, uintptr_t out_ptr,
    int T, int add_to_out
) {
    using namespace k31_exl3_moe;
    if (cudaSetDevice(dev) != cudaSuccess) return -1;
    if (T <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_u64);
    dim3 grid(kHidden >> 7, (T + 7) >> 3);
    k31_prefill_out_had128_det_gather_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(ydn_ptr),
        reinterpret_cast<const int*>(exp_ids_ptr),
        reinterpret_cast<const float*>(row_w_ptr),
        reinterpret_cast<const uintptr_t*>(d_svh_ptr),
        reinterpret_cast<const int*>(tok_cnt_ptr),
        reinterpret_cast<const int*>(tok_src_ptr),
        reinterpret_cast<__nv_bfloat16*>(out_ptr),
        T, add_to_out);
    return (cudaPeekAtLastError() == cudaSuccess) ? 0 : -4;
}
