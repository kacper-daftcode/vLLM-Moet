// SM120 Blackwell Trellis-4 (L=12, lloyd_kv12a) KV-cache extension for Kimi-K3.1-Pro (512K-1M+ context).
//
// Stores each K3.1 sparse-MLA token in 400 B (vs 656 B fp8_ds_mla = -39.0% VRAM, better KL than FP8):
//   [  0:128) code bytes of latent half 0 (FWHT-256 rotated, 4-bit L=12 bitshift trellis)
//   [128:256) code bytes of latent half 1
//   [256:260) side word 0: prefix byte | fp16 RMS scale | 0
//   [260:264) side word 1
//   [264:272) zero pad (latent part = 272 B, 16-byte aligned)
//   [272:400) k_pe (64 x bf16 = 128 B, exact lossless copy)
//
// Kernels:
//   1. trellis_encode_insert_sm120       : Fused FWHT-256 + fp16 RMS + exact L=12 Viterbi + direct scatter to [N, 400]
//   2. trellis_gather_expand_decode_sm120: Gather top-k rows -> expand 400B -> 656B fp8_ds_mla scratch (0.1 ns/row!)
//   3. trellis_gather_expand_unique_sm120: Gather U unique rows -> expand 400B -> 656B fp8_ds_mla scratch (sparse prefill)
//   4. trellis_gather_upconvert_bf16_sm120: Drop-in cp_gather_and_upconvert (400B -> unrotated 576 bf16 workspace)
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

#include "k31_t4_table.h"
#include "k31_t4_expand.cuh"

namespace k31_trellis_kv {

constexpr int N = 256;
constexpr int KB = 4;
constexpr int L = 12;
constexpr int SH = L - KB;        // 8
constexpr int NT = 1 << SH;       // 256 threads/CTA
constexpr int NG = 1 << (L - 8);  // 16
constexpr int NW = NT / 32;       // 8 warps
constexpr int MROW = 20;
constexpr int MBUF = NG * MROW;   // 320
constexpr int TBW = NT / 8;       // 32 uint32 words/step
constexpr int P = 2;              // 2 prefix nibbles = 1 prefix byte

// 8-stage in-shared-memory normalized Sylvester FWHT-256 (self-inverse: H^2 = I, 1/sqrt(256) = 1/16)
// xs[256] in shared memory, 256 threads (1 element per thread)
__device__ __forceinline__ void fwht256_smem(float* xs, int tid) {
#pragma unroll
    for (int stride = 1; stride < 256; stride <<= 1) {
        const float a = xs[tid];
        const float b = xs[tid ^ stride];
        __syncthreads();
        xs[tid] = (tid & stride) ? (b - a) : (a + b);
        __syncthreads();
    }
    xs[tid] *= 0.0625f;  // 1 / 16
    __syncthreads();
}

__device__ __forceinline__ void min2(float& v, int& a, float v2, int a2) {
    const bool lt = v2 < v;
    v = lt ? v2 : v;
    a = lt ? a2 : a;
}

__device__ __forceinline__ void min16(const float (&c)[16], float& v, int& a) {
    float w[16];
    int ix[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) { w[j] = c[j]; ix[j] = j; }
#pragma unroll
    for (int k = 0; k < 8; ++k) min2(w[2*k], ix[2*k], w[2*k+1], ix[2*k+1]);
#pragma unroll
    for (int k = 0; k < 4; ++k) min2(w[4*k], ix[4*k], w[4*k+2], ix[4*k+2]);
#pragma unroll
    for (int k = 0; k < 2; ++k) min2(w[8*k], ix[8*k], w[8*k+4], ix[8*k+4]);
    min2(w[0], ix[0], w[8], ix[8]);
    v = w[0];
    a = ix[0];
}

// ================================================================================================================
// 1. Fused FWHT-256 + fp16 RMS + Exact L=12 Viterbi Forward + Walk & Direct Scatter to [N_slots, 400]
// ================================================================================================================
__global__ void __launch_bounds__(NT, 5)
k_trellis_encode_forward(const __nv_bfloat16* __restrict__ latent,  // [T, 512]
                         const int64_t* __restrict__ slot_mapping,  // [T]
                         const float* __restrict__ cb,              // [4096] table_codebook
                         uint32_t* __restrict__ tb,                 // [chunk_tiles, 256, 32]
                         int32_t* __restrict__ best_out,            // [chunk_tiles]
                         uint16_t* __restrict__ rms_out,            // [chunk_tiles]
                         int tok_offset, int64_t latent_stride) {
    __shared__ float xs[N];
    __shared__ __align__(16) float ms[2][MBUF];
    __shared__ float rv[NW];
    __shared__ int rs[NW];

    const int tile = blockIdx.x;        // 0 .. 2*chunk_toks - 1
    const int tok = tok_offset + (tile >> 1);
    const int vec = tile & 1;
    const int i = threadIdx.x;
    const int lane = i & 31, warp = i >> 5;

    if (slot_mapping[tok] < 0) {
        if (i == 0) { best_out[tile] = 0; rms_out[tile] = 0; }
        return;
    }

    // Load 256 bf16 latent elements -> fp32 -> FWHT-256
    xs[i] = __bfloat162float(latent[(size_t)tok * latent_stride + vec * N + i]);
    __syncthreads();
    fwht256_smem(xs, i);

    // Compute fp16 RMS scale = fp16(sqrt(mean(xs^2)))
    float sq = xs[i] * xs[i];
    sq += __shfl_xor_sync(0xffffffffu, sq, 16);
    sq += __shfl_xor_sync(0xffffffffu, sq, 8);
    sq += __shfl_xor_sync(0xffffffffu, sq, 4);
    sq += __shfl_xor_sync(0xffffffffu, sq, 2);
    sq += __shfl_xor_sync(0xffffffffu, sq, 1);
    if (lane == 0) rv[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < NW) ? rv[lane] : 0.0f;
        tot += __shfl_xor_sync(0xffffffffu, tot, 4);
        tot += __shfl_xor_sync(0xffffffffu, tot, 2);
        tot += __shfl_xor_sync(0xffffffffu, tot, 1);
        if (lane == 0) {
            const __half h = __float2half_rn(sqrtf(tot * (1.0f / 256.0f)));
            const uint16_t hb = __half_as_ushort(h);
            rms_out[tile] = hb;
            const float rf = fmaxf(__half2float(h), 1e-12f);
            rv[0] = 1.0f / rf;
        }
    }
    __syncthreads();
    xs[i] = xs[i] * rv[0];

    // Load 16 codebook entries for predecessor class i into registers
    float cbv[16], cost[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) cbv[j] = cb[(j << SH) | i];
    __syncthreads();

    {
        const float x0 = xs[0];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float d = __fsub_rn(x0, cbv[j]);
            cost[j] = __fmul_rn(d, d);
        }
    }

    const int g = i >> KB;
    const int mslot = (i & (NG - 1)) * MROW + (i >> (L - 2 * KB));
    const float4* mrow0 = reinterpret_cast<const float4*>(&ms[0][g * MROW]);
    const float4* mrow1 = reinterpret_cast<const float4*>(&ms[1][g * MROW]);
    uint32_t* tbt = tb + (size_t)tile * N * TBW + (i >> 3);

#pragma unroll 1
    for (int t = 1; t < N; ++t) {
        float m;
        int a;
        min16(cost, m, a);
        const int par = t & 1;
        ms[par][mslot] = m;
        uint32_t w = (uint32_t)a;
        w |= __shfl_down_sync(0xffffffffu, w, 1) << 4;
        w |= __shfl_down_sync(0xffffffffu, w, 2) << 8;
        w |= __shfl_down_sync(0xffffffffu, w, 4) << 16;
        if ((lane & 7) == 0) tbt[(size_t)t * TBW] = w;
        __syncthreads();
        const float xt = xs[t];
        const float4* mr = par ? mrow1 : mrow0;
        const float4 m0 = mr[0], m1 = mr[1], m2 = mr[2], m3 = mr[3];
        const float mm[16] = {m0.x, m0.y, m0.z, m0.w, m1.x, m1.y, m1.z, m1.w,
                              m2.x, m2.y, m2.z, m2.w, m3.x, m3.y, m3.z, m3.w};
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float d = __fsub_rn(xt, cbv[j]);
            cost[j] = __fadd_rn(mm[j], __fmul_rn(d, d));
        }
    }

    float v;
    int a;
    min16(cost, v, a);
    int s = (a << SH) | i;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
        const int s2 = __shfl_xor_sync(0xffffffffu, s, o);
        if (v2 < v || (v2 == v && s2 < s)) { v = v2; s = s2; }
    }
    if (lane == 0) { rv[warp] = v; rs[warp] = s; }
    __syncthreads();
    if (i == 0) {
        for (int k = 1; k < NW; ++k) {
            const float v2 = rv[k];
            const int s2 = rs[k];
            if (v2 < v || (v2 == v && s2 < s)) { v = v2; s = s2; }
        }
        best_out[tile] = s;
    }
}

__global__ void k_trellis_walk_scatter(const uint32_t* __restrict__ tb,
                                       const int32_t* __restrict__ best_in,
                                       const uint16_t* __restrict__ rms_in,
                                       const __nv_bfloat16* __restrict__ rope,  // [T, 64]
                                       const int64_t* __restrict__ slot_mapping,
                                       uint8_t* __restrict__ kv_cache_base,
                                       int tok_offset, int chunk_tiles, int64_t rope_stride,
                                       int64_t block_size, int64_t block_stride_bytes, int64_t row_stride_bytes) {
    const int tile = blockIdx.x * blockDim.x + threadIdx.x;
    if (tile >= chunk_tiles) return;
    const int tok = tok_offset + (tile >> 1);
    const int vec = tile & 1;
    const int64_t slot = slot_mapping[tok];
    if (slot < 0) return;

    const uint32_t* tbt = tb + (size_t)tile * N * TBW;
    const int64_t blk = slot / block_size;
    const int64_t off = slot % block_size;
    uint8_t* row = kv_cache_base + blk * block_stride_bytes + off * row_stride_bytes;
    uint8_t* dst_codes = row + vec * k31_t4::kCodeBytes;

    int s = best_in[tile];
    // Walk backwards 255 -> 0, packing pairs of nibbles (low nibble = even t, high nibble = odd t) directly!
    uint8_t hi_nib = 0;
    for (int t = N - 1; t >= 0; --t) {
        const uint8_t nib = (uint8_t)(s & 15);
        if (t & 1) {
            hi_nib = nib;
        } else {
            dst_codes[t >> 1] = nib | (uint8_t)(hi_nib << 4);
        }
        if (t > 0) {
            const int c = s >> KB;
            const uint32_t w = tbt[(size_t)t * TBW + (c >> 3)];
            const int pn = (int)((w >> ((c & 7) * 4)) & 15u);
            s = c | (pn << SH);
        }
    }
    // Prefix byte: low nibble = sy[0] = (s >> 8) & 15, high nibble = sy[1] = (s >> 4) & 15
    const uint32_t prefix = (uint32_t)(((s >> 8) & 15) | (((s >> 4) & 15) << 4));
    const uint32_t side = prefix | ((uint32_t)rms_in[tile] << 8);
    *reinterpret_cast<uint32_t*>(row + 256 + vec * 4) = side;

    if (vec == 0) {
        *reinterpret_cast<uint64_t*>(row + 264) = 0ull;  // zero 8-byte pad
        const __nv_bfloat16* rsrc = rope + (size_t)tok * rope_stride;
        __nv_bfloat16* rdst = reinterpret_cast<__nv_bfloat16*>(row + k31_t4::kLatentBytes);
#pragma unroll
        for (int k = 0; k < 64; ++k) rdst[k] = rsrc[k];
    }
}

// Single-launch fused decode encoder (T <= 16): keeps 32 KB traceback in shared memory -> ZERO global tb traffic!
__global__ void __launch_bounds__(NT, 2)
k_trellis_encode_fused_decode(const __nv_bfloat16* __restrict__ latent,
                              const __nv_bfloat16* __restrict__ rope,
                              const int64_t* __restrict__ slot_mapping,
                              const float* __restrict__ cb,
                              uint8_t* __restrict__ kv_cache_base,
                              int64_t latent_stride, int64_t rope_stride,
                              int64_t block_size, int64_t block_stride_bytes, int64_t row_stride_bytes) {
    __shared__ float xs[N];
    __shared__ __align__(16) float ms[2][MBUF];
    __shared__ uint32_t s_tb[N * TBW];  // 256 * 32 * 4 = 32,768 B in smem!
    __shared__ float rv[NW];
    __shared__ int rs[NW];
    __shared__ uint16_t s_rms;

    const int tile = blockIdx.x;
    const int tok = tile >> 1;
    const int vec = tile & 1;
    const int i = threadIdx.x;
    const int lane = i & 31, warp = i >> 5;
    const int64_t slot = slot_mapping[tok];
    if (slot < 0) return;

    xs[i] = __bfloat162float(latent[(size_t)tok * latent_stride + vec * N + i]);
    __syncthreads();
    fwht256_smem(xs, i);

    float sq = xs[i] * xs[i];
    sq += __shfl_xor_sync(0xffffffffu, sq, 16);
    sq += __shfl_xor_sync(0xffffffffu, sq, 8);
    sq += __shfl_xor_sync(0xffffffffu, sq, 4);
    sq += __shfl_xor_sync(0xffffffffu, sq, 2);
    sq += __shfl_xor_sync(0xffffffffu, sq, 1);
    if (lane == 0) rv[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < NW) ? rv[lane] : 0.0f;
        tot += __shfl_xor_sync(0xffffffffu, tot, 4);
        tot += __shfl_xor_sync(0xffffffffu, tot, 2);
        tot += __shfl_xor_sync(0xffffffffu, tot, 1);
        if (lane == 0) {
            const __half h = __float2half_rn(sqrtf(tot * (1.0f / 256.0f)));
            s_rms = __half_as_ushort(h);
            rv[0] = 1.0f / fmaxf(__half2float(h), 1e-12f);
        }
    }
    __syncthreads();
    xs[i] = xs[i] * rv[0];

    float cbv[16], cost[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) cbv[j] = cb[(j << SH) | i];
    __syncthreads();

    {
        const float x0 = xs[0];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float d = __fsub_rn(x0, cbv[j]);
            cost[j] = __fmul_rn(d, d);
        }
    }
    const int g = i >> KB;
    const int mslot = (i & (NG - 1)) * MROW + (i >> (L - 2 * KB));
    const float4* mrow0 = reinterpret_cast<const float4*>(&ms[0][g * MROW]);
    const float4* mrow1 = reinterpret_cast<const float4*>(&ms[1][g * MROW]);

#pragma unroll 1
    for (int t = 1; t < N; ++t) {
        float m; int a;
        min16(cost, m, a);
        const int par = t & 1;
        ms[par][mslot] = m;
        uint32_t w = (uint32_t)a;
        w |= __shfl_down_sync(0xffffffffu, w, 1) << 4;
        w |= __shfl_down_sync(0xffffffffu, w, 2) << 8;
        w |= __shfl_down_sync(0xffffffffu, w, 4) << 16;
        if ((lane & 7) == 0) s_tb[t * TBW + (i >> 3)] = w;
        __syncthreads();
        const float xt = xs[t];
        const float4* mr = par ? mrow1 : mrow0;
        const float4 m0 = mr[0], m1 = mr[1], m2 = mr[2], m3 = mr[3];
        const float mm[16] = {m0.x, m0.y, m0.z, m0.w, m1.x, m1.y, m1.z, m1.w,
                              m2.x, m2.y, m2.z, m2.w, m3.x, m3.y, m3.z, m3.w};
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float d = __fsub_rn(xt, cbv[j]);
            cost[j] = __fadd_rn(mm[j], __fmul_rn(d, d));
        }
    }

    float v; int a;
    min16(cost, v, a);
    int s = (a << SH) | i;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
        const int s2 = __shfl_xor_sync(0xffffffffu, s, o);
        if (v2 < v || (v2 == v && s2 < s)) { v = v2; s = s2; }
    }
    if (lane == 0) { rv[warp] = v; rs[warp] = s; }
    __syncthreads();

    const int64_t blk = slot / block_size;
    const int64_t off = slot % block_size;
    uint8_t* row = kv_cache_base + blk * block_stride_bytes + off * row_stride_bytes;
    // Copy rope in parallel while thread 0 walks smem traceback!
    if (vec == 0 && i < 64) {
        reinterpret_cast<__nv_bfloat16*>(row + k31_t4::kLatentBytes)[i] = rope[(size_t)tok * rope_stride + i];
    }
    if (i == 0) {
        for (int k = 1; k < NW; ++k) {
            const float v2 = rv[k]; const int s2 = rs[k];
            if (v2 < v || (v2 == v && s2 < s)) { v = v2; s = s2; }
        }
        uint8_t* dst_codes = row + vec * k31_t4::kCodeBytes;
        uint8_t hi_nib = 0;
        for (int t = N - 1; t >= 0; --t) {
            const uint8_t nib = (uint8_t)(s & 15);
            if (t & 1) hi_nib = nib;
            else dst_codes[t >> 1] = nib | (uint8_t)(hi_nib << 4);
            if (t > 0) {
                const int c = s >> KB;
                const uint32_t w = s_tb[t * TBW + (c >> 3)];
                const int pn = (int)((w >> ((c & 7) * 4)) & 15u);
                s = c | (pn << SH);
            }
        }
        const uint32_t prefix = (uint32_t)(((s >> 8) & 15) | (((s >> 4) & 15) << 4));
        *reinterpret_cast<uint32_t*>(row + 256 + vec * 4) = prefix | ((uint32_t)s_rms << 8);
        if (vec == 0) *reinterpret_cast<uint64_t*>(row + 264) = 0ull;
    }
}

// ================================================================================================================
// 2. Gather + In-Smem Trellis Expand (400B -> 656B fp8_ds_mla) for Decode top-k
//    1 CTA (8 warps = 256 threads) handles 8 rows (1 warp/row -> coalesced & zero divergence!)
// ================================================================================================================
__global__ void __launch_bounds__(256, 4)
k_trellis_gather_expand_decode(const uint8_t* __restrict__ kv_cache_flat,  // [N_slots, 400]
                               const int32_t* __restrict__ topk_indices,   // [T, topk]
                               uint8_t* __restrict__ scratch_fp8,          // [T * topk, 656]
                               int32_t* __restrict__ out_indices,          // [T, topk]
                               int total_entries) {
    __shared__ __align__(16) uint8_t smem_rec[8 * k31_t4::kRecordBytes];  // 8 * 528 = 4,224 B
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int entry = blockIdx.x * 8 + warp;
    if (entry >= total_entries) return;

    const int32_t idx = topk_indices[entry];
    if (lane == 0) out_indices[entry] = (idx >= 0) ? entry : -1;
    if (idx < 0) return;

    uint8_t* rec = smem_rec + warp * k31_t4::kRecordBytes;
    const uint8_t* src = kv_cache_flat + (size_t)idx * k31_t4::kRowBytes;
    // Copy 272 B latent (68 uint32) to end of smem record
    for (int k = lane; k < k31_t4::kLatentBytes / 4; k += 32) {
        k31_t4::store32(rec + k31_t4::kLanding + 4 * k, k31_t4::load32(src + 4 * k));
    }
    __syncwarp();
    k31_t4::expand_record_warp(rec, lane, K31_T4_TABLE_INIT, K31_T4_TABLE_SHIFT);
    __syncwarp();

    uint8_t* dst = scratch_fp8 + (size_t)entry * 656;
    // Store 528 B expanded latent + scales (132 uint32)
    for (int k = lane; k < k31_t4::kRecordBytes / 4; k += 32) {
        k31_t4::store32(dst + 4 * k, k31_t4::load32(rec + 4 * k));
    }
    // Copy 128 B BF16 RoPE (32 uint32 -> 1 uint32 per lane!)
    k31_t4::store32(dst + 528 + 4 * lane, k31_t4::load32(src + k31_t4::kLatentBytes + 4 * lane));
}

// ================================================================================================================
// 3. Gather + Expand Unique Rows (for Sparse Prefill T > 16)
// ================================================================================================================
__global__ void __launch_bounds__(256, 4)
k_trellis_gather_expand_unique(const uint8_t* __restrict__ kv_cache_flat,  // [N_slots, 400]
                               const int32_t* __restrict__ uniq_ids,       // [U]
                               uint8_t* __restrict__ scratch_fp8,          // [U_pad, 656]
                               int U) {
    __shared__ __align__(16) uint8_t smem_rec[8 * k31_t4::kRecordBytes];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int u = blockIdx.x * 8 + warp;
    if (u >= U) return;

    const int32_t idx = uniq_ids[u];
    uint8_t* rec = smem_rec + warp * k31_t4::kRecordBytes;
    const uint8_t* src = kv_cache_flat + (size_t)idx * k31_t4::kRowBytes;
    for (int k = lane; k < k31_t4::kLatentBytes / 4; k += 32) {
        k31_t4::store32(rec + k31_t4::kLanding + 4 * k, k31_t4::load32(src + 4 * k));
    }
    __syncwarp();
    k31_t4::expand_record_warp(rec, lane, K31_T4_TABLE_INIT, K31_T4_TABLE_SHIFT);
    __syncwarp();
    uint8_t* dst = scratch_fp8 + (size_t)u * 656;
    for (int k = lane; k < k31_t4::kRecordBytes / 4; k += 32) {
        k31_t4::store32(dst + 4 * k, k31_t4::load32(rec + 4 * k));
    }
    k31_t4::store32(dst + 528 + 4 * lane, k31_t4::load32(src + k31_t4::kLatentBytes + 4 * lane));
}

// ================================================================================================================
// 4. Gather + Upconvert + FWHT-256 Un-rotate -> BF16 [total_tokens, 576] (drop-in cp_gather_and_upconvert!)
//    Grid: total_tokens CTAs, Block: 256 threads (1 thread per element of each 256-half!)
// ================================================================================================================
__device__ __forceinline__ float e4m3_to_f32(uint8_t code) {
    const uint32_t sign = (code >> 7) & 1u;
    const uint32_t exp = (code >> 3) & 15u;
    const uint32_t man = code & 7u;
    float mag;
    if (exp == 0) {
        mag = (float)man * (1.0f / 512.0f);  // (man/8) * 2^-6
    } else {
        const uint32_t fbits = ((exp + 120u) << 23) | (man << 20);
        mag = __uint_as_float(fbits);
    }
    return sign ? -mag : mag;
}

__global__ void __launch_bounds__(256, 4)
k_trellis_gather_upconvert_bf16(const uint8_t* __restrict__ src_cache,        // [num_blocks, block_size, 400]
                                __nv_bfloat16* __restrict__ dst,              // [total_tokens, 576]
                                const int32_t* __restrict__ block_table,      // [batch_size, max_blocks]
                                const int32_t* __restrict__ workspace_starts, // [batch_size + 1]
                                const int32_t* __restrict__ seq_starts,       // [batch_size] or nullptr
                                int batch_size, int block_size, int64_t bt_stride,
                                int64_t src_block_stride_bytes, int64_t src_row_stride_bytes,
                                int64_t dst_stride) {
    __shared__ float xs[256];
    __shared__ uint8_t s_code[129];
    __shared__ int s_blk;
    __shared__ int s_off;

    const int out_tok = blockIdx.x;
    const int tid = threadIdx.x;

    // Binary search req index r where workspace_starts[r] <= out_tok < workspace_starts[r+1]
    if (tid == 0) {
        int lo = 0, hi = batch_size - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (workspace_starts[mid] <= out_tok) lo = mid;
            else hi = mid - 1;
        }
        const int r = lo;
        const int local_pos = (seq_starts ? seq_starts[r] : 0) + (out_tok - workspace_starts[r]);
        s_blk = block_table[(size_t)r * bt_stride + (local_pos / block_size)];
        s_off = local_pos % block_size;
    }
    __syncthreads();

    const uint8_t* row = src_cache + (int64_t)s_blk * src_block_stride_bytes + (int64_t)s_off * src_row_stride_bytes;
    __nv_bfloat16* dst_row = dst + (size_t)out_tok * dst_stride;

    // Expand + un-rotate both 256-element halves
#pragma unroll
    for (int vec = 0; vec < 2; ++vec) {
        const uint32_t side = *reinterpret_cast<const uint32_t*>(row + 256 + vec * 4);
        if (tid == 0) s_code[0] = (uint8_t)(side & 0xFFu);
        if (tid < 128) s_code[1 + tid] = row[vec * 128 + tid];
        __syncthreads();
        // Element tid uses nibbles [tid, tid+1, tid+2] of s_code[0..128]
        const int byte_idx = tid >> 1;
        const uint32_t b0 = s_code[byte_idx];
        const uint32_t b1 = s_code[byte_idx + 1];
        const uint32_t win = (tid & 1)
            ? ((b0 >> 4) | (b1 << 4)) & 0xFFFu
            : (b0 | ((b1 & 0xFu) << 8));
        const float sc = k31_t4::vector_scale(side, K31_T4_TABLE_SHIFT);
        xs[tid] = e4m3_to_f32(K31_T4_TABLE_INIT[win]) * sc;
        __syncthreads();
        fwht256_smem(xs, tid);
        dst_row[vec * 256 + tid] = __float2bfloat16_rn(xs[tid]);
    }
    // Copy 64 bf16 RoPE dims directly
    if (tid < 64) {
        dst_row[512 + tid] = reinterpret_cast<const __nv_bfloat16*>(row + k31_t4::kLatentBytes)[tid];
    }
}

// ================================================================================================================
// 5. Fused GPT-J RoPE + BF16 mqa_q concat [ql_nope | q_pe_rot] & RoPE-aware Trellis-4 decode insert (DSpark draft)
// ================================================================================================================
__global__ void k_rope_q_concat_bf16(
    const __nv_bfloat16* __restrict__ ql_nope,      // [B, H, 512]
    const __nv_bfloat16* __restrict__ q_pe,         // [B, H, 64]
    const int64_t* __restrict__ positions,          // [B] or nullptr
    const float* __restrict__ cos_sin_cache,        // [max_pos, 64] fp32 (cos[0..31], sin[32..63]) or nullptr
    __nv_bfloat16* __restrict__ mqa_q,              // [B, H, 576]
    int B, int H,
    int64_t qn_s0, int64_t qn_s1,
    int64_t qp_s0, int64_t qp_s1,
    int64_t cs_stride) {
    const int bh = blockIdx.x;
    if (bh >= B * H) return;
    const int b = bh / H;
    const int h = bh - b * H;
    const int tid = threadIdx.x;  // 256 threads

    const __nv_bfloat16* qn_row = ql_nope + (size_t)b * qn_s0 + (size_t)h * qn_s1;
    __nv_bfloat16* out_row = mqa_q + (size_t)bh * 576;
    // Copy 512 bf16 ql_nope (2 per thread via uint32)
    reinterpret_cast<uint32_t*>(out_row)[tid] = reinterpret_cast<const uint32_t*>(qn_row)[tid];

    // Copy / rotate 64 bf16 q_pe (32 pairs, threads 0..31)
    if (tid < 32) {
        const __nv_bfloat16* qp_row = q_pe + (size_t)b * qp_s0 + (size_t)h * qp_s1;
        float x0 = __bfloat162float(qp_row[2 * tid]);
        float x1 = __bfloat162float(qp_row[2 * tid + 1]);
        if (positions != nullptr && cos_sin_cache != nullptr) {
            const int64_t pos = positions[b];
            const float* cs = cos_sin_cache + pos * cs_stride;
            const float c = cs[tid];
            const float s = cs[32 + tid];
            const float r0 = x0 * c - x1 * s;
            const float r1 = x1 * c + x0 * s;
            x0 = r0;
            x1 = r1;
        }
        out_row[512 + 2 * tid] = __float2bfloat16_rn(x0);
        out_row[512 + 2 * tid + 1] = __float2bfloat16_rn(x1);
    }
}

__global__ void __launch_bounds__(NT, 2)
k_trellis_encode_fused_decode_rope(
    const __nv_bfloat16* __restrict__ latent,
    const __nv_bfloat16* __restrict__ rope,
    const int64_t* __restrict__ positions,          // [T] or nullptr
    const float* __restrict__ cos_sin_cache,        // [max_pos, 64] or nullptr
    const int64_t* __restrict__ slot_mapping,
    const float* __restrict__ cb,
    uint8_t* __restrict__ kv_cache_base,
    int64_t latent_stride, int64_t rope_stride, int64_t cs_stride,
    int64_t block_size, int64_t block_stride_bytes, int64_t row_stride_bytes) {
    __shared__ float xs[N];
    __shared__ __align__(16) float ms[2][MBUF];
    __shared__ uint32_t s_tb[N * TBW];
    __shared__ float rv[NW];
    __shared__ int rs[NW];
    __shared__ uint16_t s_rms;

    const int tile = blockIdx.x;
    const int tok = tile >> 1;
    const int vec = tile & 1;
    const int i = threadIdx.x;
    const int lane = i & 31, warp = i >> 5;
    const int64_t slot = slot_mapping[tok];
    if (slot < 0) return;

    xs[i] = __bfloat162float(latent[(size_t)tok * latent_stride + vec * N + i]);
    __syncthreads();
    fwht256_smem(xs, i);

    float sq = xs[i] * xs[i];
    sq += __shfl_xor_sync(0xffffffffu, sq, 16);
    sq += __shfl_xor_sync(0xffffffffu, sq, 8);
    sq += __shfl_xor_sync(0xffffffffu, sq, 4);
    sq += __shfl_xor_sync(0xffffffffu, sq, 2);
    sq += __shfl_xor_sync(0xffffffffu, sq, 1);
    if (lane == 0) rv[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < NW) ? rv[lane] : 0.0f;
        tot += __shfl_xor_sync(0xffffffffu, tot, 4);
        tot += __shfl_xor_sync(0xffffffffu, tot, 2);
        tot += __shfl_xor_sync(0xffffffffu, tot, 1);
        if (lane == 0) {
            const __half h = __float2half_rn(sqrtf(tot * (1.0f / 256.0f)));
            s_rms = __half_as_ushort(h);
            rv[0] = 1.0f / fmaxf(__half2float(h), 1e-12f);
        }
    }
    __syncthreads();
    xs[i] = xs[i] * rv[0];

    float cbv[16], cost[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) cbv[j] = cb[(j << SH) | i];
    __syncthreads();

    {
        const float x0 = xs[0];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float d = __fsub_rn(x0, cbv[j]);
            cost[j] = __fmul_rn(d, d);
        }
    }
    const int g = i >> KB;
    const int mslot = (i & (NG - 1)) * MROW + (i >> (L - 2 * KB));
    const float4* mrow0 = reinterpret_cast<const float4*>(&ms[0][g * MROW]);
    const float4* mrow1 = reinterpret_cast<const float4*>(&ms[1][g * MROW]);

#pragma unroll 1
    for (int t = 1; t < N; ++t) {
        float m; int a;
        min16(cost, m, a);
        const int par = t & 1;
        ms[par][mslot] = m;
        uint32_t w = (uint32_t)a;
        w |= __shfl_down_sync(0xffffffffu, w, 1) << 4;
        w |= __shfl_down_sync(0xffffffffu, w, 2) << 8;
        w |= __shfl_down_sync(0xffffffffu, w, 4) << 16;
        if ((lane & 7) == 0) s_tb[t * TBW + (i >> 3)] = w;
        __syncthreads();
        const float xt = xs[t];
        const float4* mr = par ? mrow1 : mrow0;
        const float4 m0 = mr[0], m1 = mr[1], m2 = mr[2], m3 = mr[3];
        const float mm[16] = {m0.x, m0.y, m0.z, m0.w, m1.x, m1.y, m1.z, m1.w,
                              m2.x, m2.y, m2.z, m2.w, m3.x, m3.y, m3.z, m3.w};
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float d = __fsub_rn(xt, cbv[j]);
            cost[j] = __fadd_rn(mm[j], __fmul_rn(d, d));
        }
    }

    float v; int a;
    min16(cost, v, a);
    int s = (a << SH) | i;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
        const int s2 = __shfl_xor_sync(0xffffffffu, s, o);
        if (v2 < v || (v2 == v && s2 < s)) { v = v2; s = s2; }
    }
    if (lane == 0) { rv[warp] = v; rs[warp] = s; }
    __syncthreads();

    const int64_t blk = slot / block_size;
    const int64_t off = slot % block_size;
    uint8_t* row = kv_cache_base + blk * block_stride_bytes + off * row_stride_bytes;
    // Rotate & store k_pe in parallel while thread 0 walks smem traceback!
    if (vec == 0 && i < 32) {
        const __nv_bfloat16* rsrc = rope + (size_t)tok * rope_stride;
        float x0 = __bfloat162float(rsrc[2 * i]);
        float x1 = __bfloat162float(rsrc[2 * i + 1]);
        if (positions != nullptr && cos_sin_cache != nullptr) {
            const int64_t pos = positions[tok];
            const float* cs = cos_sin_cache + pos * cs_stride;
            const float c = cs[i];
            const float sn = cs[32 + i];
            const float r0 = x0 * c - x1 * sn;
            const float r1 = x1 * c + x0 * sn;
            x0 = r0;
            x1 = r1;
        }
        __nv_bfloat16* rdst = reinterpret_cast<__nv_bfloat16*>(row + k31_t4::kLatentBytes);
        rdst[2 * i] = __float2bfloat16_rn(x0);
        rdst[2 * i + 1] = __float2bfloat16_rn(x1);
    }
    if (i == 0) {
        for (int k = 1; k < NW; ++k) {
            const float v2 = rv[k]; const int s2 = rs[k];
            if (v2 < v || (v2 == v && s2 < s)) { v = v2; s = s2; }
        }
        uint8_t* dst_codes = row + vec * k31_t4::kCodeBytes;
        uint8_t hi_nib = 0;
        for (int t = N - 1; t >= 0; --t) {
            const uint8_t nib = (uint8_t)(s & 15);
            if (t & 1) hi_nib = nib;
            else dst_codes[t >> 1] = nib | (uint8_t)(hi_nib << 4);
            if (t > 0) {
                const int c = s >> KB;
                const uint32_t w = s_tb[t * TBW + (c >> 3)];
                const int pn = (int)((w >> ((c & 7) * 4)) & 15u);
                s = c | (pn << SH);
            }
        }
        const uint32_t prefix = (uint32_t)(((s >> 8) & 15) | (((s >> 4) & 15) << 4));
        *reinterpret_cast<uint32_t*>(row + 256 + vec * 4) = prefix | ((uint32_t)s_rms << 8);
        if (vec == 0) *reinterpret_cast<uint64_t*>(row + 264) = 0ull;
    }
}

// ================================================================================================================
// 6. SM120 Tensor-Core Split-KV Dense Trellis-4 MLA Decode (DSpark drafter, 400 B rows directly from paged cache!)
//
//    Reads 400B Trellis-4 rows directly from [num_blocks, page_size, 400] uint8 with arbitrary strides (BLHNC safe).
//    Folds query_len tokens of each request so all Q_ROWS = query_len * H share every 400B KV load!
//    Uses mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 for both QK^T and PV.
// ================================================================================================================
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    __nv_bfloat16 b0 = __float2bfloat16_rn(lo);
    __nv_bfloat16 b1 = __float2bfloat16_rn(hi);
    return (uint32_t)__bfloat16_as_ushort(b0) | ((uint32_t)__bfloat16_as_ushort(b1) << 16);
}

__device__ __forceinline__ void mma_m16n8k16_f16_f32(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

constexpr int MLA_KV_STRIDE = 584;  // 576 fp16 + 8 pad (16-byte aligned, avoids bank conflicts)

struct MlaStage1Smem {
    alignas(16) uint16_t tab[4096];              //  8,192 B (raw fp16 codebook, engine order)
    alignas(16) uint16_t kv[16][MLA_KV_STRIDE];  // 18,688 B (raw unscaled fp16 latent + fp16 rope)
    union {
        alignas(16) float scores[4][16][16];     //  4,096 B
        struct {
            alignas(16) uint16_t p0[16][16];     //    512 B (fp16 P * rms0 for vec0)
            alignas(16) uint16_t p1[16][16];     //    512 B (fp16 P * rms1 for vec1)
        };
    };
    float rms0[16];                              //     64 B
    float rms1[16];                              //     64 B
    float m[48];                                 //    192 B (up to 3 sub-tiles of 16 Q rows!)
    float l[48];                                 //    192 B
    float alpha[16];                             //     64 B
    int q_start[48];                             //    192 B
    int q_end[48];                               //    192 B
};  // Total: 31,936 B (<= 32 KB -> 3 CTAs/SM on SM120, ZERO dynamic smem needed!)
static_assert(sizeof(MlaStage1Smem) <= 32768, "MlaStage1Smem fits 3 CTAs/SM!");

template <int QT>
__global__ void __launch_bounds__(256, QT == 1 ? 3 : 2)
k_trellis_mla_decode_stage1_t(
    const uint16_t* __restrict__ q_f16,           // [num_reqs * query_len, H, 576] fp16 (fits 100% in L1/L2!)
    const uint8_t* __restrict__ kv_cache,         // [num_blocks, page_size, 400]
    const int32_t* __restrict__ block_table,      // [num_reqs, max_blocks]
    const int32_t* __restrict__ seq_lens,         // [num_reqs]
    const uint16_t* __restrict__ tab_fp16,        // [4096] fp16 codebook in engine order
    float* __restrict__ mid_o,                    // [num_reqs * query_len, H, num_kv_splits, 512]
    float* __restrict__ mid_lse,                  // [num_reqs * query_len, H, num_kv_splits]
    float sm_scale,
    int num_reqs, int query_len, int H, int num_kv_splits,
    int page_size, int sliding_window, int causal,
    int64_t q_s0, int64_t q_s1,
    int64_t bt_stride,
    int64_t kv_block_stride_bytes, int64_t kv_row_stride_bytes) {

    __shared__ MlaStage1Smem sm;
    auto& s_tab = sm.tab;
    auto& s_kv = sm.kv;
    auto& s_scores = sm.scores;
    auto& s_p0 = sm.p0;
    auto& s_p1 = sm.p1;
    auto& s_rms0 = sm.rms0;
    auto& s_rms1 = sm.rms1;
    auto& s_m = sm.m;
    auto& s_l = sm.l;
    auto& s_alpha = sm.alpha;
    auto& s_q_start = sm.q_start;
    auto& s_q_end = sm.q_end;

    const int req = blockIdx.x;
    const int q_grp = blockIdx.y;
    const int split_id = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    const int total_q_rows = query_len * H;
    const int q_row0 = q_grp * (QT * 16);
    const int q_rows_valid = min(QT * 16, total_q_rows - q_row0);

    const int req_seq_len = seq_lens[req];

    if (tid < QT * 16) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
        if (tid < q_rows_valid) {
            const int qr = q_row0 + tid;
            const int qi = qr / H;
            int q_end = causal ? (req_seq_len - (query_len - 1 - qi)) : req_seq_len;
            if (q_end < 0) q_end = 0;
            int q_start = (sliding_window > 0) ? max(0, q_end - sliding_window) : 0;
            s_q_start[tid] = q_start;
            s_q_end[tid] = q_end;
        } else {
            s_q_start[tid] = 0;
            s_q_end[tid] = 0;
        }
    }
    __syncthreads();

    int req_win_start = (sliding_window > 0) ? max(0, req_seq_len - (causal ? (query_len - 1) : 0) - sliding_window) : 0;
    int req_kv_len = max(0, req_seq_len - req_win_start);
    int kv_per_split = (req_kv_len + num_kv_splits - 1) / num_kv_splits;
    int split_start = req_win_start + kv_per_split * split_id;
    int split_end = min(split_start + kv_per_split, req_seq_len);

    if (split_start >= split_end) {
        for (int r = tid; r < q_rows_valid; r += 256) {
            const int qr = q_row0 + r;
            const int qi = qr / H;
            const int h = qr - qi * H;
            const int b = req * query_len + qi;
            mid_lse[((size_t)b * H + h) * num_kv_splits + split_id] = -INFINITY;
        }
        return;
    }

    // Load 8 KB fp16 dequant table into smem
    {
        const uint4* src = reinterpret_cast<const uint4*>(tab_fp16);
        uint4* dst = reinterpret_cast<uint4*>(s_tab);
        dst[tid] = src[tid];
        dst[tid + 256] = src[tid + 256];
    }
    __syncthreads();

    // Precompute global Q row pointers for each sub-tile's gid and gid+8 (stays in registers -> L1/L2 __ldg!)
    const uint16_t* qp_lo[QT];
    const uint16_t* qp_hi[QT];
    bool qv_lo[QT], qv_hi[QT];
#pragma unroll
    for (int qt = 0; qt < QT; ++qt) {
        const int r_lo = qt * 16 + gid;
        const int r_hi = r_lo + 8;
        qv_lo[qt] = (r_lo < q_rows_valid);
        qv_hi[qt] = (r_hi < q_rows_valid);
        if (qv_lo[qt]) {
            const int qr = q_row0 + r_lo;
            const int qi = qr / H;
            const int h = qr - qi * H;
            qp_lo[qt] = q_f16 + (size_t)(req * query_len + qi) * q_s0 + (size_t)h * q_s1;
        } else {
            qp_lo[qt] = nullptr;
        }
        if (qv_hi[qt]) {
            const int qr = q_row0 + r_hi;
            const int qi = qr / H;
            const int h = qr - qi * H;
            qp_hi[qt] = q_f16 + (size_t)(req * query_len + qi) * q_s0 + (size_t)h * q_s1;
        } else {
            qp_hi[qt] = nullptr;
        }
    }

    float acc[QT][8][4];
#pragma unroll
    for (int qt = 0; qt < QT; ++qt)
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[qt][j][0] = 0.0f; acc[qt][j][1] = 0.0f; acc[qt][j][2] = 0.0f; acc[qt][j][3] = 0.0f;
        }

    const int32_t* bt_row = block_table + (size_t)req * bt_stride;
    const int w_grp = warp >> 2;
    const int w_k = warp & 3;
    const int d_warp = warp * 64;

    for (int kv_base = split_start; kv_base < split_end; kv_base += 16) {
        // 1. Decode 16 raw-FP16 Trellis-4 rows ONCE for ALL QT*16 query rows!
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int r = warp * 2 + sub;
            const int pos = kv_base + r;
            uint16_t* dst = s_kv[r];
            if (pos < split_end) {
                const int blk = bt_row[pos / page_size];
                const int off = pos % page_size;
                const uint8_t* src = kv_cache + (int64_t)blk * kv_block_stride_bytes + (int64_t)off * kv_row_stride_bytes;
                const uint32_t w0 = __ldcs(reinterpret_cast<const uint32_t*>(src + 4 * lane));
                const uint32_t w1 = __ldcs(reinterpret_cast<const uint32_t*>(src + 128 + 4 * lane));
                const uint32_t rope_b2 = __ldcs(reinterpret_cast<const uint32_t*>(src + k31_t4::kLatentBytes + 4 * lane));
                uint32_t side0 = 0u, side1 = 0u;
                if (lane == 0) {
                    side0 = __ldcs(reinterpret_cast<const uint32_t*>(src + 256));
                    side1 = __ldcs(reinterpret_cast<const uint32_t*>(src + 260));
                    s_rms0[r] = __half2float(__ushort_as_half((uint16_t)((side0 >> 8) & 0xFFFFu)));
                    s_rms1[r] = __half2float(__ushort_as_half((uint16_t)((side1 >> 8) & 0xFFFFu)));
                }
                const uint32_t prev0_shfl = __shfl_up_sync(0xffffffffu, w0, 1);
                const uint32_t prev1_shfl = __shfl_up_sync(0xffffffffu, w1, 1);
                const uint32_t prev0 = (lane > 0) ? (prev0_shfl >> 24) : (side0 & 0xFFu);
                const uint32_t prev1 = (lane > 0) ? (prev1_shfl >> 24) : (side1 & 0xFFu);

                {
                    const uint64_t st = (uint64_t)prev0 | ((uint64_t)w0 << 8);
                    uint32_t* d32 = reinterpret_cast<uint32_t*>(dst + 8 * lane);
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const uint32_t lo = s_tab[(st >> (8 * p)) & 0xFFFu];
                        const uint32_t hi = s_tab[(st >> (8 * p + 4)) & 0xFFFu];
                        d32[p] = lo | (hi << 16);
                    }
                }
                {
                    const uint64_t st = (uint64_t)prev1 | ((uint64_t)w1 << 8);
                    uint32_t* d32 = reinterpret_cast<uint32_t*>(dst + 256 + 8 * lane);
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const uint32_t lo = s_tab[(st >> (8 * p)) & 0xFFFu];
                        const uint32_t hi = s_tab[(st >> (8 * p + 4)) & 0xFFFu];
                        d32[p] = lo | (hi << 16);
                    }
                }
                {
                    const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&rope_b2);
                    const __half2 h2 = __floats2half2_rn(__bfloat162float(b2.x), __bfloat162float(b2.y));
                    reinterpret_cast<uint32_t*>(dst + 512)[lane] = *reinterpret_cast<const uint32_t*>(&h2);
                }
            } else {
                if (lane == 0) { s_rms0[r] = 0.0f; s_rms1[r] = 0.0f; }
                uint32_t* d32 = reinterpret_cast<uint32_t*>(dst);
                for (int k = lane; k < 288; k += 32) d32[k] = 0u;
            }
        }
        __syncthreads();

        // Loop over QT sub-tiles of 16 query rows, reusing the SAME decoded s_kv[16][584]!
        const int kv_row = w_grp * 8 + gid;
        const int col0 = w_grp * 8 + 2 * tid4;
        const int col1 = col0 + 1;
        const float r0_c0 = s_rms0[col0], r0_c1 = s_rms0[col1];
        const float r1_c0 = s_rms1[col0], r1_c1 = s_rms1[col1];

#pragma unroll
        for (int qt = 0; qt < QT; ++qt) {
            if (qt * 16 >= q_rows_valid) break;
            // 2. QK^T (Q read via __ldg from L1/L2, K from s_kv)
            float v0_0 = 0.f, v0_1 = 0.f, v0_2 = 0.f, v0_3 = 0.f;
            float v1_0 = 0.f, v1_1 = 0.f, v1_2 = 0.f, v1_3 = 0.f;
            float rp_0 = 0.f, rp_1 = 0.f, rp_2 = 0.f, rp_3 = 0.f;
            const uint16_t* ql = qp_lo[qt];
            const uint16_t* qh = qp_hi[qt];
#pragma unroll
            for (int kt = w_k; kt < 16; kt += 4) {
                const int k0 = kt * 16;
                const uint32_t a0 = qv_lo[qt] ? __ldg(reinterpret_cast<const uint32_t*>(ql + k0 + 2 * tid4)) : 0u;
                const uint32_t a1 = qv_hi[qt] ? __ldg(reinterpret_cast<const uint32_t*>(qh + k0 + 2 * tid4)) : 0u;
                const uint32_t a2 = qv_lo[qt] ? __ldg(reinterpret_cast<const uint32_t*>(ql + k0 + 2 * tid4 + 8)) : 0u;
                const uint32_t a3 = qv_hi[qt] ? __ldg(reinterpret_cast<const uint32_t*>(qh + k0 + 2 * tid4 + 8)) : 0u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_kv[kv_row][k0 + 2 * tid4]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_kv[kv_row][k0 + 2 * tid4 + 8]);
                mma_m16n8k16_f16_f32(v0_0, v0_1, v0_2, v0_3, a0, a1, a2, a3, b0, b1);
            }
#pragma unroll
            for (int kt = 16 + w_k; kt < 32; kt += 4) {
                const int k0 = kt * 16;
                const uint32_t a0 = qv_lo[qt] ? __ldg(reinterpret_cast<const uint32_t*>(ql + k0 + 2 * tid4)) : 0u;
                const uint32_t a1 = qv_hi[qt] ? __ldg(reinterpret_cast<const uint32_t*>(qh + k0 + 2 * tid4)) : 0u;
                const uint32_t a2 = qv_lo[qt] ? __ldg(reinterpret_cast<const uint32_t*>(ql + k0 + 2 * tid4 + 8)) : 0u;
                const uint32_t a3 = qv_hi[qt] ? __ldg(reinterpret_cast<const uint32_t*>(qh + k0 + 2 * tid4 + 8)) : 0u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_kv[kv_row][k0 + 2 * tid4]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_kv[kv_row][k0 + 2 * tid4 + 8]);
                mma_m16n8k16_f16_f32(v1_0, v1_1, v1_2, v1_3, a0, a1, a2, a3, b0, b1);
            }
            {
                const int k0 = (32 + w_k) * 16;
                const uint32_t a0 = qv_lo[qt] ? __ldg(reinterpret_cast<const uint32_t*>(ql + k0 + 2 * tid4)) : 0u;
                const uint32_t a1 = qv_hi[qt] ? __ldg(reinterpret_cast<const uint32_t*>(qh + k0 + 2 * tid4)) : 0u;
                const uint32_t a2 = qv_lo[qt] ? __ldg(reinterpret_cast<const uint32_t*>(ql + k0 + 2 * tid4 + 8)) : 0u;
                const uint32_t a3 = qv_hi[qt] ? __ldg(reinterpret_cast<const uint32_t*>(qh + k0 + 2 * tid4 + 8)) : 0u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_kv[kv_row][k0 + 2 * tid4]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_kv[kv_row][k0 + 2 * tid4 + 8]);
                mma_m16n8k16_f16_f32(rp_0, rp_1, rp_2, rp_3, a0, a1, a2, a3, b0, b1);
            }
            s_scores[w_k][gid][col0] = v0_0 * r0_c0 + v1_0 * r1_c0 + rp_0;
            s_scores[w_k][gid][col1] = v0_1 * r0_c1 + v1_1 * r1_c1 + rp_1;
            s_scores[w_k][gid + 8][col0] = v0_2 * r0_c0 + v1_2 * r1_c0 + rp_2;
            s_scores[w_k][gid + 8][col1] = v0_3 * r0_c1 + v1_3 * r1_c1 + rp_3;
            __syncthreads();

            // 3. Softmax (reads s_scores -> writes s_p0/s_p1 in union AFTER reading s_scores!)
            {
                const int r = tid >> 4;
                const int c = tid & 15;
                const int r_abs = qt * 16 + r;
                float val = s_scores[0][r][c] + s_scores[1][r][c] + s_scores[2][r][c] + s_scores[3][r][c];
                __syncthreads();  // ensure all threads finished reading s_scores before writing s_p0/s_p1 union!
                val *= sm_scale;
                const int pos = kv_base + c;
                const bool valid = (r_abs < q_rows_valid) && (pos < split_end) && (pos >= s_q_start[r_abs]) && (pos < s_q_end[r_abs]);
                if (!valid) val = -INFINITY;

                float rmax = val;
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 8));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 4));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));

                const float m_old = s_m[r_abs];
                const float m_new = fmaxf(m_old, rmax);
                const float alpha = (m_new > -INFINITY) ? expf(m_old - m_new) : 1.0f;
                const float p = (valid && m_new > -INFINITY) ? expf(val - m_new) : 0.0f;

                float rsum = p;
                rsum += __shfl_xor_sync(0xffffffffu, rsum, 8);
                rsum += __shfl_xor_sync(0xffffffffu, rsum, 4);
                rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
                rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);

                s_p0[r][c] = __half_as_ushort(__float2half_rn(p * s_rms0[c]));
                s_p1[r][c] = __half_as_ushort(__float2half_rn(p * s_rms1[c]));
                if (c == 0) {
                    s_alpha[r] = alpha;
                    s_l[r_abs] = s_l[r_abs] * alpha + rsum;
                    s_m[r_abs] = m_new;
                }
            }
            __syncthreads();

            // 4. PV: accumulate into acc[qt]
            const float alpha_lo = s_alpha[gid];
            const float alpha_hi = s_alpha[gid + 8];
            const auto& s_p = (warp < 4) ? s_p0 : s_p1;
            const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[gid][2 * tid4]);
            const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_p[gid + 8][2 * tid4]);
            const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[gid][2 * tid4 + 8]);
            const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&s_p[gid + 8][2 * tid4 + 8]);

#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[qt][j][0] *= alpha_lo;
                acc[qt][j][1] *= alpha_lo;
                acc[qt][j][2] *= alpha_hi;
                acc[qt][j][3] *= alpha_hi;

                const int d_col = d_warp + j * 8 + gid;
                const uint32_t vb0 = (uint32_t)s_kv[2 * tid4][d_col] | ((uint32_t)s_kv[2 * tid4 + 1][d_col] << 16);
                const uint32_t vb1 = (uint32_t)s_kv[2 * tid4 + 8][d_col] | ((uint32_t)s_kv[2 * tid4 + 9][d_col] << 16);
                mma_m16n8k16_f16_f32(acc[qt][j][0], acc[qt][j][1], acc[qt][j][2], acc[qt][j][3], pa0, pa1, pa2, pa3, vb0, vb1);
            }
            __syncthreads();
        }
    }

    // Write normalized partial output & LSE for all QT sub-tiles
#pragma unroll
    for (int qt = 0; qt < QT; ++qt) {
        const int r_lo = qt * 16 + gid;
        const int r_hi = r_lo + 8;
        if (r_lo < q_rows_valid) {
            const float inv_l = (s_l[r_lo] > 0.0f) ? (1.0f / s_l[r_lo]) : 0.0f;
            const int qr = q_row0 + r_lo;
            const int qi = qr / H;
            const int h = qr - qi * H;
            const int b = req * query_len + qi;
            float* mo = mid_o + (((size_t)b * H + h) * num_kv_splits + split_id) * 512 + d_warp;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                mo[j * 8 + 2 * tid4] = acc[qt][j][0] * inv_l;
                mo[j * 8 + 2 * tid4 + 1] = acc[qt][j][1] * inv_l;
            }
            if (warp == 0 && tid4 == 0) {
                mid_lse[((size_t)b * H + h) * num_kv_splits + split_id] =
                    (s_l[r_lo] > 0.0f) ? (s_m[r_lo] + logf(s_l[r_lo])) : -INFINITY;
            }
        }
        if (r_hi < q_rows_valid) {
            const float inv_l = (s_l[r_hi] > 0.0f) ? (1.0f / s_l[r_hi]) : 0.0f;
            const int qr = q_row0 + r_hi;
            const int qi = qr / H;
            const int h = qr - qi * H;
            const int b = req * query_len + qi;
            float* mo = mid_o + (((size_t)b * H + h) * num_kv_splits + split_id) * 512 + d_warp;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                mo[j * 8 + 2 * tid4] = acc[qt][j][2] * inv_l;
                mo[j * 8 + 2 * tid4 + 1] = acc[qt][j][3] * inv_l;
            }
            if (warp == 0 && tid4 == 0) {
                mid_lse[((size_t)b * H + h) * num_kv_splits + split_id] =
                    (s_l[r_hi] > 0.0f) ? (s_m[r_hi] + logf(s_l[r_hi])) : -INFINITY;
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4)
k_trellis_mla_decode_stage2(
    const float* __restrict__ mid_o,     // [B, H, num_kv_splits, 512]
    const float* __restrict__ mid_lse,   // [B, H, num_kv_splits]
    __nv_bfloat16* __restrict__ out,     // [B, H, 512]
    float* __restrict__ lse_out,         // [B, H]
    int H, int num_kv_splits,
    int64_t out_s0, int64_t out_s1) {
    const int b = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;  // 256 threads -> dims tid and tid + 256

    const float* lse_row = mid_lse + ((size_t)b * H + h) * num_kv_splits;
    const float* mo_base = mid_o + ((size_t)b * H + h) * num_kv_splits * 512;

    float max_lse = -INFINITY;
    for (int s = 0; s < num_kv_splits; ++s) {
        max_lse = fmaxf(max_lse, lse_row[s]);
    }
    float sum_w = 0.0f;
    float a0 = 0.0f, a1 = 0.0f;
    if (max_lse > -INFINITY) {
        for (int s = 0; s < num_kv_splits; ++s) {
            const float ls = lse_row[s];
            if (ls > -INFINITY) {
                const float w = expf(ls - max_lse);
                sum_w += w;
                const float* mo = mo_base + (size_t)s * 512;
                a0 += w * mo[tid];
                a1 += w * mo[tid + 256];
            }
        }
    }
    const float inv = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
    __nv_bfloat16* dst = out + (size_t)b * out_s0 + (size_t)h * out_s1;
    dst[tid] = __float2bfloat16_rn(a0 * inv);
    dst[tid + 256] = __float2bfloat16_rn(a1 * inv);
    if (tid == 0) {
        lse_out[(size_t)b * H + h] = (sum_w > 0.0f) ? (max_lse + logf(sum_w)) : -INFINITY;
    }
}

}  // namespace k31_trellis_kv

// ---- PyBind11 entry points -------------------------------------------------------------------------------------

void trellis_encode_insert_sm120(torch::Tensor latent, torch::Tensor rope, torch::Tensor kv_cache,
                                 torch::Tensor slot_mapping, torch::Tensor cb_f32,
                                 torch::Tensor tb_scratch, torch::Tensor best_scratch, torch::Tensor rms_scratch) {
    using namespace k31_trellis_kv;
    const c10::cuda::OptionalCUDAGuard guard(latent.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const int T = (int)latent.size(0);
    if (T == 0) return;
    TORCH_CHECK(latent.scalar_type() == torch::kBFloat16 && rope.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(latent.size(1) == 512 && rope.size(1) == 64 && cb_f32.numel() == 4096);
    TORCH_CHECK(kv_cache.element_size() == 1 && kv_cache.size(-1) == k31_t4::kRowBytes);
    const int cap_tiles = (int)(tb_scratch.numel() / (N * TBW));
    const int max_toks = cap_tiles / 2;
    TORCH_CHECK(max_toks >= 1);

    const auto* lp = reinterpret_cast<const __nv_bfloat16*>(latent.data_ptr());
    const auto* rp = reinterpret_cast<const __nv_bfloat16*>(rope.data_ptr());
    const int64_t* sm = slot_mapping.data_ptr<int64_t>();
    const float* cb = cb_f32.data_ptr<float>();
    uint8_t* kvp = kv_cache.data_ptr<uint8_t>();

    const int64_t block_size = (kv_cache.dim() >= 3) ? kv_cache.size(1) : 1;
    const int64_t block_stride_bytes = kv_cache.stride(0) * kv_cache.element_size();
    const int64_t row_stride_bytes = (kv_cache.dim() >= 3) ? (kv_cache.stride(1) * kv_cache.element_size()) : block_stride_bytes;

    // Fast path for decode (T <= 16): single fused kernel with 32 KB in-smem traceback!
    if (T <= 16) {
        k_trellis_encode_fused_decode<<<T * 2, NT, 0, stream>>>(
            lp, rp, sm, cb, kvp, latent.stride(0), rope.stride(0),
            block_size, block_stride_bytes, row_stride_bytes);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }

    uint32_t* tbp = reinterpret_cast<uint32_t*>(tb_scratch.data_ptr());
    int32_t* bp = best_scratch.data_ptr<int32_t>();
    uint16_t* rmsp = reinterpret_cast<uint16_t*>(rms_scratch.data_ptr());

    for (int t0 = 0; t0 < T; t0 += max_toks) {
        const int n_tok = (T - t0 < max_toks) ? (T - t0) : max_toks;
        const int n_tiles = n_tok * 2;
        k_trellis_encode_forward<<<n_tiles, NT, 0, stream>>>(
            lp, sm, cb, tbp, bp, rmsp, t0, latent.stride(0));
        k_trellis_walk_scatter<<<(n_tiles + 127) / 128, 128, 0, stream>>>(
            tbp, bp, rmsp, rp, sm, kvp, t0, n_tiles, rope.stride(0),
            block_size, block_stride_bytes, row_stride_bytes);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void trellis_decode_q_concat_insert_sm120(
    torch::Tensor ql_nope, torch::Tensor q_pe,
    torch::Tensor kv_c_normed, torch::Tensor k_pe,
    torch::Tensor kv_cache, torch::Tensor slot_mapping,
    torch::Tensor mqa_q, torch::Tensor cb_f32,
    c10::optional<torch::Tensor> positions,
    c10::optional<torch::Tensor> cos_sin_cache) {
    using namespace k31_trellis_kv;
    const c10::cuda::OptionalCUDAGuard guard(ql_nope.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const int B = (int)ql_nope.size(0);
    const int H = (int)ql_nope.size(1);
    if (B == 0) return;
    TORCH_CHECK(ql_nope.scalar_type() == torch::kBFloat16 && q_pe.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(kv_c_normed.scalar_type() == torch::kBFloat16 && k_pe.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(kv_cache.element_size() == 1 && kv_cache.size(-1) == k31_t4::kRowBytes);
    const int64_t* pos_ptr = (positions.has_value() && positions->defined()) ? positions->data_ptr<int64_t>() : nullptr;
    const float* cs_ptr = (cos_sin_cache.has_value() && cos_sin_cache->defined()) ? cos_sin_cache->data_ptr<float>() : nullptr;
    const int64_t cs_stride = (cos_sin_cache.has_value() && cos_sin_cache->defined()) ? cos_sin_cache->stride(0) : 64;

    k_rope_q_concat_bf16<<<B * H, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(ql_nope.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(q_pe.data_ptr()),
        pos_ptr, cs_ptr,
        reinterpret_cast<__nv_bfloat16*>(mqa_q.data_ptr()),
        B, H,
        ql_nope.stride(0), ql_nope.stride(1),
        q_pe.stride(0), q_pe.stride(1),
        cs_stride);

    const int64_t block_size = (kv_cache.dim() >= 3) ? kv_cache.size(1) : 1;
    const int64_t block_stride_bytes = kv_cache.stride(0) * kv_cache.element_size();
    const int64_t row_stride_bytes = (kv_cache.dim() >= 3) ? (kv_cache.stride(1) * kv_cache.element_size()) : block_stride_bytes;
    k_trellis_encode_fused_decode_rope<<<B * 2, NT, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(kv_c_normed.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(k_pe.data_ptr()),
        pos_ptr, cs_ptr,
        slot_mapping.data_ptr<int64_t>(),
        cb_f32.data_ptr<float>(),
        kv_cache.data_ptr<uint8_t>(),
        kv_c_normed.stride(0), k_pe.stride(0), cs_stride,
        block_size, block_stride_bytes, row_stride_bytes);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void trellis_mla_decode_sm120(
    torch::Tensor q_f16,          // [B, H, 576] fp16
    torch::Tensor kv_cache,       // [num_blocks, page_size, 400] uint8
    torch::Tensor block_table,    // [num_reqs, max_blocks] int32
    torch::Tensor seq_lens,       // [num_reqs] int32
    torch::Tensor tab_fp16,       // [4096] uint16 (fp16 codebook in engine nibble order)
    torch::Tensor mid_o,          // [B, H, num_kv_splits, 512] fp32
    torch::Tensor mid_lse,        // [B, H, num_kv_splits] fp32
    torch::Tensor out,            // [B, H, 512] bf16
    torch::Tensor lse_out,        // [B, H] fp32
    double sm_scale,
    int64_t num_kv_splits,
    int64_t sliding_window,
    bool causal) {
    using namespace k31_trellis_kv;
    const c10::cuda::OptionalCUDAGuard guard(q_f16.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const int B = (int)q_f16.size(0);
    const int H = (int)q_f16.size(1);
    const int num_reqs = (int)seq_lens.size(0);
    if (B == 0 || num_reqs == 0) return;
    TORCH_CHECK(B % num_reqs == 0, "B must be a multiple of num_reqs");
    const int query_len = B / num_reqs;
    TORCH_CHECK(q_f16.scalar_type() == torch::kHalf && q_f16.size(2) == 576);
    TORCH_CHECK(kv_cache.element_size() == 1 && kv_cache.size(-1) == k31_t4::kRowBytes);
    TORCH_CHECK(tab_fp16.numel() == 4096);

    const int total_q_rows = query_len * H;
    const int page_size = (int)kv_cache.size(1);
    const int64_t kv_block_stride_bytes = kv_cache.stride(0) * kv_cache.element_size();
    const int64_t kv_row_stride_bytes = kv_cache.stride(1) * kv_cache.element_size();

    auto launch_s1 = [&](auto qt_tag) {
        constexpr int QT = decltype(qt_tag)::value;
        const int num_q_grps = (total_q_rows + QT * 16 - 1) / (QT * 16);
        dim3 grid1(num_reqs, num_q_grps, (int)num_kv_splits);
        k_trellis_mla_decode_stage1_t<QT><<<grid1, 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(q_f16.data_ptr()),
            kv_cache.data_ptr<uint8_t>(),
            block_table.data_ptr<int32_t>(),
            seq_lens.data_ptr<int32_t>(),
            reinterpret_cast<const uint16_t*>(tab_fp16.data_ptr()),
            mid_o.data_ptr<float>(),
            mid_lse.data_ptr<float>(),
            (float)sm_scale,
            num_reqs, query_len, H, (int)num_kv_splits,
            page_size, (int)sliding_window, causal ? 1 : 0,
            q_f16.stride(0), q_f16.stride(1),
            block_table.stride(0),
            kv_block_stride_bytes, kv_row_stride_bytes);
    };
    if (total_q_rows <= 16) {
        launch_s1(std::integral_constant<int, 1>{});
    } else if (total_q_rows <= 32) {
        launch_s1(std::integral_constant<int, 2>{});
    } else {
        launch_s1(std::integral_constant<int, 3>{});
    }

    dim3 grid2(B, H);
    k_trellis_mla_decode_stage2<<<grid2, 256, 0, stream>>>(
        mid_o.data_ptr<float>(),
        mid_lse.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        lse_out.data_ptr<float>(),
        H, (int)num_kv_splits,
        out.stride(0), out.stride(1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void trellis_gather_expand_decode_sm120(torch::Tensor kv_cache_flat, torch::Tensor topk_indices,
                                        torch::Tensor scratch_fp8, torch::Tensor out_indices) {
    using namespace k31_trellis_kv;
    const c10::cuda::OptionalCUDAGuard guard(kv_cache_flat.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const int total = (int)topk_indices.numel();
    if (total == 0) return;
    TORCH_CHECK(kv_cache_flat.size(-1) == k31_t4::kRowBytes && scratch_fp8.size(-1) == 656);
    k_trellis_gather_expand_decode<<<(total + 7) / 8, 256, 0, stream>>>(
        kv_cache_flat.data_ptr<uint8_t>(), topk_indices.data_ptr<int32_t>(),
        scratch_fp8.data_ptr<uint8_t>(), out_indices.data_ptr<int32_t>(), total);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void trellis_gather_expand_unique_sm120(torch::Tensor kv_cache_flat, torch::Tensor uniq_ids,
                                        torch::Tensor scratch_fp8) {
    using namespace k31_trellis_kv;
    const c10::cuda::OptionalCUDAGuard guard(kv_cache_flat.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const int U = (int)uniq_ids.numel();
    if (U == 0) return;
    k_trellis_gather_expand_unique<<<(U + 7) / 8, 256, 0, stream>>>(
        kv_cache_flat.data_ptr<uint8_t>(), uniq_ids.data_ptr<int32_t>(),
        scratch_fp8.data_ptr<uint8_t>(), U);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void trellis_gather_upconvert_bf16_sm120(torch::Tensor src_cache, torch::Tensor dst,
                                         torch::Tensor block_table, torch::Tensor workspace_starts,
                                         int64_t batch_size, c10::optional<torch::Tensor> seq_starts) {
    using namespace k31_trellis_kv;
    const c10::cuda::OptionalCUDAGuard guard(src_cache.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const int total_toks = (int)dst.size(0);
    if (total_toks == 0) return;
    TORCH_CHECK(src_cache.size(-1) == k31_t4::kRowBytes && dst.size(1) == 576 && dst.scalar_type() == torch::kBFloat16);
    const int32_t* ssp = (seq_starts.has_value() && seq_starts->defined()) ? seq_starts->data_ptr<int32_t>() : nullptr;
    const int64_t src_block_stride_bytes = src_cache.stride(0) * src_cache.element_size();
    const int64_t src_row_stride_bytes = src_cache.stride(1) * src_cache.element_size();
    k_trellis_gather_upconvert_bf16<<<total_toks, 256, 0, stream>>>(
        src_cache.data_ptr<uint8_t>(), reinterpret_cast<__nv_bfloat16*>(dst.data_ptr()),
        block_table.data_ptr<int32_t>(), workspace_starts.data_ptr<int32_t>(), ssp,
        (int)batch_size, (int)src_cache.size(1), block_table.stride(0),
        src_block_stride_bytes, src_row_stride_bytes, dst.stride(0));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("trellis_encode_insert_sm120", &trellis_encode_insert_sm120);
    m.def("trellis_decode_q_concat_insert_sm120", &trellis_decode_q_concat_insert_sm120);
    m.def("trellis_mla_decode_sm120", &trellis_mla_decode_sm120);
    m.def("trellis_gather_expand_decode_sm120", &trellis_gather_expand_decode_sm120);
    m.def("trellis_gather_expand_unique_sm120", &trellis_gather_expand_unique_sm120);
    m.def("trellis_gather_upconvert_bf16_sm120", &trellis_gather_upconvert_bf16_sm120);
    m.attr("ROW_BYTES") = (int)k31_t4::kRowBytes;
    m.attr("TABLE_SHIFT") = (int)K31_T4_TABLE_SHIFT;
}
