// SPDX-License-Identifier: Apache-2.0
// glm54_dualbank_mla_sm120.cu — Production SM120 (`sm_120a`, CUDA 13) Single-Launch Fused
// Cycle-1 Dual-Bank Sparse MLA Decode Kernel + Split-K LSE Combine Kernel for GLM-5.4.
//
// Supported KV formats via clean template specialization:
//   1. NVFP4 DS-MLA (`352 B/tok`) — Native FP16 End-to-End Fast Path (4 warps / 128 threads):
//      - `256 B` packed E2M1 latent (`512` nibbles = 32 blocks of 16)
//      - `32 B` UE4M3 block-16 scales (1 byte per 16 latent dims, bit-7 masked per RD9 §2.2)
//      - `64 B` signed E4M3 RoPE (`64` values)
//      - Exact FP16 representation: `E2M1 * UE4M3 <= 6 * 448 = 2688 << 65504`, `|E4M3| <= 448 << 65504`,
//        and 10-bit FP16 mantissa (> BF16 7-bit!) eliminates ALL half2->float2->FMUL->bf16x2 ALU bloat:
//          * Q BF16 -> FP16 ONCE in prologue; for H_LOCAL=8 (TP8) Q [8, 576] is permanently pinned in
//            18 registers (`qb[9][2]`) -> 0 `s_q` SMEM, 0 `LDSM` for Q, 20.5 KiB SMEM -> 4 CTAs/SM (752 CTAs/wave!)
//          * Zero-LOP3/PRMT `mov.b32 {b0..b3}` + `cvt.rn.f16x2.e2m1x2` + `HMUL2` + `cvt.rn.f16x2.e4m3x2`
//          * Normal L2-cached `__ldg` (preserves 8x DFlash2 & shared-prefix L2 reuse; 0 `S120-002`!)
//          * 3-phase split prefetch (`pfx_ids` w/ QK^T, `pfx_bt` w/ Softmax, KV loads w/ PV)
//          * 100% branchless, 0-bank-conflict `STS.128` (`s_nope`) & `STS.64`/`LDS` (`s_part`)
//          * Non-aliasing 4-warp `s_part` (4 barriers/tile instead of 6!) + parallel empty-tile fast skip
//          * Native `HMMA.16816.F32.F16`: 17 HMMAs (TP8 H=8) vs 34 HMMAs (TP4 H=16) -> exact 2x ratio!
//      - Configurable layout:
//          * `UPSTREAM_ROPE256_SCALE320`: [0:256] latent, [256:320] RoPE,  [320:352] scales
//          * `LOCAL_SCALE256_ROPE288`:    [0:256] latent, [256:288] scales, [288:352] RoPE
//   2. 4-bit L=12 Trellis-KV (`400 B/tok`) — Native BF16 + Exact Orthogonal FWHT-256 (8 warps / 256 threads):
//      - `[0:128]` / `[128:256]` FWHT-256 rotated 4-bit trellis codes for latent dims [0..511]
//      - `[256:264]` 2x4B side words, `[264:272]` 8B pad, `[272:400]` 128B lossless BF16 RoPE
//      - Parallel 16-lane key resolution + empty-tile fast skip + L2-cached `__ldg`
//      - Exact orthogonal FWHT-256 Q-prologue / O-epilogue rotation (0 inverse FWHT in KV loop!)
//
// Exact GLM-5.4 Cycle-1 Dual-Bank Semantics:
//   - Unified online softmax `(m, l, O)` over Bank A (`prefix_topk` = 2048) + Bank B (`window_size` = 128
//     register-computed as `seq_pos_1d[tok] - m`), PRESERVING overlap double-counting.
//   - Arbitrary Split-K `num_splits` in `1..32` + 4x-unrolled ILP `glm54_dualbank_mla_combine_sm120`.
//   - Strictly 0 local-memory spills (`0 LDL/STL`), 0 stack frame, 0 `ATOMS.CAST.SPIN`, 0 `CCTL.IVALL`, 0 `MATCH.ANY`.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace glm54_mla_sm120 {

enum class KvFormat : int {
    NVFP4_DS_MLA   = 0,  // 352 B/tok
    TRELLIS_KV_L12 = 1,  // 400 B/tok
};

enum class Nvfp4Layout : int {
    UPSTREAM_ROPE256_SCALE320 = 0,  // [0:256] E2M1, [256:320] E4M3 RoPE,  [320:352] UE4M3 scales
    LOCAL_SCALE256_ROPE288    = 1,  // [0:256] E2M1, [256:288] UE4M3 scales, [288:352] E4M3 RoPE
};

constexpr int kLatentDim       = 512;
constexpr int kRopeDim         = 64;
constexpr int kQkDim           = kLatentDim + kRopeDim;  // 576
constexpr int kTileKeys        = 16;                     // BN = 16 keys/tile
constexpr int kThreadsNvfp4    = 128;                    // 4 warps/CTA (1:1 w/ SM120 4 SMSPs!)
constexpr int kThreadsTrellis  = 256;                    // 8 warps/CTA (exact FWHT-256)
constexpr int kNvfp4RowBytes   = 352;
constexpr int kTrellisRowBytes = 400;
constexpr int kTrellisLutSize  = 4096;
constexpr int kMaxSplits       = 32;
constexpr float kLog2E        = 1.44269504088896340736f;
constexpr float kNegInf       = -1.0e30f;
constexpr float kEmptyThresh  = -0.5e30f;
constexpr float kEx2EarlyMask = -128.0f;  // RD9 §3.3: |x| >= 128.0f -> MUFU.EX2 LUT bypass (-24 W)

// SMEM strides in uint4 (16-byte = 8 FP16/BF16) units, all multiples of 8 for conflict-free XOR swizzle
constexpr int kQU4Stride      = kQkDim / 8;             // 72 uint4 = 1152 B/row
constexpr int kNopeU4Stride   = kLatentDim / 8;         // 64 uint4 = 1024 B/row
constexpr int kRopeU4Stride   = kRopeDim / 8;           //  8 uint4 =  128 B/row
constexpr int kP16Stride      = 24;                     // padded 16+8 half/bf16 = 48 B/row (0 bank conflicts)

// SM120 bit-16 (64 KiB) dual-half SMEM split offset
constexpr uint32_t kSm120DualHalfOffset = 0x10000u;     // 65,536 B

// ---------------------------------------------------------------------------
// Low-level SM120 PTX Primitives
// ---------------------------------------------------------------------------

__device__ __forceinline__ float ex2_ftz(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ uint32_t pack_f2_bf16x2(float a, float b) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// Optional SM120 single-row UTMAPF.L2.2D prefetch with L2::evict_first policy (0x12f00000).
__device__ __forceinline__ void prefetch_utmapf_l2_2d(
    const void* tmap_desc, int32_t coord_x, int32_t coord_y)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    if (tmap_desc != nullptr) {
        constexpr uint64_t kL2EvictFirstHint = 0x12f0000000000000ULL;
        asm volatile(
            "cp.async.bulk.prefetch.tensor.2d.L2.global.tile.L2::cache_hint [%0, {%1, %2}], %3;"
            :: "l"(tmap_desc), "r"(coord_x), "r"(coord_y), "l"(kL2EvictFirstHint)
            : "memory");
    }
#else
    (void)tmap_desc; (void)coord_x; (void)coord_y;
#endif
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr)
{
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared::cta.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, uint32_t smem_addr)
{
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared::cta.b16 {%0, %1}, [%2];"
        : "=r"(r0), "=r"(r1) : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x2_trans(
    uint32_t& r0, uint32_t& r1, uint32_t smem_addr)
{
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared::cta.b16 {%0, %1}, [%2];"
        : "=r"(r0), "=r"(r1) : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr)
{
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared::cta.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr));
}

// Native SM120 HMMA.16816.F32.F16 (NVFP4 fast path)
__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Native SM120 HMMA.16816.F32.BF16 (Trellis-KV L=12 path)
__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Zero-LOP3/Zero-PRMT SM120 E2M1x8 -> FP16x2x4 unpack (emits F2FP.F16.E2M1.UNPACK_B .B0/.B1/.B2/.B3)
__device__ __forceinline__ void cvt_e2m1x8_f16x2x4(
    __half2& h0, __half2& h1, __half2& h2, __half2& h3, uint32_t packed4)
{
    uint32_t r0, r1, r2, r3;
    asm("{\n"
        "  .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(packed4));
    h0 = *reinterpret_cast<const __half2*>(&r0);
    h1 = *reinterpret_cast<const __half2*>(&r1);
    h2 = *reinterpret_cast<const __half2*>(&r2);
    h3 = *reinterpret_cast<const __half2*>(&r3);
}

// Zero-LOP3 SM120 E4M3x4 -> FP16x2x2 unpack (1 inst per 2 RoPE elements!)
__device__ __forceinline__ void cvt_e4m3x4_f16x2x2(
    uint32_t& r0, uint32_t& r1, uint32_t packed4)
{
    asm("{\n"
        "  .reg .b16 lo, hi;\n"
        "  mov.b32 {lo, hi}, %2;\n"
        "  cvt.rn.f16x2.e4m3x2 %0, lo;\n"
        "  cvt.rn.f16x2.e4m3x2 %1, hi;\n"
        "}\n"
        : "=r"(r0), "=r"(r1)
        : "r"(packed4));
}

// UE4M3 scale byte (bit 7 masked per RD9 §2.2) -> __half2(sc, sc)
template <bool APPLY_GSCALE>
__device__ __forceinline__ __half2 cvt_ue4m3_to_h2(uint8_t sc_byte, __half gscale_h) {
    const uint16_t lo = static_cast<uint16_t>(sc_byte & 0x7Fu);
    uint32_t h2_bits;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(lo));
    __half sc = __low2half(*reinterpret_cast<const __half2*>(&h2_bits));
    if constexpr (APPLY_GSCALE) {
        sc = __hmul(sc, gscale_h);
    }
    return __half2half2(sc);
}

// Convert 8 BF16 (uint4) -> 8 FP16 (uint4) once in Q-prologue (optional scale for Q_nope)
__device__ __forceinline__ uint4 cvt_bf16x8_to_f16x8(uint4 v, float scale = 1.0f) {
    auto one = [scale](uint32_t bf2) -> uint32_t {
        __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&bf2);
        float2 f = __bfloat1622float2(b);
        f.x *= scale;
        f.y *= scale;
        __half2 h = __float22half2_rn(f);
        return *reinterpret_cast<const uint32_t*>(&h);
    };
    return make_uint4(one(v.x), one(v.y), one(v.z), one(v.w));
}

// 100% branchless, 0-bank-conflict STS.128 NVFP4 latent FP16 dequant (16 elems/lane -> 2 uint4)
// Caller passes packed8={0,0}, sc_byte=0 when key is invalid -> 0 * 0 = +0.0h exact (0 BSSY/BSYNC!).
template <bool APPLY_GSCALE>
__device__ __forceinline__ void dequant_nvfp4_nope_f16_cf(
    uint2 packed8, uint8_t sc_byte, __half gscale_h,
    uint4* s_nope_u4, int r, int lane)
{
    const int swz = r & 7;
    const int p = (lane >> 2) & 1;  // lanes 0..3 write even cols, lanes 4..7 write odd cols -> 0 conflicts!
    const int c_first  = (2 * lane + p) ^ swz;
    const int c_second = c_first ^ 1;
    const uint32_t w_first  = p ? packed8.y : packed8.x;
    const uint32_t w_second = p ? packed8.x : packed8.y;
    uint4* row_dst = s_nope_u4 + r * kNopeU4Stride;

    const __half2 sc_h2 = cvt_ue4m3_to_h2<APPLY_GSCALE>(sc_byte, gscale_h);
    __half2 h0, h1, h2, h3;
    cvt_e2m1x8_f16x2x4(h0, h1, h2, h3, w_first);
    h0 = __hmul2(h0, sc_h2); h1 = __hmul2(h1, sc_h2);
    h2 = __hmul2(h2, sc_h2); h3 = __hmul2(h3, sc_h2);
    row_dst[c_first] = make_uint4(
        *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
        *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));

    cvt_e2m1x8_f16x2x4(h0, h1, h2, h3, w_second);
    h0 = __hmul2(h0, sc_h2); h1 = __hmul2(h1, sc_h2);
    h2 = __hmul2(h2, sc_h2); h3 = __hmul2(h3, sc_h2);
    row_dst[c_second] = make_uint4(
        *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
        *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
}

// ---------------------------------------------------------------------------
// Exact Orthogonal Normalized Sylvester FWHT-256 (H_256 / 16, H^T = H, H^2 = I)
// ---------------------------------------------------------------------------
// `smem` is `volatile float*` (NEVER `__restrict__` to avoid nvcc 13 DSE across threads).
__device__ __forceinline__ float fwht256_cta(float v, volatile float* smem, int tid) {
#pragma unroll
    for (int stride = 1; stride <= 16; stride <<= 1) {
        float p = __shfl_xor_sync(0xffffffffu, v, stride);
        v = (tid & stride) ? (p - v) : (v + p);
    }
    smem[tid] = v;
    __syncthreads();
#pragma unroll
    for (int stride = 32; stride <= 128; stride <<= 1) {
        float p = smem[tid ^ stride];
        __syncthreads();
        v = (tid & stride) ? (p - v) : (v + p);
        smem[tid] = v;
        __syncthreads();
    }
    return v * 0.0625f;  // 1 / sqrt(256)
}

// Register-only 1-warp FWHT-256 (0 SMEM, 0 CTA barriers, 0 spills) for combine kernel
__device__ __forceinline__ void fwht256_warp_reg8(
    float& v0, float& v1, float& v2, float& v3,
    float& v4, float& v5, float& v6, float& v7, int lane)
{
    float a, b;
    a = v0; b = v1; v0 = a + b; v1 = a - b;
    a = v2; b = v3; v2 = a + b; v3 = a - b;
    a = v4; b = v5; v4 = a + b; v5 = a - b;
    a = v6; b = v7; v6 = a + b; v7 = a - b;

    a = v0; b = v2; v0 = a + b; v2 = a - b;
    a = v1; b = v3; v1 = a + b; v3 = a - b;
    a = v4; b = v6; v4 = a + b; v6 = a - b;
    a = v5; b = v7; v5 = a + b; v7 = a - b;

    a = v0; b = v4; v0 = a + b; v4 = a - b;
    a = v1; b = v5; v1 = a + b; v5 = a - b;
    a = v2; b = v6; v2 = a + b; v6 = a - b;
    a = v3; b = v7; v3 = a + b; v7 = a - b;

#pragma unroll
    for (int m = 1; m <= 16; m <<= 1) {
        const bool hi = (lane & m) != 0;
        float p0 = __shfl_xor_sync(0xffffffffu, v0, m); v0 = hi ? (p0 - v0) : (v0 + p0);
        float p1 = __shfl_xor_sync(0xffffffffu, v1, m); v1 = hi ? (p1 - v1) : (v1 + p1);
        float p2 = __shfl_xor_sync(0xffffffffu, v2, m); v2 = hi ? (p2 - v2) : (v2 + p2);
        float p3 = __shfl_xor_sync(0xffffffffu, v3, m); v3 = hi ? (p3 - v3) : (v3 + p3);
        float p4 = __shfl_xor_sync(0xffffffffu, v4, m); v4 = hi ? (p4 - v4) : (v4 + p4);
        float p5 = __shfl_xor_sync(0xffffffffu, v5, m); v5 = hi ? (p5 - v5) : (v5 + p5);
        float p6 = __shfl_xor_sync(0xffffffffu, v6, m); v6 = hi ? (p6 - v6) : (v6 + p6);
        float p7 = __shfl_xor_sync(0xffffffffu, v7, m); v7 = hi ? (p7 - v7) : (v7 + p7);
    }
    v0 *= 0.0625f; v1 *= 0.0625f; v2 *= 0.0625f; v3 *= 0.0625f;
    v4 *= 0.0625f; v5 *= 0.0625f; v6 *= 0.0625f; v7 *= 0.0625f;
}

// ---------------------------------------------------------------------------
// Trellis-KV L=12 Row Decoder -> XOR-swizzled BF16 SMEM (normal L2-cached __ldg)
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint4 decode_trellis256_half_warp(
    const uint32_t* __restrict__ code_u32,
    uint32_t side_word,
    const __half* __restrict__ s_lut,
    int lane)
{
    const uint32_t cur = __ldg(code_u32 + lane);
    const uint32_t prev_word = __shfl_up_sync(0xffffffffu, cur, 1);
    const uint32_t prev_byte = (lane == 0) ? (side_word & 0xFFu) : (prev_word >> 24);
    const uint16_t sc_bits = static_cast<uint16_t>((side_word >> 8) & 0xFFFFu);
    const float scale = __half2float(*reinterpret_cast<const __half*>(&sc_bits));

    const uint64_t win = (static_cast<uint64_t>(cur) << 8) | static_cast<uint64_t>(prev_byte);
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t st = static_cast<uint32_t>(win >> (4 * j)) & 0xFFFu;
        v[j] = __half2float(s_lut[st]) * scale;
    }
    uint4 out;
    out.x = pack_f2_bf16x2(v[0], v[1]);
    out.y = pack_f2_bf16x2(v[2], v[3]);
    out.z = pack_f2_bf16x2(v[4], v[5]);
    out.w = pack_f2_bf16x2(v[6], v[7]);
    return out;
}

__device__ __forceinline__ void decode_trellis_row_warp(
    const uint8_t* __restrict__ row_ptr,
    const __half* __restrict__ s_lut,
    uint4* s_nope_u4,   // [16 * 64] uint4
    uint4* s_rope_u4,   // [16 *  8] uint4
    int r,
    int lane,
    bool valid)
{
    const int swz = r & 7;
    if (!valid) {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        s_nope_u4[r * kNopeU4Stride + (lane ^ swz)] = z4;
        s_nope_u4[r * kNopeU4Stride + ((32 + lane) ^ swz)] = z4;
        if (lane < 8) {
            s_rope_u4[r * kRopeU4Stride + (lane ^ swz)] = z4;
        }
        return;
    }

    const uint32_t* wptr = reinterpret_cast<const uint32_t*>(row_ptr);
    uint32_t side0 = 0u, side1 = 0u;
    if (lane == 0) {
        uint2 sides = __ldg(reinterpret_cast<const uint2*>(row_ptr + 256));
        side0 = sides.x;
        side1 = sides.y;
    }
    side0 = __shfl_sync(0xffffffffu, side0, 0);
    side1 = __shfl_sync(0xffffffffu, side1, 0);

    s_nope_u4[r * kNopeU4Stride + (lane ^ swz)] =
        decode_trellis256_half_warp(wptr, side0, s_lut, lane);
    s_nope_u4[r * kNopeU4Stride + ((32 + lane) ^ swz)] =
        decode_trellis256_half_warp(wptr + 32, side1, s_lut, lane);

    if (lane < 8) {
        const uint4* rope4 = reinterpret_cast<const uint4*>(row_ptr + 272);
        s_rope_u4[r * kRopeU4Stride + (lane ^ swz)] = __ldg(rope4 + lane);
    }
}

// ---------------------------------------------------------------------------
// Static (< 48 KiB) & Dual-Half (bit-16 0x10000 split) SMEM Layouts
// ---------------------------------------------------------------------------

// NVFP4 H_LOCAL=8 (TP8): Q permanently pinned in 18 regs -> ONLY 20.5 KiB SMEM -> 4 CTAs/SM (752 CTAs/wave!)
struct alignas(128) CompactNvfp4H8Smem {
    uint4 kv_nope_u4[kTileKeys * kNopeU4Stride];  // 16,384 B (also stages Q prologue & FP32 epilogue!)
    uint4 kv_rope_u4[kTileKeys * kRopeU4Stride];  //  2,048 B
    float part_scores[4][kTileKeys][8];           //  2,048 B ([warp][key][head], XOR-swizzled -> 0 conflicts!)
    __half p_f16[8][kP16Stride];                  //    384 B
    float m_state[8];                             //     32 B
    float l_state[8];                             //     32 B
    float alpha_state[8];                         //     32 B
};  // 20,992 B (20.5 KiB)

// NVFP4 H_LOCAL=16 (TP4): 4 warps, non-aliasing 4-slot s_part -> 41.0 KiB SMEM (< 48 KiB) -> 2 CTAs/SM!
struct alignas(128) CompactNvfp4H16Smem {
    uint4 q_u4[16 * kQU4Stride];                  // 18,432 B
    uint4 kv_nope_u4[kTileKeys * kNopeU4Stride];  // 16,384 B
    uint4 kv_rope_u4[kTileKeys * kRopeU4Stride];  //  2,048 B
    float part_scores[4][16][kTileKeys];          //  4,096 B (non-aliasing!)
    __half p_f16[16][kP16Stride];                 //    768 B
    float m_state[16];                            //     64 B
    float l_state[16];                            //     64 B
    float alpha_state[16];                        //     64 B
};  // 41,984 B (41.0 KiB)

// Trellis-KV L=12 (H_LOCAL=8 or 16): BF16 + 8 KiB LUT, strictly < 48 KiB -> 2 CTAs/SM!
template <int H_LOCAL>
struct alignas(128) CompactTrellisSmem {
    uint4 q_u4[H_LOCAL * kQU4Stride];
    uint4 kv_nope_u4[kTileKeys * kNopeU4Stride];
    union {
        uint4 kv_rope_u4[kTileKeys * kRopeU4Stride];
        float part_scores[4][16][kTileKeys];
        float fwht_scratch[256];
    } u;
    __nv_bfloat16 p_bf16[16][kP16Stride];
    float m_state[16];
    float l_state[16];
    float alpha_state[16];
    __half lut[kTrellisLutSize];
};

static_assert(sizeof(CompactNvfp4H8Smem) <= 24576, "NVFP4 H=8 SMEM must fit 4 CTAs/SM (<= 24 KiB)");
static_assert(sizeof(CompactNvfp4H16Smem) < 49152, "NVFP4 H=16 SMEM must be < 48 KiB");
static_assert(sizeof(CompactTrellisSmem<16>) < 49152, "Trellis H=16 SMEM must be < 48 KiB");
static_assert(sizeof(CompactTrellisSmem<8>)  < 40960, "Trellis H=8 SMEM must be < 40 KiB");
static_assert(sizeof(CompactNvfp4H8Smem::kv_nope_u4) >= 8u * kLatentDim * sizeof(float),
              "H=8 epilogue staging must fit in kv_nope_u4");
static_assert((16 * kQU4Stride + kTileKeys * kNopeU4Stride) * sizeof(uint4) >= 16u * kLatentDim * sizeof(float),
              "H=16 epilogue staging must fit in q_u4 + kv_nope_u4");

template <KvFormat KV_FMT, int H_LOCAL, bool DUAL_HALF>
struct StaticSmemHolder {
    uint32_t unused_tag;
};

template <>
struct StaticSmemHolder<KvFormat::NVFP4_DS_MLA, 8, false> {
    CompactNvfp4H8Smem compact;
};

template <>
struct StaticSmemHolder<KvFormat::NVFP4_DS_MLA, 16, false> {
    CompactNvfp4H16Smem compact;
};

template <int H_LOCAL>
struct StaticSmemHolder<KvFormat::TRELLIS_KV_L12, H_LOCAL, false> {
    CompactTrellisSmem<H_LOCAL> compact;
};

// Dual-half (> 64 KiB) SM120 bit-16 (`0x10000`) ping-pong SMEM accessor over dynamic SMEM
struct DualHalfSmemView {
    uint4* q_u4;                  // [0x00000 .. 0x04800)  18,432 B
    __half* lut;                  // [0x04800 .. 0x06800)   8,192 B
    uint4* kv_nope_stage[2];      // stage 0 in lower half [0x06800..), stage 1 at EXACT 0x10000!
    uint4* kv_rope_stage[2];      // stage 0 in lower half, stage 1 in upper half >= 0x10000!
    float (*part_scores)[16][16]; // [0x0B000 .. 0x0C000)   4,096 B
    float (*part_scores_h8)[16][8]; // aliases part_scores (2,048 B)
    float* fwht_scratch;          // aliases part_scores (1,024 B)
    __half (*p_f16)[kP16Stride];
    __nv_bfloat16 (*p_bf16)[kP16Stride];
    float* m_state;
    float* l_state;
    float* alpha_state;
};

__device__ __forceinline__ DualHalfSmemView bind_dual_half_smem(uint8_t* base) {
    DualHalfSmemView v{};
    v.q_u4             = reinterpret_cast<uint4*>(base + 0x00000u);
    v.lut              = reinterpret_cast<__half*>(base + 0x04800u);
    v.kv_nope_stage[0] = reinterpret_cast<uint4*>(base + 0x06800u);
    v.kv_rope_stage[0] = reinterpret_cast<uint4*>(base + 0x0A800u);
    v.part_scores      = reinterpret_cast<float (*)[16][16]>(base + 0x0B000u);
    v.part_scores_h8   = reinterpret_cast<float (*)[16][8]>(base + 0x0B000u);
    v.fwht_scratch     = reinterpret_cast<float*>(base + 0x0B000u);
    v.p_f16            = reinterpret_cast<__half (*)[kP16Stride]>(base + 0x0C000u);
    v.p_bf16           = reinterpret_cast<__nv_bfloat16 (*)[kP16Stride]>(base + 0x0C000u);
    v.m_state          = reinterpret_cast<float*>(base + 0x0C300u);
    v.l_state          = reinterpret_cast<float*>(base + 0x0C340u);
    v.alpha_state      = reinterpret_cast<float*>(base + 0x0C380u);
    v.kv_nope_stage[1] = reinterpret_cast<uint4*>(base + kSm120DualHalfOffset);
    v.kv_rope_stage[1] = reinterpret_cast<uint4*>(base + kSm120DualHalfOffset + 0x04000u);
    return v;
}

constexpr size_t kDualHalfSmemBytes = kSm120DualHalfOffset + 18432u;  // 83,968 B (82.0 KiB <= 99 KiB)
static_assert(0x0B000u >= 16u * kLatentDim * sizeof(float),
              "DualHalfSmemView epilogue staging [0..32768) must not overlap state");

// ---------------------------------------------------------------------------
// Kernel 1: Single-Launch Fused Cycle-1 Dual-Bank Sparse MLA Decode
// ---------------------------------------------------------------------------
// Grid:  (num_tokens, num_splits, 1)
// Block: 128 threads (4 warps) for NVFP4; 256 threads (8 warps) for Trellis-KV
template <
    KvFormat KV_FMT,
    Nvfp4Layout NVFP4_LAYOUT,
    int H_LOCAL,
    bool WRITE_FINAL,
    bool DUAL_HALF_SMEM,
    bool HAS_WINDOW = false>
__global__ void __launch_bounds__(
    (KV_FMT == KvFormat::NVFP4_DS_MLA) ? kThreadsNvfp4 : kThreadsTrellis,
    DUAL_HALF_SMEM ? 1 : ((KV_FMT == KvFormat::NVFP4_DS_MLA && H_LOCAL == 8) ? 4 : 2))
k_glm54_dualbank_mla_sm120(
    const __nv_bfloat16* __restrict__ q_ptr,
    int64_t q_stride_tok,
    int64_t q_stride_head,
    const uint8_t* __restrict__ prefix_kv_cache,
    int64_t prefix_kv_row_stride,
    const int32_t* __restrict__ prefix_logical_topk,
    int64_t prefix_topk_stride,
    int32_t prefix_topk_len,
    const int32_t* __restrict__ prefix_block_table,
    int64_t prefix_bt_stride,
    int32_t prefix_max_blocks,
    const uint8_t* __restrict__ window_kv_cache,
    int64_t window_kv_row_stride,
    const int32_t* __restrict__ seq_pos_1d,
    int32_t window_size,
    const int32_t* __restrict__ window_block_table,
    int64_t window_bt_stride,
    int32_t window_max_blocks,
    const int32_t* __restrict__ req_ids,
    const __half* __restrict__ trellis_lut,
    const void* __restrict__ prefix_tmap_desc,
    __nv_bfloat16* __restrict__ out_bf16,
    int64_t out_stride_tok,
    int64_t out_stride_head,
    float* __restrict__ partial_o,
    float* __restrict__ partial_lse,
    int32_t num_tokens,
    int32_t num_splits,
    int32_t page_shift,
    int64_t prefix_block_stride_rows,
    int64_t window_block_stride_rows,
    float sm_scale,
    float nvfp4_latent_global_scale)
{
    static_assert(H_LOCAL == 8 || H_LOCAL == 16, "H_LOCAL must be 16 (TP4) or 8 (TP8)");

    __shared__ StaticSmemHolder<KV_FMT, H_LOCAL, DUAL_HALF_SMEM> s_holder;
    extern __shared__ __align__(128) uint8_t s_dyn_raw[];

    const int tok = static_cast<int>(blockIdx.x);
    const int split_id = static_cast<int>(blockIdx.y);
    if (tok >= num_tokens) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp  = lane >> 2;
    const int c0   = (lane & 3) * 2;

    const int32_t req = __ldg(req_ids + tok);
    const int32_t pos_1d = (HAS_WINDOW && seq_pos_1d != nullptr) ? __ldg(seq_pos_1d + tok) : -1;
    const int32_t page_mask = (1 << page_shift) - 1;

    const int32_t* pfx_ids = (prefix_topk_len > 0 && prefix_logical_topk != nullptr)
                                 ? (prefix_logical_topk + static_cast<int64_t>(tok) * prefix_topk_stride)
                                 : nullptr;
    const int32_t* pfx_bt  = (prefix_topk_len > 0 && prefix_block_table != nullptr)
                                 ? (prefix_block_table + static_cast<int64_t>(req) * prefix_bt_stride)
                                 : nullptr;
    const int32_t* win_bt  = (HAS_WINDOW && window_block_table != nullptr && window_kv_cache != nullptr)
                                 ? (window_block_table + static_cast<int64_t>(req) * window_bt_stride)
                                 : nullptr;

    const int32_t total_keys  = prefix_topk_len + (HAS_WINDOW ? window_size : 0);
    const int32_t total_tiles = (total_keys + kTileKeys - 1) / kTileKeys;
    const float sm_scale_log2e = sm_scale * kLog2E;

    // =========================================================================
    // PATH A: NVFP4 DS-MLA — Native FP16 End-to-End Fast Path (4 warps / 128t)
    // =========================================================================
    if constexpr (KV_FMT == KvFormat::NVFP4_DS_MLA) {
        constexpr int kScaleOff = (NVFP4_LAYOUT == Nvfp4Layout::UPSTREAM_ROPE256_SCALE320) ? 320 : 256;
        constexpr int kRopeOff  = (NVFP4_LAYOUT == Nvfp4Layout::UPSTREAM_ROPE256_SCALE320) ? 256 : 288;
        // For UPSTREAM default (1.0f), fold custom gscale into Q_nope + epilogue inv_l ONLY if needed;
        // for LOCAL (0.015625f), apply gscale directly in FP16 scale decode for full dynamic range!
        constexpr bool kApplyGscaleInDequant = (NVFP4_LAYOUT == Nvfp4Layout::LOCAL_SCALE256_ROPE288);
        const float q_nope_scale = kApplyGscaleInDequant ? 1.0f : nvfp4_latent_global_scale;
        const float o_out_scale  = kApplyGscaleInDequant ? 1.0f : nvfp4_latent_global_scale;
        const __half gscale_h    = __float2half_rn(nvfp4_latent_global_scale);

        uint4* s_q_u4 = nullptr;
        uint4* s_kv_nope0;
        uint4* s_kv_nope1;
        uint4* s_kv_rope0;
        uint4* s_kv_rope1;
        float (*s_part_h8)[16][8]   = nullptr;
        float (*s_part_h16)[16][16] = nullptr;
        __half (*s_p_f16)[kP16Stride];
        float* s_m;
        float* s_l;
        float* s_alpha;

        if constexpr (DUAL_HALF_SMEM) {
            DualHalfSmemView v = bind_dual_half_smem(s_dyn_raw);
            s_q_u4         = v.q_u4;
            s_kv_nope0     = v.kv_nope_stage[0];
            s_kv_nope1     = v.kv_nope_stage[1];
            s_kv_rope0     = v.kv_rope_stage[0];
            s_kv_rope1     = v.kv_rope_stage[1];
            s_part_h8      = v.part_scores_h8;
            s_part_h16     = v.part_scores;
            s_p_f16        = v.p_f16;
            s_m            = v.m_state;
            s_l            = v.l_state;
            s_alpha        = v.alpha_state;
        } else if constexpr (H_LOCAL == 8) {
            auto& sc       = s_holder.compact;
            s_q_u4         = sc.kv_nope_u4;  // Temporary prologue staging only!
            s_kv_nope0     = sc.kv_nope_u4;
            s_kv_nope1     = sc.kv_nope_u4;
            s_kv_rope0     = sc.kv_rope_u4;
            s_kv_rope1     = sc.kv_rope_u4;
            s_part_h8      = sc.part_scores;
            s_p_f16        = sc.p_f16;
            s_m            = sc.m_state;
            s_l            = sc.l_state;
            s_alpha        = sc.alpha_state;
        } else {
            auto& sc       = s_holder.compact;
            s_q_u4         = sc.q_u4;
            s_kv_nope0     = sc.kv_nope_u4;
            s_kv_nope1     = sc.kv_nope_u4;
            s_kv_rope0     = sc.kv_rope_u4;
            s_kv_rope1     = sc.kv_rope_u4;
            s_part_h16     = sc.part_scores;
            s_p_f16        = sc.p_f16;
            s_m            = sc.m_state;
            s_l            = sc.l_state;
            s_alpha        = sc.alpha_state;
        }

        if (tid < H_LOCAL) {
            s_m[tid]     = kNegInf;
            s_l[tid]     = 0.0f;
            s_alpha[tid] = 0.0f;
        }

        // Q-Prologue: BF16 -> FP16 ONCE
        for (int idx = tid; idx < H_LOCAL * kQU4Stride; idx += kThreadsNvfp4) {
            const int h = idx / kQU4Stride;
            const int c = idx - h * kQU4Stride;
            const uint4* qh4 = reinterpret_cast<const uint4*>(
                q_ptr + static_cast<int64_t>(tok) * q_stride_tok
                      + static_cast<int64_t>(h) * q_stride_head);
            const float qsc = (c < kNopeU4Stride) ? q_nope_scale : 1.0f;
            s_q_u4[h * kQU4Stride + (c ^ (h & 7))] = cvt_bf16x8_to_f16x8(__ldg(qh4 + c), qsc);
        }
        __syncthreads();

        // For H_LOCAL == 8: pin ALL of Q [8, 576] permanently in 18 registers `qb[9][2]`!
        const int q_h     = lane & 7;
        const int q_c_off = (lane >> 3) & 1;
        uint32_t qb[H_LOCAL == 8 ? 9 : 1][2];
        if constexpr (H_LOCAL == 8) {
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int u4_base = warp * 16 + ks * 2;
                ldmatrix_x2(qb[ks][0], qb[ks][1],
                            smem_u32(&s_q_u4[q_h * kQU4Stride + ((u4_base + q_c_off) ^ (q_h & 7))]));
            }
            {
                const int rope_u4 = warp * 2;
                ldmatrix_x2(qb[8][0], qb[8][1],
                            smem_u32(&s_q_u4[q_h * kQU4Stride + ((64 + rope_u4 + q_c_off) ^ (q_h & 7))]));
            }
            __syncthreads();  // Done with s_q_u4 staging forever!
        }

        const int sf_idx = (NVFP4_LAYOUT == Nvfp4Layout::UPSTREAM_ROPE256_SCALE320)
                               ? (8 * (lane & 3) + (lane >> 2))
                               : lane;
        const int qw    = lane >> 3;  // 0..3 quarter-warp (each owns 1 RoPE row!)
        const int qlane = lane & 7;   // 0..7 (8 RoPE bytes/lane -> 64 dims!)
        const uint32_t pfx_blk_stride_u32 = static_cast<uint32_t>(prefix_block_stride_rows);
        const uint32_t pfx_row_stride_u32 = static_cast<uint32_t>(prefix_kv_row_stride);
        const uint32_t win_blk_stride_u32 = static_cast<uint32_t>(window_block_stride_rows);
        const uint32_t win_row_stride_u32 = static_cast<uint32_t>(window_kv_row_stride);

        constexpr int kOAccTiles = (H_LOCAL == 8) ? 8 : 16;
        float o_acc[kOAccTiles][4];
#pragma unroll
        for (int nt = 0; nt < kOAccTiles; ++nt) {
            o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f;
            o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
        }

        // Precompute ldmatrix row/col coordinates
        const int k_r     = ((lane >> 3) & 1) * 8 + (lane & 7);
        const int k_c_off = (lane >> 4) & 1;
        const int vt_r     = ((lane >> 4) & 1) * 8 + (lane & 7);
        const int vt_c_off = (lane >> 3) & 1;
        const int k_r0_16 = lane & 7;
        const int k_r1_16 = 8 + (lane & 7);
        const int vr_16   = lane & 15;

        // 3-phase split key resolution helpers (zero pointer-chase stalls!)
        auto load_logical_idx = [&](int32_t t) -> int32_t {
            if (lane >= kTileKeys) return -1;
            const int32_t gk = t * kTileKeys + lane;
            if constexpr (!HAS_WINDOW) {
                return (gk < prefix_topk_len && pfx_ids != nullptr) ? __ldg(pfx_ids + gk) : -1;
            } else {
                if (gk >= total_keys) return -1;
                if (gk < prefix_topk_len) return (pfx_ids != nullptr) ? __ldg(pfx_ids + gk) : -1;
                return pos_1d - (gk - prefix_topk_len);
            }
        };

        auto load_phys_page = [&](int32_t t, int32_t li) -> int32_t {
            if (lane >= kTileKeys || li < 0) return -1;
            const int32_t lp = li >> page_shift;
            if constexpr (!HAS_WINDOW) {
                return (pfx_bt != nullptr && lp < prefix_max_blocks) ? __ldg(pfx_bt + lp) : -1;
            } else {
                const int32_t gk = t * kTileKeys + lane;
                if (gk < prefix_topk_len)
                    return (pfx_bt != nullptr && lp < prefix_max_blocks) ? __ldg(pfx_bt + lp) : -1;
                return (win_bt != nullptr && lp < window_max_blocks) ? __ldg(win_bt + lp) : -1;
            }
        };

        auto issue_kv_loads = [&](int32_t t, int32_t li, int32_t pp, uint32_t vmask,
                                  uint2 p[4], uint8_t sc[4], uint2& rp) {
            const uint32_t off = static_cast<uint32_t>(li & page_mask);
            // Optional single-row UTMAPF.L2.2D prefetch of next tile's prefix row into L2
            if (prefix_tmap_desc != nullptr && pfx_ids != nullptr && pfx_bt != nullptr &&
                warp == 0 && lane == 0 && ((t + num_splits) * kTileKeys) < prefix_topk_len) {
                const int32_t nxt_idx = __ldg(pfx_ids + (t + num_splits) * kTileKeys);
                if (nxt_idx >= 0) {
                    const int32_t lp = nxt_idx >> page_shift;
                    if (lp < prefix_max_blocks) {
                        const int32_t npp = __ldg(pfx_bt + lp);
                        if (npp >= 0) {
                            const int32_t pr = static_cast<int32_t>(
                                static_cast<int64_t>(npp) * prefix_block_stride_rows + (nxt_idx & page_mask));
                            prefetch_utmapf_l2_2d(prefix_tmap_desc, 0, pr);
                        }
                    }
                }
            }

            if constexpr (!HAS_WINDOW) {
                const uint32_t prow = static_cast<uint32_t>(pp) * pfx_blk_stride_u32 + off;
                const uint32_t pr0 = __shfl_sync(0xffffffffu, prow, warp * 4 + 0);
                const uint32_t pr1 = __shfl_sync(0xffffffffu, prow, warp * 4 + 1);
                const uint32_t pr2 = __shfl_sync(0xffffffffu, prow, warp * 4 + 2);
                const uint32_t pr3 = __shfl_sync(0xffffffffu, prow, warp * 4 + 3);
                const uint32_t prp = __shfl_sync(0xffffffffu, prow, warp * 4 + qw);

                const uint8_t* r0 = prefix_kv_cache + static_cast<uint64_t>(pr0) * pfx_row_stride_u32;
                const uint8_t* r1 = prefix_kv_cache + static_cast<uint64_t>(pr1) * pfx_row_stride_u32;
                const uint8_t* r2 = prefix_kv_cache + static_cast<uint64_t>(pr2) * pfx_row_stride_u32;
                const uint8_t* r3 = prefix_kv_cache + static_cast<uint64_t>(pr3) * pfx_row_stride_u32;
                const uint8_t* rr = prefix_kv_cache + static_cast<uint64_t>(prp) * pfx_row_stride_u32;

                const bool v0 = ((vmask >> (warp * 4 + 0)) & 1u) != 0u;
                const bool v1 = ((vmask >> (warp * 4 + 1)) & 1u) != 0u;
                const bool v2 = ((vmask >> (warp * 4 + 2)) & 1u) != 0u;
                const bool v3 = ((vmask >> (warp * 4 + 3)) & 1u) != 0u;
                const bool vr = ((vmask >> (warp * 4 + qw)) & 1u) != 0u;

                p[0]  = v0 ? __ldg(reinterpret_cast<const uint2*>(r0) + lane) : make_uint2(0u, 0u);
                sc[0] = v0 ? __ldg(r0 + kScaleOff + sf_idx) : 0u;
                p[1]  = v1 ? __ldg(reinterpret_cast<const uint2*>(r1) + lane) : make_uint2(0u, 0u);
                sc[1] = v1 ? __ldg(r1 + kScaleOff + sf_idx) : 0u;
                p[2]  = v2 ? __ldg(reinterpret_cast<const uint2*>(r2) + lane) : make_uint2(0u, 0u);
                sc[2] = v2 ? __ldg(r2 + kScaleOff + sf_idx) : 0u;
                p[3]  = v3 ? __ldg(reinterpret_cast<const uint2*>(r3) + lane) : make_uint2(0u, 0u);
                sc[3] = v3 ? __ldg(r3 + kScaleOff + sf_idx) : 0u;
                rp    = vr ? __ldg(reinterpret_cast<const uint2*>(rr + kRopeOff) + qlane) : make_uint2(0u, 0u);
            } else {
                const int32_t base_k = t * kTileKeys;
                const bool all_p = (base_k + kTileKeys <= prefix_topk_len);
                const bool all_w = (base_k >= prefix_topk_len);
                if (all_p || all_w) {
                    const uint8_t* base_kv = all_p ? prefix_kv_cache : window_kv_cache;
                    const uint32_t bstr    = all_p ? pfx_blk_stride_u32 : win_blk_stride_u32;
                    const uint32_t rstr    = all_p ? pfx_row_stride_u32 : win_row_stride_u32;
                    const uint32_t prow    = static_cast<uint32_t>(pp) * bstr + off;

                    const uint32_t pr0 = __shfl_sync(0xffffffffu, prow, warp * 4 + 0);
                    const uint32_t pr1 = __shfl_sync(0xffffffffu, prow, warp * 4 + 1);
                    const uint32_t pr2 = __shfl_sync(0xffffffffu, prow, warp * 4 + 2);
                    const uint32_t pr3 = __shfl_sync(0xffffffffu, prow, warp * 4 + 3);
                    const uint32_t prp = __shfl_sync(0xffffffffu, prow, warp * 4 + qw);

                    const uint8_t* r0 = base_kv + static_cast<uint64_t>(pr0) * rstr;
                    const uint8_t* r1 = base_kv + static_cast<uint64_t>(pr1) * rstr;
                    const uint8_t* r2 = base_kv + static_cast<uint64_t>(pr2) * rstr;
                    const uint8_t* r3 = base_kv + static_cast<uint64_t>(pr3) * rstr;
                    const uint8_t* rr = base_kv + static_cast<uint64_t>(prp) * rstr;

                    const bool v0 = ((vmask >> (warp * 4 + 0)) & 1u) != 0u;
                    const bool v1 = ((vmask >> (warp * 4 + 1)) & 1u) != 0u;
                    const bool v2 = ((vmask >> (warp * 4 + 2)) & 1u) != 0u;
                    const bool v3 = ((vmask >> (warp * 4 + 3)) & 1u) != 0u;
                    const bool vr = ((vmask >> (warp * 4 + qw)) & 1u) != 0u;

                    p[0]  = v0 ? __ldg(reinterpret_cast<const uint2*>(r0) + lane) : make_uint2(0u, 0u);
                    sc[0] = v0 ? __ldg(r0 + kScaleOff + sf_idx) : 0u;
                    p[1]  = v1 ? __ldg(reinterpret_cast<const uint2*>(r1) + lane) : make_uint2(0u, 0u);
                    sc[1] = v1 ? __ldg(r1 + kScaleOff + sf_idx) : 0u;
                    p[2]  = v2 ? __ldg(reinterpret_cast<const uint2*>(r2) + lane) : make_uint2(0u, 0u);
                    sc[2] = v2 ? __ldg(r2 + kScaleOff + sf_idx) : 0u;
                    p[3]  = v3 ? __ldg(reinterpret_cast<const uint2*>(r3) + lane) : make_uint2(0u, 0u);
                    sc[3] = v3 ? __ldg(r3 + kScaleOff + sf_idx) : 0u;
                    rp    = vr ? __ldg(reinterpret_cast<const uint2*>(rr + kRopeOff) + qlane) : make_uint2(0u, 0u);
                } else {
                    const bool is_p = (base_k + lane < prefix_topk_len);
                    const uint8_t* ptr = nullptr;
                    if (pp >= 0) {
                        if (is_p) ptr = prefix_kv_cache + (static_cast<int64_t>(pp) * prefix_block_stride_rows + off) * prefix_kv_row_stride;
                        else      ptr = window_kv_cache + (static_cast<int64_t>(pp) * window_block_stride_rows + off) * window_kv_row_stride;
                    }
                    const uintptr_t pu = reinterpret_cast<uintptr_t>(ptr);
                    const uint8_t* r0 = reinterpret_cast<const uint8_t*>(__shfl_sync(0xffffffffu, pu, warp * 4 + 0));
                    const uint8_t* r1 = reinterpret_cast<const uint8_t*>(__shfl_sync(0xffffffffu, pu, warp * 4 + 1));
                    const uint8_t* r2 = reinterpret_cast<const uint8_t*>(__shfl_sync(0xffffffffu, pu, warp * 4 + 2));
                    const uint8_t* r3 = reinterpret_cast<const uint8_t*>(__shfl_sync(0xffffffffu, pu, warp * 4 + 3));
                    const uint8_t* rr = reinterpret_cast<const uint8_t*>(__shfl_sync(0xffffffffu, pu, warp * 4 + qw));

                    const bool v0 = ((vmask >> (warp * 4 + 0)) & 1u) != 0u;
                    const bool v1 = ((vmask >> (warp * 4 + 1)) & 1u) != 0u;
                    const bool v2 = ((vmask >> (warp * 4 + 2)) & 1u) != 0u;
                    const bool v3 = ((vmask >> (warp * 4 + 3)) & 1u) != 0u;
                    const bool vr = ((vmask >> (warp * 4 + qw)) & 1u) != 0u;

                    p[0]  = v0 ? __ldg(reinterpret_cast<const uint2*>(r0) + lane) : make_uint2(0u, 0u);
                    sc[0] = v0 ? __ldg(r0 + kScaleOff + sf_idx) : 0u;
                    p[1]  = v1 ? __ldg(reinterpret_cast<const uint2*>(r1) + lane) : make_uint2(0u, 0u);
                    sc[1] = v1 ? __ldg(r1 + kScaleOff + sf_idx) : 0u;
                    p[2]  = v2 ? __ldg(reinterpret_cast<const uint2*>(r2) + lane) : make_uint2(0u, 0u);
                    sc[2] = v2 ? __ldg(r2 + kScaleOff + sf_idx) : 0u;
                    p[3]  = v3 ? __ldg(reinterpret_cast<const uint2*>(r3) + lane) : make_uint2(0u, 0u);
                    sc[3] = v3 ? __ldg(r3 + kScaleOff + sf_idx) : 0u;
                    rp    = vr ? __ldg(reinterpret_cast<const uint2*>(rr + kRopeOff) + qlane) : make_uint2(0u, 0u);
                }
            }
        };

        // Prologue: advance past any initial empty tiles and issue 1st tile's KV loads
        int32_t tile_idx = split_id;
        uint32_t cur_vmask = 0u;
        uint2 cur_p[4];
        uint8_t cur_sc[4];
        uint2 cur_rp{};
        while (tile_idx < total_tiles) {
            const int32_t li = load_logical_idx(tile_idx);
            const int32_t pp = load_phys_page(tile_idx, li);
            cur_vmask = __ballot_sync(0xffffffffu, pp >= 0);
            if (cur_vmask != 0u) {
                issue_kv_loads(tile_idx, li, pp, cur_vmask, cur_p, cur_sc, cur_rp);
                break;
            }
            tile_idx += num_splits;
        }

        // Main unified dual-bank online softmax loop (ONLY 4 barriers/tile, 3-phase split prefetch!)
        int stage_iter = 0;
        while (tile_idx < total_tiles) {
            const bool use_upper = DUAL_HALF_SMEM && ((stage_iter & 1) != 0);
            uint4* s_nope = use_upper ? s_kv_nope1 : s_kv_nope0;
            uint4* s_rope = use_upper ? s_kv_rope1 : s_kv_rope0;

            // 4a. Branchless, 0-bank-conflict FP16 dequant -> s_nope & s_rope
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                dequant_nvfp4_nope_f16_cf<kApplyGscaleInDequant>(
                    cur_p[s], cur_sc[s], gscale_h, s_nope, warp * 4 + s, lane);
            }
            {
                const int rp_r = warp * 4 + qw;
                uint4 ro;
                cvt_e4m3x4_f16x2x2(ro.x, ro.y, cur_rp.x);
                cvt_e4m3x4_f16x2x2(ro.z, ro.w, cur_rp.y);
                s_rope[rp_r * kRopeU4Stride + (qlane ^ (rp_r & 7))] = ro;
            }
            __syncthreads();  // Barrier #1: dequant -> QK^T

            // Prefetch Phase 1: logical_idx for next tile (overlaps with QK^T!)
            int32_t nxt_tile = tile_idx + num_splits;
            int32_t nxt_li = (nxt_tile < total_tiles) ? load_logical_idx(nxt_tile) : -1;

            // 4b. QK^T via native HMMA.16816.F32.F16
            if constexpr (H_LOCAL == 8) {
                // Transposed S^T = K @ Q^T (M=16 keys, N=8 heads, K=576): 9 HMMAs/warp, Q pinned in qb[0..8]!
                float st0 = 0.0f, st1 = 0.0f, st2 = 0.0f, st3 = 0.0f;
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const int u4_base = warp * 16 + ks * 2;
                    uint32_t ka0, ka1, ka2, ka3;
                    ldmatrix_x4(ka0, ka1, ka2, ka3,
                                smem_u32(&s_nope[k_r * kNopeU4Stride + ((u4_base + k_c_off) ^ (k_r & 7))]));
                    mma_m16n8k16_f16(st0, st1, st2, st3, ka0, ka1, ka2, ka3, qb[ks][0], qb[ks][1]);
                }
                {
                    const int rope_u4 = warp * 2;
                    uint32_t ka0, ka1, ka2, ka3;
                    ldmatrix_x4(ka0, ka1, ka2, ka3,
                                smem_u32(&s_rope[k_r * kRopeU4Stride + ((rope_u4 + k_c_off) ^ (k_r & 7))]));
                    mma_m16n8k16_f16(st0, st1, st2, st3, ka0, ka1, ka2, ka3, qb[8][0], qb[8][1]);
                }
                // 0-bank-conflict STS.64 into non-aliasing s_part_h8[warp][key][head]
                const int pc0 = c0 ^ (((grp >> 2) & 3) * 2);
                const int pc1 = c0 ^ ((((grp + 8) >> 2) & 3) * 2);
                *reinterpret_cast<float2*>(&s_part_h8[warp][grp][pc0])     = make_float2(st0, st1);
                *reinterpret_cast<float2*>(&s_part_h8[warp][grp + 8][pc1]) = make_float2(st2, st3);
            } else {
                // Direct S = Q @ K^T (M=16 heads, N=8 keys x2, K=576): 18 HMMAs/warp (exact 2x of H=8!)
                float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
                float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const int u4_base = warp * 16 + ks * 2;
                    uint32_t a0, a1, a2, a3, b0, b1;
                    ldmatrix_x4(a0, a1, a2, a3,
                                smem_u32(&s_q_u4[k_r * kQU4Stride + ((u4_base + k_c_off) ^ (k_r & 7))]));
                    ldmatrix_x2(b0, b1,
                                smem_u32(&s_nope[k_r0_16 * kNopeU4Stride + ((u4_base + q_c_off) ^ (k_r0_16 & 7))]));
                    mma_m16n8k16_f16(s0_0, s0_1, s0_2, s0_3, a0, a1, a2, a3, b0, b1);
                    ldmatrix_x2(b0, b1,
                                smem_u32(&s_nope[k_r1_16 * kNopeU4Stride + ((u4_base + q_c_off) ^ (k_r1_16 & 7))]));
                    mma_m16n8k16_f16(s1_0, s1_1, s1_2, s1_3, a0, a1, a2, a3, b0, b1);
                }
                {
                    const int rope_u4 = warp * 2;
                    uint32_t a0, a1, a2, a3, b0, b1;
                    ldmatrix_x4(a0, a1, a2, a3,
                                smem_u32(&s_q_u4[k_r * kQU4Stride + ((64 + rope_u4 + k_c_off) ^ (k_r & 7))]));
                    ldmatrix_x2(b0, b1,
                                smem_u32(&s_rope[k_r0_16 * kRopeU4Stride + ((rope_u4 + q_c_off) ^ (k_r0_16 & 7))]));
                    mma_m16n8k16_f16(s0_0, s0_1, s0_2, s0_3, a0, a1, a2, a3, b0, b1);
                    ldmatrix_x2(b0, b1,
                                smem_u32(&s_rope[k_r1_16 * kRopeU4Stride + ((rope_u4 + q_c_off) ^ (k_r1_16 & 7))]));
                    mma_m16n8k16_f16(s1_0, s1_1, s1_2, s1_3, a0, a1, a2, a3, b0, b1);
                }
                // Non-aliasing 4-warp store (0 extra barriers!)
                s_part_h16[warp][grp][c0 + 0]         = s0_0;
                s_part_h16[warp][grp][c0 + 1]         = s0_1;
                s_part_h16[warp][grp + 8][c0 + 0]     = s0_2;
                s_part_h16[warp][grp + 8][c0 + 1]     = s0_3;
                s_part_h16[warp][grp][8 + c0 + 0]     = s1_0;
                s_part_h16[warp][grp][8 + c0 + 1]     = s1_1;
                s_part_h16[warp][grp + 8][8 + c0 + 0] = s1_2;
                s_part_h16[warp][grp + 8][8 + c0 + 1] = s1_3;
            }
            __syncthreads();  // Barrier #2: QK^T -> Softmax

            // Prefetch Phase 2: phys_page for next tile (overlaps with Softmax!)
            int32_t nxt_pp = (nxt_tile < total_tiles) ? load_phys_page(nxt_tile, nxt_li) : -1;

            // 4c. Online Softmax (100% active threads across all 4 warps, 0 MATCH.ANY!)
            constexpr int kSoftmaxPasses = (H_LOCAL == 8) ? 1 : 2;
#pragma unroll
            for (int hp = 0; hp < kSoftmaxPasses; ++hp) {
                const int h = hp * 8 + (tid >> 4);
                const int k = tid & 15;
                const bool k_valid = ((cur_vmask >> k) & 1u) != 0u;
                float raw_s;
                if constexpr (H_LOCAL == 8) {
                    const int ph = h ^ (((k >> 2) & 3) * 2);
                    raw_s = (s_part_h8[0][k][ph] + s_part_h8[1][k][ph]) +
                            (s_part_h8[2][k][ph] + s_part_h8[3][k][ph]);
                } else {
                    raw_s = (s_part_h16[0][h][k] + s_part_h16[1][h][k]) +
                            (s_part_h16[2][h][k] + s_part_h16[3][h][k]);
                }
                const float s_log2 = k_valid ? (raw_s * sm_scale_log2e) : kNegInf;
                float tmax = s_log2;
#pragma unroll
                for (int off = 8; off >= 1; off >>= 1) {
                    tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, off));
                }
                const float m_prev = s_m[h];
                const float l_prev = s_l[h];
                const float m_new  = fmaxf(m_prev, tmax);
                const float alpha  = (l_prev > 0.0f) ? ex2_ftz(m_prev - m_new) : 0.0f;
                const float p_val  = ex2_ftz(k_valid ? (s_log2 - m_new) : kEx2EarlyMask);
                float tsum = p_val;
#pragma unroll
                for (int off = 8; off >= 1; off >>= 1) {
                    tsum += __shfl_xor_sync(0xffffffffu, tsum, off);
                }
                if (k == 0) {
                    s_m[h]     = m_new;
                    s_l[h]     = l_prev * alpha + tsum;
                    s_alpha[h] = alpha;
                }
                s_p_f16[h][k] = __float2half_rn(p_val);
            }
            __syncthreads();  // Barrier #3: Softmax -> PV

            // Prefetch Phase 3: skip any empty tiles, then issue KV loads for next tile BEFORE PV!
            tile_idx = nxt_tile;
            cur_vmask = __ballot_sync(0xffffffffu, nxt_pp >= 0);
            if (tile_idx < total_tiles && cur_vmask == 0u) {
                tile_idx += num_splits;
                while (tile_idx < total_tiles) {
                    nxt_li = load_logical_idx(tile_idx);
                    nxt_pp = load_phys_page(tile_idx, nxt_li);
                    cur_vmask = __ballot_sync(0xffffffffu, nxt_pp >= 0);
                    if (cur_vmask != 0u) break;
                    tile_idx += num_splits;
                }
            }
            if (tile_idx < total_tiles) {
                issue_kv_loads(tile_idx, nxt_li, nxt_pp, cur_vmask, cur_p, cur_sc, cur_rp);
            }

            // 4d. Rescale O accumulators and run PV via native HMMA.16816.F32.F16 (overlaps w/ next KV loads!)
            if constexpr (H_LOCAL == 8) {
                const float alpha_h0 = s_alpha[c0 + 0];
                const float alpha_h1 = s_alpha[c0 + 1];
#pragma unroll
                for (int mt = 0; mt < 8; ++mt) {
                    o_acc[mt][0] *= alpha_h0; o_acc[mt][1] *= alpha_h1;
                    o_acc[mt][2] *= alpha_h0; o_acc[mt][3] *= alpha_h1;
                }
                uint32_t pb0, pb1;
                ldmatrix_x2(pb0, pb1, smem_u32(&s_p_f16[q_h][q_c_off * 8]));
#pragma unroll
                for (int mt = 0; mt < 8; ++mt) {
                    const int v_u4 = warp * 16 + mt * 2 + vt_c_off;
                    uint32_t va0, va1, va2, va3;
                    ldmatrix_x4_trans(va0, va1, va2, va3,
                                      smem_u32(&s_nope[vt_r * kNopeU4Stride + (v_u4 ^ (vt_r & 7))]));
                    mma_m16n8k16_f16(o_acc[mt][0], o_acc[mt][1], o_acc[mt][2], o_acc[mt][3],
                                     va0, va1, va2, va3, pb0, pb1);
                }
            } else {
                const float alpha0 = s_alpha[grp];
                const float alpha1 = s_alpha[grp + 8];
#pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    o_acc[nt][0] *= alpha0; o_acc[nt][1] *= alpha0;
                    o_acc[nt][2] *= alpha1; o_acc[nt][3] *= alpha1;
                }
                uint32_t pa0, pa1, pa2, pa3;
                ldmatrix_x4(pa0, pa1, pa2, pa3, smem_u32(&s_p_f16[k_r][k_c_off * 8]));
#pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    const int v_u4 = warp * 16 + nt;
                    uint32_t vb0, vb1;
                    ldmatrix_x2_trans(vb0, vb1,
                                      smem_u32(&s_nope[vr_16 * kNopeU4Stride + (v_u4 ^ (vr_16 & 7))]));
                    mma_m16n8k16_f16(o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
                                     pa0, pa1, pa2, pa3, vb0, vb1);
                }
            }

            if constexpr (!DUAL_HALF_SMEM) {
                __syncthreads();  // Barrier #4: PV -> next dequant
            }
            ++stage_iter;
        }

        // 5. Epilogue: stage FP32 normalized outputs into dead SMEM, then coalesced BF16/FP32 store
        if constexpr (DUAL_HALF_SMEM) {
            __syncthreads();
        }
        float* s_out_f32 = reinterpret_cast<float*>((H_LOCAL == 8 && !DUAL_HALF_SMEM) ? s_kv_nope0 : s_q_u4);
        if constexpr (H_LOCAL == 8) {
            const float inv_l0 = (s_l[c0 + 0] > 0.0f) ? (o_out_scale / s_l[c0 + 0]) : 0.0f;
            const float inv_l1 = (s_l[c0 + 1] > 0.0f) ? (o_out_scale / s_l[c0 + 1]) : 0.0f;
#pragma unroll
            for (int mt = 0; mt < 8; ++mt) {
                const int d0 = warp * 128 + mt * 16 + grp;
                const int d1 = d0 + 8;
                s_out_f32[(c0 + 0) * kLatentDim + d0] = o_acc[mt][0] * inv_l0;
                s_out_f32[(c0 + 1) * kLatentDim + d0] = o_acc[mt][1] * inv_l1;
                s_out_f32[(c0 + 0) * kLatentDim + d1] = o_acc[mt][2] * inv_l0;
                s_out_f32[(c0 + 1) * kLatentDim + d1] = o_acc[mt][3] * inv_l1;
            }
        } else {
            const float inv_l0 = (s_l[grp]     > 0.0f) ? (o_out_scale / s_l[grp])     : 0.0f;
            const float inv_l1 = (s_l[grp + 8] > 0.0f) ? (o_out_scale / s_l[grp + 8]) : 0.0f;
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                const int d = warp * 128 + nt * 8 + c0;
                s_out_f32[grp * kLatentDim + d + 0]       = o_acc[nt][0] * inv_l0;
                s_out_f32[grp * kLatentDim + d + 1]       = o_acc[nt][1] * inv_l0;
                s_out_f32[(grp + 8) * kLatentDim + d + 0] = o_acc[nt][2] * inv_l1;
                s_out_f32[(grp + 8) * kLatentDim + d + 1] = o_acc[nt][3] * inv_l1;
            }
        }
        __syncthreads();

        if constexpr (WRITE_FINAL) {
            for (int h = 0; h < H_LOCAL; ++h) {
                __nv_bfloat16* dst_h = out_bf16 + static_cast<int64_t>(tok) * out_stride_tok
                                                + static_cast<int64_t>(h) * out_stride_head;
                const float4 f = reinterpret_cast<const float4*>(s_out_f32 + h * kLatentDim)[tid];
                reinterpret_cast<uint2*>(dst_h)[tid] = make_uint2(
                    pack_f2_bf16x2(f.x, f.y), pack_f2_bf16x2(f.z, f.w));
            }
        } else {
            const int64_t sp_row = static_cast<int64_t>(split_id) * num_tokens + tok;
            for (int h = 0; h < H_LOCAL; ++h) {
                float* po = partial_o + (sp_row * H_LOCAL + h) * kLatentDim;
                reinterpret_cast<float4*>(po)[tid] =
                    reinterpret_cast<const float4*>(s_out_f32 + h * kLatentDim)[tid];
                if (tid == 0) {
                    const float l = s_l[h];
                    partial_lse[sp_row * H_LOCAL + h] = (l > 0.0f) ? (s_m[h] + log2f(l)) : kNegInf;
                }
            }
        }
        return;
    }

    // =========================================================================
    // PATH B: 4-bit L=12 Trellis-KV — Native BF16 + Exact FWHT-256 (8 warps / 256t)
    // =========================================================================
    if constexpr (KV_FMT == KvFormat::TRELLIS_KV_L12) {
        uint4* s_q_u4;
        __half* s_lut;
        uint4* s_kv_nope0;
        uint4* s_kv_nope1;
        uint4* s_kv_rope0;
        uint4* s_kv_rope1;
        float (*s_part)[16][16];
        float* s_fwht;
        __nv_bfloat16 (*s_p_bf16)[kP16Stride];
        float* s_m;
        float* s_l;
        float* s_alpha;

        if constexpr (DUAL_HALF_SMEM) {
            DualHalfSmemView v = bind_dual_half_smem(s_dyn_raw);
            s_q_u4     = v.q_u4;
            s_lut      = v.lut;
            s_kv_nope0 = v.kv_nope_stage[0];
            s_kv_nope1 = v.kv_nope_stage[1];
            s_kv_rope0 = v.kv_rope_stage[0];
            s_kv_rope1 = v.kv_rope_stage[1];
            s_part     = v.part_scores;
            s_fwht     = v.fwht_scratch;
            s_p_bf16   = v.p_bf16;
            s_m        = v.m_state;
            s_l        = v.l_state;
            s_alpha    = v.alpha_state;
        } else {
            auto& sc   = s_holder.compact;
            s_q_u4     = sc.q_u4;
            s_lut      = sc.lut;
            s_kv_nope0 = sc.kv_nope_u4;
            s_kv_nope1 = sc.kv_nope_u4;
            s_kv_rope0 = sc.u.kv_rope_u4;
            s_kv_rope1 = sc.u.kv_rope_u4;
            s_part     = sc.u.part_scores;
            s_fwht     = sc.u.fwht_scratch;
            s_p_bf16   = sc.p_bf16;
            s_m        = sc.m_state;
            s_l        = sc.l_state;
            s_alpha    = sc.alpha_state;
        }

        // 1. Load 8 KiB Trellis-KV L=12 codebook LUT into SMEM once per CTA
        {
            const uint4* lut_src = reinterpret_cast<const uint4*>(trellis_lut);
            uint4* lut_dst = reinterpret_cast<uint4*>(s_lut);
#pragma unroll 2
            for (int idx = tid; idx < kTrellisLutSize / 8; idx += kThreadsTrellis) {
                lut_dst[idx] = __ldg(lut_src + idx);
            }
        }
        if (tid < 16) {
            s_m[tid]     = kNegInf;
            s_l[tid]     = 0.0f;
            s_alpha[tid] = 0.0f;
        }
        __syncthreads();

        // 2. Q-Prologue: exact orthogonal FWHT-256 ONCE on Q_nope[0..255] and Q_nope[256..511]
        for (int h = 0; h < H_LOCAL; ++h) {
            const __nv_bfloat16* qh = q_ptr + static_cast<int64_t>(tok) * q_stride_tok
                                            + static_cast<int64_t>(h) * q_stride_head;
            const int swz = h & 7;
            float q0 = __bfloat162float(__ldg(qh + tid));
            q0 = fwht256_cta(q0, s_fwht, tid);
            s_fwht[tid] = q0;
            __syncthreads();
            if (tid < 32) {
                const int base = tid * 8;
                uint4 pk;
                pk.x = pack_f2_bf16x2(s_fwht[base + 0], s_fwht[base + 1]);
                pk.y = pack_f2_bf16x2(s_fwht[base + 2], s_fwht[base + 3]);
                pk.z = pack_f2_bf16x2(s_fwht[base + 4], s_fwht[base + 5]);
                pk.w = pack_f2_bf16x2(s_fwht[base + 6], s_fwht[base + 7]);
                s_q_u4[h * kQU4Stride + (tid ^ swz)] = pk;
            }
            __syncthreads();

            float q1 = __bfloat162float(__ldg(qh + 256 + tid));
            q1 = fwht256_cta(q1, s_fwht, tid);
            s_fwht[tid] = q1;
            __syncthreads();
            if (tid < 32) {
                const int base = tid * 8;
                uint4 pk;
                pk.x = pack_f2_bf16x2(s_fwht[base + 0], s_fwht[base + 1]);
                pk.y = pack_f2_bf16x2(s_fwht[base + 2], s_fwht[base + 3]);
                pk.z = pack_f2_bf16x2(s_fwht[base + 4], s_fwht[base + 5]);
                pk.w = pack_f2_bf16x2(s_fwht[base + 6], s_fwht[base + 7]);
                s_q_u4[h * kQU4Stride + ((32 + tid) ^ swz)] = pk;
            }
            if (tid >= 32 && tid < 40) {
                const int rc = tid - 32;
                const uint4* qr = reinterpret_cast<const uint4*>(qh + kLatentDim);
                s_q_u4[h * kQU4Stride + ((64 + rc) ^ swz)] = __ldg(qr + rc);
            }
            __syncthreads();
        }

        constexpr int kOAccTiles = (H_LOCAL == 8) ? 4 : 8;
        float o_acc[kOAccTiles][4];
#pragma unroll
        for (int nt = 0; nt < kOAccTiles; ++nt) {
            o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f;
            o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
        }

        auto resolve_key_row = [&](int32_t global_k, const uint8_t*& out_row_ptr) -> bool {
            if (global_k >= total_keys) return false;
            if (global_k < prefix_topk_len) {
                if (pfx_ids == nullptr || pfx_bt == nullptr || prefix_kv_cache == nullptr) return false;
                const int32_t logical_idx = __ldg(pfx_ids + global_k);
                if (logical_idx < 0) return false;
                const int32_t log_page = logical_idx >> page_shift;
                if (log_page >= prefix_max_blocks) return false;
                const int32_t phys_page = __ldg(pfx_bt + log_page);
                if (phys_page < 0) return false;
                const int64_t phys_row = static_cast<int64_t>(phys_page) * prefix_block_stride_rows
                                       + static_cast<int64_t>(logical_idx & page_mask);
                out_row_ptr = prefix_kv_cache + phys_row * prefix_kv_row_stride;
                return true;
            } else {
                const int32_t m = global_k - prefix_topk_len;
                const int32_t logical_idx = pos_1d - m;
                if (logical_idx < 0 || win_bt == nullptr) return false;
                const int32_t log_page = logical_idx >> page_shift;
                if (log_page >= window_max_blocks) return false;
                const int32_t phys_page = __ldg(win_bt + log_page);
                if (phys_page < 0) return false;
                const int64_t phys_row = static_cast<int64_t>(phys_page) * window_block_stride_rows
                                       + static_cast<int64_t>(logical_idx & page_mask);
                out_row_ptr = window_kv_cache + phys_row * window_kv_row_stride;
                return true;
            }
        };

        int stage_iter = 0;
        for (int32_t tile_idx = split_id; tile_idx < total_tiles; tile_idx += num_splits) {
            const int32_t base_k = tile_idx * kTileKeys;

            // Parallel 16-lane key resolution + empty-tile fast skip (0 barriers on empty tile!)
            const uint8_t* lane_ptr = nullptr;
            bool lane_v = false;
            if (lane < kTileKeys) {
                lane_v = resolve_key_row(base_k + lane, lane_ptr);
            }
            const uint32_t tile_vmask = __ballot_sync(0xffffffffu, lane_v);
            if (tile_vmask == 0u) continue;

            const bool use_upper = DUAL_HALF_SMEM && ((stage_iter & 1) != 0);
            uint4* s_nope = use_upper ? s_kv_nope1 : s_kv_nope0;
            uint4* s_rope = use_upper ? s_kv_rope1 : s_kv_rope0;

            if (prefix_tmap_desc != nullptr && pfx_ids != nullptr && pfx_bt != nullptr &&
                warp == 0 && lane == 0 && (base_k + kTileKeys) < prefix_topk_len) {
                const int32_t nxt_idx = __ldg(pfx_ids + base_k + kTileKeys);
                if (nxt_idx >= 0) {
                    const int32_t lp = nxt_idx >> page_shift;
                    if (lp < prefix_max_blocks) {
                        const int32_t pp = __ldg(pfx_bt + lp);
                        if (pp >= 0) {
                            const int32_t pr = static_cast<int32_t>(
                                static_cast<int64_t>(pp) * prefix_block_stride_rows + (nxt_idx & page_mask));
                            prefetch_utmapf_l2_2d(prefix_tmap_desc, 0, pr);
                        }
                    }
                }
            }

            const uintptr_t pu = reinterpret_cast<uintptr_t>(lane_ptr);
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int r = warp * 2 + sub;
                const uint8_t* row_ptr = reinterpret_cast<const uint8_t*>(__shfl_sync(0xffffffffu, pu, r));
                decode_trellis_row_warp(row_ptr, s_lut, s_nope, s_rope, r, lane, ((tile_vmask >> r) & 1u) != 0u);
            }
            __syncthreads();

            if constexpr (H_LOCAL == 8) {
                float st0 = 0.0f, st1 = 0.0f, st2 = 0.0f, st3 = 0.0f;
                const int k_r     = ((lane >> 3) & 1) * 8 + (lane & 7);
                const int k_c_off = (lane >> 4) & 1;
                const int q_h     = lane & 7;
                const int q_c_off = (lane >> 3) & 1;
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int u4_base = warp * 8 + ks * 2;
                    uint32_t ka0, ka1, ka2, ka3, qb0, qb1;
                    ldmatrix_x4(ka0, ka1, ka2, ka3,
                                smem_u32(&s_nope[k_r * kNopeU4Stride + ((u4_base + k_c_off) ^ (k_r & 7))]));
                    ldmatrix_x2(qb0, qb1,
                                smem_u32(&s_q_u4[q_h * kQU4Stride + ((u4_base + q_c_off) ^ (q_h & 7))]));
                    mma_m16n8k16_bf16(st0, st1, st2, st3, ka0, ka1, ka2, ka3, qb0, qb1);
                }
                if (warp < 4) {
                    const int rope_u4 = warp * 2;
                    uint32_t ka0, ka1, ka2, ka3, qb0, qb1;
                    ldmatrix_x4(ka0, ka1, ka2, ka3,
                                smem_u32(&s_rope[k_r * kRopeU4Stride + ((rope_u4 + k_c_off) ^ (k_r & 7))]));
                    ldmatrix_x2(qb0, qb1,
                                smem_u32(&s_q_u4[q_h * kQU4Stride + ((64 + rope_u4 + q_c_off) ^ (q_h & 7))]));
                    mma_m16n8k16_bf16(st0, st1, st2, st3, ka0, ka1, ka2, ka3, qb0, qb1);
                }
                __syncthreads();
                if (warp < 4) {
                    s_part[warp][c0 + 0][grp]     = st0;
                    s_part[warp][c0 + 1][grp]     = st1;
                    s_part[warp][c0 + 0][grp + 8] = st2;
                    s_part[warp][c0 + 1][grp + 8] = st3;
                }
                __syncthreads();
                if (warp >= 4) {
                    const int w0 = warp - 4;
                    s_part[w0][c0 + 0][grp]     += st0;
                    s_part[w0][c0 + 1][grp]     += st1;
                    s_part[w0][c0 + 0][grp + 8] += st2;
                    s_part[w0][c0 + 1][grp + 8] += st3;
                }
                __syncthreads();
            } else {
                float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
                float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
                const int q_r = ((lane >> 3) & 1) * 8 + (lane & 7);
                const int q_c_off = (lane >> 4) & 1;
                const int k_r0 = (lane & 7);
                const int k_r1 = 8 + (lane & 7);
                const int k_c_off = (lane >> 3) & 1;
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int u4_base = warp * 8 + ks * 2;
                    uint32_t a0, a1, a2, a3, b0, b1;
                    ldmatrix_x4(a0, a1, a2, a3,
                                smem_u32(&s_q_u4[q_r * kQU4Stride + ((u4_base + q_c_off) ^ (q_r & 7))]));
                    ldmatrix_x2(b0, b1,
                                smem_u32(&s_nope[k_r0 * kNopeU4Stride + ((u4_base + k_c_off) ^ (k_r0 & 7))]));
                    mma_m16n8k16_bf16(s0_0, s0_1, s0_2, s0_3, a0, a1, a2, a3, b0, b1);
                    ldmatrix_x2(b0, b1,
                                smem_u32(&s_nope[k_r1 * kNopeU4Stride + ((u4_base + k_c_off) ^ (k_r1 & 7))]));
                    mma_m16n8k16_bf16(s1_0, s1_1, s1_2, s1_3, a0, a1, a2, a3, b0, b1);
                }
                if (warp < 4) {
                    const int rope_u4 = warp * 2;
                    uint32_t a0, a1, a2, a3, b0, b1;
                    ldmatrix_x4(a0, a1, a2, a3,
                                smem_u32(&s_q_u4[q_r * kQU4Stride + ((64 + rope_u4 + q_c_off) ^ (q_r & 7))]));
                    ldmatrix_x2(b0, b1,
                                smem_u32(&s_rope[k_r0 * kRopeU4Stride + ((rope_u4 + k_c_off) ^ (k_r0 & 7))]));
                    mma_m16n8k16_bf16(s0_0, s0_1, s0_2, s0_3, a0, a1, a2, a3, b0, b1);
                    ldmatrix_x2(b0, b1,
                                smem_u32(&s_rope[k_r1 * kRopeU4Stride + ((rope_u4 + k_c_off) ^ (k_r1 & 7))]));
                    mma_m16n8k16_bf16(s1_0, s1_1, s1_2, s1_3, a0, a1, a2, a3, b0, b1);
                }
                __syncthreads();
                if (warp < 4) {
                    s_part[warp][grp][c0 + 0]         = s0_0;
                    s_part[warp][grp][c0 + 1]         = s0_1;
                    s_part[warp][grp + 8][c0 + 0]     = s0_2;
                    s_part[warp][grp + 8][c0 + 1]     = s0_3;
                    s_part[warp][grp][8 + c0 + 0]     = s1_0;
                    s_part[warp][grp][8 + c0 + 1]     = s1_1;
                    s_part[warp][grp + 8][8 + c0 + 0] = s1_2;
                    s_part[warp][grp + 8][8 + c0 + 1] = s1_3;
                }
                __syncthreads();
                if (warp >= 4) {
                    const int w0 = warp - 4;
                    s_part[w0][grp][c0 + 0]         += s0_0;
                    s_part[w0][grp][c0 + 1]         += s0_1;
                    s_part[w0][grp + 8][c0 + 0]     += s0_2;
                    s_part[w0][grp + 8][c0 + 1]     += s0_3;
                    s_part[w0][grp][8 + c0 + 0]     += s1_0;
                    s_part[w0][grp][8 + c0 + 1]     += s1_1;
                    s_part[w0][grp + 8][8 + c0 + 0] += s1_2;
                    s_part[w0][grp + 8][8 + c0 + 1] += s1_3;
                }
                __syncthreads();
            }

            if (tid < H_LOCAL * kTileKeys) {
                const int h = tid >> 4;
                const int k = tid & 15;
                const bool k_valid = ((tile_vmask >> k) & 1u) != 0u;
                float raw_s = (s_part[0][h][k] + s_part[1][h][k]) + (s_part[2][h][k] + s_part[3][h][k]);
                float s_log2 = k_valid ? (raw_s * sm_scale_log2e) : kNegInf;
                float tmax = s_log2;
#pragma unroll
                for (int off = 8; off >= 1; off >>= 1) {
                    tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, off));
                }
                const float m_prev = s_m[h];
                const float l_prev = s_l[h];
                const float m_new = fmaxf(m_prev, tmax);
                const float alpha = (l_prev > 0.0f) ? ex2_ftz(m_prev - m_new) : 0.0f;
                const float p_val = ex2_ftz(k_valid ? (s_log2 - m_new) : kEx2EarlyMask);
                float tsum = p_val;
#pragma unroll
                for (int off = 8; off >= 1; off >>= 1) {
                    tsum += __shfl_xor_sync(0xffffffffu, tsum, off);
                }
                if (k == 0) {
                    s_m[h]     = m_new;
                    s_l[h]     = l_prev * alpha + tsum;
                    s_alpha[h] = alpha;
                }
                s_p_bf16[h][k] = __float2bfloat16_rn(p_val);
            }
            __syncthreads();

            if constexpr (H_LOCAL == 8) {
                const float alpha_h0 = s_alpha[c0 + 0];
                const float alpha_h1 = s_alpha[c0 + 1];
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    o_acc[mt][0] *= alpha_h0; o_acc[mt][1] *= alpha_h1;
                    o_acc[mt][2] *= alpha_h0; o_acc[mt][3] *= alpha_h1;
                }
                uint32_t pb0, pb1;
                ldmatrix_x2(pb0, pb1, smem_u32(&s_p_bf16[lane & 7][((lane >> 3) & 1) * 8]));
                const int vt_r     = ((lane >> 4) & 1) * 8 + (lane & 7);
                const int vt_c_off = (lane >> 3) & 1;
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    const int v_u4 = warp * 8 + mt * 2 + vt_c_off;
                    uint32_t va0, va1, va2, va3;
                    ldmatrix_x4_trans(va0, va1, va2, va3,
                                      smem_u32(&s_nope[vt_r * kNopeU4Stride + (v_u4 ^ (vt_r & 7))]));
                    mma_m16n8k16_bf16(o_acc[mt][0], o_acc[mt][1], o_acc[mt][2], o_acc[mt][3],
                                      va0, va1, va2, va3, pb0, pb1);
                }
            } else {
                const float alpha0 = s_alpha[grp];
                const float alpha1 = s_alpha[grp + 8];
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    o_acc[nt][0] *= alpha0; o_acc[nt][1] *= alpha0;
                    o_acc[nt][2] *= alpha1; o_acc[nt][3] *= alpha1;
                }
                const int q_r = ((lane >> 3) & 1) * 8 + (lane & 7);
                const int q_c_off = (lane >> 4) & 1;
                uint32_t pa0, pa1, pa2, pa3;
                ldmatrix_x4(pa0, pa1, pa2, pa3, smem_u32(&s_p_bf16[q_r][q_c_off * 8]));
                const int vr = lane & 15;
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int v_u4 = warp * 8 + nt;
                    uint32_t vb0, vb1;
                    ldmatrix_x2_trans(vb0, vb1,
                                      smem_u32(&s_nope[vr * kNopeU4Stride + (v_u4 ^ (vr & 7))]));
                    mma_m16n8k16_bf16(o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
                                      pa0, pa1, pa2, pa3, vb0, vb1);
                }
            }

            if constexpr (!DUAL_HALF_SMEM) {
                __syncthreads();
            }
            ++stage_iter;
        }

        __syncthreads();
        float* s_out_f32 = reinterpret_cast<float*>(s_q_u4);
        if constexpr (H_LOCAL == 8) {
            const float inv_l0 = (s_l[c0 + 0] > 0.0f) ? (1.0f / s_l[c0 + 0]) : 0.0f;
            const float inv_l1 = (s_l[c0 + 1] > 0.0f) ? (1.0f / s_l[c0 + 1]) : 0.0f;
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                const int d0 = warp * 64 + mt * 16 + grp;
                const int d1 = d0 + 8;
                s_out_f32[(c0 + 0) * kLatentDim + d0] = o_acc[mt][0] * inv_l0;
                s_out_f32[(c0 + 1) * kLatentDim + d0] = o_acc[mt][1] * inv_l1;
                s_out_f32[(c0 + 0) * kLatentDim + d1] = o_acc[mt][2] * inv_l0;
                s_out_f32[(c0 + 1) * kLatentDim + d1] = o_acc[mt][3] * inv_l1;
            }
        } else {
            const float inv_l0 = (s_l[grp]     > 0.0f) ? (1.0f / s_l[grp])     : 0.0f;
            const float inv_l1 = (s_l[grp + 8] > 0.0f) ? (1.0f / s_l[grp + 8]) : 0.0f;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int d = warp * 64 + nt * 8 + c0;
                s_out_f32[grp * kLatentDim + d + 0]       = o_acc[nt][0] * inv_l0;
                s_out_f32[grp * kLatentDim + d + 1]       = o_acc[nt][1] * inv_l0;
                s_out_f32[(grp + 8) * kLatentDim + d + 0] = o_acc[nt][2] * inv_l1;
                s_out_f32[(grp + 8) * kLatentDim + d + 1] = o_acc[nt][3] * inv_l1;
            }
        }
        __syncthreads();

        if constexpr (WRITE_FINAL) {
            for (int h = 0; h < H_LOCAL; ++h) {
                __nv_bfloat16* dst_h = out_bf16 + static_cast<int64_t>(tok) * out_stride_tok
                                                + static_cast<int64_t>(h) * out_stride_head;
                float v0 = fwht256_cta(s_out_f32[h * kLatentDim + tid], s_fwht, tid);
                dst_h[tid] = __float2bfloat16_rn(v0);
                __syncthreads();
                float v1 = fwht256_cta(s_out_f32[h * kLatentDim + 256 + tid], s_fwht, tid);
                dst_h[256 + tid] = __float2bfloat16_rn(v1);
                __syncthreads();
            }
        } else {
            const int64_t sp_row = static_cast<int64_t>(split_id) * num_tokens + tok;
            for (int h = 0; h < H_LOCAL; ++h) {
                float* po = partial_o + (sp_row * H_LOCAL + h) * kLatentDim;
                reinterpret_cast<float2*>(po)[tid] = make_float2(
                    s_out_f32[h * kLatentDim + 2 * tid + 0],
                    s_out_f32[h * kLatentDim + 2 * tid + 1]);
                if (tid == 0) {
                    const float l = s_l[h];
                    partial_lse[sp_row * H_LOCAL + h] = (l > 0.0f) ? (s_m[h] + log2f(l)) : kNegInf;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: Fast Split-K LSE Combine Kernel (`num_splits in 2..32`)
// ---------------------------------------------------------------------------
// Precomputes exact normalized weights in SMEM ONCE -> 0 `MUFU || FFMA` (`S120-006` clean!),
// skips empty splits, 4x-unrolled ILP loads:
//   - IS_TRELLIS == false: grid=(T, H, 1 or 2), block=128 or 64 (1 float4/thread)
//   - IS_TRELLIS == true:  grid=(T, H, 1), block=64 (warp 0 = half 0, warp 1 = half 1, register FWHT-256!)
template <bool IS_TRELLIS>
__global__ void __launch_bounds__(IS_TRELLIS ? 64 : 128, 8)
glm54_dualbank_mla_combine_sm120(
    const float* __restrict__ partial_o,       // [num_splits, T, H_local, 512]
    const float* __restrict__ partial_lse,     // [num_splits, T, H_local] (base-2 LSE)
    __nv_bfloat16* __restrict__ out_bf16,      // [T, H_local, 512]
    int64_t out_stride_tok,
    int64_t out_stride_head,
    int32_t num_tokens,
    int32_t num_heads,
    int32_t num_splits)
{
    __shared__ float s_w[kMaxSplits];
    __shared__ int32_t s_idx[kMaxSplits];
    __shared__ int32_t s_cnt;

    const int tok = static_cast<int>(blockIdx.x);
    const int h   = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (tok >= num_tokens || h >= num_heads) return;

    // Warp 0 loads all <= 32 split LSEs in 1 coalesced pass and compacts valid weights
    if (tid < 32) {
        const float lse = (tid < num_splits)
                              ? __ldg(partial_lse + (static_cast<int64_t>(tid) * num_tokens + tok) * num_heads + h)
                              : kNegInf;
        const bool v = (lse > kEmptyThresh);
        float lse_max = v ? lse : kNegInf;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            lse_max = fmaxf(lse_max, __shfl_xor_sync(0xffffffffu, lse_max, off));
        }
        const bool any_v = (lse_max > kEmptyThresh);
        const float w = (any_v && v) ? ex2_ftz(lse - lse_max) : 0.0f;
        float denom = w;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            denom += __shfl_xor_sync(0xffffffffu, denom, off);
        }
        const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        const uint32_t vm = __ballot_sync(0xffffffffu, any_v && v);
        if (any_v && v) {
            const int pos = __popc(vm & ((1u << tid) - 1u));
            s_w[pos]   = w * inv_d;
            s_idx[pos] = tid;
        }
        if (tid == 0) s_cnt = __popc(vm);
    }
    __syncthreads();

    const int cnt = s_cnt;
    const int64_t split_stride_f4 = static_cast<int64_t>(num_tokens) * num_heads * (kLatentDim / 4);
    const float4* base_p4 = reinterpret_cast<const float4*>(
        partial_o + (static_cast<int64_t>(tok) * num_heads + h) * kLatentDim);
    __nv_bfloat16* dst_h = out_bf16 + static_cast<int64_t>(tok) * out_stride_tok
                                    + static_cast<int64_t>(h) * out_stride_head;

    if constexpr (!IS_TRELLIS) {
        const int f4_idx = static_cast<int>(blockIdx.z) * static_cast<int>(blockDim.x) + tid;
        const float4* p4 = base_p4 + f4_idx;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        int i = 0;
        for (; i + 3 < cnt; i += 4) {
            const float w0 = s_w[i + 0], w1 = s_w[i + 1], w2 = s_w[i + 2], w3 = s_w[i + 3];
            const float4 v0 = __ldg(p4 + static_cast<int64_t>(s_idx[i + 0]) * split_stride_f4);
            const float4 v1 = __ldg(p4 + static_cast<int64_t>(s_idx[i + 1]) * split_stride_f4);
            const float4 v2 = __ldg(p4 + static_cast<int64_t>(s_idx[i + 2]) * split_stride_f4);
            const float4 v3 = __ldg(p4 + static_cast<int64_t>(s_idx[i + 3]) * split_stride_f4);
            acc.x = fmaf(w0, v0.x, acc.x); acc.y = fmaf(w0, v0.y, acc.y); acc.z = fmaf(w0, v0.z, acc.z); acc.w = fmaf(w0, v0.w, acc.w);
            acc.x = fmaf(w1, v1.x, acc.x); acc.y = fmaf(w1, v1.y, acc.y); acc.z = fmaf(w1, v1.z, acc.z); acc.w = fmaf(w1, v1.w, acc.w);
            acc.x = fmaf(w2, v2.x, acc.x); acc.y = fmaf(w2, v2.y, acc.y); acc.z = fmaf(w2, v2.z, acc.z); acc.w = fmaf(w2, v2.w, acc.w);
            acc.x = fmaf(w3, v3.x, acc.x); acc.y = fmaf(w3, v3.y, acc.y); acc.z = fmaf(w3, v3.z, acc.z); acc.w = fmaf(w3, v3.w, acc.w);
        }
        for (; i < cnt; ++i) {
            const float w = s_w[i];
            const float4 v = __ldg(p4 + static_cast<int64_t>(s_idx[i]) * split_stride_f4);
            acc.x = fmaf(w, v.x, acc.x); acc.y = fmaf(w, v.y, acc.y); acc.z = fmaf(w, v.z, acc.z); acc.w = fmaf(w, v.w, acc.w);
        }
        reinterpret_cast<uint2*>(dst_h)[f4_idx] = make_uint2(
            pack_f2_bf16x2(acc.x, acc.y), pack_f2_bf16x2(acc.z, acc.w));
    } else {
        // 2 warps: warp 0 handles half 0 [0..255], warp 1 handles half 1 [256..511]
        const int half = tid >> 5;
        const int lane = tid & 31;
        const int f4_off = half * 64 + lane * 2;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        for (int i = 0; i < cnt; ++i) {
            const float w = s_w[i];
            const float4* p4 = base_p4 + static_cast<int64_t>(s_idx[i]) * split_stride_f4 + f4_off;
            const float4 lo = __ldg(p4 + 0);
            const float4 hi = __ldg(p4 + 1);
            a0 = fmaf(w, lo.x, a0); a1 = fmaf(w, lo.y, a1);
            a2 = fmaf(w, lo.z, a2); a3 = fmaf(w, lo.w, a3);
            a4 = fmaf(w, hi.x, a4); a5 = fmaf(w, hi.y, a5);
            a6 = fmaf(w, hi.z, a6); a7 = fmaf(w, hi.w, a7);
        }
        fwht256_warp_reg8(a0, a1, a2, a3, a4, a5, a6, a7, lane);
        reinterpret_cast<uint4*>(dst_h)[half * 32 + lane] = make_uint4(
            pack_f2_bf16x2(a0, a1), pack_f2_bf16x2(a2, a3),
            pack_f2_bf16x2(a4, a5), pack_f2_bf16x2(a6, a7));
    }
}

}  // namespace glm54_mla_sm120

// ---------------------------------------------------------------------------
// C Launch API (Locked 38/36-Arg ABI; All Production TP4/TP8, KV & Dual-Half Modes)
// ---------------------------------------------------------------------------
extern "C" {

cudaError_t glm54_launch_dualbank_mla_strided_sm120(
    int kv_format,                   // 0=NVFP4_DS_MLA (352B), 1=TRELLIS_KV_L12 (400B)
    int nvfp4_layout,                // 0=UPSTREAM_ROPE256_SCALE320, 1=LOCAL_SCALE256_ROPE288
    float nvfp4_latent_global_scale, // <=0.0f => auto (1.0f upstream, 0.015625f local)
    int h_local,                     // 16 (TP4) or 8 (TP8)
    int num_splits,                  // arbitrary 1..32
    int dual_half_smem,              // 0 or 1
    const void* q_ptr, int64_t q_stride_tok, int64_t q_stride_head,
    const void* prefix_kv_ptr, int64_t prefix_kv_row_stride,
    const int32_t* prefix_logical_topk, int64_t prefix_topk_stride, int prefix_topk_len,
    const int32_t* prefix_block_table, int64_t prefix_bt_stride, int prefix_max_blocks,
    const void* window_kv_ptr, int64_t window_kv_row_stride,
    const int32_t* seq_pos_1d, int window_size, // 0=single-bank (78 layers), 128=dual-bank (Cycle-1)
    const int32_t* window_block_table, int64_t window_bt_stride, int window_max_blocks,
    const int32_t* req_ids,
    const void* trellis_lut,
    const void* prefix_tmap_desc,
    void* out_ptr, int64_t out_stride_tok, int64_t out_stride_head,
    void* partial_o, void* partial_lse,
    int64_t prefix_block_stride_rows, int64_t window_block_stride_rows,
    int num_tokens, int page_shift, float sm_scale, cudaStream_t stream)
{
    using namespace glm54_mla_sm120;
    if (num_tokens <= 0) return cudaSuccess;
    if ((kv_format != static_cast<int>(KvFormat::NVFP4_DS_MLA) &&
         kv_format != static_cast<int>(KvFormat::TRELLIS_KV_L12)) ||
        (kv_format == static_cast<int>(KvFormat::NVFP4_DS_MLA) &&
         nvfp4_layout != static_cast<int>(Nvfp4Layout::UPSTREAM_ROPE256_SCALE320) &&
         nvfp4_layout != static_cast<int>(Nvfp4Layout::LOCAL_SCALE256_ROPE288)) ||
        (h_local != 8 && h_local != 16) ||
        (num_splits < 1 || num_splits > kMaxSplits) ||
        (dual_half_smem != 0 && dual_half_smem != 1) ||
        page_shift < 0 || page_shift > 20 ||
        prefix_topk_len < 0 || window_size < 0) {
        return cudaErrorInvalidValue;
    }
    if (q_ptr == nullptr || req_ids == nullptr || out_ptr == nullptr) {
        return cudaErrorInvalidValue;
    }
    if (num_splits > 1 && (partial_o == nullptr || partial_lse == nullptr)) {
        return cudaErrorInvalidValue;
    }
    if (kv_format == static_cast<int>(KvFormat::TRELLIS_KV_L12) && trellis_lut == nullptr) {
        return cudaErrorInvalidValue;
    }
    if (prefix_topk_len > 0 &&
        (prefix_kv_ptr == nullptr || prefix_logical_topk == nullptr || prefix_block_table == nullptr)) {
        return cudaErrorInvalidValue;
    }
    if (window_size > 0 &&
        (window_kv_ptr == nullptr || window_block_table == nullptr || seq_pos_1d == nullptr)) {
        return cudaErrorInvalidValue;
    }

    const int64_t default_row_bytes =
        (kv_format == static_cast<int>(KvFormat::NVFP4_DS_MLA)) ? kNvfp4RowBytes : kTrellisRowBytes;
    const int64_t eff_pfx_row_stride = (prefix_kv_row_stride > 0) ? prefix_kv_row_stride : default_row_bytes;
    const int64_t eff_win_row_stride = (window_kv_row_stride > 0) ? window_kv_row_stride : default_row_bytes;
    const int64_t eff_pfx_topk_stride = (prefix_topk_stride > 0) ? prefix_topk_stride : prefix_topk_len;
    const int64_t default_blk_stride_rows = static_cast<int64_t>(1) << page_shift;
    const int64_t eff_pfx_blk_stride_rows =
        (prefix_block_stride_rows > 0) ? prefix_block_stride_rows : default_blk_stride_rows;
    const int64_t eff_win_blk_stride_rows =
        (window_block_stride_rows > 0) ? window_block_stride_rows : default_blk_stride_rows;
    const float eff_nvfp4_global_scale =
        (nvfp4_latent_global_scale > 0.0f)
            ? nvfp4_latent_global_scale
            : ((nvfp4_layout == static_cast<int>(Nvfp4Layout::LOCAL_SCALE256_ROPE288))
                   ? 0.015625f
                   : 1.0f);

    const dim3 grid(static_cast<unsigned>(num_tokens), static_cast<unsigned>(num_splits), 1u);
    const bool write_final = (num_splits == 1);
    const bool has_window  = (window_size > 0);

    auto run_decode = [&]<KvFormat FMT, Nvfp4Layout LAY, int HL, bool WF, bool DH, bool HW>() -> cudaError_t {
        constexpr int kBlkThreads = (FMT == KvFormat::NVFP4_DS_MLA) ? kThreadsNvfp4 : kThreadsTrellis;
        const dim3 block(static_cast<unsigned>(kBlkThreads), 1u, 1u);
        size_t dyn_smem = DH ? kDualHalfSmemBytes : 0u;
        if constexpr (DH) {
            cudaError_t err = cudaFuncSetAttribute(
                k_glm54_dualbank_mla_sm120<FMT, LAY, HL, WF, DH, HW>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(dyn_smem));
            if (err != cudaSuccess) return err;
        }
        k_glm54_dualbank_mla_sm120<FMT, LAY, HL, WF, DH, HW><<<grid, block, dyn_smem, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_ptr), q_stride_tok, q_stride_head,
            reinterpret_cast<const uint8_t*>(prefix_kv_ptr), eff_pfx_row_stride,
            prefix_logical_topk, eff_pfx_topk_stride, prefix_topk_len,
            prefix_block_table, prefix_bt_stride, prefix_max_blocks,
            reinterpret_cast<const uint8_t*>(window_kv_ptr), eff_win_row_stride,
            seq_pos_1d, window_size,
            window_block_table, window_bt_stride, window_max_blocks,
            req_ids,
            reinterpret_cast<const __half*>(trellis_lut), prefix_tmap_desc,
            reinterpret_cast<__nv_bfloat16*>(out_ptr), out_stride_tok, out_stride_head,
            reinterpret_cast<float*>(partial_o), reinterpret_cast<float*>(partial_lse),
            num_tokens, num_splits, page_shift,
            eff_pfx_blk_stride_rows, eff_win_blk_stride_rows,
            sm_scale, eff_nvfp4_global_scale);
        return cudaGetLastError();
    };

    auto dispatch_wf_dh_hw = [&]<KvFormat FMT, Nvfp4Layout LAY, int HL>() -> cudaError_t {
        if constexpr (FMT == KvFormat::NVFP4_DS_MLA) {
            if (write_final) {
                if (dual_half_smem) {
                    return has_window
                        ? run_decode.template operator()<FMT, LAY, HL, true, true, true>()
                        : run_decode.template operator()<FMT, LAY, HL, true, true, false>();
                }
                return has_window
                    ? run_decode.template operator()<FMT, LAY, HL, true, false, true>()
                    : run_decode.template operator()<FMT, LAY, HL, true, false, false>();
            }
            if (dual_half_smem) {
                return has_window
                    ? run_decode.template operator()<FMT, LAY, HL, false, true, true>()
                    : run_decode.template operator()<FMT, LAY, HL, false, true, false>();
            }
            return has_window
                ? run_decode.template operator()<FMT, LAY, HL, false, false, true>()
                : run_decode.template operator()<FMT, LAY, HL, false, false, false>();
        } else {
            // Trellis-KV always handles window_size >= 0 cleanly with HAS_WINDOW=true
            if (write_final) {
                return dual_half_smem
                    ? run_decode.template operator()<FMT, LAY, HL, true, true, true>()
                    : run_decode.template operator()<FMT, LAY, HL, true, false, true>();
            }
            return dual_half_smem
                ? run_decode.template operator()<FMT, LAY, HL, false, true, true>()
                : run_decode.template operator()<FMT, LAY, HL, false, false, true>();
        }
    };

    cudaError_t err = cudaErrorNotSupported;
    if (kv_format == static_cast<int>(KvFormat::NVFP4_DS_MLA)) {
        if (nvfp4_layout == static_cast<int>(Nvfp4Layout::UPSTREAM_ROPE256_SCALE320)) {
            err = (h_local == 16)
                ? dispatch_wf_dh_hw.template operator()<KvFormat::NVFP4_DS_MLA, Nvfp4Layout::UPSTREAM_ROPE256_SCALE320, 16>()
                : dispatch_wf_dh_hw.template operator()<KvFormat::NVFP4_DS_MLA, Nvfp4Layout::UPSTREAM_ROPE256_SCALE320, 8>();
        } else {
            err = (h_local == 16)
                ? dispatch_wf_dh_hw.template operator()<KvFormat::NVFP4_DS_MLA, Nvfp4Layout::LOCAL_SCALE256_ROPE288, 16>()
                : dispatch_wf_dh_hw.template operator()<KvFormat::NVFP4_DS_MLA, Nvfp4Layout::LOCAL_SCALE256_ROPE288, 8>();
        }
    } else {
        err = (h_local == 16)
            ? dispatch_wf_dh_hw.template operator()<KvFormat::TRELLIS_KV_L12, Nvfp4Layout::UPSTREAM_ROPE256_SCALE320, 16>()
            : dispatch_wf_dh_hw.template operator()<KvFormat::TRELLIS_KV_L12, Nvfp4Layout::UPSTREAM_ROPE256_SCALE320, 8>();
    }
    if (err != cudaSuccess || write_final) return err;

    // 2nd-pass Split-K LSE combine (supports arbitrary num_splits in 2..32)
    if (kv_format == static_cast<int>(KvFormat::TRELLIS_KV_L12)) {
        const dim3 cgrid(static_cast<unsigned>(num_tokens), static_cast<unsigned>(h_local), 1u);
        glm54_dualbank_mla_combine_sm120<true><<<cgrid, 64, 0, stream>>>(
            reinterpret_cast<const float*>(partial_o),
            reinterpret_cast<const float*>(partial_lse),
            reinterpret_cast<__nv_bfloat16*>(out_ptr), out_stride_tok, out_stride_head,
            num_tokens, h_local, num_splits);
    } else {
        const bool split_head = (num_tokens * h_local <= 96);
        const dim3 cgrid(static_cast<unsigned>(num_tokens), static_cast<unsigned>(h_local), split_head ? 2u : 1u);
        glm54_dualbank_mla_combine_sm120<false><<<cgrid, split_head ? 64 : 128, 0, stream>>>(
            reinterpret_cast<const float*>(partial_o),
            reinterpret_cast<const float*>(partial_lse),
            reinterpret_cast<__nv_bfloat16*>(out_ptr), out_stride_tok, out_stride_head,
            num_tokens, h_local, num_splits);
    }
    return cudaGetLastError();
}

cudaError_t glm54_launch_dualbank_mla_sm120(
    int kv_format, int nvfp4_layout, float nvfp4_latent_global_scale,
    int h_local, int num_splits, int dual_half_smem,
    const void* q_ptr, int64_t q_stride_tok, int64_t q_stride_head,
    const void* prefix_kv_ptr, int64_t prefix_kv_row_stride,
    const int32_t* prefix_logical_topk, int64_t prefix_topk_stride, int prefix_topk_len,
    const int32_t* prefix_block_table, int64_t prefix_bt_stride, int prefix_max_blocks,
    const void* window_kv_ptr, int64_t window_kv_row_stride,
    const int32_t* seq_pos_1d, int window_size,
    const int32_t* window_block_table, int64_t window_bt_stride, int window_max_blocks,
    const int32_t* req_ids, const void* trellis_lut, const void* prefix_tmap_desc,
    void* out_ptr, int64_t out_stride_tok, int64_t out_stride_head,
    void* partial_o, void* partial_lse,
    int num_tokens, int page_shift, float sm_scale, cudaStream_t stream)
{
    return glm54_launch_dualbank_mla_strided_sm120(
        kv_format, nvfp4_layout, nvfp4_latent_global_scale,
        h_local, num_splits, dual_half_smem,
        q_ptr, q_stride_tok, q_stride_head,
        prefix_kv_ptr, prefix_kv_row_stride,
        prefix_logical_topk, prefix_topk_stride, prefix_topk_len,
        prefix_block_table, prefix_bt_stride, prefix_max_blocks,
        window_kv_ptr, window_kv_row_stride,
        seq_pos_1d, window_size,
        window_block_table, window_bt_stride, window_max_blocks,
        req_ids, trellis_lut, prefix_tmap_desc,
        out_ptr, out_stride_tok, out_stride_head,
        partial_o, partial_lse,
        0, 0,
        num_tokens, page_shift, sm_scale, stream);
}

}  // extern "C"
