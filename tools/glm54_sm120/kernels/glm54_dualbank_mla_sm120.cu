// SPDX-License-Identifier: Apache-2.0
// glm54_dualbank_mla_sm120.cu — Production SM120 (`sm_120a`, CUDA 13) Single-Launch Fused
// Cycle-1 Dual-Bank Sparse MLA Decode Kernel + Split-K LSE Combine Kernel for GLM-5.4.
//
// Supported KV formats via clean template specialization:
//   1. NVFP4 DS-MLA (`352 B/tok`):
//      - `256 B` packed E2M1 latent (`512` nibbles = 32 blocks of 16)
//      - `32 B` UE4M3 block-16 scales (1 byte per 16 latent dims, bit-7 masked per RD9 §2.2)
//      - `64 B` signed E4M3 RoPE (`64` values)
//      - Configurable layout:
//          * `UPSTREAM_ROPE256_SCALE320`: [0:256] latent, [256:320] RoPE,  [320:352] scales
//          * `LOCAL_SCALE256_ROPE288`:    [0:256] latent, [256:288] scales, [288:352] RoPE
//   2. 4-bit L=12 Trellis-KV (`400 B/tok`):
//      - `[0:128]`   FWHT-256 rotated 4-bit trellis codes for latent dims [0..255]
//      - `[128:256]` FWHT-256 rotated 4-bit trellis codes for latent dims [256..511]
//      - `[256:264]` 2x4B side words (byte 0: prefix p0|(p1<<4), bytes 1..2: LE FP16 RMS, byte 3: 0)
//      - `[264:272]` 8B pad (aligns BF16 RoPE to 16B)
//      - `[272:400]` 128B lossless BF16 RoPE (64x BF16)
//      - Exact orthogonal FWHT-256 Q-prologue / O-epilogue rotation (rotates 16/8 query heads ONCE
//        and 16/8 outputs ONCE; 2,176 KV rows do 1-cycle L=12 SMEM LUT lookup with ZERO inverse FWHT!).
//
// Exact GLM-5.4 Cycle-1 Dual-Bank Semantics:
//   - Unified online softmax `(m, l, O)` over:
//       * Bank A (Prefix): `prefix_topk` (= 2048) keys from `prefix_logical_topk[tok, 0..2047]`
//         mapped inline via `prefix_block_table[req, idx >> page_shift]`, masking `idx < 0` to `-128.0f`.
//       * Bank B (Cycle-1 SWA): `window_size` (= 128) keys register-computed as
//         `idx = seq_pos_1d[tok] - m` from 1D causal sequence position (NEVER 3D MRoPE!),
//         mapped inline via `window_block_table[req, idx >> page_shift]`,
//         PRESERVING overlap double-counting in the same `(m, l, O)` softmax accumulators.
//
// Certified SM120 RD1-RD13 Silicon Laws:
//   - Native `HMMA.16816.F32.BF16` (`M=16` = exact TP4 `H_local=16`, 0% head padding waste; TP8 `H_local=8`)
//   - Single-instruction FTZ `ex2.approx.ftz.f32` (`MUFU.EX2`) with `-128.0f` mask (`|x|>=128` -> -24 W early-out!)
//   - Dual SMEM layouts:
//       * Default (`DUAL_HALF_SMEM=false`): strictly `< 48 KiB` static SMEM (`39.0 KiB` NVFP4 / `47.0 KiB` Trellis) -> 2 CTAs/SM
//       * Dual-half (`DUAL_HALF_SMEM=true`): SM120 `bit 16 / 64 KiB` dual-half SMEM split with Bank 0 in `[0x00000..0x0FFFF]`
//         and Bank 1 at exact offset `0x10000` (`65,536 B`)
//   - Split-K (`splits in {1, 2, 4, 8}`) + `glm54_dualbank_mla_combine_sm120` 2nd-pass LSE combine
//   - Optional inline PTX single-row `UTMAPF.L2.2D` (`L2::evict_first` `0x12f00000`) prefetch
//     (Note: 4-row `UTMAPF.L2.2D.GATHER4` requires a 5-coordinate `{col, y0, y1, y2, y3}` TMA call
//     rather than bit-patching a 2-coordinate `UTMAPF.L2.2D` instruction.)
//   - Strictly 0 local-memory spills (`0 LDL/STL`), 0 `ATOMS.CAST.SPIN`, 0 `CCTL.IVALL`, 0 `MATCH.ANY`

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
constexpr int kThreads         = 256;                    // 8 warps/CTA
constexpr int kNvfp4RowBytes   = 352;
constexpr int kTrellisRowBytes = 400;
constexpr int kTrellisLutSize  = 4096;
constexpr float kLog2E        = 1.44269504088896340736f;
constexpr float kNegInf       = -1.0e30f;
constexpr float kEmptyThresh  = -0.5e30f;
constexpr float kEx2EarlyMask = -128.0f;  // RD9 §3.3: |x| >= 128.0f -> MUFU.EX2 LUT bypass (-24 W)

// SMEM strides in uint4 (16-byte = 8 BF16) units, all multiples of 8 for conflict-free XOR swizzle
constexpr int kQU4Stride      = kQkDim / 8;             // 72 uint4 = 1152 B/row
constexpr int kNopeU4Stride   = kLatentDim / 8;         // 64 uint4 = 1024 B/row
constexpr int kRopeU4Stride   = kRopeDim / 8;           //  8 uint4 =  128 B/row
constexpr int kPBf16Stride    = 24;                     // padded 16+8 BF16 = 48 B/row (0 bank conflicts)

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

__device__ __forceinline__ uint32_t ld_u32_ef(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.L1::evict_first.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint2 ld_u64_ef(const uint2* p) {
    uint2 v;
    asm volatile("ld.global.L1::evict_first.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

__device__ __forceinline__ uint4 ld_u128_ef(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.L1::evict_first.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

// Optional SM120 single-row UTMAPF.L2.2D prefetch with L2::evict_first policy (0x12f00000).
// Note: SM120 4-row `.GATHER4` (`cp.async.bulk.prefetch.tensor.2d...tile::gather4`) uses a
// distinct 5-coordinate `{col, y0, y1, y2, y3}` instruction encoding, not a 2-coord patch.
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

// Native SM120 HMMA.16816.F32.BF16 (M=16 = exact TP4 H_local=16!)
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

// Convert 2 packed E2M1 nibbles (low 8 bits) -> 2 FP32 values via SM120 F2FP.F16.E2M1.UNPACK_B
__device__ __forceinline__ float2 cvt_e2m1x2_f32x2(uint8_t byte_val) {
    __half2 h2 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte_val), __NV_E2M1);
    return __half22float2(h2);
}

// Convert 2 packed E4M3 bytes (16 bits) -> 2 FP32 values via SM120 F2FP.F16.E4M3.UNPACK_B
__device__ __forceinline__ float2 cvt_e4m3x2_f32x2(uint16_t two_bytes) {
    uint32_t h2_bits;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(two_bytes));
    __half2 h2 = *reinterpret_cast<const __half2*>(&h2_bits);
    return __half22float2(h2);
}

// Convert 1 unsigned UE4M3 scale byte -> FP32 (masks bit 7 per RD9 §2.2!)
__device__ __forceinline__ float cvt_ue4m3_scale_f32(uint8_t sc_byte) {
    const uint16_t pair = static_cast<uint16_t>(sc_byte & 0x7Fu);
    return cvt_e4m3x2_f32x2(pair).x;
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
// KV Row Decoders -> XOR-swizzled BF16 SMEM (1 warp decodes 1 row)
// ---------------------------------------------------------------------------

// Decode 1 NVFP4 DS-MLA row (352 B) into BF16 SMEM (`nope[512]` + `rope[64]`)
template <Nvfp4Layout LAYOUT>
__device__ __forceinline__ void decode_nvfp4_row_warp(
    const uint8_t* __restrict__ row_ptr,
    float nvfp4_latent_global_scale,
    uint4* s_nope_u4,   // [16 * 64] uint4
    uint4* s_rope_u4,   // [16 *  8] uint4
    int r,              // key index within BN=16 tile (0..15)
    int lane,
    bool valid)
{
    constexpr int kScaleOff = (LAYOUT == Nvfp4Layout::UPSTREAM_ROPE256_SCALE320) ? 320 : 256;
    constexpr int kRopeOff  = (LAYOUT == Nvfp4Layout::UPSTREAM_ROPE256_SCALE320) ? 256 : 288;
    const int swz = r & 7;

    if (!valid) {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        s_nope_u4[r * kNopeU4Stride + ((2 * lane + 0) ^ swz)] = z4;
        s_nope_u4[r * kNopeU4Stride + ((2 * lane + 1) ^ swz)] = z4;
        if (lane < 8) {
            s_rope_u4[r * kRopeU4Stride + (lane ^ swz)] = z4;
        }
        return;
    }

    // Latent: 32 lanes x 16 elements (= 8 bytes E2M1 + 1 byte UE4M3 block-16 scale * global scale)
    // Coalesced 64-bit E2M1 load (32 lanes x 8 B = 256 B) + 1 scale byte per lane (32 B)
    const uint2 packed8 = ld_u64_ef(reinterpret_cast<const uint2*>(row_ptr) + lane);
    const uint8_t sc_byte = __ldg(row_ptr + kScaleOff + lane);
    const float sc = cvt_ue4m3_scale_f32(sc_byte) * nvfp4_latent_global_scale;

    uint4 out0, out1;
    {
        float2 p0 = cvt_e2m1x2_f32x2(static_cast<uint8_t>(packed8.x & 0xFFu));
        float2 p1 = cvt_e2m1x2_f32x2(static_cast<uint8_t>((packed8.x >> 8) & 0xFFu));
        float2 p2 = cvt_e2m1x2_f32x2(static_cast<uint8_t>((packed8.x >> 16) & 0xFFu));
        float2 p3 = cvt_e2m1x2_f32x2(static_cast<uint8_t>((packed8.x >> 24) & 0xFFu));
        out0.x = pack_f2_bf16x2(p0.x * sc, p0.y * sc);
        out0.y = pack_f2_bf16x2(p1.x * sc, p1.y * sc);
        out0.z = pack_f2_bf16x2(p2.x * sc, p2.y * sc);
        out0.w = pack_f2_bf16x2(p3.x * sc, p3.y * sc);
    }
    {
        float2 p4 = cvt_e2m1x2_f32x2(static_cast<uint8_t>(packed8.y & 0xFFu));
        float2 p5 = cvt_e2m1x2_f32x2(static_cast<uint8_t>((packed8.y >> 8) & 0xFFu));
        float2 p6 = cvt_e2m1x2_f32x2(static_cast<uint8_t>((packed8.y >> 16) & 0xFFu));
        float2 p7 = cvt_e2m1x2_f32x2(static_cast<uint8_t>((packed8.y >> 24) & 0xFFu));
        out1.x = pack_f2_bf16x2(p4.x * sc, p4.y * sc);
        out1.y = pack_f2_bf16x2(p5.x * sc, p5.y * sc);
        out1.z = pack_f2_bf16x2(p6.x * sc, p6.y * sc);
        out1.w = pack_f2_bf16x2(p7.x * sc, p7.y * sc);
    }
    s_nope_u4[r * kNopeU4Stride + ((2 * lane + 0) ^ swz)] = out0;
    s_nope_u4[r * kNopeU4Stride + ((2 * lane + 1) ^ swz)] = out1;

    // RoPE: 64 signed E4M3 bytes -> lanes 0..7 each unpack 8 bytes (1 uint4 = 8 BF16)
    if (lane < 8) {
        const uint2 rp8 = ld_u64_ef(reinterpret_cast<const uint2*>(row_ptr + kRopeOff) + lane);
        float2 r0 = cvt_e4m3x2_f32x2(static_cast<uint16_t>(rp8.x & 0xFFFFu));
        float2 r1 = cvt_e4m3x2_f32x2(static_cast<uint16_t>(rp8.x >> 16));
        float2 r2 = cvt_e4m3x2_f32x2(static_cast<uint16_t>(rp8.y & 0xFFFFu));
        float2 r3 = cvt_e4m3x2_f32x2(static_cast<uint16_t>(rp8.y >> 16));
        uint4 ro;
        ro.x = pack_f2_bf16x2(r0.x, r0.y);
        ro.y = pack_f2_bf16x2(r1.x, r1.y);
        ro.z = pack_f2_bf16x2(r2.x, r2.y);
        ro.w = pack_f2_bf16x2(r3.x, r3.y);
        s_rope_u4[r * kRopeU4Stride + (lane ^ swz)] = ro;
    }
}

// Decode 1 half (256 dims = 128 code bytes + 4B side word) of a 4-bit L=12 Trellis-KV row
// directly in FWHT-256 rotated space (1-cycle L=12 LUT lookup, ZERO inverse FWHT!)
__device__ __forceinline__ uint4 decode_trellis256_half_warp(
    const uint32_t* __restrict__ code_u32,
    uint32_t side_word,
    const __half* __restrict__ s_lut,
    int lane)
{
    const uint32_t cur = ld_u32_ef(code_u32 + lane);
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

// Decode 1 Trellis-KV L=12 row (400 B: 2x128B codes + 8B side + 8B pad + 128B BF16 RoPE)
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
        uint2 sides = ld_u64_ef(reinterpret_cast<const uint2*>(row_ptr + 256));
        side0 = sides.x;
        side1 = sides.y;
    }
    side0 = __shfl_sync(0xffffffffu, side0, 0);
    side1 = __shfl_sync(0xffffffffu, side1, 0);

    // Half 0: latent dims [0..255] -> u4 cols [0..31]
    s_nope_u4[r * kNopeU4Stride + (lane ^ swz)] =
        decode_trellis256_half_warp(wptr, side0, s_lut, lane);
    // Half 1: latent dims [256..511] -> u4 cols [32..63]
    s_nope_u4[r * kNopeU4Stride + ((32 + lane) ^ swz)] =
        decode_trellis256_half_warp(wptr + 32, side1, s_lut, lane);

    // Lossless BF16 RoPE at byte offset 272 (16-byte aligned! 128 B = 8 uint4)
    if (lane < 8) {
        const uint4* rope4 = reinterpret_cast<const uint4*>(row_ptr + 272);
        s_rope_u4[r * kRopeU4Stride + (lane ^ swz)] = ld_u128_ef(rope4 + lane);
    }
}

// ---------------------------------------------------------------------------
// Static (< 48 KiB, 2 CTAs/SM) & Dual-Half (bit-16 0x10000 split) SMEM Layouts
// ---------------------------------------------------------------------------

template <KvFormat KV_FMT>
struct alignas(128) CompactSmemLayout {
    // 18,432 B: Query [16, 576] BF16 (XOR-swizzled)
    uint4 q_u4[16 * kQU4Stride];
    // 16,384 B: KV latent [16, 512] BF16 (XOR-swizzled); also aliased w/ q_u4 for 32 KiB FP32 epilogue!
    uint4 kv_nope_u4[kTileKeys * kNopeU4Stride];
    //  4,096 B: Union of KV RoPE [16, 64] BF16 (2,048 B) and 4-way cross-warp score reduction (4,096 B)
    union {
        uint4 kv_rope_u4[kTileKeys * kRopeU4Stride];
        float part_scores[4][16][kTileKeys];
        float fwht_scratch[256];
    } u;
    //  1,024 B: P_bf16 [16, 24] (768 B) + softmax state & metadata (256 B)
    __nv_bfloat16 p_bf16[16][kPBf16Stride];
    float m_state[16];
    float l_state[16];
    float alpha_state[16];
    int32_t key_valid[kTileKeys];
    //  8,192 B (Trellis only; 16 B dummy for NVFP4 so NVFP4 stays at 39.0 KiB, Trellis at 47.0 KiB < 48 KiB!)
    __half lut[(KV_FMT == KvFormat::TRELLIS_KV_L12) ? kTrellisLutSize : 8];
};

static_assert(sizeof(CompactSmemLayout<KvFormat::NVFP4_DS_MLA>)   < 49152, "NVFP4 SMEM must be < 48 KiB for 2 CTAs/SM");
static_assert(sizeof(CompactSmemLayout<KvFormat::TRELLIS_KV_L12>) < 49152, "Trellis SMEM must be < 48 KiB for 2 CTAs/SM");

template <KvFormat KV_FMT, bool DUAL_HALF>
struct StaticSmemHolder {
    CompactSmemLayout<KV_FMT> compact;
};

template <KvFormat KV_FMT>
struct StaticSmemHolder<KV_FMT, true> {
    uint32_t unused_tag;
};

// Dual-half (> 64 KiB) SM120 bit-16 (`0x10000`) ping-pong SMEM accessor over dynamic SMEM
struct DualHalfSmemView {
    uint4* q_u4;                  // [0x00000 .. 0x04800)  18,432 B
    __half* lut;                  // [0x04800 .. 0x06800)   8,192 B
    uint4* kv_nope_stage[2];      // stage 0 in lower half [0x06800..), stage 1 at EXACT 0x10000!
    uint4* kv_rope_stage[2];      // stage 0 in lower half, stage 1 in upper half >= 0x10000!
    float (*part_scores)[16][16]; // [0x0B000 .. 0x0C000)   4,096 B
    float* fwht_scratch;          // aliases part_scores (1,024 B)
    __nv_bfloat16 (*p_bf16)[kPBf16Stride];
    float* m_state;
    float* l_state;
    float* alpha_state;
    int32_t* key_valid[2];
};

__device__ __forceinline__ DualHalfSmemView bind_dual_half_smem(uint8_t* base) {
    DualHalfSmemView v{};
    // Lower 64 KiB half (bit 16 == 0): total 50,176 B < 65,536 B
    v.q_u4             = reinterpret_cast<uint4*>(base + 0x00000u);
    v.lut              = reinterpret_cast<__half*>(base + 0x04800u);
    v.kv_nope_stage[0] = reinterpret_cast<uint4*>(base + 0x06800u);  // +16,384 B -> 0x0A800
    v.kv_rope_stage[0] = reinterpret_cast<uint4*>(base + 0x0A800u);  //  +2,048 B -> 0x0B000
    v.part_scores      = reinterpret_cast<float (*)[16][16]>(base + 0x0B000u);  // +4,096 B -> 0x0C000
    v.fwht_scratch     = reinterpret_cast<float*>(base + 0x0B000u);
    v.p_bf16           = reinterpret_cast<__nv_bfloat16 (*)[kPBf16Stride]>(base + 0x0C000u);  // 768 B
    v.m_state          = reinterpret_cast<float*>(base + 0x0C300u);
    v.l_state          = reinterpret_cast<float*>(base + 0x0C340u);
    v.alpha_state      = reinterpret_cast<float*>(base + 0x0C380u);
    v.key_valid[0]     = reinterpret_cast<int32_t*>(base + 0x0C3C0u);
    v.key_valid[1]     = reinterpret_cast<int32_t*>(base + 0x0C400u);
    // Upper half (bit 16 == 1): exact 0x10000 (64 KiB) boundary for Bank B ping-pong!
    v.kv_nope_stage[1] = reinterpret_cast<uint4*>(base + kSm120DualHalfOffset);             // 0x10000..0x14000
    v.kv_rope_stage[1] = reinterpret_cast<uint4*>(base + kSm120DualHalfOffset + 0x04000u);  // 0x14000..0x14800
    return v;
}

constexpr size_t kDualHalfSmemBytes = kSm120DualHalfOffset + 18432u;  // 83,968 B (82.0 KiB <= 99 KiB)
static_assert(0x0B000u >= 16u * kLatentDim * sizeof(float),
              "DualHalfSmemView epilogue staging [0..32768) must not overlap fwht_scratch/state");

// ---------------------------------------------------------------------------
// Kernel 1: Single-Launch Fused Cycle-1 Dual-Bank Sparse MLA Decode
// ---------------------------------------------------------------------------
// Grid:  (num_tokens, num_splits, 1)
// Block: 256 threads (8 warps)
template <
    KvFormat KV_FMT,
    Nvfp4Layout NVFP4_LAYOUT,
    int H_LOCAL,
    bool WRITE_FINAL,
    bool DUAL_HALF_SMEM>
__global__ void __launch_bounds__(kThreads, DUAL_HALF_SMEM ? 1 : 2)
k_glm54_dualbank_mla_sm120(
    // Query [T, H_LOCAL, 576] BF16 (contiguous last dim)
    const __nv_bfloat16* __restrict__ q_ptr,
    int64_t q_stride_tok,
    int64_t q_stride_head,
    // Bank A (Prefix / Single-bank): byte-addressed KV cache + logical top-k + block table
    const uint8_t* __restrict__ prefix_kv_cache,
    int64_t prefix_kv_row_stride,
    const int32_t* __restrict__ prefix_logical_topk,  // [T, prefix_topk_stride], <0 masked
    int64_t prefix_topk_stride,
    int32_t prefix_topk_len,                          // 2048
    const int32_t* __restrict__ prefix_block_table,   // [num_reqs, prefix_bt_stride]
    int64_t prefix_bt_stride,
    int32_t prefix_max_blocks,
    // Bank B (Cycle-1 SWA Window): byte-addressed KV cache + block table (window_size==0 => single-bank!)
    const uint8_t* __restrict__ window_kv_cache,
    int64_t window_kv_row_stride,
    const int32_t* __restrict__ seq_pos_1d,           // [T] 1D causal position (may be nullptr if window_size==0)
    int32_t window_size,                              // 0 (78 non-Cycle-1 layers) or 128 (Cycle-1)
    const int32_t* __restrict__ window_block_table,   // [num_reqs, window_bt_stride]
    int64_t window_bt_stride,
    int32_t window_max_blocks,
    // Per-token request IDs
    const int32_t* __restrict__ req_ids,              // [T]
    // Trellis-KV L=12 4096-entry FP16 codebook LUT (nullptr for NVFP4)
    const __half* __restrict__ trellis_lut,
    // Optional TMA 2D tensor map descriptor for single-row UTMAPF.L2.2D prefetch (may be nullptr)
    const void* __restrict__ prefix_tmap_desc,
    // Outputs
    __nv_bfloat16* __restrict__ out_bf16,             // [T, H_LOCAL, 512] (used if WRITE_FINAL)
    int64_t out_stride_tok,
    int64_t out_stride_head,
    float* __restrict__ partial_o,                    // [num_splits, T, H_LOCAL, 512] (if !WRITE_FINAL)
    float* __restrict__ partial_lse,                  // [num_splits, T, H_LOCAL] base-2 LSE (if !WRITE_FINAL)
    int32_t num_tokens,
    int32_t num_splits,
    int32_t page_shift,                               // 6 for block_size=64
    float sm_scale,
    float nvfp4_latent_global_scale)
{
    static_assert(H_LOCAL == 8 || H_LOCAL == 16, "H_LOCAL must be 16 (TP4) or 8 (TP8)");

    // Static SMEM (< 48 KiB) when !DUAL_HALF_SMEM; dynamic SMEM (82 KiB with 0x10000 split) when DUAL_HALF_SMEM
    __shared__ StaticSmemHolder<KV_FMT, DUAL_HALF_SMEM> s_holder;
    extern __shared__ __align__(128) uint8_t s_dyn_raw[];

    uint4* s_q_u4;
    __half* s_lut;
    uint4* s_kv_nope0;
    uint4* s_kv_nope1;
    uint4* s_kv_rope0;
    uint4* s_kv_rope1;
    float (*s_part)[16][16];
    float* s_fwht;
    __nv_bfloat16 (*s_p_bf16)[kPBf16Stride];
    float* s_m;
    float* s_l;
    float* s_alpha;
    int32_t* s_valid0;
    int32_t* s_valid1;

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
        s_valid0   = v.key_valid[0];
        s_valid1   = v.key_valid[1];
    } else {
        auto& sc = s_holder.compact;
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
        s_valid0   = sc.key_valid;
        s_valid1   = sc.key_valid;
    }

    const int tok = static_cast<int>(blockIdx.x);
    const int split_id = static_cast<int>(blockIdx.y);
    if (tok >= num_tokens) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31
    const int grp  = lane >> 2;  // 0..7 (HMMA groupID)

    // 1. Load 8 KiB Trellis-KV L=12 codebook LUT into SMEM once per CTA
    if constexpr (KV_FMT == KvFormat::TRELLIS_KV_L12) {
        const uint4* lut_src = reinterpret_cast<const uint4*>(trellis_lut);
        uint4* lut_dst = reinterpret_cast<uint4*>(s_lut);
#pragma unroll 2
        for (int idx = tid; idx < kTrellisLutSize / 8; idx += kThreads) {
            lut_dst[idx] = __ldg(lut_src + idx);
        }
    }

    // Initialize online softmax state
    if (tid < 16) {
        s_m[tid]     = kNegInf;
        s_l[tid]     = 0.0f;
        s_alpha[tid] = 0.0f;
    }
    __syncthreads();

    // 2. Q-Prologue: Load all H_LOCAL query heads into XOR-swizzled BF16 SMEM `s_q_u4[16, 72]`.
    //    For Trellis-KV: apply exact orthogonal FWHT-256 ONCE on Q_nope[0..255] and Q_nope[256..511],
    //    leaving Q_pe[512..575] unrotated! For H_LOCAL == 8 (TP8), zero-pad heads 8..15.
    if constexpr (KV_FMT == KvFormat::TRELLIS_KV_L12) {
        for (int h = 0; h < H_LOCAL; ++h) {
            const __nv_bfloat16* qh = q_ptr + static_cast<int64_t>(tok) * q_stride_tok
                                            + static_cast<int64_t>(h) * q_stride_head;
            const int swz = h & 7;
            // Half 0: latent dims [0..255]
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

            // Half 1: latent dims [256..511]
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
            // RoPE dims [512..575]: unrotated lossless BF16 (8 uint4)
            if (tid >= 32 && tid < 40) {
                const int rc = tid - 32;
                const uint4* qr = reinterpret_cast<const uint4*>(qh + kLatentDim);
                s_q_u4[h * kQU4Stride + ((64 + rc) ^ swz)] = __ldg(qr + rc);
            }
            __syncthreads();
        }
        if constexpr (H_LOCAL == 8) {
            const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
            for (int idx = tid; idx < 8 * kQU4Stride; idx += kThreads) {
                s_q_u4[8 * kQU4Stride + idx] = z4;
            }
        }
    } else {
        // NVFP4 DS-MLA: direct coalesced uint4 copy into XOR-swizzled s_q_u4
        for (int idx = tid; idx < H_LOCAL * kQU4Stride; idx += kThreads) {
            const int h = idx / kQU4Stride;
            const int c = idx - h * kQU4Stride;
            const uint4* qh4 = reinterpret_cast<const uint4*>(
                q_ptr + static_cast<int64_t>(tok) * q_stride_tok
                      + static_cast<int64_t>(h) * q_stride_head);
            s_q_u4[h * kQU4Stride + (c ^ (h & 7))] = __ldg(qh4 + c);
        }
        if constexpr (H_LOCAL == 8) {
            const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
            for (int idx = tid; idx < 8 * kQU4Stride; idx += kThreads) {
                s_q_u4[8 * kQU4Stride + idx] = z4;
            }
        }
    }
    __syncthreads();

    // 3. Dual-bank index & block-table setup (cleanly supports window_size==0 single-bank AND 128 dual-bank)
    const int32_t req = __ldg(req_ids + tok);
    const int32_t pos_1d = (window_size > 0 && seq_pos_1d != nullptr) ? __ldg(seq_pos_1d + tok) : -1;
    const int32_t page_mask = (1 << page_shift) - 1;

    const int32_t* pfx_ids = (prefix_topk_len > 0 && prefix_logical_topk != nullptr)
                                 ? (prefix_logical_topk + static_cast<int64_t>(tok) * prefix_topk_stride)
                                 : nullptr;
    const int32_t* pfx_bt  = (prefix_topk_len > 0 && prefix_block_table != nullptr)
                                 ? (prefix_block_table + static_cast<int64_t>(req) * prefix_bt_stride)
                                 : nullptr;
    const int32_t* win_bt  = (window_size > 0 && window_block_table != nullptr && window_kv_cache != nullptr)
                                 ? (window_block_table + static_cast<int64_t>(req) * window_bt_stride)
                                 : nullptr;

    const int32_t total_keys  = prefix_topk_len + window_size;  // 2048 (single-bank) or 2176 (Cycle-1)
    const int32_t total_tiles = (total_keys + kTileKeys - 1) / kTileKeys;
    const float sm_scale_log2e = sm_scale * kLog2E;

    // Output accumulator in registers: 8 N-tiles of 8 V-dims (= 64 V-dims per warp) x 4 FP32 = 32 regs!
    float o_acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o_acc[nt][0] = 0.0f;
        o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f;
        o_acc[nt][3] = 0.0f;
    }

    // Helper lambda: resolve logical key index -> physical KV byte pointer (preserving Bank A + Bank B overlap!)
    auto resolve_key_row = [&](int32_t global_k, const uint8_t*& out_row_ptr) -> bool {
        if (global_k >= total_keys) return false;
        if (global_k < prefix_topk_len) {
            // Bank A: Prefix logical top-k -> prefix_block_table
            if (pfx_ids == nullptr || pfx_bt == nullptr || prefix_kv_cache == nullptr) return false;
            const int32_t logical_idx = __ldg(pfx_ids + global_k);
            if (logical_idx < 0) return false;
            const int32_t log_page = logical_idx >> page_shift;
            if (log_page >= prefix_max_blocks) return false;
            const int32_t phys_page = __ldg(pfx_bt + log_page);
            if (phys_page < 0) return false;
            const int64_t phys_row = (static_cast<int64_t>(phys_page) << page_shift)
                                   + static_cast<int64_t>(logical_idx & page_mask);
            out_row_ptr = prefix_kv_cache + phys_row * prefix_kv_row_stride;
            return true;
        } else {
            // Bank B: Cycle-1 SWA window register-computed from 1D causal position (NO dedup vs Bank A!)
            const int32_t m = global_k - prefix_topk_len;  // 0 .. window_size - 1
            const int32_t logical_idx = pos_1d - m;        // descending [pos, pos-1, ..., pos-(W-1)]
            if (logical_idx < 0 || win_bt == nullptr) return false;
            const int32_t log_page = logical_idx >> page_shift;
            if (log_page >= window_max_blocks) return false;
            const int32_t phys_page = __ldg(win_bt + log_page);
            if (phys_page < 0) return false;
            const int64_t phys_row = (static_cast<int64_t>(phys_page) << page_shift)
                                   + static_cast<int64_t>(logical_idx & page_mask);
            out_row_ptr = window_kv_cache + phys_row * window_kv_row_stride;
            return true;
        }
    };

    // Helper lambda: decode 16 keys of `tile_idx` into SMEM stage `st` (8 warps x 2 rows/warp = 16 rows)
    auto load_decode_tile = [&](int32_t tile_idx, uint4* nope_dst, uint4* rope_dst, int32_t* val_dst) {
        const int32_t base_k = tile_idx * kTileKeys;

        // Optional single-row UTMAPF.L2.2D prefetch of next tile's prefix row into L2
        if (prefix_tmap_desc != nullptr && pfx_ids != nullptr && pfx_bt != nullptr &&
            warp == 0 && lane == 0 && (base_k + kTileKeys) < prefix_topk_len) {
            const int32_t nxt_idx = __ldg(pfx_ids + base_k + kTileKeys);
            if (nxt_idx >= 0) {
                const int32_t lp = nxt_idx >> page_shift;
                if (lp < prefix_max_blocks) {
                    const int32_t pp = __ldg(pfx_bt + lp);
                    if (pp >= 0) {
                        const int32_t pr = static_cast<int32_t>(
                            (static_cast<int64_t>(pp) << page_shift) + (nxt_idx & page_mask));
                        prefetch_utmapf_l2_2d(prefix_tmap_desc, 0, pr);
                    }
                }
            }
        }

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int r = warp * 2 + sub;  // 0..15
            const uint8_t* row_ptr = nullptr;
            const bool valid = resolve_key_row(base_k + r, row_ptr);
            if (lane == 0) val_dst[r] = valid ? 1 : 0;
            if constexpr (KV_FMT == KvFormat::NVFP4_DS_MLA) {
                decode_nvfp4_row_warp<NVFP4_LAYOUT>(
                    row_ptr, nvfp4_latent_global_scale, nope_dst, rope_dst, r, lane, valid);
            } else {
                decode_trellis_row_warp(row_ptr, s_lut, nope_dst, rope_dst, r, lane, valid);
            }
        }
    };

    // 4. Unified Dual-Bank Online Softmax Loop (stride by `num_splits` across Split-K CTAs)
    int stage_iter = 0;
    for (int32_t tile_idx = split_id; tile_idx < total_tiles; tile_idx += num_splits, ++stage_iter) {
        const bool use_upper = DUAL_HALF_SMEM && ((stage_iter & 1) != 0);
        uint4* s_nope  = use_upper ? s_kv_nope1 : s_kv_nope0;
        uint4* s_rope  = use_upper ? s_kv_rope1 : s_kv_rope0;
        int32_t* s_val = use_upper ? s_valid1   : s_valid0;

        // 4a. Load & dequantize 16 KV rows into SMEM stage `st`
        load_decode_tile(tile_idx, s_nope, s_rope, s_val);
        __syncthreads();

        // 4b. QK^T via native HMMA.16816.F32.BF16:
        //     Each warp w computes 64 latent dims (4 K=16 slices) + warps 0..3 compute 16 RoPE dims (1 K=16 slice)
        float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;  // keys 0..7
        float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;  // keys 8..15

        const int q_r = ((lane >> 3) & 1) * 8 + (lane & 7);        // ldmatrix.x4 row
        const int q_c_off = (lane >> 4) & 1;                       // ldmatrix.x4 col offset (0 or 1)
        const int k_r0 = (lane & 7);                               // keys 0..7
        const int k_r1 = 8 + (lane & 7);                           // keys 8..15
        const int k_c_off = (lane >> 3) & 1;                       // ldmatrix.x2 col offset (0 or 1)

        // 4 latent K=16 slices owned by warp `warp` (u4 cols warp*8 .. warp*8 + 7)
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int u4_base = warp * 8 + ks * 2;
            uint32_t a0, a1, a2, a3, b0, b1;
            const uint4* qa_ptr = &s_q_u4[q_r * kQU4Stride + ((u4_base + q_c_off) ^ (q_r & 7))];
            ldmatrix_x4(a0, a1, a2, a3, smem_u32(qa_ptr));

            const uint4* kb0_ptr = &s_nope[k_r0 * kNopeU4Stride + ((u4_base + k_c_off) ^ (k_r0 & 7))];
            ldmatrix_x2(b0, b1, smem_u32(kb0_ptr));
            mma_m16n8k16_bf16(s0_0, s0_1, s0_2, s0_3, a0, a1, a2, a3, b0, b1);

            const uint4* kb1_ptr = &s_nope[k_r1 * kNopeU4Stride + ((u4_base + k_c_off) ^ (k_r1 & 7))];
            ldmatrix_x2(b0, b1, smem_u32(kb1_ptr));
            mma_m16n8k16_bf16(s1_0, s1_1, s1_2, s1_3, a0, a1, a2, a3, b0, b1);
        }

        // RoPE K=16 slice (64 dims = 4 slices across warps 0..3)
        if (warp < 4) {
            const int rope_u4 = warp * 2;
            uint32_t a0, a1, a2, a3, b0, b1;
            const uint4* qa_ptr = &s_q_u4[q_r * kQU4Stride + ((64 + rope_u4 + q_c_off) ^ (q_r & 7))];
            ldmatrix_x4(a0, a1, a2, a3, smem_u32(qa_ptr));

            const uint4* rb0_ptr = &s_rope[k_r0 * kRopeU4Stride + ((rope_u4 + k_c_off) ^ (k_r0 & 7))];
            ldmatrix_x2(b0, b1, smem_u32(rb0_ptr));
            mma_m16n8k16_bf16(s0_0, s0_1, s0_2, s0_3, a0, a1, a2, a3, b0, b1);

            const uint4* rb1_ptr = &s_rope[k_r1 * kRopeU4Stride + ((rope_u4 + k_c_off) ^ (k_r1 & 7))];
            ldmatrix_x2(b0, b1, smem_u32(rb1_ptr));
            mma_m16n8k16_bf16(s1_0, s1_1, s1_2, s1_3, a0, a1, a2, a3, b0, b1);
        }
        // Barrier before writing s_part (which aliases s_rope in compact < 48 KiB mode)
        __syncthreads();

        // 4c. Cross-warp reduction of 16x16 FP32 score tile (2-step into 4-slot s_part)
        const int c0 = (lane & 3) * 2;
        if (warp < 4) {
            s_part[warp][grp][c0 + 0]     = s0_0;
            s_part[warp][grp][c0 + 1]     = s0_1;
            s_part[warp][grp + 8][c0 + 0] = s0_2;
            s_part[warp][grp + 8][c0 + 1] = s0_3;
            s_part[warp][grp][8 + c0 + 0]     = s1_0;
            s_part[warp][grp][8 + c0 + 1]     = s1_1;
            s_part[warp][grp + 8][8 + c0 + 0] = s1_2;
            s_part[warp][grp + 8][8 + c0 + 1] = s1_3;
        }
        __syncthreads();
        if (warp >= 4) {
            const int w0 = warp - 4;
            s_part[w0][grp][c0 + 0]     += s0_0;
            s_part[w0][grp][c0 + 1]     += s0_1;
            s_part[w0][grp + 8][c0 + 0] += s0_2;
            s_part[w0][grp + 8][c0 + 1] += s0_3;
            s_part[w0][grp][8 + c0 + 0]     += s1_0;
            s_part[w0][grp][8 + c0 + 1]     += s1_1;
            s_part[w0][grp + 8][8 + c0 + 0] += s1_2;
            s_part[w0][grp + 8][8 + c0 + 1] += s1_3;
        }
        __syncthreads();

        // 4d. Online Softmax across 16 heads x 16 keys (1 thread per (head, key), uniform 0xffffffff mask -> 0 MATCH.ANY!)
        {
            const int h = tid >> 4;  // 0..15
            const int k = tid & 15;  // 0..15
            const bool k_valid = (s_val[k] != 0) && (h < H_LOCAL);

            float raw_s = (s_part[0][h][k] + s_part[1][h][k]) + (s_part[2][h][k] + s_part[3][h][k]);
            float s_log2 = k_valid ? (raw_s * sm_scale_log2e) : kNegInf;

            // 16-lane half-warp max reduction (XOR offsets 8,4,2,1 stay strictly inside each 16-lane half!)
            float tmax = s_log2;
#pragma unroll
            for (int off = 8; off >= 1; off >>= 1) {
                tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, off));
            }

            const float m_prev = s_m[h];
            const float l_prev = s_l[h];
            const bool tile_has_valid = (tmax > kEmptyThresh);
            const float m_new = tile_has_valid ? fmaxf(m_prev, tmax) : m_prev;

            // RD9 §3.3 FTZ ex2 with exact -128.0f early-out mask (-24 W LUT bypass!)
            const float alpha_delta = (l_prev > 0.0f && tile_has_valid) ? (m_prev - m_new)
                                    : ((l_prev > 0.0f) ? 0.0f : kEx2EarlyMask);
            const float alpha = (l_prev > 0.0f && !tile_has_valid) ? 1.0f : ex2_ftz(alpha_delta);

            const float p_delta = k_valid ? (s_log2 - m_new) : kEx2EarlyMask;
            const float p_val   = ex2_ftz(p_delta);

            // 16-lane half-warp sum reduction (uniform mask -> 0 MATCH.ANY!)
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

        // 4e. Rescale O accumulators and run PV via native HMMA.16816.F32.BF16
        const float alpha0 = s_alpha[grp];
        const float alpha1 = s_alpha[grp + 8];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o_acc[nt][0] *= alpha0;
            o_acc[nt][1] *= alpha0;
            o_acc[nt][2] *= alpha1;
            o_acc[nt][3] *= alpha1;
        }

        // Load P [16, 16] BF16 once per warp via ldmatrix.x4
        uint32_t pa0, pa1, pa2, pa3;
        {
            const __nv_bfloat16* p_ptr = &s_p_bf16[q_r][q_c_off * 8];
            ldmatrix_x4(pa0, pa1, pa2, pa3, smem_u32(p_ptr));
        }

        // Multiply P [16, 16] x V [16, 64] (8 N=8 HMMA tiles owned by warp `warp`)
        const int vr = lane & 15;  // keys 0..15 for ldmatrix.x2.trans
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int v_u4 = warp * 8 + nt;
            uint32_t vb0, vb1;
            const uint4* vp = &s_nope[vr * kNopeU4Stride + (v_u4 ^ (vr & 7))];
            ldmatrix_x2_trans(vb0, vb1, smem_u32(vp));
            mma_m16n8k16_bf16(
                o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
                pa0, pa1, pa2, pa3, vb0, vb1);
        }

        if constexpr (!DUAL_HALF_SMEM) {
            __syncthreads();
        }
    }

    // 5. Epilogue: Normalize O, stage all 16x512 FP32 outputs into dead `s_q_u4` + `s_kv_nope`
    //    (34,816 B >= 32,768 B -> 0 dynamic reg indexing, 0 spills!), then un-rotate ONCE if Trellis!
    __syncthreads();

    float* s_out_f32 = reinterpret_cast<float*>(s_q_u4);  // 16 * 512 floats = 32,768 B
    const float inv_l0 = (s_l[grp]     > 0.0f) ? (1.0f / s_l[grp])     : 0.0f;
    const float inv_l1 = (s_l[grp + 8] > 0.0f) ? (1.0f / s_l[grp + 8]) : 0.0f;
    const int col_in_nt = (lane & 3) * 2;

#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int d = warp * 64 + nt * 8 + col_in_nt;
        s_out_f32[grp * kLatentDim + d + 0]       = o_acc[nt][0] * inv_l0;
        s_out_f32[grp * kLatentDim + d + 1]       = o_acc[nt][1] * inv_l0;
        s_out_f32[(grp + 8) * kLatentDim + d + 0] = o_acc[nt][2] * inv_l1;
        s_out_f32[(grp + 8) * kLatentDim + d + 1] = o_acc[nt][3] * inv_l1;
    }
    __syncthreads();

    if constexpr (WRITE_FINAL) {
        for (int h = 0; h < H_LOCAL; ++h) {
            __nv_bfloat16* dst_h = out_bf16 + static_cast<int64_t>(tok) * out_stride_tok
                                            + static_cast<int64_t>(h) * out_stride_head;
            if constexpr (KV_FMT == KvFormat::TRELLIS_KV_L12) {
                // Un-rotate half 0 [0..255] ONCE via orthogonal FWHT-256
                float v0 = fwht256_cta(s_out_f32[h * kLatentDim + tid], s_fwht, tid);
                dst_h[tid] = __float2bfloat16_rn(v0);
                __syncthreads();
                // Un-rotate half 1 [256..511] ONCE via orthogonal FWHT-256
                float v1 = fwht256_cta(s_out_f32[h * kLatentDim + 256 + tid], s_fwht, tid);
                dst_h[256 + tid] = __float2bfloat16_rn(v1);
                __syncthreads();
            } else {
                // Coalesced BF16x2 store (256 threads x 2 BF16 = 512 dims)
                uint32_t pk = pack_f2_bf16x2(
                    s_out_f32[h * kLatentDim + 2 * tid + 0],
                    s_out_f32[h * kLatentDim + 2 * tid + 1]);
                reinterpret_cast<uint32_t*>(dst_h)[tid] = pk;
            }
        }
    } else {
        // Split-K partial output (kept in FWHT-256 rotated space for Trellis-KV -> un-rotated ONCE in combine!)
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

// ---------------------------------------------------------------------------
// Kernel 2: Split-K LSE Combine Kernel (`splits in {2, 4, 8}`)
// ---------------------------------------------------------------------------
// 1 warp per head (4 heads/CTA = 128 threads), 0 SMEM, 0 spills, register-only
// FWHT-256 un-rotation for Trellis-KV!
template <bool IS_TRELLIS>
__global__ void __launch_bounds__(128, 8)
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
    const int tok  = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int h    = static_cast<int>(blockIdx.y) * 4 + warp;
    if (tok >= num_tokens || h >= num_heads) return;

    // 1. Find max base-2 LSE across splits
    float lse_max = kNegInf;
    for (int s = 0; s < num_splits; ++s) {
        const float v = __ldg(partial_lse + (static_cast<int64_t>(s) * num_tokens + tok) * num_heads + h);
        if (v > kEmptyThresh) lse_max = fmaxf(lse_max, v);
    }

    const bool any_valid = (lse_max > kEmptyThresh);
    float denom = 0.0f;
    if (any_valid) {
        for (int s = 0; s < num_splits; ++s) {
            const int64_t idx = (static_cast<int64_t>(s) * num_tokens + tok) * num_heads + h;
            const float lse = __ldg(partial_lse + idx);
            denom += ex2_ftz((lse > kEmptyThresh) ? (lse - lse_max) : kEx2EarlyMask);
        }
    }
    const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

    uint4* dst4 = reinterpret_cast<uint4*>(
        out_bf16 + static_cast<int64_t>(tok) * out_stride_tok
                 + static_cast<int64_t>(h) * out_stride_head);

    // Process half 0 [0..255] then half 1 [256..511] sequentially -> <= 44 regs, 0 spills, 8 CTAs/SM!
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        if (any_valid) {
            const int f4_off = half * 64 + lane * 2;
            for (int s = 0; s < num_splits; ++s) {
                const int64_t idx = (static_cast<int64_t>(s) * num_tokens + tok) * num_heads + h;
                const float lse = __ldg(partial_lse + idx);
                if (lse > kEmptyThresh) {
                    const float w = ex2_ftz(lse - lse_max) * inv_d;
                    const float4* p4 = reinterpret_cast<const float4*>(partial_o + idx * kLatentDim);
                    float4 lo = __ldg(p4 + f4_off + 0);
                    float4 hi = __ldg(p4 + f4_off + 1);
                    a0 = fmaf(w, lo.x, a0); a1 = fmaf(w, lo.y, a1);
                    a2 = fmaf(w, lo.z, a2); a3 = fmaf(w, lo.w, a3);
                    a4 = fmaf(w, hi.x, a4); a5 = fmaf(w, hi.y, a5);
                    a6 = fmaf(w, hi.z, a6); a7 = fmaf(w, hi.w, a7);
                }
            }
        }
        if constexpr (IS_TRELLIS) {
            fwht256_warp_reg8(a0, a1, a2, a3, a4, a5, a6, a7, lane);
        }
        dst4[half * 32 + lane] = make_uint4(
            pack_f2_bf16x2(a0, a1), pack_f2_bf16x2(a2, a3),
            pack_f2_bf16x2(a4, a5), pack_f2_bf16x2(a6, a7));
    }
}

}  // namespace glm54_mla_sm120

// ---------------------------------------------------------------------------
// C Launch API (Locked 36-Arg ABI; All Production TP4/TP8, KV & Dual-Half Modes)
// ---------------------------------------------------------------------------
extern "C" {

cudaError_t glm54_launch_dualbank_mla_sm120(
    int kv_format,                   // 0=NVFP4_DS_MLA (352B), 1=TRELLIS_KV_L12 (400B)
    int nvfp4_layout,                // 0=UPSTREAM_ROPE256_SCALE320, 1=LOCAL_SCALE256_ROPE288
    float nvfp4_latent_global_scale, // <=0.0f => auto (1.0f upstream, 0.015625f local)
    int h_local,                     // 16 (TP4) or 8 (TP8)
    int num_splits,                  // 1, 2, 4, or 8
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
        (num_splits != 1 && num_splits != 2 && num_splits != 4 && num_splits != 8) ||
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
    const float eff_nvfp4_global_scale =
        (nvfp4_latent_global_scale > 0.0f)
            ? nvfp4_latent_global_scale
            : ((nvfp4_layout == static_cast<int>(Nvfp4Layout::LOCAL_SCALE256_ROPE288))
                   ? 0.015625f  // 2^-6 for LOCAL_SCALE256_ROPE288
                   : 1.0f);     // 1.0f for UPSTREAM_ROPE256_SCALE320

    const dim3 grid(static_cast<unsigned>(num_tokens), static_cast<unsigned>(num_splits), 1u);
    const dim3 block(kThreads, 1u, 1u);
    const bool write_final = (num_splits == 1);

    auto run_decode = [&]<KvFormat FMT, Nvfp4Layout LAY, int HL, bool WF, bool DH>() -> cudaError_t {
        size_t dyn_smem = DH ? kDualHalfSmemBytes : 0u;
        if constexpr (DH) {
            cudaError_t err = cudaFuncSetAttribute(
                k_glm54_dualbank_mla_sm120<FMT, LAY, HL, WF, DH>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(dyn_smem));
            if (err != cudaSuccess) return err;
        }
        k_glm54_dualbank_mla_sm120<FMT, LAY, HL, WF, DH><<<grid, block, dyn_smem, stream>>>(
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
            num_tokens, num_splits, page_shift, sm_scale, eff_nvfp4_global_scale);
        return cudaGetLastError();
    };

    auto dispatch_wf_dh = [&]<KvFormat FMT, Nvfp4Layout LAY, int HL>() -> cudaError_t {
        if (write_final) {
            return dual_half_smem
                ? run_decode.template operator()<FMT, LAY, HL, true, true>()
                : run_decode.template operator()<FMT, LAY, HL, true, false>();
        }
        return dual_half_smem
            ? run_decode.template operator()<FMT, LAY, HL, false, true>()
            : run_decode.template operator()<FMT, LAY, HL, false, false>();
    };

    cudaError_t err = cudaErrorNotSupported;
    if (kv_format == static_cast<int>(KvFormat::NVFP4_DS_MLA)) {
        if (nvfp4_layout == static_cast<int>(Nvfp4Layout::UPSTREAM_ROPE256_SCALE320)) {
            err = (h_local == 16)
                ? dispatch_wf_dh.template operator()<KvFormat::NVFP4_DS_MLA, Nvfp4Layout::UPSTREAM_ROPE256_SCALE320, 16>()
                : dispatch_wf_dh.template operator()<KvFormat::NVFP4_DS_MLA, Nvfp4Layout::UPSTREAM_ROPE256_SCALE320, 8>();
        } else {
            err = (h_local == 16)
                ? dispatch_wf_dh.template operator()<KvFormat::NVFP4_DS_MLA, Nvfp4Layout::LOCAL_SCALE256_ROPE288, 16>()
                : dispatch_wf_dh.template operator()<KvFormat::NVFP4_DS_MLA, Nvfp4Layout::LOCAL_SCALE256_ROPE288, 8>();
        }
    } else {
        err = (h_local == 16)
            ? dispatch_wf_dh.template operator()<KvFormat::TRELLIS_KV_L12, Nvfp4Layout::UPSTREAM_ROPE256_SCALE320, 16>()
            : dispatch_wf_dh.template operator()<KvFormat::TRELLIS_KV_L12, Nvfp4Layout::UPSTREAM_ROPE256_SCALE320, 8>();
    }
    if (err != cudaSuccess || write_final) return err;

    // 2nd-pass Split-K LSE combine (applies FWHT-256 un-rotation ONCE if Trellis-KV)
    const dim3 cgrid(static_cast<unsigned>(num_tokens), static_cast<unsigned>((h_local + 3) / 4), 1u);
    if (kv_format == static_cast<int>(KvFormat::TRELLIS_KV_L12)) {
        glm54_dualbank_mla_combine_sm120<true><<<cgrid, 128, 0, stream>>>(
            reinterpret_cast<const float*>(partial_o),
            reinterpret_cast<const float*>(partial_lse),
            reinterpret_cast<__nv_bfloat16*>(out_ptr), out_stride_tok, out_stride_head,
            num_tokens, h_local, num_splits);
    } else {
        glm54_dualbank_mla_combine_sm120<false><<<cgrid, 128, 0, stream>>>(
            reinterpret_cast<const float*>(partial_o),
            reinterpret_cast<const float*>(partial_lse),
            reinterpret_cast<__nv_bfloat16*>(out_ptr), out_stride_tok, out_stride_head,
            num_tokens, h_local, num_splits);
    }
    return cudaGetLastError();
}

}  // extern "C"
