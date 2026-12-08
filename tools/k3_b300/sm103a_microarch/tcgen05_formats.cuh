// B300 (sm_103a) tcgen05 Runtime `idesc` Format Selectors & Bit-Exact Reference Quantizers.
//
// Opt-in helpers exposing silicon-verified B300 `tcgen05` (`UTCQMMA` / `UTCOMMA`) runtime
// `idesc` encodings with fail-closed numerical guardrails:
//   - MX-E3M4 (`UTCQMMA`, `af=2`, block32 `UE8M0`): mandatory `[-30.0, +30.0]` hard clamp
//     (`0x7E` / `0xFE`) preventing hardware `0x7F` / `0xFF` NaN (`+6.02 dB` / `4.00x` lower MSE
//     vs official MXFP8 E4M3 at 100.0% throughput).
//   - NVINT4 (`UTCOMMA`, `E0M3`, `af=0`, block16 `UE4M3` or `UE8M0`): sign-magnitude integers
//     `{0..+7, -0..-7}`. Strictly block16 (`4X`): block32 `.E8` 2X traps `CUDA 715`.
//   - MIX-FP4 (`UTCOMMA`, `af=0, bf=1` or `af=1, bf=0`, block16 `UE4M3`): single-instruction
//     E0M3 x E2M1 hybrid at 100.0% NVFP4 throughput.
//   - MXFP4 `k_size=1` (`UTCOMMA`, `kind::mxf4.block_scale.block32`, `af=1, bf=1, sf=1, k_size=1`):
//     `K=96` per instruction (`-33%` UTCOMMA issues vs `K=64`).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

namespace moet_b300 {

// ---------------------------------------------------------------------------
// Hardware format constants (verified on NVIDIA B300 SXM6 AC, sm_103a)
// ---------------------------------------------------------------------------

// UTCQMMA (`kind::mxf8f6f4.block_scale`) operand format codes (`idesc[9:7]`, `idesc[12:10]`)
// Silicon-verified on B300 (`sm_103a`): af=3 is E2M3 (6-bit), af=4 is E3M2 (6-bit), af=5 is E2M1 (4-bit W4A8).
constexpr int kTcgen05Fp8E4M3 = 0;
constexpr int kTcgen05Fp8E5M2 = 1;
constexpr int kTcgen05Fp8E3M4 = 2;  // MX-E3M4: 0x7F / 0xFF are hardware NaN -> max finite = 30.0!
constexpr int kTcgen05Fp6E2M3 = 3;  // OCP E2M3 (6-bit, max finite = 7.5, 3 mantissa bits, no NaN)
constexpr int kTcgen05Fp6E3M2 = 4;  // OCP E3M2 (6-bit, max finite = 28.0, 2 mantissa bits, no NaN)
constexpr int kTcgen05Mxf8E2M1 = 5;  // OCP E2M1 (4-bit, max finite = 6.0) inside mxf8f6f4.block_scale (native W4A8!)

// TMA `CU_TENSOR_MAP_DATA_TYPE_16U6_ALIGN16B` unpacks 16x6-bit (12 B GMEM) -> 16 B SMEM (4 B gap untouched).
// TMA `CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B` unpacks 16x4-bit (8 B GMEM) -> 16 B SMEM (8 B gap untouched).
// CRITICAL: `mbarrier.arrive.expect_tx` MUST pass global bytes (`12,288` for 16U6 / `8,192` for 16U4 on 128x128), NOT SMEM bytes (`16,384`)!
constexpr uint32_t kTma16U6Tile128x128TxBytes = 12288u;
constexpr uint32_t kTma16U4Tile128x128TxBytes = 8192u;

// UTCOMMA (`kind::mxf4nvf4.block_scale.block16` / `kind::mxf4.block_scale.block32`) format codes
constexpr int kTcgen05Fp4E0M3 = 0;  // NVINT4 sign-magnitude integer (block16 ONLY!)
constexpr int kTcgen05Fp4E2M1 = 1;  // Official NVFP4 / MXFP4 E2M1

// Block-scale format bit (`idesc[23]`)
constexpr int kTcgen05ScaleUE4M3 = 0;
constexpr int kTcgen05ScaleUE8M0 = 1;

// Numerical hard-clamp ceilings
constexpr float kE4M3MaxFinite = 448.0f;
constexpr float kE3M4MaxFinite = 30.0f;  // 0x7E = +30.0, 0xFE = -30.0; 0x7F/0xFF = NaN!
constexpr float kE2M3MaxFinite = 7.5f;   // 6-bit E2M3 (0x1F = +7.5, 0x3F = -7.5, no NaN)
constexpr float kE2M1MaxFinite = 6.0f;
constexpr float kE0M3MaxFinite = 7.0f;

enum class Tcgen05FormatId : int {
    kMxfp8E4M3 = 0,          // Official MXFP8 (E4M3 x E4M3, b32 UE8M0)
    kMxE3M4 = 1,             // MX-E3M4 (E3M4 x E3M4, b32 UE8M0, clamp +-30.0)
    kMixFp8E3M4xE4M3 = 2,    // MIX-FP8 (E3M4 x E4M3, b32 UE8M0)
    kMixFp8E3M4xE5M2 = 3,    // MIX-FP8 (E3M4 x E5M2, b32 UE8M0, training backward)
    kNvfp4E2M1 = 4,          // Official NVFP4 (E2M1 x E2M1, b16 UE4M3)
    kNvint4E0M3 = 5,         // NVINT4 (E0M3 x E0M3, b16 UE4M3)
    kNvint4E0M3Ue8m0 = 6,    // NVINT4 (E0M3 x E0M3, b16 UE8M0)
    kMixFp4E0M3xE2M1 = 7,    // MIX-FP4 (E0M3 W x E2M1 A, b16 UE4M3)
    kMixFp4E2M1xE0M3 = 8,    // MIX-FP4 (E2M1 W x E0M3 A, b16 UE4M3)
    kMxfp4B32K64 = 9,        // Official MXFP4 (E2M1 x E2M1, b32 UE8M0, k_size=0 K=64)
    kMxfp4B32K96 = 10,       // B300 MXFP4 k_size=1 (E2M1 x E2M1, b32 UE8M0, K=96)
    kW6A8E2M3xE3M4 = 11,     // B300 W6A8 (af=3 E2M3 6-bit W via TMA 16U6 x bf=2 E3M4 8-bit A, b32 UE8M0)
    kW4A8E2M1xE3M4 = 12,     // B300 W4A8 (af=5 E2M1 4-bit W via TMA 16U4 x bf=2 E3M4 8-bit A, b32 UE8M0)
    kW4A8E2M1xE4M3 = 13,     // B300/SM120 W4A8-E4M3 (af=5 E2M1 4-bit W via TMA 16U4 x bf=0 E4M3 8-bit A, b32 UE8M0)
};

// ---------------------------------------------------------------------------
// 32-bit block-scaled `tcgen05` `idesc` builder (host + device constexpr)
// ---------------------------------------------------------------------------
// Bit layout for `kind::mxf8f6f4.block_scale`, `kind::mxf4nvf4.block_scale.block16`,
// and `kind::mxf4.block_scale.block32`:
//   [2]     sparse (`0x4`, `sparsity_enable`: 0 = dense, 1 = 2:4 sparse)
//           CRITICAL `sm_103a` hardware trap: issuing `tcgen05.mma.sp` with `idesc[2] == 0`
//           does NOT trap — hardware silently ignores sparsity metadata and executes dense (0, 1).
//           Always set `sparse=1` (or validate via `is_valid_tcgen05_sparse_idesc` /
//           `assert_tcgen05_sparse_idesc`) whenever issuing `tcgen05.mma.sp`.
//   [5:4]   sfb_id (0..3)
//   [9:7]   a_format (af)
//   [12:10] b_format (bf)
//   [15]    a_major (0 = K-major, 1 = MN-major)
//   [16]    b_major (0 = K-major, 1 = MN-major)
//   [22:17] n_dim = N / 8
//   [23]    sf_format (0 = UE4M3, 1 = UE8M0)
//   [28:24] m_dim = M / 16
//   [30:29] sfa_id (0..3)
//   [31]    k_size (0 = K=32/64; 1 = K=96 for mxf4.b32)
constexpr uint32_t kTcgen05IdescSparseBit = 2u;
constexpr uint32_t kTcgen05IdescSparseMask = (1u << kTcgen05IdescSparseBit);  // 0x4

__host__ __device__ __forceinline__ constexpr bool is_valid_tcgen05_sparse_idesc(
    uint32_t idesc,
    bool sparse = true
) {
    return sparse ? ((idesc & kTcgen05IdescSparseMask) != 0u)
                  : ((idesc & kTcgen05IdescSparseMask) == 0u);
}

// Fail-closed compile-time validator for `tcgen05.mma.sp` / dense `tcgen05.mma` descriptors.
template <uint32_t kIdesc, bool kSparse = true>
__host__ __device__ __forceinline__ constexpr uint32_t validate_tcgen05_sparse_idesc_ct() {
    static_assert(
        !kSparse || ((kIdesc & kTcgen05IdescSparseMask) != 0u),
        "tcgen05.mma.sp requires idesc bit 2 (0x4, sparsity_enable) == 1; "
        "bit 2 == 0 silently ignores metadata and executes dense (0, 1) on sm_103a");
    static_assert(
        kSparse || ((kIdesc & kTcgen05IdescSparseMask) == 0u),
        "dense tcgen05.mma requires idesc bit 2 (0x4, sparsity_enable) == 0");
    return kIdesc;
}

// Fail-closed runtime guard for dynamic `idesc` words before issuing `tcgen05.mma.sp`.
__host__ __device__ __forceinline__ uint32_t assert_tcgen05_sparse_idesc(
    uint32_t idesc,
    bool sparse = true
) {
    if (!is_valid_tcgen05_sparse_idesc(idesc, sparse)) {
#if defined(__CUDA_ARCH__)
        __trap();
#else
        __builtin_trap();
#endif
    }
    return idesc;
}

__host__ __device__ __forceinline__ constexpr uint32_t make_tcgen05_block_scale_idesc(
    int a_format,
    int b_format,
    int sf_format,
    int m_tile,
    int n_tile,
    int sfa_id = 0,
    int sfb_id = 0,
    int k_size = 0,
    int sparse = 0,
    int a_major = 0,
    int b_major = 0
) {
    const uint32_t m_dim = static_cast<uint32_t>(m_tile / 16) & 0x1Fu;
    const uint32_t n_dim = static_cast<uint32_t>(n_tile / 8) & 0x3Fu;
    return (static_cast<uint32_t>(sparse & 1) << kTcgen05IdescSparseBit)
         | (static_cast<uint32_t>(sfb_id & 3) << 4)
         | (static_cast<uint32_t>(a_format & 7) << 7)
         | (static_cast<uint32_t>(b_format & 7) << 10)
         | (static_cast<uint32_t>(a_major & 1) << 15)
         | (static_cast<uint32_t>(b_major & 1) << 16)
         | (n_dim << 17)
         | (static_cast<uint32_t>(sf_format & 1) << 23)
         | (m_dim << 24)
         | (static_cast<uint32_t>(sfa_id & 3) << 29)
         | (static_cast<uint32_t>(k_size & 1) << 31);
}

// Sparse-only builder: unconditionally sets `idesc[2]` (`0x4`, `sparsity_enable`) = 1.
__host__ __device__ __forceinline__ constexpr uint32_t make_tcgen05_sparse_block_scale_idesc(
    int a_format,
    int b_format,
    int sf_format,
    int m_tile,
    int n_tile,
    int sfa_id = 0,
    int sfb_id = 0,
    int k_size = 0,
    int a_major = 0,
    int b_major = 0
) {
    return make_tcgen05_block_scale_idesc(
        a_format, b_format, sf_format, m_tile, n_tile, sfa_id, sfb_id, k_size, /*sparse=*/1, a_major, b_major);
}

__host__ __device__ __forceinline__ constexpr uint32_t make_tcgen05_idesc_for_format(
    Tcgen05FormatId fmt,
    int m_tile,
    int n_tile,
    int sfa_id = 0,
    int sfb_id = 0,
    int sparse = 0
) {
    switch (fmt) {
        case Tcgen05FormatId::kMxfp8E4M3:
            return make_tcgen05_block_scale_idesc(
                kTcgen05Fp8E4M3, kTcgen05Fp8E4M3, kTcgen05ScaleUE8M0, m_tile, n_tile, sfa_id, sfb_id, 0, sparse);
        case Tcgen05FormatId::kMxE3M4:
            return make_tcgen05_block_scale_idesc(
                kTcgen05Fp8E3M4, kTcgen05Fp8E3M4, kTcgen05ScaleUE8M0, m_tile, n_tile, sfa_id, sfb_id, 0, sparse);
        case Tcgen05FormatId::kMixFp8E3M4xE4M3:
            return make_tcgen05_block_scale_idesc(
                kTcgen05Fp8E3M4, kTcgen05Fp8E4M3, kTcgen05ScaleUE8M0, m_tile, n_tile, sfa_id, sfb_id, 0, sparse);
        case Tcgen05FormatId::kMixFp8E3M4xE5M2:
            return make_tcgen05_block_scale_idesc(
                kTcgen05Fp8E3M4, kTcgen05Fp8E5M2, kTcgen05ScaleUE8M0, m_tile, n_tile, sfa_id, sfb_id, 0, sparse);
        case Tcgen05FormatId::kNvfp4E2M1:
            return make_tcgen05_block_scale_idesc(
                kTcgen05Fp4E2M1, kTcgen05Fp4E2M1, kTcgen05ScaleUE4M3, m_tile, n_tile, sfa_id, sfb_id, 0, sparse);
        case Tcgen05FormatId::kNvint4E0M3:
            return make_tcgen05_block_scale_idesc(
                kTcgen05Fp4E0M3, kTcgen05Fp4E0M3, kTcgen05ScaleUE4M3, m_tile, n_tile, sfa_id, sfb_id, 0, sparse);
        case Tcgen05FormatId::kNvint4E0M3Ue8m0:
            return make_tcgen05_block_scale_idesc(
                kTcgen05Fp4E0M3, kTcgen05Fp4E0M3, kTcgen05ScaleUE8M0, m_tile, n_tile, sfa_id, sfb_id, 0, sparse);
        case Tcgen05FormatId::kMixFp4E0M3xE2M1:
            return make_tcgen05_block_scale_idesc(
                kTcgen05Fp4E0M3, kTcgen05Fp4E2M1, kTcgen05ScaleUE4M3, m_tile, n_tile, sfa_id, sfb_id, 0, sparse);
        case Tcgen05FormatId::kMixFp4E2M1xE0M3:
            return make_tcgen05_block_scale_idesc(
                kTcgen05Fp4E2M1, kTcgen05Fp4E0M3, kTcgen05ScaleUE4M3, m_tile, n_tile, sfa_id, sfb_id, 0, sparse);
        case Tcgen05FormatId::kMxfp4B32K64:
            return make_tcgen05_block_scale_idesc(
                kTcgen05Fp4E2M1, kTcgen05Fp4E2M1, kTcgen05ScaleUE8M0, m_tile, n_tile, sfa_id, sfb_id, 0, sparse);
        case Tcgen05FormatId::kMxfp4B32K96:
            return make_tcgen05_block_scale_idesc(
                kTcgen05Fp4E2M1, kTcgen05Fp4E2M1, kTcgen05ScaleUE8M0, m_tile, n_tile, 0, 0, 1, sparse);
        case Tcgen05FormatId::kW6A8E2M3xE3M4:
            return make_tcgen05_block_scale_idesc(
                kTcgen05Fp6E2M3, kTcgen05Fp8E3M4, kTcgen05ScaleUE8M0, m_tile, n_tile, sfa_id, sfb_id, 0, sparse);
        case Tcgen05FormatId::kW4A8E2M1xE3M4:
            return make_tcgen05_block_scale_idesc(
                kTcgen05Mxf8E2M1, kTcgen05Fp8E3M4, kTcgen05ScaleUE8M0, m_tile, n_tile, sfa_id, sfb_id, 0, sparse);
        case Tcgen05FormatId::kW4A8E2M1xE4M3:
            return make_tcgen05_block_scale_idesc(
                kTcgen05Mxf8E2M1, kTcgen05Fp8E4M3, kTcgen05ScaleUE8M0, m_tile, n_tile, sfa_id, sfb_id, 0, sparse);
    }
    return 0u;
}

// Fail-closed cross-architecture (`sm_103a` == `sm_120a`) RLVR determinism predicate.
// Enforces zero Split-K (`split_k == 1`) and hard-rejects `kMxfp4B32K96` / `k_size == 1`
// (`19.92%` varying-scale divergence vs `K=64` & SM120 `OMMA.SF`).
__host__ __device__ __forceinline__ constexpr bool is_rlvr_cross_arch_deterministic(
    Tcgen05FormatId fmt,
    int split_k = 1,
    int k_size = 0
) {
    if (split_k != 1 || k_size != 0) {
        return false;
    }
    switch (fmt) {
        case Tcgen05FormatId::kMxfp8E4M3:
        case Tcgen05FormatId::kMxE3M4:
        case Tcgen05FormatId::kNvfp4E2M1:
        case Tcgen05FormatId::kMxfp4B32K64:
        case Tcgen05FormatId::kW4A8E2M1xE3M4:
        case Tcgen05FormatId::kW4A8E2M1xE4M3:
            return true;
        case Tcgen05FormatId::kMxfp4B32K96:
        default:
            return false;
    }
}

__host__ __device__ __forceinline__ void assert_rlvr_cross_arch_deterministic(
    Tcgen05FormatId fmt,
    int split_k = 1,
    int k_size = 0
) {
    if (!is_rlvr_cross_arch_deterministic(fmt, split_k, k_size)) {
#if defined(__CUDA_ARCH__)
        __trap();
#else
        __builtin_trap();
#endif
    }
}

// ---------------------------------------------------------------------------
// Bit-exact host+device encoders / decoders (silicon-verified on sm_103a)
// ---------------------------------------------------------------------------

__host__ __device__ __forceinline__ float decode_ue8m0(uint8_t b) {
    if (b == 0xFFu) return NAN;
    return ldexpf(1.0f, static_cast<int>(b) - 127);
}

__host__ __device__ __forceinline__ uint8_t encode_ue8m0_from_amax(float amax, float max_val) {
    if (amax <= 0.0f) return 127u;
    int e = static_cast<int>(ceilf(log2f(amax / max_val)));
    if (e < -126) e = -126;
    if (e > 127) e = 127;
    return static_cast<uint8_t>(e + 127);
}

__host__ __device__ __forceinline__ float decode_e4m3(uint8_t x) {
    const int s = (x >> 7) & 1;
    const int e = (x >> 3) & 0xF;
    const int m = x & 0x7;
    if (e == 15 && m == 7) return NAN;
    const float v = (e == 0) ? ldexpf(static_cast<float>(m), -9)
                             : ldexpf(static_cast<float>(8 + m), e - 10);
    return s ? -v : v;
}

__host__ __device__ __forceinline__ uint8_t encode_e4m3_rn(float x) {
    const uint8_t s = (x < 0.0f) ? 0x80u : 0x00u;
    const float ax = fabsf(x);
    if (ax >= kE4M3MaxFinite) return static_cast<uint8_t>(s | 0x7Eu);
    if (ax == 0.0f) return 0x00u;
    if (ax < 0.015625f) {
        const int q = static_cast<int>(rintf(ax * 512.0f));
        if (q >= 8) return static_cast<uint8_t>(s | 0x08u);
        return (q == 0) ? 0x00u : static_cast<uint8_t>(s | static_cast<uint8_t>(q));
    }
    uint32_t u = 0;
    memcpy(&u, &ax, 4);
    int ef = static_cast<int>((u >> 23) & 0xFFu) - 127;
    const uint32_t mf = u & 0x7FFFFFu;
    uint32_t m3 = mf >> 20;
    const uint32_t rem = mf & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) {
        if (++m3 == 8u) {
            m3 = 0u;
            ++ef;
        }
    }
    const int e = ef + 7;
    if (e > 15 || (e == 15 && m3 >= 7u)) return static_cast<uint8_t>(s | 0x7Eu);
    if (e <= 0) return static_cast<uint8_t>(s | 0x08u);
    return static_cast<uint8_t>(s | ((e << 3) | m3));
}

__host__ __device__ __forceinline__ float decode_ue4m3(uint8_t x) {
    return decode_e4m3(static_cast<uint8_t>(x & 0x7Fu));
}

__host__ __device__ __forceinline__ uint8_t encode_ue4m3_rn(float x) {
    if (x <= 0.0f) return 0x38u;
    if (x >= kE4M3MaxFinite) return 0x7Eu;
    uint8_t c = static_cast<uint8_t>(encode_e4m3_rn(x) & 0x7Fu);
    if (c == 0x00u) c = 0x01u;
    if (c > 0x7Eu) c = 0x7Eu;
    return c;
}

__host__ __device__ __forceinline__ float decode_e3m4(uint8_t x) {
    const int s = (x >> 7) & 1;
    const int e = (x >> 4) & 0x7;
    const int m = x & 0xF;
    if (e == 7 && m == 15) return NAN;  // Silicon verified: 0x7F and 0xFF are NaN!
    const float v = (e == 0) ? ldexpf(static_cast<float>(m), -6)
                             : ldexpf(static_cast<float>(16 + m), e - 7);
    return s ? -v : v;
}

// Mandatory [-30.0, +30.0] hard clamp prevents 0x7F / 0xFF NaN emission on sm_103a & sm_120.
__host__ __device__ __forceinline__ uint8_t encode_e3m4_rn(float x) {
    if (!(x == x)) return 0x00u;  // Guard NaN input to +0.0 instead of 0x7F
    const uint8_t s = (x < 0.0f) ? 0x80u : 0x00u;
    const float ax = fabsf(x);
    if (ax >= kE3M4MaxFinite) return static_cast<uint8_t>(s | 0x7Eu);
    if (ax == 0.0f) return 0x00u;
    if (ax < 0.25f) {
        const int q = static_cast<int>(rintf(ax * 64.0f));
        if (q >= 16) return static_cast<uint8_t>(s | 0x10u);
        return (q == 0) ? 0x00u : static_cast<uint8_t>(s | static_cast<uint8_t>(q));
    }
    uint32_t u = 0;
    memcpy(&u, &ax, 4);
    int ef = static_cast<int>((u >> 23) & 0xFFu) - 127;
    const uint32_t mf = u & 0x7FFFFFu;
    uint32_t m4 = mf >> 19;
    const uint32_t rem = mf & 0x7FFFFu;
    if (rem > 0x40000u || (rem == 0x40000u && (m4 & 1u))) {
        if (++m4 == 16u) {
            m4 = 0u;
            ++ef;
        }
    }
    const int e = ef + 3;
    if (e > 7 || (e == 7 && m4 >= 15u)) return static_cast<uint8_t>(s | 0x7Eu);
    if (e <= 0) return static_cast<uint8_t>(s | 0x10u);
    return static_cast<uint8_t>(s | ((e << 4) | m4));
}

__host__ __device__ __forceinline__ float decode_e2m3(uint8_t c6) {
    const int s = (c6 >> 5) & 1;
    const int e = (c6 >> 3) & 3;
    const int m = c6 & 7;
    const float v = (e == 0) ? ldexpf(static_cast<float>(m), -3)
                             : ldexpf(static_cast<float>(8 + m), e - 4);
    return s ? -v : v;
}

__host__ __device__ __forceinline__ uint8_t encode_e2m3_rn(float x) {
    if (!(x == x)) return 0u;
    const uint8_t s = (x < 0.0f) ? 0x20u : 0x00u;
    const float ax = fabsf(x);
    if (ax >= kE2M3MaxFinite) return static_cast<uint8_t>(s | 0x1Fu);
    if (ax == 0.0f) return 0u;
    if (ax < 1.0f) {
        const int q = static_cast<int>(rintf(ax * 8.0f));
        if (q >= 8) return static_cast<uint8_t>(s | 0x08u);
        return (q == 0) ? 0u : static_cast<uint8_t>(s | static_cast<uint8_t>(q));
    }
    uint32_t u = 0;
    memcpy(&u, &ax, 4);
    int ef = static_cast<int>((u >> 23) & 0xFFu) - 127;
    const uint32_t mf = u & 0x7FFFFFu;
    uint32_t m3 = mf >> 20;
    const uint32_t rem = mf & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) {
        if (++m3 == 8u) {
            m3 = 0u;
            ++ef;
        }
    }
    const int e = ef + 1;
    if (e > 3) return static_cast<uint8_t>(s | 0x1Fu);
    if (e <= 0) return static_cast<uint8_t>(s | 0x08u);
    return static_cast<uint8_t>(s | ((e << 3) | m3));
}

__host__ __device__ __forceinline__ float decode_e2m1(uint8_t nib) {
    constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kLut[nib & 7u];
    return (nib & 8u) ? -v : v;
}

__host__ __device__ __forceinline__ uint8_t encode_e2m1_rn(float x) {
    const uint8_t s = (x < 0.0f) ? 8u : 0u;
    const float ax = fabsf(x);
    uint8_t code = 7u;
    if (ax <= 0.25f) code = 0u;
    else if (ax < 0.75f) code = 1u;
    else if (ax <= 1.25f) code = 2u;
    else if (ax < 1.75f) code = 3u;
    else if (ax <= 2.50f) code = 4u;
    else if (ax < 3.50f) code = 5u;
    else if (ax <= 5.00f) code = 6u;
    return (code == 0u) ? 0u : static_cast<uint8_t>(s | code);
}

__host__ __device__ __forceinline__ float decode_e0m3(uint8_t nib) {
    const float v = static_cast<float>(nib & 7u);
    return (nib & 8u) ? -v : v;
}

__host__ __device__ __forceinline__ uint8_t encode_e0m3_rn(float x) {
    if (!(x == x)) return 0u;
    const uint8_t s = (x < 0.0f) ? 8u : 0u;
    int q = static_cast<int>(rintf(fabsf(x)));
    if (q > 7) q = 7;
    return (q == 0) ? 0u : static_cast<uint8_t>(s | static_cast<uint8_t>(q));
}

// Offline MSE-optimal `UE8M0` scale selector + packed 16-byte `E2M1` encoder for one 32-weight block.
// Evaluates `e_ceil + {0, -1, -2}` and returns the optimal `UE8M0` byte while packing 32 nibbles
// (`lo = even k`, `hi = odd k`) into `out_packed16[0..15]` for `TMA 16U4_ALIGN16B` + `UTCQMMA af=5`.
__host__ __device__ __forceinline__ uint8_t encode_ue8m0_e2m1_mse_block32(
    const float* block32,
    uint8_t* out_packed16
) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float ax = fabsf(block32[i]);
        if (ax > amax) amax = ax;
    }
    if (amax == 0.0f) {
        for (int i = 0; i < 16; ++i) out_packed16[i] = 0u;
        return 127u;
    }
    int e_ceil = static_cast<int>(ceilf(log2f(amax / kE2M1MaxFinite)));
    if (e_ceil < -126) e_ceil = -126;
    if (e_ceil > 127) e_ceil = 127;

    float best_err = 3.402823466e+38f;
    int best_e = e_ceil;
    for (int d = 0; d >= -2; --d) {
        int e = e_ceil + d;
        if (e < -126) e = -126;
        const float sc = ldexpf(1.0f, e);
        const float inv_sc = ldexpf(1.0f, -e);
        float err = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float dq = decode_e2m1(encode_e2m1_rn(block32[i] * inv_sc)) * sc;
            const float diff = block32[i] - dq;
            err += diff * diff;
        }
        if (err < best_err) {
            best_err = err;
            best_e = e;
        }
    }
    const float inv_best = ldexpf(1.0f, -best_e);
    for (int i = 0; i < 16; ++i) {
        const uint8_t n0 = encode_e2m1_rn(block32[2 * i] * inv_best) & 0xFu;
        const uint8_t n1 = encode_e2m1_rn(block32[2 * i + 1] * inv_best) & 0xFu;
        out_packed16[i] = static_cast<uint8_t>(n0 | (n1 << 4));
    }
    return static_cast<uint8_t>(best_e + 127);
}

}  // namespace moet_b300
