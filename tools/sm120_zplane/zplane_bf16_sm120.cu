// SPDX-License-Identifier: Apache-2.0
// SM120 Zero-Plane 12+4 (BF16) and 24+8 (FP32) hardware-compressed kernels.
//
// Exploits NVIDIA Blackwell L2-ROP lossless compression (CU_MEM_ALLOCATION_COMP_GENERIC = 1)
// with zero extra logical VRAM and 100% bit-exact reconstruction:
//   - BF16 12+4: bias-shifts magnitude by (bias << 7) mod 2^15, stores lo8 (50%) and mid4 (25%,
//     carrying sign + mag_sh[10:8]) uncompressed, and stores hi4 = (mag_sh[14:11] ^ mode) (25%)
//     into a VMM COMP_GENERIC=1 allocation written by GPU SM coalesced 128-bit stores so L2-ROP
//     assigns Tier-0 Zero-Clear comptags to all-zero 128 B cachelines.
//   - FP32 24+8: stores bytes 0..1 (lo16, 50%) and byte 2 (mid8, 25%) uncompressed, and byte 3
//     XOR mode_b3 (hi8, 25%) in COMP_GENERIC=1.
//
// Build (standalone shared library, zero PyTorch header dependency):
//   nvcc -O3 -std=c++17 -arch=sm_120 -shared -Xcompiler -fPIC \
//        zplane_bf16_sm120.cu -o libzplane_bf16_sm120.so

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>

namespace {

// -----------------------------------------------------------------------------
// Bit-exact BF16 12+4 unpack helpers (valid for all bias in 0..15, mode in 1..15)
// -----------------------------------------------------------------------------
// base16 = (mode << 11) - (bias << 7); guaranteed in [0x0080, 0x7800].
// Because mode >= 1 and bias <= 15, for any element with hi4 == 0 (ms[14:11] == mode),
// ms >= 0x0800 > bias_sh and ms - bias_sh is strictly in [0x0080, 0x7FFF]:
// adding base32 to (m_sp | lo_sp) never borrows or carries into bit 15.
__device__ __forceinline__ uint32_t unpack2_fast_gen(uint32_t lo16, uint32_t mid8, uint32_t base32) {
    uint32_t lo_sp = (lo16 & 0x00FFu) | ((lo16 & 0xFF00u) << 8);
    uint32_t m_sp  = ((mid8 & 0x07u) << 8) | ((mid8 & 0x70u) << 20);
    uint32_t s_sp  = ((mid8 & 0x08u) << 12) | ((mid8 & 0x80u) << 24);
    return (base32 + (m_sp | lo_sp)) | s_sp;
}

__device__ __forceinline__ uint32_t unpack2_full_gen(uint32_t lo16, uint32_t mid8, uint32_t hi8,
                                                     uint32_t bias_sh, uint32_t mode) {
    uint32_t h0 = (hi8 & 0x0Fu) ^ mode;
    uint32_t h1 = ((hi8 >> 4) & 0x0Fu) ^ mode;
    uint32_t w0_sh = (h0 << 11) | ((mid8 & 0x07u) << 8) | (lo16 & 0xFFu);
    uint32_t w1_sh = (h1 << 11) | (((mid8 >> 4) & 0x07u) << 8) | ((lo16 >> 8) & 0xFFu);
    uint32_t w0 = ((w0_sh - bias_sh) & 0x7FFFu) | ((mid8 & 0x08u) << 12);
    uint32_t w1 = ((w1_sh - bias_sh) & 0x7FFFu) | ((mid8 & 0x80u) << 8);
    return w0 | (w1 << 16);
}

__device__ __forceinline__ float dot_bf16x2_f32(uint32_t w_bf2, uint32_t x_bf2, float acc) {
    float w0 = __uint_as_float((w_bf2 & 0xFFFFu) << 16);
    float w1 = __uint_as_float(w_bf2 & 0xFFFF0000u);
    float x0 = __uint_as_float((x_bf2 & 0xFFFFu) << 16);
    float x1 = __uint_as_float(x_bf2 & 0xFFFF0000u);
    acc = fmaf(w0, x0, acc);
    acc = fmaf(w1, x1, acc);
    return acc;
}

// -----------------------------------------------------------------------------
// Un-DCE'd cold-L2 flush kernel
// -----------------------------------------------------------------------------
__global__ void flush_l2_kernel(const uint4* __restrict__ p, size_t n_u4, uint64_t* __restrict__ out) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t st  = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint64_t a = 0;
    for (size_t i = tid; i < (n_u4 >> 1); i += st) {
        uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
        asm volatile(
            "ld.global.L1::evict_first.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
            : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3), "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7)
            : "l"(reinterpret_cast<const char*>(p) + (i << 5)));
        a ^= static_cast<uint64_t>(r0 ^ r1 ^ r2 ^ r3) ^ (static_cast<uint64_t>(r4 ^ r5 ^ r6 ^ r7) << 32);
    }
    for (int off = 16; off > 0; off >>= 1) {
        a ^= __shfl_down_sync(0xffffffffu, a, off);
    }
    if ((threadIdx.x & 31) == 0) {
        atomicXor(reinterpret_cast<unsigned long long*>(&out[blockIdx.x & 255]),
                  static_cast<unsigned long long>(a));
    }
}

// -----------------------------------------------------------------------------
// Fast GPU Auto-Calibrator for BF16 12+4: optimal (bias in 0..15, mode in 1..15)
// Scratch layout (uint32_t* scratch, >= 512 uint32s):
//   [0..255]   : hist[bias * 16 + nibble] (uint32)
//   [256..271] : best_mode[bias] (uint32)
//   [272..303] : zlines[16] as uint64_t (at offset 272 -> 16*2 = 32 uint32s)
//   [304..335] : zelems[16] as uint64_t (at offset 304 -> 16*2 = 32 uint32s)
// -----------------------------------------------------------------------------
__global__ void calib_bf16_hist_kernel(const uint16_t* __restrict__ W, size_t total_lines,
                                       size_t sample_lines, uint32_t* __restrict__ hist_out) {
    __shared__ uint32_t s_hist[256];
    if (threadIdx.x < 256) {
        s_hist[threadIdx.x] = 0;
    }
    __syncthreads();

    // Sample 64 weights per 256-weight line (stride 4) across evenly-spaced lines.
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t st  = static_cast<size_t>(gridDim.x) * blockDim.x;
    size_t total_pts = sample_lines * 64;
    for (size_t idx = tid; idx < total_pts; idx += st) {
        size_t s = idx >> 6;
        size_t j = (idx & 63) << 2;
        size_t l = (s * total_lines) / sample_lines;
        uint32_t mag = static_cast<uint32_t>(W[l * 256 + j]) & 0x7FFFu;
        #pragma unroll
        for (uint32_t b = 0; b < 16; ++b) {
            uint32_t ms = (mag + (b << 7)) & 0x7FFFu;
            uint32_t hi = (ms >> 11) & 15u;
            atomicAdd(&s_hist[b * 16 + hi], 1u);
        }
    }
    __syncthreads();

    if (threadIdx.x < 256 && s_hist[threadIdx.x] > 0) {
        atomicAdd(&hist_out[threadIdx.x], s_hist[threadIdx.x]);
    }
}

__global__ void calib_bf16_pick_modes_kernel(const uint32_t* __restrict__ hist,
                                             uint32_t* __restrict__ best_mode_out) {
    uint32_t b = threadIdx.x;
    if (b < 16) {
        uint32_t bm = 1;
        uint32_t bv = hist[b * 16 + 1];
        for (uint32_t m = 2; m < 16; ++m) {
            uint32_t v = hist[b * 16 + m];
            if (v > bv) {
                bv = v;
                bm = m;
            }
        }
        best_mode_out[b] = bm;
    }
}

__global__ void calib_bf16_count_lines_kernel(const uint16_t* __restrict__ W, size_t total_lines,
                                              size_t sample_lines,
                                              const uint32_t* __restrict__ best_mode,
                                              unsigned long long* __restrict__ zlines_out,
                                              unsigned long long* __restrict__ zelems_out) {
    __shared__ uint32_t s_bm[16];
    __shared__ unsigned long long s_zl[16];
    __shared__ unsigned long long s_ze[16];
    if (threadIdx.x < 16) {
        s_bm[threadIdx.x] = best_mode[threadIdx.x];
        s_zl[threadIdx.x] = 0;
        s_ze[threadIdx.x] = 0;
    }
    __syncthreads();

    int warp_in_blk = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int warps_per_blk = blockDim.x >> 5;
    size_t warp_id = static_cast<size_t>(blockIdx.x) * warps_per_blk + warp_in_blk;
    size_t total_warps = static_cast<size_t>(gridDim.x) * warps_per_blk;

    for (size_t s = warp_id; s < sample_lines; s += total_warps) {
        size_t l = (s * total_lines) / sample_lines;
        // Each lane loads 8 consecutive BF16 weights (16 bytes); 32 lanes = 256 weights = 128B hi4 line.
        const uint4* lp = reinterpret_cast<const uint4*>(W + l * 256);
        uint4 v = lp[lane];
        uint32_t w8[8] = {
            v.x & 0xFFFFu, v.x >> 16,
            v.y & 0xFFFFu, v.y >> 16,
            v.z & 0xFFFFu, v.z >> 16,
            v.w & 0xFFFFu, v.w >> 16,
        };
        #pragma unroll
        for (uint32_t b = 0; b < 16; ++b) {
            uint32_t bm = s_bm[b];
            uint32_t bsh = b << 7;
            uint32_t cnt = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t ms = ((w8[j] & 0x7FFFu) + bsh) & 0x7FFFu;
                cnt += (((ms >> 11) & 15u) == bm) ? 1u : 0u;
            }
            bool ok = __all_sync(0xffffffffu, cnt == 8u);
            for (int off = 16; off > 0; off >>= 1) {
                cnt += __shfl_down_sync(0xffffffffu, cnt, off);
            }
            if (lane == 0) {
                if (ok) atomicAdd(&s_zl[b], 1ULL);
                if (cnt) atomicAdd(&s_ze[b], static_cast<unsigned long long>(cnt));
            }
        }
    }
    __syncthreads();

    if (threadIdx.x < 16) {
        if (s_zl[threadIdx.x]) atomicAdd(&zlines_out[threadIdx.x], s_zl[threadIdx.x]);
        if (s_ze[threadIdx.x]) atomicAdd(&zelems_out[threadIdx.x], s_ze[threadIdx.x]);
    }
}

// -----------------------------------------------------------------------------
// BF16 12+4 Pack & Unpack (also serves contiguous KV write & read)
// Each thread processes 32 BF16s (64B raw -> 32B lo8 + 16B mid4 + 16B hi4).
// Warp writes 512B contiguous to hi4 (4 x 128B lines) -> L2-ROP Tier-0 Zero-Clear.
// -----------------------------------------------------------------------------
__global__ void pack_bf16_zplane_kernel(const uint32_t* __restrict__ src_bf16,
                                        uint32_t* __restrict__ dst_lo8,
                                        uint32_t* __restrict__ dst_mid4,
                                        uint32_t* __restrict__ dst_hi4,
                                        size_t n_groups32, uint32_t bias_sh, uint32_t mode) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t st  = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t g = tid; g < n_groups32; g += st) {
        const uint32_t* sp = src_bf16 + g * 16;
        uint32_t lo[8], mid[4], hi[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint32_t m_w = 0, h_w = 0;
            uint32_t l_w0 = 0, l_w1 = 0;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t pair = sp[q * 4 + p];
                uint32_t u0 = pair & 0xFFFFu;
                uint32_t u1 = pair >> 16;
                uint32_t ms0 = ((u0 & 0x7FFFu) + bias_sh) & 0x7FFFu;
                uint32_t ms1 = ((u1 & 0x7FFFu) + bias_sh) & 0x7FFFu;
                uint32_t b_lo = (ms0 & 0xFFu) | ((ms1 & 0xFFu) << 8);
                if (p < 2) l_w0 |= (b_lo << (p * 16));
                else       l_w1 |= (b_lo << ((p - 2) * 16));
                uint32_t m0 = ((ms0 >> 8) & 7u) | ((u0 >> 12) & 8u);
                uint32_t m1 = ((ms1 >> 8) & 7u) | ((u1 >> 12) & 8u);
                uint32_t h0 = ((ms0 >> 11) & 15u) ^ mode;
                uint32_t h1 = ((ms1 >> 11) & 15u) ^ mode;
                m_w |= ((m0 | (m1 << 4)) << (p * 8));
                h_w |= ((h0 | (h1 << 4)) << (p * 8));
            }
            lo[q * 2]     = l_w0;
            lo[q * 2 + 1] = l_w1;
            mid[q] = m_w;
            hi[q]  = h_w;
        }
        uint4* lp = reinterpret_cast<uint4*>(dst_lo8 + g * 8);
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};"
                     :: "l"(lp), "r"(lo[0]), "r"(lo[1]), "r"(lo[2]), "r"(lo[3]));
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};"
                     :: "l"(lp + 1), "r"(lo[4]), "r"(lo[5]), "r"(lo[6]), "r"(lo[7]));
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};"
                     :: "l"(dst_mid4 + g * 4), "r"(mid[0]), "r"(mid[1]), "r"(mid[2]), "r"(mid[3]));
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};"
                     :: "l"(dst_hi4 + g * 4), "r"(hi[0]), "r"(hi[1]), "r"(hi[2]), "r"(hi[3]));
    }
}

__global__ void unpack_bf16_zplane_kernel(const uint32_t* __restrict__ wlo,
                                          const uint32_t* __restrict__ wmid,
                                          const uint32_t* __restrict__ whi,
                                          uint32_t* __restrict__ dst_bf16,
                                          size_t n_groups32, uint32_t bias_sh, uint32_t mode,
                                          uint32_t base32) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t st  = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t g = tid; g < n_groups32; g += st) {
        uint32_t l[8], m[4], hi[4];
        asm volatile("ld.global.L1::evict_first.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                     : "=r"(l[0]), "=r"(l[1]), "=r"(l[2]), "=r"(l[3]),
                       "=r"(l[4]), "=r"(l[5]), "=r"(l[6]), "=r"(l[7])
                     : "l"(wlo + g * 8));
        asm volatile("ld.global.L1::evict_first.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(m[0]), "=r"(m[1]), "=r"(m[2]), "=r"(m[3])
                     : "l"(wmid + g * 4));
        asm volatile("ld.global.L1::evict_first.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(hi[0]), "=r"(hi[1]), "=r"(hi[2]), "=r"(hi[3])
                     : "l"(whi + g * 4));
        unsigned mask = __activemask();
        bool allz = __all_sync(mask, (hi[0] | hi[1] | hi[2] | hi[3]) == 0u);
        uint32_t r[16];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint32_t l0 = l[q * 2], l1 = l[q * 2 + 1], mq = m[q], hq = hi[q];
            if (allz) {
                r[q * 4 + 0] = unpack2_fast_gen(l0 & 0xFFFFu, mq & 0xFFu,         base32);
                r[q * 4 + 1] = unpack2_fast_gen(l0 >> 16,     (mq >> 8) & 0xFFu,  base32);
                r[q * 4 + 2] = unpack2_fast_gen(l1 & 0xFFFFu, (mq >> 16) & 0xFFu, base32);
                r[q * 4 + 3] = unpack2_fast_gen(l1 >> 16,     mq >> 24,           base32);
            } else {
                r[q * 4 + 0] = unpack2_full_gen(l0 & 0xFFFFu, mq & 0xFFu,         hq & 0xFFu,         bias_sh, mode);
                r[q * 4 + 1] = unpack2_full_gen(l0 >> 16,     (mq >> 8) & 0xFFu,  (hq >> 8) & 0xFFu,  bias_sh, mode);
                r[q * 4 + 2] = unpack2_full_gen(l1 & 0xFFFFu, (mq >> 16) & 0xFFu, (hq >> 16) & 0xFFu, bias_sh, mode);
                r[q * 4 + 3] = unpack2_full_gen(l1 >> 16,     mq >> 24,           hq >> 24,           bias_sh, mode);
            }
        }
        uint4* dp = reinterpret_cast<uint4*>(dst_bf16 + g * 16);
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(dp + 0), "r"(r[0]),  "r"(r[1]),  "r"(r[2]),  "r"(r[3]));
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(dp + 1), "r"(r[4]),  "r"(r[5]),  "r"(r[6]),  "r"(r[7]));
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(dp + 2), "r"(r[8]),  "r"(r[9]),  "r"(r[10]), "r"(r[11]));
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(dp + 3), "r"(r[12]), "r"(r[13]), "r"(r[14]), "r"(r[15]));
    }
}

// -----------------------------------------------------------------------------
// Paged BF16 KV-cache Zero-Plane write & read (page_elems % 256 == 0)
// 1 CTA per page guarantees coalesced 128B-aligned writes into each page's hi4.
// -----------------------------------------------------------------------------
__global__ void kv_write_pages_zplane_kernel(const uint32_t* __restrict__ src_pages_bf16,
                                             const int32_t* __restrict__ page_ids,
                                             uint32_t* __restrict__ dst_lo8,
                                             uint32_t* __restrict__ dst_mid4,
                                             uint32_t* __restrict__ dst_hi4,
                                             int num_pages, size_t page_elems, int total_pages,
                                             uint32_t bias_sh, uint32_t mode) {
    int p_idx = blockIdx.x;
    if (p_idx >= num_pages) return;
    int pid = page_ids[p_idx];
    if (pid < 0 || pid >= total_pages) return;

    size_t groups_per_page = page_elems >> 5;  // page_elems / 32
    const uint32_t* src_base = src_pages_bf16 + static_cast<size_t>(p_idx) * (page_elems >> 1);
    uint32_t* lo_base  = dst_lo8  + static_cast<size_t>(pid) * (page_elems >> 2);
    uint32_t* mid_base = dst_mid4 + static_cast<size_t>(pid) * (page_elems >> 3);
    uint32_t* hi_base  = dst_hi4  + static_cast<size_t>(pid) * (page_elems >> 3);

    for (size_t g = threadIdx.x; g < groups_per_page; g += blockDim.x) {
        const uint32_t* sp = src_base + g * 16;
        uint32_t lo[8], mid[4], hi[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint32_t m_w = 0, h_w = 0;
            uint32_t l_w0 = 0, l_w1 = 0;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t pair = sp[q * 4 + p];
                uint32_t u0 = pair & 0xFFFFu;
                uint32_t u1 = pair >> 16;
                uint32_t ms0 = ((u0 & 0x7FFFu) + bias_sh) & 0x7FFFu;
                uint32_t ms1 = ((u1 & 0x7FFFu) + bias_sh) & 0x7FFFu;
                uint32_t b_lo = (ms0 & 0xFFu) | ((ms1 & 0xFFu) << 8);
                if (p < 2) l_w0 |= (b_lo << (p * 16));
                else       l_w1 |= (b_lo << ((p - 2) * 16));
                uint32_t m0 = ((ms0 >> 8) & 7u) | ((u0 >> 12) & 8u);
                uint32_t m1 = ((ms1 >> 8) & 7u) | ((u1 >> 12) & 8u);
                uint32_t h0 = ((ms0 >> 11) & 15u) ^ mode;
                uint32_t h1 = ((ms1 >> 11) & 15u) ^ mode;
                m_w |= ((m0 | (m1 << 4)) << (p * 8));
                h_w |= ((h0 | (h1 << 4)) << (p * 8));
            }
            lo[q * 2]     = l_w0;
            lo[q * 2 + 1] = l_w1;
            mid[q] = m_w;
            hi[q]  = h_w;
        }
        uint4* lp = reinterpret_cast<uint4*>(lo_base + g * 8);
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(lp),     "r"(lo[0]), "r"(lo[1]), "r"(lo[2]), "r"(lo[3]));
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(lp + 1), "r"(lo[4]), "r"(lo[5]), "r"(lo[6]), "r"(lo[7]));
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(mid_base + g * 4), "r"(mid[0]), "r"(mid[1]), "r"(mid[2]), "r"(mid[3]));
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(hi_base + g * 4),  "r"(hi[0]),  "r"(hi[1]),  "r"(hi[2]),  "r"(hi[3]));
    }
}

__global__ void kv_read_pages_zplane_kernel(const uint32_t* __restrict__ src_lo8,
                                            const uint32_t* __restrict__ src_mid4,
                                            const uint32_t* __restrict__ src_hi4,
                                            const int32_t* __restrict__ page_ids,
                                            uint32_t* __restrict__ dst_pages_bf16,
                                            int num_pages, size_t page_elems, int total_pages,
                                            uint32_t bias_sh, uint32_t mode, uint32_t base32) {
    int p_idx = blockIdx.x;
    if (p_idx >= num_pages) return;
    int pid = page_ids[p_idx];
    if (pid < 0 || pid >= total_pages) return;

    size_t groups_per_page = page_elems >> 5;
    const uint32_t* lo_base  = src_lo8  + static_cast<size_t>(pid) * (page_elems >> 2);
    const uint32_t* mid_base = src_mid4 + static_cast<size_t>(pid) * (page_elems >> 3);
    const uint32_t* hi_base  = src_hi4  + static_cast<size_t>(pid) * (page_elems >> 3);
    uint32_t* dst_base = dst_pages_bf16 + static_cast<size_t>(p_idx) * (page_elems >> 1);

    for (size_t g = threadIdx.x; g < groups_per_page; g += blockDim.x) {
        uint32_t l[8], m[4], hi[4];
        asm volatile("ld.global.L1::evict_first.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                     : "=r"(l[0]), "=r"(l[1]), "=r"(l[2]), "=r"(l[3]),
                       "=r"(l[4]), "=r"(l[5]), "=r"(l[6]), "=r"(l[7])
                     : "l"(lo_base + g * 8));
        asm volatile("ld.global.L1::evict_first.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(m[0]), "=r"(m[1]), "=r"(m[2]), "=r"(m[3])
                     : "l"(mid_base + g * 4));
        asm volatile("ld.global.L1::evict_first.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(hi[0]), "=r"(hi[1]), "=r"(hi[2]), "=r"(hi[3])
                     : "l"(hi_base + g * 4));
        unsigned mask = __activemask();
        bool allz = __all_sync(mask, (hi[0] | hi[1] | hi[2] | hi[3]) == 0u);
        uint32_t r[16];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint32_t l0 = l[q * 2], l1 = l[q * 2 + 1], mq = m[q], hq = hi[q];
            if (allz) {
                r[q * 4 + 0] = unpack2_fast_gen(l0 & 0xFFFFu, mq & 0xFFu,         base32);
                r[q * 4 + 1] = unpack2_fast_gen(l0 >> 16,     (mq >> 8) & 0xFFu,  base32);
                r[q * 4 + 2] = unpack2_fast_gen(l1 & 0xFFFFu, (mq >> 16) & 0xFFu, base32);
                r[q * 4 + 3] = unpack2_fast_gen(l1 >> 16,     mq >> 24,           base32);
            } else {
                r[q * 4 + 0] = unpack2_full_gen(l0 & 0xFFFFu, mq & 0xFFu,         hq & 0xFFu,         bias_sh, mode);
                r[q * 4 + 1] = unpack2_full_gen(l0 >> 16,     (mq >> 8) & 0xFFu,  (hq >> 8) & 0xFFu,  bias_sh, mode);
                r[q * 4 + 2] = unpack2_full_gen(l1 & 0xFFFFu, (mq >> 16) & 0xFFu, (hq >> 16) & 0xFFu, bias_sh, mode);
                r[q * 4 + 3] = unpack2_full_gen(l1 >> 16,     mq >> 24,           hq >> 24,           bias_sh, mode);
            }
        }
        uint4* dp = reinterpret_cast<uint4*>(dst_base + g * 16);
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(dp + 0), "r"(r[0]),  "r"(r[1]),  "r"(r[2]),  "r"(r[3]));
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(dp + 1), "r"(r[4]),  "r"(r[5]),  "r"(r[6]),  "r"(r[7]));
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(dp + 2), "r"(r[8]),  "r"(r[9]),  "r"(r[10]), "r"(r[11]));
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(dp + 3), "r"(r[12]), "r"(r[13]), "r"(r[14]), "r"(r[15]));
    }
}

// Read-only hash kernels for cold-L2 KV bandwidth & bit-exactness verification
__global__ void kv_read_raw_hash_kernel(const uint32_t* __restrict__ p, size_t n_groups32,
                                        uint64_t* __restrict__ out) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t st  = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint64_t h = 0;
    for (size_t g = tid; g < n_groups32; g += st) {
        uint32_t a[8], b[8];
        asm volatile("ld.global.L1::evict_first.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                     : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]),
                       "=r"(a[4]), "=r"(a[5]), "=r"(a[6]), "=r"(a[7])
                     : "l"(p + g * 16));
        asm volatile("ld.global.L1::evict_first.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                     : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]),
                       "=r"(b[4]), "=r"(b[5]), "=r"(b[6]), "=r"(b[7])
                     : "l"(p + g * 16 + 8));
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            h ^= (static_cast<uint64_t>(a[i]) * 0x9e3779b97f4a7c15ULL) ^ (static_cast<uint64_t>(b[i]) << 17);
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        h ^= __shfl_down_sync(0xffffffffu, h, off);
    }
    if ((threadIdx.x & 31) == 0) {
        atomicXor(reinterpret_cast<unsigned long long*>(&out[blockIdx.x & 255]),
                  static_cast<unsigned long long>(h));
    }
}

__global__ void kv_read_zplane_hash_kernel(const uint32_t* __restrict__ wlo,
                                           const uint32_t* __restrict__ wmid,
                                           const uint32_t* __restrict__ whi,
                                           size_t n_groups32, uint32_t bias_sh, uint32_t mode,
                                           uint32_t base32, uint64_t* __restrict__ out) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t st  = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint64_t hh = 0;
    for (size_t g = tid; g < n_groups32; g += st) {
        uint32_t l[8], m[4], hi[4];
        asm volatile("ld.global.L1::evict_first.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                     : "=r"(l[0]), "=r"(l[1]), "=r"(l[2]), "=r"(l[3]),
                       "=r"(l[4]), "=r"(l[5]), "=r"(l[6]), "=r"(l[7])
                     : "l"(wlo + g * 8));
        asm volatile("ld.global.L1::evict_first.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(m[0]), "=r"(m[1]), "=r"(m[2]), "=r"(m[3])
                     : "l"(wmid + g * 4));
        asm volatile("ld.global.L1::evict_first.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(hi[0]), "=r"(hi[1]), "=r"(hi[2]), "=r"(hi[3])
                     : "l"(whi + g * 4));
        unsigned mask = __activemask();
        bool allz = __all_sync(mask, (hi[0] | hi[1] | hi[2] | hi[3]) == 0u);
        uint32_t r[16];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint32_t l0 = l[q * 2], l1 = l[q * 2 + 1], mq = m[q], hq = hi[q];
            if (allz) {
                r[q * 4 + 0] = unpack2_fast_gen(l0 & 0xFFFFu, mq & 0xFFu,         base32);
                r[q * 4 + 1] = unpack2_fast_gen(l0 >> 16,     (mq >> 8) & 0xFFu,  base32);
                r[q * 4 + 2] = unpack2_fast_gen(l1 & 0xFFFFu, (mq >> 16) & 0xFFu, base32);
                r[q * 4 + 3] = unpack2_fast_gen(l1 >> 16,     mq >> 24,           base32);
            } else {
                r[q * 4 + 0] = unpack2_full_gen(l0 & 0xFFFFu, mq & 0xFFu,         hq & 0xFFu,         bias_sh, mode);
                r[q * 4 + 1] = unpack2_full_gen(l0 >> 16,     (mq >> 8) & 0xFFu,  (hq >> 8) & 0xFFu,  bias_sh, mode);
                r[q * 4 + 2] = unpack2_full_gen(l1 & 0xFFFFu, (mq >> 16) & 0xFFu, (hq >> 16) & 0xFFu, bias_sh, mode);
                r[q * 4 + 3] = unpack2_full_gen(l1 >> 16,     mq >> 24,           hq >> 24,           bias_sh, mode);
            }
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            hh ^= (static_cast<uint64_t>(r[i]) * 0x9e3779b97f4a7c15ULL) ^ (static_cast<uint64_t>(r[i + 8]) << 17);
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        hh ^= __shfl_down_sync(0xffffffffu, hh, off);
    }
    if ((threadIdx.x & 31) == 0) {
        atomicXor(reinterpret_cast<unsigned long long*>(&out[blockIdx.x & 255]),
                  static_cast<unsigned long long>(hh));
    }
}

// -----------------------------------------------------------------------------
// Bit-exact BF16 GEMV / Small-Batch GEMM (M in 1..8, K % 512 == 0, FP32 acc)
// Y[M, N] = X[M, K] @ W[N, K]^T (+ bias[N])
// -----------------------------------------------------------------------------
template <int M, bool OUT_BF16>
__global__ __launch_bounds__(256, 4)
void gemm_raw_bf16_kernel(const uint16_t* __restrict__ W,
                          const __nv_bfloat16* __restrict__ X,
                          const __nv_bfloat16* __restrict__ bias_vec,
                          void* __restrict__ Y_void, int N, int K) {
    __shared__ uint32_t sx[M][512];  // 512 bf16x2 = 1024 BF16s per row
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row  = blockIdx.x * 8 + warp;
    const uint32_t* wr = reinterpret_cast<const uint32_t*>(W + static_cast<size_t>(row) * K);

    float acc[M];
    #pragma unroll
    for (int b = 0; b < M; ++b) acc[b] = 0.0f;

    int k0 = 0;
    for (; k0 + 1024 <= K; k0 += 1024) {
        for (int idx = threadIdx.x; idx < M * 128; idx += 256) {
            int b = idx >> 7;
            int c = idx & 127;
            reinterpret_cast<uint4*>(sx[b])[c] =
                reinterpret_cast<const uint4*>(X + static_cast<size_t>(b) * K + k0)[c];
        }
        __syncthreads();
        if (row < N) {
            #pragma unroll
            for (int step = 0; step < 2; ++step) {
                int kk = step * 256 + lane * 8;
                uint32_t w[8];
                asm volatile(
                    "ld.global.L1::evict_first.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                    : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]),
                      "=r"(w[4]), "=r"(w[5]), "=r"(w[6]), "=r"(w[7])
                    : "l"(wr + (k0 >> 1) + kk));
                #pragma unroll
                for (int b = 0; b < M; ++b) {
                    uint4 xv0 = *reinterpret_cast<const uint4*>(sx[b] + kk);
                    uint4 xv1 = *reinterpret_cast<const uint4*>(sx[b] + kk + 4);
                    uint32_t xw[8] = {xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w};
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        acc[b] = dot_bf16x2_f32(w[j], xw[j], acc[b]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (k0 + 512 <= K) {
        for (int idx = threadIdx.x; idx < M * 64; idx += 256) {
            int b = idx >> 6;
            int c = idx & 63;
            reinterpret_cast<uint4*>(sx[b])[c] =
                reinterpret_cast<const uint4*>(X + static_cast<size_t>(b) * K + k0)[c];
        }
        __syncthreads();
        if (row < N) {
            int kk = lane * 8;
            uint32_t w[8];
            asm volatile(
                "ld.global.L1::evict_first.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]),
                  "=r"(w[4]), "=r"(w[5]), "=r"(w[6]), "=r"(w[7])
                : "l"(wr + (k0 >> 1) + kk));
            #pragma unroll
            for (int b = 0; b < M; ++b) {
                uint4 xv0 = *reinterpret_cast<const uint4*>(sx[b] + kk);
                uint4 xv1 = *reinterpret_cast<const uint4*>(sx[b] + kk + 4);
                uint32_t xw[8] = {xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w};
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[b] = dot_bf16x2_f32(w[j], xw[j], acc[b]);
                }
            }
        }
    }

    if (row < N) {
        float bv = (bias_vec != nullptr && lane == 0) ? __bfloat162float(bias_vec[row]) : 0.0f;
        #pragma unroll
        for (int b = 0; b < M; ++b) {
            float v = acc[b];
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, off);
            }
            if (lane == 0) {
                v += bv;
                if constexpr (OUT_BF16) {
                    reinterpret_cast<__nv_bfloat16*>(Y_void)[static_cast<size_t>(b) * N + row] =
                        __float2bfloat16(v);
                } else {
                    reinterpret_cast<float*>(Y_void)[static_cast<size_t>(b) * N + row] = v;
                }
            }
        }
    }
}

template <int M, bool OUT_BF16>
__global__ __launch_bounds__(256, 4)
void gemm_zplane_bf16_kernel(const uint32_t* __restrict__ W_lo8,
                             const uint32_t* __restrict__ W_mid4,
                             const uint32_t* __restrict__ W_hi4,
                             const __nv_bfloat16* __restrict__ X,
                             const __nv_bfloat16* __restrict__ bias_vec,
                             void* __restrict__ Y_void, int N, int K,
                             uint32_t bias_sh, uint32_t mode, uint32_t base32) {
    __shared__ uint32_t sx[M][512];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row  = blockIdx.x * 8 + warp;
    const uint32_t* wlo  = W_lo8  + ((static_cast<size_t>(row) * K) >> 2);
    const uint32_t* wmid = W_mid4 + ((static_cast<size_t>(row) * K) >> 3);
    const uint32_t* whi  = W_hi4  + ((static_cast<size_t>(row) * K) >> 3);

    float acc[M];
    #pragma unroll
    for (int b = 0; b < M; ++b) acc[b] = 0.0f;

    int k0 = 0;
    for (; k0 + 1024 <= K; k0 += 1024) {
        for (int idx = threadIdx.x; idx < M * 128; idx += 256) {
            int b = idx >> 7;
            int c = idx & 127;
            reinterpret_cast<uint4*>(sx[b])[c] =
                reinterpret_cast<const uint4*>(X + static_cast<size_t>(b) * K + k0)[c];
        }
        __syncthreads();
        if (row < N) {
            #pragma unroll
            for (int step = 0; step < 2; ++step) {
                int kk = step * 256 + lane * 8;
                int kg = (k0 >> 1) + kk;
                uint32_t l0, l1, l2, l3, m0, m1, h0, h1;
                asm volatile("ld.global.L1::evict_first.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];"
                             : "=r"(l0), "=r"(l1), "=r"(l2), "=r"(l3) : "l"(wlo + (kg >> 1)));
                asm volatile("ld.global.L1::evict_first.L2::256B.v2.b32 {%0,%1}, [%2];"
                             : "=r"(m0), "=r"(m1) : "l"(wmid + (kg >> 2)));
                asm volatile("ld.global.L1::evict_first.L2::256B.v2.b32 {%0,%1}, [%2];"
                             : "=r"(h0), "=r"(h1) : "l"(whi + (kg >> 2)));
                uint32_t w[8];
                if (__all_sync(0xffffffffu, (h0 | h1) == 0u)) {
                    w[0] = unpack2_fast_gen(l0 & 0xFFFFu, m0 & 0xFFu,         base32);
                    w[1] = unpack2_fast_gen(l0 >> 16,     (m0 >> 8) & 0xFFu,  base32);
                    w[2] = unpack2_fast_gen(l1 & 0xFFFFu, (m0 >> 16) & 0xFFu, base32);
                    w[3] = unpack2_fast_gen(l1 >> 16,     m0 >> 24,           base32);
                    w[4] = unpack2_fast_gen(l2 & 0xFFFFu, m1 & 0xFFu,         base32);
                    w[5] = unpack2_fast_gen(l2 >> 16,     (m1 >> 8) & 0xFFu,  base32);
                    w[6] = unpack2_fast_gen(l3 & 0xFFFFu, (m1 >> 16) & 0xFFu, base32);
                    w[7] = unpack2_fast_gen(l3 >> 16,     m1 >> 24,           base32);
                } else {
                    w[0] = unpack2_full_gen(l0 & 0xFFFFu, m0 & 0xFFu,         h0 & 0xFFu,         bias_sh, mode);
                    w[1] = unpack2_full_gen(l0 >> 16,     (m0 >> 8) & 0xFFu,  (h0 >> 8) & 0xFFu,  bias_sh, mode);
                    w[2] = unpack2_full_gen(l1 & 0xFFFFu, (m0 >> 16) & 0xFFu, (h0 >> 16) & 0xFFu, bias_sh, mode);
                    w[3] = unpack2_full_gen(l1 >> 16,     m0 >> 24,           h0 >> 24,           bias_sh, mode);
                    w[4] = unpack2_full_gen(l2 & 0xFFFFu, m1 & 0xFFu,         h1 & 0xFFu,         bias_sh, mode);
                    w[5] = unpack2_full_gen(l2 >> 16,     (m1 >> 8) & 0xFFu,  (h1 >> 8) & 0xFFu,  bias_sh, mode);
                    w[6] = unpack2_full_gen(l3 & 0xFFFFu, (m1 >> 16) & 0xFFu, (h1 >> 16) & 0xFFu, bias_sh, mode);
                    w[7] = unpack2_full_gen(l3 >> 16,     m1 >> 24,           h1 >> 24,           bias_sh, mode);
                }
                #pragma unroll
                for (int b = 0; b < M; ++b) {
                    uint4 xv0 = *reinterpret_cast<const uint4*>(sx[b] + kk);
                    uint4 xv1 = *reinterpret_cast<const uint4*>(sx[b] + kk + 4);
                    uint32_t xw[8] = {xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w};
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        acc[b] = dot_bf16x2_f32(w[j], xw[j], acc[b]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (k0 + 512 <= K) {
        for (int idx = threadIdx.x; idx < M * 64; idx += 256) {
            int b = idx >> 6;
            int c = idx & 63;
            reinterpret_cast<uint4*>(sx[b])[c] =
                reinterpret_cast<const uint4*>(X + static_cast<size_t>(b) * K + k0)[c];
        }
        __syncthreads();
        if (row < N) {
            int kk = lane * 8;
            int kg = (k0 >> 1) + kk;
            uint32_t l0, l1, l2, l3, m0, m1, h0, h1;
            asm volatile("ld.global.L1::evict_first.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(l0), "=r"(l1), "=r"(l2), "=r"(l3) : "l"(wlo + (kg >> 1)));
            asm volatile("ld.global.L1::evict_first.L2::256B.v2.b32 {%0,%1}, [%2];"
                         : "=r"(m0), "=r"(m1) : "l"(wmid + (kg >> 2)));
            asm volatile("ld.global.L1::evict_first.L2::256B.v2.b32 {%0,%1}, [%2];"
                         : "=r"(h0), "=r"(h1) : "l"(whi + (kg >> 2)));
            uint32_t w[8];
            if (__all_sync(0xffffffffu, (h0 | h1) == 0u)) {
                w[0] = unpack2_fast_gen(l0 & 0xFFFFu, m0 & 0xFFu,         base32);
                w[1] = unpack2_fast_gen(l0 >> 16,     (m0 >> 8) & 0xFFu,  base32);
                w[2] = unpack2_fast_gen(l1 & 0xFFFFu, (m0 >> 16) & 0xFFu, base32);
                w[3] = unpack2_fast_gen(l1 >> 16,     m0 >> 24,           base32);
                w[4] = unpack2_fast_gen(l2 & 0xFFFFu, m1 & 0xFFu,         base32);
                w[5] = unpack2_fast_gen(l2 >> 16,     (m1 >> 8) & 0xFFu,  base32);
                w[6] = unpack2_fast_gen(l3 & 0xFFFFu, (m1 >> 16) & 0xFFu, base32);
                w[7] = unpack2_fast_gen(l3 >> 16,     m1 >> 24,           base32);
            } else {
                w[0] = unpack2_full_gen(l0 & 0xFFFFu, m0 & 0xFFu,         h0 & 0xFFu,         bias_sh, mode);
                w[1] = unpack2_full_gen(l0 >> 16,     (m0 >> 8) & 0xFFu,  (h0 >> 8) & 0xFFu,  bias_sh, mode);
                w[2] = unpack2_full_gen(l1 & 0xFFFFu, (m0 >> 16) & 0xFFu, (h0 >> 16) & 0xFFu, bias_sh, mode);
                w[3] = unpack2_full_gen(l1 >> 16,     m0 >> 24,           h0 >> 24,           bias_sh, mode);
                w[4] = unpack2_full_gen(l2 & 0xFFFFu, m1 & 0xFFu,         h1 & 0xFFu,         bias_sh, mode);
                w[5] = unpack2_full_gen(l2 >> 16,     (m1 >> 8) & 0xFFu,  (h1 >> 8) & 0xFFu,  bias_sh, mode);
                w[6] = unpack2_full_gen(l3 & 0xFFFFu, (m1 >> 16) & 0xFFu, (h1 >> 16) & 0xFFu, bias_sh, mode);
                w[7] = unpack2_full_gen(l3 >> 16,     m1 >> 24,           h1 >> 24,           bias_sh, mode);
            }
            #pragma unroll
            for (int b = 0; b < M; ++b) {
                uint4 xv0 = *reinterpret_cast<const uint4*>(sx[b] + kk);
                uint4 xv1 = *reinterpret_cast<const uint4*>(sx[b] + kk + 4);
                uint32_t xw[8] = {xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w};
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[b] = dot_bf16x2_f32(w[j], xw[j], acc[b]);
                }
            }
        }
    }

    if (row < N) {
        float bv = (bias_vec != nullptr && lane == 0) ? __bfloat162float(bias_vec[row]) : 0.0f;
        #pragma unroll
        for (int b = 0; b < M; ++b) {
            float v = acc[b];
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, off);
            }
            if (lane == 0) {
                v += bv;
                if constexpr (OUT_BF16) {
                    reinterpret_cast<__nv_bfloat16*>(Y_void)[static_cast<size_t>(b) * N + row] =
                        __float2bfloat16(v);
                } else {
                    reinterpret_cast<float*>(Y_void)[static_cast<size_t>(b) * N + row] = v;
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// FP32 24+8 Lossless Zero-Plane Helpers (lo16 + mid8 + hi8_comp)
// -----------------------------------------------------------------------------
__global__ void calib_fp32_hist_kernel(const uint32_t* __restrict__ src, size_t total_lines,
                                       size_t sample_lines, uint32_t* __restrict__ hist_out) {
    __shared__ uint32_t s_hist[256];
    if (threadIdx.x < 256) s_hist[threadIdx.x] = 0;
    __syncthreads();

    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t st  = static_cast<size_t>(gridDim.x) * blockDim.x;
    size_t total_pts = sample_lines * 32;  // 32 points per 128-element line
    for (size_t idx = tid; idx < total_pts; idx += st) {
        size_t s = idx >> 5;
        size_t j = (idx & 31) << 2;
        size_t l = (s * total_lines) / sample_lines;
        uint32_t b3 = (src[l * 128 + j] >> 24) & 0xFFu;
        atomicAdd(&s_hist[b3], 1u);
    }
    __syncthreads();
    if (threadIdx.x < 256 && s_hist[threadIdx.x] > 0) {
        atomicAdd(&hist_out[threadIdx.x], s_hist[threadIdx.x]);
    }
}

__global__ void calib_fp32_count_lines_kernel(const uint32_t* __restrict__ src, size_t total_lines,
                                              size_t sample_lines, uint32_t mode_b3,
                                              unsigned long long* __restrict__ zlines_out,
                                              unsigned long long* __restrict__ zelems_out) {
    int warp_in_blk = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int warps_per_blk = blockDim.x >> 5;
    size_t warp_id = static_cast<size_t>(blockIdx.x) * warps_per_blk + warp_in_blk;
    size_t total_warps = static_cast<size_t>(gridDim.x) * warps_per_blk;

    unsigned long long zl = 0, ze = 0;
    for (size_t s = warp_id; s < sample_lines; s += total_warps) {
        size_t l = (s * total_lines) / sample_lines;
        // 32 lanes * 4 FP32s (16B) = 128 FP32s = 128B of hi8!
        uint4 v = reinterpret_cast<const uint4*>(src + l * 128)[lane];
        uint32_t cnt = (((v.x >> 24) == mode_b3) ? 1u : 0u) +
                       (((v.y >> 24) == mode_b3) ? 1u : 0u) +
                       (((v.z >> 24) == mode_b3) ? 1u : 0u) +
                       (((v.w >> 24) == mode_b3) ? 1u : 0u);
        bool ok = __all_sync(0xffffffffu, cnt == 4u);
        for (int off = 16; off > 0; off >>= 1) {
            cnt += __shfl_down_sync(0xffffffffu, cnt, off);
        }
        if (lane == 0) {
            if (ok) zl += 1ULL;
            ze += cnt;
        }
    }
    if (lane == 0) {
        if (zl) atomicAdd(zlines_out, zl);
        if (ze) atomicAdd(zelems_out, ze);
    }
}

__global__ void pack_fp32_zplane_kernel(const uint32_t* __restrict__ src_fp32,
                                        uint32_t* __restrict__ dst_lo16,
                                        uint32_t* __restrict__ dst_mid8,
                                        uint32_t* __restrict__ dst_hi8,
                                        size_t n_groups16, uint32_t mode_b3) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t st  = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t g = tid; g < n_groups16; g += st) {
        const uint4* sp = reinterpret_cast<const uint4*>(src_fp32 + g * 16);
        uint32_t lo[8], mid[4], hi[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint4 v = sp[q];
            lo[q * 2 + 0] = (v.x & 0xFFFFu) | ((v.y & 0xFFFFu) << 16);
            lo[q * 2 + 1] = (v.z & 0xFFFFu) | ((v.w & 0xFFFFu) << 16);
            mid[q] = ((v.x >> 16) & 0xFFu) |
                     (((v.y >> 16) & 0xFFu) << 8) |
                     (((v.z >> 16) & 0xFFu) << 16) |
                     (((v.w >> 16) & 0xFFu) << 24);
            hi[q]  = (((v.x >> 24) ^ mode_b3) & 0xFFu) |
                     ((((v.y >> 24) ^ mode_b3) & 0xFFu) << 8) |
                     ((((v.z >> 24) ^ mode_b3) & 0xFFu) << 16) |
                     ((((v.w >> 24) ^ mode_b3) & 0xFFu) << 24);
        }
        uint4* lp = reinterpret_cast<uint4*>(dst_lo16 + g * 8);
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(lp),     "r"(lo[0]), "r"(lo[1]), "r"(lo[2]), "r"(lo[3]));
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(lp + 1), "r"(lo[4]), "r"(lo[5]), "r"(lo[6]), "r"(lo[7]));
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(dst_mid8 + g * 4), "r"(mid[0]), "r"(mid[1]), "r"(mid[2]), "r"(mid[3]));
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(dst_hi8 + g * 4),  "r"(hi[0]),  "r"(hi[1]),  "r"(hi[2]),  "r"(hi[3]));
    }
}

__global__ void unpack_fp32_zplane_kernel(const uint32_t* __restrict__ lo16,
                                          const uint32_t* __restrict__ mid8,
                                          const uint32_t* __restrict__ hi8,
                                          uint32_t* __restrict__ dst_fp32,
                                          size_t n_groups16, uint32_t mode32) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t st  = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t g = tid; g < n_groups16; g += st) {
        uint32_t l[8], m[4], h[4];
        asm volatile("ld.global.L1::evict_first.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                     : "=r"(l[0]), "=r"(l[1]), "=r"(l[2]), "=r"(l[3]),
                       "=r"(l[4]), "=r"(l[5]), "=r"(l[6]), "=r"(l[7])
                     : "l"(lo16 + g * 8));
        asm volatile("ld.global.L1::evict_first.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(m[0]), "=r"(m[1]), "=r"(m[2]), "=r"(m[3])
                     : "l"(mid8 + g * 4));
        asm volatile("ld.global.L1::evict_first.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3])
                     : "l"(hi8 + g * 4));
        uint4* dp = reinterpret_cast<uint4*>(dst_fp32 + g * 16);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint32_t hq = h[q] ^ mode32;
            uint32_t mq = m[q];
            uint32_t l0 = l[q * 2], l1 = l[q * 2 + 1];
            uint32_t f0 = (l0 & 0xFFFFu) | ((mq & 0xFFu) << 16)         | ((hq & 0xFFu) << 24);
            uint32_t f1 = (l0 >> 16)     | (((mq >> 8) & 0xFFu) << 16)  | (((hq >> 8) & 0xFFu) << 24);
            uint32_t f2 = (l1 & 0xFFFFu) | (((mq >> 16) & 0xFFu) << 16) | (((hq >> 16) & 0xFFu) << 24);
            uint32_t f3 = (l1 >> 16)     | ((mq >> 24) << 16)           | ((hq >> 24) << 24);
            asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};"
                         :: "l"(dp + q), "r"(f0), "r"(f1), "r"(f2), "r"(f3));
        }
    }
}

__global__ void fp32_read_raw_hash_kernel(const uint4* __restrict__ p, size_t n_u4,
                                          uint64_t* __restrict__ out) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t st  = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint64_t a = 0;
    for (size_t i = tid; i < (n_u4 >> 1); i += st) {
        uint32_t r[8];
        asm volatile("ld.global.L1::evict_first.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]),
                       "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7])
                     : "l"(reinterpret_cast<const char*>(p) + (i << 5)));
        a ^= r[0] ^ r[1] ^ r[2] ^ r[3] ^ r[4] ^ r[5] ^ r[6] ^ r[7];
    }
    for (int off = 16; off > 0; off >>= 1) {
        a ^= __shfl_down_sync(0xffffffffu, a, off);
    }
    if ((threadIdx.x & 31) == 0) {
        atomicXor(reinterpret_cast<unsigned long long*>(&out[0]), static_cast<unsigned long long>(a));
    }
}

__global__ void fp32_read_zplane_hash_kernel(const uint32_t* __restrict__ lo16,
                                             const uint32_t* __restrict__ mid8,
                                             const uint32_t* __restrict__ hi8,
                                             size_t n_groups16, uint32_t mode32,
                                             uint64_t* __restrict__ out) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t st  = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint64_t a = 0;
    for (size_t g = tid; g < n_groups16; g += st) {
        uint32_t l[8], m[4], h[4];
        asm volatile("ld.global.L1::evict_first.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                     : "=r"(l[0]), "=r"(l[1]), "=r"(l[2]), "=r"(l[3]),
                       "=r"(l[4]), "=r"(l[5]), "=r"(l[6]), "=r"(l[7])
                     : "l"(lo16 + g * 8));
        asm volatile("ld.global.L1::evict_first.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(m[0]), "=r"(m[1]), "=r"(m[2]), "=r"(m[3])
                     : "l"(mid8 + g * 4));
        asm volatile("ld.global.L1::evict_first.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3])
                     : "l"(hi8 + g * 4));
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint32_t hq = h[q] ^ mode32;
            uint32_t mq = m[q];
            uint32_t l0 = l[q * 2], l1 = l[q * 2 + 1];
            uint32_t f0 = (l0 & 0xFFFFu) | ((mq & 0xFFu) << 16)         | ((hq & 0xFFu) << 24);
            uint32_t f1 = (l0 >> 16)     | (((mq >> 8) & 0xFFu) << 16)  | (((hq >> 8) & 0xFFu) << 24);
            uint32_t f2 = (l1 & 0xFFFFu) | (((mq >> 16) & 0xFFu) << 16) | (((hq >> 16) & 0xFFu) << 24);
            uint32_t f3 = (l1 >> 16)     | ((mq >> 24) << 16)           | ((hq >> 24) << 24);
            a ^= f0 ^ f1 ^ f2 ^ f3;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        a ^= __shfl_down_sync(0xffffffffu, a, off);
    }
    if ((threadIdx.x & 31) == 0) {
        atomicXor(reinterpret_cast<unsigned long long*>(&out[0]), static_cast<unsigned long long>(a));
    }
}

static int grid_for_sm(size_t work_items, int threads) {
    int dev = 0;
    cudaGetDevice(&dev);
    int sms = 0;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    int cap = std::max(sms, 1) * 8;
    size_t needed = (work_items + threads - 1) / threads;
    if (needed == 0) return 0;
    return static_cast<int>(std::min<size_t>(needed, static_cast<size_t>(cap)));
}

template <bool OUT_BF16>
int dispatch_gemm_zplane(int M, int N, int K,
                         const uint32_t* wlo, const uint32_t* wmid, const uint32_t* whi,
                         const __nv_bfloat16* X, const __nv_bfloat16* bias_vec, void* Y,
                         uint32_t bias_sh, uint32_t mode, uint32_t base32, cudaStream_t stream) {
    int grd = (N + 7) / 8;
    switch (M) {
        case 1: gemm_zplane_bf16_kernel<1, OUT_BF16><<<grd, 256, 0, stream>>>(wlo, wmid, whi, X, bias_vec, Y, N, K, bias_sh, mode, base32); break;
        case 2: gemm_zplane_bf16_kernel<2, OUT_BF16><<<grd, 256, 0, stream>>>(wlo, wmid, whi, X, bias_vec, Y, N, K, bias_sh, mode, base32); break;
        case 3: gemm_zplane_bf16_kernel<3, OUT_BF16><<<grd, 256, 0, stream>>>(wlo, wmid, whi, X, bias_vec, Y, N, K, bias_sh, mode, base32); break;
        case 4: gemm_zplane_bf16_kernel<4, OUT_BF16><<<grd, 256, 0, stream>>>(wlo, wmid, whi, X, bias_vec, Y, N, K, bias_sh, mode, base32); break;
        case 5: gemm_zplane_bf16_kernel<5, OUT_BF16><<<grd, 256, 0, stream>>>(wlo, wmid, whi, X, bias_vec, Y, N, K, bias_sh, mode, base32); break;
        case 6: gemm_zplane_bf16_kernel<6, OUT_BF16><<<grd, 256, 0, stream>>>(wlo, wmid, whi, X, bias_vec, Y, N, K, bias_sh, mode, base32); break;
        case 7: gemm_zplane_bf16_kernel<7, OUT_BF16><<<grd, 256, 0, stream>>>(wlo, wmid, whi, X, bias_vec, Y, N, K, bias_sh, mode, base32); break;
        case 8: gemm_zplane_bf16_kernel<8, OUT_BF16><<<grd, 256, 0, stream>>>(wlo, wmid, whi, X, bias_vec, Y, N, K, bias_sh, mode, base32); break;
        default: return static_cast<int>(cudaErrorInvalidValue);
    }
    return static_cast<int>(cudaGetLastError());
}

template <bool OUT_BF16>
int dispatch_gemm_raw(int M, int N, int K,
                      const uint16_t* W, const __nv_bfloat16* X,
                      const __nv_bfloat16* bias_vec, void* Y, cudaStream_t stream) {
    int grd = (N + 7) / 8;
    switch (M) {
        case 1: gemm_raw_bf16_kernel<1, OUT_BF16><<<grd, 256, 0, stream>>>(W, X, bias_vec, Y, N, K); break;
        case 2: gemm_raw_bf16_kernel<2, OUT_BF16><<<grd, 256, 0, stream>>>(W, X, bias_vec, Y, N, K); break;
        case 3: gemm_raw_bf16_kernel<3, OUT_BF16><<<grd, 256, 0, stream>>>(W, X, bias_vec, Y, N, K); break;
        case 4: gemm_raw_bf16_kernel<4, OUT_BF16><<<grd, 256, 0, stream>>>(W, X, bias_vec, Y, N, K); break;
        case 5: gemm_raw_bf16_kernel<5, OUT_BF16><<<grd, 256, 0, stream>>>(W, X, bias_vec, Y, N, K); break;
        case 6: gemm_raw_bf16_kernel<6, OUT_BF16><<<grd, 256, 0, stream>>>(W, X, bias_vec, Y, N, K); break;
        case 7: gemm_raw_bf16_kernel<7, OUT_BF16><<<grd, 256, 0, stream>>>(W, X, bias_vec, Y, N, K); break;
        case 8: gemm_raw_bf16_kernel<8, OUT_BF16><<<grd, 256, 0, stream>>>(W, X, bias_vec, Y, N, K); break;
        default: return static_cast<int>(cudaErrorInvalidValue);
    }
    return static_cast<int>(cudaGetLastError());
}

}  // namespace

extern "C" {

int zplane_flush_l2(uint64_t buf_ptr, size_t bytes, uint64_t out_ptr, uint64_t stream_u64) {
    if (bytes < 32) return 0;
    size_t n_u4 = bytes / 16;
    int grd = grid_for_sm(n_u4 >> 1, 256);
    if (grd <= 0) return 0;
    flush_l2_kernel<<<grd, 256, 0, reinterpret_cast<cudaStream_t>(stream_u64)>>>(
        reinterpret_cast<const uint4*>(buf_ptr), n_u4, reinterpret_cast<uint64_t*>(out_ptr));
    return static_cast<int>(cudaGetLastError());
}

// Fast GPU BF16 12+4 auto-calibrator (< 1 ms on sm_120).
// `scratch_ptr` must point to >= 4096 bytes of device memory (e.g. torch.zeros(512, dtype=int64)).
int zplane_calibrate_bf16(uint64_t w_ptr, size_t numel, int max_sample_lines,
                          uint64_t scratch_ptr, uint64_t stream_u64,
                          uint32_t* out_bias, uint32_t* out_mode,
                          double* out_elem_zero_frac, double* out_line_zero_frac,
                          uint64_t* out_sampled_lines) {
    size_t total_lines = numel / 256;
    if (total_lines == 0) {
        if (out_bias) *out_bias = 4;
        if (out_mode) *out_mode = 7;
        if (out_elem_zero_frac) *out_elem_zero_frac = 0.0;
        if (out_line_zero_frac) *out_line_zero_frac = 0.0;
        if (out_sampled_lines) *out_sampled_lines = 0;
        return 0;
    }
    size_t sample_lines = (max_sample_lines > 0 && total_lines > static_cast<size_t>(max_sample_lines))
                              ? static_cast<size_t>(max_sample_lines)
                              : total_lines;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_u64);
    uint32_t* d_scratch = reinterpret_cast<uint32_t*>(scratch_ptr);
    uint32_t* d_hist    = d_scratch;
    uint32_t* d_bm      = d_scratch + 256;
    unsigned long long* d_zl = reinterpret_cast<unsigned long long*>(d_scratch + 272);
    unsigned long long* d_ze = reinterpret_cast<unsigned long long*>(d_scratch + 304);

    cudaError_t err = cudaMemsetAsync(d_scratch, 0, 336 * sizeof(uint32_t), stream);
    if (err != cudaSuccess) return static_cast<int>(err);

    const uint16_t* W = reinterpret_cast<const uint16_t*>(w_ptr);
    int grd1 = grid_for_sm(sample_lines * 64, 256);
    calib_bf16_hist_kernel<<<grd1, 256, 0, stream>>>(W, total_lines, sample_lines, d_hist);
    calib_bf16_pick_modes_kernel<<<1, 32, 0, stream>>>(d_hist, d_bm);

    // 8 warps per block = 8 lines per block
    int grd2 = grid_for_sm(sample_lines * 32, 256);
    calib_bf16_count_lines_kernel<<<grd2, 256, 0, stream>>>(W, total_lines, sample_lines, d_bm, d_zl, d_ze);

    uint32_t h_bm[16];
    unsigned long long h_zl[16], h_ze[16];
    err = cudaMemcpyAsync(h_bm, d_bm, sizeof(h_bm), cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) return static_cast<int>(err);
    err = cudaMemcpyAsync(h_zl, d_zl, sizeof(h_zl), cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) return static_cast<int>(err);
    err = cudaMemcpyAsync(h_ze, d_ze, sizeof(h_ze), cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) return static_cast<int>(err);
    err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) return static_cast<int>(err);

    uint32_t best_b = 4, best_m = h_bm[4];
    unsigned long long best_zl = h_zl[4], best_ze = h_ze[4];
    for (uint32_t b = 0; b < 16; ++b) {
        if (h_zl[b] > best_zl || (h_zl[b] == best_zl && h_ze[b] > best_ze)) {
            best_b = b;
            best_m = h_bm[b];
            best_zl = h_zl[b];
            best_ze = h_ze[b];
        }
    }
    if (out_bias) *out_bias = best_b;
    if (out_mode) *out_mode = best_m;
    if (out_line_zero_frac) *out_line_zero_frac = static_cast<double>(best_zl) / static_cast<double>(sample_lines);
    if (out_elem_zero_frac) *out_elem_zero_frac = static_cast<double>(best_ze) / static_cast<double>(sample_lines * 256ULL);
    if (out_sampled_lines) *out_sampled_lines = static_cast<uint64_t>(sample_lines);
    return 0;
}

int zplane_pack_bf16(uint64_t src_ptr, uint64_t lo8_ptr, uint64_t mid4_ptr, uint64_t hi4_ptr,
                     size_t numel, uint32_t bias, uint32_t mode, uint64_t stream_u64) {
    if (numel == 0 || (numel % 32) != 0 || bias > 15 || mode < 1 || mode > 15) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    size_t ng32 = numel / 32;
    int grd = grid_for_sm(ng32, 256);
    pack_bf16_zplane_kernel<<<grd, 256, 0, reinterpret_cast<cudaStream_t>(stream_u64)>>>(
        reinterpret_cast<const uint32_t*>(src_ptr),
        reinterpret_cast<uint32_t*>(lo8_ptr),
        reinterpret_cast<uint32_t*>(mid4_ptr),
        reinterpret_cast<uint32_t*>(hi4_ptr),
        ng32, bias << 7, mode);
    return static_cast<int>(cudaGetLastError());
}

int zplane_unpack_bf16(uint64_t lo8_ptr, uint64_t mid4_ptr, uint64_t hi4_ptr, uint64_t dst_ptr,
                       size_t numel, uint32_t bias, uint32_t mode, uint64_t stream_u64) {
    if (numel == 0 || (numel % 32) != 0 || bias > 15 || mode < 1 || mode > 15) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    size_t ng32 = numel / 32;
    int grd = grid_for_sm(ng32, 256);
    uint32_t bias_sh = bias << 7;
    uint32_t base16  = (mode << 11) - bias_sh;
    uint32_t base32  = base16 | (base16 << 16);
    unpack_bf16_zplane_kernel<<<grd, 256, 0, reinterpret_cast<cudaStream_t>(stream_u64)>>>(
        reinterpret_cast<const uint32_t*>(lo8_ptr),
        reinterpret_cast<const uint32_t*>(mid4_ptr),
        reinterpret_cast<const uint32_t*>(hi4_ptr),
        reinterpret_cast<uint32_t*>(dst_ptr),
        ng32, bias_sh, mode, base32);
    return static_cast<int>(cudaGetLastError());
}

int zplane_gemm_bf16(uint64_t lo8_ptr, uint64_t mid4_ptr, uint64_t hi4_ptr,
                     uint64_t x_ptr, uint64_t bias_vec_ptr, uint64_t y_ptr,
                     int M, int N, int K, uint32_t bias, uint32_t mode,
                     int out_bf16, uint64_t stream_u64) {
    if (M < 1 || M > 8 || N <= 0 || K <= 0 || (K % 512) != 0 || bias > 15 || mode < 1 || mode > 15) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    uint32_t bias_sh = bias << 7;
    uint32_t base16  = (mode << 11) - bias_sh;
    uint32_t base32  = base16 | (base16 << 16);
    auto stream = reinterpret_cast<cudaStream_t>(stream_u64);
    auto wlo  = reinterpret_cast<const uint32_t*>(lo8_ptr);
    auto wmid = reinterpret_cast<const uint32_t*>(mid4_ptr);
    auto whi  = reinterpret_cast<const uint32_t*>(hi4_ptr);
    auto X    = reinterpret_cast<const __nv_bfloat16*>(x_ptr);
    auto bvec = reinterpret_cast<const __nv_bfloat16*>(bias_vec_ptr);
    auto Y    = reinterpret_cast<void*>(y_ptr);
    if (out_bf16) {
        return dispatch_gemm_zplane<true>(M, N, K, wlo, wmid, whi, X, bvec, Y, bias_sh, mode, base32, stream);
    }
    return dispatch_gemm_zplane<false>(M, N, K, wlo, wmid, whi, X, bvec, Y, bias_sh, mode, base32, stream);
}

int zplane_gemm_raw_bf16(uint64_t w_ptr, uint64_t x_ptr, uint64_t bias_vec_ptr, uint64_t y_ptr,
                         int M, int N, int K, int out_bf16, uint64_t stream_u64) {
    if (M < 1 || M > 8 || N <= 0 || K <= 0 || (K % 512) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto stream = reinterpret_cast<cudaStream_t>(stream_u64);
    auto W    = reinterpret_cast<const uint16_t*>(w_ptr);
    auto X    = reinterpret_cast<const __nv_bfloat16*>(x_ptr);
    auto bvec = reinterpret_cast<const __nv_bfloat16*>(bias_vec_ptr);
    auto Y    = reinterpret_cast<void*>(y_ptr);
    if (out_bf16) {
        return dispatch_gemm_raw<true>(M, N, K, W, X, bvec, Y, stream);
    }
    return dispatch_gemm_raw<false>(M, N, K, W, X, bvec, Y, stream);
}

int zplane_kv_write_pages(uint64_t src_pages_ptr, uint64_t page_ids_ptr,
                          uint64_t lo8_ptr, uint64_t mid4_ptr, uint64_t hi4_ptr,
                          int num_pages, size_t page_elems, int total_pages,
                          uint32_t bias, uint32_t mode, uint64_t stream_u64) {
    if (num_pages <= 0) return 0;
    if ((page_elems % 256) != 0 || page_elems == 0 || total_pages <= 0 || bias > 15 || mode < 1 || mode > 15) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    kv_write_pages_zplane_kernel<<<num_pages, 256, 0, reinterpret_cast<cudaStream_t>(stream_u64)>>>(
        reinterpret_cast<const uint32_t*>(src_pages_ptr),
        reinterpret_cast<const int32_t*>(page_ids_ptr),
        reinterpret_cast<uint32_t*>(lo8_ptr),
        reinterpret_cast<uint32_t*>(mid4_ptr),
        reinterpret_cast<uint32_t*>(hi4_ptr),
        num_pages, page_elems, total_pages, bias << 7, mode);
    return static_cast<int>(cudaGetLastError());
}

int zplane_kv_read_pages(uint64_t lo8_ptr, uint64_t mid4_ptr, uint64_t hi4_ptr,
                         uint64_t page_ids_ptr, uint64_t dst_pages_ptr,
                         int num_pages, size_t page_elems, int total_pages,
                         uint32_t bias, uint32_t mode, uint64_t stream_u64) {
    if (num_pages <= 0) return 0;
    if ((page_elems % 256) != 0 || page_elems == 0 || total_pages <= 0 || bias > 15 || mode < 1 || mode > 15) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    uint32_t bias_sh = bias << 7;
    uint32_t base16  = (mode << 11) - bias_sh;
    uint32_t base32  = base16 | (base16 << 16);
    kv_read_pages_zplane_kernel<<<num_pages, 256, 0, reinterpret_cast<cudaStream_t>(stream_u64)>>>(
        reinterpret_cast<const uint32_t*>(lo8_ptr),
        reinterpret_cast<const uint32_t*>(mid4_ptr),
        reinterpret_cast<const uint32_t*>(hi4_ptr),
        reinterpret_cast<const int32_t*>(page_ids_ptr),
        reinterpret_cast<uint32_t*>(dst_pages_ptr),
        num_pages, page_elems, total_pages, bias_sh, mode, base32);
    return static_cast<int>(cudaGetLastError());
}

int zplane_kv_read_raw_hash(uint64_t src_ptr, size_t numel, uint64_t out_ptr, uint64_t stream_u64) {
    if (numel == 0 || (numel % 32) != 0) return static_cast<int>(cudaErrorInvalidValue);
    size_t ng32 = numel / 32;
    int grd = grid_for_sm(ng32, 256);
    kv_read_raw_hash_kernel<<<grd, 256, 0, reinterpret_cast<cudaStream_t>(stream_u64)>>>(
        reinterpret_cast<const uint32_t*>(src_ptr), ng32, reinterpret_cast<uint64_t*>(out_ptr));
    return static_cast<int>(cudaGetLastError());
}

int zplane_kv_read_hash(uint64_t lo8_ptr, uint64_t mid4_ptr, uint64_t hi4_ptr,
                        size_t numel, uint32_t bias, uint32_t mode,
                        uint64_t out_ptr, uint64_t stream_u64) {
    if (numel == 0 || (numel % 32) != 0 || bias > 15 || mode < 1 || mode > 15) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    size_t ng32 = numel / 32;
    int grd = grid_for_sm(ng32, 256);
    uint32_t bias_sh = bias << 7;
    uint32_t base16  = (mode << 11) - bias_sh;
    uint32_t base32  = base16 | (base16 << 16);
    kv_read_zplane_hash_kernel<<<grd, 256, 0, reinterpret_cast<cudaStream_t>(stream_u64)>>>(
        reinterpret_cast<const uint32_t*>(lo8_ptr),
        reinterpret_cast<const uint32_t*>(mid4_ptr),
        reinterpret_cast<const uint32_t*>(hi4_ptr),
        ng32, bias_sh, mode, base32, reinterpret_cast<uint64_t*>(out_ptr));
    return static_cast<int>(cudaGetLastError());
}

int zplane_fp32_calibrate(uint64_t src_ptr, size_t numel, int max_sample_lines,
                          uint64_t scratch_ptr, uint64_t stream_u64,
                          uint32_t* out_mode_b3,
                          double* out_elem_zero_frac, double* out_line_zero_frac,
                          uint64_t* out_sampled_lines) {
    size_t total_lines = numel / 128;
    if (total_lines == 0) {
        if (out_mode_b3) *out_mode_b3 = 0;
        if (out_elem_zero_frac) *out_elem_zero_frac = 0.0;
        if (out_line_zero_frac) *out_line_zero_frac = 0.0;
        if (out_sampled_lines) *out_sampled_lines = 0;
        return 0;
    }
    size_t sample_lines = (max_sample_lines > 0 && total_lines > static_cast<size_t>(max_sample_lines))
                              ? static_cast<size_t>(max_sample_lines)
                              : total_lines;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_u64);
    uint32_t* d_hist = reinterpret_cast<uint32_t*>(scratch_ptr);
    unsigned long long* d_zl = reinterpret_cast<unsigned long long*>(d_hist + 256);
    unsigned long long* d_ze = d_zl + 1;

    cudaError_t err = cudaMemsetAsync(d_hist, 0, 256 * sizeof(uint32_t) + 2 * sizeof(unsigned long long), stream);
    if (err != cudaSuccess) return static_cast<int>(err);

    const uint32_t* src = reinterpret_cast<const uint32_t*>(src_ptr);
    int grd1 = grid_for_sm(sample_lines * 32, 256);
    calib_fp32_hist_kernel<<<grd1, 256, 0, stream>>>(src, total_lines, sample_lines, d_hist);

    uint32_t h_hist[256];
    err = cudaMemcpyAsync(h_hist, d_hist, sizeof(h_hist), cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) return static_cast<int>(err);
    err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) return static_cast<int>(err);

    uint32_t mode_b3 = 0;
    for (uint32_t b = 1; b < 256; ++b) {
        if (h_hist[b] > h_hist[mode_b3]) mode_b3 = b;
    }

    int grd2 = grid_for_sm(sample_lines * 32, 256);
    calib_fp32_count_lines_kernel<<<grd2, 256, 0, stream>>>(src, total_lines, sample_lines, mode_b3, d_zl, d_ze);

    unsigned long long h_counts[2] = {0, 0};
    err = cudaMemcpyAsync(h_counts, d_zl, sizeof(h_counts), cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) return static_cast<int>(err);
    err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) return static_cast<int>(err);

    if (out_mode_b3) *out_mode_b3 = mode_b3;
    if (out_line_zero_frac) *out_line_zero_frac = static_cast<double>(h_counts[0]) / static_cast<double>(sample_lines);
    if (out_elem_zero_frac) *out_elem_zero_frac = static_cast<double>(h_counts[1]) / static_cast<double>(sample_lines * 128ULL);
    if (out_sampled_lines) *out_sampled_lines = static_cast<uint64_t>(sample_lines);
    return 0;
}

int zplane_fp32_pack(uint64_t src_ptr, uint64_t lo16_ptr, uint64_t mid8_ptr, uint64_t hi8_ptr,
                     size_t numel, uint32_t mode_b3, uint64_t stream_u64) {
    if (numel == 0 || (numel % 16) != 0 || mode_b3 > 255) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    size_t ng16 = numel / 16;
    int grd = grid_for_sm(ng16, 256);
    pack_fp32_zplane_kernel<<<grd, 256, 0, reinterpret_cast<cudaStream_t>(stream_u64)>>>(
        reinterpret_cast<const uint32_t*>(src_ptr),
        reinterpret_cast<uint32_t*>(lo16_ptr),
        reinterpret_cast<uint32_t*>(mid8_ptr),
        reinterpret_cast<uint32_t*>(hi8_ptr),
        ng16, mode_b3);
    return static_cast<int>(cudaGetLastError());
}

int zplane_fp32_unpack(uint64_t lo16_ptr, uint64_t mid8_ptr, uint64_t hi8_ptr, uint64_t dst_ptr,
                       size_t numel, uint32_t mode_b3, uint64_t stream_u64) {
    if (numel == 0 || (numel % 16) != 0 || mode_b3 > 255) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    size_t ng16 = numel / 16;
    int grd = grid_for_sm(ng16, 256);
    uint32_t mode32 = mode_b3 | (mode_b3 << 8) | (mode_b3 << 16) | (mode_b3 << 24);
    unpack_fp32_zplane_kernel<<<grd, 256, 0, reinterpret_cast<cudaStream_t>(stream_u64)>>>(
        reinterpret_cast<const uint32_t*>(lo16_ptr),
        reinterpret_cast<const uint32_t*>(mid8_ptr),
        reinterpret_cast<const uint32_t*>(hi8_ptr),
        reinterpret_cast<uint32_t*>(dst_ptr),
        ng16, mode32);
    return static_cast<int>(cudaGetLastError());
}

int zplane_fp32_read_raw_hash(uint64_t src_ptr, size_t numel, uint64_t out_ptr, uint64_t stream_u64) {
    if (numel == 0 || (numel % 8) != 0) return static_cast<int>(cudaErrorInvalidValue);
    size_t n_u4 = (numel * 4) / 16;
    int grd = grid_for_sm(n_u4 >> 1, 256);
    fp32_read_raw_hash_kernel<<<grd, 256, 0, reinterpret_cast<cudaStream_t>(stream_u64)>>>(
        reinterpret_cast<const uint4*>(src_ptr), n_u4, reinterpret_cast<uint64_t*>(out_ptr));
    return static_cast<int>(cudaGetLastError());
}

int zplane_fp32_read_hash(uint64_t lo16_ptr, uint64_t mid8_ptr, uint64_t hi8_ptr,
                          size_t numel, uint32_t mode_b3, uint64_t out_ptr, uint64_t stream_u64) {
    if (numel == 0 || (numel % 16) != 0 || mode_b3 > 255) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    size_t ng16 = numel / 16;
    int grd = grid_for_sm(ng16, 256);
    uint32_t mode32 = mode_b3 | (mode_b3 << 8) | (mode_b3 << 16) | (mode_b3 << 24);
    fp32_read_zplane_hash_kernel<<<grd, 256, 0, reinterpret_cast<cudaStream_t>(stream_u64)>>>(
        reinterpret_cast<const uint32_t*>(lo16_ptr),
        reinterpret_cast<const uint32_t*>(mid8_ptr),
        reinterpret_cast<const uint32_t*>(hi8_ptr),
        ng16, mode32, reinterpret_cast<uint64_t*>(out_ptr));
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
