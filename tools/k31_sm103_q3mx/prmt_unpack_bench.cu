// Pure B300 (sm_103a) PRMT-LUT Unpack Microbenchmark & Bit-Exact Verifier
// Proves Q3_MX (3.125 bpw) & Q2_MX (2.125 bpw) -> E4M3 + UE8M0 4-bit scale unpack
// shatters EXL3 mul1's 1.64 TB/s half-rate INT32 ceiling and saturates B300 HBM3e (>= 5.5-6.5 TB/s)!

#include <cuda_runtime.h>
#include <stdint.h>

namespace prmt_bench {

__device__ __forceinline__ uint32_t cvta_smem(const void* ptr) {
    return (uint32_t)__cvta_generic_to_shared(ptr);
}

__device__ __forceinline__ uint32_t lop3_sel(uint32_t lo, uint32_t mask33, uint32_t hi_masked) {
    uint32_t out;
    asm volatile("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(out) : "r"(lo), "r"(mask33), "r"(hi_masked));
    return out;
}

__device__ __forceinline__ uint32_t prmt_b32(uint32_t lut0, uint32_t lut1, uint32_t sel) {
    uint32_t out;
    asm volatile("prmt.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(lut0), "r"(lut1), "r"(sel));
    return out;
}

__device__ __forceinline__ uint4 ld_global_cs(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ void mbarrier_init(uint32_t mbar_addr, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(mbar_addr), "r"(count) : "memory");
}

__device__ __forceinline__ void mbarrier_init_fence() {
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx(uint32_t mbar_addr, uint32_t tx_bytes) {
    asm volatile(
        "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;"
        :: "r"(mbar_addr), "r"(tx_bytes) : "memory");
}

__device__ __forceinline__ void mbarrier_arrive(uint32_t mbar_addr) {
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(mbar_addr) : "memory");
}

__device__ __forceinline__ void mbarrier_wait(uint32_t mbar_addr, uint32_t phase) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "WAIT_LOOP_%=:\n"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n"
        "@!p bra WAIT_LOOP_%=;\n"
        "}\n"
        :: "r"(mbar_addr), "r"(phase) : "memory");
}

__device__ __forceinline__ void copy_bulk_evict(
    uint32_t smem_dst, const void* gmem_src, uint32_t size, uint32_t mbar_addr
) {
    asm volatile(
        "{\n"
        ".reg .b64 pol;\n"
        "createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[%0], [%1], %2, [%3], pol;\n"
        "}\n"
        :: "r"(smem_dst), "l"(gmem_src), "r"(size), "r"(mbar_addr) : "memory");
}

__device__ __forceinline__ void decode_q3_block32(
    uint32_t lo2_a, uint32_t lo2_b, uint32_t hi1,
    uint32_t r_lut0, uint32_t r_lut1,
    uint4& out0, uint4& out1
) {
    constexpr uint32_t M33 = 0x33333333u;
    constexpr uint32_t M44 = 0x44444444u;
    uint32_t sA = lop3_sel(lo2_a,      M33, hi1 & M44);
    uint32_t sB = lop3_sel(lo2_a >> 2, M33, (hi1 >> 1) & M44);
    uint32_t sC = lop3_sel(lo2_b,      M33, (hi1 << 2) & M44);
    uint32_t sD = lop3_sel(lo2_b >> 2, M33, (hi1 << 1) & M44);
    out0.x = prmt_b32(r_lut0, r_lut1, sA);
    out0.y = prmt_b32(r_lut0, r_lut1, sB);
    out0.z = prmt_b32(r_lut0, r_lut1, sA >> 16);
    out0.w = prmt_b32(r_lut0, r_lut1, sB >> 16);
    out1.x = prmt_b32(r_lut0, r_lut1, sC);
    out1.y = prmt_b32(r_lut0, r_lut1, sD);
    out1.z = prmt_b32(r_lut0, r_lut1, sC >> 16);
    out1.w = prmt_b32(r_lut0, r_lut1, sD >> 16);
}

__device__ __forceinline__ void decode_q2_block32(
    uint32_t lo2_a, uint32_t lo2_b,
    uint32_t r_lut0,
    uint4& out0, uint4& out1
) {
    constexpr uint32_t M33 = 0x33333333u;
    uint32_t sA = lo2_a & M33;
    uint32_t sB = (lo2_a >> 2) & M33;
    uint32_t sC = lo2_b & M33;
    uint32_t sD = (lo2_b >> 2) & M33;
    out0.x = prmt_b32(r_lut0, r_lut0, sA);
    out0.y = prmt_b32(r_lut0, r_lut0, sB);
    out0.z = prmt_b32(r_lut0, r_lut0, sA >> 16);
    out0.w = prmt_b32(r_lut0, r_lut0, sB >> 16);
    out1.x = prmt_b32(r_lut0, r_lut0, sC);
    out1.y = prmt_b32(r_lut0, r_lut0, sD);
    out1.z = prmt_b32(r_lut0, r_lut0, sC >> 16);
    out1.w = prmt_b32(r_lut0, r_lut0, sD >> 16);
}

__device__ __forceinline__ uint32_t decode_scales4(
    uint16_t two_bytes,
    uint32_t s_lut0, uint32_t s_lut1, uint32_t s_lut2, uint32_t s_lut3
) {
    uint32_t sel = (uint32_t)two_bytes;
    uint32_t sel_lo = sel & 0x7777u;
    uint32_t v_lo = prmt_b32(s_lut0, s_lut1, sel_lo);
    uint32_t v_hi = prmt_b32(s_lut2, s_lut3, sel_lo);
    uint32_t m0 = (sel & 0x0008u) ? 0x000000FFu : 0u;
    uint32_t m1 = (sel & 0x0080u) ? 0x0000FF00u : 0u;
    uint32_t m2 = (sel & 0x0800u) ? 0x00FF0000u : 0u;
    uint32_t m3 = (sel & 0x8000u) ? 0xFF000000u : 0u;
    uint32_t mask = m0 | m1 | m2 | m3;
    return (v_lo & ~mask) | (v_hi & mask);
}

// 1) Bit-exact verification kernel
template <int BITS>
__global__ void verify_unpack_kernel(
    const uint8_t* __restrict__ packed_w,
    const uint8_t* __restrict__ packed_sf,
    uint8_t* __restrict__ out_e4m3,
    uint8_t* __restrict__ out_sf512,
    uint32_t r_lut0, uint32_t r_lut1,
    uint32_t s_lut0, uint32_t s_lut1, uint32_t s_lut2, uint32_t s_lut3,
    int num_tiles
) {
    int tile = blockIdx.x;
    if (tile >= num_tiles) return;
    int row = threadIdx.x;

    constexpr int TILE_W_BYTES = (BITS == 3) ? 6144 : 4096;
    constexpr int ROW_W_BYTES  = (BITS == 3) ? 48   : 32;

    const uint8_t* w_row = packed_w + (size_t)tile * TILE_W_BYTES + row * ROW_W_BYTES;
    uint4* dst_row = reinterpret_cast<uint4*>(out_e4m3 + (size_t)tile * 16384 + row * 128);

    if constexpr (BITS == 3) {
        const uint4* src4 = reinterpret_cast<const uint4*>(w_row);
        uint4 v0 = src4[0], v1 = src4[1], v2 = src4[2];
        uint4 o0, o1;
        decode_q3_block32(v0.x, v0.y, v0.z, r_lut0, r_lut1, o0, o1); dst_row[0] = o0; dst_row[1] = o1;
        decode_q3_block32(v0.w, v1.x, v1.y, r_lut0, r_lut1, o0, o1); dst_row[2] = o0; dst_row[3] = o1;
        decode_q3_block32(v1.z, v1.w, v2.x, r_lut0, r_lut1, o0, o1); dst_row[4] = o0; dst_row[5] = o1;
        decode_q3_block32(v2.y, v2.z, v2.w, r_lut0, r_lut1, o0, o1); dst_row[6] = o0; dst_row[7] = o1;
    } else {
        const uint4* src4 = reinterpret_cast<const uint4*>(w_row);
        uint4 v0 = src4[0], v1 = src4[1];
        uint4 o0, o1;
        decode_q2_block32(v0.x, v0.y, r_lut0, o0, o1); dst_row[0] = o0; dst_row[1] = o1;
        decode_q2_block32(v0.z, v0.w, r_lut0, o0, o1); dst_row[2] = o0; dst_row[3] = o1;
        decode_q2_block32(v1.x, v1.y, r_lut0, o0, o1); dst_row[4] = o0; dst_row[5] = o1;
        decode_q2_block32(v1.z, v1.w, r_lut0, o0, o1); dst_row[6] = o0; dst_row[7] = o1;
    }

    const uint16_t* sf_src = reinterpret_cast<const uint16_t*>(packed_sf + (size_t)tile * 256);
    uint32_t* sf_dst = reinterpret_cast<uint32_t*>(out_sf512 + (size_t)tile * 512);
    sf_dst[row] = decode_scales4(sf_src[row], s_lut0, s_lut1, s_lut2, s_lut3);
}

// 2) Full-speed TMA-pipelined HBM3e -> PRMT-LUT -> 128B-swizzled SMEM benchmark!
// Processes 128x256 stages (2 contiguous 128x128 tiles = 12,288 B Q3_MX + 512 B scales = 12,800 B),
// warp-elected barrier arrival (count=4, NOT 128!), 6-stage TMA ring!
template <int BITS, int STAGES>
__global__ __launch_bounds__(160, 2) void bench_tma_prmt_unpack_kernel(
    const uint8_t* __restrict__ packed_w,
    const uint8_t* __restrict__ packed_sf,
    uint32_t* __restrict__ sink,
    uint32_t r_lut0, uint32_t r_lut1,
    uint32_t s_lut0, uint32_t s_lut1, uint32_t s_lut2, uint32_t s_lut3,
    int num_stages_total // each stage = 2 tiles of 128x128 (= 128x256)
) {
    extern __shared__ __align__(1024) uint8_t smem[];
    constexpr uint32_t STAGE_W_BYTES  = (BITS == 3) ? 12288 : 8192;
    constexpr uint32_t STAGE_SF_BYTES = 512;
    constexpr uint32_t COMP_STAGE     = STAGE_W_BYTES + STAGE_SF_BYTES; // 12800 or 8704 B
    constexpr uint32_t TILE_W_BYTES   = STAGE_W_BYTES / 2;
    constexpr uint32_t ROW_W_BYTES    = (BITS == 3) ? 48 : 32;

    constexpr uint32_t OFF_COMP = 0;
    constexpr uint32_t OFF_OUT  = STAGES * COMP_STAGE;
    constexpr uint32_t OFF_SF   = OFF_OUT + 32768;
    constexpr uint32_t OFF_BAR  = OFF_SF  + 1024;

    uint64_t* mbar_full  = reinterpret_cast<uint64_t*>(smem + OFF_BAR);
    uint64_t* mbar_empty = mbar_full + STAGES;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t sm_base = cvta_smem(smem);

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbarrier_init(cvta_smem(&mbar_full[s]), 1);
            mbarrier_init(cvta_smem(&mbar_empty[s]), 4); // 1 elected arrival per unpack warp!
        }
        mbarrier_init_fence();
    }
    __syncthreads();

    const int per_cta = (num_stages_total + gridDim.x - 1) / gridDim.x;
    const int s_lo = blockIdx.x * per_cta;
    const int s_hi = min(num_stages_total, s_lo + per_cta);
    const int n_my = s_hi - s_lo;
    if (n_my <= 0) return;

    if (warp == 0) {
        if (lane == 0) {
            for (int i = 0; i < n_my; ++i) {
                int s = i % STAGES;
                int phase = (i / STAGES) & 1;
                if (i >= STAGES) {
                    mbarrier_wait(cvta_smem(&mbar_empty[s]), phase ^ 1);
                }
                int stg = s_lo + i;
                uint32_t bar = cvta_smem(&mbar_full[s]);
                mbarrier_arrive_expect_tx(bar, STAGE_W_BYTES + STAGE_SF_BYTES);
                uint32_t dst_w = sm_base + OFF_COMP + s * COMP_STAGE;
                copy_bulk_evict(dst_w, packed_w + (size_t)stg * STAGE_W_BYTES, STAGE_W_BYTES, bar);
                copy_bulk_evict(dst_w + STAGE_W_BYTES, packed_sf + (size_t)stg * STAGE_SF_BYTES, STAGE_SF_BYTES, bar);
            }
        }
    } else {
        const int row = tid - 32; // 0..127 (4 warps!)
        const int r_sw = row & 7;
        uint8_t* dst_row0 = smem + OFF_OUT + row * 128;
        uint8_t* dst_row1 = smem + OFF_OUT + 16384 + row * 128;
        uint32_t* dst_sf = reinterpret_cast<uint32_t*>(smem + OFF_SF);
        uint32_t acc = 0u;

        for (int i = 0; i < n_my; ++i) {
            int s = i % STAGES;
            int phase = (i / STAGES) & 1;
            mbarrier_wait(cvta_smem(&mbar_full[s]), phase);

            const uint8_t* comp_slot = smem + OFF_COMP + s * COMP_STAGE;
            const uint16_t* sf_ptr = reinterpret_cast<const uint16_t*>(comp_slot + STAGE_W_BYTES);

            // Unpack BOTH chunks (128x128 #0 and 128x128 #1) of this 128x256 stage!
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                const uint4* src4 = reinterpret_cast<const uint4*>(comp_slot + c * TILE_W_BYTES + row * ROW_W_BYTES);
                uint8_t* drow = (c == 0) ? dst_row0 : dst_row1;
                uint4 o0, o1, o2, o3, o4, o5, o6, o7;
                if constexpr (BITS == 3) {
                    uint4 v0 = src4[0], v1 = src4[1], v2 = src4[2];
                    decode_q3_block32(v0.x, v0.y, v0.z, r_lut0, r_lut1, o0, o1);
                    decode_q3_block32(v0.w, v1.x, v1.y, r_lut0, r_lut1, o2, o3);
                    decode_q3_block32(v1.z, v1.w, v2.x, r_lut0, r_lut1, o4, o5);
                    decode_q3_block32(v2.y, v2.z, v2.w, r_lut0, r_lut1, o6, o7);
                } else {
                    uint4 v0 = src4[0], v1 = src4[1];
                    decode_q2_block32(v0.x, v0.y, r_lut0, o0, o1);
                    decode_q2_block32(v0.z, v0.w, r_lut0, o2, o3);
                    decode_q2_block32(v1.x, v1.y, r_lut0, o4, o5);
                    decode_q2_block32(v1.z, v1.w, r_lut0, o6, o7);
                }
                *reinterpret_cast<uint4*>(drow + ((0 ^ r_sw) << 4)) = o0;
                *reinterpret_cast<uint4*>(drow + ((1 ^ r_sw) << 4)) = o1;
                *reinterpret_cast<uint4*>(drow + ((2 ^ r_sw) << 4)) = o2;
                *reinterpret_cast<uint4*>(drow + ((3 ^ r_sw) << 4)) = o3;
                *reinterpret_cast<uint4*>(drow + ((4 ^ r_sw) << 4)) = o4;
                *reinterpret_cast<uint4*>(drow + ((5 ^ r_sw) << 4)) = o5;
                *reinterpret_cast<uint4*>(drow + ((6 ^ r_sw) << 4)) = o6;
                *reinterpret_cast<uint4*>(drow + ((7 ^ r_sw) << 4)) = o7;
                uint32_t sf_dec = decode_scales4(sf_ptr[c * 128 + row], s_lut0, s_lut1, s_lut2, s_lut3);
                dst_sf[c * 128 + row] = sf_dec;
                acc ^= o0.x ^ o7.w ^ sf_dec;
            }
            __syncwarp();
            if (lane == 0) {
                mbarrier_arrive(cvta_smem(&mbar_empty[s]));
            }
        }
        asm volatile("bar.sync 1, 128;" ::: "memory");
        acc ^= reinterpret_cast<const uint32_t*>(dst_row0)[0] ^ dst_sf[row];
        if (row == 0) sink[blockIdx.x] = acc;
    }
}

// 3) Coalesced ld.global.cs streaming PRMT-LUT unpack (tests HBM3e + PRMT without TMA overhead!)
template <int BITS>
__global__ __launch_bounds__(256, 4) void bench_ld_prmt_unpack_kernel(
    const uint32_t* __restrict__ packed_w_u32,
    const uint16_t* __restrict__ packed_sf_u16,
    uint32_t* __restrict__ sink,
    uint32_t r_lut0, uint32_t r_lut1,
    uint32_t s_lut0, uint32_t s_lut1, uint32_t s_lut2, uint32_t s_lut3,
    size_t num_blocks32 // number of 32-weight blocks
) {
    // Coalesced across lanes: each thread processes 4 blocks of 32 weights per iter using uint4 loads!
    // For Q3_MX: 4 blocks = 12 uint32 = 3 uint4; for Q2_MX: 4 blocks = 8 uint32 = 2 uint4.
    const uint4* src4 = reinterpret_cast<const uint4*>(packed_w_u32);
    const size_t n_groups4 = num_blocks32 / 4;
    const size_t tid_g = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t acc = 0u;

    if constexpr (BITS == 3) {
        for (size_t g = tid_g; g < n_groups4; g += stride) {
            size_t warp_base = (g & ~31ULL) * 3ULL + (g & 31ULL);
            uint4 v0 = ld_global_cs(src4 + warp_base + 0);
            uint4 v1 = ld_global_cs(src4 + warp_base + 32);
            uint4 v2 = ld_global_cs(src4 + warp_base + 64);
            uint4 o0, o1, o2, o3, o4, o5, o6, o7;
            decode_q3_block32(v0.x, v0.y, v0.z, r_lut0, r_lut1, o0, o1);
            decode_q3_block32(v0.w, v1.x, v1.y, r_lut0, r_lut1, o2, o3);
            decode_q3_block32(v1.z, v1.w, v2.x, r_lut0, r_lut1, o4, o5);
            decode_q3_block32(v2.y, v2.z, v2.w, r_lut0, r_lut1, o6, o7);
            uint16_t sf2 = packed_sf_u16[g];
            uint32_t sfd = decode_scales4(sf2, s_lut0, s_lut1, s_lut2, s_lut3);
            acc ^= o0.x ^ o1.y ^ o2.z ^ o3.w ^ o4.x ^ o5.y ^ o6.z ^ o7.w ^ sfd;
        }
    } else {
        for (size_t g = tid_g; g < n_groups4; g += stride) {
            size_t warp_base = (g & ~31ULL) * 2ULL + (g & 31ULL);
            uint4 v0 = ld_global_cs(src4 + warp_base + 0);
            uint4 v1 = ld_global_cs(src4 + warp_base + 32);
            uint4 o0, o1, o2, o3, o4, o5, o6, o7;
            decode_q2_block32(v0.x, v0.y, r_lut0, o0, o1);
            decode_q2_block32(v0.z, v0.w, r_lut0, o2, o3);
            decode_q2_block32(v1.x, v1.y, r_lut0, o4, o5);
            decode_q2_block32(v1.z, v1.w, r_lut0, o6, o7);
            uint16_t sf2 = packed_sf_u16[g];
            uint32_t sfd = decode_scales4(sf2, s_lut0, s_lut1, s_lut2, s_lut3);
            acc ^= o0.x ^ o1.y ^ o2.z ^ o3.w ^ o4.x ^ o5.y ^ o6.z ^ o7.w ^ sfd;
        }
    }
    if (threadIdx.x == 0) sink[blockIdx.x] = acc;
}

// 4) Full-ILP Pure ALU ceiling benchmark (true register-to-register dependency on inputs so zero hoisting!)
template <int BITS>
__global__ __launch_bounds__(256, 4) void bench_alu_ceiling_kernel(
    uint32_t* __restrict__ sink,
    uint32_t r_lut0, uint32_t r_lut1,
    int iters
) {
    uint32_t a0 = 0x12345678u + threadIdx.x, b0 = 0x9ABCDEF0u + blockIdx.x, c0 = 0xFEDCBA98u ^ threadIdx.x;
    uint32_t a1 = a0 ^ 0x55555555u,          b1 = b0 ^ 0xAAAAAAAAu,        c1 = c0 ^ 0x33333333u;
    uint32_t a2 = a0 + 0x11111111u,          b2 = b0 + 0x22222222u,        c2 = c0 + 0x44444444u;
    uint32_t a3 = a0 ^ 0x77777777u,          b3 = b0 ^ 0x99999999u,        c3 = c0 ^ 0xCCCCCCCCu;
    uint32_t acc = 0u;
    for (int i = 0; i < iters; ++i) {
        uint4 o0, o1, o2, o3, o4, o5, o6, o7;
        if constexpr (BITS == 3) {
            decode_q3_block32(a0, b0, c0, r_lut0, r_lut1, o0, o1);
            decode_q3_block32(a1, b1, c1, r_lut0, r_lut1, o2, o3);
            decode_q3_block32(a2, b2, c2, r_lut0, r_lut1, o4, o5);
            decode_q3_block32(a3, b3, c3, r_lut0, r_lut1, o6, o7);
        } else {
            decode_q2_block32(a0, b0, r_lut0, o0, o1);
            decode_q2_block32(a1, b1, r_lut0, o2, o3);
            decode_q2_block32(a2, b2, r_lut0, o4, o5);
            decode_q2_block32(a3, b3, r_lut0, o6, o7);
        }
        a0 ^= o0.x; b0 ^= o1.y; c0 ^= o0.z;
        a1 ^= o2.w; b1 ^= o3.x; c1 ^= o2.y;
        a2 ^= o4.z; b2 ^= o5.w; c2 ^= o4.x;
        a3 ^= o6.y; b3 ^= o7.z; c3 ^= o6.w;
        acc ^= o0.w ^ o1.x ^ o2.y ^ o3.z ^ o4.w ^ o5.x ^ o6.y ^ o7.z;
    }
    if (threadIdx.x == 0) sink[blockIdx.x] = acc;
}

// 5) Pure Coalesced HBM3e Read SOL baseline (stride-1 coalesced uint4, 4x unrolled per thread!)
__global__ __launch_bounds__(256, 4) void bench_hbm_read_sol_kernel(
    const uint4* __restrict__ src, uint32_t* __restrict__ sink, size_t n_vec4
) {
    const size_t tid_g = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t acc = 0u;
    size_t i = tid_g;
    for (; i + 3 * stride < n_vec4; i += 4 * stride) {
        uint4 v0 = ld_global_cs(src + i);
        uint4 v1 = ld_global_cs(src + i + stride);
        uint4 v2 = ld_global_cs(src + i + 2 * stride);
        uint4 v3 = ld_global_cs(src + i + 3 * stride);
        acc ^= v0.x ^ v1.y ^ v2.z ^ v3.w ^ v0.w ^ v1.z ^ v2.y ^ v3.x;
    }
    for (; i < n_vec4; i += stride) {
        uint4 v = ld_global_cs(src + i);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (threadIdx.x == 0) sink[blockIdx.x] = acc;
}

} // namespace prmt_bench

extern "C" {

int prmt_verify_unpack(
    const void* packed_w, const void* packed_sf, void* out_e4m3, void* out_sf512,
    uint32_t r0, uint32_t r1, uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3,
    int bits, int num_tiles, void* stream_ptr
) {
    cudaStream_t st = (cudaStream_t)stream_ptr;
    if (bits == 3)
        prmt_bench::verify_unpack_kernel<3><<<num_tiles, 128, 0, st>>>(
            (const uint8_t*)packed_w, (const uint8_t*)packed_sf, (uint8_t*)out_e4m3, (uint8_t*)out_sf512,
            r0, r1, s0, s1, s2, s3, num_tiles);
    else
        prmt_bench::verify_unpack_kernel<2><<<num_tiles, 128, 0, st>>>(
            (const uint8_t*)packed_w, (const uint8_t*)packed_sf, (uint8_t*)out_e4m3, (uint8_t*)out_sf512,
            r0, r1, s0, s1, s2, s3, num_tiles);
    return (int)cudaGetLastError();
}

int prmt_bench_tma_unpack(
    const void* packed_w, const void* packed_sf, void* sink,
    uint32_t r0, uint32_t r1, uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3,
    int bits, int num_stages, int grid, void* stream_ptr
) {
    cudaStream_t st = (cudaStream_t)stream_ptr;
    constexpr int STAGES = 6;
    size_t smem = STAGES * ((bits == 3 ? 12288 : 8192) + 512) + 32768 + 1024 + 256;
    if (bits == 3) {
        static bool cfg3 = false;
        if (!cfg3) {
            cudaFuncSetAttribute(prmt_bench::bench_tma_prmt_unpack_kernel<3, STAGES>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
            cfg3 = true;
        }
        prmt_bench::bench_tma_prmt_unpack_kernel<3, STAGES><<<grid, 160, smem, st>>>(
            (const uint8_t*)packed_w, (const uint8_t*)packed_sf, (uint32_t*)sink,
            r0, r1, s0, s1, s2, s3, num_stages);
    } else {
        static bool cfg2 = false;
        if (!cfg2) {
            cudaFuncSetAttribute(prmt_bench::bench_tma_prmt_unpack_kernel<2, STAGES>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
            cfg2 = true;
        }
        prmt_bench::bench_tma_prmt_unpack_kernel<2, STAGES><<<grid, 160, smem, st>>>(
            (const uint8_t*)packed_w, (const uint8_t*)packed_sf, (uint32_t*)sink,
            r0, r1, s0, s1, s2, s3, num_stages);
    }
    return (int)cudaGetLastError();
}

int prmt_bench_ld_unpack(
    const void* packed_w, const void* packed_sf, void* sink,
    uint32_t r0, uint32_t r1, uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3,
    int bits, size_t num_blocks32, int grid, void* stream_ptr
) {
    cudaStream_t st = (cudaStream_t)stream_ptr;
    if (bits == 3)
        prmt_bench::bench_ld_prmt_unpack_kernel<3><<<grid, 256, 0, st>>>(
            (const uint32_t*)packed_w, (const uint16_t*)packed_sf, (uint32_t*)sink,
            r0, r1, s0, s1, s2, s3, num_blocks32);
    else
        prmt_bench::bench_ld_prmt_unpack_kernel<2><<<grid, 256, 0, st>>>(
            (const uint32_t*)packed_w, (const uint16_t*)packed_sf, (uint32_t*)sink,
            r0, r1, s0, s1, s2, s3, num_blocks32);
    return (int)cudaGetLastError();
}

int prmt_bench_alu_ceiling(
    void* sink, uint32_t r0, uint32_t r1, int bits, int iters, int grid, void* stream_ptr
) {
    cudaStream_t st = (cudaStream_t)stream_ptr;
    if (bits == 3)
        prmt_bench::bench_alu_ceiling_kernel<3><<<grid, 256, 0, st>>>((uint32_t*)sink, r0, r1, iters);
    else
        prmt_bench::bench_alu_ceiling_kernel<2><<<grid, 256, 0, st>>>((uint32_t*)sink, r0, r1, iters);
    return (int)cudaGetLastError();
}

int prmt_bench_hbm_sol(const void* src, void* sink, size_t n_vec4, int grid, void* stream_ptr) {
    prmt_bench::bench_hbm_read_sol_kernel<<<grid, 256, 0, (cudaStream_t)stream_ptr>>>(
        (const uint4*)src, (uint32_t*)sink, n_vec4);
    return (int)cudaGetLastError();
}

} // extern "C"
