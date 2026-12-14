// Native NVIDIA B300 (sm_103a) tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale
// High-Throughput Dense GEMM for Kimi-K3.1-Pro Phase 2 (D1):
//   - MXFP6 (E3M2, 6.25 bpw) via hardware TMA CU_TENSOR_MAP_DATA_TYPE_16U6_ALIGN16B
//   - MXFP8 (E4M3, 8.25 bpw) via hardware TMA CU_TENSOR_MAP_DATA_TYPE_UINT8
//   - Warp-cooperative 4-lane/block32 register-only BF16->MXFP8 X quantizer (zero spills)
//   - Pre-quantized L2-shared N_MMA=128 path for T=512 prefill (all t_tiles share W in L2!)
//   - Self-resetting last-CTA Split-K reduction (zero memset, zero extra reduction launch)
//
// Computes Y[T, N] = X[T, K] @ W[N, K]^T in BF16 (FP32 TMEM accumulation).

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>

namespace d1_sm103 {

__device__ __forceinline__ uint32_t cvta_smem(const void* ptr) {
    return (uint32_t)__cvta_generic_to_shared(ptr);
}

__device__ __forceinline__ uint64_t make_smem_desc(uint32_t smem_addr, bool swizzle_128b) {
    uint64_t val = ((uint64_t)(smem_addr & 0x3FFFFu) >> 4) | (1ULL << 46);
    if (swizzle_128b) {
        val |= (1ULL << 16) | (64ULL << 32) | (2ULL << 61);
    } else {
        val |= (8ULL << 32);
    }
    return val;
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

__device__ __forceinline__ void fence_proxy_async_cta() {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

__device__ __forceinline__ void tcgen05_fence_after() {
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

__device__ __forceinline__ void tcgen05_fence_before() {
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}

template <bool EVICT>
__device__ __forceinline__ void load_tma3(
    uint32_t smem_dst, const void* tmap, uint32_t mbar_addr, int row, int chunk
) {
    if constexpr (EVICT) {
        asm volatile(
            "{\n"
            ".reg .b64 pol;\n"
            "createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
            "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
            "[%0], [%1, {0, %3, %4}], [%2], pol;\n"
            "}\n"
            :: "r"(smem_dst), "l"(tmap), "r"(mbar_addr), "r"(row), "r"(chunk) : "memory");
    } else {
        asm volatile(
            "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
            "[%0], [%1, {0, %3, %4}], [%2];\n"
            :: "r"(smem_dst), "l"(tmap), "r"(mbar_addr), "r"(row), "r"(chunk) : "memory");
    }
}

template <bool EVICT>
__device__ __forceinline__ void copy_bulk(
    uint32_t smem_dst, const void* gmem_src, uint32_t size, uint32_t mbar_addr
) {
    if constexpr (EVICT) {
        asm volatile(
            "{\n"
            ".reg .b64 pol;\n"
            "createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
            "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
            "[%0], [%1], %2, [%3], pol;\n"
            "}\n"
            :: "r"(smem_dst), "l"(gmem_src), "r"(size), "r"(mbar_addr) : "memory");
    } else {
        asm volatile(
            "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
            "[%0], [%1], %2, [%3];\n"
            :: "r"(smem_dst), "l"(gmem_src), "r"(size), "r"(mbar_addr) : "memory");
    }
}

__device__ __forceinline__ int mx_exponent(float amax) {
    uint32_t bits = __float_as_uint(amax);
    int e = (int)(bits >> 23);
    if (e == 0) return 0;
    int res = e - 8 + (((bits & 0x7FFFFFu) > 0x600000u) ? 1 : 0);
    if (res < 0) res = 0;
    if (res > 254) res = 254;
    return res;
}

__device__ __forceinline__ float mx_rescale(int scale) {
    int e = 254 - scale;
    return (e >= 1) ? __uint_as_float((uint32_t)e << 23) : 0.0f;
}

__device__ __forceinline__ uint32_t pack_fp8x4(float f0, float f1, float f2, float f3) {
    uint32_t out;
    asm volatile(
        "{\n"
        ".reg .b16 lo, hi;\n"
        "cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n"
        "cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
        "mov.b32 %0, {lo, hi};\n"
        "}\n"
        : "=r"(out) : "f"(f0), "f"(f1), "f"(f2), "f"(f3));
    return out;
}

// 128B-swizzled offset within N_MMA rows x K=256 (two K=128 chunks)
template <int N_MMA>
__device__ __forceinline__ uint32_t swizzled_b_off(int chunk_k, int row, int col16) {
    return (uint32_t)(chunk_k * (N_MMA * 128) + row * 128 + ((col16 ^ (row & 7)) * 16));
}

// Warp-cooperative 4-lane/block32 BF16 -> MXFP8 quantizer!
// 4 consecutive lanes (lane_in_4 = 0..3) jointly quantize one 32-BF16 block:
//   - Each lane reads ONE uint4 (8 BF16 = 16 B), computes local max, reduces across 4 lanes via shfl_xor
//   - Packs 8 E4M3 bytes (uint2 = 8 B) and writes directly to 128B-swizzled destination!
//   - ZERO register spills, 4x faster than 1-thread/block!
template <int N_MMA>
__device__ __forceinline__ void quantize_block32_4lane(
    const __nv_bfloat16* __restrict__ X_bf16,
    uint8_t* __restrict__ x_dst,
    uint8_t* __restrict__ sfb_dst,
    int T, int K,
    int g_row, int row, int ks, int kb8, int lane_in_4
) {
    int chunk_k = kb8 >> 2;
    int kb4 = kb8 & 3;
    float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f, v4 = 0.f, v5 = 0.f, v6 = 0.f, v7 = 0.f;
    float amax = 0.f;
    if (g_row < T) {
        int g_k = ks * 256 + kb8 * 32 + lane_in_4 * 8;
        uint4 raw = *reinterpret_cast<const uint4*>(X_bf16 + (size_t)g_row * K + g_k);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float2 a = __bfloat1622float2(p[0]);
        float2 b = __bfloat1622float2(p[1]);
        float2 c = __bfloat1622float2(p[2]);
        float2 d = __bfloat1622float2(p[3]);
        v0 = a.x; v1 = a.y; v2 = b.x; v3 = b.y;
        v4 = c.x; v5 = c.y; v6 = d.x; v7 = d.y;
        amax = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                     fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
    int sc = mx_exponent(amax);
    float rsc = mx_rescale(sc);
    uint32_t w0 = pack_fp8x4(v0 * rsc, v1 * rsc, v2 * rsc, v3 * rsc);
    uint32_t w1 = pack_fp8x4(v4 * rsc, v5 * rsc, v6 * rsc, v7 * rsc);

    // lane_in_4 in {0,1} -> col16 = kb4*2, byte_off = 0 or 8
    // lane_in_4 in {2,3} -> col16 = kb4*2+1, byte_off = 0 or 8
    int col16 = kb4 * 2 + (lane_in_4 >> 1);
    uint32_t off = swizzled_b_off<N_MMA>(chunk_k, row, col16) + ((lane_in_4 & 1) << 3);
    *reinterpret_cast<uint2*>(x_dst + off) = make_uint2(w0, w1);
    if (lane_in_4 == 0) {
        sfb_dst[chunk_k * 512 + (row & 31) * 16 + (row >> 5) * 4 + kb4] = (uint8_t)sc;
    }
}

__host__ __device__ constexpr uint32_t make_idesc(int a_fmt, int b_fmt, int n_mma) {
    return ((uint32_t)(a_fmt & 7) << 7)
         | ((uint32_t)(b_fmt & 7) << 10)
         | ((uint32_t)((n_mma >> 3) & 0x3F) << 17)
         | (1u << 23)        // UE8M0 scales
         | (8u << 24);       // M = 128
}

template <int A_FMT, int N_MMA>
__device__ __forceinline__ void mma_stage_k256(
    uint32_t tmem_acc,
    uint64_t adesc,
    uint64_t bdesc,
    uint32_t tmem_sfa,
    uint64_t sfadesc,
    uint32_t tmem_sfb,
    uint64_t sfbdesc,
    uint32_t accum,
    uint32_t w_empty_mbar,
    uint32_t x_empty_mbar,
    uint32_t acc_done_mbar
) {
    constexpr uint32_t IDESC0 = make_idesc(A_FMT, 0, N_MMA);
    constexpr uint32_t IDESC1 = IDESC0 | (1u << 29) | (1u << 4);
    constexpr uint32_t IDESC2 = IDESC0 | (2u << 29) | (2u << 4);
    constexpr uint32_t IDESC3 = IDESC0 | (3u << 29) | (3u << 4);
    constexpr int B_CHUNK_STRIDE = N_MMA * 8;

    asm volatile(
        "{\n"
        ".reg .pred e, p0, pt, pd;\n"
        ".reg .b64 as1, bs1, xa0, xa1, xa2, xa3, xa4, xa5, xa6, xa7;\n"
        ".reg .b64 xb0, xb1, xb2, xb3, xb4, xb5, xb6, xb7;\n"
        ".reg .b32 af1, bf1;\n"
        "elect.sync _|e, 0xffffffff;\n"
        "setp.eq.b32 pt, 0, 0;\n"
        "setp.ne.b32 p0, %7, 0;\n"
        "setp.ne.b32 pd, %10, 0;\n"
        "and.pred pd, pd, e;\n"
        "add.s64 as1, %4, 32;\n"
        "add.s64 bs1, %6, 32;\n"
        "add.u32 af1, %3, 4;\n"
        "add.u32 bf1, %5, 4;\n"
        "@e tcgen05.cp.cta_group::1.32x128b.warpx4 [%3], %4;\n"
        "@e tcgen05.cp.cta_group::1.32x128b.warpx4 [af1], as1;\n"
        "@e tcgen05.cp.cta_group::1.32x128b.warpx4 [%5], %6;\n"
        "@e tcgen05.cp.cta_group::1.32x128b.warpx4 [bf1], bs1;\n"
        "add.s64 xa0, %1, 0;    add.s64 xb0, %2, 0;\n"
        "add.s64 xa1, %1, 2;    add.s64 xb1, %2, 2;\n"
        "add.s64 xa2, %1, 4;    add.s64 xb2, %2, 4;\n"
        "add.s64 xa3, %1, 6;    add.s64 xb3, %2, 6;\n"
        "add.s64 xa4, %1, 1024; add.s64 xb4, %2, %15;\n"
        "add.s64 xa5, %1, 1026; add.s64 xb5, %2, %16;\n"
        "add.s64 xa6, %1, 1028; add.s64 xb6, %2, %17;\n"
        "add.s64 xa7, %1, 1030; add.s64 xb7, %2, %18;\n"
        "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], xa0, xb0, %11, [%3], [%5], p0;\n"
        "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], xa1, xb1, %12, [%3], [%5], pt;\n"
        "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], xa2, xb2, %13, [%3], [%5], pt;\n"
        "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], xa3, xb3, %14, [%3], [%5], pt;\n"
        "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], xa4, xb4, %11, [af1], [bf1], pt;\n"
        "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], xa5, xb5, %12, [af1], [bf1], pt;\n"
        "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], xa6, xb6, %13, [af1], [bf1], pt;\n"
        "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], xa7, xb7, %14, [af1], [bf1], pt;\n"
        "@e tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%8];\n"
        "@e tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%9];\n"
        "@pd tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%10];\n"
        "}\n"
        :: "r"(tmem_acc), "l"(adesc), "l"(bdesc),
           "r"(tmem_sfa), "l"(sfadesc),
           "r"(tmem_sfb), "l"(sfbdesc),
           "r"(accum),
           "r"(w_empty_mbar), "r"(x_empty_mbar), "r"(acc_done_mbar),
           "n"(IDESC0), "n"(IDESC1), "n"(IDESC2), "n"(IDESC3),
           "n"(B_CHUNK_STRIDE), "n"(B_CHUNK_STRIDE + 2),
           "n"(B_CHUNK_STRIDE + 4), "n"(B_CHUNK_STRIDE + 6)
        : "memory");
}

__device__ __forceinline__ void load_tmem_8(uint32_t addr, float* dst) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
        "tcgen05.wait::ld.sync.aligned;\n"
        : "=f"(dst[0]), "=f"(dst[1]), "=f"(dst[2]), "=f"(dst[3]),
          "=f"(dst[4]), "=f"(dst[5]), "=f"(dst[6]), "=f"(dst[7])
        : "r"(addr) : "memory");
}

__device__ __forceinline__ void load_tmem_16(uint32_t addr, float* dst) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n"
        "tcgen05.wait::ld.sync.aligned;\n"
        : "=f"(dst[0]), "=f"(dst[1]), "=f"(dst[2]), "=f"(dst[3]),
          "=f"(dst[4]), "=f"(dst[5]), "=f"(dst[6]), "=f"(dst[7]),
          "=f"(dst[8]), "=f"(dst[9]), "=f"(dst[10]), "=f"(dst[11]),
          "=f"(dst[12]), "=f"(dst[13]), "=f"(dst[14]), "=f"(dst[15])
        : "r"(addr) : "memory");
}

__device__ __forceinline__ void load_tmem_32(uint32_t addr, float* dst) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];\n"
        "tcgen05.wait::ld.sync.aligned;\n"
        : "=f"(dst[0]), "=f"(dst[1]), "=f"(dst[2]), "=f"(dst[3]),
          "=f"(dst[4]), "=f"(dst[5]), "=f"(dst[6]), "=f"(dst[7]),
          "=f"(dst[8]), "=f"(dst[9]), "=f"(dst[10]), "=f"(dst[11]),
          "=f"(dst[12]), "=f"(dst[13]), "=f"(dst[14]), "=f"(dst[15]),
          "=f"(dst[16]), "=f"(dst[17]), "=f"(dst[18]), "=f"(dst[19]),
          "=f"(dst[20]), "=f"(dst[21]), "=f"(dst[22]), "=f"(dst[23]),
          "=f"(dst[24]), "=f"(dst[25]), "=f"(dst[26]), "=f"(dst[27]),
          "=f"(dst[28]), "=f"(dst[29]), "=f"(dst[30]), "=f"(dst[31])
        : "r"(addr) : "memory");
}

// Fast warp-cooperative pre-quantizer for ANY N_MMA (24 or 128)!
// Each CTA handles one (t_tile, k_stage) -> N_MMA rows x 256 cols = N_MMA*8 blocks of 32 elems.
template <int N_MMA>
__global__ void quantize_x_prepacked_kernel(
    const __nv_bfloat16* __restrict__ X,
    uint8_t* __restrict__ X_swiz,    // [t_tiles, K/256, N_MMA * 256]
    uint8_t* __restrict__ SFB_tmem,  // [t_tiles, K/256, 1024]
    int T, int K
) {
    int t_tile = blockIdx.x;
    int ks = blockIdx.y;
    int num_k_stages = K >> 8;
    int tid = threadIdx.x; // 256 threads -> 64 blocks of 32 per step!
    int tile_idx = t_tile * num_k_stages + ks;

    uint8_t* dst_x = X_swiz + (size_t)tile_idx * (N_MMA * 256);
    uint8_t* dst_sf = SFB_tmem + (size_t)tile_idx * 1024;

    reinterpret_cast<uint32_t*>(dst_sf)[tid] = 0u;
    __syncthreads();

    int lane_in_4 = tid & 3;
    int blk0 = tid >> 2; // 0..63
    constexpr int NUM_BLOCKS = N_MMA * 8;
    for (int blk = blk0; blk < NUM_BLOCKS; blk += 64) {
        int row = blk >> 3;
        int kb8 = blk & 7;
        int g_row = t_tile * N_MMA + row;
        quantize_block32_4lane<N_MMA>(X, dst_x, dst_sf, T, K, g_row, row, ks, kb8, lane_in_4);
    }
}

// Main tcgen05 Dense GEMM kernel:
//   A_FMT: 4 = E3M2 (MXFP6, 24576 B TMA tx), 0 = E4M3 (MXFP8, 32768 B TMA tx)
//   N_MMA: 8 (T<=8), 24 (T<=24), 128 (T=512 prefill)
//   STAGES: 5 for N_MMA=8, 4 for N_MMA=24, 3 for N_MMA=128
//   PREPACKED_X: true -> bulk-copy pre-quantized X_swiz+SFB_tmem; false -> fused 4-lane quantize!
//   L2_SHARE_W:  true for prefill (t_tile is blockIdx.x, no evict_first so all 4 t_tiles share W in L2!)
template <int A_FMT, int N_MMA, int STAGES, bool PREPACKED_X, bool L2_SHARE_W>
__global__ __launch_bounds__(192, 1) void d1_tcgen05_dense_kernel(
    const __grid_constant__ CUtensorMap w_tmap,
    const uint8_t* __restrict__ SFA,
    const __nv_bfloat16* __restrict__ X_bf16,
    const uint8_t* __restrict__ X_swiz,
    const uint8_t* __restrict__ SFB_tmem,
    __nv_bfloat16* __restrict__ Out_bf16,
    float* __restrict__ Partials,
    int* __restrict__ DoneCnt,
    int T, int N, int K, int split_k
) {
    extern __shared__ __align__(1024) uint8_t smem[];

    constexpr uint32_t W_STAGE_BYTES   = 32768;
    constexpr uint32_t W_TX_BYTES      = (A_FMT == 4) ? 24576 : 32768;
    constexpr uint32_t SFA_STAGE_BYTES = 1024;
    constexpr uint32_t X_STAGE_BYTES   = N_MMA * 256;
    constexpr uint32_t SFB_STAGE_BYTES = 1024;
    constexpr int TMEM_COLS            = (N_MMA >= 128) ? 256 : 128;
    constexpr int SFA_TMEM_BASE        = (N_MMA >= 128) ? 128 : 64;
    constexpr int SFB_TMEM_BASE        = (N_MMA >= 128) ? 144 : 80;

    constexpr uint32_t OFF_W    = 0;
    constexpr uint32_t OFF_SFA  = OFF_W   + STAGES * W_STAGE_BYTES;
    constexpr uint32_t OFF_X    = OFF_SFA + STAGES * SFA_STAGE_BYTES;
    constexpr uint32_t OFF_SFB  = OFF_X   + STAGES * X_STAGE_BYTES;
    constexpr uint32_t OFF_MISC = OFF_SFB + STAGES * SFB_STAGE_BYTES;

    uint64_t* mbar_w_full  = reinterpret_cast<uint64_t*>(smem + OFF_MISC);
    uint64_t* mbar_w_empty = mbar_w_full  + STAGES;
    uint64_t* mbar_x_full  = mbar_w_empty + STAGES;
    uint64_t* mbar_x_empty = mbar_x_full  + STAGES;
    uint64_t* mbar_acc     = mbar_x_empty + STAGES;
    uint32_t* tmem_base_s  = reinterpret_cast<uint32_t*>(mbar_acc + 2);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int n_tiles = N >> 7;
    // When L2_SHARE_W: blockIdx.x = t_tile, blockIdx.y = n_tile so all t_tiles of an n_tile co-launch and share W in L2!
    const int n_tile  = L2_SHARE_W ? blockIdx.y : blockIdx.x;
    const int t_tile  = L2_SHARE_W ? blockIdx.x : blockIdx.y;
    const int k_split = blockIdx.z;

    const int total_k_stages = K >> 8;
    const int ks_lo = (total_k_stages * k_split) / split_k;
    const int ks_hi = (total_k_stages * (k_split + 1)) / split_k;
    const int my_k_stages = ks_hi - ks_lo;
    if (my_k_stages <= 0) return;

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbarrier_init(cvta_smem(&mbar_w_full[s]), 1);
            mbarrier_init(cvta_smem(&mbar_w_empty[s]), 1);
            mbarrier_init(cvta_smem(&mbar_x_full[s]), PREPACKED_X ? 1 : 128);
            mbarrier_init(cvta_smem(&mbar_x_empty[s]), 1);
        }
        mbarrier_init(cvta_smem(mbar_acc), 1);
        mbarrier_init_fence();
    }
    if (warp == 1) {
        uint32_t tmem_s_addr = cvta_smem(tmem_base_s);
        if constexpr (TMEM_COLS == 256) {
            asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 256;"
                         :: "r"(tmem_s_addr) : "memory");
        } else {
            asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 128;"
                         :: "r"(tmem_s_addr) : "memory");
        }
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    }
    if constexpr (!PREPACKED_X) {
        uint32_t* sfb_u32 = reinterpret_cast<uint32_t*>(smem + OFF_SFB);
        for (int i = tid; i < (STAGES * SFB_STAGE_BYTES) / 4; i += 192) {
            sfb_u32[i] = 0u;
        }
    }
    __syncthreads();

    const uint32_t tmem = tmem_base_s[0];
    const uint32_t sm_base = cvta_smem(smem);

    if (warp == 0) {
        if (lane == 0) {
            const int row = n_tile * 128;
            const size_t sfa_tile_stride = (size_t)(K >> 7) * 512;
            const uint8_t* sfa_base = SFA + (size_t)n_tile * sfa_tile_stride;

            for (int iter = 0; iter < my_k_stages; ++iter) {
                int s = iter % STAGES;
                int phase = (iter / STAGES) & 1;
                if (iter >= STAGES) {
                    mbarrier_wait(cvta_smem(&mbar_w_empty[s]), phase ^ 1);
                    if constexpr (PREPACKED_X) {
                        mbarrier_wait(cvta_smem(&mbar_x_empty[s]), phase ^ 1);
                    }
                }
                int ks = ks_lo + iter;
                uint32_t w_bar = cvta_smem(&mbar_w_full[s]);
                mbarrier_arrive_expect_tx(w_bar, W_TX_BYTES + SFA_STAGE_BYTES);
                load_tma3<!L2_SHARE_W>(sm_base + OFF_W + s * W_STAGE_BYTES, &w_tmap, w_bar, row, ks * 2);
                copy_bulk<!L2_SHARE_W>(sm_base + OFF_SFA + s * SFA_STAGE_BYTES,
                                       sfa_base + (size_t)ks * 1024, SFA_STAGE_BYTES, w_bar);

                if constexpr (PREPACKED_X) {
                    int x_idx = t_tile * total_k_stages + ks;
                    uint32_t x_bar = cvta_smem(&mbar_x_full[s]);
                    mbarrier_arrive_expect_tx(x_bar, X_STAGE_BYTES + SFB_STAGE_BYTES);
                    copy_bulk<false>(sm_base + OFF_X + s * X_STAGE_BYTES,
                                     X_swiz + (size_t)x_idx * X_STAGE_BYTES, X_STAGE_BYTES, x_bar);
                    copy_bulk<false>(sm_base + OFF_SFB + s * SFB_STAGE_BYTES,
                                     SFB_tmem + (size_t)x_idx * SFB_STAGE_BYTES, SFB_STAGE_BYTES, x_bar);
                }
            }
        }
    } else if (warp == 1) {
        const uint64_t a0_desc   = make_smem_desc(sm_base + OFF_W,   true);
        const uint64_t sfa0_desc = make_smem_desc(sm_base + OFF_SFA, false);
        const uint64_t b0_desc   = make_smem_desc(sm_base + OFF_X,   true);
        const uint64_t sfb0_desc = make_smem_desc(sm_base + OFF_SFB, false);

        for (int iter = 0; iter < my_k_stages; ++iter) {
            int s = iter % STAGES;
            int phase = (iter / STAGES) & 1;
            mbarrier_wait(cvta_smem(&mbar_w_full[s]), phase);
            mbarrier_wait(cvta_smem(&mbar_x_full[s]), phase);
            tcgen05_fence_after();

            uint64_t ad = a0_desc   + (uint64_t)(s * (W_STAGE_BYTES / 16));
            uint64_t bd = b0_desc   + (uint64_t)(s * (X_STAGE_BYTES / 16));
            uint64_t as = sfa0_desc + (uint64_t)(s * (SFA_STAGE_BYTES / 16));
            uint64_t bs = sfb0_desc + (uint64_t)(s * (SFB_STAGE_BYTES / 16));
            uint32_t done_bar = (iter == my_k_stages - 1) ? cvta_smem(mbar_acc) : 0u;

            uint32_t sfa_col = tmem + SFA_TMEM_BASE + (s & 1) * 8;
            uint32_t sfb_col = tmem + SFB_TMEM_BASE + (s & 1) * 8;

            mma_stage_k256<A_FMT, N_MMA>(
                tmem, ad, bd,
                sfa_col, as,
                sfb_col, bs,
                (iter > 0) ? 1u : 0u,
                cvta_smem(&mbar_w_empty[s]),
                cvta_smem(&mbar_x_empty[s]),
                done_bar);
        }
    } else {
        // Warps 2..5 (128 threads: ep_tid = tid - 64 in 0..127)
        const int ep_tid = tid - 64;

        if constexpr (!PREPACKED_X) {
            constexpr int NUM_BLOCKS = N_MMA * 8;
            const int lane_in_4 = ep_tid & 3;
            const int blk0 = ep_tid >> 2; // 0..31 (32 blocks in parallel across 128 threads!)
            for (int iter = 0; iter < my_k_stages; ++iter) {
                int s = iter % STAGES;
                int phase = (iter / STAGES) & 1;
                if (iter >= STAGES) {
                    mbarrier_wait(cvta_smem(&mbar_x_empty[s]), phase ^ 1);
                }
                int ks = ks_lo + iter;
                uint8_t* x_slot   = smem + OFF_X   + s * X_STAGE_BYTES;
                uint8_t* sfb_slot = smem + OFF_SFB + s * SFB_STAGE_BYTES;

                #pragma unroll
                for (int blk = blk0; blk < NUM_BLOCKS; blk += 32) {
                    int row = blk >> 3;
                    int kb8 = blk & 7;
                    int g_row = t_tile * N_MMA + row;
                    quantize_block32_4lane<N_MMA>(
                        X_bf16, x_slot, sfb_slot, T, K, g_row, row, ks, kb8, lane_in_4);
                }
                fence_proxy_async_cta();
                mbarrier_arrive(cvta_smem(&mbar_x_full[s]));
            }
        }

        mbarrier_wait(cvta_smem(mbar_acc), 0);
        tcgen05_fence_after();

        const int ew = warp & 3;
        const int ep_row = 32 * ew + lane;
        const uint32_t row_tmem = tmem + ((uint32_t)(32 * ew) << 16);
        const int g_n = n_tile * 128 + ep_row;

        if constexpr (N_MMA == 128) {
            // Stream 4 x 32 columns to keep register usage minimal!
            #pragma unroll
            for (int cblk = 0; cblk < 4; ++cblk) {
                float acc32[32];
                load_tmem_32(row_tmem + cblk * 32, acc32);
                #pragma unroll
                for (int m = 0; m < 32; ++m) {
                    int g_t = t_tile * 128 + cblk * 32 + m;
                    if (g_t < T) {
                        Out_bf16[(size_t)g_t * N + g_n] = __float2bfloat16(acc32[m]);
                    }
                }
            }
            tcgen05_fence_before();
        } else {
            float acc[N_MMA];
            if constexpr (N_MMA == 8) {
                load_tmem_8(row_tmem, acc);
            } else if constexpr (N_MMA == 24) {
                load_tmem_16(row_tmem, acc);
                load_tmem_8(row_tmem + 16, acc + 16);
            }
            tcgen05_fence_before();

            if (split_k == 1) {
                #pragma unroll
                for (int m = 0; m < N_MMA; ++m) {
                    int g_t = t_tile * N_MMA + m;
                    if (g_t < T) {
                        Out_bf16[(size_t)g_t * N + g_n] = __float2bfloat16(acc[m]);
                    }
                }
            } else {
                const size_t split_stride = (size_t)T * N;
                float* my_part = Partials + (size_t)k_split * split_stride;
                #pragma unroll
                for (int m = 0; m < N_MMA; ++m) {
                    int g_t = t_tile * N_MMA + m;
                    if (g_t < T) {
                        my_part[(size_t)g_t * N + g_n] = acc[m];
                    }
                }
                __threadfence();
                asm volatile("bar.sync 1, 128;" ::: "memory");

                int* is_last_s = reinterpret_cast<int*>(tmem_base_s + 2);
                if (ep_tid == 0) {
                    int tile_id = t_tile * n_tiles + n_tile;
                    int prev = atomicAdd(&DoneCnt[tile_id], 1);
                    int last = (prev == split_k - 1) ? 1 : 0;
                    *is_last_s = last;
                    if (last) {
                        DoneCnt[tile_id] = 0;
                    }
                }
                asm volatile("bar.sync 1, 128;" ::: "memory");

                if (*is_last_s) {
                    #pragma unroll
                    for (int m = 0; m < N_MMA; ++m) {
                        int g_t = t_tile * N_MMA + m;
                        if (g_t < T) {
                            float sum = 0.0f;
                            for (int sk = 0; sk < split_k; ++sk) {
                                sum += Partials[(size_t)sk * split_stride + (size_t)g_t * N + g_n];
                            }
                            Out_bf16[(size_t)g_t * N + g_n] = __float2bfloat16(sum);
                        }
                    }
                }
            }
        }
    }

    __syncthreads();
    if (warp == 1) {
        tcgen05_fence_after();
        if constexpr (TMEM_COLS == 256) {
            asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 256;" :: "r"(tmem) : "memory");
        } else {
            asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 128;" :: "r"(tmem) : "memory");
        }
    }
}

static inline CUresult make_weight_tmap(
    CUtensorMap* out_map, void* w_ptr, int a_fmt, int N, int K
) {
    CUtensorMapDataType dtype = (a_fmt == 4)
        ? CU_TENSOR_MAP_DATA_TYPE_16U6_ALIGN16B
        : CU_TENSOR_MAP_DATA_TYPE_UINT8;
    int chunks = K / 128;
    uint64_t row_bytes = (a_fmt == 4) ? (uint64_t)(K * 3 / 4) : (uint64_t)K;
    uint64_t chunk_stride = (a_fmt == 4) ? 96ULL : 128ULL;

    cuuint64_t dims[3]    = {128ULL, (cuuint64_t)N, (cuuint64_t)chunks};
    cuuint64_t strides[2] = {(cuuint64_t)row_bytes, (cuuint64_t)chunk_stride};
    cuuint32_t box[3]     = {128u, 128u, 2u};
    cuuint32_t elem_st[3] = {1u, 1u, 1u};

    return cuTensorMapEncodeTiled(
        out_map, dtype, 3, w_ptr, dims, strides, box, elem_st,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

template <int A_FMT, int N_MMA, int STAGES, bool PREPACKED_X, bool L2_SHARE_W>
static int configure_impl() {
    constexpr size_t smem_bytes =
        STAGES * (32768 + 1024 + N_MMA * 256 + 1024) + 1024;
    static bool configured = false;
    if (!configured) {
        cudaError_t err = cudaFuncSetAttribute(
            d1_tcgen05_dense_kernel<A_FMT, N_MMA, STAGES, PREPACKED_X, L2_SHARE_W>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            (int)smem_bytes);
        if (err != cudaSuccess) return (int)err;
        configured = true;
    }
    return 0;
}

template <int A_FMT, int N_MMA, int STAGES, bool PREPACKED_X, bool L2_SHARE_W>
static int launch_impl(
    const CUtensorMap& tmap,
    const uint8_t* sfa,
    const __nv_bfloat16* x_bf16,
    const uint8_t* x_swiz,
    const uint8_t* sfb_tmem,
    __nv_bfloat16* out_bf16,
    float* partials,
    int* done_cnt,
    int T, int N, int K, int split_k,
    cudaStream_t stream
) {
    constexpr size_t smem_bytes =
        STAGES * (32768 + 1024 + N_MMA * 256 + 1024) + 1024;
    int cfg_rc = configure_impl<A_FMT, N_MMA, STAGES, PREPACKED_X, L2_SHARE_W>();
    if (cfg_rc != 0) return cfg_rc;
    int n_tiles = N / 128;
    int t_tiles = (T + N_MMA - 1) / N_MMA;
    dim3 grid = L2_SHARE_W ? dim3(t_tiles, n_tiles, split_k) : dim3(n_tiles, t_tiles, split_k);
    dim3 block(192, 1, 1);
    d1_tcgen05_dense_kernel<A_FMT, N_MMA, STAGES, PREPACKED_X, L2_SHARE_W>
        <<<grid, block, smem_bytes, stream>>>(
            tmap, sfa, x_bf16, x_swiz, sfb_tmem, out_bf16, partials, done_cnt, T, N, K, split_k);
    return (int)cudaGetLastError();
}

} // namespace d1_sm103

extern "C" {

// Pre-configure dynamic shared memory attributes for ALL template instantiations BEFORE
// any CUDA Graph capture begins (avoids lazy cudaFuncSetAttribute inside stream capture!).
int d1_init_kernels() {
    int rc;
    if ((rc = d1_sm103::configure_impl<4, 8,   5, false, false>()) != 0) return rc;
    if ((rc = d1_sm103::configure_impl<4, 24,  4, false, false>()) != 0) return rc;
    if ((rc = d1_sm103::configure_impl<4, 128, 3, true,  true >()) != 0) return rc;
    if ((rc = d1_sm103::configure_impl<4, 24,  4, true,  false>()) != 0) return rc;
    if ((rc = d1_sm103::configure_impl<4, 8,   5, true,  false>()) != 0) return rc;
    if ((rc = d1_sm103::configure_impl<0, 8,   5, false, false>()) != 0) return rc;
    if ((rc = d1_sm103::configure_impl<0, 24,  4, false, false>()) != 0) return rc;
    if ((rc = d1_sm103::configure_impl<0, 128, 3, true,  true >()) != 0) return rc;
    if ((rc = d1_sm103::configure_impl<0, 24,  4, true,  false>()) != 0) return rc;
    if ((rc = d1_sm103::configure_impl<0, 8,   5, true,  false>()) != 0) return rc;
    return 0;
}

int d1_create_tmap(void* out_map_128b, void* w_ptr, int a_fmt, int N, int K) {
    CUresult r = d1_sm103::make_weight_tmap(
        reinterpret_cast<CUtensorMap*>(out_map_128b), w_ptr, a_fmt, N, K);
    return (int)r;
}

// n_mma: 8, 24, or 128
int d1_quantize_x(
    const void* x_bf16, void* x_swiz, void* sfb_tmem, int n_mma, int T, int K, void* stream_ptr
) {
    int t_tiles = (T + n_mma - 1) / n_mma;
    int k_stages = K / 256;
    dim3 grid(t_tiles, k_stages, 1);
    dim3 block(256, 1, 1);
    auto xb = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
    auto xs = reinterpret_cast<uint8_t*>(x_swiz);
    auto sf = reinterpret_cast<uint8_t*>(sfb_tmem);
    cudaStream_t st = (cudaStream_t)stream_ptr;
    if (n_mma == 8) {
        d1_sm103::quantize_x_prepacked_kernel<8><<<grid, block, 0, st>>>(xb, xs, sf, T, K);
    } else if (n_mma == 24) {
        d1_sm103::quantize_x_prepacked_kernel<24><<<grid, block, 0, st>>>(xb, xs, sf, T, K);
    } else if (n_mma == 128) {
        d1_sm103::quantize_x_prepacked_kernel<128><<<grid, block, 0, st>>>(xb, xs, sf, T, K);
    } else {
        return -1;
    }
    return (int)cudaGetLastError();
}

// a_fmt: 4 (MXFP6 E3M2) or 0 (MXFP8 E4M3)
// mode:
//   0 -> N_MMA=8   fused 4-lane X (STAGES=5)
//   1 -> N_MMA=24  fused 4-lane X (STAGES=4)
//   2 -> N_MMA=128 prepacked X, L2-shared W (STAGES=3)
//   3 -> N_MMA=24  prepacked X (STAGES=4)
//   4 -> N_MMA=8   prepacked X (STAGES=5)
int d1_gemm_run(
    const void* tmap_128b,
    const void* sfa,
    const void* x_bf16,
    const void* x_swiz,
    const void* sfb_tmem,
    void* out_bf16,
    void* partials,
    void* done_cnt,
    int a_fmt, int mode, int T, int N, int K, int split_k,
    void* stream_ptr
) {
    const CUtensorMap& tmap = *reinterpret_cast<const CUtensorMap*>(tmap_128b);
    auto sfa_p  = reinterpret_cast<const uint8_t*>(sfa);
    auto xb_p   = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
    auto xs_p   = reinterpret_cast<const uint8_t*>(x_swiz);
    auto sfb_p  = reinterpret_cast<const uint8_t*>(sfb_tmem);
    auto out_p  = reinterpret_cast<__nv_bfloat16*>(out_bf16);
    auto part_p = reinterpret_cast<float*>(partials);
    auto cnt_p  = reinterpret_cast<int*>(done_cnt);
    cudaStream_t st = (cudaStream_t)stream_ptr;

    if (a_fmt == 4) {
        if (mode == 0) return d1_sm103::launch_impl<4, 8,   5, false, false>(tmap, sfa_p, xb_p, xs_p, sfb_p, out_p, part_p, cnt_p, T, N, K, split_k, st);
        if (mode == 1) return d1_sm103::launch_impl<4, 24,  4, false, false>(tmap, sfa_p, xb_p, xs_p, sfb_p, out_p, part_p, cnt_p, T, N, K, split_k, st);
        if (mode == 2) return d1_sm103::launch_impl<4, 128, 3, true,  true >(tmap, sfa_p, xb_p, xs_p, sfb_p, out_p, part_p, cnt_p, T, N, K, split_k, st);
        if (mode == 3) return d1_sm103::launch_impl<4, 24,  4, true,  false>(tmap, sfa_p, xb_p, xs_p, sfb_p, out_p, part_p, cnt_p, T, N, K, split_k, st);
        if (mode == 4) return d1_sm103::launch_impl<4, 8,   5, true,  false>(tmap, sfa_p, xb_p, xs_p, sfb_p, out_p, part_p, cnt_p, T, N, K, split_k, st);
    } else if (a_fmt == 0) {
        if (mode == 0) return d1_sm103::launch_impl<0, 8,   5, false, false>(tmap, sfa_p, xb_p, xs_p, sfb_p, out_p, part_p, cnt_p, T, N, K, split_k, st);
        if (mode == 1) return d1_sm103::launch_impl<0, 24,  4, false, false>(tmap, sfa_p, xb_p, xs_p, sfb_p, out_p, part_p, cnt_p, T, N, K, split_k, st);
        if (mode == 2) return d1_sm103::launch_impl<0, 128, 3, true,  true >(tmap, sfa_p, xb_p, xs_p, sfb_p, out_p, part_p, cnt_p, T, N, K, split_k, st);
        if (mode == 3) return d1_sm103::launch_impl<0, 24,  4, true,  false>(tmap, sfa_p, xb_p, xs_p, sfb_p, out_p, part_p, cnt_p, T, N, K, split_k, st);
        if (mode == 4) return d1_sm103::launch_impl<0, 8,   5, true,  false>(tmap, sfa_p, xb_p, xs_p, sfb_p, out_p, part_p, cnt_p, T, N, K, split_k, st);
    }
    return -1;
}

} // extern "C"
