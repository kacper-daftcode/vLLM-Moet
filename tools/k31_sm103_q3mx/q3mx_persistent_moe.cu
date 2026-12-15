// B300-Native (sm_103a) PRMT-LUT Q3_MX (3.125 bpw) / Q2_MX (2.125 bpw) / MXFP4 (4.125-4.25 bpw)
// V12 Decoupled 5C+3M + Single-Bulk Contiguous Stages + 512-Col TMEM Mixed-Tier Persistent MoE
//
// Exact Kimi-K3.1-Pro PersistentExperts Geometry (TP8):
//   E = 896, K = 3584, I_rank = 384 (w13: [768, 3584], w2: [3584, 384]), top_k = 16, SiTU(4, 25)
//
// V12 Production Architecture (1 CTA/SM x 148 SMs, 0 Spills, 512-col TMEM):
//   1. Decoupled 5-Stage COMP Ring (64 KiB = 5 x 12,800 B) + 3-Stage MMA Ring (98 KiB = 3 x 32,768 B):
//        - ZERO bar.sync in unpack warps! 8 unpack warps (256 threads) stream 3x ld.shared.v4 (Q3)
//          / 2x ld.shared.v4 (Q2) -> PRMT-LUT + LOP3 -> 8x st.shared.v4 (128B-swizzled E4M3) with
//          ZERO SMEM bank conflicts and ZERO register spills!
//        - Single 128B-aligned cp.async.bulk per stage (12,800 B Q3 / 8,704 B Q2, pre-paired FC2!)
//   2. Resident 28 KiB X_SMEM (T<=8) with overlapped per-K-stage x_ready[14] + 1-time XSF TMEM load,
//      double-buffered H_SMEM[2] (6 KiB), 512-col TMEM (16 ACC slots matching Native PE!).
//   3. Single persistent launch seamlessly dispatches mixed-tier {MXFP4, Q3_MX, Q2_MX} per expert
//      with formally race-free Q3/Q2 -> MXFP4 barrier handoff!

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>

namespace q3mx_moe {

constexpr int E_MAX        = 896;
constexpr int K_HID        = 3584;
constexpr int W13_ROWS     = 768;
constexpr int W13_TILES    = 6;
constexpr int W13_KSTAGES  = 14;
constexpr int W2_TILES     = 28;
constexpr int W2_PAIRS     = 14;
constexpr int COMP_STAGES  = 5;
constexpr int MMA_STAGES   = 3;
constexpr uint32_t Q3_STG_BYTES = 12800u;
constexpr uint32_t Q2_STG_BYTES = 8704u;
constexpr int ACC_SLOTS    = 16;   // 512-col TMEM!
constexpr int MAX_CTAS     = 160;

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

__device__ __forceinline__ void tcgen05_commit(uint32_t mbar_addr) {
    asm volatile(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
        :: "r"(mbar_addr) : "memory");
}

__device__ __forceinline__ void load_tma3_evict(
    uint32_t smem_dst, const void* tmap, uint32_t mbar_addr, int row, int chunk
) {
    asm volatile(
        "{\n"
        ".reg .b64 pol;\n"
        "createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
        "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[%0], [%1, {0, %3, %4}], [%2], pol;\n"
        "}\n"
        :: "r"(smem_dst), "l"(tmap), "r"(mbar_addr), "r"(row), "r"(chunk) : "memory");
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

__device__ __forceinline__ int ld_acquire_cta_smem(const int* ptr) {
    int val;
    asm volatile("ld.acquire.cta.shared::cta.s32 %0, [%1];" : "=r"(val) : "r"(cvta_smem(ptr)) : "memory");
    return val;
}

__device__ __forceinline__ void st_release_cta_smem(int* ptr, int val) {
    asm volatile("st.release.cta.shared::cta.s32 [%0], %1;" :: "r"(cvta_smem(ptr)), "r"(val) : "memory");
}

__device__ __forceinline__ int ld_acquire_gpu(const int* ptr) {
    int val;
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ void st_release_gpu(int* ptr, int val) {
    asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ void red_release_gpu_add(int* ptr, int val) {
    asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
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
    uint32_t mask = ((sel & 0x0008u) ? 0x000000FFu : 0u)
                  | ((sel & 0x0080u) ? 0x0000FF00u : 0u)
                  | ((sel & 0x0800u) ? 0x00FF0000u : 0u)
                  | ((sel & 0x8000u) ? 0xFF000000u : 0u);
    return (v_lo & ~mask) | (v_hi & mask);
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

__device__ __forceinline__ uint8_t cvt_e4m3_single(float f) {
    uint16_t pair;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(pair) : "f"(f));
    return (uint8_t)(pair & 0xFFu);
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

__device__ __forceinline__ float situ_f32(float g, float u) {
    float out;
    asm volatile(
        "{\n"
        ".reg .f32 tg, tu, ex, rc, z;\n"
        "mul.rn.f32 tg, %1, 0f3E800000;\n"
        "tanh.approx.f32 tg, tg;\n"
        "mul.rn.f32 tu, %2, 0f3D23D70A;\n"
        "tanh.approx.f32 tu, tu;\n"
        "mul.rn.f32 z, %1, 0fBFB8AA3B;\n"
        "ex2.approx.ftz.f32 ex, z;\n"
        "add.rn.f32 ex, ex, 0f3F800000;\n"
        "rcp.approx.ftz.f32 rc, ex;\n"
        "mul.rn.f32 z, 0f40800000, tg;\n"
        "mul.rn.f32 z, z, rc;\n"
        "mul.rn.f32 tu, 0f41C80000, tu;\n"
        "mul.rn.f32 %0, z, tu;\n"
        "}\n"
        : "=f"(out) : "f"(g), "f"(u));
    return out;
}

__device__ __forceinline__ float warp_h32(float val, int lane) {
    #pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        float other = __shfl_xor_sync(0xffffffff, val, s);
        val = (lane & s) ? (other - val) : (val + other);
    }
    return val * 0.17677669529663689f;
}

__device__ __forceinline__ void load_tmem_8(uint32_t addr, float* dst) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
        "tcgen05.wait::ld.sync.aligned;\n"
        : "=f"(dst[0]), "=f"(dst[1]), "=f"(dst[2]), "=f"(dst[3]),
          "=f"(dst[4]), "=f"(dst[5]), "=f"(dst[6]), "=f"(dst[7])
        : "r"(addr) : "memory");
}

template <int SFB_STRIDE_16B, bool COPY_3RD_SFB>
__device__ __forceinline__ void mma_k256(
    uint32_t tmem_acc,
    uint64_t adesc,
    uint64_t bdesc,
    uint32_t tmem_sfa,
    uint64_t sfadesc,
    uint32_t tmem_sfb,
    uint64_t sfbdesc,
    uint32_t copy_sfb,
    uint32_t idesc0,
    uint32_t accum,
    uint32_t mma_empty_mbar,
    uint32_t acc_full_mbar,
    uint32_t extra_mbar
) {
    if constexpr (!COPY_3RD_SFB) {
        asm volatile(
            "{\n"
            ".reg .pred e, p0, pt, pc, pa, ph;\n"
            ".reg .b32 i0, i1, i2, i3, af1, bf1;\n"
            ".reg .b64 as1, bs1, xa0, xa1, xa2, xa3, xa4, xa5, xa6, xa7;\n"
            ".reg .b64 xb0, xb1, xb2, xb3, xb4, xb5, xb6, xb7;\n"
            "elect.sync _|e, 0xffffffff;\n"
            "setp.eq.b32 pt, 0, 0;\n"
            "setp.ne.b32 p0, %9, 0;\n"
            "setp.ne.b32 pc, %7, 0; and.pred pc, pc, e;\n"
            "setp.ne.b32 pa, %11, 0; and.pred pa, pa, e;\n"
            "setp.ne.b32 ph, %12, 0; and.pred ph, ph, e;\n"
            "mov.b32 i0, %8;\n"
            "or.b32 i1, i0, 536870928;\n"
            "or.b32 i2, i0, 1073741856;\n"
            "or.b32 i3, i0, 1610612784;\n"
            "add.s64 as1, %4, 32;\n"
            "add.s64 bs1, %6, %13;\n"
            "add.u32 af1, %3, 4;\n"
            "add.u32 bf1, %5, 4;\n"
            "@pc tcgen05.cp.cta_group::1.32x128b.warpx4 [%5], %6;\n"
            "@pc tcgen05.cp.cta_group::1.32x128b.warpx4 [bf1], bs1;\n"
            "@e tcgen05.cp.cta_group::1.32x128b.warpx4 [%3], %4;\n"
            "@e tcgen05.cp.cta_group::1.32x128b.warpx4 [af1], as1;\n"
            "add.s64 xa0, %1, 0;    add.s64 xb0, %2, 0;\n"
            "add.s64 xa1, %1, 2;    add.s64 xb1, %2, 2;\n"
            "add.s64 xa2, %1, 4;    add.s64 xb2, %2, 4;\n"
            "add.s64 xa3, %1, 6;    add.s64 xb3, %2, 6;\n"
            "add.s64 xa4, %1, 1024; add.s64 xb4, %2, 64;\n"
            "add.s64 xa5, %1, 1026; add.s64 xb5, %2, 66;\n"
            "add.s64 xa6, %1, 1028; add.s64 xb6, %2, 68;\n"
            "add.s64 xa7, %1, 1030; add.s64 xb7, %2, 70;\n"
            "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], xa0, xb0, i0, [%3], [%5], p0;\n"
            "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], xa1, xb1, i1, [%3], [%5], pt;\n"
            "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], xa2, xb2, i2, [%3], [%5], pt;\n"
            "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], xa3, xb3, i3, [%3], [%5], pt;\n"
            "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], xa4, xb4, i0, [af1], [bf1], pt;\n"
            "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], xa5, xb5, i1, [af1], [bf1], pt;\n"
            "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], xa6, xb6, i2, [af1], [bf1], pt;\n"
            "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], xa7, xb7, i3, [af1], [bf1], pt;\n"
            "@e tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%10];\n"
            "@pa tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%11];\n"
            "@ph tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%12];\n"
            "}\n"
            :: "r"(tmem_acc), "l"(adesc), "l"(bdesc),
               "r"(tmem_sfa), "l"(sfadesc),
               "r"(tmem_sfb), "l"(sfbdesc),
               "r"(copy_sfb), "r"(idesc0), "r"(accum),
               "r"(mma_empty_mbar), "r"(acc_full_mbar), "r"(extra_mbar),
               "n"(SFB_STRIDE_16B) : "memory");
    } else {
        asm volatile(
            "{\n"
            ".reg .pred e, p0, pt, pc, ph;\n"
            ".reg .b32 i0, i1, i2, i3, af1, bf1, bf2;\n"
            ".reg .b64 as1, bs1, bs2, xa0, xa1, xa2, xa3, xa4, xa5, xa6, xa7;\n"
            ".reg .b64 xb0, xb1, xb2, xb3, xb4, xb5, xb6, xb7;\n"
            "elect.sync _|e, 0xffffffff;\n"
            "setp.eq.b32 pt, 0, 0;\n"
            "setp.eq.b32 p0, 0, 1;\n"
            "setp.ne.b32 pc, %7, 0; and.pred pc, pc, e;\n"
            "setp.ne.b32 ph, %11, 0; and.pred ph, ph, e;\n"
            "@ph tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%11];\n"
            "mov.b32 i0, %8;\n"
            "or.b32 i1, i0, 536870928;\n"
            "or.b32 i2, i0, 1073741856;\n"
            "or.b32 i3, i0, 1610612784;\n"
            "add.s64 as1, %4, 32;\n"
            "add.s64 bs1, %6, 8;\n"
            "add.s64 bs2, %6, 16;\n"
            "add.u32 af1, %3, 4;\n"
            "add.u32 bf1, %5, 4;\n"
            "add.u32 bf2, %5, 8;\n"
            "@pc tcgen05.cp.cta_group::1.32x128b.warpx4 [%5], %6;\n"
            "@pc tcgen05.cp.cta_group::1.32x128b.warpx4 [bf1], bs1;\n"
            "@pc tcgen05.cp.cta_group::1.32x128b.warpx4 [bf2], bs2;\n"
            "@e tcgen05.cp.cta_group::1.32x128b.warpx4 [%3], %4;\n"
            "@e tcgen05.cp.cta_group::1.32x128b.warpx4 [af1], as1;\n"
            "add.s64 xa0, %1, 0;    add.s64 xb0, %2, 0;\n"
            "add.s64 xa1, %1, 2;    add.s64 xb1, %2, 2;\n"
            "add.s64 xa2, %1, 4;    add.s64 xb2, %2, 4;\n"
            "add.s64 xa3, %1, 6;    add.s64 xb3, %2, 6;\n"
            "add.s64 xa4, %1, 1024; add.s64 xb4, %2, 64;\n"
            "add.s64 xa5, %1, 1026; add.s64 xb5, %2, 66;\n"
            "add.s64 xa6, %1, 1028; add.s64 xb6, %2, 68;\n"
            "add.s64 xa7, %1, 1030; add.s64 xb7, %2, 70;\n"
            "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], xa0, xb0, i0, [%3], [%5], p0;\n"
            "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], xa1, xb1, i1, [%3], [%5], pt;\n"
            "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], xa2, xb2, i2, [%3], [%5], pt;\n"
            "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], xa3, xb3, i3, [%3], [%5], pt;\n"
            "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], xa4, xb4, i0, [af1], [bf1], pt;\n"
            "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], xa5, xb5, i1, [af1], [bf1], pt;\n"
            "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], xa6, xb6, i2, [af1], [bf1], pt;\n"
            "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], xa7, xb7, i3, [af1], [bf1], pt;\n"
            "@e tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%10];\n"
            "}\n"
            :: "r"(tmem_acc), "l"(adesc), "l"(bdesc),
               "r"(tmem_sfa), "l"(sfadesc),
               "r"(tmem_sfb), "l"(sfbdesc),
               "r"(copy_sfb), "r"(idesc0), "r"(accum),
               "r"(mma_empty_mbar), "r"(extra_mbar) : "memory");
    }
}

__device__ __forceinline__ void mma_fc2_pair_chunk2(
    uint32_t tmem_acc0,
    uint32_t tmem_acc1,
    uint64_t adesc,
    uint64_t bdesc_c2,
    uint32_t tmem_sfa,
    uint64_t sfadesc,
    uint32_t tmem_sfb_c2,
    uint32_t idesc0,
    uint32_t mma_empty_mbar,
    uint32_t acc0_full_mbar,
    uint32_t acc1_full_mbar
) {
    asm volatile(
        "{\n"
        ".reg .pred e, pt;\n"
        ".reg .b32 i0, i1, i2, i3, af1;\n"
        ".reg .b64 as1, xa0, xa1, xa2, xa3, xa4, xa5, xa6, xa7, xb0, xb1, xb2, xb3;\n"
        "elect.sync _|e, 0xffffffff;\n"
        "setp.eq.b32 pt, 0, 0;\n"
        "mov.b32 i0, %7;\n"
        "or.b32 i1, i0, 536870928;\n"
        "or.b32 i2, i0, 1073741856;\n"
        "or.b32 i3, i0, 1610612784;\n"
        "add.s64 as1, %5, 32;\n"
        "add.u32 af1, %4, 4;\n"
        "@e tcgen05.cp.cta_group::1.32x128b.warpx4 [%4], %5;\n"
        "@e tcgen05.cp.cta_group::1.32x128b.warpx4 [af1], as1;\n"
        "add.s64 xb0, %3, 0; add.s64 xb1, %3, 2; add.s64 xb2, %3, 4; add.s64 xb3, %3, 6;\n"
        "add.s64 xa0, %2, 0; add.s64 xa1, %2, 2; add.s64 xa2, %2, 4; add.s64 xa3, %2, 6;\n"
        "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], xa0, xb0, i0, [%4], [%6], pt;\n"
        "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], xa1, xb1, i1, [%4], [%6], pt;\n"
        "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], xa2, xb2, i2, [%4], [%6], pt;\n"
        "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], xa3, xb3, i3, [%4], [%6], pt;\n"
        "@e tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%9];\n"
        "add.s64 xa4, %2, 1024; add.s64 xa5, %2, 1026; add.s64 xa6, %2, 1028; add.s64 xa7, %2, 1030;\n"
        "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%1], xa4, xb0, i0, [af1], [%6], pt;\n"
        "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%1], xa5, xb1, i1, [af1], [%6], pt;\n"
        "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%1], xa6, xb2, i2, [af1], [%6], pt;\n"
        "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%1], xa7, xb3, i3, [af1], [%6], pt;\n"
        "@e tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%8];\n"
        "@e tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%10];\n"
        "}\n"
        :: "r"(tmem_acc0), "r"(tmem_acc1), "l"(adesc), "l"(bdesc_c2),
           "r"(tmem_sfa), "l"(sfadesc), "r"(tmem_sfb_c2), "r"(idesc0),
           "r"(mma_empty_mbar), "r"(acc0_full_mbar), "r"(acc1_full_mbar) : "memory");
}

struct MoeTierParams {
    const uint8_t* expert_tier;
    const int32_t* expert_slot;

    const uint8_t* s13_fp4;
    const uint8_t* s2_fp4;
    int fp4_use_4b_scales;

    const uint8_t* w13_q3;
    const uint8_t* s13_q3;
    const uint8_t* w2_q3;
    const uint8_t* s2_q3;
    uint32_t r13_q3_0, r13_q3_1;
    uint32_t r2_q3_0,  r2_q3_1;
    uint32_t s13_q3_lut[4];
    uint32_t s2_q3_lut[4];
    int q3_use_h32;

    const uint8_t* w13_q2;
    const uint8_t* s13_q2;
    const uint8_t* w2_q2;
    const uint8_t* s2_q2;
    uint32_t r13_q2_0;
    uint32_t r2_q2_0;
    uint32_t s13_q2_lut[4];
    uint32_t s2_q2_lut[4];
    int q2_use_h32;

    uint32_t s13_fp4_lut[4];
    uint32_t s2_fp4_lut[4];

    const __nv_bfloat16* X_bf16;
    const int32_t* topk_ids;
    uint8_t* X_plan;
    uint8_t* XSF_plan;
    uint8_t* X_plan_h32;
    uint8_t* XSF_plan_h32;
    int32_t* unit_count;
    int32_t* unit_expert;
    int16_t* unit_pairs;
    int32_t* h_done;
    int32_t* call_counter;
    uint8_t* H_ws;
    uint8_t* HSF_ws;
    uint8_t* H_ws_h32;
    uint8_t* HSF_ws_h32;
    float*   fc1_partials;
    int32_t* fc1_pflag;
    __nv_bfloat16* Out_expanded;
    int T;
};

__global__ void moe_prep_grouped_kernel(const __grid_constant__ MoeTierParams P) {
    if (blockIdx.x == 0) {
        __shared__ int32_t counts[E_MAX];
        __shared__ int32_t bases[E_MAX];
        __shared__ int32_t fill[E_MAX];
        __shared__ int32_t total_u;
        const int tid = threadIdx.x;
        const int parity = (P.call_counter[0] + 1) & 1;
        for (int e = tid; e < E_MAX; e += blockDim.x) { counts[e] = 0; fill[e] = 0; }
        __syncthreads();
        const int n_pairs = P.T * 16;
        for (int i = tid; i < n_pairs; i += blockDim.x) {
            int e = P.topk_ids[i];
            if (e >= 0 && e < E_MAX) atomicAdd(&counts[e], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int sum = 0;
            for (int i = 0; i < E_MAX; ++i) {
                int e = (i * 193) % E_MAX;
                bases[e] = sum;
                int c = counts[e];
                sum += (c + 7) >> 3;
            }
            total_u = sum;
            *P.unit_count = sum;
        }
        __syncthreads();
        const int U = total_u;
        int32_t* h_done_p = P.h_done + parity * 1024;
        if (tid == 0) h_done_p[1023] = 0; // dynamic FC2 claim counter!
        for (int u = tid; u < U; u += blockDim.x) {
            h_done_p[u] = 0;
            *reinterpret_cast<uint4*>(&P.unit_pairs[u * 8]) = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
        }
        for (int e = tid; e < E_MAX; e += blockDim.x) {
            int c = counts[e];
            int nu = (c + 7) >> 3;
            int b = bases[e];
            for (int k = 0; k < nu; ++k) P.unit_expert[b + k] = e;
        }
        __syncthreads();
        for (int i = tid; i < n_pairs; i += blockDim.x) {
            int e = P.topk_ids[i];
            if (e >= 0 && e < E_MAX) {
                int pos = atomicAdd(&fill[e], 1);
                int u = bases[e] + (pos >> 3);
                P.unit_pairs[u * 8 + (pos & 7)] = (int16_t)i;
            }
        }
    } else {
        const int tok = blockIdx.x - 1;
        if (tok >= P.T) return;
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const __nv_bfloat16* x_row = P.X_bf16 + (size_t)tok * K_HID;
        uint8_t* dst_x  = P.X_plan   + (size_t)tok * K_HID;
        uint8_t* dst_sf = P.XSF_plan + (size_t)tok * 112;
        bool do_h32 = (P.q3_use_h32 || P.q2_use_h32);
        uint8_t* dst_xh  = do_h32 ? (P.X_plan_h32   + (size_t)tok * K_HID) : nullptr;
        uint8_t* dst_sfh = do_h32 ? (P.XSF_plan_h32 + (size_t)tok * 112)   : nullptr;

        for (int blk = warp; blk < 112; blk += 8) {
            float v = __bfloat162float(x_row[blk * 32 + lane]);
            float a = fabsf(v);
            #pragma unroll
            for (int s = 16; s >= 1; s >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, s));
            int sc = mx_exponent(a);
            dst_x[blk * 32 + lane] = cvt_e4m3_single(v * mx_rescale(sc));
            if (lane == 0) dst_sf[blk] = (uint8_t)sc;

            if (dst_xh) {
                float vh = warp_h32(v, lane);
                float ah = fabsf(vh);
                #pragma unroll
                for (int s = 16; s >= 1; s >>= 1) ah = fmaxf(ah, __shfl_xor_sync(0xffffffff, ah, s));
                int sch = mx_exponent(ah);
                dst_xh[blk * 32 + lane] = cvt_e4m3_single(vh * mx_rescale(sch));
                if (lane == 0) dst_sfh[blk] = (uint8_t)sch;
            }
        }
    }
}

// 8-Warp (256-thread) Decoupled ZERO-Bank-Conflict vec4 PRMT-LUT Unpack (ZERO bar.sync!)
__device__ __forceinline__ void unpack_256th_vec4_decoupled(
    uint8_t tier,
    const uint8_t* comp_base,
    uint8_t* dst_w_32k,
    uint32_t* dst_sf_1k,
    int u_tid,
    uint32_t r_q3_0, uint32_t r_q3_1, const uint32_t* s_q3_lut,
    uint32_t r_q2_0, const uint32_t* s_q2_lut
) {
    const int c    = u_tid >> 7;
    const int row  = u_tid & 127;
    const int r_sw = row & 7;
    const uint32_t chunk_b = (tier == 1) ? 6144u : 4096u;
    const uint16_t* sf_src = reinterpret_cast<const uint16_t*>(comp_base + chunk_b * 2u);
    const uint32_t* sl = (tier == 1) ? s_q3_lut : s_q2_lut;

    dst_sf_1k[u_tid] = decode_scales4(sf_src[u_tid], sl[0], sl[1], sl[2], sl[3]);

    uint8_t* drow = dst_w_32k + c * 16384u + row * 128;
    uint4 o0, o1;
    if (tier == 1) {
        const uint4* src4 = reinterpret_cast<const uint4*>(comp_base + c * 6144u + row * 48u);
        uint4 v0 = src4[0], v1 = src4[1], v2 = src4[2];
        decode_q3_block32(v0.x, v0.y, v0.z, r_q3_0, r_q3_1, o0, o1);
        *reinterpret_cast<uint4*>(drow + ((0 ^ r_sw) << 4)) = o0;
        *reinterpret_cast<uint4*>(drow + ((1 ^ r_sw) << 4)) = o1;
        decode_q3_block32(v0.w, v1.x, v1.y, r_q3_0, r_q3_1, o0, o1);
        *reinterpret_cast<uint4*>(drow + ((2 ^ r_sw) << 4)) = o0;
        *reinterpret_cast<uint4*>(drow + ((3 ^ r_sw) << 4)) = o1;
        decode_q3_block32(v1.z, v1.w, v2.x, r_q3_0, r_q3_1, o0, o1);
        *reinterpret_cast<uint4*>(drow + ((4 ^ r_sw) << 4)) = o0;
        *reinterpret_cast<uint4*>(drow + ((5 ^ r_sw) << 4)) = o1;
        decode_q3_block32(v2.y, v2.z, v2.w, r_q3_0, r_q3_1, o0, o1);
        *reinterpret_cast<uint4*>(drow + ((6 ^ r_sw) << 4)) = o0;
        *reinterpret_cast<uint4*>(drow + ((7 ^ r_sw) << 4)) = o1;
    } else {
        const uint4* src4 = reinterpret_cast<const uint4*>(comp_base + c * 4096u + row * 32u);
        uint4 v0 = src4[0], v1 = src4[1];
        decode_q2_block32(v0.x, v0.y, r_q2_0, o0, o1);
        *reinterpret_cast<uint4*>(drow + ((0 ^ r_sw) << 4)) = o0;
        *reinterpret_cast<uint4*>(drow + ((1 ^ r_sw) << 4)) = o1;
        decode_q2_block32(v0.z, v0.w, r_q2_0, o0, o1);
        *reinterpret_cast<uint4*>(drow + ((2 ^ r_sw) << 4)) = o0;
        *reinterpret_cast<uint4*>(drow + ((3 ^ r_sw) << 4)) = o1;
        decode_q2_block32(v1.x, v1.y, r_q2_0, o0, o1);
        *reinterpret_cast<uint4*>(drow + ((4 ^ r_sw) << 4)) = o0;
        *reinterpret_cast<uint4*>(drow + ((5 ^ r_sw) << 4)) = o1;
        decode_q2_block32(v1.z, v1.w, r_q2_0, o0, o1);
        *reinterpret_cast<uint4*>(drow + ((6 ^ r_sw) << 4)) = o0;
        *reinterpret_cast<uint4*>(drow + ((7 ^ r_sw) << 4)) = o1;
    }
}

struct FlatRanges {
    int u_start[2];
    int s1_size[2];
    int s1_lo[2], s1_hi[2];
    int p2_lo[2], p2_hi[2];
};

__device__ __forceinline__ FlatRanges compute_flat_ranges(int U, int cta, int grid) {
    FlatRanges R{};
    int mid = (U > 40) ? ((U * 60 + 99) / 100) : U; // 60/40 split hides FC1(B) tail behind FC2(A)!
    R.u_start[0] = 0;   R.u_start[1] = mid;
    int c0 = mid,       c1 = U - mid;
    R.s1_size[0] = c0 * W13_TILES * W13_KSTAGES;
    R.s1_size[1] = c1 * W13_TILES * W13_KSTAGES;

    R.s1_lo[0] = (cta * R.s1_size[0]) / grid;
    R.s1_hi[0] = ((cta + 1) * R.s1_size[0]) / grid;
    R.s1_lo[1] = (cta * R.s1_size[1]) / grid;
    R.s1_hi[1] = ((cta + 1) * R.s1_size[1]) / grid;

    int n2_0 = c0 * W2_PAIRS;
    int n2_1 = c1 * W2_PAIRS;
    R.p2_lo[0] = (cta * n2_0) / grid;
    R.p2_hi[0] = ((cta + 1) * n2_0) / grid;
    R.p2_lo[1] = n2_0 + (cta * n2_1) / grid;
    R.p2_hi[1] = n2_0 + ((cta + 1) * n2_1) / grid;

    if (n2_1 >= 2 * grid) {
        int total_stg = R.s1_size[0] + R.s1_size[1] + 3 * (n2_0 + n2_1);
        auto bal = [&](int c) -> int {
            int fc1_p  = (c * R.s1_size[0]) / grid + (c * R.s1_size[1]) / grid;
            int fc2a_p = 3 * ((c * n2_0) / grid);
            int x = (c * total_stg) / grid - fc1_p - fc2a_p;
            int cut = (x + 1) / 3;
            if (cut < 0) cut = 0;
            if (cut > n2_1) cut = n2_1;
            return n2_0 + cut;
        };
        R.p2_lo[1] = bal(cta);
        R.p2_hi[1] = bal(cta + 1);
    }
    return R;
}

template <bool GROUPED>
__global__ __launch_bounds__(480, 1) void q3mx_persistent_moe_v12_kernel(
    const __grid_constant__ CUtensorMap w13_fp4_tmap,
    const __grid_constant__ CUtensorMap w2_fp4_tmap_c2,
    const __grid_constant__ CUtensorMap w2_fp4_tmap_c1,
    const __grid_constant__ MoeTierParams P
) {
    extern __shared__ __align__(1024) uint8_t smem[];

    constexpr uint32_t X_BYTES    = GROUPED ? (MMA_STAGES * 2048) : 28672;
    constexpr uint32_t XSF_BYTES  = GROUPED ? (MMA_STAGES * 1024) : (28 * 128 + 384);
    constexpr uint32_t H_BYTES    = 2 * 3072;
    constexpr uint32_t HSF_BYTES  = 2 * (3 * 128 + 384);

    // Strictly 1024B-aligned SMEM (~205 KiB <= 227 KiB)
    constexpr uint32_t OFF_MMA_W  = 0;                                          // 3 * 32768 = 98,304
    constexpr uint32_t OFF_X      = OFF_MMA_W + MMA_STAGES * 32768;             // 98,304
    constexpr uint32_t OFF_H      = OFF_X     + X_BYTES;                        // 126,976 / 104,448
    constexpr uint32_t OFF_COMP   = OFF_H     + H_BYTES;                        // 133,120 (+64,000 = 5 * 12800)
    constexpr uint32_t OFF_SFA    = OFF_COMP  + COMP_STAGES * 12800;            // 197,120 (+3,072)
    constexpr uint32_t OFF_XSF    = OFF_SFA   + MMA_STAGES * 1024;
    constexpr uint32_t OFF_HSF    = OFF_XSF   + XSF_BYTES;
    constexpr uint32_t OFF_MISC   = (OFF_HSF  + HSF_BYTES + 255u) & ~255u;

    // Barriers: cfull[5], cempty[5], mfp4[3], mqmx[3], mempty[3], acc_full[16], acc_empty[16],
    //           h_full[2], h_empty[2], x_full[3], x_empty[3], x_ready[14] -> 75 * 8 = 600 B -> +640
    uint64_t* mbar_cfull     = reinterpret_cast<uint64_t*>(smem + OFF_MISC);
    uint64_t* mbar_cempty    = mbar_cfull     + COMP_STAGES;
    uint64_t* mbar_mfp4      = mbar_cempty    + COMP_STAGES;
    uint64_t* mbar_mqmx      = mbar_mfp4      + MMA_STAGES;
    uint64_t* mbar_mempty    = mbar_mqmx      + MMA_STAGES;
    uint64_t* mbar_acc_full  = mbar_mempty    + MMA_STAGES;
    uint64_t* mbar_acc_empty = mbar_acc_full  + ACC_SLOTS;
    uint64_t* mbar_h_full    = mbar_acc_empty + ACC_SLOTS;
    uint64_t* mbar_h_empty   = mbar_h_full    + 2;
    uint64_t* mbar_x_full    = mbar_h_empty   + 2;
    uint64_t* mbar_x_empty   = mbar_x_full    + MMA_STAGES;
    uint64_t* mbar_x_ready   = mbar_x_empty   + MMA_STAGES;

    uint32_t* tmem_base_s    = reinterpret_cast<uint32_t*>(smem + OFF_MISC + 640);
    float*    ep_max_s       = reinterpret_cast<float*>(smem + OFF_MISC + 656);
    uint8_t*  ep_hstage_s    = smem + OFF_MISC + 912;
    int32_t*  rt_u_expert    = reinterpret_cast<int32_t*>(smem + OFF_MISC + 1424);
    int8_t*   rt_u_slots     = reinterpret_cast<int8_t*>(smem + OFF_MISC + 1936);
    int32_t*  rt_u_count     = reinterpret_cast<int32_t*>(smem + OFF_MISC + 2960);
    int32_t*  rt_warp_cnt    = reinterpret_cast<int32_t*>(smem + OFF_MISC + 2976);
    int32_t*  rt_uof         = reinterpret_cast<int32_t*>(smem + OFF_MISC + 2992);
    int32_t*  dyn_fc2_jobs   = reinterpret_cast<int32_t*>(smem + OFF_MISC + 3504); // 32-slot ring = 128 B
    int32_t*  dyn_fc2_gen    = reinterpret_cast<int32_t*>(smem + OFF_MISC + 3632); // 32-slot gen  = 128 B (ends +3760)

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int cta  = blockIdx.x;
    const int grid = gridDim.x;
    const uint32_t sm_base = cvta_smem(smem);

    int call_id = P.call_counter[cta] + 1;
    const int parity = call_id & 1;

    if (tid == 0) {
        #pragma unroll
        for (int i = 0; i < COMP_STAGES; ++i) {
            mbarrier_init(cvta_smem(&mbar_cfull[i]), 1);
            mbarrier_init(cvta_smem(&mbar_cempty[i]), 8);
        }
        #pragma unroll
        for (int i = 0; i < MMA_STAGES; ++i) {
            mbarrier_init(cvta_smem(&mbar_mfp4[i]), 1);
            mbarrier_init(cvta_smem(&mbar_mqmx[i]), 8);
            mbarrier_init(cvta_smem(&mbar_mempty[i]), 1);
            mbarrier_init(cvta_smem(&mbar_x_full[i]), 1);
            mbarrier_init(cvta_smem(&mbar_x_empty[i]), 1);
        }
        #pragma unroll
        for (int i = 0; i < ACC_SLOTS; ++i) {
            mbarrier_init(cvta_smem(&mbar_acc_full[i]), 1);
            mbarrier_init(cvta_smem(&mbar_acc_empty[i]), 1);
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            mbarrier_init(cvta_smem(&mbar_h_full[i]), 1);
            mbarrier_init(cvta_smem(&mbar_h_empty[i]), 1);
        }
        #pragma unroll
        for (int i = 0; i < W13_KSTAGES; ++i) {
            mbarrier_init(cvta_smem(&mbar_x_ready[i]), 4);
        }
        mbarrier_init_fence();
    }
    if (warp == 13) {
        uint32_t taddr = cvta_smem(tmem_base_s);
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;"
                     :: "r"(taddr) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    }

    {
        uint32_t* xsf_u32 = reinterpret_cast<uint32_t*>(smem + OFF_XSF);
        for (int i = tid; i < XSF_BYTES / 4; i += 480) xsf_u32[i] = 0u;
        uint32_t* hsf_u32 = reinterpret_cast<uint32_t*>(smem + OFF_HSF);
        for (int i = tid; i < HSF_BYTES / 4; i += 480) hsf_u32[i] = 0u;
        if (tid < 32) dyn_fc2_gen[tid] = -1;
    }
    if (cta == 0) {
        int32_t* other_hd = P.h_done + (parity ^ 1) * 1024;
        for (int u = tid; u < 1024; u += 480) other_hd[u] = 0;
        int32_t* other_pf = P.fc1_pflag + (parity ^ 1) * (2 * MAX_CTAS);
        if (tid < 2 * MAX_CTAS) other_pf[tid] = 0;
        // Keep inactive CTA call_counter slots synchronized across varying grid sizes.
        if (tid >= grid && tid < MAX_CTAS) P.call_counter[tid] = call_id;
    }

    if constexpr (!GROUPED) {
        int32_t* table = reinterpret_cast<int32_t*>(smem + OFF_MMA_W);
        for (int e = tid; e < E_MAX; e += 480) table[e] = 0x7FFFFFFF;
        if (tid < 256) reinterpret_cast<uint32_t*>(rt_u_slots)[tid] = 0xFFFFFFFFu;
        if (P.T < 8) {
            uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
            for (int idx = tid; idx < (8 - P.T) * 224; idx += 480) {
                int r = P.T + idx / 224, c = idx % 224;
                *reinterpret_cast<uint4*>(smem + OFF_X + (c >> 3) * 1024 + r * 128 + (((c & 7) ^ r) << 4)) = z4;
            }
        }
        __syncthreads();

        if (tid < 128) {
            const int n_pairs = P.T * 16;
            int myid = (tid < n_pairs) ? P.topk_ids[tid] : -1;
            if (myid >= 0) atomicMin(&table[myid], tid);
            asm volatile("bar.sync 3, 128;" ::: "memory");
            int firstk = (tid < n_pairs) ? table[myid] : -1;
            bool is_first = (tid < n_pairs) && (firstk == tid);
            uint32_t ballot = __ballot_sync(0xffffffff, is_first);
            if (lane == 0) rt_warp_cnt[warp] = __popc(ballot);
            asm volatile("bar.sync 3, 128;" ::: "memory");
            int base = 0;
            #pragma unroll
            for (int w = 0; w < 3; ++w) if (warp > w) base += rt_warp_cnt[w];
            int rank = base + __popc(ballot & ((1u << lane) - 1u));
            if (is_first) {
                rt_uof[tid] = rank;
                rt_u_expert[rank] = myid;
            }
            if (tid == 0) rt_u_count[0] = rt_warp_cnt[0] + rt_warp_cnt[1] + rt_warp_cnt[2] + rt_warp_cnt[3];
            asm volatile("bar.sync 3, 128;" ::: "memory");
            if (tid < n_pairs) {
                rt_u_slots[rt_uof[firstk] * 8 + (tid >> 4)] = (int8_t)(tid & 15);
            }
        }
        fence_proxy_async_cta();
    }
    __syncthreads();

    const int U = GROUPED ? *P.unit_count : rt_u_count[0];
    if (tid == 0) P.call_counter[cta] = call_id;
    if (U <= 0) {
        if (warp == 13) {
            tcgen05_fence_after();
            asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(tmem_base_s[0]) : "memory");
        }
        return;
    }

    const uint32_t tmem = tmem_base_s[0];
    int32_t* h_done_cur = P.h_done + parity * 1024;
    uint8_t* H_ws_cur   = P.H_ws   + (size_t)(parity * 1024) * 3072;
    uint8_t* HSF_ws_cur = P.HSF_ws + (size_t)(parity * 1024) * 128;

    auto get_unit_expert = [&](int u) -> int {
        return GROUPED ? P.unit_expert[u] : rt_u_expert[u];
    };

    const FlatRanges R = compute_flat_ranges(U, cta, grid);
    const bool fp4_4b  = (P.fp4_use_4b_scales != 0);

    // ========================================================================
    // ROLE 1: WARP 12 — Decoupled 5C+3M Single-Bulk TMA Producer!
    // ========================================================================
    if (warp == 12) {
        if (lane == 0) {
            int mslot = 0, mphase = 0, mstep = 0;
            int cslot = 0, cphase = 0, cstep = 0;
            bool prev_was_qmx = false;
            int last_cs = 0, last_cp = 0;

            auto issue_stage = [&](int is_fc2, int pair_stage, uint8_t tier, int slot, int r_or_p, int ks) {
                bool is_qmx = (tier != 0) || fp4_4b;

                if (!is_qmx) {
                    if (prev_was_qmx) {
                        mbarrier_wait(cvta_smem(&mbar_cempty[last_cs]), last_cp);
                        prev_was_qmx = false;
                    }
                    if (mstep >= MMA_STAGES) mbarrier_wait(cvta_smem(&mbar_mempty[mslot]), mphase ^ 1);
                    uint32_t bar   = cvta_smem(&mbar_mfp4[mslot]);
                    uint32_t w_dst = sm_base + OFF_MMA_W + mslot * 32768;
                    uint32_t s_dst = sm_base + OFF_SFA   + mslot * 1024;
                    mbarrier_arrive_expect_tx(bar, 16384u + 1024u);
                    if (!is_fc2) {
                        load_tma3_evict(w_dst, &w13_fp4_tmap, bar, slot * W13_ROWS + r_or_p * 128, ks * 2);
                        size_t sf_off = ((size_t)slot * W13_TILES + r_or_p) * (14 * 1024) + (size_t)ks * 1024;
                        copy_bulk_evict(s_dst, P.s13_fp4 + sf_off, 1024u, bar);
                    } else if (pair_stage < 2) {
                        int r = r_or_p * 2 + pair_stage;
                        load_tma3_evict(w_dst, &w2_fp4_tmap_c2, bar, slot * K_HID + r * 128, 0);
                        size_t sf_off = ((size_t)slot * W2_TILES + r) * (3 * 512);
                        copy_bulk_evict(s_dst, P.s2_fp4 + sf_off, 1024u, bar);
                    } else {
                        int r0 = r_or_p * 2;
                        load_tma3_evict(w_dst, &w2_fp4_tmap_c1, bar, slot * K_HID + r0 * 128, 2);
                        size_t sf0 = ((size_t)slot * W2_TILES + r0)     * (3 * 512) + 1024;
                        size_t sf1 = ((size_t)slot * W2_TILES + r0 + 1) * (3 * 512) + 1024;
                        copy_bulk_evict(s_dst,       P.s2_fp4 + sf0, 512u, bar);
                        copy_bulk_evict(s_dst + 512, P.s2_fp4 + sf1, 512u, bar);
                    }
                } else {
                    if (cstep >= COMP_STAGES) mbarrier_wait(cvta_smem(&mbar_cempty[cslot]), cphase ^ 1);
                    uint32_t bar = cvta_smem(&mbar_cfull[cslot]);
                    uint32_t dst = sm_base + OFF_COMP + cslot * 12800;

                    if (tier == 0) {
                        if (prev_was_qmx) {
                            mbarrier_wait(cvta_smem(&mbar_cempty[last_cs]), last_cp);
                            prev_was_qmx = false;
                        }
                        if (mstep >= MMA_STAGES) mbarrier_wait(cvta_smem(&mbar_mempty[mslot]), mphase ^ 1);
                        uint32_t w_dst = sm_base + OFF_MMA_W + mslot * 32768;
                        mbarrier_arrive_expect_tx(bar, 16384u + 512u);
                        if (!is_fc2) {
                            load_tma3_evict(w_dst, &w13_fp4_tmap, bar, slot * W13_ROWS + r_or_p * 128, ks * 2);
                            size_t sf_off = ((size_t)slot * W13_TILES + r_or_p) * (28 * 256) + (size_t)ks * 512;
                            copy_bulk_evict(dst, P.s13_fp4 + sf_off, 512u, bar);
                        } else if (pair_stage < 2) {
                            int r = r_or_p * 2 + pair_stage;
                            load_tma3_evict(w_dst, &w2_fp4_tmap_c2, bar, slot * K_HID + r * 128, 0);
                            size_t sf_off = ((size_t)slot * W2_TILES + r) * (3 * 256);
                            copy_bulk_evict(dst, P.s2_fp4 + sf_off, 512u, bar);
                        } else {
                            int r0 = r_or_p * 2;
                            load_tma3_evict(w_dst, &w2_fp4_tmap_c1, bar, slot * K_HID + r0 * 128, 2);
                            size_t sf0 = ((size_t)slot * W2_TILES + r0)     * (3 * 256) + 512;
                            size_t sf1 = ((size_t)slot * W2_TILES + r0 + 1) * (3 * 256) + 512;
                            copy_bulk_evict(dst,       P.s2_fp4 + sf0, 256u, bar);
                            copy_bulk_evict(dst + 256, P.s2_fp4 + sf1, 256u, bar);
                        }
                    } else {
                        uint32_t stg_bytes = (tier == 1) ? Q3_STG_BYTES : Q2_STG_BYTES;
                        mbarrier_arrive_expect_tx(bar, stg_bytes);
                        const uint8_t* base_p = is_fc2
                            ? ((tier == 1) ? P.w2_q3  : P.w2_q2)
                            : ((tier == 1) ? P.w13_q3 : P.w13_q2);
                        size_t stg_idx = is_fc2
                            ? (((size_t)slot * W2_PAIRS + r_or_p) * 3 + (size_t)pair_stage)
                            : (((size_t)slot * W13_TILES + r_or_p) * W13_KSTAGES + (size_t)ks);
                        copy_bulk_evict(dst, base_p + stg_idx * stg_bytes, stg_bytes, bar);
                        prev_was_qmx = true;
                        last_cs = cslot; last_cp = cphase;
                    }
                    ++cstep;
                    if (++cslot == COMP_STAGES) { cslot = 0; cphase ^= 1; }
                }

                ++mstep;
                if (++mslot == MMA_STAGES) { mslot = 0; mphase ^= 1; }
            };

            for (int grp = 0; grp < 2; ++grp) {
                int lo = R.s1_lo[grp], hi = R.s1_hi[grp];
                if (lo >= hi) continue;
                int tile = lo / W13_KSTAGES, ks = lo % W13_KSTAGES;
                int u = R.u_start[grp] + tile / W13_TILES, r = tile % W13_TILES;
                int e = get_unit_expert(u);
                uint8_t tier = P.expert_tier[e];
                int slot     = P.expert_slot[e];
                for (int s = lo; s < hi; ++s) {
                    issue_stage(0, 0, tier, slot, r, ks);
                    if (++ks == W13_KSTAGES) {
                        ks = 0;
                        if (++r == W13_TILES) {
                            r = 0; ++u;
                            if (s + 1 < hi) { e = get_unit_expert(u); tier = P.expert_tier[e]; slot = P.expert_slot[e]; }
                        }
                    }
                }
            }
            // Dynamic FC2 work-stealing (claims 2 contiguous pairs at a time -> minimal H reloads + 0 tail straggler!)
            const int total_fc2_pairs = U * W2_PAIRS;
            int dj = 0;
            for (;;) {
                int j_base = atomicAdd(&h_done_cur[1023], 2);
                if (j_base >= total_fc2_pairs) break;
                int j_end = (j_base + 2 <= total_fc2_pairs) ? (j_base + 2) : total_fc2_pairs;
                for (int j = j_base; j < j_end; ++j) {
                    int dslot = dj & 31;
                    dyn_fc2_jobs[dslot] = j;
                    st_release_cta_smem(&dyn_fc2_gen[dslot], dj);
                    ++dj;
                    int u = j / W2_PAIRS, p = j % W2_PAIRS;
                    int e = get_unit_expert(u);
                    uint8_t tier = P.expert_tier[e];
                    int slot = P.expert_slot[e];
                    issue_stage(1, 0, tier, slot, p, 0);
                    issue_stage(1, 1, tier, slot, p, 0);
                    issue_stage(1, 2, tier, slot, p, 0);
                }
            }
            {
                int dslot = dj & 31;
                dyn_fc2_jobs[dslot] = -1;
                st_release_cta_smem(&dyn_fc2_gen[dslot], dj);
            }
        }
    }
    // ========================================================================
    // ROLE 2: WARPS 4..11 (256 threads) — Zero-bar.sync Decoupled PRMT-LUT Unpack!
    // ========================================================================
    else if (warp >= 4 && warp < 12) {
        const int u_tid = tid - 128;
        int mslot = 0, mphase = 0, mstep = 0;
        int cslot = 0, cphase = 0;

        auto unpack_stage = [&](bool is_fc2, uint8_t tier) {
            bool is_qmx = (tier != 0) || fp4_4b;
            if (!is_qmx) {
                ++mstep;
                if (++mslot == MMA_STAGES) { mslot = 0; mphase ^= 1; }
                return;
            }
            mbarrier_wait(cvta_smem(&mbar_cfull[cslot]), cphase);
            if (tier != 0 && mstep >= MMA_STAGES) {
                mbarrier_wait(cvta_smem(&mbar_mempty[mslot]), mphase ^ 1);
            }

            const uint8_t* comp_base = smem + OFF_COMP + cslot * 12800;
            uint32_t* dst_sf = reinterpret_cast<uint32_t*>(smem + OFF_SFA + mslot * 1024);

            if (tier == 0) {
                const uint16_t* sf_src = reinterpret_cast<const uint16_t*>(comp_base);
                const uint32_t* lut = is_fc2 ? P.s2_fp4_lut : P.s13_fp4_lut;
                dst_sf[u_tid] = decode_scales4(sf_src[u_tid], lut[0], lut[1], lut[2], lut[3]);
            } else {
                uint8_t* dst_w = smem + OFF_MMA_W + mslot * 32768;
                unpack_256th_vec4_decoupled(
                    tier, comp_base, dst_w, dst_sf, u_tid,
                    is_fc2 ? P.r2_q3_0 : P.r13_q3_0, is_fc2 ? P.r2_q3_1 : P.r13_q3_1,
                    is_fc2 ? P.s2_q3_lut : P.s13_q3_lut,
                    is_fc2 ? P.r2_q2_0 : P.r13_q2_0,
                    is_fc2 ? P.s2_q2_lut : P.s13_q2_lut);
            }

            fence_proxy_async_cta();
            __syncwarp();
            if (lane == 0) {
                mbarrier_arrive(cvta_smem(&mbar_cempty[cslot]));
                mbarrier_arrive(cvta_smem(&mbar_mqmx[mslot]));
            }
            if (++cslot == COMP_STAGES) { cslot = 0; cphase ^= 1; }
            ++mstep;
            if (++mslot == MMA_STAGES) { mslot = 0; mphase ^= 1; }
        };

        for (int grp = 0; grp < 2; ++grp) {
            int lo = R.s1_lo[grp], hi = R.s1_hi[grp];
            if (lo >= hi) continue;
            int tile = lo / W13_KSTAGES, ks = lo % W13_KSTAGES;
            int u = R.u_start[grp] + tile / W13_TILES, r = tile % W13_TILES;
            uint8_t tier = P.expert_tier[get_unit_expert(u)];
            for (int s = lo; s < hi; ++s) {
                unpack_stage(false, tier);
                if (++ks == W13_KSTAGES) {
                    ks = 0;
                    if (++r == W13_TILES) {
                        r = 0; ++u;
                        if (s + 1 < hi) tier = P.expert_tier[get_unit_expert(u)];
                    }
                }
            }
        }
        for (int dj = 0; ; ++dj) {
            int dslot = dj & 31;
            while (ld_acquire_cta_smem(&dyn_fc2_gen[dslot]) != dj) {}
            int j = dyn_fc2_jobs[dslot];
            if (j < 0) break;
            uint8_t tier = P.expert_tier[get_unit_expert(j / W2_PAIRS)];
            unpack_stage(true, tier);
            unpack_stage(true, tier);
            unpack_stage(true, tier);
        }
    }
    // ========================================================================
    // ROLE 3: WARP 14 — Double-Buffered H_smem Loader (+ Grouped X Loader)
    // ========================================================================
    else if (warp == 14) {
        if constexpr (GROUPED) {
            int mslot = 0, mphase = 0, step = 0;
            for (int grp = 0; grp < 2; ++grp) {
                int lo = R.s1_lo[grp], hi = R.s1_hi[grp];
                if (lo >= hi) continue;
                int tile = lo / W13_KSTAGES, ks = lo % W13_KSTAGES;
                int u = R.u_start[grp] + tile / W13_TILES, r = tile % W13_TILES;

                int tk0, tk1, tk2, tk3, tk4, tk5, tk6, tk7;
                const uint8_t *xp = nullptr, *xsf = nullptr;
                auto load_unit_toks = [&](int uu) {
                    uint8_t tier = P.expert_tier[get_unit_expert(uu)];
                    bool use_h32 = (tier == 1 && P.q3_use_h32) || (tier == 2 && P.q2_use_h32);
                    xp  = use_h32 ? P.X_plan_h32   : P.X_plan;
                    xsf = use_h32 ? P.XSF_plan_h32 : P.XSF_plan;
                    int my_tok = -1;
                    if (lane < 8) {
                        int16_t pr = P.unit_pairs[uu * 8 + lane];
                        my_tok = (pr >= 0) ? (pr >> 4) : -1;
                    }
                    tk0 = __shfl_sync(0xffffffff, my_tok, 0); tk1 = __shfl_sync(0xffffffff, my_tok, 1);
                    tk2 = __shfl_sync(0xffffffff, my_tok, 2); tk3 = __shfl_sync(0xffffffff, my_tok, 3);
                    tk4 = __shfl_sync(0xffffffff, my_tok, 4); tk5 = __shfl_sync(0xffffffff, my_tok, 5);
                    tk6 = __shfl_sync(0xffffffff, my_tok, 6); tk7 = __shfl_sync(0xffffffff, my_tok, 7);
                };
                auto get_tk = [&](int m) -> int {
                    switch (m) {
                        case 0: return tk0; case 1: return tk1; case 2: return tk2; case 3: return tk3;
                        case 4: return tk4; case 5: return tk5; case 6: return tk6; default: return tk7;
                    }
                };
                load_unit_toks(u);

                for (int s = lo; s < hi; ++s) {
                    if (step >= MMA_STAGES) mbarrier_wait(cvta_smem(&mbar_x_empty[mslot]), mphase ^ 1);
                    uint8_t* x_slot   = smem + OFF_X   + mslot * 2048;
                    uint8_t* xsf_slot = smem + OFF_XSF + mslot * 1024;
                    int c16 = lane & 15, half_r = lane >> 4;
                    #pragma unroll
                    for (int r4 = 0; r4 < 4; ++r4) {
                        int m = r4 * 2 + half_r;
                        int tk = get_tk(m);
                        uint4 v = (tk >= 0)
                            ? *reinterpret_cast<const uint4*>(xp + (size_t)tk * K_HID + ks * 256 + c16 * 16)
                            : make_uint4(0u, 0u, 0u, 0u);
                        uint32_t off = (c16 >> 3) * 1024 + m * 128 + (((c16 & 7) ^ m) << 4);
                        *reinterpret_cast<uint4*>(x_slot + off) = v;
                    }
                    #pragma unroll
                    for (int k2 = 0; k2 < 2; ++k2) {
                        int idx64 = lane + k2 * 32;
                        int m = idx64 >> 3, kb8 = idx64 & 7;
                        int tk = get_tk(m);
                        uint8_t sb = (tk >= 0) ? xsf[(size_t)tk * 112 + ks * 8 + kb8] : 0u;
                        xsf_slot[(kb8 >> 2) * 512 + m * 16 + (kb8 & 3)] = sb;
                    }
                    fence_proxy_async_cta();
                    __syncwarp();
                    if (lane == 0) mbarrier_arrive(cvta_smem(&mbar_x_full[mslot]));
                    ++step;
                    if (++mslot == MMA_STAGES) { mslot = 0; mphase ^= 1; }
                    if (++ks == W13_KSTAGES) {
                        ks = 0;
                        if (++r == W13_TILES) {
                            r = 0; ++u;
                            if (s + 1 < hi) load_unit_toks(u);
                        }
                    }
                }
            }
        }

        int cur_u = -1;
        int ord = -1;
        for (int dj = 0; ; ++dj) {
            int j = -2;
            if (lane == 0) {
                int dslot = dj & 31;
                while (ld_acquire_cta_smem(&dyn_fc2_gen[dslot]) != dj) {}
                j = dyn_fc2_jobs[dslot];
            }
            j = __shfl_sync(0xffffffff, j, 0);
            if (j < 0) break;
            int u = j / W2_PAIRS;
            if (u == cur_u) continue;
            cur_u = u;
            ++ord;
            int hbuf = ord & 1;
            if (ord >= 2) mbarrier_wait(cvta_smem(&mbar_h_empty[hbuf]), ((ord >> 1) - 1) & 1);
            if (lane == 0) {
                while (ld_acquire_gpu(&h_done_cur[u]) < W13_TILES) {
                    asm volatile("nanosleep.u32 32;");
                }
            }
            __syncwarp();

            uint8_t tier = P.expert_tier[get_unit_expert(u)];
            bool use_h32 = (tier == 1 && P.q3_use_h32) || (tier == 2 && P.q2_use_h32);
            const uint8_t* h_src = (use_h32 ? (P.H_ws_h32 + (size_t)(parity * 1024) * 3072) : H_ws_cur) + (size_t)u * 3072;
            const uint8_t* s_src = (use_h32 ? (P.HSF_ws_h32 + (size_t)(parity * 1024) * 128) : HSF_ws_cur) + (size_t)u * 128;

            uint4* h_dst = reinterpret_cast<uint4*>(smem + OFF_H + hbuf * 3072);
            const uint4* h_src4 = reinterpret_cast<const uint4*>(h_src);
            #pragma unroll
            for (int v = 0; v < 6; ++v) h_dst[lane + v * 32] = h_src4[lane + v * 32];

            uint8_t* s_dst = smem + OFF_HSF + hbuf * (3 * 128 + 384);
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                s_dst[c * 128 + (lane >> 2) * 16 + (lane & 3)] = s_src[c * 32 + (lane >> 2) * 4 + (lane & 3)];
            }
            fence_proxy_async_cta();
            __syncwarp();
            if (lane == 0) mbarrier_arrive(cvta_smem(&mbar_h_full[hbuf]));
        }
    }
    // ========================================================================
    // ROLE 4: WARP 13 — tcgen05.mma Consumer (512-col TMEM!)
    //   TMEM cols: acc [0..127] (16x8), sfa [128..151] (3x8), xsf [160..271] (14x8), hsf [272..295] (2x12)
    // ========================================================================
    else if (warp == 13) {
        const uint64_t a0_desc   = make_smem_desc(sm_base + OFF_MMA_W, true);
        const uint64_t sfa0_desc = make_smem_desc(sm_base + OFF_SFA,   false);
        const uint64_t x0_desc   = make_smem_desc(sm_base + OFF_X,     true);
        const uint64_t xsf0_desc = make_smem_desc(sm_base + OFF_XSF,   false);
        const uint64_t h0_desc   = make_smem_desc(sm_base + OFF_H,     true);
        const uint64_t hsf0_desc = make_smem_desc(sm_base + OFF_HSF,   false);

        int mslot = 0, mphase = 0;
        int tile_idx = 0;
        uint32_t fp4_ph_mask = 0u;
        uint32_t qmx_ph_mask = 0u;
        uint32_t x_seen_mask = 0u;

        auto wait_weight = [&](int sl, uint8_t tier) {
            if (tier == 0 && !fp4_4b) {
                uint32_t ph = (fp4_ph_mask >> sl) & 1u;
                mbarrier_wait(cvta_smem(&mbar_mfp4[sl]), ph);
                fp4_ph_mask ^= (1u << sl);
            } else {
                uint32_t ph = (qmx_ph_mask >> sl) & 1u;
                mbarrier_wait(cvta_smem(&mbar_mqmx[sl]), ph);
                qmx_ph_mask ^= (1u << sl);
            }
        };

        for (int grp = 0; grp < 2; ++grp) {
            int lo = R.s1_lo[grp], hi = R.s1_hi[grp];
            int s = lo;
            while (s < hi) {
                int tile = s / W13_KSTAGES;
                int ks0  = s % W13_KSTAGES;
                int end  = s + (W13_KSTAGES - ks0);
                if (end > hi) end = hi;
                int u = R.u_start[grp] + tile / W13_TILES;
                uint8_t tier = P.expert_tier[get_unit_expert(u)];
                uint32_t idesc0 = (tier == 0) ? 0x08820280u : 0x08820000u;

                int acc_slot  = tile_idx & (ACC_SLOTS - 1);
                int acc_phase = (tile_idx >> 4) & 1;
                if (tile_idx >= ACC_SLOTS) mbarrier_wait(cvta_smem(&mbar_acc_empty[acc_slot]), acc_phase ^ 1);

                int ks = ks0;
                for (int t = s; t < end; ++t, ++ks) {
                    wait_weight(mslot, tier);
                    uint32_t copy_xsf = 0u;
                    if constexpr (GROUPED) {
                        mbarrier_wait(cvta_smem(&mbar_x_full[mslot]), mphase);
                        copy_xsf = 1u;
                    } else if (((x_seen_mask >> ks) & 1u) == 0u) {
                        mbarrier_wait(cvta_smem(&mbar_x_ready[ks]), 0);
                        x_seen_mask |= (1u << ks);
                        copy_xsf = 1u;
                    }
                    tcgen05_fence_after();

                    uint32_t sfa_col = tmem + 128 + mslot * 8;
                    uint32_t acc_bar = (t == end - 1) ? cvta_smem(&mbar_acc_full[acc_slot]) : 0u;

                    if constexpr (!GROUPED) {
                        mma_k256<8, false>(
                            tmem + acc_slot * 8,
                            a0_desc + (uint64_t)(mslot * 2048),
                            x0_desc + (uint64_t)(ks * 128),
                            sfa_col, sfa0_desc + (uint64_t)(mslot * 64),
                            tmem + 160 + ks * 8, xsf0_desc + (uint64_t)(ks * 16),
                            copy_xsf, idesc0, (t != s) ? 1u : 0u,
                            cvta_smem(&mbar_mempty[mslot]), acc_bar, 0u);
                    } else {
                        mma_k256<32, false>(
                            tmem + acc_slot * 8,
                            a0_desc + (uint64_t)(mslot * 2048),
                            x0_desc + (uint64_t)(mslot * 128),
                            sfa_col, sfa0_desc + (uint64_t)(mslot * 64),
                            tmem + 160 + mslot * 8, xsf0_desc + (uint64_t)(mslot * 64),
                            1u, idesc0, (t != s) ? 1u : 0u,
                            cvta_smem(&mbar_mempty[mslot]), acc_bar,
                            cvta_smem(&mbar_x_empty[mslot]));
                    }
                    if (++mslot == MMA_STAGES) { mslot = 0; mphase ^= 1; }
                }
                ++tile_idx;
                s = end;
            }
        }

        int cur_u = -1;
        int ord = -1;
        int hbuf = 0;
        for (int dj = 0; ; ++dj) {
            int dslot = dj & 31;
            while (ld_acquire_cta_smem(&dyn_fc2_gen[dslot]) != dj) {}
            int j = dyn_fc2_jobs[dslot];
            if (j < 0) break;
            int u = j / W2_PAIRS;
            uint8_t tier = P.expert_tier[get_unit_expert(u)];
            uint32_t idesc0 = (tier == 0) ? 0x08820280u : 0x08820000u;

            uint32_t copy_hsf = 0u, rel_h = 0u;
            if (u != cur_u) {
                if (cur_u >= 0) rel_h = cvta_smem(&mbar_h_empty[hbuf]);
                cur_u = u;
                ++ord;
                hbuf = ord & 1;
                mbarrier_wait(cvta_smem(&mbar_h_full[hbuf]), (ord >> 1) & 1);
                copy_hsf = 1u;
            }
            uint64_t hd  = h0_desc   + (uint64_t)(hbuf * (3072 / 16));
            uint64_t hsd = hsf0_desc + (uint64_t)(hbuf * ((3 * 128 + 384) / 16));
            uint32_t hsf_col = tmem + 272 + hbuf * 12;

            int acc0_slot = tile_idx & (ACC_SLOTS - 1),       acc0_ph = (tile_idx >> 4) & 1;
            int acc1_slot = (tile_idx + 1) & (ACC_SLOTS - 1), acc1_ph = ((tile_idx + 1) >> 4) & 1;

            if (tile_idx >= ACC_SLOTS) mbarrier_wait(cvta_smem(&mbar_acc_empty[acc0_slot]), acc0_ph ^ 1);
            {
                wait_weight(mslot, tier);
                tcgen05_fence_after();
                mma_k256<8, true>(
                    tmem + acc0_slot * 8,
                    a0_desc + (uint64_t)(mslot * 2048), hd,
                    tmem + 128 + mslot * 8, sfa0_desc + (uint64_t)(mslot * 64),
                    hsf_col, hsd, copy_hsf, idesc0, 0u,
                    cvta_smem(&mbar_mempty[mslot]), 0u, rel_h);
                if (++mslot == MMA_STAGES) { mslot = 0; mphase ^= 1; }
            }
            if (tile_idx + 1 >= ACC_SLOTS) mbarrier_wait(cvta_smem(&mbar_acc_empty[acc1_slot]), acc1_ph ^ 1);
            {
                wait_weight(mslot, tier);
                tcgen05_fence_after();
                mma_k256<8, true>(
                    tmem + acc1_slot * 8,
                    a0_desc + (uint64_t)(mslot * 2048), hd,
                    tmem + 128 + mslot * 8, sfa0_desc + (uint64_t)(mslot * 64),
                    hsf_col, hsd, 0u, idesc0, 0u,
                    cvta_smem(&mbar_mempty[mslot]), 0u, 0u);
                if (++mslot == MMA_STAGES) { mslot = 0; mphase ^= 1; }
            }
            {
                wait_weight(mslot, tier);
                tcgen05_fence_after();
                mma_fc2_pair_chunk2(
                    tmem + acc0_slot * 8, tmem + acc1_slot * 8,
                    a0_desc + (uint64_t)(mslot * 2048), hd + 128,
                    tmem + 128 + mslot * 8, sfa0_desc + (uint64_t)(mslot * 64),
                    hsf_col + 8, idesc0,
                    cvta_smem(&mbar_mempty[mslot]),
                    cvta_smem(&mbar_acc_full[acc0_slot]),
                    cvta_smem(&mbar_acc_full[acc1_slot]));
                if (++mslot == MMA_STAGES) { mslot = 0; mphase ^= 1; }
            }
            tile_idx += 2;
        }
        if (cur_u >= 0 && lane == 0) tcgen05_commit(cvta_smem(&mbar_h_empty[hbuf]));
    }
    // ========================================================================
    // ROLE 5: WARPS 0..3 (128 threads, ew = warp = 0..3) — X Quant + Epilogue
    // ========================================================================
    else {
        const int ep_tid = tid;
        const int ew = warp;
        const int ep_row = 32 * ew + lane;
        const bool up_lane = ((lane & 8) == 0);
        const int c_local = ew * 16 + ((lane >> 4) << 3) + (lane & 7);

        if constexpr (!GROUPED) {
            const int first_ks = (R.s1_lo[0] < R.s1_hi[0]) ? (R.s1_lo[0] % W13_KSTAGES) : 0;
            const int lane_in_4 = ep_tid & 3;
            const int blk_in_32 = ep_tid >> 2;
            const int blks_per_ks = P.T * 8;
            for (int k_off = 0; k_off < W13_KSTAGES; ++k_off) {
                int ks = first_ks + k_off;
                if (ks >= W13_KSTAGES) ks -= W13_KSTAGES;
                for (int b = blk_in_32; b < blks_per_ks; b += 32) {
                    int tok = b >> 3;
                    int kb8 = b & 7;
                    int kb  = ks * 8 + kb8;
                    uint4 raw = *reinterpret_cast<const uint4*>(P.X_bf16 + (size_t)tok * K_HID + kb * 32 + lane_in_4 * 8);
                    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
                    float2 f0 = __bfloat1622float2(p[0]), f1 = __bfloat1622float2(p[1]);
                    float2 f2 = __bfloat1622float2(p[2]), f3 = __bfloat1622float2(p[3]);
                    float amax = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                                       fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
                    int sc = mx_exponent(amax);
                    float rsc = mx_rescale(sc);
                    uint32_t w0 = pack_fp8x4(f0.x * rsc, f0.y * rsc, f1.x * rsc, f1.y * rsc);
                    uint32_t w1 = pack_fp8x4(f2.x * rsc, f2.y * rsc, f3.x * rsc, f3.y * rsc);
                    int chunk = kb >> 2;
                    int col16 = ((kb & 3) << 1) + (lane_in_4 >> 1);
                    uint32_t off = chunk * 1024 + tok * 128 + ((col16 ^ tok) << 4) + ((lane_in_4 & 1) << 3);
                    *reinterpret_cast<uint2*>(smem + OFF_X + off) = make_uint2(w0, w1);
                    if (lane_in_4 == 0) smem[OFF_XSF + chunk * 128 + tok * 16 + (kb & 3)] = (uint8_t)sc;
                }
                fence_proxy_async_cta();
                __syncwarp();
                if (lane == 0) mbarrier_arrive(cvta_smem(&mbar_x_ready[ks]));
            }
        }

        int tile_idx = 0;

        for (int grp = 0; grp < 2; ++grp) {
            int lo = R.s1_lo[grp], hi = R.s1_hi[grp];
            int size_g = R.s1_size[grp];
            int s = lo;
            while (s < hi) {
                int tile = s / W13_KSTAGES;
                int ks0  = s % W13_KSTAGES;
                int end  = s + (W13_KSTAGES - ks0);
                if (end > hi) end = hi;
                int u = R.u_start[grp] + tile / W13_TILES;
                int r = tile % W13_TILES;

                int acc_slot  = tile_idx & (ACC_SLOTS - 1);
                int acc_phase = (tile_idx >> 4) & 1;
                mbarrier_wait(cvta_smem(&mbar_acc_full[acc_slot]), acc_phase);
                tcgen05_fence_after();
                float acc[8];
                load_tmem_8(tmem + ((uint32_t)(32 * ew) << 16) + acc_slot * 8, acc);
                tcgen05_fence_before();
                asm volatile("bar.sync 1, 128;" ::: "memory");
                if (ep_tid == 0) mbarrier_arrive(cvta_smem(&mbar_acc_empty[acc_slot]));

                int tile_start = tile * W13_KSTAGES;
                bool is_owner = (tile_start >= lo);

                if (!is_owner) {
                    size_t pbase = ((size_t)(parity * 2 + grp) * MAX_CTAS + cta) * (8 * 128);
                    float* dst_p = P.fc1_partials + pbase;
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) dst_p[m * 128 + ep_row] = acc[m];
                    asm volatile("bar.sync 1, 128;" ::: "memory");
                    if (ep_tid == 0) st_release_gpu(&P.fc1_pflag[(parity * 2 + grp) * MAX_CTAS + cta], 1);
                } else {
                    int peer = cta + 1;
                    while (peer < grid && ((peer * size_g) / grid) < (tile_start + W13_KSTAGES)) {
                        int p_lo = (peer * size_g) / grid;
                        int p_hi = ((peer + 1) * size_g) / grid;
                        if (p_hi > p_lo) {
                            int flag_idx = (parity * 2 + grp) * MAX_CTAS + peer;
                            if (ep_tid == 0) {
                                while (ld_acquire_gpu(&P.fc1_pflag[flag_idx]) == 0) {
                                    asm volatile("nanosleep.u32 32;");
                                }
                            }
                            asm volatile("bar.sync 1, 128;" ::: "memory");
                            size_t pbase = ((size_t)(parity * 2 + grp) * MAX_CTAS + peer) * (8 * 128);
                            const float* src_p = P.fc1_partials + pbase;
                            #pragma unroll
                            for (int m = 0; m < 8; ++m) acc[m] += src_p[m * 128 + ep_row];
                        }
                        ++peer;
                    }

                    float h[8], amax[8];
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        float g = __shfl_xor_sync(0xffffffff, acc[m], 8);
                        h[m] = up_lane ? situ_f32(g, acc[m]) : 0.0f;
                        amax[m] = fabsf(h[m]);
                    }
                    uint8_t tier = P.expert_tier[get_unit_expert(u)];
                    const bool need_h32 = (tier == 1 && P.q3_use_h32) || (tier == 2 && P.q2_use_h32);

                    if (!need_h32) {
                        #pragma unroll
                        for (int m = 0; m < 8; ++m) {
                            float a = amax[m];
                            a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, 1));
                            a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, 2));
                            a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, 4));
                            a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, 16));
                            if (lane == 0) ep_max_s[ew * 8 + m] = a;
                        }
                        asm volatile("bar.sync 1, 128;" ::: "memory");

                        uint8_t* h_dst   = H_ws_cur   + (size_t)u * 3072;
                        uint8_t* hsf_dst = HSF_ws_cur + (size_t)u * 128;

                        #pragma unroll
                        for (int m = 0; m < 8; ++m) {
                            float m32 = fmaxf(ep_max_s[ew * 8 + m], ep_max_s[(ew ^ 1) * 8 + m]);
                            int sc = mx_exponent(m32);
                            float rsc = mx_rescale(sc);
                            if (up_lane) ep_hstage_s[m * 64 + c_local] = cvt_e4m3_single(h[m] * rsc);
                            if (lane == 0 && (ew & 1) == 0) {
                                int blk32 = r * 2 + (ew >> 1);
                                hsf_dst[(blk32 >> 2) * 32 + m * 4 + (blk32 & 3)] = (uint8_t)sc;
                            }
                        }
                        asm volatile("bar.sync 1, 128;" ::: "memory");

                        if (ep_tid < 32) {
                            int m = ep_tid >> 2, c4 = ep_tid & 3;
                            int global_col16 = r * 4 + c4;
                            int chunk = global_col16 >> 3, col16 = global_col16 & 7;
                            uint32_t off = chunk * 1024 + m * 128 + ((col16 ^ m) << 4);
                            *reinterpret_cast<uint4*>(h_dst + off) =
                                *reinterpret_cast<const uint4*>(ep_hstage_s + m * 64 + c4 * 16);
                        }
                    } else {
                        uint8_t* h_dst   = P.H_ws_h32   + (size_t)(parity * 1024 + u) * 3072;
                        uint8_t* hsf_dst = P.HSF_ws_h32 + (size_t)(parity * 1024 + u) * 128;
                        float* fbuf = reinterpret_cast<float*>(ep_hstage_s);
                        for (int m = 0; m < 8; ++m) {
                            if (up_lane) fbuf[c_local] = h[m];
                            asm volatile("bar.sync 1, 128;" ::: "memory");
                            if (ew < 2) {
                                int blk_local = ew;
                                float vh = warp_h32(fbuf[blk_local * 32 + lane], lane);
                                float ah = fabsf(vh);
                                #pragma unroll
                                for (int sh = 16; sh >= 1; sh >>= 1) ah = fmaxf(ah, __shfl_xor_sync(0xffffffff, ah, sh));
                                int sc = mx_exponent(ah);
                                float rsc = mx_rescale(sc);
                                int c_g = r * 64 + blk_local * 32 + lane;
                                int chunk = c_g >> 7, col_in_c = c_g & 127;
                                h_dst[chunk * 1024 + m * 128 + (((col_in_c >> 4) ^ m) << 4) + (col_in_c & 15)] =
                                    cvt_e4m3_single(vh * rsc);
                                if (lane == 0) {
                                    int blk32 = r * 2 + blk_local;
                                    hsf_dst[(blk32 >> 2) * 32 + m * 4 + (blk32 & 3)] = (uint8_t)sc;
                                }
                            }
                            asm volatile("bar.sync 1, 128;" ::: "memory");
                        }
                    }

                    asm volatile("fence.acq_rel.gpu;" ::: "memory");
                    asm volatile("bar.sync 1, 128;" ::: "memory");
                    if (ep_tid == 0) red_release_gpu_add(&h_done_cur[u], 1);
                }
                ++tile_idx;
                s = end;
            }
        }

        for (int dj = 0; ; ++dj) {
            int dslot = dj & 31;
            while (ld_acquire_cta_smem(&dyn_fc2_gen[dslot]) != dj) {}
            int j = dyn_fc2_jobs[dslot];
            if (j < 0) break;
            int u = j / W2_PAIRS;
            int p = j % W2_PAIRS;
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                int r = p * 2 + half;
                int acc_slot  = tile_idx & (ACC_SLOTS - 1);
                int acc_phase = (tile_idx >> 4) & 1;

                mbarrier_wait(cvta_smem(&mbar_acc_full[acc_slot]), acc_phase);
                tcgen05_fence_after();
                float acc[8];
                load_tmem_8(tmem + ((uint32_t)(32 * ew) << 16) + acc_slot * 8, acc);
                tcgen05_fence_before();
                asm volatile("bar.sync 1, 128;" ::: "memory");
                if (ep_tid == 0) mbarrier_arrive(cvta_smem(&mbar_acc_empty[acc_slot]));

                int col = r * 128 + ep_row;
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    int pair;
                    if constexpr (GROUPED) {
                        pair = (int)P.unit_pairs[u * 8 + m];
                    } else {
                        int8_t sl = rt_u_slots[u * 8 + m];
                        pair = (sl >= 0) ? (m * 16 + (int)sl) : -1;
                    }
                    if (pair >= 0) {
                        P.Out_expanded[(size_t)pair * K_HID + col] = __float2bfloat16(acc[m]);
                    }
                }
                ++tile_idx;
            }
        }
    }

    __syncthreads();
    if (warp == 13) {
        tcgen05_fence_after();
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(tmem) : "memory");
    }
}

static inline CUresult make_fp4_tmap(
    CUtensorMap* out_map, void* w_ptr, int rows_total, int chunks, int row_bytes,
    int box_rows, int box_chunks, bool promote_256b
) {
    cuuint64_t dims[3]    = {128ULL, (cuuint64_t)rows_total, (cuuint64_t)chunks};
    cuuint64_t strides[2] = {(cuuint64_t)row_bytes, 64ULL};
    cuuint32_t box[3]     = {128u, (cuuint32_t)box_rows, (cuuint32_t)box_chunks};
    cuuint32_t elem_st[3] = {1u, 1u, 1u};
    return cuTensorMapEncodeTiled(
        out_map, CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B, 3, w_ptr, dims, strides, box, elem_st,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B,
        promote_256b ? CU_TENSOR_MAP_L2_PROMOTION_L2_256B : CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

} // namespace q3mx_moe

extern "C" {

int q3mx_create_fp4_tmaps(
    void* map_w13_128b, void* map_w2_c2_128b, void* map_w2_c1_128b,
    void* w13_fp4, void* w2_fp4, int n0_experts
) {
    if (n0_experts <= 0) return 0;
    CUresult r1 = q3mx_moe::make_fp4_tmap((CUtensorMap*)map_w13_128b,   w13_fp4, n0_experts * 768,  28, 1792, 128, 2, true);
    if (r1 != CUDA_SUCCESS) return (int)r1;
    CUresult r2 = q3mx_moe::make_fp4_tmap((CUtensorMap*)map_w2_c2_128b, w2_fp4,  n0_experts * 3584, 3,  192,  128, 2, false);
    if (r2 != CUDA_SUCCESS) return (int)r2;
    CUresult r3 = q3mx_moe::make_fp4_tmap((CUtensorMap*)map_w2_c1_128b, w2_fp4,  n0_experts * 3584, 3,  192,  256, 1, false);
    return (int)r3;
}

static bool g_q3mx_cfg_s = false;
static bool g_q3mx_cfg_g = false;
static bool g_q3mx_cfg_pfc1_plain = false;
static bool g_q3mx_cfg_pfc1_h32 = false;
static bool g_q3mx_cfg_pfc2 = false;

int q3mx_prefill_init_kernels();

// Pre-configure dynamic shared memory attributes for BOTH inline (<false>) and grouped (<true>)
// persistent MoE kernels AND prefill FC1/FC2 kernels BEFORE CUDA Graph capture begins!
int q3mx_init_kernels() {
    if (!g_q3mx_cfg_s) {
        constexpr size_t smem_s = 212992;
        cudaError_t err = cudaFuncSetAttribute(
            q3mx_moe::q3mx_persistent_moe_v12_kernel<false>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_s);
        if (err != cudaSuccess) return (int)err;
        g_q3mx_cfg_s = true;
    }
    if (!g_q3mx_cfg_g) {
        constexpr size_t smem_g = 193536;
        cudaError_t err = cudaFuncSetAttribute(
            q3mx_moe::q3mx_persistent_moe_v12_kernel<true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_g);
        if (err != cudaSuccess) return (int)err;
        g_q3mx_cfg_g = true;
    }
    return q3mx_prefill_init_kernels();
}

int q3mx_moe_run(
    const void* map_w13_128b,
    const void* map_w2_c2_128b,
    const void* map_w2_c1_128b,
    const void* params_ptr,
    int grid, void* stream_ptr
) {
    const auto& P = *reinterpret_cast<const q3mx_moe::MoeTierParams*>(params_ptr);
    cudaStream_t st = (cudaStream_t)stream_ptr;
    const CUtensorMap& m13   = *reinterpret_cast<const CUtensorMap*>(map_w13_128b);
    const CUtensorMap& m2_c2 = *reinterpret_cast<const CUtensorMap*>(map_w2_c2_128b);
    const CUtensorMap& m2_c1 = *reinterpret_cast<const CUtensorMap*>(map_w2_c1_128b);

    bool use_grouped = (P.T > 8) || (P.q3_use_h32 != 0) || (P.q2_use_h32 != 0);

    if (!use_grouped) {
        constexpr size_t smem_bytes = 212992; // ~208 KiB <= 227 KiB (5C+3M + Resident X + dyn FC2!)
        if (!g_q3mx_cfg_s) {
            cudaError_t err = cudaFuncSetAttribute(
                q3mx_moe::q3mx_persistent_moe_v12_kernel<false>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
            if (err != cudaSuccess) return (int)err;
            g_q3mx_cfg_s = true;
        }
        q3mx_moe::q3mx_persistent_moe_v12_kernel<false><<<grid, 480, smem_bytes, st>>>(m13, m2_c2, m2_c1, P);
    } else {
        q3mx_moe::moe_prep_grouped_kernel<<<1 + P.T, 256, 0, st>>>(P);
        constexpr size_t smem_bytes = 193536; // ~189 KiB <= 227 KiB
        if (!g_q3mx_cfg_g) {
            cudaError_t err = cudaFuncSetAttribute(
                q3mx_moe::q3mx_persistent_moe_v12_kernel<true>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
            if (err != cudaSuccess) return (int)err;
            g_q3mx_cfg_g = true;
        }
        q3mx_moe::q3mx_persistent_moe_v12_kernel<true><<<grid, 480, smem_bytes, st>>>(m13, m2_c2, m2_c1, P);
    }
    return (int)cudaGetLastError();
}

} // extern "C"

namespace q3mx_moe {

__device__ __forceinline__ uint32_t pack_bf16x2_latent(float lo, float hi) {
    uint32_t w;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(w) : "f"(lo), "f"(hi));
    // Strip negative BF16 zero (0x8000) so no word equals WaveMoeTail's 0x80000000 sentinel.
    if ((w & 0xFFFFu) == 0x8000u) w &= 0xFFFF0000u;
    if ((w >> 16) == 0x8000u)     w &= 0x0000FFFFu;
    return w;
}

__global__ void q3mx_publish_latent_kernel(
    const __nv_bfloat16* __restrict__ expanded,
    const __nv_bfloat16* __restrict__ weights,
    uint64_t latent_mc,
    int parity,
    int rank,
    int tp,
    int capacity,
    int T,
    int use_multimem
) {
    const int tok = blockIdx.y;
    const int vec_idx = blockIdx.x * blockDim.x + threadIdx.x; // 0..447 (448 * 8 = 3584 cols)
    if (tok >= T || vec_idx >= 448) return;

    const int col8 = vec_idx * 8;
    const __nv_bfloat16* w_row = weights + (size_t)tok * 16;
    const __nv_bfloat16* exp_base = expanded + (size_t)tok * 16 * K_HID + col8;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float w = __bfloat162float(w_row[j]);
        const uint4 raw = *reinterpret_cast<const uint4*>(exp_base + (size_t)j * K_HID);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
        a0 = fmaf(f0.x, w, a0);
        a1 = fmaf(f0.y, w, a1);
        a2 = fmaf(f1.x, w, a2);
        a3 = fmaf(f1.y, w, a3);
        a4 = fmaf(f2.x, w, a4);
        a5 = fmaf(f2.y, w, a5);
        a6 = fmaf(f3.x, w, a6);
        a7 = fmaf(f3.y, w, a7);
    }

    const uint32_t p0 = pack_bf16x2_latent(a0, a1);
    const uint32_t p1 = pack_bf16x2_latent(a2, a3);
    const uint32_t p2 = pack_bf16x2_latent(a4, a5);
    const uint32_t p3 = pack_bf16x2_latent(a6, a7);

    const uint64_t row = (uint64_t)(parity * tp + rank) * (uint64_t)capacity + (uint64_t)tok;
    const uint64_t dst_addr = latent_mc + (row * (uint64_t)K_HID + (uint64_t)col8) * 2ULL;

    if (use_multimem) {
        asm volatile(
            "multimem.st.relaxed.sys.global.v4.f32 [%0], {%1, %2, %3, %4};"
            :: "l"(dst_addr),
               "f"(__uint_as_float(p0)),
               "f"(__uint_as_float(p1)),
               "f"(__uint_as_float(p2)),
               "f"(__uint_as_float(p3))
            : "memory"
        );
    } else {
        *reinterpret_cast<uint4*>(dst_addr) = make_uint4(p0, p1, p2, p3);
    }
}

} // namespace q3mx_moe

extern "C" int q3mx_publish_latent(
    const void* expanded_bf16,
    const void* weights_bf16,
    uint64_t latent_mc,
    int parity,
    int rank,
    int tp,
    int capacity,
    int T,
    int use_multimem,
    void* stream_ptr
) {
    if (T <= 0) return 0;
    cudaStream_t st = (cudaStream_t)stream_ptr;
    dim3 grid(4, (unsigned)T);
    q3mx_moe::q3mx_publish_latent_kernel<<<grid, 128, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(expanded_bf16),
        reinterpret_cast<const __nv_bfloat16*>(weights_bf16),
        latent_mc,
        parity,
        rank,
        tp,
        capacity,
        T,
        use_multimem
    );
    return (int)cudaGetLastError();
}

// ============================================================================
// High-Throughput B300 (sm_103a) Weight-Stationary Prefill Engine (T > 64)
//   - Dynamic G in {1, 2, 3} x N_MMA=64 super-units (up to 192 tokens/unit!)
//   - ZERO weight materialization to HBM (streams compressed Q3_MX/Q2_MX/MXFP4
//     directly into SMEM; PRMT-LUT unpack 100% hidden behind tcgen05.mma!)
//   - Fused FC1 + SiTU(4, 25) + MXFP8 Quant (plain + native H32 for M2!)
//   - Fused FC2 + Resident H_smem + FP32 L2 atomic reduction (or expanded out)
//   - Shared per-device scratch <= 230 MiB (0.22 GiB) across all 92 layers!
// ============================================================================

namespace q3mx_moe {

constexpr int PF_N_MMA       = 64;
constexpr int PF_G_MAX       = 3;      // up to 192 tokens per super-unit
constexpr int PF_MAX_SU_TOKS = PF_N_MMA * PF_G_MAX; // 192
constexpr int PF_COMP_STAGES = 3;
constexpr int PF_MMA_STAGES  = 3;
constexpr int PF_X_STAGES    = 3;
constexpr int PF_FC1_ACC     = 2;      // double-buffered 192-col accumulators in 512-col TMEM!

__device__ __forceinline__ void load_tmem_16(uint32_t addr, float* dst) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n"
        "tcgen05.wait::ld.sync.aligned;\n"
        : "=f"(dst[0]),  "=f"(dst[1]),  "=f"(dst[2]),  "=f"(dst[3]),
          "=f"(dst[4]),  "=f"(dst[5]),  "=f"(dst[6]),  "=f"(dst[7]),
          "=f"(dst[8]),  "=f"(dst[9]),  "=f"(dst[10]), "=f"(dst[11]),
          "=f"(dst[12]), "=f"(dst[13]), "=f"(dst[14]), "=f"(dst[15])
        : "r"(addr) : "memory");
}

__device__ __forceinline__ void load_tma3_cache(
    uint32_t smem_dst, const void* tmap, uint32_t mbar_addr, int row, int chunk
) {
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {0, %3, %4}], [%2];\n"
        :: "r"(smem_dst), "l"(tmap), "r"(mbar_addr), "r"(row), "r"(chunk) : "memory");
}

__device__ __forceinline__ void copy_bulk_cache(
    uint32_t smem_dst, const void* gmem_src, uint32_t size, uint32_t mbar_addr
) {
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
        "[%0], [%1], %2, [%3];\n"
        :: "r"(smem_dst), "l"(gmem_src), "r"(size), "r"(mbar_addr) : "memory");
}

__device__ __forceinline__ void copy_hsf_3chunks(uint32_t tmem_hsf_g, uint64_t hsf_desc_g) {
    asm volatile(
        "{\n"
        ".reg .pred e;\n"
        ".reg .b32 col1, col2;\n"
        ".reg .b64 d1, d2;\n"
        "elect.sync _|e, 0xffffffff;\n"
        "add.u32 col1, %0, 4;\n"
        "add.u32 col2, %0, 8;\n"
        "add.s64 d1, %1, 32;\n"
        "add.s64 d2, %1, 64;\n"
        "@e tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;\n"
        "@e tcgen05.cp.cta_group::1.32x128b.warpx4 [col1], d1;\n"
        "@e tcgen05.cp.cta_group::1.32x128b.warpx4 [col2], d2;\n"
        "}\n"
        :: "r"(tmem_hsf_g), "l"(hsf_desc_g) : "memory");
}

// N_MMA = 64, K = 256 (8 MMAs of 128x64x32), B chunk stride = 64 * 8 = 512 (in 16B units)
__device__ __forceinline__ void mma_k256_n64(
    uint32_t tmem_acc,
    uint64_t adesc,
    uint64_t bdesc,
    uint32_t tmem_sfa,
    uint64_t sfadesc,
    uint32_t copy_sfa,
    uint32_t tmem_sfb,
    uint64_t sfbdesc,
    uint32_t copy_sfb,
    uint32_t idesc0,
    uint32_t accum,
    uint32_t bar0,
    uint32_t bar1,
    uint32_t bar2
) {
    asm volatile(
        "{\n"
        ".reg .pred e, p0, pt, psa, psb, pb0, pb1, pb2;\n"
        ".reg .b32 i0, i1, i2, i3, af1, bf1;\n"
        ".reg .b64 as1, bs1, xa0, xa1, xa2, xa3, xa4, xa5, xa6, xa7;\n"
        ".reg .b64 xb0, xb1, xb2, xb3, xb4, xb5, xb6, xb7;\n"
        "elect.sync _|e, 0xffffffff;\n"
        "setp.eq.b32 pt, 0, 0;\n"
        "setp.ne.b32 p0, %10, 0;\n"
        "setp.ne.b32 psa, %5, 0;  and.pred psa, psa, e;\n"
        "setp.ne.b32 psb, %8, 0;  and.pred psb, psb, e;\n"
        "setp.ne.b32 pb0, %11, 0; and.pred pb0, pb0, e;\n"
        "setp.ne.b32 pb1, %12, 0; and.pred pb1, pb1, e;\n"
        "setp.ne.b32 pb2, %13, 0; and.pred pb2, pb2, e;\n"
        "mov.b32 i0, %9;\n"
        "or.b32 i1, i0, 536870928;\n"
        "or.b32 i2, i0, 1073741856;\n"
        "or.b32 i3, i0, 1610612784;\n"
        "add.s64 as1, %4, 32;\n"
        "add.s64 bs1, %7, 32;\n"
        "add.u32 af1, %3, 4;\n"
        "add.u32 bf1, %6, 4;\n"
        "@psa tcgen05.cp.cta_group::1.32x128b.warpx4 [%3], %4;\n"
        "@psa tcgen05.cp.cta_group::1.32x128b.warpx4 [af1], as1;\n"
        "@psb tcgen05.cp.cta_group::1.32x128b.warpx4 [%6], %7;\n"
        "@psb tcgen05.cp.cta_group::1.32x128b.warpx4 [bf1], bs1;\n"
        "add.s64 xa0, %1, 0;    add.s64 xb0, %2, 0;\n"
        "add.s64 xa1, %1, 2;    add.s64 xb1, %2, 2;\n"
        "add.s64 xa2, %1, 4;    add.s64 xb2, %2, 4;\n"
        "add.s64 xa3, %1, 6;    add.s64 xb3, %2, 6;\n"
        "add.s64 xa4, %1, 1024; add.s64 xb4, %2, 512;\n"
        "add.s64 xa5, %1, 1026; add.s64 xb5, %2, 514;\n"
        "add.s64 xa6, %1, 1028; add.s64 xb6, %2, 516;\n"
        "add.s64 xa7, %1, 1030; add.s64 xb7, %2, 518;\n"
        "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], xa0, xb0, i0, [%3], [%6], p0;\n"
        "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], xa1, xb1, i1, [%3], [%6], pt;\n"
        "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], xa2, xb2, i2, [%3], [%6], pt;\n"
        "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], xa3, xb3, i3, [%3], [%6], pt;\n"
        "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], xa4, xb4, i0, [af1], [bf1], pt;\n"
        "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], xa5, xb5, i1, [af1], [bf1], pt;\n"
        "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], xa6, xb6, i2, [af1], [bf1], pt;\n"
        "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], xa7, xb7, i3, [af1], [bf1], pt;\n"
        "@pb0 tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%11];\n"
        "@pb1 tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%12];\n"
        "@pb2 tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%13];\n"
        "}\n"
        :: "r"(tmem_acc), "l"(adesc), "l"(bdesc),
           "r"(tmem_sfa), "l"(sfadesc), "r"(copy_sfa),
           "r"(tmem_sfb), "l"(sfbdesc), "r"(copy_sfb),
           "r"(idesc0), "r"(accum),
           "r"(bar0), "r"(bar1), "r"(bar2)
        : "memory");
}

// N_MMA = 64, K = 128 (4 MMAs of 128x64x32, accum = true) for FC2 stage 2 halves
__device__ __forceinline__ void mma_k128_n64(
    uint32_t tmem_acc,
    uint64_t adesc,
    uint64_t bdesc,
    uint32_t tmem_sfa,
    uint64_t sfadesc,
    uint32_t copy_sfa,
    uint32_t tmem_sfb,
    uint32_t idesc0,
    uint32_t bar0,
    uint32_t bar1,
    uint32_t bar2
) {
    asm volatile(
        "{\n"
        ".reg .pred e, pt, psa, pb0, pb1, pb2;\n"
        ".reg .b32 i0, i1, i2, i3;\n"
        ".reg .b64 xa0, xa1, xa2, xa3, xb0, xb1, xb2, xb3;\n"
        "elect.sync _|e, 0xffffffff;\n"
        "setp.eq.b32 pt, 0, 0;\n"
        "setp.ne.b32 psa, %5, 0;  and.pred psa, psa, e;\n"
        "setp.ne.b32 pb0, %8, 0;  and.pred pb0, pb0, e;\n"
        "setp.ne.b32 pb1, %9, 0;  and.pred pb1, pb1, e;\n"
        "setp.ne.b32 pb2, %10, 0; and.pred pb2, pb2, e;\n"
        "mov.b32 i0, %7;\n"
        "or.b32 i1, i0, 536870928;\n"
        "or.b32 i2, i0, 1073741856;\n"
        "or.b32 i3, i0, 1610612784;\n"
        "@psa tcgen05.cp.cta_group::1.32x128b.warpx4 [%3], %4;\n"
        "add.s64 xa0, %1, 0; add.s64 xb0, %2, 0;\n"
        "add.s64 xa1, %1, 2; add.s64 xb1, %2, 2;\n"
        "add.s64 xa2, %1, 4; add.s64 xb2, %2, 4;\n"
        "add.s64 xa3, %1, 6; add.s64 xb3, %2, 6;\n"
        "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], xa0, xb0, i0, [%3], [%6], pt;\n"
        "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], xa1, xb1, i1, [%3], [%6], pt;\n"
        "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], xa2, xb2, i2, [%3], [%6], pt;\n"
        "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], xa3, xb3, i3, [%3], [%6], pt;\n"
        "@pb0 tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%8];\n"
        "@pb1 tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%9];\n"
        "@pb2 tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%10];\n"
        "}\n"
        :: "r"(tmem_acc), "l"(adesc), "l"(bdesc),
           "r"(tmem_sfa), "l"(sfadesc), "r"(copy_sfa),
           "r"(tmem_sfb), "r"(idesc0),
           "r"(bar0), "r"(bar1), "r"(bar2)
        : "memory");
}

struct MoePrefillParams {
    const uint8_t* expert_tier;
    const int32_t* expert_slot;

    const uint8_t* s13_fp4;
    const uint8_t* s2_fp4;
    int fp4_use_4b_scales;

    const uint8_t* w13_q3;
    const uint8_t* w2_q3;
    uint32_t r13_q3_0, r13_q3_1;
    uint32_t r2_q3_0,  r2_q3_1;
    uint32_t s13_q3_lut[4];
    uint32_t s2_q3_lut[4];
    int q3_use_h32;

    const uint8_t* w13_q2;
    const uint8_t* w2_q2;
    uint32_t r13_q2_0;
    uint32_t r2_q2_0;
    uint32_t s13_q2_lut[4];
    uint32_t s2_q2_lut[4];
    int q2_use_h32;

    uint32_t s13_fp4_lut[4];
    uint32_t s2_fp4_lut[4];

    const __nv_bfloat16* X_bf16;
    const int32_t* topk_ids;
    const float* topk_weights;
    __nv_bfloat16* Out_bf16;
    int T;
    int expanded_mode;
    int max_su;
    int max_t64;

    uint8_t* X_fp8;
    uint8_t* XSF;
    uint8_t* X_fp8_h32;
    uint8_t* XSF_h32;
    uint8_t* X_su;          // [max_t64, 14, 16384] pre-swizzled TMA tiles (aliased with Out_exp!)
    uint8_t* SFB_su;        // [max_t64, 14, 1024]  pre-swizzled TMEM scales (aliased with Out_exp!)
    __nv_bfloat16* Out_exp; // [max_t*16, 3584]     expanded FC2 output (aliased with X_su+SFB_su!)
    uint8_t* H_fp8;
    uint8_t* HSF;
    int32_t* expert_counts;
    int32_t* expert_offsets;
    int32_t* expert_write_pos;
    int32_t* sorted_tok;
    int32_t* sorted_pair;
    int32_t* su_count;
    int32_t* su_expert;
    int32_t* su_start;
    int32_t* su_len;
    int32_t* su_t64_base;
    uint8_t* su_reused;
    int32_t* t64_start;
    uint8_t* t64_len;
    uint8_t* t64_h32;
    int32_t* job_ctrs;      // [0]=fc1_next, [1]=fc2_next, [2]=fc2_ppj, [3]=total_t64
};

// Kernel 1: Quantize X_bf16 [T, 3584] -> MXFP8 (+ optional H32) AND zero expert_counts
__global__ void prefill_quant_x_and_zero_kernel(const __grid_constant__ MoePrefillParams P) {
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    if (tok == 0) {
        for (int e = tid; e < E_MAX; e += blockDim.x) P.expert_counts[e] = 0;
    }
    if (tok >= P.T) return;

    const __nv_bfloat16* x_row = P.X_bf16 + (size_t)tok * K_HID;
    uint8_t* dst_x  = P.X_fp8 + (size_t)tok * K_HID;
    uint8_t* dst_sf = P.XSF   + (size_t)tok * 112;
    const bool do_h32 = (P.q3_use_h32 || P.q2_use_h32);

    if (!do_h32) {
        const int lane4 = tid & 3;
        const int blk0  = tid >> 2;
        for (int blk = blk0; blk < 112; blk += 64) {
            uint4 raw = *reinterpret_cast<const uint4*>(x_row + blk * 32 + lane4 * 8);
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
            float2 a = __bfloat1622float2(p[0]), b = __bfloat1622float2(p[1]);
            float2 c = __bfloat1622float2(p[2]), d = __bfloat1622float2(p[3]);
            float amax = fmaxf(fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y))),
                               fmaxf(fmaxf(fabsf(c.x), fabsf(c.y)), fmaxf(fabsf(d.x), fabsf(d.y))));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
            int sc = mx_exponent(amax);
            float rsc = mx_rescale(sc);
            uint32_t w0 = pack_fp8x4(a.x * rsc, a.y * rsc, b.x * rsc, b.y * rsc);
            uint32_t w1 = pack_fp8x4(c.x * rsc, c.y * rsc, d.x * rsc, d.y * rsc);
            *reinterpret_cast<uint2*>(dst_x + blk * 32 + lane4 * 8) = make_uint2(w0, w1);
            if (lane4 == 0) dst_sf[blk] = (uint8_t)sc;
        }
    } else {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        uint8_t* dst_xh  = P.X_fp8_h32 + (size_t)tok * K_HID;
        uint8_t* dst_sfh = P.XSF_h32   + (size_t)tok * 112;
        for (int blk = warp; blk < 112; blk += 8) {
            float v = __bfloat162float(x_row[blk * 32 + lane]);
            float a = fabsf(v);
            #pragma unroll
            for (int s = 16; s >= 1; s >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, s));
            int sc = mx_exponent(a);
            dst_x[blk * 32 + lane] = cvt_e4m3_single(v * mx_rescale(sc));
            if (lane == 0) dst_sf[blk] = (uint8_t)sc;

            float vh = warp_h32(v, lane);
            float ah = fabsf(vh);
            #pragma unroll
            for (int s = 16; s >= 1; s >>= 1) ah = fmaxf(ah, __shfl_xor_sync(0xffffffff, ah, s));
            int sch = mx_exponent(ah);
            dst_xh[blk * 32 + lane] = cvt_e4m3_single(vh * mx_rescale(sch));
            if (lane == 0) dst_sfh[blk] = (uint8_t)sch;
        }
    }
}

// Kernel 2a: Multi-CTA shared-memory histogram over M = T * 16 routed pairs
__global__ void prefill_hist_kernel(const __grid_constant__ MoePrefillParams P) {
    __shared__ int32_t lc[E_MAX];
    const int tid = threadIdx.x;
    for (int e = tid; e < E_MAX; e += blockDim.x) lc[e] = 0;
    __syncthreads();

    const int n_pairs = P.T * 16;
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + tid; i < n_pairs; i += stride) {
        int e = P.topk_ids[i];
        if (e >= 0 && e < E_MAX) atomicAdd(&lc[e], 1);
    }
    __syncthreads();

    for (int e = tid; e < E_MAX; e += blockDim.x) {
        int c = lc[e];
        if (c > 0) atomicAdd(&P.expert_counts[e], c);
    }
}

__device__ __forceinline__ int warp_excl_scan_sum(int v, int lane, int& total_out) {
    int x = v;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int n = __shfl_up_sync(0xffffffff, x, off);
        if (lane >= off) x += n;
    }
    total_out = __shfl_sync(0xffffffff, x, 31);
    return x - v;
}

// Kernel 2b: Parallel warp-scan prefix sum + LPT super-unit & 64-token TMA tile planner (~8 us!)
__global__ void prefill_prefix_and_plan_kernel(const __grid_constant__ MoePrefillParams P) {
    __shared__ int32_t s_cnt[E_MAX];
    __shared__ int32_t s_off[E_MAX + 1];
    __shared__ int32_t s_su_pos[E_MAX];
    __shared__ int32_t s_t64_pos[E_MAX];
    __shared__ uint8_t s_h32[E_MAX];
    __shared__ int32_t s_su_base[3];
    __shared__ int32_t s_t64_base[3];
    const int tid = threadIdx.x;

    for (int e = tid; e < E_MAX; e += blockDim.x) {
        s_cnt[e] = P.expert_counts[e];
        uint8_t tier = P.expert_tier[e];
        s_h32[e] = ((tier == 1 && P.q3_use_h32) || (tier == 2 && P.q2_use_h32)) ? 1u : 0u;
    }
    __syncthreads();

    if (tid < 32) {
        const int lane = tid;
        int off_sum = 0;
        int su_sum0 = 0, su_sum1 = 0, su_sum2 = 0;
        int t64_sum0 = 0, t64_sum1 = 0, t64_sum2 = 0;

        for (int chunk = 0; chunk < (E_MAX / 32); ++chunk) {
            int e = chunk * 32 + lane;
            int c = s_cnt[e];
            int sn = (c > 0) ? ((c + PF_MAX_SU_TOKS - 1) / PF_MAX_SU_TOKS) : 0;
            int tn = (c > 0) ? ((c + PF_N_MMA - 1) >> 6) : 0;

            int tot = 0;
            int w_off = warp_excl_scan_sum(c, lane, tot);
            s_off[e] = off_sum + w_off;
            off_sum += tot;

            bool b0 = (c > 128);
            bool b1 = (c > 64 && c <= 128);
            bool b2 = (c > 0  && c <= 64);

            int t_s0, t_s1, t_s2, t_t0, t_t1, t_t2;
            int p_s0 = warp_excl_scan_sum(b0 ? sn : 0, lane, t_s0);
            int p_s1 = warp_excl_scan_sum(b1 ? sn : 0, lane, t_s1);
            int p_s2 = warp_excl_scan_sum(b2 ? sn : 0, lane, t_s2);
            int p_t0 = warp_excl_scan_sum(b0 ? tn : 0, lane, t_t0);
            int p_t1 = warp_excl_scan_sum(b1 ? tn : 0, lane, t_t1);
            int p_t2 = warp_excl_scan_sum(b2 ? tn : 0, lane, t_t2);

            if (b0) { s_su_pos[e] = su_sum0 + p_s0; s_t64_pos[e] = t64_sum0 + p_t0; }
            else if (b1) { s_su_pos[e] = su_sum1 + p_s1; s_t64_pos[e] = t64_sum1 + p_t1; }
            else if (b2) { s_su_pos[e] = su_sum2 + p_s2; s_t64_pos[e] = t64_sum2 + p_t2; }

            su_sum0 += t_s0; su_sum1 += t_s1; su_sum2 += t_s2;
            t64_sum0 += t_t0; t64_sum1 += t_t1; t64_sum2 += t_t2;
        }
        if (lane == 0) {
            s_off[E_MAX] = off_sum;
            s_su_base[0] = 0;
            s_su_base[1] = su_sum0;
            s_su_base[2] = su_sum0 + su_sum1;
            s_t64_base[0] = 0;
            s_t64_base[1] = t64_sum0;
            s_t64_base[2] = t64_sum0 + t64_sum1;
            int S = su_sum0 + su_sum1 + su_sum2;
            int T64 = t64_sum0 + t64_sum1 + t64_sum2;
            if (S > P.max_su) S = P.max_su;
            if (T64 > P.max_t64) T64 = P.max_t64;
            *P.su_count   = S;
            P.job_ctrs[0] = 0;
            P.job_ctrs[1] = 0;
            P.job_ctrs[2] = (S >= 400) ? 7 : 2;
            P.job_ctrs[3] = T64;
        }
    }
    __syncthreads();

    for (int e = tid; e < E_MAX; e += blockDim.x) {
        int base = s_off[e];
        P.expert_offsets[e]   = base;
        P.expert_write_pos[e] = base;
        int c = s_cnt[e];
        if (c <= 0) continue;
        int b = (c > 128) ? 0 : ((c > 64) ? 1 : 2);
        int su_i  = s_su_base[b]  + s_su_pos[e];
        int t64_i = s_t64_base[b] + s_t64_pos[e];
        uint8_t reused = (c > PF_MAX_SU_TOKS) ? 1u : 0u;
        uint8_t h32 = s_h32[e];
        for (int pos = 0; pos < c; pos += PF_MAX_SU_TOKS) {
            int len = c - pos;
            if (len > PF_MAX_SU_TOKS) len = PF_MAX_SU_TOKS;
            int G = (len + PF_N_MMA - 1) >> 6;
            if (su_i < P.max_su) {
                P.su_expert[su_i]   = e;
                P.su_start[su_i]    = base + pos;
                P.su_len[su_i]      = len;
                P.su_t64_base[su_i] = t64_i;
                P.su_reused[su_i]   = reused;
                ++su_i;
            }
            for (int g = 0; g < G; ++g) {
                if (t64_i < P.max_t64) {
                    int g_len = len - g * PF_N_MMA;
                    if (g_len > PF_N_MMA) g_len = PF_N_MMA;
                    P.t64_start[t64_i] = base + pos + g * PF_N_MMA;
                    P.t64_len[t64_i]   = (uint8_t)g_len;
                    P.t64_h32[t64_i]   = h32;
                    ++t64_i;
                }
            }
        }
    }
    if (tid == 0) P.expert_offsets[E_MAX] = s_off[E_MAX];
}

// Kernel 2c: Multi-CTA scatter into expert-contiguous sorted_tok / sorted_pair
__global__ void prefill_scatter_kernel(const __grid_constant__ MoePrefillParams P) {
    const int n_pairs = P.T * 16;
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_pairs; i += stride) {
        int e = P.topk_ids[i];
        if (e >= 0 && e < E_MAX) {
            int pos = atomicAdd(&P.expert_write_pos[e], 1);
            P.sorted_tok[pos]  = i >> 4;
            P.sorted_pair[pos] = i;
        }
    }
}

// Kernel 2d: Pre-pack 128B-swizzled X_su [total_t64, 14, 16384] & TMEM SFB_su [total_t64, 14, 1024] ONCE!
//   Eliminates 6x redundant random X/XSF gathers inside FC1; FC1 loads X_su+SFB_su via 1-insn hardware TMA!
__global__ void prefill_pack_x_tiles_kernel(const __grid_constant__ MoePrefillParams P) {
    __shared__ int32_t s_tok[64];
    const int total_t64 = P.job_ctrs[3];
    const int tid = threadIdx.x; // 256 threads
    const int c16 = tid & 15;    // 0..15 -> 256 B per token
    const int r_grp = tid >> 4;  // 0..15 -> 16 tokens in parallel

    for (int t64 = blockIdx.x; t64 < total_t64; t64 += gridDim.x) {
        const int base = P.t64_start[t64];
        const int len  = (int)P.t64_len[t64];
        const bool h32 = (P.t64_h32[t64] != 0);
        const uint8_t* xp  = h32 ? P.X_fp8_h32 : P.X_fp8;
        const uint8_t* xsf = h32 ? P.XSF_h32   : P.XSF;

        if (tid < 64) {
            s_tok[tid] = (tid < len) ? P.sorted_tok[base + tid] : -1;
        }
        __syncthreads();

        const size_t t64_x_base  = (size_t)t64 * W13_KSTAGES * 16384u;
        const size_t t64_sf_base = (size_t)t64 * W13_KSTAGES * 1024u;

        for (int ks = 0; ks < W13_KSTAGES; ++ks) {
            uint8_t* x_dst   = P.X_su   + t64_x_base  + (size_t)ks * 16384u;
            uint8_t* sfb_dst = P.SFB_su + t64_sf_base + (size_t)ks * 1024u;

            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                int m  = it * 16 + r_grp;
                int tk = s_tok[m];
                uint4 v = (tk >= 0)
                    ? *reinterpret_cast<const uint4*>(xp + (size_t)tk * K_HID + ks * 256 + c16 * 16)
                    : make_uint4(0u, 0u, 0u, 0u);
                uint32_t off = (uint32_t)(c16 >> 3) * 8192u + (uint32_t)m * 128u + (uint32_t)(((c16 & 7) ^ (m & 7)) << 4);
                *reinterpret_cast<uint4*>(x_dst + off) = v;
            }
            // Write row groups 0..1 (m=0..63) and zero row groups 2..3 (unused by N_MMA=64) in 1 coalesced pass
            if (tid < 64) {
                int tk = s_tok[tid];
                uint2 sf8 = (tk >= 0)
                    ? *reinterpret_cast<const uint2*>(xsf + (size_t)tk * 112 + ks * 8)
                    : make_uint2(0u, 0u);
                uint32_t sf_off = (uint32_t)(tid & 31) * 16u + (uint32_t)(tid >> 5) * 4u;
                *reinterpret_cast<uint32_t*>(sfb_dst + sf_off)        = sf8.x;
                *reinterpret_cast<uint32_t*>(sfb_dst + 512u + sf_off) = sf8.y;
            } else if (tid < 128) {
                int m = tid - 64; // row_group 2..3
                uint32_t sf_off = (uint32_t)(m & 31) * 16u + (uint32_t)(2 + (m >> 5)) * 4u;
                *reinterpret_cast<uint32_t*>(sfb_dst + sf_off)        = 0u;
                *reinterpret_cast<uint32_t*>(sfb_dst + 512u + sf_off) = 0u;
            }
        }
        __syncthreads();
    }
}

// Kernel 3: Persistent Weight-Stationary FC1 (480 threads = 15 warps, 100% Hardware TMA for BOTH W and X_su!)
template <bool ANY_H32>
__global__ __launch_bounds__(480, 1) void q3mx_prefill_fc1_kernel(
    const __grid_constant__ CUtensorMap w13_fp4_tmap,
    const __grid_constant__ MoePrefillParams P
) {
    extern __shared__ __align__(1024) uint8_t smem[];

    constexpr uint32_t OFF_MMA_W = 0;                                         // 3 * 32768 = 98,304
    constexpr uint32_t OFF_X     = OFF_MMA_W + PF_MMA_STAGES * 32768;         // 98,304  (+49,152)
    constexpr uint32_t OFF_COMP  = OFF_X     + PF_X_STAGES   * 16384;         // 147,456 (+38,400)
    constexpr uint32_t OFF_SFA   = OFF_COMP  + PF_COMP_STAGES * 12800;        // 185,856 (+3,072)
    constexpr uint32_t OFF_SFB   = OFF_SFA   + PF_MMA_STAGES * 1024;          // 188,928 (+3,072)
    constexpr uint32_t OFF_MISC  = OFF_SFB   + PF_X_STAGES   * 1024;          // 192,000 (256B aligned)

    uint64_t* mbar_cfull     = reinterpret_cast<uint64_t*>(smem + OFF_MISC);
    uint64_t* mbar_cempty    = mbar_cfull     + PF_COMP_STAGES;
    uint64_t* mbar_mfp4      = mbar_cempty    + PF_COMP_STAGES;
    uint64_t* mbar_mqmx      = mbar_mfp4      + PF_MMA_STAGES;
    uint64_t* mbar_mempty    = mbar_mqmx      + PF_MMA_STAGES;
    uint64_t* mbar_xfull     = mbar_mempty    + PF_MMA_STAGES;
    uint64_t* mbar_xempty    = mbar_xfull     + PF_X_STAGES;
    uint64_t* mbar_acc_full  = mbar_xempty    + PF_X_STAGES;
    uint64_t* mbar_acc_empty = mbar_acc_full  + PF_FC1_ACC;

    uint32_t* tmem_base_s  = reinterpret_cast<uint32_t*>(smem + OFF_MISC + 256);
    float*    ep_max_s     = reinterpret_cast<float*>(smem + OFF_MISC + 272);    // 64 floats = 256 B
    uint8_t*  ep_hstage_s  = smem + OFF_MISC + 528;                              // 2 * 1024  = 2048 B (double-buffered!)
    uint8_t*  ep_sfstage_s = smem + OFF_MISC + 2576;                             // 2 * 32    = 64 B   (double-buffered!)
    int32_t*  job_id_s     = reinterpret_cast<int32_t*>(smem + OFF_MISC + 2640); // 16 ints   = 64 B
    int32_t*  job_gen_s    = reinterpret_cast<int32_t*>(smem + OFF_MISC + 2704); // 16 ints   = 64 B (ends +2768 <= 4608)

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t sm_base = cvta_smem(smem);

    if (tid == 0) {
        #pragma unroll
        for (int i = 0; i < PF_COMP_STAGES; ++i) {
            mbarrier_init(cvta_smem(&mbar_cfull[i]), 1);
            mbarrier_init(cvta_smem(&mbar_cempty[i]), 8);
        }
        #pragma unroll
        for (int i = 0; i < PF_MMA_STAGES; ++i) {
            mbarrier_init(cvta_smem(&mbar_mfp4[i]), 1);
            mbarrier_init(cvta_smem(&mbar_mqmx[i]), 8);
            mbarrier_init(cvta_smem(&mbar_mempty[i]), 1);
        }
        #pragma unroll
        for (int i = 0; i < PF_X_STAGES; ++i) {
            mbarrier_init(cvta_smem(&mbar_xfull[i]), 1); // Hardware TMA arrival!
            mbarrier_init(cvta_smem(&mbar_xempty[i]), 1);
        }
        #pragma unroll
        for (int i = 0; i < PF_FC1_ACC; ++i) {
            mbarrier_init(cvta_smem(&mbar_acc_full[i]), 1);
            mbarrier_init(cvta_smem(&mbar_acc_empty[i]), 1);
        }
        mbarrier_init_fence();
    }
    if (warp == 13) {
        uint32_t taddr = cvta_smem(tmem_base_s);
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;"
                     :: "r"(taddr) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    }
    if (tid < 16) job_gen_s[tid] = -1;
    __syncthreads();

    const int S = *P.su_count;
    const int total_jobs = S * W13_TILES;
    const uint32_t tmem = tmem_base_s[0];
    if (total_jobs <= 0) {
        if (warp == 13) {
            tcgen05_fence_after();
            asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(tmem) : "memory");
        }
        return;
    }

    const bool fp4_4b = (P.fp4_use_4b_scales != 0);

    // WARP 12: TMA Weight Producer + Dynamic Job Dispatcher
    if (warp == 12) {
        if (lane == 0) {
            int mslot = 0, mphase = 0, mstep = 0;
            int cslot = 0, cphase = 0, cstep = 0;
            bool prev_was_qmx = false;
            int last_cs = 0, last_cp = 0;

            for (int step = 0; ; ++step) {
                int j = atomicAdd(&P.job_ctrs[0], 1);
                int jslot = step & 15;
                if (j >= total_jobs) {
                    job_id_s[jslot] = -1;
                    st_release_cta_smem(&job_gen_s[jslot], step);
                    break;
                }
                job_id_s[jslot] = j;
                st_release_cta_smem(&job_gen_s[jslot], step);

                int su = j / W13_TILES;
                int r  = j % W13_TILES;
                int e  = P.su_expert[su];
                uint8_t tier  = P.expert_tier[e];
                int slot      = P.expert_slot[e];
                bool l2_cache = (P.su_reused[su] != 0);
                bool is_qmx   = (tier != 0) || fp4_4b;

                for (int ks = 0; ks < W13_KSTAGES; ++ks) {
                    if (!is_qmx) {
                        if (prev_was_qmx) {
                            mbarrier_wait(cvta_smem(&mbar_cempty[last_cs]), last_cp);
                            prev_was_qmx = false;
                        }
                        if (mstep >= PF_MMA_STAGES) mbarrier_wait(cvta_smem(&mbar_mempty[mslot]), mphase ^ 1);
                        uint32_t bar   = cvta_smem(&mbar_mfp4[mslot]);
                        uint32_t w_dst = sm_base + OFF_MMA_W + mslot * 32768;
                        uint32_t s_dst = sm_base + OFF_SFA   + mslot * 1024;
                        mbarrier_arrive_expect_tx(bar, 16384u + 1024u);
                        size_t sf_off = ((size_t)slot * W13_TILES + r) * (14 * 1024) + (size_t)ks * 1024;
                        if (l2_cache) {
                            load_tma3_cache(w_dst, &w13_fp4_tmap, bar, slot * W13_ROWS + r * 128, ks * 2);
                            copy_bulk_cache(s_dst, P.s13_fp4 + sf_off, 1024u, bar);
                        } else {
                            load_tma3_evict(w_dst, &w13_fp4_tmap, bar, slot * W13_ROWS + r * 128, ks * 2);
                            copy_bulk_evict(s_dst, P.s13_fp4 + sf_off, 1024u, bar);
                        }
                    } else {
                        if (cstep >= PF_COMP_STAGES) mbarrier_wait(cvta_smem(&mbar_cempty[cslot]), cphase ^ 1);
                        uint32_t bar = cvta_smem(&mbar_cfull[cslot]);
                        uint32_t dst = sm_base + OFF_COMP + cslot * 12800;

                        if (tier == 0) {
                            if (prev_was_qmx) {
                                mbarrier_wait(cvta_smem(&mbar_cempty[last_cs]), last_cp);
                                prev_was_qmx = false;
                            }
                            if (mstep >= PF_MMA_STAGES) mbarrier_wait(cvta_smem(&mbar_mempty[mslot]), mphase ^ 1);
                            uint32_t w_dst = sm_base + OFF_MMA_W + mslot * 32768;
                            mbarrier_arrive_expect_tx(bar, 16384u + 512u);
                            size_t sf_off = ((size_t)slot * W13_TILES + r) * (28 * 256) + (size_t)ks * 512;
                            if (l2_cache) {
                                load_tma3_cache(w_dst, &w13_fp4_tmap, bar, slot * W13_ROWS + r * 128, ks * 2);
                                copy_bulk_cache(dst, P.s13_fp4 + sf_off, 512u, bar);
                            } else {
                                load_tma3_evict(w_dst, &w13_fp4_tmap, bar, slot * W13_ROWS + r * 128, ks * 2);
                                copy_bulk_evict(dst, P.s13_fp4 + sf_off, 512u, bar);
                            }
                        } else {
                            uint32_t stg_bytes = (tier == 1) ? Q3_STG_BYTES : Q2_STG_BYTES;
                            mbarrier_arrive_expect_tx(bar, stg_bytes);
                            const uint8_t* base_p = (tier == 1) ? P.w13_q3 : P.w13_q2;
                            size_t stg_idx = ((size_t)slot * W13_TILES + r) * W13_KSTAGES + (size_t)ks;
                            if (l2_cache) {
                                copy_bulk_cache(dst, base_p + stg_idx * stg_bytes, stg_bytes, bar);
                            } else {
                                copy_bulk_evict(dst, base_p + stg_idx * stg_bytes, stg_bytes, bar);
                            }
                            prev_was_qmx = true;
                            last_cs = cslot; last_cp = cphase;
                        }
                        ++cstep;
                        if (++cslot == PF_COMP_STAGES) { cslot = 0; cphase ^= 1; }
                    }
                    ++mstep;
                    if (++mslot == PF_MMA_STAGES) { mslot = 0; mphase ^= 1; }
                }
            }
        }
    }
    // WARPS 4..11 (256 threads): Zero-bar.sync Decoupled PRMT-LUT Unpack
    else if (warp >= 4 && warp < 12) {
        const int u_tid = tid - 128;
        int mslot = 0, mphase = 0, mstep = 0;
        int cslot = 0, cphase = 0;

        for (int step = 0; ; ++step) {
            int jslot = step & 15;
            while (ld_acquire_cta_smem(&job_gen_s[jslot]) != step) {}
            int j = job_id_s[jslot];
            if (j < 0) break;

            int su = j / W13_TILES;
            uint8_t tier = P.expert_tier[P.su_expert[su]];
            bool is_qmx  = (tier != 0) || fp4_4b;

            for (int ks = 0; ks < W13_KSTAGES; ++ks) {
                if (!is_qmx) {
                    ++mstep;
                    if (++mslot == PF_MMA_STAGES) { mslot = 0; mphase ^= 1; }
                    continue;
                }
                mbarrier_wait(cvta_smem(&mbar_cfull[cslot]), cphase);
                if (tier != 0 && mstep >= PF_MMA_STAGES) {
                    mbarrier_wait(cvta_smem(&mbar_mempty[mslot]), mphase ^ 1);
                }

                const uint8_t* comp_base = smem + OFF_COMP + cslot * 12800;
                uint32_t* dst_sf = reinterpret_cast<uint32_t*>(smem + OFF_SFA + mslot * 1024);

                if (tier == 0) {
                    const uint16_t* sf_src = reinterpret_cast<const uint16_t*>(comp_base);
                    dst_sf[u_tid] = decode_scales4(
                        sf_src[u_tid], P.s13_fp4_lut[0], P.s13_fp4_lut[1], P.s13_fp4_lut[2], P.s13_fp4_lut[3]);
                } else {
                    uint8_t* dst_w = smem + OFF_MMA_W + mslot * 32768;
                    unpack_256th_vec4_decoupled(
                        tier, comp_base, dst_w, dst_sf, u_tid,
                        P.r13_q3_0, P.r13_q3_1, P.s13_q3_lut,
                        P.r13_q2_0, P.s13_q2_lut);
                }

                fence_proxy_async_cta();
                __syncwarp();
                if (lane == 0) {
                    mbarrier_arrive(cvta_smem(&mbar_cempty[cslot]));
                    mbarrier_arrive(cvta_smem(&mbar_mqmx[mslot]));
                }
                if (++cslot == PF_COMP_STAGES) { cslot = 0; cphase ^= 1; }
                ++mstep;
                if (++mslot == PF_MMA_STAGES) { mslot = 0; mphase ^= 1; }
            }
        }
    }
    // WARP 14 (lane 0): Hardware TMA X_su + SFB_su Producer (L2-shared across all 6 r_tiles!)
    else if (warp == 14) {
        if (lane == 0) {
            int xslot = 0, xphase = 0, xstep = 0;
            for (int step = 0; ; ++step) {
                int jslot = step & 15;
                while (ld_acquire_cta_smem(&job_gen_s[jslot]) != step) {}
                int j = job_id_s[jslot];
                if (j < 0) break;

                int su       = j / W13_TILES;
                int m_len    = P.su_len[su];
                int t64_base = P.su_t64_base[su];
                int G        = (m_len + PF_N_MMA - 1) >> 6;

                for (int ks = 0; ks < W13_KSTAGES; ++ks) {
                    for (int g = 0; g < G; ++g) {
                        if (xstep >= PF_X_STAGES) {
                            mbarrier_wait(cvta_smem(&mbar_xempty[xslot]), xphase ^ 1);
                        }
                        size_t x_idx = (size_t)(t64_base + g) * W13_KSTAGES + (size_t)ks;
                        uint32_t bar = cvta_smem(&mbar_xfull[xslot]);
                        mbarrier_arrive_expect_tx(bar, 16384u + 1024u);
                        copy_bulk_cache(sm_base + OFF_X   + xslot * 16384, P.X_su   + x_idx * 16384u, 16384u, bar);
                        copy_bulk_cache(sm_base + OFF_SFB + xslot * 1024,  P.SFB_su + x_idx * 1024u,  1024u,  bar);
                        ++xstep;
                        if (++xslot == PF_X_STAGES) { xslot = 0; xphase ^= 1; }
                    }
                }
            }
        }
    }
    // WARP 13: tcgen05.mma Consumer
    else if (warp == 13) {
        const uint64_t a0_desc   = make_smem_desc(sm_base + OFF_MMA_W, true);
        const uint64_t sfa0_desc = make_smem_desc(sm_base + OFF_SFA,   false);
        const uint64_t x0_desc   = make_smem_desc(sm_base + OFF_X,     true);
        const uint64_t sfb0_desc = make_smem_desc(sm_base + OFF_SFB,   false);

        int mslot = 0, mphase = 0;
        int xslot = 0, xphase = 0;
        uint32_t fp4_ph_mask = 0u;
        uint32_t qmx_ph_mask = 0u;

        auto wait_weight = [&](int sl, uint8_t tier) {
            if (tier == 0 && !fp4_4b) {
                uint32_t ph = (fp4_ph_mask >> sl) & 1u;
                mbarrier_wait(cvta_smem(&mbar_mfp4[sl]), ph);
                fp4_ph_mask ^= (1u << sl);
            } else {
                uint32_t ph = (qmx_ph_mask >> sl) & 1u;
                mbarrier_wait(cvta_smem(&mbar_mqmx[sl]), ph);
                qmx_ph_mask ^= (1u << sl);
            }
        };

        for (int step = 0; ; ++step) {
            int jslot = step & 15;
            while (ld_acquire_cta_smem(&job_gen_s[jslot]) != step) {}
            int j = job_id_s[jslot];
            if (j < 0) break;

            int su = j / W13_TILES;
            int m_len = P.su_len[su];
            int G = (m_len + PF_N_MMA - 1) >> 6;
            uint8_t tier = P.expert_tier[P.su_expert[su]];
            uint32_t idesc0 = (tier == 0) ? 0x08900280u : 0x08900000u;

            int acc_slot  = step & 1;
            int acc_phase = (step >> 1) & 1;
            if (step >= PF_FC1_ACC) mbarrier_wait(cvta_smem(&mbar_acc_empty[acc_slot]), acc_phase ^ 1);
            uint32_t acc_base = tmem + (uint32_t)(acc_slot * 192);

            for (int ks = 0; ks < W13_KSTAGES; ++ks) {
                wait_weight(mslot, tier);
                uint64_t ad  = a0_desc   + (uint64_t)(mslot * 2048);
                uint64_t sfa = sfa0_desc + (uint64_t)(mslot * 64);
                uint32_t sfa_col = tmem + 384u + (uint32_t)(mslot * 8);

                for (int g = 0; g < G; ++g) {
                    mbarrier_wait(cvta_smem(&mbar_xfull[xslot]), xphase);
                    tcgen05_fence_after();
                    uint64_t bd  = x0_desc   + (uint64_t)(xslot * 1024);
                    uint64_t sfb = sfb0_desc + (uint64_t)(xslot * 64);
                    uint32_t sfb_col = tmem + 408u + (uint32_t)(xslot * 8);

                    uint32_t w_bar = (g == G - 1) ? cvta_smem(&mbar_mempty[mslot]) : 0u;
                    uint32_t a_bar = (ks == W13_KSTAGES - 1 && g == G - 1) ? cvta_smem(&mbar_acc_full[acc_slot]) : 0u;

                    mma_k256_n64(
                        acc_base + (uint32_t)(g * 64),
                        ad, bd,
                        sfa_col, sfa, (g == 0) ? 1u : 0u,
                        sfb_col, sfb, 1u,
                        idesc0, (ks > 0) ? 1u : 0u,
                        cvta_smem(&mbar_xempty[xslot]), w_bar, a_bar);

                    if (++xslot == PF_X_STAGES) { xslot = 0; xphase ^= 1; }
                }
                if (++mslot == PF_MMA_STAGES) { mslot = 0; mphase ^= 1; }
            }
        }
    }
    // WARPS 0..3 (128 threads): Dual-Token Sub-Warp Fused SiTU(4, 25) + Pack4 MXFP8 Quant Epilogue
    else {
        const int ep_tid   = tid;
        const int ew       = warp;
        const bool up_lane = ((lane & 8) == 0);
        const int tok_off  = (lane >> 3) & 1; // 0 for up_lane (even tok), 1 for gate_lane (odd tok)
        const int c_local  = ew * 16 + ((lane >> 4) << 3) + (lane & 7);

        for (int step = 0; ; ++step) {
            int jslot = step & 15;
            int j = 0;
            if (lane == 0) {
                while (ld_acquire_cta_smem(&job_gen_s[jslot]) != step) {}
                j = job_id_s[jslot];
            }
            j = __shfl_sync(0xffffffff, j, 0);
            if (j < 0) break;

            int su      = j / W13_TILES;
            int r       = j % W13_TILES;
            int m_start = P.su_start[su];
            int m_len   = P.su_len[su];
            int m_end   = m_start + m_len;
            int G       = (m_len + PF_N_MMA - 1) >> 6;
            uint8_t tier = P.expert_tier[P.su_expert[su]];
            const bool need_h32 = (tier == 1 && P.q3_use_h32) || (tier == 2 && P.q2_use_h32);

            int acc_slot  = step & 1;
            int acc_phase = (step >> 1) & 1;
            mbarrier_wait(cvta_smem(&mbar_acc_full[acc_slot]), acc_phase);
            tcgen05_fence_after();
            const uint32_t row_tmem = tmem + (uint32_t)(acc_slot * 192) + ((uint32_t)(32 * ew) << 16);

            int stage_toggle = 0;
            for (int g = 0; g < G; ++g) {
                int base_row = m_start + g * 64;
                int rem = m_end - base_row;
                if (rem > 64) rem = 64;
                int n_cblk = (rem + 15) >> 4;

                for (int cblk = 0; cblk < n_cblk; ++cblk) {
                    float acc[16];
                    load_tmem_16(row_tmem + (uint32_t)(g * 64 + cblk * 16), acc);
                    int c_base = base_row + cblk * 16;
                    int valid_m = m_end - c_base;
                    if (valid_m > 16) valid_m = 16;

                    if (!ANY_H32 || !need_h32) {
                        uint8_t* hs_cur = ep_hstage_s  + (stage_toggle & 1) * 1024;
                        uint8_t* sf_cur = ep_sfstage_s + (stage_toggle & 1) * 32;
                        float h8[8];
                        // Dual-token sub-warp SiTU: up_lanes compute token 2k, gate_lanes compute token 2k+1!
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            float send_v = up_lane ? acc[2 * k + 1] : acc[2 * k];
                            float peer_v = __shfl_xor_sync(0xffffffff, send_v, 8);
                            float gv = up_lane ? peer_v : acc[2 * k + 1];
                            float uv = up_lane ? acc[2 * k] : peer_v;
                            float hv = situ_f32(gv, uv);
                            h8[k] = hv;
                            float a = fabsf(hv);
                            a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, 1));
                            a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, 2));
                            a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, 4));
                            a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, 16));
                            if ((lane & 23) == 0) ep_max_s[ew * 16 + 2 * k + tok_off] = a;
                        }
                        asm volatile("bar.sync 1, 128;" ::: "memory");

                        // Dual-token pack_fp8x4 + zero-bank-conflict uint32 SMEM stores!
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            int m = 2 * k + tok_off;
                            float m32 = fmaxf(ep_max_s[ew * 16 + m], ep_max_s[(ew ^ 1) * 16 + m]);
                            int sc = mx_exponent(m32);
                            float rsc = mx_rescale(sc);
                            float q0 = h8[k] * rsc;
                            float q1 = __shfl_xor_sync(0xffffffff, q0, 1);
                            float q2 = __shfl_xor_sync(0xffffffff, q0, 2);
                            float q3 = __shfl_xor_sync(0xffffffff, q1, 2);
                            if ((lane & 3) == 0) {
                                *reinterpret_cast<uint32_t*>(hs_cur + m * 64 + c_local) = pack_fp8x4(q0, q1, q2, q3);
                            }
                            if ((lane & 23) == 0 && (ew & 1) == 0) {
                                sf_cur[m * 2 + (ew >> 1)] = (uint8_t)sc;
                            }
                        }
                        asm volatile("bar.sync 1, 128;" ::: "memory");

                        if (ep_tid < 64) {
                            int m  = ep_tid >> 2;
                            int c4 = ep_tid & 3;
                            if (m < valid_m) {
                                *reinterpret_cast<uint4*>(P.H_fp8 + (size_t)(c_base + m) * 384 + r * 64 + c4 * 16) =
                                    *reinterpret_cast<const uint4*>(hs_cur + m * 64 + c4 * 16);
                            }
                        } else if (ep_tid < 80) {
                            int m = ep_tid - 64;
                            if (m < valid_m) {
                                *reinterpret_cast<uint16_t*>(P.HSF + (size_t)(c_base + m) * 12 + r * 2) =
                                    reinterpret_cast<const uint16_t*>(sf_cur)[m];
                            }
                        }
                        ++stage_toggle;
                    } else if constexpr (ANY_H32) {
                        float h[16];
                        #pragma unroll
                        for (int m = 0; m < 16; ++m) {
                            float gv = __shfl_xor_sync(0xffffffff, acc[m], 8);
                            h[m] = up_lane ? situ_f32(gv, acc[m]) : 0.0f;
                        }
                        float* fbuf = reinterpret_cast<float*>(ep_hstage_s);
                        #pragma unroll
                        for (int m = 0; m < 16; ++m) {
                            if (m < valid_m) {
                                if (up_lane) fbuf[c_local] = h[m];
                                asm volatile("bar.sync 1, 128;" ::: "memory");
                                if (ew < 2) {
                                    float vh = warp_h32(fbuf[ew * 32 + lane], lane);
                                    float ah = fabsf(vh);
                                    #pragma unroll
                                    for (int sh = 16; sh >= 1; sh >>= 1) ah = fmaxf(ah, __shfl_xor_sync(0xffffffff, ah, sh));
                                    int sc = mx_exponent(ah);
                                    P.H_fp8[(size_t)(c_base + m) * 384 + r * 64 + ew * 32 + lane] =
                                        cvt_e4m3_single(vh * mx_rescale(sc));
                                    if (lane == 0) {
                                        P.HSF[(size_t)(c_base + m) * 12 + r * 2 + ew] = (uint8_t)sc;
                                    }
                                }
                                asm volatile("bar.sync 1, 128;" ::: "memory");
                            }
                        }
                    }
                }
            }

            tcgen05_fence_before();
            asm volatile("bar.sync 1, 128;" ::: "memory");
            if (ep_tid == 0) mbarrier_arrive(cvta_smem(&mbar_acc_empty[acc_slot]));
        }
    }

    __syncthreads();
    if (warp == 13) {
        tcgen05_fence_after();
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(tmem) : "memory");
    }
}

// Kernel 4: Persistent Weight-Stationary FC2 with Resident H_res (up to 192 tokens!)
__global__ __launch_bounds__(512, 1) void q3mx_prefill_fc2_kernel(
    const __grid_constant__ CUtensorMap w2_fp4_tmap_c2,
    const __grid_constant__ CUtensorMap w2_fp4_tmap_c1,
    const __grid_constant__ MoePrefillParams P
) {
    extern __shared__ __align__(1024) uint8_t smem[];

    constexpr uint32_t OFF_MMA_W = 0;                                         // 3 * 32768 = 98,304
    constexpr uint32_t OFF_H     = OFF_MMA_W + PF_MMA_STAGES  * 32768;        // 98,304  (+73,728)
    constexpr uint32_t OFF_COMP  = OFF_H     + PF_G_MAX       * 24576;        // 172,032 (+38,400)
    constexpr uint32_t OFF_SFA   = OFF_COMP  + PF_COMP_STAGES * 12800;        // 210,432 (+3,072)
    constexpr uint32_t OFF_HSF   = OFF_SFA   + PF_MMA_STAGES  * 1024;         // 213,504 (+4,608)
    constexpr uint32_t OFF_MISC  = OFF_HSF   + PF_G_MAX       * 1536;         // 218,112 (256B aligned)

    uint64_t* mbar_cfull      = reinterpret_cast<uint64_t*>(smem + OFF_MISC);
    uint64_t* mbar_cempty     = mbar_cfull      + PF_COMP_STAGES;
    uint64_t* mbar_mfp4       = mbar_cempty     + PF_COMP_STAGES;
    uint64_t* mbar_mqmx       = mbar_mfp4       + PF_MMA_STAGES;
    uint64_t* mbar_mempty     = mbar_mqmx       + PF_MMA_STAGES;
    uint64_t* mbar_h_full     = mbar_mempty     + PF_MMA_STAGES;
    uint64_t* mbar_h_empty    = mbar_h_full     + 1;
    uint64_t* mbar_acc0_full  = mbar_h_empty    + 1;
    uint64_t* mbar_acc0_empty = mbar_acc0_full  + 1;
    uint64_t* mbar_acc1_full  = mbar_acc0_empty + 1;
    uint64_t* mbar_acc1_empty = mbar_acc1_full  + 1;

    uint32_t* tmem_base_s = reinterpret_cast<uint32_t*>(smem + OFF_MISC + 256);
    int32_t*  job_id_s    = reinterpret_cast<int32_t*>(smem + OFF_MISC + 272);  // 16 ints  = 64 B
    int32_t*  job_gen_s   = reinterpret_cast<int32_t*>(smem + OFF_MISC + 336);  // 16 ints  = 64 B
    int32_t*  ep_pair_s   = reinterpret_cast<int32_t*>(smem + OFF_MISC + 400);  // 192 ints = 768 B

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t sm_base = cvta_smem(smem);

    if (tid == 0) {
        #pragma unroll
        for (int i = 0; i < PF_COMP_STAGES; ++i) {
            mbarrier_init(cvta_smem(&mbar_cfull[i]), 1);
            mbarrier_init(cvta_smem(&mbar_cempty[i]), 8);
        }
        #pragma unroll
        for (int i = 0; i < PF_MMA_STAGES; ++i) {
            mbarrier_init(cvta_smem(&mbar_mfp4[i]), 1);
            mbarrier_init(cvta_smem(&mbar_mqmx[i]), 8);
            mbarrier_init(cvta_smem(&mbar_mempty[i]), 1);
        }
        mbarrier_init(cvta_smem(mbar_h_full), 2);
        mbarrier_init(cvta_smem(mbar_h_empty), 1);
        mbarrier_init(cvta_smem(mbar_acc0_full), 1);
        mbarrier_init(cvta_smem(mbar_acc0_empty), 1);
        mbarrier_init(cvta_smem(mbar_acc1_full), 1);
        mbarrier_init(cvta_smem(mbar_acc1_empty), 1);
        mbarrier_init_fence();
    }
    if (warp == 13) {
        uint32_t taddr = cvta_smem(tmem_base_s);
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;"
                     :: "r"(taddr) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    }
    {
        uint32_t* hsf_u32 = reinterpret_cast<uint32_t*>(smem + OFF_HSF);
        for (int i = tid; i < (PF_G_MAX * 1536) / 4; i += 512) hsf_u32[i] = 0u;
        if (tid < 16) job_gen_s[tid] = -1;
    }
    __syncthreads();

    const int S   = *P.su_count;
    const int ppj = P.job_ctrs[2];
    const int chunks_per_su = W2_PAIRS / ppj;
    const int total_jobs = S * chunks_per_su;
    const uint32_t tmem = tmem_base_s[0];
    if (total_jobs <= 0) {
        if (warp == 13) {
            tcgen05_fence_after();
            asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(tmem) : "memory");
        }
        return;
    }

    const bool fp4_4b = (P.fp4_use_4b_scales != 0);

    // WARP 12: TMA Weight Producer + Dynamic FC2 Job Dispatcher
    if (warp == 12) {
        if (lane == 0) {
            int mslot = 0, mphase = 0, mstep = 0;
            int cslot = 0, cphase = 0, cstep = 0;
            bool prev_was_qmx = false;
            int last_cs = 0, last_cp = 0;

            auto issue_w2_stage = [&](int pair_stage, uint8_t tier, int slot, int p, bool l2_cache) {
                bool is_qmx = (tier != 0) || fp4_4b;
                if (!is_qmx) {
                    if (prev_was_qmx) {
                        mbarrier_wait(cvta_smem(&mbar_cempty[last_cs]), last_cp);
                        prev_was_qmx = false;
                    }
                    if (mstep >= PF_MMA_STAGES) mbarrier_wait(cvta_smem(&mbar_mempty[mslot]), mphase ^ 1);
                    uint32_t bar   = cvta_smem(&mbar_mfp4[mslot]);
                    uint32_t w_dst = sm_base + OFF_MMA_W + mslot * 32768;
                    uint32_t s_dst = sm_base + OFF_SFA   + mslot * 1024;
                    mbarrier_arrive_expect_tx(bar, 16384u + 1024u);
                    if (pair_stage < 2) {
                        int r = p * 2 + pair_stage;
                        size_t sf_off = ((size_t)slot * W2_TILES + r) * (3 * 512);
                        if (l2_cache) {
                            load_tma3_cache(w_dst, &w2_fp4_tmap_c2, bar, slot * K_HID + r * 128, 0);
                            copy_bulk_cache(s_dst, P.s2_fp4 + sf_off, 1024u, bar);
                        } else {
                            load_tma3_evict(w_dst, &w2_fp4_tmap_c2, bar, slot * K_HID + r * 128, 0);
                            copy_bulk_evict(s_dst, P.s2_fp4 + sf_off, 1024u, bar);
                        }
                    } else {
                        int r0 = p * 2;
                        size_t sf0 = ((size_t)slot * W2_TILES + r0)     * (3 * 512) + 1024;
                        size_t sf1 = ((size_t)slot * W2_TILES + r0 + 1) * (3 * 512) + 1024;
                        if (l2_cache) {
                            load_tma3_cache(w_dst, &w2_fp4_tmap_c1, bar, slot * K_HID + r0 * 128, 2);
                            copy_bulk_cache(s_dst,       P.s2_fp4 + sf0, 512u, bar);
                            copy_bulk_cache(s_dst + 512, P.s2_fp4 + sf1, 512u, bar);
                        } else {
                            load_tma3_evict(w_dst, &w2_fp4_tmap_c1, bar, slot * K_HID + r0 * 128, 2);
                            copy_bulk_evict(s_dst,       P.s2_fp4 + sf0, 512u, bar);
                            copy_bulk_evict(s_dst + 512, P.s2_fp4 + sf1, 512u, bar);
                        }
                    }
                } else {
                    if (cstep >= PF_COMP_STAGES) mbarrier_wait(cvta_smem(&mbar_cempty[cslot]), cphase ^ 1);
                    uint32_t bar = cvta_smem(&mbar_cfull[cslot]);
                    uint32_t dst = sm_base + OFF_COMP + cslot * 12800;

                    if (tier == 0) {
                        if (prev_was_qmx) {
                            mbarrier_wait(cvta_smem(&mbar_cempty[last_cs]), last_cp);
                            prev_was_qmx = false;
                        }
                        if (mstep >= PF_MMA_STAGES) mbarrier_wait(cvta_smem(&mbar_mempty[mslot]), mphase ^ 1);
                        uint32_t w_dst = sm_base + OFF_MMA_W + mslot * 32768;
                        mbarrier_arrive_expect_tx(bar, 16384u + 512u);
                        if (pair_stage < 2) {
                            int r = p * 2 + pair_stage;
                            size_t sf_off = ((size_t)slot * W2_TILES + r) * (3 * 256);
                            if (l2_cache) {
                                load_tma3_cache(w_dst, &w2_fp4_tmap_c2, bar, slot * K_HID + r * 128, 0);
                                copy_bulk_cache(dst, P.s2_fp4 + sf_off, 512u, bar);
                            } else {
                                load_tma3_evict(w_dst, &w2_fp4_tmap_c2, bar, slot * K_HID + r * 128, 0);
                                copy_bulk_evict(dst, P.s2_fp4 + sf_off, 512u, bar);
                            }
                        } else {
                            int r0 = p * 2;
                            size_t sf0 = ((size_t)slot * W2_TILES + r0)     * (3 * 256) + 512;
                            size_t sf1 = ((size_t)slot * W2_TILES + r0 + 1) * (3 * 256) + 512;
                            if (l2_cache) {
                                load_tma3_cache(w_dst, &w2_fp4_tmap_c1, bar, slot * K_HID + r0 * 128, 2);
                                copy_bulk_cache(dst,       P.s2_fp4 + sf0, 256u, bar);
                                copy_bulk_cache(dst + 256, P.s2_fp4 + sf1, 256u, bar);
                            } else {
                                load_tma3_evict(w_dst, &w2_fp4_tmap_c1, bar, slot * K_HID + r0 * 128, 2);
                                copy_bulk_evict(dst,       P.s2_fp4 + sf0, 256u, bar);
                                copy_bulk_evict(dst + 256, P.s2_fp4 + sf1, 256u, bar);
                            }
                        }
                    } else {
                        uint32_t stg_bytes = (tier == 1) ? Q3_STG_BYTES : Q2_STG_BYTES;
                        mbarrier_arrive_expect_tx(bar, stg_bytes);
                        const uint8_t* base_p = (tier == 1) ? P.w2_q3 : P.w2_q2;
                        size_t stg_idx = ((size_t)slot * W2_PAIRS + p) * 3 + (size_t)pair_stage;
                        if (l2_cache) {
                            copy_bulk_cache(dst, base_p + stg_idx * stg_bytes, stg_bytes, bar);
                        } else {
                            copy_bulk_evict(dst, base_p + stg_idx * stg_bytes, stg_bytes, bar);
                        }
                        prev_was_qmx = true;
                        last_cs = cslot; last_cp = cphase;
                    }
                    ++cstep;
                    if (++cslot == PF_COMP_STAGES) { cslot = 0; cphase ^= 1; }
                }
                ++mstep;
                if (++mslot == PF_MMA_STAGES) { mslot = 0; mphase ^= 1; }
            };

            for (int step = 0; ; ++step) {
                int j = atomicAdd(&P.job_ctrs[1], 1);
                int jslot = step & 15;
                if (j >= total_jobs) {
                    job_id_s[jslot] = -1;
                    st_release_cta_smem(&job_gen_s[jslot], step);
                    break;
                }
                job_id_s[jslot] = j;
                st_release_cta_smem(&job_gen_s[jslot], step);

                int su   = j / chunks_per_su;
                int p_lo = (j % chunks_per_su) * ppj;
                int e    = P.su_expert[su];
                uint8_t tier  = P.expert_tier[e];
                int slot      = P.expert_slot[e];
                bool l2_cache = (P.su_reused[su] != 0);

                for (int dp = 0; dp < ppj; ++dp) {
                    int p = p_lo + dp;
                    issue_w2_stage(0, tier, slot, p, l2_cache);
                    issue_w2_stage(1, tier, slot, p, l2_cache);
                    issue_w2_stage(2, tier, slot, p, l2_cache);
                }
            }
        }
    }
    // WARPS 4..11 (256 threads): Zero-bar.sync Decoupled PRMT-LUT Unpack
    else if (warp >= 4 && warp < 12) {
        const int u_tid = tid - 128;
        int mslot = 0, mphase = 0, mstep = 0;
        int cslot = 0, cphase = 0;

        for (int step = 0; ; ++step) {
            int jslot = step & 15;
            while (ld_acquire_cta_smem(&job_gen_s[jslot]) != step) {}
            int j = job_id_s[jslot];
            if (j < 0) break;

            int su = j / chunks_per_su;
            uint8_t tier = P.expert_tier[P.su_expert[su]];
            bool is_qmx  = (tier != 0) || fp4_4b;

            const int n_stages = ppj * 3;
            for (int st = 0; st < n_stages; ++st) {
                if (!is_qmx) {
                    ++mstep;
                    if (++mslot == PF_MMA_STAGES) { mslot = 0; mphase ^= 1; }
                    continue;
                }
                mbarrier_wait(cvta_smem(&mbar_cfull[cslot]), cphase);
                if (tier != 0 && mstep >= PF_MMA_STAGES) {
                    mbarrier_wait(cvta_smem(&mbar_mempty[mslot]), mphase ^ 1);
                }

                const uint8_t* comp_base = smem + OFF_COMP + cslot * 12800;
                uint32_t* dst_sf = reinterpret_cast<uint32_t*>(smem + OFF_SFA + mslot * 1024);

                if (tier == 0) {
                    const uint16_t* sf_src = reinterpret_cast<const uint16_t*>(comp_base);
                    dst_sf[u_tid] = decode_scales4(
                        sf_src[u_tid], P.s2_fp4_lut[0], P.s2_fp4_lut[1], P.s2_fp4_lut[2], P.s2_fp4_lut[3]);
                } else {
                    uint8_t* dst_w = smem + OFF_MMA_W + mslot * 32768;
                    unpack_256th_vec4_decoupled(
                        tier, comp_base, dst_w, dst_sf, u_tid,
                        P.r2_q3_0, P.r2_q3_1, P.s2_q3_lut,
                        P.r2_q2_0, P.s2_q2_lut);
                }

                fence_proxy_async_cta();
                __syncwarp();
                if (lane == 0) {
                    mbarrier_arrive(cvta_smem(&mbar_cempty[cslot]));
                    mbarrier_arrive(cvta_smem(&mbar_mqmx[mslot]));
                }
                if (++cslot == PF_COMP_STAGES) { cslot = 0; cphase ^= 1; }
                ++mstep;
                if (++mslot == PF_MMA_STAGES) { mslot = 0; mphase ^= 1; }
            }
        }
    }
    // WARPS 14..15 (64 threads): Resident H_res + HSF_res Loader
    else if (warp >= 14) {
        const int g_tid = tid - 448;
        const int c16   = g_tid & 7;
        const int r_grp = g_tid >> 3;

        for (int step = 0; ; ++step) {
            int jslot = step & 15;
            int j = 0;
            if (lane == 0) {
                while (ld_acquire_cta_smem(&job_gen_s[jslot]) != step) {}
                j = job_id_s[jslot];
            }
            j = __shfl_sync(0xffffffff, j, 0);
            if (j < 0) break;

            if (step >= 1) {
                mbarrier_wait(cvta_smem(mbar_h_empty), (step - 1) & 1);
            }

            int su      = j / chunks_per_su;
            int m_start = P.su_start[su];
            int m_len   = P.su_len[su];
            int m_end   = m_start + m_len;
            int G       = (m_len + PF_N_MMA - 1) >> 6;

            for (int g = 0; g < G; ++g) {
                uint8_t* h_dst   = smem + OFF_H   + g * 24576;
                uint8_t* hsf_dst = smem + OFF_HSF + g * 1536;
                int base_row = m_start + g * 64;

                #pragma unroll
                for (int c = 0; c < 3; ++c) {
                    #pragma unroll 4
                    for (int it = 0; it < 8; ++it) {
                        int m = it * 8 + r_grp;
                        int row_idx = base_row + m;
                        uint4 v = (row_idx < m_end)
                            ? *reinterpret_cast<const uint4*>(P.H_fp8 + (size_t)row_idx * 384 + c * 128 + c16 * 16)
                            : make_uint4(0u, 0u, 0u, 0u);
                        uint32_t off = (uint32_t)c * 8192u + (uint32_t)m * 128u + (uint32_t)((c16 ^ (m & 7)) << 4);
                        *reinterpret_cast<uint4*>(h_dst + off) = v;
                    }
                }
                int row_sf = base_row + g_tid;
                uint32_t s0 = 0u, s1 = 0u, s2 = 0u;
                if (row_sf < m_end) {
                    const uint32_t* sp = reinterpret_cast<const uint32_t*>(P.HSF + (size_t)row_sf * 12);
                    s0 = sp[0]; s1 = sp[1]; s2 = sp[2];
                }
                uint32_t sf_off = (uint32_t)(g_tid & 31) * 16u + (uint32_t)(g_tid >> 5) * 4u;
                *reinterpret_cast<uint32_t*>(hsf_dst + sf_off)         = s0;
                *reinterpret_cast<uint32_t*>(hsf_dst + 512u  + sf_off) = s1;
                *reinterpret_cast<uint32_t*>(hsf_dst + 1024u + sf_off) = s2;
            }

            fence_proxy_async_cta();
            __syncwarp();
            if (lane == 0) mbarrier_arrive(cvta_smem(mbar_h_full));
        }
    }
    // WARP 13: tcgen05.mma Consumer
    else if (warp == 13) {
        const uint64_t a0_desc   = make_smem_desc(sm_base + OFF_MMA_W, true);
        const uint64_t sfa0_desc = make_smem_desc(sm_base + OFF_SFA,   false);
        const uint64_t h0_desc   = make_smem_desc(sm_base + OFF_H,     true);
        const uint64_t hsf0_desc = make_smem_desc(sm_base + OFF_HSF,   false);

        int mslot = 0, mphase = 0;
        int pair_step = 0;
        uint32_t fp4_ph_mask = 0u;
        uint32_t qmx_ph_mask = 0u;

        auto wait_weight = [&](int sl, uint8_t tier) {
            if (tier == 0 && !fp4_4b) {
                uint32_t ph = (fp4_ph_mask >> sl) & 1u;
                mbarrier_wait(cvta_smem(&mbar_mfp4[sl]), ph);
                fp4_ph_mask ^= (1u << sl);
            } else {
                uint32_t ph = (qmx_ph_mask >> sl) & 1u;
                mbarrier_wait(cvta_smem(&mbar_mqmx[sl]), ph);
                qmx_ph_mask ^= (1u << sl);
            }
        };

        for (int step = 0; ; ++step) {
            int jslot = step & 15;
            while (ld_acquire_cta_smem(&job_gen_s[jslot]) != step) {}
            int j = job_id_s[jslot];
            if (j < 0) break;

            int su = j / chunks_per_su;
            int m_len = P.su_len[su];
            int G = (m_len + PF_N_MMA - 1) >> 6;
            uint8_t tier = P.expert_tier[P.su_expert[su]];
            uint32_t idesc0 = (tier == 0) ? 0x08900280u : 0x08900000u;

            mbarrier_wait(cvta_smem(mbar_h_full), step & 1);
            tcgen05_fence_after();
            for (int g = 0; g < G; ++g) {
                copy_hsf_3chunks(tmem + 408u + (uint32_t)(g * 12), hsf0_desc + (uint64_t)(g * 96));
            }

            for (int dp = 0; dp < ppj; ++dp) {
                if (pair_step >= 1) mbarrier_wait(cvta_smem(mbar_acc0_empty), (pair_step - 1) & 1);
                {
                    wait_weight(mslot, tier);
                    tcgen05_fence_after();
                    uint64_t ad  = a0_desc   + (uint64_t)(mslot * 2048);
                    uint64_t sfa = sfa0_desc + (uint64_t)(mslot * 64);
                    uint32_t sfa_col = tmem + 384u + (uint32_t)(mslot * 8);
                    for (int g = 0; g < G; ++g) {
                        uint32_t w_bar = (g == G - 1) ? cvta_smem(&mbar_mempty[mslot]) : 0u;
                        mma_k256_n64(
                            tmem + (uint32_t)(g * 64),
                            ad, h0_desc + (uint64_t)(g * 1536),
                            sfa_col, sfa, (g == 0) ? 1u : 0u,
                            tmem + 408u + (uint32_t)(g * 12), 0ULL, 0u,
                            idesc0, 0u,
                            w_bar, 0u, 0u);
                    }
                    if (++mslot == PF_MMA_STAGES) { mslot = 0; mphase ^= 1; }
                }
                if (pair_step >= 1) mbarrier_wait(cvta_smem(mbar_acc1_empty), (pair_step - 1) & 1);
                {
                    wait_weight(mslot, tier);
                    tcgen05_fence_after();
                    uint64_t ad  = a0_desc   + (uint64_t)(mslot * 2048);
                    uint64_t sfa = sfa0_desc + (uint64_t)(mslot * 64);
                    uint32_t sfa_col = tmem + 384u + (uint32_t)(mslot * 8);
                    for (int g = 0; g < G; ++g) {
                        uint32_t w_bar = (g == G - 1) ? cvta_smem(&mbar_mempty[mslot]) : 0u;
                        mma_k256_n64(
                            tmem + 192u + (uint32_t)(g * 64),
                            ad, h0_desc + (uint64_t)(g * 1536),
                            sfa_col, sfa, (g == 0) ? 1u : 0u,
                            tmem + 408u + (uint32_t)(g * 12), 0ULL, 0u,
                            idesc0, 0u,
                            w_bar, 0u, 0u);
                    }
                    if (++mslot == PF_MMA_STAGES) { mslot = 0; mphase ^= 1; }
                }
                {
                    wait_weight(mslot, tier);
                    tcgen05_fence_after();
                    uint64_t ad  = a0_desc   + (uint64_t)(mslot * 2048);
                    uint64_t sfa = sfa0_desc + (uint64_t)(mslot * 64);
                    uint32_t sfa_col = tmem + 384u + (uint32_t)(mslot * 8);
                    for (int g = 0; g < G; ++g) {
                        uint32_t a0_bar = (g == G - 1) ? cvta_smem(mbar_acc0_full) : 0u;
                        mma_k128_n64(
                            tmem + (uint32_t)(g * 64),
                            ad, h0_desc + (uint64_t)(g * 1536 + 1024),
                            sfa_col, sfa, (g == 0) ? 1u : 0u,
                            tmem + 408u + (uint32_t)(g * 12 + 8),
                            idesc0,
                            a0_bar, 0u, 0u);
                    }
                    for (int g = 0; g < G; ++g) {
                        uint32_t w_bar  = (g == G - 1) ? cvta_smem(&mbar_mempty[mslot]) : 0u;
                        uint32_t a1_bar = (g == G - 1) ? cvta_smem(mbar_acc1_full) : 0u;
                        uint32_t h_bar  = (g == G - 1 && dp == ppj - 1) ? cvta_smem(mbar_h_empty) : 0u;
                        mma_k128_n64(
                            tmem + 192u + (uint32_t)(g * 64),
                            ad + 1024ULL, h0_desc + (uint64_t)(g * 1536 + 1024),
                            sfa_col + 4u, sfa + 32ULL, (g == 0) ? 1u : 0u,
                            tmem + 408u + (uint32_t)(g * 12 + 8),
                            idesc0,
                            w_bar, a1_bar, h_bar);
                    }
                    if (++mslot == PF_MMA_STAGES) { mslot = 0; mphase ^= 1; }
                }
                ++pair_step;
            }
        }
    }
    // WARPS 0..3 (128 threads): Flat Coalesced BF16 Store into Out_exp (or Out_bf16 when expanded_mode)
    else {
        const int ep_tid = tid;
        const int ew     = warp;
        const int ep_row = 32 * ew + lane;
        const uint32_t row_off = ((uint32_t)(32 * ew) << 16);
        __nv_bfloat16* dst_base = P.expanded_mode ? P.Out_bf16 : P.Out_exp;
        int pair_step = 0;

        for (int step = 0; ; ++step) {
            int jslot = step & 15;
            int j = 0;
            if (lane == 0) {
                while (ld_acquire_cta_smem(&job_gen_s[jslot]) != step) {}
                j = job_id_s[jslot];
            }
            j = __shfl_sync(0xffffffff, j, 0);
            if (j < 0) break;

            int su      = j / chunks_per_su;
            int p_lo    = (j % chunks_per_su) * ppj;
            int m_start = P.su_start[su];
            int m_len   = P.su_len[su];
            int G       = (m_len + PF_N_MMA - 1) >> 6;

            if (ep_tid < m_len) {
                ep_pair_s[ep_tid] = P.sorted_pair[m_start + ep_tid];
            }
            if (ep_tid + 128 < m_len) {
                ep_pair_s[ep_tid + 128] = P.sorted_pair[m_start + ep_tid + 128];
            }
            asm volatile("bar.sync 1, 128;" ::: "memory");

            for (int dp = 0; dp < ppj; ++dp) {
                int p = p_lo + dp;
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    uint64_t* fbar = (half == 0) ? mbar_acc0_full  : mbar_acc1_full;
                    uint64_t* ebar = (half == 0) ? mbar_acc0_empty : mbar_acc1_empty;
                    mbarrier_wait(cvta_smem(fbar), pair_step & 1);
                    tcgen05_fence_after();

                    uint32_t tbase = tmem + (uint32_t)(half * 192) + row_off;
                    int col = (p * 2 + half) * 128 + ep_row;

                    for (int g = 0; g < G; ++g) {
                        int base_l = g * 64;
                        int rem = m_len - base_l;
                        if (rem > 64) rem = 64;
                        int n_cblk = (rem + 15) >> 4;
                        for (int cblk = 0; cblk < n_cblk; ++cblk) {
                            float acc[16];
                            load_tmem_16(tbase + (uint32_t)(base_l + cblk * 16), acc);
                            int l0 = base_l + cblk * 16;
                            int vm = m_len - l0;
                            if (vm > 16) vm = 16;
                            #pragma unroll
                            for (int m = 0; m < 16; ++m) {
                                if (m < vm) {
                                    int pair = ep_pair_s[l0 + m];
                                    dst_base[(size_t)pair * K_HID + col] = __float2bfloat16(acc[m]);
                                }
                            }
                        }
                    }

                    tcgen05_fence_before();
                    asm volatile("bar.sync 1, 128;" ::: "memory");
                    if (ep_tid == 0) mbarrier_arrive(cvta_smem(ebar));
                }
                ++pair_step;
            }
        }
    }

    __syncthreads();
    if (warp == 13) {
        tcgen05_fence_after();
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(tmem) : "memory");
    }
}

// Kernel 5: Vectorized Top-16 Weighted FP32 Reduction (Out_exp [T, 16, 3584] -> Out_bf16 [T, 3584])
__global__ void prefill_weighted_reduce_kernel(
    const __nv_bfloat16* __restrict__ out_exp,
    const float* __restrict__ weights,
    __nv_bfloat16* __restrict__ out_bf16,
    int T
) {
    const int tok = blockIdx.y;
    const int vec_idx = blockIdx.x * blockDim.x + threadIdx.x; // 0..447 (448 * 8 = 3584 cols)
    if (tok >= T || vec_idx >= 448) return;

    const int col8 = vec_idx * 8;
    const float* w_row = weights + (size_t)tok * 16;
    const __nv_bfloat16* exp_base = out_exp + (size_t)tok * 16 * K_HID + col8;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float w = w_row[j];
        const uint4 raw = *reinterpret_cast<const uint4*>(exp_base + (size_t)j * K_HID);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
        a0 = fmaf(f0.x, w, a0);
        a1 = fmaf(f0.y, w, a1);
        a2 = fmaf(f1.x, w, a2);
        a3 = fmaf(f1.y, w, a3);
        a4 = fmaf(f2.x, w, a4);
        a5 = fmaf(f2.y, w, a5);
        a6 = fmaf(f3.x, w, a6);
        a7 = fmaf(f3.y, w, a7);
    }

    uint32_t p0, p1, p2, p3;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(p0) : "f"(a0), "f"(a1));
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(p1) : "f"(a2), "f"(a3));
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(p2) : "f"(a4), "f"(a5));
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(p3) : "f"(a6), "f"(a7));
    *reinterpret_cast<uint4*>(out_bf16 + (size_t)tok * K_HID + col8) = make_uint4(p0, p1, p2, p3);
}

} // namespace q3mx_moe

extern "C" {

int q3mx_prefill_init_kernels() {
    if (!g_q3mx_cfg_pfc1_plain) {
        constexpr size_t smem_fc1 = 196608; // 192 KiB <= 227 KiB
        cudaError_t err = cudaFuncSetAttribute(
            q3mx_moe::q3mx_prefill_fc1_kernel<false>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_fc1);
        if (err != cudaSuccess) return (int)err;
        g_q3mx_cfg_pfc1_plain = true;
    }
    if (!g_q3mx_cfg_pfc1_h32) {
        constexpr size_t smem_fc1 = 196608; // 192 KiB <= 227 KiB
        cudaError_t err = cudaFuncSetAttribute(
            q3mx_moe::q3mx_prefill_fc1_kernel<true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_fc1);
        if (err != cudaSuccess) return (int)err;
        g_q3mx_cfg_pfc1_h32 = true;
    }
    if (!g_q3mx_cfg_pfc2) {
        constexpr size_t smem_fc2 = 223232; // 218 KiB <= 227 KiB
        cudaError_t err = cudaFuncSetAttribute(
            q3mx_moe::q3mx_prefill_fc2_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_fc2);
        if (err != cudaSuccess) return (int)err;
        g_q3mx_cfg_pfc2 = true;
    }
    return 0;
}

int q3mx_moe_prefill_run(
    const void* map_w13_128b,
    const void* map_w2_c2_128b,
    const void* map_w2_c1_128b,
    const void* params_ptr,
    int grid,
    void* stream_ptr
) {
    const auto& P = *reinterpret_cast<const q3mx_moe::MoePrefillParams*>(params_ptr);
    if (P.T <= 0) return 0;

    int init_rc = q3mx_prefill_init_kernels();
    if (init_rc != 0) return init_rc;

    cudaStream_t st = (cudaStream_t)stream_ptr;
    const CUtensorMap& m13   = *reinterpret_cast<const CUtensorMap*>(map_w13_128b);
    const CUtensorMap& m2_c2 = *reinterpret_cast<const CUtensorMap*>(map_w2_c2_128b);
    const CUtensorMap& m2_c1 = *reinterpret_cast<const CUtensorMap*>(map_w2_c1_128b);

    // 1. Quantize X -> MXFP8 (+ optional H32) & zero expert_counts
    q3mx_moe::prefill_quant_x_and_zero_kernel<<<P.T, 256, 0, st>>>(P);

    // 2. Fast GPU routing: histogram -> parallel warp-scan LPT planner -> scatter -> TMA X_su pre-pack
    int hist_grid = (P.T * 16 + 2047) / 2048;
    if (hist_grid < 1) hist_grid = 1;
    if (hist_grid > 128) hist_grid = 128;
    q3mx_moe::prefill_hist_kernel<<<hist_grid, 256, 0, st>>>(P);
    q3mx_moe::prefill_prefix_and_plan_kernel<<<1, 256, 0, st>>>(P);
    q3mx_moe::prefill_scatter_kernel<<<hist_grid, 256, 0, st>>>(P);
    int pack_grid = grid * 4;
    if (pack_grid < 64) pack_grid = 64;
    q3mx_moe::prefill_pack_x_tiles_kernel<<<pack_grid, 256, 0, st>>>(P);

    // 3. Persistent Weight-Stationary FC1 (480 threads, 100% hardware TMA for BOTH W and X_su!)
    constexpr size_t smem_fc1 = 196608;
    if (P.q3_use_h32 || P.q2_use_h32) {
        q3mx_moe::q3mx_prefill_fc1_kernel<true><<<grid, 480, smem_fc1, st>>>(m13, P);
    } else {
        q3mx_moe::q3mx_prefill_fc1_kernel<false><<<grid, 480, smem_fc1, st>>>(m13, P);
    }

    // 4. Persistent Weight-Stationary FC2 (512 threads, resident H_res, flat BF16 output!)
    constexpr size_t smem_fc2 = 223232;
    q3mx_moe::q3mx_prefill_fc2_kernel<<<grid, 512, smem_fc2, st>>>(m2_c2, m2_c1, P);

    // 5. Vectorized top-16 weighted FP32 reduction (when not returning expanded output)
    if (!P.expanded_mode) {
        dim3 red_grid(4, (unsigned)P.T);
        q3mx_moe::prefill_weighted_reduce_kernel<<<red_grid, 128, 0, st>>>(
            P.Out_exp, P.topk_weights, P.Out_bf16, P.T);
    }

    return (int)cudaGetLastError();
}

} // extern "C"
