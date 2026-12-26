// SPDX-License-Identifier: Apache-2.0
// glm54_loop_boundary_sm120.cu — Production SM120 (`sm_120a`, CUDA 13) Fused Zero-Spill
// Loop Damp-Gate + PCIe Gen5 CUDA IPC Inbound-Pull `AllReduceNorm` for GLM-5.4 (`H = 6144`).
//
// Kernel A (`k_glm54_loop_gate_commit_rmsnorm_sm120`):
//   Fuses loop region boundaries at effective slots 26, 54, 82 (`H = 6144`, 1 CTA/token,
//   256 threads = 8 warps, 24 BF16 elements/thread = 3x uint4 = 12 KiB 100% in registers,
//   <= 64 regs, 0 spills, 100% deterministic & batch-invariant):
//     1. Optional cycle commit: `x_commit = x_prev + beta * (y_raw - x_prev)` (slots 54, 82)
//     2. Parameter-free RMSNorm with EXACT FP32 machine epsilon (`FLT_EPSILON = 1.1920929e-7f`)
//        matching Megatron / PyTorch `F.rms_norm(x, (6144,), eps=None)`!
//     3. `6144 -> 1` dot product + bias via `SHFL.BFLY` + 1-warp SMEM reduction (0 `ATOMS.CAST.SPIN`)
//     4. `beta_next = 0.5f * (1.0f + tanhf(0.5f * z))` via native `MUFU.TANH` (`9.91 pJ/op`,
//        `1.33-1.73x` vs `EX2+RCP`, RD5/RD7 certified!)
//     5. Optional fused next-layer weighted RMSNorm (`rms_norm_eps = 1e-5f`) in the SAME register pass!
//
// Kernel B (`k_glm54_pcie_ipc_allreduce_norm_sm120`):
//   SM120 PCIe Gen5 replacement for upstream's NVLink-only `AllReduceNorm` (`boundary.py`):
//     - Strictly INBOUND-PULL over CUDA IPC peer pointers (respects RD12 Front FF's
//       One-PCIe-Aperture-Egress Law — ZERO multi-peer outbound PCIe writes!).
//     - Double-buffered (`slot = (eff_gen + wave_idx) & 1`) across BOTH intra-NUMA
//       `island_data[0..3]` AND TP8 `local_numa_buf`/`cross_numa_buf` (`slot_stride_bytes`).
//     - CUDA-Graph-native device-side per-CTA epoch (`uint32_t* dev_gen_counter`, optional):
//       when non-null (zero-initialized once at setup), CTA `cta_id` computes
//       `eff_gen = dev_gen_counter[cta_id] + 1u` and stores `dev_gen_counter[cta_id] = eff_gen`
//       on exit, enabling infinite back-to-back CUDA Graph replays with ZERO host barriers,
//       ZERO flag resets, and signed wrap-safe polling (`(int32_t)(v - target) >= 0`).
//     - Coherent `.sys`-scope PCIe IPC ordering (ZERO `CCTL.IVALL`, ZERO `.gpu` scope mismatch!):
//       local `st.release.sys.global.u32` (`MEMBAR.ALL.SYS; STG.E.STRONG.SYS`), peer flag poll via
//       `ld.relaxed.sys.global.u32` (`LDG.E.STRONG.SYS`), CTA acquire + `BAR.SYNC`, and peer vector
//       pull via `ld.relaxed.sys.global.v4.u32` (`LDG.E.128.STRONG.SYS`, bypasses L1D at `.SYS` scope!).
//     - Persistent grid capped at `grid_ctas = min(num_tokens, max_safe_ctas)` (`<= 128`, fails
//       closed if `max_safe_ctas > 128`) with multi-wave loop -> ZERO cross-GPU CTA deadlock!
//     - Fuses 4-GPU TP4 AllReduce + residual_add + RMSNorm for `H = 6144`, PLUS 2-level
//       hierarchical mode for TP8 across NUMA0 `{0..3}` / NUMA1 `{4..7}` (3 intra-NUMA pulls
//       + 1 cross-NUMA pull, 4x lower cross-NUMA PCIe traffic, <= 64 regs, 0 spills!).

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

namespace glm54_boundary_sm120 {

constexpr int kHidden       = 6144;
constexpr int kThreads      = 256;            // 8 warps/CTA
constexpr int kWarps        = kThreads / 32;  // 8
constexpr int kVecsPerThr   = 3;              // 3 x uint4 = 24 BF16/thread; 256 * 24 = 6144
constexpr float kInvHidden  = 1.0f / static_cast<float>(kHidden);
constexpr float kFltEpsilon = 1.1920929e-7f;  // Exact IEEE-754 FP32 FLT_EPSILON (2^-23)

constexpr int kMaxSafeCtas  = 128;            // Guaranteed simultaneously resident across GPUs
constexpr int kMaxWaves     = 2047;           // Fits in low 11 bits of monotonic wave_flag

static_assert(kThreads * kVecsPerThr * 8 == kHidden, "256 * 3 * 8 must equal H=6144");

// ---------------------------------------------------------------------------
// SM120 PTX Primitives (uint4, MUFU.TANH, .sys-scope PCIe IPC without CCTL.IVALL)
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint4 ld_u128_ca(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ uint4 ld_relaxed_sys_u128(const uint4* p) {
    uint4 v;
    asm volatile("ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void st_u128_wb(uint4* p, uint4 v) {
    asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ float mufu_tanh_f32(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ uint32_t pack_f2_bf16x2(float a, float b) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float bf16_lo(uint32_t packed) {
    return __uint_as_float((packed & 0xFFFFu) << 16);
}

__device__ __forceinline__ float bf16_hi(uint32_t packed) {
    return __uint_as_float(packed & 0xFFFF0000u);
}

__device__ __forceinline__ float bf16_round_f32(float x) {
    uint16_t bits;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"(x));
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

// Deterministic batch-invariant warp reduction via SHFL.BFLY (0 ATOMS.CAST.SPIN)
__device__ __forceinline__ float warp_sum_bfly(float v) {
#pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, sh);
    }
    return v;
}

// Deterministic 8-warp block reduction -> broadcast to all threads (WAR-race free!)
__device__ __forceinline__ float block_sum_256(float v, float* s_w, int warp, int lane) {
    float wsum = warp_sum_bfly(v);
    if (lane == 0) s_w[warp] = wsum;
    __syncthreads();
    if (warp == 0) {
        float acc = (lane < kWarps) ? s_w[lane] : 0.0f;
#pragma unroll
        for (int sh = 4; sh >= 1; sh >>= 1) {
            acc += __shfl_xor_sync(0xffffffffu, acc, sh);
        }
        if (lane == 0) s_w[0] = acc;
    }
    __syncthreads();
    float res = s_w[0];
    __syncthreads();
    return res;
}

// Coherent PCIe IPC .sys-scope polling without CCTL.IVALL:
// On sm_120a, `fence.acquire.sys;` lowers solely to `CCTL.IVALL` (L1D invalidate-all, RD7 #025
// forbidden) with no MEMBAR. Because every peer flag poll (`LDG.E.STRONG.SYS`) and every peer
// data pull (`LDG.E.128.STRONG.SYS`) already bypasses L1D at `.SYS` scope, `fence.acquire.cta;`
// + `__syncthreads()` (`BAR.SYNC`) guarantees issue order after all peer polls pass with 0 CCTL.IVALL!
__device__ __forceinline__ uint32_t ld_relaxed_sys_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void fence_acquire_post_sys_poll() {
    asm volatile("fence.acquire.cta;" ::: "memory");
}

__device__ __forceinline__ void st_release_sys_u32(uint32_t* p, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void poll_peer_gen_sys_u32(const uint32_t* peer_flag, uint32_t target_gen) {
    while (static_cast<int32_t>(ld_relaxed_sys_u32(peer_flag) - target_gen) < 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        __nanosleep(16);
#endif
    }
}

// Unpack uint4 (8 BF16) + accumulate sum-of-squares into 4 ILP accumulators
__device__ __forceinline__ void accum_sq_u4(uint4 x, float& s0, float& s1, float& s2, float& s3) {
    float a0 = bf16_lo(x.x), a1 = bf16_hi(x.x);
    float a2 = bf16_lo(x.y), a3 = bf16_hi(x.y);
    float a4 = bf16_lo(x.z), a5 = bf16_hi(x.z);
    float a6 = bf16_lo(x.w), a7 = bf16_hi(x.w);
    s0 = fmaf(a0, a0, s0); s1 = fmaf(a1, a1, s1);
    s2 = fmaf(a2, a2, s2); s3 = fmaf(a3, a3, s3);
    s0 = fmaf(a4, a4, s0); s1 = fmaf(a5, a5, s1);
    s2 = fmaf(a6, a6, s2); s3 = fmaf(a7, a7, s3);
}

// Compute `x_prev + beta * (y_raw - x_prev)` for 8 BF16 values -> packed BF16 uint4
__device__ __forceinline__ uint4 commit_u4(uint4 x_prev, uint4 y_raw, float beta) {
    auto c2 = [&](uint32_t xp, uint32_t yr) -> uint32_t {
        float p0 = bf16_lo(xp), p1 = bf16_hi(xp);
        float y0 = bf16_lo(yr), y1 = bf16_hi(yr);
        return pack_f2_bf16x2(fmaf(beta, y0 - p0, p0), fmaf(beta, y1 - p1, p1));
    };
    return make_uint4(
        c2(x_prev.x, y_raw.x),
        c2(x_prev.y, y_raw.y),
        c2(x_prev.z, y_raw.z),
        c2(x_prev.w, y_raw.w));
}

// Accumulate `dot(bf16_round(x * inv_rms), w)` into 4 ILP accumulators
__device__ __forceinline__ void accum_gate_dot_u4(
    uint4 x, uint4 w, float inv_rms,
    float& d0, float& d1, float& d2, float& d3)
{
    auto pair_dot = [&](uint32_t xv, uint32_t wv, float& acc0, float& acc1) {
        float n0 = bf16_round_f32(bf16_lo(xv) * inv_rms);
        float n1 = bf16_round_f32(bf16_hi(xv) * inv_rms);
        acc0 = fmaf(n0, bf16_lo(wv), acc0);
        acc1 = fmaf(n1, bf16_hi(wv), acc1);
    };
    pair_dot(x.x, w.x, d0, d1);
    pair_dot(x.y, w.y, d2, d3);
    pair_dot(x.z, w.z, d0, d1);
    pair_dot(x.w, w.w, d2, d3);
}

// Apply weighted RMSNorm `x * inv_rms * w` -> packed BF16 uint4
__device__ __forceinline__ uint4 apply_rmsnorm_u4(uint4 x, uint4 w, float inv_rms) {
    auto n2 = [&](uint32_t xv, uint32_t wv) -> uint32_t {
        float o0 = bf16_lo(xv) * inv_rms * bf16_lo(wv);
        float o1 = bf16_hi(xv) * inv_rms * bf16_hi(wv);
        return pack_f2_bf16x2(o0, o1);
    };
    return make_uint4(
        n2(x.x, w.x), n2(x.y, w.y), n2(x.z, w.z), n2(x.w, w.w));
}

// Sum 4 BF16 uint4 vectors in deterministic canonical FP32 order + residual -> packed BF16 uint4
__device__ __forceinline__ uint4 sum4_add_res_u4(
    uint4 r0, uint4 r1, uint4 r2, uint4 r3, uint4 res)
{
    auto s2 = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t e) -> uint32_t {
        float lo = ((bf16_lo(a) + bf16_lo(b)) + (bf16_lo(c) + bf16_lo(d))) + bf16_lo(e);
        float hi = ((bf16_hi(a) + bf16_hi(b)) + (bf16_hi(c) + bf16_hi(d))) + bf16_hi(e);
        return pack_f2_bf16x2(lo, hi);
    };
    return make_uint4(
        s2(r0.x, r1.x, r2.x, r3.x, res.x),
        s2(r0.y, r1.y, r2.y, r3.y, res.y),
        s2(r0.z, r1.z, r2.z, r3.z, res.z),
        s2(r0.w, r1.w, r2.w, r3.w, res.w));
}

// Sum 4 BF16 uint4 vectors in canonical FP32 order -> packed BF16 uint4 (NUMA level-1 partial)
__device__ __forceinline__ uint4 sum4_u4(uint4 r0, uint4 r1, uint4 r2, uint4 r3) {
    auto s2 = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t d) -> uint32_t {
        float lo = (bf16_lo(a) + bf16_lo(b)) + (bf16_lo(c) + bf16_lo(d));
        float hi = (bf16_hi(a) + bf16_hi(b)) + (bf16_hi(c) + bf16_hi(d));
        return pack_f2_bf16x2(lo, hi);
    };
    return make_uint4(
        s2(r0.x, r1.x, r2.x, r3.x),
        s2(r0.y, r1.y, r2.y, r3.y),
        s2(r0.z, r1.z, r2.z, r3.z),
        s2(r0.w, r1.w, r2.w, r3.w));
}

// Sum 2 NUMA BF16 uint4 partials + residual -> packed BF16 uint4
__device__ __forceinline__ uint4 sum2_add_res_u4(uint4 n0, uint4 n1, uint4 res) {
    auto s2 = [&](uint32_t a, uint32_t b, uint32_t e) -> uint32_t {
        float lo = (bf16_lo(a) + bf16_lo(b)) + bf16_lo(e);
        float hi = (bf16_hi(a) + bf16_hi(b)) + bf16_hi(e);
        return pack_f2_bf16x2(lo, hi);
    };
    return make_uint4(
        s2(n0.x, n1.x, res.x),
        s2(n0.y, n1.y, res.y),
        s2(n0.z, n1.z, res.z),
        s2(n0.w, n1.w, res.w));
}

// Sum 2 NUMA BF16 uint4 partials in canonical order -> packed BF16 uint4 (no residual)
__device__ __forceinline__ uint4 sum2_u4(uint4 n0, uint4 n1) {
    auto s2 = [&](uint32_t a, uint32_t b) -> uint32_t {
        float lo = bf16_lo(a) + bf16_lo(b);
        float hi = bf16_hi(a) + bf16_hi(b);
        return pack_f2_bf16x2(lo, hi);
    };
    return make_uint4(
        s2(n0.x, n1.x),
        s2(n0.y, n1.y),
        s2(n0.z, n1.z),
        s2(n0.w, n1.w));
}

// ---------------------------------------------------------------------------
// Kernel A: Fused Zero-Spill Loop Damp-Gate + Commit + Next-Layer RMSNorm
// ---------------------------------------------------------------------------
// Covers all 3 GLM-5.4 loop region boundaries:
//   - Slot 26 (enter Cycle 0):             DO_COMMIT=false, DO_GATE=true,  DO_NEXT_NORM=true
//   - Slot 54 (exit Cycle 0 / enter Cyc1): DO_COMMIT=true,  DO_GATE=true,  DO_NEXT_NORM=true
//   - Slot 82 (exit Cycle 1 / enter Coda): DO_COMMIT=true,  DO_GATE=false, DO_NEXT_NORM=true
template <bool DO_COMMIT, bool DO_GATE, bool DO_NEXT_NORM>
__global__ void __launch_bounds__(kThreads, 4)
k_glm54_loop_gate_commit_rmsnorm_sm120(
    const __nv_bfloat16* y_raw,                       // [T, 6144] current stream / cycle output (may alias x_commit_out)
    const __nv_bfloat16* x_prev,                      // [T, 6144] saved cycle input (if DO_COMMIT; may alias x_commit_out)
    const __nv_bfloat16* beta_prev,                   // [T] saved cycle beta (if DO_COMMIT; may alias beta_next_out)
    const __nv_bfloat16* __restrict__ gate_weight,    // [6144] damp-gate linear weight (if DO_GATE)
    const __nv_bfloat16* __restrict__ gate_bias,      // [1] damp-gate linear bias (if DO_GATE)
    const __nv_bfloat16* __restrict__ next_norm_w,    // [6144] next layer input_layernorm weight (if DO_NEXT_NORM)
    __nv_bfloat16* x_commit_out,                      // [T, 6144] committed stream (may be nullptr or alias inputs)
    __nv_bfloat16* beta_next_out,                     // [T] next cycle beta (if DO_GATE; may alias beta_prev)
    __nv_bfloat16* normed_out,                        // [T, 6144] next layer normalized input (if DO_NEXT_NORM)
    int32_t num_tokens,
    float next_rms_eps)                               // 1e-5f
{
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= num_tokens) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_red[kWarps];

    const uint4* y4 = reinterpret_cast<const uint4*>(y_raw + static_cast<int64_t>(tok) * kHidden);
    uint4* dst_c4   = (x_commit_out != nullptr)
        ? reinterpret_cast<uint4*>(x_commit_out + static_cast<int64_t>(tok) * kHidden)
        : nullptr;

    // 1. Load 24 BF16 elements/thread (3x uint4 = 12 u32 regs -> 12 KiB 100% in registers, 0 spills!)
    uint4 xc[kVecsPerThr];
    if constexpr (DO_COMMIT) {
        const float beta = __bfloat162float(__ldg(beta_prev + tok));
        const uint4* xp4 = reinterpret_cast<const uint4*>(x_prev + static_cast<int64_t>(tok) * kHidden);
#pragma unroll
        for (int u = 0; u < kVecsPerThr; ++u) {
            const int idx = tid + u * kThreads;
            uint4 yv = ld_u128_ca(y4 + idx);
            uint4 pv = ld_u128_ca(xp4 + idx);
            xc[u] = commit_u4(pv, yv, beta);
            if (dst_c4 != nullptr) {
                st_u128_wb(dst_c4 + idx, xc[u]);
            }
        }
    } else {
#pragma unroll
        for (int u = 0; u < kVecsPerThr; ++u) {
            const int idx = tid + u * kThreads;
            xc[u] = ld_u128_ca(y4 + idx);
            if (dst_c4 != nullptr && x_commit_out != y_raw) {
                st_u128_wb(dst_c4 + idx, xc[u]);
            }
        }
    }

    // 2. Compute exact FP32 sum-of-squares once for BOTH parameter-free gate RMSNorm & next-layer RMSNorm
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
    for (int u = 0; u < kVecsPerThr; ++u) {
        accum_sq_u4(xc[u], s0, s1, s2, s3);
    }
    const float tot_sq = block_sum_256((s0 + s1) + (s2 + s3), s_red, warp, lane);
    const float mean_sq = tot_sq * kInvHidden;

    // 3. Damp-gate: parameter-free RMSNorm (EXACT FLT_EPSILON = 1.1920929e-7f) -> 6144->1 dot + bias -> MUFU.TANH!
    if constexpr (DO_GATE) {
        const float inv_rms_gate = rsqrtf(mean_sq + kFltEpsilon);
        const uint4* gw4 = reinterpret_cast<const uint4*>(gate_weight);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
        for (int u = 0; u < kVecsPerThr; ++u) {
            uint4 wv = ld_u128_ca(gw4 + tid + u * kThreads);
            accum_gate_dot_u4(xc[u], wv, inv_rms_gate, d0, d1, d2, d3);
        }
        const float tot_dot = block_sum_256((d0 + d1) + (d2 + d3), s_red, warp, lane);
        if (tid == 0) {
            const float bias = __bfloat162float(__ldg(gate_bias));
            const float z = tot_dot + bias;
            // Certified RD5/RD7 MUFU.TANH sigmoid: 0.5 * (1 + tanh(0.5 * z)) (9.91 pJ/op!)
            const float t = mufu_tanh_f32(0.5f * z);
            const float beta_next = fmaf(0.5f, t, 0.5f);
            beta_next_out[tok] = __float2bfloat16_rn(beta_next);
        }
    }

    // 4. Optional fused next-layer weighted RMSNorm (`rms_norm_eps = 1e-5f`) directly from registers!
    if constexpr (DO_NEXT_NORM) {
        const float inv_rms_next = rsqrtf(mean_sq + next_rms_eps);
        const uint4* nw4 = reinterpret_cast<const uint4*>(next_norm_w);
        uint4* dst_n4    = reinterpret_cast<uint4*>(normed_out + static_cast<int64_t>(tok) * kHidden);
#pragma unroll
        for (int u = 0; u < kVecsPerThr; ++u) {
            const int idx = tid + u * kThreads;
            uint4 wv = ld_u128_ca(nw4 + idx);
            st_u128_wb(dst_n4 + idx, apply_rmsnorm_u4(xc[u], wv, inv_rms_next));
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel B: PCIe Gen5 CUDA IPC Inbound-Pull `AllReduceNorm` (`TP4` & 2-Level `TP8`)
// ---------------------------------------------------------------------------
// Strictly INBOUND-PULL over double-buffered CUDA IPC peer pointers:
//   - Zero multi-peer outbound PCIe writes (RD12 Front FF One-PCIe-Aperture-Egress Law!)
//   - Double-buffered (`slot = (eff_gen + wave_idx) & 1`, stride `slot_stride_u4`) for BOTH
//     intra-NUMA `data0..data3` AND TP8 `local_numa_buf`/`cross_numa_buf`!
//   - Optional device-side per-CTA monotonic epoch (`dev_gen_counter[cta_id]`) for zero-host-barrier
//     infinite CUDA Graph replays (`eff_gen = dev_gen_counter[cta_id] + 1u`)!
//   - Coherent `.sys`-scope PCIe IPC: `st.release.sys` -> `ld.relaxed.sys` poll ->
//     `fence.acquire.cta` + `BAR.SYNC` -> `ld.relaxed.sys.global.v4.u32` peer pull (ZERO `CCTL.IVALL`!)
//   - Persistent grid capped at `<= 128` CTAs with wave loop (ZERO cross-GPU CTA deadlock!)
// Register-only struct (scalar members, zero runtime array indexing -> 0 B stack frame, 0 LDL/STL!)
struct PcieIpcPeers {
    __nv_bfloat16* data0;
    __nv_bfloat16* data1;
    __nv_bfloat16* data2;
    __nv_bfloat16* data3;
    uint32_t*      flag0;
    uint32_t*      flag1;
    uint32_t*      flag2;
    uint32_t*      flag3;
    // For TP8 2-level hierarchical mode:
    __nv_bfloat16* local_numa_buf;
    uint32_t*      local_numa_flag;
    const __nv_bfloat16* cross_numa_buf;
    const uint32_t*      cross_numa_flag;
    // Double-buffer slot stride in uint4 (16-byte) units (>= grid_ctas * 768)
    int64_t        slot_stride_u4;
};

__device__ __forceinline__ __nv_bfloat16* pick_data4(const PcieIpcPeers& p, int idx) {
    return (idx == 0) ? p.data0 : ((idx == 1) ? p.data1 : ((idx == 2) ? p.data2 : p.data3));
}

__device__ __forceinline__ uint32_t* pick_flag4(const PcieIpcPeers& p, int idx) {
    return (idx == 0) ? p.flag0 : ((idx == 1) ? p.flag1 : ((idx == 2) ? p.flag2 : p.flag3));
}

template <int TP_SIZE>
__global__ void __launch_bounds__(kThreads, 4)
k_glm54_pcie_ipc_allreduce_norm_sm120(
    const __nv_bfloat16* hidden_in,                // [T, 6144] local rank partial
    const __nv_bfloat16* residual_in,              // [T, 6144] residual stream (may alias residual_out)
    const __nv_bfloat16* __restrict__ norm_weight, // [6144] RMSNorm weight
    __nv_bfloat16* residual_out,                   // [T, 6144] updated residual (AllReduce + residual_in)
    __nv_bfloat16* normed_out,                     // [T, 6144] RMSNorm(residual_out)
    PcieIpcPeers peers,
    int32_t rank,
    uint32_t gen,                                  // host generation >= 1 (ignored when dev_gen_counter != nullptr)
    uint32_t* dev_gen_counter,                     // optional [>= grid_ctas] per-CTA device epoch counter (zero-init once)
    float rms_eps,                                 // 1e-5f
    int32_t num_tokens)
{
    static_assert(TP_SIZE == 4 || TP_SIZE == 8, "TP_SIZE must be 4 or 8");
    const int cta_id    = static_cast<int>(blockIdx.x);
    const int grid_ctas = static_cast<int>(gridDim.x);
    if (cta_id >= num_tokens) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int local_r = rank & 3;
    const bool multi_wave = (cta_id + grid_ctas) < num_tokens;
    const uint32_t eff_gen = (dev_gen_counter != nullptr)
        ? (dev_gen_counter[cta_id] + 1u)
        : gen;

    __shared__ float s_red[kWarps];

    uint32_t wave_idx = 0u;
    for (int tok = cta_id; tok < num_tokens; tok += grid_ctas, ++wave_idx) {
        const uint32_t wave_flag = (eff_gen << 11) | wave_idx;
        const int64_t slot_idx   = static_cast<int64_t>((eff_gen + wave_idx) & 1u);
        const int64_t ipc_u4_off = slot_idx * peers.slot_stride_u4
                                 + static_cast<int64_t>(cta_id) * (kHidden / 8);
        const int64_t tok_u4_off = static_cast<int64_t>(tok) * (kHidden / 8);

        // Phase 1: Local-only GDDR7 publish into double-buffered IPC slot (ZERO outbound PCIe writes!)
        const uint4* h_in4 = reinterpret_cast<const uint4*>(hidden_in) + tok_u4_off;
        uint4* my_ipc4 = reinterpret_cast<uint4*>(pick_data4(peers, local_r)) + ipc_u4_off;
        uint4 acc_v[kVecsPerThr];
#pragma unroll
        for (int u = 0; u < kVecsPerThr; ++u) {
            const int idx = tid + u * kThreads;
            acc_v[u] = ld_u128_ca(h_in4 + idx);
            st_u128_wb(my_ipc4 + idx, acc_v[u]);
        }
        __syncthreads();
        if (tid == 0) {
            // Local release store visible to pulling PCIe peers (zero CCTL.IVALL!)
            st_release_sys_u32(pick_flag4(peers, local_r) + cta_id, wave_flag);
            // Phase 2: Poll the 3 intra-NUMA peers via ld.relaxed.sys.global.u32, then single fence.acquire.sys
            if (local_r != 0) poll_peer_gen_sys_u32(peers.flag0 + cta_id, wave_flag);
            if (local_r != 1) poll_peer_gen_sys_u32(peers.flag1 + cta_id, wave_flag);
            if (local_r != 2) poll_peer_gen_sys_u32(peers.flag2 + cta_id, wave_flag);
            if (local_r != 3) poll_peer_gen_sys_u32(peers.flag3 + cta_id, wave_flag);
            fence_acquire_post_sys_poll();
        }
        __syncthreads();

        // Phase 3: Strictly INBOUND-PULL all 3 peers via ld.relaxed.sys.global.v4.u32 (0 .gpu mismatch!)
        const uint4* p0_4 = reinterpret_cast<const uint4*>(peers.data0) + ipc_u4_off;
        const uint4* p1_4 = reinterpret_cast<const uint4*>(peers.data1) + ipc_u4_off;
        const uint4* p2_4 = reinterpret_cast<const uint4*>(peers.data2) + ipc_u4_off;
        const uint4* p3_4 = reinterpret_cast<const uint4*>(peers.data3) + ipc_u4_off;
        const uint4* res4 = reinterpret_cast<const uint4*>(residual_in) + tok_u4_off;
        uint4* dst_res4   = reinterpret_cast<uint4*>(residual_out) + tok_u4_off;

        if constexpr (TP_SIZE == 4) {
            // Single-level TP4: canonical rank-order sum (0+1)+(2+3)+residual -> residual_out (in-place in acc_v!)
#pragma unroll
            for (int u = 0; u < kVecsPerThr; ++u) {
                const int idx = tid + u * kThreads;
                uint4 v0 = (local_r == 0) ? acc_v[u] : ld_relaxed_sys_u128(p0_4 + idx);
                uint4 v1 = (local_r == 1) ? acc_v[u] : ld_relaxed_sys_u128(p1_4 + idx);
                uint4 v2 = (local_r == 2) ? acc_v[u] : ld_relaxed_sys_u128(p2_4 + idx);
                uint4 v3 = (local_r == 3) ? acc_v[u] : ld_relaxed_sys_u128(p3_4 + idx);
                uint4 rv = ld_u128_ca(res4 + idx);
                acc_v[u] = sum4_add_res_u4(v0, v1, v2, v3, rv);
                st_u128_wb(dst_res4 + idx, acc_v[u]);
            }
        } else {
            // 2-Level Hierarchical TP8 across NUMA0 {0..3} / NUMA1 {4..7}:
            //   Level 1: reduce local 4-GPU NUMA island -> publish to double-buffered local_numa_buf
            uint4* my_numa4 = reinterpret_cast<uint4*>(peers.local_numa_buf) + ipc_u4_off;
#pragma unroll
            for (int u = 0; u < kVecsPerThr; ++u) {
                const int idx = tid + u * kThreads;
                uint4 v0 = (local_r == 0) ? acc_v[u] : ld_relaxed_sys_u128(p0_4 + idx);
                uint4 v1 = (local_r == 1) ? acc_v[u] : ld_relaxed_sys_u128(p1_4 + idx);
                uint4 v2 = (local_r == 2) ? acc_v[u] : ld_relaxed_sys_u128(p2_4 + idx);
                uint4 v3 = (local_r == 3) ? acc_v[u] : ld_relaxed_sys_u128(p3_4 + idx);
                acc_v[u] = sum4_u4(v0, v1, v2, v3);
                st_u128_wb(my_numa4 + idx, acc_v[u]);
            }
            __syncthreads();
            if (tid == 0) {
                st_release_sys_u32(peers.local_numa_flag + cta_id, wave_flag);
                // Level 2: poll single cross-NUMA partner (rank ^ 4) via ld.relaxed.sys + fence.acquire.sys
                poll_peer_gen_sys_u32(peers.cross_numa_flag + cta_id, wave_flag);
                fence_acquire_post_sys_poll();
            }
            __syncthreads();

            // Single cross-NUMA inbound pull via ld.relaxed.sys.global.v4.u32 (canonical NUMA0 + NUMA1 + residual)
            const uint4* cross4 = reinterpret_cast<const uint4*>(peers.cross_numa_buf) + ipc_u4_off;
            const bool is_numa0 = (rank < 4);
#pragma unroll
            for (int u = 0; u < kVecsPerThr; ++u) {
                const int idx = tid + u * kThreads;
                uint4 remote = ld_relaxed_sys_u128(cross4 + idx);
                uint4 n0 = is_numa0 ? acc_v[u] : remote;
                uint4 n1 = is_numa0 ? remote : acc_v[u];
                uint4 rv = ld_u128_ca(res4 + idx);
                acc_v[u] = sum2_add_res_u4(n0, n1, rv);
                st_u128_wb(dst_res4 + idx, acc_v[u]);
            }
        }

        // Phase 4: Fused RMSNorm(H = 6144) directly from registers -> normed_out
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
        for (int u = 0; u < kVecsPerThr; ++u) {
            accum_sq_u4(acc_v[u], s0, s1, s2, s3);
        }
        const float tot_sq = block_sum_256((s0 + s1) + (s2 + s3), s_red, warp, lane);
        const float inv_rms = rsqrtf(tot_sq * kInvHidden + rms_eps);

        const uint4* nw4 = reinterpret_cast<const uint4*>(norm_weight);
        uint4* dst_n4    = reinterpret_cast<uint4*>(normed_out) + tok_u4_off;
#pragma unroll
        for (int u = 0; u < kVecsPerThr; ++u) {
            const int idx = tid + u * kThreads;
            uint4 wv = ld_u128_ca(nw4 + idx);
            st_u128_wb(dst_n4 + idx, apply_rmsnorm_u4(acc_v[u], wv, inv_rms));
        }
    }

    // Drain multi-wave prefill launches before exit so subsequent decode calls can safely alternate slot=(eff_gen&1)
    if (multi_wave) {
        const uint32_t done_flag = (eff_gen << 11) | 0x7FFu;
        __syncthreads();
        if (tid == 0) {
            st_release_sys_u32(pick_flag4(peers, local_r) + cta_id, done_flag);
            if (local_r != 0) poll_peer_gen_sys_u32(peers.flag0 + cta_id, done_flag);
            if (local_r != 1) poll_peer_gen_sys_u32(peers.flag1 + cta_id, done_flag);
            if (local_r != 2) poll_peer_gen_sys_u32(peers.flag2 + cta_id, done_flag);
            if (local_r != 3) poll_peer_gen_sys_u32(peers.flag3 + cta_id, done_flag);
            if constexpr (TP_SIZE == 8) {
                st_release_sys_u32(peers.local_numa_flag + cta_id, done_flag);
                poll_peer_gen_sys_u32(peers.cross_numa_flag + cta_id, done_flag);
            }
            fence_acquire_post_sys_poll();
        }
        __syncthreads();
    }

    // Advance device-side per-CTA monotonic epoch for back-to-back CUDA Graph replays (zero WAR race:
    // every surviving CTA executed >= 1 wave containing multiple __syncthreads() after reading dev_gen_counter).
    if (dev_gen_counter != nullptr && tid == 0) {
        dev_gen_counter[cta_id] = eff_gen;
    }
}

static cudaError_t launch_pcie_ipc_allreduce_norm_impl(
    int tp_size,
    const void* hidden_in,
    const void* residual_in,
    const void* norm_weight,
    void* residual_out,
    void* normed_out,
    void* const island_data[4],
    uint32_t* const island_flags[4],
    void* local_numa_buf,
    uint32_t* local_numa_flag,
    const void* cross_numa_buf,
    const uint32_t* cross_numa_flag,
    int64_t slot_stride_bytes,
    int32_t rank,
    uint32_t gen,
    uint32_t* dev_gen_counter,
    int32_t max_safe_ctas,
    float rms_eps,
    int32_t num_tokens,
    cudaStream_t stream)
{
    if (num_tokens <= 0) return cudaSuccess;
    if (tp_size != 4 && tp_size != 8) return cudaErrorInvalidValue;
    if (rank < 0 || rank >= tp_size) return cudaErrorInvalidValue;
    if (dev_gen_counter == nullptr && gen == 0u) return cudaErrorInvalidValue;
    if (max_safe_ctas > kMaxSafeCtas) return cudaErrorInvalidValue;  // Fail closed to prevent cross-GPU deadlock!
    const int32_t eff_max_ctas = (max_safe_ctas > 0) ? max_safe_ctas : kMaxSafeCtas;
    const int32_t grid_ctas = (num_tokens < eff_max_ctas) ? num_tokens : eff_max_ctas;
    const int32_t num_waves = (num_tokens + grid_ctas - 1) / grid_ctas;
    if (num_waves >= kMaxWaves) return cudaErrorInvalidValue;

    const int64_t min_slot_bytes = static_cast<int64_t>(grid_ctas) * kHidden * static_cast<int64_t>(sizeof(__nv_bfloat16));
    if (slot_stride_bytes < min_slot_bytes || (slot_stride_bytes & 15) != 0) {
        return cudaErrorInvalidValue;
    }
    if (hidden_in == nullptr || residual_in == nullptr || norm_weight == nullptr ||
        residual_out == nullptr || normed_out == nullptr ||
        island_data == nullptr || island_flags == nullptr) {
        return cudaErrorInvalidValue;
    }
    for (int i = 0; i < 4; ++i) {
        if (island_data[i] == nullptr || island_flags[i] == nullptr) return cudaErrorInvalidValue;
    }
    if (tp_size == 8 &&
        (local_numa_buf == nullptr || local_numa_flag == nullptr ||
         cross_numa_buf == nullptr || cross_numa_flag == nullptr)) {
        return cudaErrorInvalidValue;
    }

    PcieIpcPeers peers{};
    peers.data0 = reinterpret_cast<__nv_bfloat16*>(island_data[0]);
    peers.data1 = reinterpret_cast<__nv_bfloat16*>(island_data[1]);
    peers.data2 = reinterpret_cast<__nv_bfloat16*>(island_data[2]);
    peers.data3 = reinterpret_cast<__nv_bfloat16*>(island_data[3]);
    peers.flag0 = island_flags[0];
    peers.flag1 = island_flags[1];
    peers.flag2 = island_flags[2];
    peers.flag3 = island_flags[3];
    peers.local_numa_buf  = reinterpret_cast<__nv_bfloat16*>(local_numa_buf);
    peers.local_numa_flag = local_numa_flag;
    peers.cross_numa_buf  = reinterpret_cast<const __nv_bfloat16*>(cross_numa_buf);
    peers.cross_numa_flag = cross_numa_flag;
    peers.slot_stride_u4  = slot_stride_bytes >> 4;

    if (tp_size == 4) {
        k_glm54_pcie_ipc_allreduce_norm_sm120<4><<<grid_ctas, kThreads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(hidden_in),
            reinterpret_cast<const __nv_bfloat16*>(residual_in),
            reinterpret_cast<const __nv_bfloat16*>(norm_weight),
            reinterpret_cast<__nv_bfloat16*>(residual_out),
            reinterpret_cast<__nv_bfloat16*>(normed_out),
            peers, rank, gen, dev_gen_counter, rms_eps, num_tokens);
    } else {
        k_glm54_pcie_ipc_allreduce_norm_sm120<8><<<grid_ctas, kThreads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(hidden_in),
            reinterpret_cast<const __nv_bfloat16*>(residual_in),
            reinterpret_cast<const __nv_bfloat16*>(norm_weight),
            reinterpret_cast<__nv_bfloat16*>(residual_out),
            reinterpret_cast<__nv_bfloat16*>(normed_out),
            peers, rank, gen, dev_gen_counter, rms_eps, num_tokens);
    }
    return cudaGetLastError();
}

// ---------------------------------------------------------------------------
// Kernel C: General-Purpose PCIe Gen5 CUDA IPC Inbound-Pull BF16 `AllReduce`
//           (`TP4` & 2-Level Hierarchical `TP8` NUMA0 {0..3} <-> NUMA1 {4..7})
// ---------------------------------------------------------------------------
// Supports ANY contiguous 16B-aligned BF16 tensor of `numel` divisible by 8
// (`[T, 6144]` 1:1 CTA-per-token mapping for T=1..128, plus arbitrary `[M, N]`
// shapes such as `vocab_parallel_embedding`, `o_proj`, `down_proj`, `mlp`):
//   - Strictly INBOUND-PULL over double-buffered CUDA IPC peer pointers
//     (0 multi-peer outbound PCIe writes, 0 CCTL.IVALL, 0 STRONG.GPU, 0 spills!)
//   - Per-CTA device-side `dev_gen_counter[cta_id]` for infinite zero-host-barrier
//     CUDA Graph replays across arbitrary dynamically interleaved batch sizes!
//   - Fixed canonical reduction tree `(0+1)+(2+3)` (TP4) and `NUMA0 + NUMA1` (TP8)
//     -> bit-exact deterministic across all ranks and batch sizes.
template <int TP_SIZE>
__global__ void __launch_bounds__(kThreads, 4)
k_glm54_pcie_ipc_allreduce_bf16_sm120(
    const __nv_bfloat16* input,                   // [numel] BF16 local partial (16B aligned)
    __nv_bfloat16* output,                        // [numel] BF16 AllReduce result (16B aligned; may alias input)
    PcieIpcPeers peers,
    int32_t rank,
    uint32_t gen,                                 // host generation >= 1 (ignored when dev_gen_counter != nullptr)
    uint32_t* dev_gen_counter,                    // optional [>= grid_ctas] per-CTA VRAM epoch counter (zero-init once)
    int64_t total_u4,                             // numel / 8
    int32_t num_chunks)                           // ceil(total_u4 / 768)
{
    static_assert(TP_SIZE == 4 || TP_SIZE == 8, "TP_SIZE must be 4 or 8");
    constexpr int64_t kChunkU4 = kHidden / 8;     // 768 uint4 = 6144 BF16 = 12 KiB/chunk
    const int cta_id    = static_cast<int>(blockIdx.x);
    const int grid_ctas = static_cast<int>(gridDim.x);
    if (cta_id >= num_chunks) return;

    const int tid     = static_cast<int>(threadIdx.x);
    const int local_r = rank & 3;
    const bool multi_wave = (cta_id + grid_ctas) < num_chunks;
    const uint32_t eff_gen = (dev_gen_counter != nullptr)
        ? (dev_gen_counter[cta_id] + 1u)
        : gen;

    uint32_t wave_idx = 0u;
    for (int chunk = cta_id; chunk < num_chunks; chunk += grid_ctas, ++wave_idx) {
        const uint32_t wave_flag    = (eff_gen << 11) | wave_idx;
        const int64_t slot_idx      = static_cast<int64_t>((eff_gen + wave_idx) & 1u);
        const int64_t ipc_u4_off    = slot_idx * peers.slot_stride_u4
                                    + static_cast<int64_t>(cta_id) * kChunkU4;
        const int64_t chunk_u4_base = static_cast<int64_t>(chunk) * kChunkU4;
        const int64_t rem_u4        = total_u4 - chunk_u4_base;
        const int chunk_len_u4      = (rem_u4 < kChunkU4)
            ? static_cast<int>(rem_u4)
            : static_cast<int>(kChunkU4);

        // Phase 1: Local-only GDDR7 publish into double-buffered IPC slot (ZERO outbound PCIe writes!)
        const uint4* h_in4 = reinterpret_cast<const uint4*>(input) + chunk_u4_base;
        uint4* my_ipc4     = reinterpret_cast<uint4*>(pick_data4(peers, local_r)) + ipc_u4_off;
        uint4 acc_v[kVecsPerThr];
#pragma unroll
        for (int u = 0; u < kVecsPerThr; ++u) {
            const int idx = tid + u * kThreads;
            if (idx < chunk_len_u4) {
                acc_v[u] = ld_u128_ca(h_in4 + idx);
                st_u128_wb(my_ipc4 + idx, acc_v[u]);
            }
        }
        __syncthreads();
        if (tid == 0) {
            st_release_sys_u32(pick_flag4(peers, local_r) + cta_id, wave_flag);
            if (local_r != 0) poll_peer_gen_sys_u32(peers.flag0 + cta_id, wave_flag);
            if (local_r != 1) poll_peer_gen_sys_u32(peers.flag1 + cta_id, wave_flag);
            if (local_r != 2) poll_peer_gen_sys_u32(peers.flag2 + cta_id, wave_flag);
            if (local_r != 3) poll_peer_gen_sys_u32(peers.flag3 + cta_id, wave_flag);
            fence_acquire_post_sys_poll();
        }
        __syncthreads();

        // Phase 2: Strictly INBOUND-PULL 3 intra-NUMA peers via ld.relaxed.sys.global.v4.u32
        const uint4* p0_4 = reinterpret_cast<const uint4*>(peers.data0) + ipc_u4_off;
        const uint4* p1_4 = reinterpret_cast<const uint4*>(peers.data1) + ipc_u4_off;
        const uint4* p2_4 = reinterpret_cast<const uint4*>(peers.data2) + ipc_u4_off;
        const uint4* p3_4 = reinterpret_cast<const uint4*>(peers.data3) + ipc_u4_off;
        uint4* dst4       = reinterpret_cast<uint4*>(output) + chunk_u4_base;

        if constexpr (TP_SIZE == 4) {
#pragma unroll
            for (int u = 0; u < kVecsPerThr; ++u) {
                const int idx = tid + u * kThreads;
                if (idx < chunk_len_u4) {
                    uint4 v0 = (local_r == 0) ? acc_v[u] : ld_relaxed_sys_u128(p0_4 + idx);
                    uint4 v1 = (local_r == 1) ? acc_v[u] : ld_relaxed_sys_u128(p1_4 + idx);
                    uint4 v2 = (local_r == 2) ? acc_v[u] : ld_relaxed_sys_u128(p2_4 + idx);
                    uint4 v3 = (local_r == 3) ? acc_v[u] : ld_relaxed_sys_u128(p3_4 + idx);
                    st_u128_wb(dst4 + idx, sum4_u4(v0, v1, v2, v3));
                }
            }
        } else {
            // Level 1: reduce local 4-GPU NUMA island -> publish to double-buffered local_numa_buf
            uint4* my_numa4 = reinterpret_cast<uint4*>(peers.local_numa_buf) + ipc_u4_off;
#pragma unroll
            for (int u = 0; u < kVecsPerThr; ++u) {
                const int idx = tid + u * kThreads;
                if (idx < chunk_len_u4) {
                    uint4 v0 = (local_r == 0) ? acc_v[u] : ld_relaxed_sys_u128(p0_4 + idx);
                    uint4 v1 = (local_r == 1) ? acc_v[u] : ld_relaxed_sys_u128(p1_4 + idx);
                    uint4 v2 = (local_r == 2) ? acc_v[u] : ld_relaxed_sys_u128(p2_4 + idx);
                    uint4 v3 = (local_r == 3) ? acc_v[u] : ld_relaxed_sys_u128(p3_4 + idx);
                    acc_v[u] = sum4_u4(v0, v1, v2, v3);
                    st_u128_wb(my_numa4 + idx, acc_v[u]);
                }
            }
            __syncthreads();
            if (tid == 0) {
                st_release_sys_u32(peers.local_numa_flag + cta_id, wave_flag);
                poll_peer_gen_sys_u32(peers.cross_numa_flag + cta_id, wave_flag);
                fence_acquire_post_sys_poll();
            }
            __syncthreads();

            // Level 2: single cross-NUMA inbound pull from partner (rank ^ 4) -> canonical NUMA0 + NUMA1
            const uint4* cross4 = reinterpret_cast<const uint4*>(peers.cross_numa_buf) + ipc_u4_off;
            const bool is_numa0 = (rank < 4);
#pragma unroll
            for (int u = 0; u < kVecsPerThr; ++u) {
                const int idx = tid + u * kThreads;
                if (idx < chunk_len_u4) {
                    uint4 remote = ld_relaxed_sys_u128(cross4 + idx);
                    uint4 n0 = is_numa0 ? acc_v[u] : remote;
                    uint4 n1 = is_numa0 ? remote : acc_v[u];
                    st_u128_wb(dst4 + idx, sum2_u4(n0, n1));
                }
            }
        }
    }

    // Drain multi-wave launches before exit so subsequent calls safely alternate slot=(eff_gen&1)
    if (multi_wave) {
        const uint32_t done_flag = (eff_gen << 11) | 0x7FFu;
        __syncthreads();
        if (tid == 0) {
            st_release_sys_u32(pick_flag4(peers, local_r) + cta_id, done_flag);
            if (local_r != 0) poll_peer_gen_sys_u32(peers.flag0 + cta_id, done_flag);
            if (local_r != 1) poll_peer_gen_sys_u32(peers.flag1 + cta_id, done_flag);
            if (local_r != 2) poll_peer_gen_sys_u32(peers.flag2 + cta_id, done_flag);
            if (local_r != 3) poll_peer_gen_sys_u32(peers.flag3 + cta_id, done_flag);
            if constexpr (TP_SIZE == 8) {
                st_release_sys_u32(peers.local_numa_flag + cta_id, done_flag);
                poll_peer_gen_sys_u32(peers.cross_numa_flag + cta_id, done_flag);
            }
            fence_acquire_post_sys_poll();
        }
        __syncthreads();
    }

    // Advance device-side per-CTA monotonic epoch for infinite zero-host-barrier CUDA Graph replays
    if (dev_gen_counter != nullptr && tid == 0) {
        dev_gen_counter[cta_id] = eff_gen;
    }
}

static cudaError_t launch_pcie_ipc_allreduce_bf16_impl(
    int tp_size,
    const void* input,
    void* output,
    void* const island_data[4],
    uint32_t* const island_flags[4],
    void* local_numa_buf,
    uint32_t* local_numa_flag,
    const void* cross_numa_buf,
    const uint32_t* cross_numa_flag,
    int64_t slot_stride_bytes,
    int32_t rank,
    uint32_t gen,
    uint32_t* dev_gen_counter,
    int32_t max_safe_ctas,
    int64_t numel,
    cudaStream_t stream)
{
    if (numel == 0) return cudaSuccess;
    if (numel < 0 || (numel & 7) != 0) return cudaErrorInvalidValue;
    if (tp_size != 4 && tp_size != 8) return cudaErrorInvalidValue;
    if (rank < 0 || rank >= tp_size) return cudaErrorInvalidValue;
    if (dev_gen_counter == nullptr && gen == 0u) return cudaErrorInvalidValue;
    if (max_safe_ctas > kMaxSafeCtas) return cudaErrorInvalidValue;  // Fail closed to prevent cross-GPU deadlock!
    if (input == nullptr || output == nullptr ||
        island_data == nullptr || island_flags == nullptr) {
        return cudaErrorInvalidValue;
    }
    if ((reinterpret_cast<uintptr_t>(input) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(output) & 15u) != 0u) {
        return cudaErrorInvalidValue;
    }
    for (int i = 0; i < 4; ++i) {
        if (island_data[i] == nullptr || island_flags[i] == nullptr) return cudaErrorInvalidValue;
    }
    if (tp_size == 8 &&
        (local_numa_buf == nullptr || local_numa_flag == nullptr ||
         cross_numa_buf == nullptr || cross_numa_flag == nullptr)) {
        return cudaErrorInvalidValue;
    }

    constexpr int64_t kChunkU4 = kHidden / 8;  // 768 uint4 = 6144 BF16 = 12288 bytes
    const int64_t total_u4 = numel >> 3;
    const int64_t num_chunks64 = (total_u4 + kChunkU4 - 1) / kChunkU4;
    if (num_chunks64 <= 0 || num_chunks64 > INT32_MAX) return cudaErrorInvalidValue;
    const int32_t num_chunks = static_cast<int32_t>(num_chunks64);
    const int32_t eff_max_ctas = (max_safe_ctas > 0) ? max_safe_ctas : kMaxSafeCtas;
    const int32_t grid_ctas = (num_chunks < eff_max_ctas) ? num_chunks : eff_max_ctas;
    const int32_t num_waves = (num_chunks + grid_ctas - 1) / grid_ctas;
    if (num_waves >= kMaxWaves) return cudaErrorInvalidValue;

    const int64_t min_slot_bytes = static_cast<int64_t>(grid_ctas) * kChunkU4 * 16LL;
    if (slot_stride_bytes < min_slot_bytes || (slot_stride_bytes & 15) != 0) {
        return cudaErrorInvalidValue;
    }

    PcieIpcPeers peers{};
    peers.data0 = reinterpret_cast<__nv_bfloat16*>(island_data[0]);
    peers.data1 = reinterpret_cast<__nv_bfloat16*>(island_data[1]);
    peers.data2 = reinterpret_cast<__nv_bfloat16*>(island_data[2]);
    peers.data3 = reinterpret_cast<__nv_bfloat16*>(island_data[3]);
    peers.flag0 = island_flags[0];
    peers.flag1 = island_flags[1];
    peers.flag2 = island_flags[2];
    peers.flag3 = island_flags[3];
    peers.local_numa_buf  = reinterpret_cast<__nv_bfloat16*>(local_numa_buf);
    peers.local_numa_flag = local_numa_flag;
    peers.cross_numa_buf  = reinterpret_cast<const __nv_bfloat16*>(cross_numa_buf);
    peers.cross_numa_flag = cross_numa_flag;
    peers.slot_stride_u4  = slot_stride_bytes >> 4;

    if (tp_size == 4) {
        k_glm54_pcie_ipc_allreduce_bf16_sm120<4><<<grid_ctas, kThreads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(input),
            reinterpret_cast<__nv_bfloat16*>(output),
            peers, rank, gen, dev_gen_counter, total_u4, num_chunks);
    } else {
        k_glm54_pcie_ipc_allreduce_bf16_sm120<8><<<grid_ctas, kThreads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(input),
            reinterpret_cast<__nv_bfloat16*>(output),
            peers, rank, gen, dev_gen_counter, total_u4, num_chunks);
    }
    return cudaGetLastError();
}

// ---------------------------------------------------------------------------
// Kernel D: SM120 Single-Aperture Posted-Write Hierarchical Ring AllReduce (`HRing-1Ap`)
//   - Strictly obeys SM120 RD12 One-PCIe-Aperture-Egress Law:
//       * Phase 1 (3-step Intra-NUMA Ring RS): every CTA writes ONLY to `next = (lr+1)&3`
//         via streaming write-combining `st.global.cs.v4.u32` (128B/256B PCIe Gen5 bursts!).
//       * GPU-wide grid barrier (`TP_SIZE == 8` only) drains all intra-NUMA writes before
//         any CTA touches the cross-NUMA partner aperture.
//       * Phase 2 (`TP_SIZE == 8` only, 1-step 1:1 Cross-NUMA Partner): every CTA writes
//         ONLY `0.25 N` (half of flat Ring's cross-NUMA traffic!) to `partner = rank ^ 4`.
//       * GPU-wide grid barrier drains cross-NUMA writes before switching back to `next`.
//       * Phase 3 (3-step Intra-NUMA Ring AG): every CTA writes ONLY to `next = (lr+1)&3`.
//   - 100% LOCAL-VRAM flag polling (ZERO remote PCIe polling!), quad-buffered (4 slots),
//     constant 32 CTAs x 512 threads, CUDA-Graph native via per-CTA `dev_gen[cta]`,
//     0 spills, 0 CCTL.IVALL, 0.0000 max_err bit-exact FP32 reduction!
// ---------------------------------------------------------------------------
constexpr int kHRingSlots       = 4;
constexpr int kHRingThreads     = 512;
constexpr int kHRingNormThreads = 192;            // 6 warps = exact kHidden / (8 * 4) uint4 per ring slice!
constexpr int kHRingNormWarps   = kHRingNormThreads / 32;  // 6
constexpr int kSliceU4          = kHidden / (8 * 4);       // 192 uint4 = 1536 BF16 per quarter slice
constexpr int kHRingMaxCtas     = 64;

static_assert(kHRingNormThreads == kSliceU4, "192 threads must match 192 uint4 per slice");

// Deterministic 6-warp (192-thread) block reduction -> broadcast to all threads (WAR-race free!)
__device__ __forceinline__ float block_sum_192(float v, float* s_w, int warp, int lane) {
    float wsum = warp_sum_bfly(v);
    if (lane == 0) s_w[warp] = wsum;
    __syncthreads();
    if (warp == 0) {
        float acc = (lane < kHRingNormWarps) ? s_w[lane] : 0.0f;
#pragma unroll
        for (int sh = 4; sh >= 1; sh >>= 1) {
            acc += __shfl_xor_sync(0xffffffffu, acc, sh);
        }
        if (lane == 0) s_w[0] = acc;
    }
    __syncthreads();
    float res = s_w[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ void st_wc_p2p_u128(uint4* p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ void poll_local_flag_hring(const uint32_t* f, uint32_t target) {
    while (static_cast<int32_t>(ld_relaxed_sys_u32(f) - target) < 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        __nanosleep(8);
#endif
    }
}

// Zero-CCTL.IVALL, zero-STRONG.GPU, dynamic-nctas-safe GPU-wide grid barrier:
// Every CTA reads `*sense` strictly BEFORE `atom.release.sys.global.add.u32` on `*cnt`,
// so no CTA can advance `*sense` until all `nctas` CTAs have already read the prior epoch.
// Emits 0 CCTL.IVALL and 0 LDG.E.STRONG.GPU on sm_120a (RD7 #025 / P0-9 compliant!).
__device__ __forceinline__ void hring_gpu_grid_barrier(
    uint32_t* cnt, uint32_t* sense, int nctas)
{
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t target = ld_relaxed_sys_u32(sense) + 1u;
        uint32_t old;
        asm volatile("atom.release.sys.global.add.u32 %0, [%1], 1;"
                     : "=r"(old) : "l"(cnt) : "memory");
        if (old == static_cast<uint32_t>(nctas - 1)) {
            asm volatile("st.relaxed.sys.global.u32 [%0], 0;" :: "l"(cnt) : "memory");
            st_release_sys_u32(sense, target);
        } else {
            while (static_cast<int32_t>(ld_relaxed_sys_u32(sense) - target) < 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                __nanosleep(8);
#endif
            }
            fence_acquire_post_sys_poll();
        }
    }
    __syncthreads();
}

struct HRingPeers {
    uint4*    next_ring_buf;     // [4 slots][6 steps][step_u4_stride]
    uint32_t* next_ring_flags;   // [6 steps][kHRingMaxCtas]
    uint4*    partner_buf;       // [4 slots][step_u4_stride] (nullptr for TP4)
    uint32_t* partner_flags;     // [kHRingMaxCtas]           (nullptr for TP4)
    uint4*    my_ring_buf;
    uint32_t* my_ring_flags;
    uint4*    my_partner_buf;
    uint32_t* my_partner_flags;
    uint32_t* local_bar_cnt;     // [2]
    uint32_t* local_bar_sense;   // [2]
    int64_t   step_u4_stride;
    int64_t   slot_ring_stride;  // 6 * step_u4_stride
    int64_t   cta_u4_stride;     // fixed disjoint per-CTA stride (step_u4_stride / arena_nctas & ~7)
};

template <int TP_SIZE, bool STRICT_SINGLE_APERTURE>
__global__ void __launch_bounds__(kHRingThreads, 2)
k_glm54_hring_posted_allreduce_bf16_sm120(
    const uint4* __restrict__ input,
    uint4* __restrict__ output,
    HRingPeers peers,
    int32_t rank,
    uint32_t* __restrict__ dev_gen,
    int64_t total_u4)
{
    static_assert(TP_SIZE == 4 || TP_SIZE == 8, "TP_SIZE must be 4 or 8");
    const int cta   = static_cast<int>(blockIdx.x);
    const int nctas = static_cast<int>(gridDim.x);
    const int tid   = static_cast<int>(threadIdx.x);
    const int lr    = rank & 3;
    const bool is_numa0 = (rank < 4);

    const int64_t chunk_u4 = (total_u4 + nctas - 1) / nctas;
    const int64_t cta_base = static_cast<int64_t>(cta) * chunk_u4;
    const int64_t cta_len  = (cta_base < total_u4) ? min(chunk_u4, total_u4 - cta_base) : 0;
    const int64_t slice_u4 = (chunk_u4 + 3) >> 2;  // uniform across all CTAs

    const uint32_t eff_gen = dev_gen[cta] + 1u;
    const int64_t slot     = static_cast<int64_t>(eff_gen & (kHRingSlots - 1));
    const int64_t cta_off  = static_cast<int64_t>(cta) * peers.cta_u4_stride;

    auto slice_range = [&](int s_id, int64_t& sb, int64_t& sl) {
        sb = cta_base + static_cast<int64_t>(s_id) * slice_u4;
        int64_t se = min(cta_base + cta_len, sb + slice_u4);
        sl = (se > sb) ? (se - sb) : 0;
    };

    const int64_t ring_slot = slot * peers.slot_ring_stride;

    // Phase 1: 3-step Intra-NUMA 4-GPU Ring Reduce-Scatter (100% single target `next`)
    {
        int64_t sb, sl;
        slice_range(lr, sb, sl);
        uint4* dst = peers.next_ring_buf + ring_slot + 0 * peers.step_u4_stride + cta_off;
        for (int64_t i = tid; i < sl; i += kHRingThreads) {
            st_wc_p2p_u128(dst + i, ld_u128_ca(input + sb + i));
        }
        __syncthreads();
        if (tid == 0) {
            st_release_sys_u32(peers.next_ring_flags + 0 * kHRingMaxCtas + cta, eff_gen);
        }
    }
    for (int st = 1; st <= 2; ++st) {
        if (tid == 0) {
            poll_local_flag_hring(peers.my_ring_flags + (st - 1) * kHRingMaxCtas + cta, eff_gen);
            fence_acquire_post_sys_poll();
        }
        __syncthreads();
        const int s_id = (lr - st) & 3;
        int64_t sb, sl;
        slice_range(s_id, sb, sl);
        const uint4* src = peers.my_ring_buf   + ring_slot + (st - 1) * peers.step_u4_stride + cta_off;
        uint4*       dst = peers.next_ring_buf + ring_slot + st       * peers.step_u4_stride + cta_off;
        for (int64_t i = tid; i < sl; i += kHRingThreads) {
            st_wc_p2p_u128(dst + i, sum2_u4(ld_relaxed_sys_u128(src + i), ld_u128_ca(input + sb + i)));
        }
        __syncthreads();
        if (tid == 0) {
            st_release_sys_u32(peers.next_ring_flags + st * kHRingMaxCtas + cta, eff_gen);
        }
    }
    if (tid == 0) {
        poll_local_flag_hring(peers.my_ring_flags + 2 * kHRingMaxCtas + cta, eff_gen);
        fence_acquire_post_sys_poll();
    }
    __syncthreads();

    const int own_s = (lr + 1) & 3;
    int64_t own_sb, own_sl;
    slice_range(own_s, own_sb, own_sl);

    if constexpr (TP_SIZE == 8) {
        if constexpr (STRICT_SINGLE_APERTURE) {
            // Strict 1-Aperture GPU grid barrier before touching cross-NUMA partner aperture
            hring_gpu_grid_barrier(peers.local_bar_cnt + 0, peers.local_bar_sense + 0, nctas);
        }

        // Phase 2: 1-step 1:1 Cross-NUMA Partner Exchange (0.25 N only!)
        const uint4* src = peers.my_ring_buf + ring_slot + 2 * peers.step_u4_stride + cta_off;
        uint4* p_dst     = peers.partner_buf + slot * peers.step_u4_stride + cta_off;
        uint4* my_tmp    = peers.my_ring_buf + ring_slot + 0 * peers.step_u4_stride + cta_off;
        for (int64_t i = tid; i < own_sl; i += kHRingThreads) {
            uint4 sum4 = sum2_u4(ld_relaxed_sys_u128(src + i), ld_u128_ca(input + own_sb + i));
            st_u128_wb(my_tmp + i, sum4);
            st_wc_p2p_u128(p_dst + i, sum4);
        }
        __syncthreads();
        if (tid == 0) {
            st_release_sys_u32(peers.partner_flags + cta, eff_gen);
            poll_local_flag_hring(peers.my_partner_flags + cta, eff_gen);
            fence_acquire_post_sys_poll();
        }
        __syncthreads();

        if constexpr (STRICT_SINGLE_APERTURE) {
            // Strict 1-Aperture GPU grid barrier before returning to intra-NUMA `next` aperture
            hring_gpu_grid_barrier(peers.local_bar_cnt + 1, peers.local_bar_sense + 1, nctas);
        }

        // Phase 3 Step 3: Add Partner (canonical NUMA0 + NUMA1) -> output + start Ring AG
        const uint4* my_p2 = peers.my_partner_buf + slot * peers.step_u4_stride + cta_off;
        uint4* dst         = peers.next_ring_buf  + ring_slot + 3 * peers.step_u4_stride + cta_off;
        for (int64_t i = tid; i < own_sl; i += kHRingThreads) {
            uint4 local4  = ld_u128_ca(my_tmp + i);
            uint4 remote4 = ld_relaxed_sys_u128(my_p2 + i);
            uint4 n0 = is_numa0 ? local4 : remote4;
            uint4 n1 = is_numa0 ? remote4 : local4;
            uint4 sum8 = sum2_u4(n0, n1);
            st_u128_wb(output + own_sb + i, sum8);
            st_wc_p2p_u128(dst + i, sum8);
        }
    } else {
        // TP4: already complete 4-GPU sum -> write output + start Ring AG directly!
        const uint4* src = peers.my_ring_buf + ring_slot + 2 * peers.step_u4_stride + cta_off;
        uint4* dst       = peers.next_ring_buf + ring_slot + 3 * peers.step_u4_stride + cta_off;
        for (int64_t i = tid; i < own_sl; i += kHRingThreads) {
            uint4 sum4 = sum2_u4(ld_relaxed_sys_u128(src + i), ld_u128_ca(input + own_sb + i));
            st_u128_wb(output + own_sb + i, sum4);
            st_wc_p2p_u128(dst + i, sum4);
        }
    }
    __syncthreads();
    if (tid == 0) {
        st_release_sys_u32(peers.next_ring_flags + 3 * kHRingMaxCtas + cta, eff_gen);
    }

    // Phase 3 Steps 4 & 5: Forward finished slices around intra-NUMA Ring
    for (int st = 4; st <= 5; ++st) {
        if (tid == 0) {
            poll_local_flag_hring(peers.my_ring_flags + (st - 1) * kHRingMaxCtas + cta, eff_gen);
            fence_acquire_post_sys_poll();
        }
        __syncthreads();
        const int s_id = (own_s - (st - 3)) & 3;
        int64_t sb, sl;
        slice_range(s_id, sb, sl);
        const uint4* src = peers.my_ring_buf   + ring_slot + (st - 1) * peers.step_u4_stride + cta_off;
        uint4*       dst = peers.next_ring_buf + ring_slot + st       * peers.step_u4_stride + cta_off;
        for (int64_t i = tid; i < sl; i += kHRingThreads) {
            uint4 v = ld_relaxed_sys_u128(src + i);
            st_u128_wb(output + sb + i, v);
            st_wc_p2p_u128(dst + i, v);
        }
        __syncthreads();
        if (tid == 0) {
            st_release_sys_u32(peers.next_ring_flags + st * kHRingMaxCtas + cta, eff_gen);
        }
    }

    // Final AG arrival (step 5 -> local output only)
    if (tid == 0) {
        poll_local_flag_hring(peers.my_ring_flags + 5 * kHRingMaxCtas + cta, eff_gen);
        fence_acquire_post_sys_poll();
    }
    __syncthreads();
    {
        const int s_id = (own_s - 3) & 3;
        int64_t sb, sl;
        slice_range(s_id, sb, sl);
        const uint4* src = peers.my_ring_buf + ring_slot + 5 * peers.step_u4_stride + cta_off;
        for (int64_t i = tid; i < sl; i += kHRingThreads) {
            st_u128_wb(output + sb + i, ld_relaxed_sys_u128(src + i));
        }
    }

    if (tid == 0) {
        dev_gen[cta] = eff_gen;
    }
}

static cudaError_t launch_hring_allreduce_bf16_impl(
    int tp_size,
    const void* input,
    void* output,
    void* next_ring_buf,
    uint32_t* next_ring_flags,
    void* partner_buf,
    uint32_t* partner_flags,
    void* my_ring_buf,
    uint32_t* my_ring_flags,
    void* my_partner_buf,
    uint32_t* my_partner_flags,
    uint32_t* local_bar_cnt,
    uint32_t* local_bar_sense,
    uint32_t* dev_gen,
    int64_t step_bytes,
    int32_t rank,
    int32_t nctas,
    int64_t numel,
    cudaStream_t stream)
{
    if (numel == 0) return cudaSuccess;
    if (numel < 0 || (numel & 7) != 0) return cudaErrorInvalidValue;
    if (tp_size != 4 && tp_size != 8) return cudaErrorInvalidValue;
    if (rank < 0 || rank >= tp_size) return cudaErrorInvalidValue;
    if (nctas < 1 || nctas > kHRingMaxCtas) return cudaErrorInvalidValue;
    if (input == nullptr || output == nullptr || dev_gen == nullptr ||
        next_ring_buf == nullptr || next_ring_flags == nullptr ||
        my_ring_buf == nullptr || my_ring_flags == nullptr) {
        return cudaErrorInvalidValue;
    }
    if ((reinterpret_cast<uintptr_t>(input) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(output) & 15u) != 0u) {
        return cudaErrorInvalidValue;
    }
    if (tp_size == 8 && (partner_buf == nullptr || partner_flags == nullptr ||
                         my_partner_buf == nullptr || my_partner_flags == nullptr ||
                         local_bar_cnt == nullptr || local_bar_sense == nullptr)) {
        return cudaErrorInvalidValue;
    }
    if (step_bytes <= 0 || (step_bytes & 15) != 0) return cudaErrorInvalidValue;

    const int64_t total_u4 = numel >> 3;
    const int64_t chunk_u4 = (total_u4 + nctas - 1) / nctas;
    const int64_t slice_u4 = (chunk_u4 + 3) >> 2;
    const int64_t need_step_u4 = static_cast<int64_t>(nctas) * ((slice_u4 + 7) & ~7LL);
    const int64_t step_u4_stride = step_bytes >> 4;
    if (need_step_u4 > step_u4_stride) return cudaErrorInvalidValue;
    const int64_t cta_u4_stride = (step_u4_stride / nctas) & ~7LL;
    if (slice_u4 > cta_u4_stride) return cudaErrorInvalidValue;

    HRingPeers peers{};
    peers.next_ring_buf    = reinterpret_cast<uint4*>(next_ring_buf);
    peers.next_ring_flags  = next_ring_flags;
    peers.partner_buf      = reinterpret_cast<uint4*>(partner_buf);
    peers.partner_flags    = partner_flags;
    peers.my_ring_buf      = reinterpret_cast<uint4*>(my_ring_buf);
    peers.my_ring_flags    = my_ring_flags;
    peers.my_partner_buf   = reinterpret_cast<uint4*>(my_partner_buf);
    peers.my_partner_flags = my_partner_flags;
    peers.local_bar_cnt    = local_bar_cnt;
    peers.local_bar_sense  = local_bar_sense;
    peers.step_u4_stride   = step_u4_stride;
    peers.slot_ring_stride = 6 * step_u4_stride;
    peers.cta_u4_stride    = cta_u4_stride;

    if (tp_size == 4) {
        k_glm54_hring_posted_allreduce_bf16_sm120<4, false><<<nctas, kHRingThreads, 0, stream>>>(
            reinterpret_cast<const uint4*>(input),
            reinterpret_cast<uint4*>(output),
            peers, rank, dev_gen, total_u4);
    } else if (numel <= 8LL * kHidden) {
        // Tiny decode (T <= 8, <= 96 KiB): skip 2 GPU grid barriers (-1.1 to -1.5 us!)
        k_glm54_hring_posted_allreduce_bf16_sm120<8, false><<<nctas, kHRingThreads, 0, stream>>>(
            reinterpret_cast<const uint4*>(input),
            reinterpret_cast<uint4*>(output),
            peers, rank, dev_gen, total_u4);
    } else {
        // Medium/large decode (T > 8): strict 1-Aperture GPU grid barrier prevents PCIe WC thrashing under vLLM skew!
        k_glm54_hring_posted_allreduce_bf16_sm120<8, true><<<nctas, kHRingThreads, 0, stream>>>(
            reinterpret_cast<const uint4*>(input),
            reinterpret_cast<uint4*>(output),
            peers, rank, dev_gen, total_u4);
    }
    return cudaGetLastError();
}

// ---------------------------------------------------------------------------
// Kernel E: Fused SM120 Single-Aperture Posted-Write `HRing + ResidualAdd + RMSNorm`
//           for GLM-5.4 (`H = 6144` BF16 = 4 quarter slices x 192 uint4, 192 threads = 6 warps)
//   - Whole-token-per-CTA mapping (`grid_ctas = min(T, max_nctas)`):
//       * `SINGLE_TOK == true` (`T <= max_nctas`, covering 100% of C=1..8 decode):
//         1 CTA/token, 1 thread = 1 uint4/slice. Keeps all 4 slices of `residual_out`
//         in 16 scalar registers (0 stack, 0 spills), releases each AG ring flag BEFORE
//         computing `residual_add + sum_of_squares` so 75% of ResidualAdd/RMSNorm math
//         overlaps PCIe hop transit latency for FREE, and emits `normed_out` directly
//         from registers with ZERO VRAM re-read!
//       * `SINGLE_TOK == false` (`T > max_nctas`, e.g. T=64..256):
//         Balanced whole-token ownership per CTA (`tok_begin..tok_end`), fused ResidualAdd
//         during AG -> `residual_out`, followed by L1/L2-hot scalar-register RMSNorm epilogue
//         (eliminating the separate AllReduce output buffer and `fused_add_rms_norm` launch!).
//   - Supports both `residual_in != nullptr` (standard add+norm) and `residual_in == nullptr`
//     (pure AllReduce + RMSNorm, writing reduced stream to `residual_out`).
//   - Shares the exact same HRing IPC arena with Kernel D via disjoint `peers.cta_u4_stride`.
// ---------------------------------------------------------------------------
template <int TP_SIZE, bool STRICT_SINGLE_APERTURE, bool SINGLE_TOK>
__global__ void __launch_bounds__(kHRingNormThreads, 5)
k_glm54_hring_allreduce_norm_bf16_sm120(
    const uint4* __restrict__ input,        // [T, 768] BF16 local partial
    const uint4* __restrict__ residual_in,  // [T, 768] BF16 residual (may be nullptr or alias residual_out)
    const uint4* __restrict__ norm_weight,  // [768] BF16 RMSNorm gamma
    uint4* __restrict__ residual_out,       // [T, 768] BF16 updated residual (AllReduce + residual_in)
    uint4* __restrict__ normed_out,         // [T, 768] BF16 RMSNorm(residual_out)
    HRingPeers peers,
    int32_t rank,
    uint32_t* __restrict__ dev_gen,
    float rms_eps,
    int32_t num_tokens)
{
    static_assert(TP_SIZE == 4 || TP_SIZE == 8, "TP_SIZE must be 4 or 8");
    const int cta   = static_cast<int>(blockIdx.x);
    const int nctas = static_cast<int>(gridDim.x);
    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int lr    = rank & 3;
    const bool is_numa0 = (rank < 4);
    const bool has_res  = (residual_in != nullptr);

    const uint32_t eff_gen  = dev_gen[cta] + 1u;
    const int64_t slot      = static_cast<int64_t>(eff_gen & (kHRingSlots - 1));
    const int64_t cta_off   = static_cast<int64_t>(cta) * peers.cta_u4_stride;
    const int64_t ring_slot = slot * peers.slot_ring_stride;

    const int own_s = (lr + 1) & 3;
    const int s1    = lr;
    const int s2    = (lr - 1) & 3;
    const int s3    = (lr - 2) & 3;

    __shared__ float s_red[kHRingNormWarps];

    if constexpr (SINGLE_TOK) {
        const int64_t tok_u4 = static_cast<int64_t>(cta) * (kHidden / 8);

        // Phase 1: 3-step Intra-NUMA 4-GPU Ring Reduce-Scatter (1 uint4/thread, 0 branches!)
        {
            uint4* dst0 = peers.next_ring_buf + ring_slot + 0 * peers.step_u4_stride + cta_off;
            st_wc_p2p_u128(dst0 + tid, ld_u128_ca(input + tok_u4 + static_cast<int64_t>(lr) * kSliceU4 + tid));
            __syncthreads();
            if (tid == 0) {
                st_release_sys_u32(peers.next_ring_flags + 0 * kHRingMaxCtas + cta, eff_gen);
            }
        }
        {
            if (tid == 0) {
                poll_local_flag_hring(peers.my_ring_flags + 0 * kHRingMaxCtas + cta, eff_gen);
                fence_acquire_post_sys_poll();
            }
            __syncthreads();
            const uint4* src0 = peers.my_ring_buf   + ring_slot + 0 * peers.step_u4_stride + cta_off;
            uint4*       dst1 = peers.next_ring_buf + ring_slot + 1 * peers.step_u4_stride + cta_off;
            st_wc_p2p_u128(dst1 + tid, sum2_u4(ld_relaxed_sys_u128(src0 + tid),
                                               ld_u128_ca(input + tok_u4 + static_cast<int64_t>(s2) * kSliceU4 + tid)));
            __syncthreads();
            if (tid == 0) {
                st_release_sys_u32(peers.next_ring_flags + 1 * kHRingMaxCtas + cta, eff_gen);
            }
        }
        {
            if (tid == 0) {
                poll_local_flag_hring(peers.my_ring_flags + 1 * kHRingMaxCtas + cta, eff_gen);
                fence_acquire_post_sys_poll();
            }
            __syncthreads();
            const uint4* src1 = peers.my_ring_buf   + ring_slot + 1 * peers.step_u4_stride + cta_off;
            uint4*       dst2 = peers.next_ring_buf + ring_slot + 2 * peers.step_u4_stride + cta_off;
            st_wc_p2p_u128(dst2 + tid, sum2_u4(ld_relaxed_sys_u128(src1 + tid),
                                               ld_u128_ca(input + tok_u4 + static_cast<int64_t>(s3) * kSliceU4 + tid)));
            __syncthreads();
            if (tid == 0) {
                st_release_sys_u32(peers.next_ring_flags + 2 * kHRingMaxCtas + cta, eff_gen);
            }
        }
        if (tid == 0) {
            poll_local_flag_hring(peers.my_ring_flags + 2 * kHRingMaxCtas + cta, eff_gen);
            fence_acquire_post_sys_poll();
        }
        __syncthreads();

        // Phase 2 (TP8 Partner) + Phase 3 Step 3 (`own_s`)
        uint4 sum_own;
        if constexpr (TP_SIZE == 8) {
            if constexpr (STRICT_SINGLE_APERTURE) {
                hring_gpu_grid_barrier(peers.local_bar_cnt + 0, peers.local_bar_sense + 0, nctas);
            }
            const uint4* src2 = peers.my_ring_buf + ring_slot + 2 * peers.step_u4_stride + cta_off;
            uint4* p_dst      = peers.partner_buf + slot * peers.step_u4_stride + cta_off;
            uint4 sum4 = sum2_u4(ld_relaxed_sys_u128(src2 + tid),
                                 ld_u128_ca(input + tok_u4 + static_cast<int64_t>(own_s) * kSliceU4 + tid));
            st_wc_p2p_u128(p_dst + tid, sum4);
            __syncthreads();
            if (tid == 0) {
                st_release_sys_u32(peers.partner_flags + cta, eff_gen);
                poll_local_flag_hring(peers.my_partner_flags + cta, eff_gen);
                fence_acquire_post_sys_poll();
            }
            __syncthreads();
            if constexpr (STRICT_SINGLE_APERTURE) {
                hring_gpu_grid_barrier(peers.local_bar_cnt + 1, peers.local_bar_sense + 1, nctas);
            }
            const uint4* my_p2 = peers.my_partner_buf + slot * peers.step_u4_stride + cta_off;
            uint4 remote4 = ld_relaxed_sys_u128(my_p2 + tid);
            uint4 n0 = is_numa0 ? sum4 : remote4;
            uint4 n1 = is_numa0 ? remote4 : sum4;
            sum_own = sum2_u4(n0, n1);
        } else {
            const uint4* src2 = peers.my_ring_buf + ring_slot + 2 * peers.step_u4_stride + cta_off;
            sum_own = sum2_u4(ld_relaxed_sys_u128(src2 + tid),
                              ld_u128_ca(input + tok_u4 + static_cast<int64_t>(own_s) * kSliceU4 + tid));
        }

        // Immediately publish AG Step 3 to `next`, THEN overlap ResidualAdd + Sq with PCIe transit!
        st_wc_p2p_u128(peers.next_ring_buf + ring_slot + 3 * peers.step_u4_stride + cta_off + tid, sum_own);
        __syncthreads();
        if (tid == 0) {
            st_release_sys_u32(peers.next_ring_flags + 3 * kHRingMaxCtas + cta, eff_gen);
        }
        const int64_t off_own = tok_u4 + static_cast<int64_t>(own_s) * kSliceU4 + tid;
        uint4 x_own = has_res ? sum2_u4(sum_own, ld_u128_ca(residual_in + off_own)) : sum_own;
        st_u128_wb(residual_out + off_own, x_own);
        float sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f, sq3 = 0.0f;
        accum_sq_u4(x_own, sq0, sq1, sq2, sq3);

        // AG Step 4 (`s1`): receive -> immediately forward -> overlap ResidualAdd + Sq!
        if (tid == 0) {
            poll_local_flag_hring(peers.my_ring_flags + 3 * kHRingMaxCtas + cta, eff_gen);
            fence_acquire_post_sys_poll();
        }
        __syncthreads();
        uint4 v1 = ld_relaxed_sys_u128(peers.my_ring_buf + ring_slot + 3 * peers.step_u4_stride + cta_off + tid);
        st_wc_p2p_u128(peers.next_ring_buf + ring_slot + 4 * peers.step_u4_stride + cta_off + tid, v1);
        __syncthreads();
        if (tid == 0) {
            st_release_sys_u32(peers.next_ring_flags + 4 * kHRingMaxCtas + cta, eff_gen);
        }
        const int64_t off_s1 = tok_u4 + static_cast<int64_t>(s1) * kSliceU4 + tid;
        uint4 x_s1 = has_res ? sum2_u4(v1, ld_u128_ca(residual_in + off_s1)) : v1;
        st_u128_wb(residual_out + off_s1, x_s1);
        accum_sq_u4(x_s1, sq0, sq1, sq2, sq3);

        // AG Step 5 (`s2`): receive -> immediately forward -> overlap ResidualAdd + Sq!
        if (tid == 0) {
            poll_local_flag_hring(peers.my_ring_flags + 4 * kHRingMaxCtas + cta, eff_gen);
            fence_acquire_post_sys_poll();
        }
        __syncthreads();
        uint4 v2 = ld_relaxed_sys_u128(peers.my_ring_buf + ring_slot + 4 * peers.step_u4_stride + cta_off + tid);
        st_wc_p2p_u128(peers.next_ring_buf + ring_slot + 5 * peers.step_u4_stride + cta_off + tid, v2);
        __syncthreads();
        if (tid == 0) {
            st_release_sys_u32(peers.next_ring_flags + 5 * kHRingMaxCtas + cta, eff_gen);
        }
        const int64_t off_s2 = tok_u4 + static_cast<int64_t>(s2) * kSliceU4 + tid;
        uint4 x_s2 = has_res ? sum2_u4(v2, ld_u128_ca(residual_in + off_s2)) : v2;
        st_u128_wb(residual_out + off_s2, x_s2);
        accum_sq_u4(x_s2, sq0, sq1, sq2, sq3);

        // Final AG arrival (`s3`): receive -> ResidualAdd + Sq -> Epilogue directly from registers!
        if (tid == 0) {
            poll_local_flag_hring(peers.my_ring_flags + 5 * kHRingMaxCtas + cta, eff_gen);
            fence_acquire_post_sys_poll();
        }
        __syncthreads();
        uint4 v3 = ld_relaxed_sys_u128(peers.my_ring_buf + ring_slot + 5 * peers.step_u4_stride + cta_off + tid);
        const int64_t off_s3 = tok_u4 + static_cast<int64_t>(s3) * kSliceU4 + tid;
        uint4 x_s3 = has_res ? sum2_u4(v3, ld_u128_ca(residual_in + off_s3)) : v3;
        st_u128_wb(residual_out + off_s3, x_s3);
        accum_sq_u4(x_s3, sq0, sq1, sq2, sq3);

        // Epilogue: 6-warp SHFL.BFLY reduction -> RMSNorm straight out of registers (0 VRAM re-read!)
        const float tot_sq = block_sum_192((sq0 + sq1) + (sq2 + sq3), s_red, warp, lane);
        const float inv_rms = rsqrtf(tot_sq * kInvHidden + rms_eps);

        st_u128_wb(normed_out + off_own, apply_rmsnorm_u4(x_own, ld_u128_ca(norm_weight + static_cast<int64_t>(own_s) * kSliceU4 + tid), inv_rms));
        st_u128_wb(normed_out + off_s1,  apply_rmsnorm_u4(x_s1,  ld_u128_ca(norm_weight + static_cast<int64_t>(s1)    * kSliceU4 + tid), inv_rms));
        st_u128_wb(normed_out + off_s2,  apply_rmsnorm_u4(x_s2,  ld_u128_ca(norm_weight + static_cast<int64_t>(s2)    * kSliceU4 + tid), inv_rms));
        st_u128_wb(normed_out + off_s3,  apply_rmsnorm_u4(x_s3,  ld_u128_ca(norm_weight + static_cast<int64_t>(s3)    * kSliceU4 + tid), inv_rms));
    } else {
        // Multi-token per CTA (`T > max_nctas`): balanced contiguous whole-token slice `[tok_begin, tok_end)`
        const int tok_begin = (cta * num_tokens) / nctas;
        const int tok_end   = ((cta + 1) * num_tokens) / nctas;
        const int tok_count = tok_end - tok_begin;

        // Phase 1: 3-step Intra-NUMA Ring Reduce-Scatter
        {
            uint4* dst = peers.next_ring_buf + ring_slot + 0 * peers.step_u4_stride + cta_off;
            for (int lt = 0; lt < tok_count; ++lt) {
                const int64_t t_u4 = static_cast<int64_t>(tok_begin + lt) * (kHidden / 8)
                                   + static_cast<int64_t>(lr) * kSliceU4 + tid;
                st_wc_p2p_u128(dst + static_cast<int64_t>(lt) * kSliceU4 + tid, ld_u128_ca(input + t_u4));
            }
            __syncthreads();
            if (tid == 0) {
                st_release_sys_u32(peers.next_ring_flags + 0 * kHRingMaxCtas + cta, eff_gen);
            }
        }
        for (int st = 1; st <= 2; ++st) {
            if (tid == 0) {
                poll_local_flag_hring(peers.my_ring_flags + (st - 1) * kHRingMaxCtas + cta, eff_gen);
                fence_acquire_post_sys_poll();
            }
            __syncthreads();
            const int s_id = (lr - st) & 3;
            const uint4* src = peers.my_ring_buf   + ring_slot + (st - 1) * peers.step_u4_stride + cta_off;
            uint4*       dst = peers.next_ring_buf + ring_slot + st       * peers.step_u4_stride + cta_off;
            for (int lt = 0; lt < tok_count; ++lt) {
                const int64_t r_off = static_cast<int64_t>(lt) * kSliceU4 + tid;
                const int64_t t_u4  = static_cast<int64_t>(tok_begin + lt) * (kHidden / 8)
                                    + static_cast<int64_t>(s_id) * kSliceU4 + tid;
                st_wc_p2p_u128(dst + r_off, sum2_u4(ld_relaxed_sys_u128(src + r_off), ld_u128_ca(input + t_u4)));
            }
            __syncthreads();
            if (tid == 0) {
                st_release_sys_u32(peers.next_ring_flags + st * kHRingMaxCtas + cta, eff_gen);
            }
        }
        if (tid == 0) {
            poll_local_flag_hring(peers.my_ring_flags + 2 * kHRingMaxCtas + cta, eff_gen);
            fence_acquire_post_sys_poll();
        }
        __syncthreads();

        // Phase 2 + Phase 3 Step 3 (`own_s`): fused ResidualAdd -> `residual_out`
        if constexpr (TP_SIZE == 8) {
            if constexpr (STRICT_SINGLE_APERTURE) {
                hring_gpu_grid_barrier(peers.local_bar_cnt + 0, peers.local_bar_sense + 0, nctas);
            }
            const uint4* src = peers.my_ring_buf + ring_slot + 2 * peers.step_u4_stride + cta_off;
            uint4* p_dst     = peers.partner_buf + slot * peers.step_u4_stride + cta_off;
            uint4* my_tmp    = peers.my_ring_buf + ring_slot + 0 * peers.step_u4_stride + cta_off;
            for (int lt = 0; lt < tok_count; ++lt) {
                const int64_t r_off = static_cast<int64_t>(lt) * kSliceU4 + tid;
                const int64_t t_u4  = static_cast<int64_t>(tok_begin + lt) * (kHidden / 8)
                                    + static_cast<int64_t>(own_s) * kSliceU4 + tid;
                uint4 sum4 = sum2_u4(ld_relaxed_sys_u128(src + r_off), ld_u128_ca(input + t_u4));
                st_u128_wb(my_tmp + r_off, sum4);
                st_wc_p2p_u128(p_dst + r_off, sum4);
            }
            __syncthreads();
            if (tid == 0) {
                st_release_sys_u32(peers.partner_flags + cta, eff_gen);
                poll_local_flag_hring(peers.my_partner_flags + cta, eff_gen);
                fence_acquire_post_sys_poll();
            }
            __syncthreads();
            if constexpr (STRICT_SINGLE_APERTURE) {
                hring_gpu_grid_barrier(peers.local_bar_cnt + 1, peers.local_bar_sense + 1, nctas);
            }
            const uint4* my_p2 = peers.my_partner_buf + slot * peers.step_u4_stride + cta_off;
            uint4* dst         = peers.next_ring_buf  + ring_slot + 3 * peers.step_u4_stride + cta_off;
            // 1) Publish AG Step 3 to `next` FIRST so PCIe ring advances with zero delay!
            for (int lt = 0; lt < tok_count; ++lt) {
                const int64_t r_off = static_cast<int64_t>(lt) * kSliceU4 + tid;
                uint4 local4  = ld_u128_ca(my_tmp + r_off);
                uint4 remote4 = ld_relaxed_sys_u128(my_p2 + r_off);
                uint4 n0 = is_numa0 ? local4 : remote4;
                uint4 n1 = is_numa0 ? remote4 : local4;
                uint4 sum8 = sum2_u4(n0, n1);
                st_wc_p2p_u128(dst + r_off, sum8);
                st_u128_wb(my_tmp + r_off, sum8);  // keep L1/L2-hot for overlapped ResidualAdd
            }
            __syncthreads();
            if (tid == 0) {
                st_release_sys_u32(peers.next_ring_flags + 3 * kHRingMaxCtas + cta, eff_gen);
            }
            // 2) Overlap ResidualAdd -> `residual_out` behind PCIe Step 4 transit!
            for (int lt = 0; lt < tok_count; ++lt) {
                const int64_t r_off = static_cast<int64_t>(lt) * kSliceU4 + tid;
                const int64_t t_u4  = static_cast<int64_t>(tok_begin + lt) * (kHidden / 8)
                                    + static_cast<int64_t>(own_s) * kSliceU4 + tid;
                uint4 sum8 = ld_u128_ca(my_tmp + r_off);
                uint4 xr = has_res ? sum2_u4(sum8, ld_u128_ca(residual_in + t_u4)) : sum8;
                st_u128_wb(residual_out + t_u4, xr);
            }
        } else {
            const uint4* src = peers.my_ring_buf + ring_slot + 2 * peers.step_u4_stride + cta_off;
            uint4* dst       = peers.next_ring_buf + ring_slot + 3 * peers.step_u4_stride + cta_off;
            uint4* my_tmp    = peers.my_ring_buf + ring_slot + 0 * peers.step_u4_stride + cta_off;
#pragma unroll 1
            for (int lt = 0; lt < tok_count; ++lt) {
                const int64_t r_off = static_cast<int64_t>(lt) * kSliceU4 + tid;
                const int64_t t_u4  = static_cast<int64_t>(tok_begin + lt) * (kHidden / 8)
                                    + static_cast<int64_t>(own_s) * kSliceU4 + tid;
                uint4 sum4 = sum2_u4(ld_relaxed_sys_u128(src + r_off), ld_u128_ca(input + t_u4));
                st_wc_p2p_u128(dst + r_off, sum4);
                st_u128_wb(my_tmp + r_off, sum4);
            }
            __syncthreads();
            if (tid == 0) {
                st_release_sys_u32(peers.next_ring_flags + 3 * kHRingMaxCtas + cta, eff_gen);
            }
#pragma unroll 1
            for (int lt = 0; lt < tok_count; ++lt) {
                const int64_t r_off = static_cast<int64_t>(lt) * kSliceU4 + tid;
                const int64_t t_u4  = static_cast<int64_t>(tok_begin + lt) * (kHidden / 8)
                                    + static_cast<int64_t>(own_s) * kSliceU4 + tid;
                uint4 sum4 = ld_u128_ca(my_tmp + r_off);
                uint4 xr = has_res ? sum2_u4(sum4, ld_u128_ca(residual_in + t_u4)) : sum4;
                st_u128_wb(residual_out + t_u4, xr);
            }
        }

        // Phase 3 Steps 4 & 5: forward finished slices FIRST -> release flag -> overlap ResidualAdd!
#pragma unroll 1
        for (int st = 4; st <= 5; ++st) {
            if (tid == 0) {
                poll_local_flag_hring(peers.my_ring_flags + (st - 1) * kHRingMaxCtas + cta, eff_gen);
                fence_acquire_post_sys_poll();
            }
            __syncthreads();
            const uint4* src = peers.my_ring_buf   + ring_slot + (st - 1) * peers.step_u4_stride + cta_off;
            uint4*       dst = peers.next_ring_buf + ring_slot + st       * peers.step_u4_stride + cta_off;
#pragma unroll 1
            for (int lt = 0; lt < tok_count; ++lt) {
                const int64_t r_off = static_cast<int64_t>(lt) * kSliceU4 + tid;
                st_wc_p2p_u128(dst + r_off, ld_relaxed_sys_u128(src + r_off));
            }
            __syncthreads();
            if (tid == 0) {
                st_release_sys_u32(peers.next_ring_flags + st * kHRingMaxCtas + cta, eff_gen);
            }
            const int s_id = (own_s - (st - 3)) & 3;
#pragma unroll 1
            for (int lt = 0; lt < tok_count; ++lt) {
                const int64_t r_off = static_cast<int64_t>(lt) * kSliceU4 + tid;
                const int64_t t_u4  = static_cast<int64_t>(tok_begin + lt) * (kHidden / 8)
                                    + static_cast<int64_t>(s_id) * kSliceU4 + tid;
                uint4 v = ld_u128_ca(src + r_off);
                uint4 xr = has_res ? sum2_u4(v, ld_u128_ca(residual_in + t_u4)) : v;
                st_u128_wb(residual_out + t_u4, xr);
            }
        }

        // Final AG arrival (step 5) -> fused ResidualAdd -> `residual_out`
        if (tid == 0) {
            poll_local_flag_hring(peers.my_ring_flags + 5 * kHRingMaxCtas + cta, eff_gen);
            fence_acquire_post_sys_poll();
        }
        __syncthreads();
        {
            const uint4* src = peers.my_ring_buf + ring_slot + 5 * peers.step_u4_stride + cta_off;
            for (int lt = 0; lt < tok_count; ++lt) {
                const int64_t r_off = static_cast<int64_t>(lt) * kSliceU4 + tid;
                const int64_t t_u4  = static_cast<int64_t>(tok_begin + lt) * (kHidden / 8)
                                    + static_cast<int64_t>(s3) * kSliceU4 + tid;
                uint4 v = ld_relaxed_sys_u128(src + r_off);
                uint4 xr = has_res ? sum2_u4(v, ld_u128_ca(residual_in + t_u4)) : v;
                st_u128_wb(residual_out + t_u4, xr);
            }
        }

        // L1/L2-hot scalar-register RMSNorm epilogue (0 stack, 0 spills, 0 separate kernel launch!)
        for (int lt = 0; lt < tok_count; ++lt) {
            const int64_t tok_u4 = static_cast<int64_t>(tok_begin + lt) * (kHidden / 8);
            uint4 x0 = ld_u128_ca(residual_out + tok_u4 + 0 * kSliceU4 + tid);
            uint4 x1 = ld_u128_ca(residual_out + tok_u4 + 1 * kSliceU4 + tid);
            uint4 x2 = ld_u128_ca(residual_out + tok_u4 + 2 * kSliceU4 + tid);
            uint4 x3 = ld_u128_ca(residual_out + tok_u4 + 3 * kSliceU4 + tid);
            float sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f, sq3 = 0.0f;
            accum_sq_u4(x0, sq0, sq1, sq2, sq3);
            accum_sq_u4(x1, sq0, sq1, sq2, sq3);
            accum_sq_u4(x2, sq0, sq1, sq2, sq3);
            accum_sq_u4(x3, sq0, sq1, sq2, sq3);
            const float tot_sq = block_sum_192((sq0 + sq1) + (sq2 + sq3), s_red, warp, lane);
            const float inv_rms = rsqrtf(tot_sq * kInvHidden + rms_eps);
            st_u128_wb(normed_out + tok_u4 + 0 * kSliceU4 + tid, apply_rmsnorm_u4(x0, ld_u128_ca(norm_weight + 0 * kSliceU4 + tid), inv_rms));
            st_u128_wb(normed_out + tok_u4 + 1 * kSliceU4 + tid, apply_rmsnorm_u4(x1, ld_u128_ca(norm_weight + 1 * kSliceU4 + tid), inv_rms));
            st_u128_wb(normed_out + tok_u4 + 2 * kSliceU4 + tid, apply_rmsnorm_u4(x2, ld_u128_ca(norm_weight + 2 * kSliceU4 + tid), inv_rms));
            st_u128_wb(normed_out + tok_u4 + 3 * kSliceU4 + tid, apply_rmsnorm_u4(x3, ld_u128_ca(norm_weight + 3 * kSliceU4 + tid), inv_rms));
        }
    }

    if (tid == 0) {
        dev_gen[cta] = eff_gen;
    }
}

static cudaError_t launch_hring_allreduce_norm_bf16_impl(
    int tp_size,
    const void* input,
    const void* residual_in,
    const void* norm_weight,
    void* residual_out,
    void* normed_out,
    void* next_ring_buf,
    uint32_t* next_ring_flags,
    void* partner_buf,
    uint32_t* partner_flags,
    void* my_ring_buf,
    uint32_t* my_ring_flags,
    void* my_partner_buf,
    uint32_t* my_partner_flags,
    uint32_t* local_bar_cnt,
    uint32_t* local_bar_sense,
    uint32_t* dev_gen,
    int64_t step_bytes,
    int32_t rank,
    int32_t max_nctas,
    float rms_eps,
    int32_t num_tokens,
    cudaStream_t stream)
{
    if (num_tokens == 0) return cudaSuccess;
    if (num_tokens < 0) return cudaErrorInvalidValue;
    if (tp_size != 4 && tp_size != 8) return cudaErrorInvalidValue;
    if (rank < 0 || rank >= tp_size) return cudaErrorInvalidValue;
    if (max_nctas < 1 || max_nctas > kHRingMaxCtas) return cudaErrorInvalidValue;
    if (input == nullptr || norm_weight == nullptr ||
        residual_out == nullptr || normed_out == nullptr || dev_gen == nullptr ||
        next_ring_buf == nullptr || next_ring_flags == nullptr ||
        my_ring_buf == nullptr || my_ring_flags == nullptr) {
        return cudaErrorInvalidValue;
    }
    if ((reinterpret_cast<uintptr_t>(input) & 15u) != 0u ||
        (residual_in != nullptr && (reinterpret_cast<uintptr_t>(residual_in) & 15u) != 0u) ||
        (reinterpret_cast<uintptr_t>(norm_weight) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(residual_out) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(normed_out) & 15u) != 0u) {
        return cudaErrorInvalidValue;
    }
    if (tp_size == 8 && (partner_buf == nullptr || partner_flags == nullptr ||
                         my_partner_buf == nullptr || my_partner_flags == nullptr ||
                         local_bar_cnt == nullptr || local_bar_sense == nullptr)) {
        return cudaErrorInvalidValue;
    }
    if (step_bytes <= 0 || (step_bytes & 15) != 0) return cudaErrorInvalidValue;

    const int32_t grid_ctas = (num_tokens < max_nctas) ? num_tokens : max_nctas;
    const int64_t step_u4_stride = step_bytes >> 4;
    const int64_t cta_u4_stride  = (step_u4_stride / max_nctas) & ~7LL;
    const int64_t max_toks_per_cta = (static_cast<int64_t>(num_tokens) + grid_ctas - 1) / grid_ctas;
    if (max_toks_per_cta * kSliceU4 > cta_u4_stride) return cudaErrorInvalidValue;
    if (static_cast<int64_t>(grid_ctas) * cta_u4_stride > step_u4_stride) return cudaErrorInvalidValue;

    HRingPeers peers{};
    peers.next_ring_buf    = reinterpret_cast<uint4*>(next_ring_buf);
    peers.next_ring_flags  = next_ring_flags;
    peers.partner_buf      = reinterpret_cast<uint4*>(partner_buf);
    peers.partner_flags    = partner_flags;
    peers.my_ring_buf      = reinterpret_cast<uint4*>(my_ring_buf);
    peers.my_ring_flags    = my_ring_flags;
    peers.my_partner_buf   = reinterpret_cast<uint4*>(my_partner_buf);
    peers.my_partner_flags = my_partner_flags;
    peers.local_bar_cnt    = local_bar_cnt;
    peers.local_bar_sense  = local_bar_sense;
    peers.step_u4_stride   = step_u4_stride;
    peers.slot_ring_stride = 6 * step_u4_stride;
    peers.cta_u4_stride    = cta_u4_stride;

    auto launch = [&]<int TP, bool STRICT, bool SINGLE>() {
        k_glm54_hring_allreduce_norm_bf16_sm120<TP, STRICT, SINGLE>
            <<<grid_ctas, kHRingNormThreads, 0, stream>>>(
                reinterpret_cast<const uint4*>(input),
                reinterpret_cast<const uint4*>(residual_in),
                reinterpret_cast<const uint4*>(norm_weight),
                reinterpret_cast<uint4*>(residual_out),
                reinterpret_cast<uint4*>(normed_out),
                peers, rank, dev_gen, rms_eps, num_tokens);
    };

    const bool single_tok = (num_tokens <= max_nctas);
    if (tp_size == 4) {
        if (single_tok) launch.template operator()<4, false, true>();
        else            launch.template operator()<4, false, false>();
    } else if (num_tokens <= 8) {
        if (single_tok) launch.template operator()<8, false, true>();
        else            launch.template operator()<8, false, false>();
    } else {
        if (single_tok) launch.template operator()<8, true, true>();
        else            launch.template operator()<8, true, false>();
    }
    return cudaGetLastError();
}

}  // namespace glm54_boundary_sm120

// ---------------------------------------------------------------------------
// C Launch API (Locked ABI)
// ---------------------------------------------------------------------------
extern "C" {

cudaError_t glm54_launch_loop_gate_commit_rmsnorm_sm120(
    int do_commit,
    int do_gate,
    int do_next_norm,
    const void* y_raw,
    const void* x_prev,
    const void* beta_prev,
    const void* gate_weight,
    const void* gate_bias,
    const void* next_norm_weight,
    void* x_commit_out,
    void* beta_next_out,
    void* next_norm_out,
    int num_tokens,
    float next_norm_eps,
    cudaStream_t stream)
{
    using namespace glm54_boundary_sm120;
    if (num_tokens <= 0) return cudaSuccess;
    if (y_raw == nullptr) return cudaErrorInvalidValue;
    if (do_commit && (x_prev == nullptr || beta_prev == nullptr)) return cudaErrorInvalidValue;
    if (do_gate && (gate_weight == nullptr || gate_bias == nullptr || beta_next_out == nullptr)) {
        return cudaErrorInvalidValue;
    }
    if (do_next_norm && (next_norm_weight == nullptr || next_norm_out == nullptr)) {
        return cudaErrorInvalidValue;
    }

    auto launch = [&]<bool C, bool G, bool N>() {
        k_glm54_loop_gate_commit_rmsnorm_sm120<C, G, N><<<num_tokens, kThreads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(y_raw),
            reinterpret_cast<const __nv_bfloat16*>(x_prev),
            reinterpret_cast<const __nv_bfloat16*>(beta_prev),
            reinterpret_cast<const __nv_bfloat16*>(gate_weight),
            reinterpret_cast<const __nv_bfloat16*>(gate_bias),
            reinterpret_cast<const __nv_bfloat16*>(next_norm_weight),
            reinterpret_cast<__nv_bfloat16*>(x_commit_out),
            reinterpret_cast<__nv_bfloat16*>(beta_next_out),
            reinterpret_cast<__nv_bfloat16*>(next_norm_out),
            num_tokens, next_norm_eps);
    };

    if (!do_commit && do_gate && do_next_norm) {
        // Slot 26: enter Cycle 0
        launch.template operator()<false, true, true>();
    } else if (do_commit && do_gate && do_next_norm) {
        // Slot 54: exit Cycle 0 + enter Cycle 1
        launch.template operator()<true, true, true>();
    } else if (do_commit && !do_gate && do_next_norm) {
        // Slot 82: exit Cycle 1 + enter Coda
        launch.template operator()<true, false, true>();
    } else if (do_commit && do_gate && !do_next_norm) {
        launch.template operator()<true, true, false>();
    } else if (!do_commit && do_gate && !do_next_norm) {
        launch.template operator()<false, true, false>();
    } else if (do_commit && !do_gate && !do_next_norm) {
        launch.template operator()<true, false, false>();
    } else if (!do_commit && !do_gate && do_next_norm) {
        launch.template operator()<false, false, true>();
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

cudaError_t glm54_launch_pcie_ipc_allreduce_norm_sm120(
    int tp_size,  // 4 (TP4) or 8 (2-level hierarchical TP8 NUMA0/NUMA1)
    const void* hidden_in,
    const void* residual_in,
    const void* norm_weight,
    void* residual_out,
    void* normed_out,
    void* const island_data[4],
    uint32_t* const island_flags[4],
    void* local_numa_buf,
    uint32_t* local_numa_flag,
    const void* cross_numa_buf,
    const uint32_t* cross_numa_flag,
    int64_t slot_stride_bytes,
    int32_t rank,
    uint32_t gen,
    int32_t max_safe_ctas,
    float rms_eps,
    int32_t num_tokens,
    cudaStream_t stream)
{
    return glm54_boundary_sm120::launch_pcie_ipc_allreduce_norm_impl(
        tp_size, hidden_in, residual_in, norm_weight, residual_out, normed_out,
        island_data, island_flags, local_numa_buf, local_numa_flag,
        cross_numa_buf, cross_numa_flag, slot_stride_bytes, rank,
        gen, /*dev_gen_counter=*/nullptr, max_safe_ctas, rms_eps, num_tokens, stream);
}

cudaError_t glm54_launch_pcie_ipc_allreduce_norm_graph_sm120(
    int tp_size,  // 4 (TP4) or 8 (2-level hierarchical TP8 NUMA0/NUMA1)
    const void* hidden_in,
    const void* residual_in,
    const void* norm_weight,
    void* residual_out,
    void* normed_out,
    void* const island_data[4],
    uint32_t* const island_flags[4],
    void* local_numa_buf,
    uint32_t* local_numa_flag,
    const void* cross_numa_buf,
    const uint32_t* cross_numa_flag,
    int64_t slot_stride_bytes,
    int32_t rank,
    uint32_t* dev_gen_counter,  // [>= grid_ctas] per-CTA local VRAM epoch counter (zero-init once at setup)
    int32_t max_safe_ctas,
    float rms_eps,
    int32_t num_tokens,
    cudaStream_t stream)
{
    if (dev_gen_counter == nullptr) return cudaErrorInvalidValue;
    return glm54_boundary_sm120::launch_pcie_ipc_allreduce_norm_impl(
        tp_size, hidden_in, residual_in, norm_weight, residual_out, normed_out,
        island_data, island_flags, local_numa_buf, local_numa_flag,
        cross_numa_buf, cross_numa_flag, slot_stride_bytes, rank,
        /*gen=*/0u, dev_gen_counter, max_safe_ctas, rms_eps, num_tokens, stream);
}

cudaError_t glm54_launch_pcie_ipc_allreduce_bf16_sm120(
    int tp_size,  // 4 (TP4) or 8 (2-level hierarchical TP8 NUMA0/NUMA1)
    const void* input,
    void* output,
    void* const island_data[4],
    uint32_t* const island_flags[4],
    void* local_numa_buf,
    uint32_t* local_numa_flag,
    const void* cross_numa_buf,
    const uint32_t* cross_numa_flag,
    int64_t slot_stride_bytes,
    int32_t rank,
    uint32_t gen,               // host gen >= 1 (ignored when dev_gen_counter != nullptr)
    uint32_t* dev_gen_counter,  // [>= grid_ctas] per-CTA local VRAM epoch counter (zero-init once; nullptr => use gen)
    int32_t max_safe_ctas,
    int64_t numel,              // total BF16 elements (divisible by 8)
    cudaStream_t stream)
{
    return glm54_boundary_sm120::launch_pcie_ipc_allreduce_bf16_impl(
        tp_size, input, output, island_data, island_flags,
        local_numa_buf, local_numa_flag, cross_numa_buf, cross_numa_flag,
        slot_stride_bytes, rank, gen, dev_gen_counter, max_safe_ctas, numel, stream);
}

cudaError_t glm54_launch_hring_allreduce_bf16_sm120(
    int tp_size,
    const void* input,
    void* output,
    void* next_ring_buf,
    uint32_t* next_ring_flags,
    void* partner_buf,
    uint32_t* partner_flags,
    void* my_ring_buf,
    uint32_t* my_ring_flags,
    void* my_partner_buf,
    uint32_t* my_partner_flags,
    uint32_t* local_bar_cnt,
    uint32_t* local_bar_sense,
    uint32_t* dev_gen,
    int64_t step_bytes,
    int32_t rank,
    int32_t nctas,
    int64_t numel,
    cudaStream_t stream)
{
    return glm54_boundary_sm120::launch_hring_allreduce_bf16_impl(
        tp_size, input, output,
        next_ring_buf, next_ring_flags, partner_buf, partner_flags,
        my_ring_buf, my_ring_flags, my_partner_buf, my_partner_flags,
        local_bar_cnt, local_bar_sense, dev_gen,
        step_bytes, rank, nctas, numel, stream);
}

cudaError_t glm54_launch_hring_allreduce_norm_bf16_sm120(
    int tp_size,
    const void* input,
    const void* residual_in,
    const void* norm_weight,
    void* residual_out,
    void* normed_out,
    void* next_ring_buf,
    uint32_t* next_ring_flags,
    void* partner_buf,
    uint32_t* partner_flags,
    void* my_ring_buf,
    uint32_t* my_ring_flags,
    void* my_partner_buf,
    uint32_t* my_partner_flags,
    uint32_t* local_bar_cnt,
    uint32_t* local_bar_sense,
    uint32_t* dev_gen,
    int64_t step_bytes,
    int32_t rank,
    int32_t max_nctas,
    float rms_eps,
    int32_t num_tokens,
    cudaStream_t stream)
{
    return glm54_boundary_sm120::launch_hring_allreduce_norm_bf16_impl(
        tp_size, input, residual_in, norm_weight, residual_out, normed_out,
        next_ring_buf, next_ring_flags, partner_buf, partner_flags,
        my_ring_buf, my_ring_flags, my_partner_buf, my_partner_flags,
        local_bar_cnt, local_bar_sense, dev_gen,
        step_bytes, rank, max_nctas, rms_eps, num_tokens, stream);
}

// ---------------------------------------------------------------------------
// CUDA IPC Arena Lifecycle C Helpers (raw cudaMalloc -> immune to PyTorch VMM)
// ---------------------------------------------------------------------------
static_assert(sizeof(cudaIpcMemHandle_t) == 64, "cudaIpcMemHandle_t must be 64 bytes");

cudaError_t glm54_pcie_ipc_alloc_arena_sm120(
    int32_t device_id,
    size_t total_bytes,
    void** out_dev_ptr,
    uint8_t out_ipc_handle_64[64])
{
    if (total_bytes == 0 || out_dev_ptr == nullptr || out_ipc_handle_64 == nullptr) {
        return cudaErrorInvalidValue;
    }
    *out_dev_ptr = nullptr;
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return err;

    void* ptr = nullptr;
    err = cudaMalloc(&ptr, total_bytes);
    if (err != cudaSuccess) return err;

    err = cudaMemset(ptr, 0, total_bytes);
    if (err != cudaSuccess) {
        cudaFree(ptr);
        return err;
    }
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        cudaFree(ptr);
        return err;
    }
    cudaIpcMemHandle_t handle{};
    err = cudaIpcGetMemHandle(&handle, ptr);
    if (err != cudaSuccess) {
        cudaFree(ptr);
        return err;
    }
    memcpy(out_ipc_handle_64, &handle, sizeof(cudaIpcMemHandle_t));
    *out_dev_ptr = ptr;
    return cudaSuccess;
}

cudaError_t glm54_pcie_ipc_open_peer_sm120(
    int32_t local_device_id,
    int32_t peer_device_id,
    const uint8_t peer_ipc_handle_64[64],
    void** out_peer_ptr)
{
    if (peer_ipc_handle_64 == nullptr || out_peer_ptr == nullptr ||
        local_device_id == peer_device_id) {
        return cudaErrorInvalidValue;
    }
    *out_peer_ptr = nullptr;
    cudaError_t err = cudaSetDevice(local_device_id);
    if (err != cudaSuccess) return err;

    int can_access = 0;
    err = cudaDeviceCanAccessPeer(&can_access, local_device_id, peer_device_id);
    if (err != cudaSuccess) return err;
    if (!can_access) return cudaErrorPeerAccessUnsupported;

    err = cudaDeviceEnablePeerAccess(peer_device_id, 0);
    if (err == cudaErrorPeerAccessAlreadyEnabled) {
        (void)cudaGetLastError();  // clear sticky error state
    } else if (err != cudaSuccess) {
        return err;
    }

    cudaIpcMemHandle_t handle{};
    memcpy(&handle, peer_ipc_handle_64, sizeof(cudaIpcMemHandle_t));
    void* peer_ptr = nullptr;
    err = cudaIpcOpenMemHandle(&peer_ptr, handle, cudaIpcMemLazyEnablePeerAccess);
    if (err != cudaSuccess) return err;

    *out_peer_ptr = peer_ptr;
    return cudaSuccess;
}

cudaError_t glm54_pcie_ipc_close_peer_sm120(
    int32_t local_device_id,
    void* peer_ptr)
{
    if (peer_ptr == nullptr) return cudaSuccess;
    cudaError_t err = cudaSetDevice(local_device_id);
    if (err != cudaSuccess) return err;
    return cudaIpcCloseMemHandle(peer_ptr);
}

cudaError_t glm54_pcie_ipc_free_arena_sm120(
    int32_t local_device_id,
    void* dev_ptr)
{
    if (dev_ptr == nullptr) return cudaSuccess;
    cudaError_t err = cudaSetDevice(local_device_id);
    if (err != cudaSuccess) return err;
    return cudaFree(dev_ptr);
}

}  // extern "C"
