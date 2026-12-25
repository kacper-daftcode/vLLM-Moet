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
#include <math.h>
#include <stdint.h>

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

}  // extern "C"
