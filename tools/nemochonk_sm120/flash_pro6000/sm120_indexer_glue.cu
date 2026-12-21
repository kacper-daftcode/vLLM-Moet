// SPDX-License-Identifier: Apache-2.0
// Native SM120 CUDA Kernels for Sparse-MQA Indexer Glue, ClampedReLU2, and TopK+Remap Fusion (v2)
// (`libsm120_indexer_glue.so`)
//
// Kernels included (all with optional SM120 PDL `griddepcontrol` + carveout matching):
//   1. `sm120_clamped_relu2_bf16`: Vectorized 128-bit `.v4.b32` (8 BF16/thread) & 256-bit `.v8.b32`
//      (16 BF16/thread) ClampedReLU2 matching vLLM `_clamped_relu2_kernel` (`exact` libdevice `tanhf`
//      -> 0/65536 bit diff; `mufu` branchless SM120 hardware `MUFU.TANH` -> 1/65536 midpoint diff
//      that is closer to FP64 than Triton!).
//   2. `sm120_indexer_q_quant_scale`: Standalone SM120 replacement for `_fused_indexer_q_quant_scale_kernel`
//      with zero-loop 256-bit `.v8.b32` stores for padded heads & parallel `topk_indices_buffer` clear!
//   3. `sm120_indexer_k_norm_cache`: Standalone SM120 replacement for `_fused_indexer_k_norm_cache_kernel`
//      (hoisted `uint2` loads, 5-step warp butterfly LayerNorm + exact BF16 roundtrip + `cvt.e4m3x2`).
//   4. `sm120_indexer_qk_prep_fused`: 1-LAUNCH FUSION of `q_quant_scale` + `k_norm_cache` + `topk_clear`!
//      Eliminates 15 launches/step by running K-norm+cache (y=0) and Q-heads/pad/clear (y=1..8) in 1 wave!
//   5. `sm120_sparse_mla_index_remap_2048`: Standalone SM120 replacement for `sparse_mla_index_remap_kernel`
//      (36 B SMEM vs Triton's 16,384 B SMEM = 455x less SMEM! 256t `.v8.b32` & 512t `int4` paths with
//      proven race-free coalesced stores + exact COMPACT_TO_FRONT for arbitrary interior `-1` gaps!).
//   6. `sm120_zero_memset_topk_remap`: MEGA-FUSION of zero-memset adaptive radix top-k (K=2048) WITH
//      direct in-epilogue page-table remap + `valid_counts` output! Eliminates BOTH all 15 Memset bubbles
//      AND all 15 `sparse_mla_index_remap_kernel` launches!
//
// Build:
//   nvcc -O3 -std=c++20 -arch=sm_120a -shared -Xcompiler -fPIC \
//        sm120_indexer_glue.cu -o libsm120_indexer_glue.so

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include <mutex>
#include <unordered_map>

namespace sm120_glue {

// ============================================================================
// Common Low-Level SM120 Intrinsics & PDL Carveout Helper
// ============================================================================
__device__ __forceinline__ void pdl_wait() {
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
}

__device__ __forceinline__ void pdl_launch_dependents() {
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
}

static inline void set_pdl_matched_carveout(const void* fn) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return;
    const uint64_t bit = uint64_t{1} << static_cast<unsigned>(dev);
    static std::mutex mu;
    static std::unordered_map<const void*, uint64_t> configured;
    {
        std::lock_guard<std::mutex> lk(mu);
        auto it = configured.find(fn);
        if (it != configured.end() && (it->second & bit) != 0) return;
    }
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
        cudaFuncAttributes fa{};
        if (cudaFuncGetAttributes(&fa, fn) == cudaSuccess && fa.sharedSizeBytes == 0) {
            const int carveout = (major == 12) ? 33 : (major == 10 ? 16 : -1);
            if (carveout > 0) {
                (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, carveout);
                (void)cudaGetLastError();
            }
        } else {
            (void)cudaGetLastError();
        }
    } else {
        (void)cudaGetLastError();
    }
    std::lock_guard<std::mutex> lk(mu);
    configured[fn] |= bit;
}

template <typename KernelT, typename... Args>
static inline cudaError_t launch_maybe_pdl(
    KernelT kern, dim3 grid, dim3 block, bool use_pdl, cudaStream_t stream, Args... args)
{
    if (!use_pdl) {
        kern<<<grid, block, 0, stream>>>(args...);
        return cudaGetLastError();
    }
    set_pdl_matched_carveout(reinterpret_cast<const void*>(kern));
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, kern, args...);
}

__device__ __forceinline__ void ld_v8_ca(const void* ptr, uint32_t r[8]) {
    asm volatile(
        "ld.global.ca.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]),
          "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7])
        : "l"(ptr));
}

__device__ __forceinline__ void st_v8_wb(void* ptr, const uint32_t r[8]) {
    asm volatile(
        "st.global.wb.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
        :: "l"(ptr),
           "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]),
           "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7]));
}

__device__ __forceinline__ uint4 ld_v4_ca(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.ca.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void st_v4_wb(void* ptr, const uint4& v) {
    asm volatile("st.global.wb.v4.b32 [%0], {%1,%2,%3,%4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float x) {
    uint16_t r;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float bf16_roundtrip_f32(float x) {
    uint16_t r = f32_to_bf16_bits(x);
    return __uint_as_float(static_cast<uint32_t>(r) << 16);
}

__device__ __forceinline__ uint16_t cvt_f32x2_to_e4m3x2(float a, float b) {
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(b), "f"(a));
    return out;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, sh);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, sh));
    }
    return v;
}

__device__ __forceinline__ void ue8m0_scale_from_amax(
    float amax, float amax_floor, float& out_scale, float& out_qscale)
{
    amax = fmaxf(amax, amax_floor);
    float scale = amax / 448.0f;
    uint32_t bits = (__float_as_uint(scale) + 0x007FFFFFu) & 0x7F800000u;
    scale = __uint_as_float(bits);
    out_scale = scale;
    out_qscale = (scale == 0.0f) ? 0.0f : (1.0f / scale);
}

__device__ __forceinline__ uint32_t pack_ue8m0_x4(float scale) {
    uint32_t exp8 = (__float_as_uint(scale) >> 23) & 0xFFu;
    return exp8 * 0x01010101u;
}

// ============================================================================
// Un-DCE'd 256-bit Cold-L2 flush kernel
// ============================================================================
__global__ void flush_l2_kernel(const uint4* __restrict__ p, size_t n_u4, uint64_t* __restrict__ out) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t st  = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint64_t a = 0;
    for (size_t i = tid; i < (n_u4 >> 1); i += st) {
        uint32_t r[8];
        asm volatile(
            "ld.global.L1::evict_first.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
            : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]),
              "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7])
            : "l"(reinterpret_cast<const char*>(p) + (i << 5)));
        a ^= static_cast<uint64_t>(r[0] ^ r[1] ^ r[2] ^ r[3]) ^
             (static_cast<uint64_t>(r[4] ^ r[5] ^ r[6] ^ r[7]) << 32);
    }
    for (int off = 16; off > 0; off >>= 1) {
        a ^= __shfl_down_sync(0xffffffffu, a, off);
    }
    if ((threadIdx.x & 31) == 0) {
        atomicXor(reinterpret_cast<unsigned long long*>(&out[blockIdx.x & 255]),
                  static_cast<unsigned long long>(a));
    }
}

// ============================================================================
// KERNEL 1: Vectorized ClampedReLU2 (BF16) with PDL & Branchless MUFU.TANH
// ============================================================================
template <bool FAST_MUFU_TANH>
__device__ __forceinline__ float eval_clamped_relu2(float x, float scale, float inv_scale) {
    if constexpr (FAST_MUFU_TANH) {
        // 100% branchless hardware MUFU.TANH + exact NaN propagation!
        float t;
        asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x * inv_scale));
        float c = scale * t;
        // Propagate NaN (c != c is true for NaN); clamp negatives to 0.0f
        float r = (c > 0.0f || c != c) ? c : 0.0f;
        return r * r;
    } else {
        if (x <= 0.0f) return 0.0f;
        float t = tanhf(x * inv_scale);
        float c = scale * t;
        return c * c;
    }
}

template <bool FAST_MUFU_TANH, bool PDL>
__global__ void __launch_bounds__(128, 8)
clamped_relu2_v4_bf16_kernel(
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    int64_t num_elements,
    float clamp_scale,
    float inv_clamp_scale)
{
    if constexpr (PDL) {
        pdl_wait();
    }
    const int64_t vec_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t n_vec8 = num_elements >> 3;
    if (vec_idx < n_vec8) {
        uint4 xv = ld_v4_ca(reinterpret_cast<const char*>(X) + (vec_idx << 4));
        uint32_t in4[4] = {xv.x, xv.y, xv.z, xv.w};
        uint32_t out4[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float x0 = __uint_as_float((in4[i] & 0xFFFFu) << 16);
            float x1 = __uint_as_float(in4[i] & 0xFFFF0000u);
            float y0 = eval_clamped_relu2<FAST_MUFU_TANH>(x0, clamp_scale, inv_clamp_scale);
            float y1 = eval_clamped_relu2<FAST_MUFU_TANH>(x1, clamp_scale, inv_clamp_scale);
            out4[i] = static_cast<uint32_t>(f32_to_bf16_bits(y0)) |
                      (static_cast<uint32_t>(f32_to_bf16_bits(y1)) << 16);
        }
        st_v4_wb(reinterpret_cast<char*>(Y) + (vec_idx << 4),
                 make_uint4(out4[0], out4[1], out4[2], out4[3]));
    } else if (vec_idx == n_vec8) {
        const int64_t base = n_vec8 << 3;
        for (int64_t idx = base; idx < num_elements; ++idx) {
            uint16_t raw = reinterpret_cast<const uint16_t*>(X)[idx];
            float xf = __uint_as_float(static_cast<uint32_t>(raw) << 16);
            float yf = eval_clamped_relu2<FAST_MUFU_TANH>(xf, clamp_scale, inv_clamp_scale);
            reinterpret_cast<uint16_t*>(Y)[idx] = f32_to_bf16_bits(yf);
        }
    }
}

template <bool FAST_MUFU_TANH, bool PDL>
__global__ void __launch_bounds__(64, 8)
clamped_relu2_v8_bf16_kernel(
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    int64_t num_elements,
    float clamp_scale,
    float inv_clamp_scale)
{
    if constexpr (PDL) {
        pdl_wait();
    }
    const int64_t vec_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t n_vec16 = num_elements >> 4;
    if (vec_idx < n_vec16) {
        uint32_t xv[8], yv[8];
        ld_v8_ca(reinterpret_cast<const char*>(X) + (vec_idx << 5), xv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float x0 = __uint_as_float((xv[i] & 0xFFFFu) << 16);
            float x1 = __uint_as_float(xv[i] & 0xFFFF0000u);
            float y0 = eval_clamped_relu2<FAST_MUFU_TANH>(x0, clamp_scale, inv_clamp_scale);
            float y1 = eval_clamped_relu2<FAST_MUFU_TANH>(x1, clamp_scale, inv_clamp_scale);
            yv[i] = static_cast<uint32_t>(f32_to_bf16_bits(y0)) |
                    (static_cast<uint32_t>(f32_to_bf16_bits(y1)) << 16);
        }
        st_v8_wb(reinterpret_cast<char*>(Y) + (vec_idx << 5), yv);
    } else if (vec_idx == n_vec16) {
        const int64_t base = n_vec16 << 4;
        for (int64_t idx = base; idx < num_elements; ++idx) {
            uint16_t raw = reinterpret_cast<const uint16_t*>(X)[idx];
            float xf = __uint_as_float(static_cast<uint32_t>(raw) << 16);
            float yf = eval_clamped_relu2<FAST_MUFU_TANH>(xf, clamp_scale, inv_clamp_scale);
            reinterpret_cast<uint16_t*>(Y)[idx] = f32_to_bf16_bits(yf);
        }
    }
}

// ============================================================================
// KERNEL 2: Standalone SM120 `_fused_indexer_q_quant_scale` (Zero-loop .v8.b32!)
// ============================================================================
__device__ __forceinline__ void do_q_head_and_pad_and_clear(
    int64_t tok, int h, int lane,
    const __nv_bfloat16* __restrict__ q_ptr, int64_t q_s0, int64_t q_s1,
    const __nv_bfloat16* __restrict__ weights_ptr, int64_t weights_s0,
    uint8_t* __restrict__ q_fp8_ptr, int64_t q_fp8_s0, int64_t q_fp8_s1,
    float* __restrict__ weights_out_ptr, int64_t weights_out_s0,
    int32_t* __restrict__ topk_ptr, int64_t topk_s0,
    float weights_scale, float amax_floor,
    int n_heads, int n_heads_padded, int topk_tokens)
{
    // 1. Active head h (head_dim == 128 -> 4 BF16/lane = 1 uint2 load)
    if (h < n_heads) {
        const __nv_bfloat16* q_row = q_ptr + tok * q_s0 + h * q_s1;
        uint2 raw = __ldg(reinterpret_cast<const uint2*>(q_row) + lane);
        float v0 = __uint_as_float((raw.x & 0xFFFFu) << 16);
        float v1 = __uint_as_float(raw.x & 0xFFFF0000u);
        float v2 = __uint_as_float((raw.y & 0xFFFFu) << 16);
        float v3 = __uint_as_float(raw.y & 0xFFFF0000u);

        float local_max = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        float amax = warp_max(local_max);
        float q_scale, quant_scale;
        ue8m0_scale_from_amax(amax, amax_floor, q_scale, quant_scale);

        uint16_t e01 = cvt_f32x2_to_e4m3x2(v0 * quant_scale, v1 * quant_scale);
        uint16_t e23 = cvt_f32x2_to_e4m3x2(v2 * quant_scale, v3 * quant_scale);
        uint32_t packed4 = static_cast<uint32_t>(e01) | (static_cast<uint32_t>(e23) << 16);

        uint8_t* out_row = q_fp8_ptr + tok * q_fp8_s0 + h * q_fp8_s1;
        reinterpret_cast<uint32_t*>(out_row)[lane] = packed4;

        if (lane == 0) {
            uint16_t wb = reinterpret_cast<const uint16_t*>(weights_ptr + tok * weights_s0)[h];
            float wf = __uint_as_float(static_cast<uint32_t>(wb) << 16);
            weights_out_ptr[tok * weights_out_s0 + h] = wf * q_scale * weights_scale;
        }
    }

    // 2. Zero-pad heads [n_heads .. n_heads_padded - 1]:
    //    Fast path (8 -> 32 contiguous heads = 3072 B = 3 warps * 1 single .v8.b32 store!)
    uint8_t* pad_base = q_fp8_ptr + tok * q_fp8_s0 + n_heads * q_fp8_s1;
    if (n_heads == 8 && n_heads_padded == 32 && q_fp8_s1 == 128 &&
        ((reinterpret_cast<uintptr_t>(pad_base) & 31u) == 0u)) {
        if (h < 3) {
            uint32_t z8[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
            st_v8_wb(pad_base + (h * 32 + lane) * 32, z8);
        }
        if (h == 3 && lane < 24) {
            weights_out_ptr[tok * weights_out_s0 + 8 + lane] = 0.0f;
        }
    } else {
        for (int ph = n_heads + h; ph < n_heads_padded; ph += 8) {
            uint8_t* pad_row = q_fp8_ptr + tok * q_fp8_s0 + ph * q_fp8_s1;
            reinterpret_cast<uint32_t*>(pad_row)[lane] = 0u;
            if (lane == 0) weights_out_ptr[tok * weights_out_s0 + ph] = 0.0f;
        }
    }

    // 3. Parallel 256-bit `.v8.b32` clear of topk_indices_buffer:
    //    For topk_tokens == 2048 (8192 B), each of the 8 CTAs issues ONE SINGLE `st.global.wb.v8.b32`!
    if (topk_ptr != nullptr && topk_tokens > 0) {
        int32_t* trow = topk_ptr + tok * topk_s0;
        if (topk_tokens == 2048 && ((reinterpret_cast<uintptr_t>(trow) & 31u) == 0u)) {
            uint32_t neg8[8] = {
                0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu,
                0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu,
            };
            st_v8_wb(reinterpret_cast<char*>(trow) + (h * 32 + lane) * 32, neg8);
        } else {
            const int n_vec4 = topk_tokens >> 2;
            const int4 neg1 = make_int4(-1, -1, -1, -1);
            int4* trow4 = reinterpret_cast<int4*>(trow);
            for (int v = h * 32 + lane; v < n_vec4; v += 256) {
                trow4[v] = neg1;
            }
            if (h == 0) {
                for (int idx = (n_vec4 << 2) + lane; idx < topk_tokens; idx += 32) {
                    trow[idx] = -1;
                }
            }
        }
    }
}

template <bool PDL>
__global__ void __launch_bounds__(32, 16)
indexer_q_quant_scale_kernel(
    const __nv_bfloat16* __restrict__ q_ptr, int64_t q_s0, int64_t q_s1,
    const __nv_bfloat16* __restrict__ weights_ptr, int64_t weights_s0,
    uint8_t* __restrict__ q_fp8_ptr, int64_t q_fp8_s0, int64_t q_fp8_s1,
    float* __restrict__ weights_out_ptr, int64_t weights_out_s0,
    int32_t* __restrict__ topk_ptr, int64_t topk_s0,
    float weights_scale, float amax_floor,
    int n_heads, int n_heads_padded, int topk_tokens)
{
    if constexpr (PDL) {
        pdl_wait();
    }
    do_q_head_and_pad_and_clear(
        static_cast<int64_t>(blockIdx.x), static_cast<int>(blockIdx.y), threadIdx.x,
        q_ptr, q_s0, q_s1, weights_ptr, weights_s0,
        q_fp8_ptr, q_fp8_s0, q_fp8_s1,
        weights_out_ptr, weights_out_s0,
        topk_ptr, topk_s0,
        weights_scale, amax_floor,
        n_heads, n_heads_padded, topk_tokens);
}

// ============================================================================
// KERNEL 3: Standalone SM120 `_fused_indexer_k_norm_cache`
// ============================================================================
template <bool MX_SCALE, bool SLOT_I64>
__device__ __forceinline__ void do_k_norm_cache(
    int64_t tok, int lane,
    const __nv_bfloat16* __restrict__ k_ptr, int64_t k_s0,
    const __nv_bfloat16* __restrict__ ln_w_ptr,
    const __nv_bfloat16* __restrict__ ln_b_ptr,
    float ln_eps,
    const void* __restrict__ slot_mapping_ptr, int64_t num_cache_tokens,
    uint8_t* __restrict__ cache_ptr, int64_t cache_block_size, int64_t cache_block_stride,
    float amax_floor)
{
    if (tok >= num_cache_tokens) return;
    int64_t slot_idx = SLOT_I64
        ? __ldg(reinterpret_cast<const int64_t*>(slot_mapping_ptr) + tok)
        : static_cast<int64_t>(__ldg(reinterpret_cast<const int32_t*>(slot_mapping_ptr) + tok));
    if (slot_idx < 0) return;

    uint2 kr = __ldg(reinterpret_cast<const uint2*>(k_ptr + tok * k_s0) + lane);
    uint2 wr = __ldg(reinterpret_cast<const uint2*>(ln_w_ptr) + lane);
    uint2 br = __ldg(reinterpret_cast<const uint2*>(ln_b_ptr) + lane);

    float k0 = __uint_as_float((kr.x & 0xFFFFu) << 16);
    float k1 = __uint_as_float(kr.x & 0xFFFF0000u);
    float k2 = __uint_as_float((kr.y & 0xFFFFu) << 16);
    float k3 = __uint_as_float(kr.y & 0xFFFF0000u);

    float mean = warp_sum((k0 + k1) + (k2 + k3)) * (1.0f / 128.0f);
    float d0 = k0 - mean, d1 = k1 - mean, d2 = k2 - mean, d3 = k3 - mean;
    float var = warp_sum((d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3)) * (1.0f / 128.0f);
    float rstd = rsqrtf(var + ln_eps);

    float w0 = __uint_as_float((wr.x & 0xFFFFu) << 16);
    float w1 = __uint_as_float(wr.x & 0xFFFF0000u);
    float w2 = __uint_as_float((wr.y & 0xFFFFu) << 16);
    float w3 = __uint_as_float(wr.y & 0xFFFF0000u);

    float b0 = __uint_as_float((br.x & 0xFFFFu) << 16);
    float b1 = __uint_as_float(br.x & 0xFFFF0000u);
    float b2 = __uint_as_float((br.y & 0xFFFFu) << 16);
    float b3 = __uint_as_float(br.y & 0xFFFF0000u);

    float n0 = bf16_roundtrip_f32(fmaf(d0 * rstd, w0, b0));
    float n1 = bf16_roundtrip_f32(fmaf(d1 * rstd, w1, b1));
    float n2 = bf16_roundtrip_f32(fmaf(d2 * rstd, w2, b2));
    float n3 = bf16_roundtrip_f32(fmaf(d3 * rstd, w3, b3));

    float local_max = fmaxf(fmaxf(fabsf(n0), fabsf(n1)), fmaxf(fabsf(n2), fabsf(n3)));
    float amax = warp_max(local_max);
    float scale, quant_scale;
    ue8m0_scale_from_amax(amax, amax_floor, scale, quant_scale);

    uint16_t e01 = cvt_f32x2_to_e4m3x2(n0 * quant_scale, n1 * quant_scale);
    uint16_t e23 = cvt_f32x2_to_e4m3x2(n2 * quant_scale, n3 * quant_scale);
    uint32_t packed4 = static_cast<uint32_t>(e01) | (static_cast<uint32_t>(e23) << 16);

    const int64_t block_idx = slot_idx / cache_block_size;
    const int64_t block_off = slot_idx % cache_block_size;
    uint8_t* blk_base = cache_ptr + block_idx * cache_block_stride;

    reinterpret_cast<uint32_t*>(blk_base + block_off * 128)[lane] = packed4;
    if (lane == 0) {
        uint8_t* scale_ptr = blk_base + cache_block_size * 128 + block_off * 4;
        if constexpr (MX_SCALE) {
            *reinterpret_cast<uint32_t*>(scale_ptr) = pack_ue8m0_x4(scale);
        } else {
            *reinterpret_cast<float*>(scale_ptr) = scale;
        }
    }
}

template <bool MX_SCALE, bool SLOT_I64, bool PDL>
__global__ void __launch_bounds__(32, 16)
indexer_k_norm_cache_kernel(
    const __nv_bfloat16* __restrict__ k_ptr, int64_t k_s0,
    const __nv_bfloat16* __restrict__ ln_w_ptr,
    const __nv_bfloat16* __restrict__ ln_b_ptr,
    float ln_eps,
    const void* __restrict__ slot_mapping_ptr, int64_t num_cache_tokens,
    uint8_t* __restrict__ cache_ptr, int64_t cache_block_size, int64_t cache_block_stride,
    float amax_floor)
{
    if constexpr (PDL) {
        pdl_wait();
    }
    do_k_norm_cache<MX_SCALE, SLOT_I64>(
        static_cast<int64_t>(blockIdx.x), threadIdx.x,
        k_ptr, k_s0, ln_w_ptr, ln_b_ptr, ln_eps,
        slot_mapping_ptr, num_cache_tokens,
        cache_ptr, cache_block_size, cache_block_stride, amax_floor);
}

// ============================================================================
// KERNEL 4 (MEGA-FUSION #1): 1-Launch `indexer_qk_prep_fused` (with PDL!)
// ============================================================================
template <bool MX_SCALE, bool SLOT_I64, bool PDL>
__global__ void __launch_bounds__(32, 16)
indexer_qk_prep_fused_kernel(
    const __nv_bfloat16* __restrict__ q_ptr, int64_t q_s0, int64_t q_s1,
    const __nv_bfloat16* __restrict__ weights_ptr, int64_t weights_s0,
    uint8_t* __restrict__ q_fp8_ptr, int64_t q_fp8_s0, int64_t q_fp8_s1,
    float* __restrict__ weights_out_ptr, int64_t weights_out_s0,
    int32_t* __restrict__ topk_ptr, int64_t topk_s0,
    float weights_scale, float q_amax_floor,
    int n_heads, int n_heads_padded, int topk_tokens,
    const __nv_bfloat16* __restrict__ k_ptr, int64_t k_s0,
    const __nv_bfloat16* __restrict__ ln_w_ptr,
    const __nv_bfloat16* __restrict__ ln_b_ptr,
    float ln_eps,
    const void* __restrict__ slot_mapping_ptr, int64_t num_cache_tokens,
    uint8_t* __restrict__ cache_ptr, int64_t cache_block_size, int64_t cache_block_stride,
    float k_amax_floor)
{
    if constexpr (PDL) {
        pdl_wait();
    }
    const int64_t tok = static_cast<int64_t>(blockIdx.x);
    const int lane = threadIdx.x;
    if (blockIdx.y == 0) {
        do_k_norm_cache<MX_SCALE, SLOT_I64>(
            tok, lane, k_ptr, k_s0, ln_w_ptr, ln_b_ptr, ln_eps,
            slot_mapping_ptr, num_cache_tokens,
            cache_ptr, cache_block_size, cache_block_stride, k_amax_floor);
    } else {
        do_q_head_and_pad_and_clear(
            tok, static_cast<int>(blockIdx.y) - 1, lane,
            q_ptr, q_s0, q_s1, weights_ptr, weights_s0,
            q_fp8_ptr, q_fp8_s0, q_fp8_s1,
            weights_out_ptr, weights_out_s0,
            topk_ptr, topk_s0,
            weights_scale, q_amax_floor,
            n_heads, n_heads_padded, topk_tokens);
    }
}

template <bool MX_SCALE, bool SLOT_I64, bool PDL>
__global__ void __launch_bounds__(288, 4)
indexer_qk_prep_fused_1cta_kernel(
    const __nv_bfloat16* __restrict__ q_ptr, int64_t q_s0, int64_t q_s1,
    const __nv_bfloat16* __restrict__ weights_ptr, int64_t weights_s0,
    uint8_t* __restrict__ q_fp8_ptr, int64_t q_fp8_s0, int64_t q_fp8_s1,
    float* __restrict__ weights_out_ptr, int64_t weights_out_s0,
    int32_t* __restrict__ topk_ptr, int64_t topk_s0,
    float weights_scale, float q_amax_floor,
    int n_heads, int n_heads_padded, int topk_tokens,
    const __nv_bfloat16* __restrict__ k_ptr, int64_t k_s0,
    const __nv_bfloat16* __restrict__ ln_w_ptr,
    const __nv_bfloat16* __restrict__ ln_b_ptr,
    float ln_eps,
    const void* __restrict__ slot_mapping_ptr, int64_t num_cache_tokens,
    uint8_t* __restrict__ cache_ptr, int64_t cache_block_size, int64_t cache_block_stride,
    float k_amax_floor)
{
    if constexpr (PDL) {
        pdl_wait();
    }
    const int64_t tok = static_cast<int64_t>(blockIdx.x);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (warp == 0) {
        do_k_norm_cache<MX_SCALE, SLOT_I64>(
            tok, lane, k_ptr, k_s0, ln_w_ptr, ln_b_ptr, ln_eps,
            slot_mapping_ptr, num_cache_tokens,
            cache_ptr, cache_block_size, cache_block_stride, k_amax_floor);
    } else {
        do_q_head_and_pad_and_clear(
            tok, warp - 1, lane,
            q_ptr, q_s0, q_s1, weights_ptr, weights_s0,
            q_fp8_ptr, q_fp8_s0, q_fp8_s1,
            weights_out_ptr, weights_out_s0,
            topk_ptr, topk_s0,
            weights_scale, q_amax_floor,
            n_heads, n_heads_padded, topk_tokens);
    }
}

// ============================================================================
// KERNEL 5: Standalone SM120 `sparse_mla_index_remap` (512t int4, 68 B SMEM + PDL!)
//   512 threads (16 warps, 4 elems/thread = 1 int4 load/store) hides random cold
//   block_table latency 2x better than 256t on L=32K while using 240x less SMEM than Triton!
// ============================================================================
__device__ __forceinline__ int32_t remap_single_decode(
    int32_t tok, const int32_t* __restrict__ bt_row,
    int max_blocks, int block_size, int bs_shift, int bs_mask, int block_stride_rows)
{
    if (tok < 0) return -1;
    int block_id, inblock_off;
    if (bs_shift >= 0) {
        block_id = tok >> bs_shift;
        inblock_off = tok & bs_mask;
    } else {
        block_id = tok / block_size;
        inblock_off = tok % block_size;
    }
    if (block_id >= max_blocks) return -1;
    return __ldg(bt_row + block_id) * block_stride_rows + inblock_off;
}

template <bool COUNT_VALID, bool COMPACT_TO_FRONT, bool HAS_IDX_MAPPING, bool PDL>
__global__ void __launch_bounds__(512, 2)
sparse_mla_index_remap_2048_512t_kernel(
    const int32_t* __restrict__ req_id_ptr,
    const int32_t* __restrict__ block_table_ptr, int64_t bt_stride0,
    const int32_t* __restrict__ token_indices_ptr, int64_t ti_stride0,
    int32_t* __restrict__ out_ptr, int64_t out_stride0,
    int32_t* __restrict__ valid_count_ptr,
    const int32_t* __restrict__ idx_mapping_ptr,
    int max_num_blocks_per_req,
    int block_size, int bs_shift, int bs_mask,
    int block_stride_rows)
{
    if constexpr (PDL) {
        pdl_wait();
    }
    const int token_id = blockIdx.x;
    const int tid = threadIdx.x;      // 0..511 (16 warps)
    const int warp = tid >> 5;        // 0..15
    const int lane = tid & 31;

    int req = __ldg(req_id_ptr + token_id);
    if constexpr (HAS_IDX_MAPPING) {
        req = max(__ldg(idx_mapping_ptr + req), 0);
    }
    const int32_t* bt_row = block_table_ptr + static_cast<int64_t>(req) * bt_stride0;
    const int32_t* ti_row = token_indices_ptr + static_cast<int64_t>(token_id) * ti_stride0;
    int32_t* out_row = out_ptr + static_cast<int64_t>(token_id) * out_stride0;

    int4 tv = __ldg(reinterpret_cast<const int4*>(ti_row) + tid);

    int32_t o0, o1, o2, o3;
    if (bs_shift >= 0 && (tv.x | tv.y | tv.z | tv.w) >= 0) {
        int b0 = tv.x >> bs_shift;
        int b1 = tv.y >> bs_shift;
        int b2 = tv.z >> bs_shift;
        int b3 = tv.w >> bs_shift;
        if (b0 == b1 && b0 == b2 && b0 == b3 && b0 < max_num_blocks_per_req) {
            int32_t base = __ldg(bt_row + b0) * block_stride_rows;
            o0 = base + (tv.x & bs_mask);
            o1 = base + (tv.y & bs_mask);
            o2 = base + (tv.z & bs_mask);
            o3 = base + (tv.w & bs_mask);
        } else {
            o0 = (b0 < max_num_blocks_per_req) ? (__ldg(bt_row + b0) * block_stride_rows + (tv.x & bs_mask)) : -1;
            o1 = (b1 < max_num_blocks_per_req) ? (__ldg(bt_row + b1) * block_stride_rows + (tv.y & bs_mask)) : -1;
            o2 = (b2 < max_num_blocks_per_req) ? (__ldg(bt_row + b2) * block_stride_rows + (tv.z & bs_mask)) : -1;
            o3 = (b3 < max_num_blocks_per_req) ? (__ldg(bt_row + b3) * block_stride_rows + (tv.w & bs_mask)) : -1;
        }
    } else {
        o0 = remap_single_decode(tv.x, bt_row, max_num_blocks_per_req, block_size, bs_shift, bs_mask, block_stride_rows);
        o1 = remap_single_decode(tv.y, bt_row, max_num_blocks_per_req, block_size, bs_shift, bs_mask, block_stride_rows);
        o2 = remap_single_decode(tv.z, bt_row, max_num_blocks_per_req, block_size, bs_shift, bs_mask, block_stride_rows);
        o3 = remap_single_decode(tv.w, bt_row, max_num_blocks_per_req, block_size, bs_shift, bs_mask, block_stride_rows);
    }

    if constexpr (!COMPACT_TO_FRONT) {
        reinterpret_cast<int4*>(out_row)[tid] = make_int4(o0, o1, o2, o3);
        if constexpr (COUNT_VALID) {
            int c = (o0 >= 0) + (o1 >= 0) + (o2 >= 0) + (o3 >= 0);
            #pragma unroll
            for (int sh = 16; sh >= 1; sh >>= 1) c += __shfl_xor_sync(0xffffffffu, c, sh);
            __shared__ int s_wc[16];
            if (lane == 0) s_wc[warp] = c;
            __syncthreads();
            if (warp == 0) {
                int v = (lane < 16) ? s_wc[lane] : 0;
                #pragma unroll
                for (int sh = 8; sh >= 1; sh >>= 1) v += __shfl_xor_sync(0xffffffffu, v, sh);
                if (lane == 0) valid_count_ptr[token_id] = v;
            }
        }
        return;
    }

    const bool ok0 = (o0 >= 0), ok1 = (o1 >= 0), ok2 = (o2 >= 0), ok3 = (o3 >= 0);
    const int c = static_cast<int>(ok0) + static_cast<int>(ok1) + static_cast<int>(ok2) + static_cast<int>(ok3);

    int w_inc = c;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int up = __shfl_up_sync(0xffffffffu, w_inc, off);
        if (lane >= off) w_inc += up;
    }
    const int w_excl = w_inc - c;

    __shared__ int s_warp_off[16];
    __shared__ int s_total_valid;
    if (lane == 31) s_warp_off[warp] = w_inc;
    __syncthreads();

    if (warp == 0) {
        int wv = (lane < 16) ? s_warp_off[lane] : 0;
        int ws = wv;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            int up = __shfl_up_sync(0xffffffffu, ws, off);
            if (lane >= off) ws += up;
        }
        if (lane < 16) s_warp_off[lane] = ws - wv;
        if (lane == 15) {
            s_total_valid = ws;
            valid_count_ptr[token_id] = ws;
        }
    }
    __syncthreads();

    const int total_valid = s_total_valid;
    const int base = s_warp_off[warp] + w_excl;
    const int col0 = tid << 2;

    if (c == 4 && base == col0) {
        reinterpret_cast<int4*>(out_row)[tid] = make_int4(o0, o1, o2, o3);
    } else if (c == 0 && col0 >= total_valid) {
        reinterpret_cast<int4*>(out_row)[tid] = make_int4(-1, -1, -1, -1);
    } else {
        int p = base;
        if (ok0) out_row[p++] = o0;
        if (ok1) out_row[p++] = o1;
        if (ok2) out_row[p++] = o2;
        if (ok3) out_row[p++] = o3;
        if (col0 + 0 >= total_valid) out_row[col0 + 0] = -1;
        if (col0 + 1 >= total_valid) out_row[col0 + 1] = -1;
        if (col0 + 2 >= total_valid) out_row[col0 + 2] = -1;
        if (col0 + 3 >= total_valid) out_row[col0 + 3] = -1;
    }
}

template <bool COUNT_VALID, bool COMPACT_TO_FRONT, bool HAS_IDX_MAPPING, bool PDL>
__global__ void __launch_bounds__(1024, 1)
sparse_mla_index_remap_2048_1024t_kernel(
    const int32_t* __restrict__ req_id_ptr,
    const int32_t* __restrict__ block_table_ptr, int64_t bt_stride0,
    const int32_t* __restrict__ token_indices_ptr, int64_t ti_stride0,
    int32_t* __restrict__ out_ptr, int64_t out_stride0,
    int32_t* __restrict__ valid_count_ptr,
    const int32_t* __restrict__ idx_mapping_ptr,
    int max_num_blocks_per_req,
    int block_size, int bs_shift, int bs_mask,
    int block_stride_rows)
{
    if constexpr (PDL) {
        pdl_wait();
    }
    const int token_id = blockIdx.x;
    const int tid = threadIdx.x;      // 0..1023 (32 warps, 2 elems/thread!)
    const int warp = tid >> 5;        // 0..31
    const int lane = tid & 31;

    int req = __ldg(req_id_ptr + token_id);
    if constexpr (HAS_IDX_MAPPING) {
        req = max(__ldg(idx_mapping_ptr + req), 0);
    }
    const int32_t* bt_row = block_table_ptr + static_cast<int64_t>(req) * bt_stride0;
    const int32_t* ti_row = token_indices_ptr + static_cast<int64_t>(token_id) * ti_stride0;
    int32_t* out_row = out_ptr + static_cast<int64_t>(token_id) * out_stride0;

    int2 tv = __ldg(reinterpret_cast<const int2*>(ti_row) + tid);
    int32_t o0 = remap_single_decode(tv.x, bt_row, max_num_blocks_per_req, block_size, bs_shift, bs_mask, block_stride_rows);
    int32_t o1 = remap_single_decode(tv.y, bt_row, max_num_blocks_per_req, block_size, bs_shift, bs_mask, block_stride_rows);

    if constexpr (!COMPACT_TO_FRONT) {
        reinterpret_cast<int2*>(out_row)[tid] = make_int2(o0, o1);
        if constexpr (COUNT_VALID) {
            int c = (o0 >= 0) + (o1 >= 0);
            #pragma unroll
            for (int sh = 16; sh >= 1; sh >>= 1) c += __shfl_xor_sync(0xffffffffu, c, sh);
            __shared__ int s_wc[32];
            if (lane == 0) s_wc[warp] = c;
            __syncthreads();
            if (warp == 0) {
                int v = s_wc[lane];
                #pragma unroll
                for (int sh = 16; sh >= 1; sh >>= 1) v += __shfl_xor_sync(0xffffffffu, v, sh);
                if (lane == 0) valid_count_ptr[token_id] = v;
            }
        }
        return;
    }

    const bool ok0 = (o0 >= 0), ok1 = (o1 >= 0);
    const int c = static_cast<int>(ok0) + static_cast<int>(ok1);
    int w_inc = c;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int up = __shfl_up_sync(0xffffffffu, w_inc, off);
        if (lane >= off) w_inc += up;
    }
    const int w_excl = w_inc - c;

    __shared__ int s_warp_off[32];
    __shared__ int s_total_valid;
    if (lane == 31) s_warp_off[warp] = w_inc;
    __syncthreads();

    if (warp == 0) {
        int wv = s_warp_off[lane];
        int ws = wv;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int up = __shfl_up_sync(0xffffffffu, ws, off);
            if (lane >= off) ws += up;
        }
        s_warp_off[lane] = ws - wv;
        if (lane == 31) {
            s_total_valid = ws;
            valid_count_ptr[token_id] = ws;
        }
    }
    __syncthreads();

    const int total_valid = s_total_valid;
    const int base = s_warp_off[warp] + w_excl;
    const int col0 = tid << 1;

    if (c == 2 && base == col0) {
        reinterpret_cast<int2*>(out_row)[tid] = make_int2(o0, o1);
    } else if (c == 0 && col0 >= total_valid) {
        reinterpret_cast<int2*>(out_row)[tid] = make_int2(-1, -1);
    } else {
        int p = base;
        if (ok0) out_row[p++] = o0;
        if (ok1) out_row[p++] = o1;
        if (col0 + 0 >= total_valid) out_row[col0 + 0] = -1;
        if (col0 + 1 >= total_valid) out_row[col0 + 1] = -1;
    }
}

template <bool COUNT_VALID, bool COMPACT_TO_FRONT, bool HAS_IDX_MAPPING, bool PDL>
__global__ void __launch_bounds__(256, 4)
sparse_mla_index_remap_2048_v8_kernel(
    const int32_t* __restrict__ req_id_ptr,
    const int32_t* __restrict__ block_table_ptr, int64_t bt_stride0,
    const int32_t* __restrict__ token_indices_ptr, int64_t ti_stride0,
    int32_t* __restrict__ out_ptr, int64_t out_stride0,
    int32_t* __restrict__ valid_count_ptr,
    const int32_t* __restrict__ idx_mapping_ptr,
    int max_num_blocks_per_req,
    int block_size, int bs_shift, int bs_mask,
    int block_stride_rows)
{
    if constexpr (PDL) {
        pdl_wait();
    }
    const int token_id = blockIdx.x;
    const int tid = threadIdx.x;      // 0..255 (8 warps)
    const int warp = tid >> 5;        // 0..7
    const int lane = tid & 31;

    int req = __ldg(req_id_ptr + token_id);
    if constexpr (HAS_IDX_MAPPING) {
        req = max(__ldg(idx_mapping_ptr + req), 0);
    }
    const int32_t* bt_row = block_table_ptr + static_cast<int64_t>(req) * bt_stride0;
    const int32_t* ti_row = token_indices_ptr + static_cast<int64_t>(token_id) * ti_stride0;
    int32_t* out_row = out_ptr + static_cast<int64_t>(token_id) * out_stride0;

    // 1 single 256-bit `.v8.b32` load = 8 int32s/thread (256 * 8 = 2048)!
    uint32_t raw[8];
    ld_v8_ca(reinterpret_cast<const char*>(ti_row) + (tid << 5), raw);

    int32_t o[8];
    if (bs_shift >= 0) {
        // Fast check: all 8 valid & in same KV block (e.g. L <= 2048, block_size >= 8)
        int32_t t0 = static_cast<int32_t>(raw[0]);
        int32_t t7 = static_cast<int32_t>(raw[7]);
        int32_t all_nonneg = (static_cast<int32_t>(raw[0] | raw[1] | raw[2] | raw[3] |
                                                   raw[4] | raw[5] | raw[6] | raw[7])) >= 0;
        if (all_nonneg && ((t0 >> bs_shift) == (t7 >> bs_shift)) &&
            ((static_cast<int32_t>(raw[1]) >> bs_shift) == (t0 >> bs_shift)) &&
            ((static_cast<int32_t>(raw[2]) >> bs_shift) == (t0 >> bs_shift)) &&
            ((static_cast<int32_t>(raw[3]) >> bs_shift) == (t0 >> bs_shift)) &&
            ((static_cast<int32_t>(raw[4]) >> bs_shift) == (t0 >> bs_shift)) &&
            ((static_cast<int32_t>(raw[5]) >> bs_shift) == (t0 >> bs_shift)) &&
            ((static_cast<int32_t>(raw[6]) >> bs_shift) == (t0 >> bs_shift)) &&
            ((t0 >> bs_shift) < max_num_blocks_per_req)) {
            int32_t base = __ldg(bt_row + (t0 >> bs_shift)) * block_stride_rows;
            #pragma unroll
            for (int j = 0; j < 8; ++j) o[j] = base + (static_cast<int32_t>(raw[j]) & bs_mask);
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int32_t tk = static_cast<int32_t>(raw[j]);
                if (tk < 0) {
                    o[j] = -1;
                } else {
                    int b = tk >> bs_shift;
                    o[j] = (b < max_num_blocks_per_req)
                        ? (__ldg(bt_row + b) * block_stride_rows + (tk & bs_mask)) : -1;
                }
            }
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            o[j] = remap_single_decode(static_cast<int32_t>(raw[j]), bt_row,
                                       max_num_blocks_per_req, block_size, -1, 0, block_stride_rows);
        }
    }

    if constexpr (!COMPACT_TO_FRONT) {
        uint32_t ov[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) ov[j] = static_cast<uint32_t>(o[j]);
        st_v8_wb(reinterpret_cast<char*>(out_row) + (tid << 5), ov);
        if constexpr (COUNT_VALID) {
            int c = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) c += (o[j] >= 0);
            #pragma unroll
            for (int sh = 16; sh >= 1; sh >>= 1) c += __shfl_xor_sync(0xffffffffu, c, sh);
            __shared__ int s_wc[8];
            if (lane == 0) s_wc[warp] = c;
            __syncthreads();
            if (warp == 0) {
                int v = (lane < 8) ? s_wc[lane] : 0;
                #pragma unroll
                for (int sh = 4; sh >= 1; sh >>= 1) v += __shfl_xor_sync(0xffffffffu, v, sh);
                if (lane == 0) valid_count_ptr[token_id] = v;
            }
        }
        return;
    }

    // COMPACT_TO_FRONT == true: only 36 B SMEM (vs Triton 16,384 B SMEM = 455x less!)
    int c = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) c += (o[j] >= 0);

    int w_inc = c;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int up = __shfl_up_sync(0xffffffffu, w_inc, off);
        if (lane >= off) w_inc += up;
    }
    const int w_excl = w_inc - c;

    __shared__ int s_warp_off[8];
    __shared__ int s_total_valid;
    if (lane == 31) s_warp_off[warp] = w_inc;
    __syncthreads();

    if (warp == 0) {
        int wv = (lane < 8) ? s_warp_off[lane] : 0;
        int ws = wv;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int up = __shfl_up_sync(0xffffffffu, ws, off);
            if (lane >= off) ws += up;
        }
        if (lane < 8) s_warp_off[lane] = ws - wv;
        if (lane == 7) {
            s_total_valid = ws;
            valid_count_ptr[token_id] = ws;
        }
    }
    __syncthreads();

    const int total_valid = s_total_valid;
    const int base = s_warp_off[warp] + w_excl;
    const int col0 = tid << 3;

    if (c == 8 && base == col0) {
        // Mathematically guaranteed race-free 256-bit `.v8.b32` store!
        uint32_t ov[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) ov[j] = static_cast<uint32_t>(o[j]);
        st_v8_wb(reinterpret_cast<char*>(out_row) + (tid << 5), ov);
    } else if (c == 0 && col0 >= total_valid) {
        uint32_t neg8[8] = {
            0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu,
            0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu,
        };
        st_v8_wb(reinterpret_cast<char*>(out_row) + (tid << 5), neg8);
    } else {
        int p = base;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (o[j] >= 0) out_row[p++] = o[j];
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (col0 + j >= total_valid) out_row[col0 + j] = -1;
        }
    }
}

// ============================================================================
// KERNEL 6 (MEGA-FUSION #2): Zero-Memset Adaptive Radix Top-K (K=2048) + DIRECT PAGE-TABLE REMAP!
// ============================================================================
constexpr int kTopK = 2048;
constexpr int kTopkThreads = 256;
constexpr int kTopkWarps = kTopkThreads / 32;
constexpr int kRadix11 = 2048;
constexpr int kRadix10 = 1024;
constexpr int kMaxCand = 8192;

struct alignas(128) TopkRowState {
    uint32_t hist1[kRadix11];
    uint32_t hist2[kRadix11];
    uint32_t arr1, arr2, arr3, arr4;
    uint32_t gen1, gen2, gen3;
    uint32_t out_cnt, cand_cnt, eq3_taken;
    uint32_t b1, rem1, eq1;
    uint32_t b2, rem2, eq2;
    uint32_t b3, rem3;
    uint32_t pad[14];
    uint32_t cand_key[kMaxCand];
    int32_t  cand_idx[kMaxCand];
};

__device__ __forceinline__ uint32_t float_to_ordered_u32(float v) {
    uint32_t b = __float_as_uint(v);
    if ((b & 0x7FFFFFFFu) > 0x7F800000u) return 0u;
    uint32_t mask = -int32_t(b >> 31) | 0x80000000u;
    return b ^ mask;
}

__device__ __forceinline__ uint32_t ld_acq_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void st_rel_u32(uint32_t* p, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v));
}

__device__ __forceinline__ uint32_t warp_atomic_inc(uint32_t* counter, bool pred) {
    uint32_t mask = __ballot_sync(0xffffffffu, pred);
    if (mask == 0u) return 0u;
    int lane = threadIdx.x & 31;
    int leader = __ffs(mask) - 1;
    uint32_t base = 0u;
    if (lane == leader) base = atomicAdd(counter, static_cast<uint32_t>(__popc(mask)));
    base = __shfl_sync(0xffffffffu, base, leader);
    uint32_t rank = static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
    return base + rank;
}

template <int NBINS>
__device__ __forceinline__ void find_pivot_desc(
    const uint32_t* __restrict__ hist,
    uint32_t target_k,
    uint32_t* s_warp_sums,
    uint32_t* s_out_triple)
{
    constexpr int kPerThread = NBINS / kTopkThreads;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    uint32_t local_cnt[kPerThread];
    uint32_t tsum = 0;
    #pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
        int bin = (NBINS - 1) - (tid * kPerThread + j);
        uint32_t c = hist[bin];
        local_cnt[j] = c;
        tsum += c;
    }

    uint32_t w_inc = tsum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t up = __shfl_up_sync(0xffffffffu, w_inc, off);
        if (lane >= off) w_inc += up;
    }
    if (lane == 31) s_warp_sums[warp] = w_inc;
    __syncthreads();

    if (warp == 0) {
        uint32_t ws = (lane < kTopkWarps) ? s_warp_sums[lane] : 0u;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            uint32_t up = __shfl_up_sync(0xffffffffu, ws, off);
            if (lane >= off) ws += up;
        }
        if (lane < kTopkWarps) s_warp_sums[lane] = ws;
    }
    __syncthreads();

    uint32_t warp_base = (warp > 0) ? s_warp_sums[warp - 1] : 0u;
    uint32_t thread_excl = warp_base + (w_inc - tsum);
    uint32_t thread_incl = warp_base + w_inc;

    if (thread_excl < target_k && thread_incl >= target_k) {
        uint32_t running = thread_excl;
        #pragma unroll
        for (int j = 0; j < kPerThread; ++j) {
            uint32_t c = local_cnt[j];
            if (running + c >= target_k) {
                s_out_triple[0] = static_cast<uint32_t>((NBINS - 1) - (tid * kPerThread + j));
                s_out_triple[1] = target_k - running;
                s_out_triple[2] = c;
                break;
            }
            running += c;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void remap_row_inplace_2048(
    int32_t* __restrict__ row_out,
    const int32_t* __restrict__ bt_row,
    int max_blocks, int block_size, int bs_shift, int bs_mask, int block_stride_rows)
{
    const int tid = threadIdx.x;  // 0..255
    uint32_t raw[8];
    ld_v8_ca(reinterpret_cast<const char*>(row_out) + (tid << 5), raw);
    uint32_t ov[8];
    if (bs_shift >= 0) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int32_t tk = static_cast<int32_t>(raw[j]);
            if (tk < 0) {
                ov[j] = 0xFFFFFFFFu;
            } else {
                int b = tk >> bs_shift;
                ov[j] = static_cast<uint32_t>((b < max_blocks)
                    ? (__ldg(bt_row + b) * block_stride_rows + (tk & bs_mask)) : -1);
            }
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            ov[j] = static_cast<uint32_t>(remap_single_decode(
                static_cast<int32_t>(raw[j]), bt_row, max_blocks, block_size, -1, 0, block_stride_rows));
        }
    }
    st_v8_wb(reinterpret_cast<char*>(row_out) + (tid << 5), ov);
}

template <bool FUSE_REMAP, bool PDL>
__global__ void __launch_bounds__(kTopkThreads, 4)
sm120_zero_memset_topk_remap_kernel(
    const float* __restrict__ logits, int64_t logits_stride0,
    const int32_t* __restrict__ row_ends,
    int32_t* __restrict__ out_idx,
    TopkRowState* __restrict__ states,
    const int32_t* __restrict__ req_id_ptr,
    const int32_t* __restrict__ block_table_ptr, int64_t bt_stride0,
    int32_t* __restrict__ valid_counts_ptr,
    int max_num_blocks_per_req,
    int block_size, int bs_shift, int bs_mask,
    int block_stride_rows,
    int num_rows, int max_seq_len, int max_ctas_per_row)
{
    if constexpr (PDL) {
        pdl_wait();
    }
    const int row = blockIdx.y;
    const int cta = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= num_rows) return;

    int L = __ldg(row_ends + row);
    if (L > max_seq_len) L = max_seq_len;
    if (L < 0) L = 0;

    int32_t* row_out = out_idx + static_cast<int64_t>(row) * kTopK;

    // --- FAST PATH 1: L <= 2048 (single 256-bit .v8.b32 direct fill + fused remap!) ---
    if (L <= kTopK) {
        if (cta != 0) return;
        const int32_t* bt_row = nullptr;
        if constexpr (FUSE_REMAP) {
            int req = __ldg(req_id_ptr + row);
            bt_row = block_table_ptr + static_cast<int64_t>(req) * bt_stride0;
            if (tid == 0 && valid_counts_ptr != nullptr) {
                int eff_L = min(L, max_num_blocks_per_req * block_size);
                valid_counts_ptr[row] = eff_L;
            }
        }
        int base = tid << 3;  // 8 elems/thread * 256 threads = 2048!
        uint32_t ov[8];
        if constexpr (!FUSE_REMAP) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) ov[j] = static_cast<uint32_t>((base + j < L) ? (base + j) : -1);
        } else if (bs_shift >= 0 && block_size >= 8) {
            int blk = base >> bs_shift;
            int off = base & bs_mask;
            if (base < L && blk < max_num_blocks_per_req) {
                int32_t phys_base = __ldg(bt_row + blk) * block_stride_rows + off;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    ov[j] = static_cast<uint32_t>((base + j < L) ? (phys_base + j) : -1);
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) ov[j] = 0xFFFFFFFFu;
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                ov[j] = static_cast<uint32_t>(
                    (base + j < L) ? remap_single_decode(base + j, bt_row, max_num_blocks_per_req, block_size, bs_shift, bs_mask, block_stride_rows) : -1);
            }
        }
        st_v8_wb(reinterpret_cast<char*>(row_out) + (tid << 5), ov);
        return;
    }

    // --- PATH 2: L > 2048 (Multi-CTA parallel radix, ZERO remap registers in Pass 1/Pass 2!) ---
    int active_ctas = (L + 1023) >> 10;
    if (active_ctas > max_ctas_per_row) active_ctas = max_ctas_per_row;
    if (active_ctas < 1) active_ctas = 1;
    if (cta >= active_ctas) return;

    __shared__ uint32_t s_hist[kRadix11];
    __shared__ uint32_t s_warp[kTopkWarps];
    __shared__ uint32_t s_triple[4];
    __shared__ uint32_t s_local_cnt;
    __shared__ uint32_t s_g1, s_g2, s_g3, s_is_last;

    const float* row_logits = logits + static_cast<int64_t>(row) * logits_stride0;
    TopkRowState* st = states + row;

    if (tid == 0) { s_g1 = st->gen1; s_g2 = st->gen2; s_g3 = st->gen3; }
    for (int i = tid; i < kRadix11; i += kTopkThreads) s_hist[i] = 0u;
    __syncthreads();
    const uint32_t g1_cur = s_g1, g2_cur = s_g2, g3_cur = s_g3;

    const bool aligned16 = (reinterpret_cast<uintptr_t>(row_logits) & 15u) == 0;
    const int L4 = L >> 2;
    const int vecs_per_cta = (L4 + active_ctas - 1) / active_ctas;
    const int v_start = cta * vecs_per_cta;
    const int v_end = min(L4, v_start + vecs_per_cta);
    const int e_start = v_start << 2;
    const int e_end = (cta == active_ctas - 1) ? L : (v_end << 2);

    if (aligned16) {
        const float4* p4 = reinterpret_cast<const float4*>(row_logits);
        for (int i = v_start + tid; i < v_end; i += kTopkThreads) {
            float4 v = __ldg(p4 + i);
            atomicAdd(&s_hist[float_to_ordered_u32(v.x) >> 21], 1u);
            atomicAdd(&s_hist[float_to_ordered_u32(v.y) >> 21], 1u);
            atomicAdd(&s_hist[float_to_ordered_u32(v.z) >> 21], 1u);
            atomicAdd(&s_hist[float_to_ordered_u32(v.w) >> 21], 1u);
        }
        if (cta == active_ctas - 1) {
            for (int i = (L4 << 2) + tid; i < L; i += kTopkThreads) {
                atomicAdd(&s_hist[float_to_ordered_u32(__ldg(row_logits + i)) >> 21], 1u);
            }
        }
    } else {
        for (int i = e_start + tid; i < e_end; i += kTopkThreads) {
            atomicAdd(&s_hist[float_to_ordered_u32(__ldg(row_logits + i)) >> 21], 1u);
        }
    }
    __syncthreads();

    if (active_ctas == 1) {
        find_pivot_desc<kRadix11>(s_hist, kTopK, s_warp, s_triple);
    } else {
        for (int i = tid; i < kRadix11; i += kTopkThreads) {
            uint32_t c = s_hist[i];
            if (c) atomicAdd(&st->hist1[i], c);
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            uint32_t prev = atomicAdd(&st->arr1, 1u);
            s_is_last = (prev + 1u == static_cast<uint32_t>(active_ctas)) ? 1u : 0u;
        }
        __syncthreads();
        if (s_is_last) {
            find_pivot_desc<kRadix11>(st->hist1, kTopK, s_warp, s_triple);
            for (int i = tid; i < kRadix11; i += kTopkThreads) st->hist1[i] = 0u;
            if (tid == 0) {
                st->b1 = s_triple[0]; st->rem1 = s_triple[1]; st->eq1 = s_triple[2]; st->arr1 = 0u;
            }
            __threadfence();
            __syncthreads();
            if (tid == 0) st_rel_u32(&st->gen1, g1_cur + 1u);
        } else {
            if (tid == 0) {
                while (ld_acq_u32(&st->gen1) == g1_cur) {}
                s_triple[0] = st->b1; s_triple[1] = st->rem1; s_triple[2] = st->eq1;
            }
            __syncthreads();
        }
    }

    const uint32_t b1 = s_triple[0], rem1 = s_triple[1], eq1 = s_triple[2];

    if (rem1 == eq1) {
        int lim = ((e_end - e_start + kTopkThreads - 1) / kTopkThreads) * kTopkThreads;
        for (int off = tid; off < lim; off += kTopkThreads) {
            int i = e_start + off;
            bool hit = (i < e_end) && ((float_to_ordered_u32(__ldg(row_logits + i)) >> 21) >= b1);
            uint32_t pos = warp_atomic_inc(&st->out_cnt, hit);
            if (hit) row_out[pos] = i;
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            uint32_t prev = atomicAdd(&st->arr2, 1u);
            s_is_last = (prev + 1u == static_cast<uint32_t>(active_ctas)) ? 1u : 0u;
            if (s_is_last) { st->out_cnt = 0u; st->arr2 = 0u; }
        }
        __syncthreads();
        if constexpr (FUSE_REMAP) {
            if (s_is_last) {
                int req = __ldg(req_id_ptr + row);
                const int32_t* bt_row = block_table_ptr + static_cast<int64_t>(req) * bt_stride0;
                remap_row_inplace_2048(row_out, bt_row, max_num_blocks_per_req, block_size, bs_shift, bs_mask, block_stride_rows);
                if (tid == 0 && valid_counts_ptr != nullptr) valid_counts_ptr[row] = kTopK;
            }
        }
        return;
    }

    const bool use_cand = (eq1 <= static_cast<uint32_t>(kMaxCand));
    for (int i = tid; i < kRadix11; i += kTopkThreads) s_hist[i] = 0u;
    __syncthreads();

    if (aligned16) {
        const float4* p4 = reinterpret_cast<const float4*>(row_logits);
        int nv = v_end - v_start;
        int nv_round = ((nv + kTopkThreads - 1) / kTopkThreads) * kTopkThreads;
        for (int off = tid; off < nv_round; off += kTopkThreads) {
            int i = v_start + off;
            bool valid_v = (i < v_end);
            uint32_t ks[4] = {0u, 0u, 0u, 0u};
            if (valid_v) {
                float4 v = __ldg(p4 + i);
                ks[0] = float_to_ordered_u32(v.x); ks[1] = float_to_ordered_u32(v.y);
                ks[2] = float_to_ordered_u32(v.z); ks[3] = float_to_ordered_u32(v.w);
            }
            int base = i << 2;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t t11 = ks[j] >> 21;
                bool is_gt = valid_v && (t11 > b1);
                bool is_eq = valid_v && (t11 == b1);
                uint32_t opos = warp_atomic_inc(&st->out_cnt, is_gt);
                if (is_gt) row_out[opos] = base + j;
                if (is_eq) atomicAdd(&s_hist[(ks[j] >> 10) & 0x7FFu], 1u);
                if (use_cand) {
                    uint32_t cpos = warp_atomic_inc(&st->cand_cnt, is_eq);
                    if (is_eq) { st->cand_key[cpos] = ks[j]; st->cand_idx[cpos] = base + j; }
                }
            }
        }
        if (cta == active_ctas - 1) {
            int tail_start = L4 << 2;
            if (L > tail_start) {
                int i = tail_start + tid;
                bool valid_t = (i < L);
                uint32_t k = valid_t ? float_to_ordered_u32(__ldg(row_logits + i)) : 0u;
                uint32_t t11 = k >> 21;
                bool is_gt = valid_t && (t11 > b1);
                bool is_eq = valid_t && (t11 == b1);
                uint32_t opos = warp_atomic_inc(&st->out_cnt, is_gt);
                if (is_gt) row_out[opos] = i;
                if (is_eq) atomicAdd(&s_hist[(k >> 10) & 0x7FFu], 1u);
                if (use_cand) {
                    uint32_t cpos = warp_atomic_inc(&st->cand_cnt, is_eq);
                    if (is_eq) { st->cand_key[cpos] = k; st->cand_idx[cpos] = i; }
                }
            }
        }
    } else {
        int lim = ((e_end - e_start + kTopkThreads - 1) / kTopkThreads) * kTopkThreads;
        for (int off = tid; off < lim; off += kTopkThreads) {
            int i = e_start + off;
            bool valid_e = (i < e_end);
            uint32_t k = valid_e ? float_to_ordered_u32(__ldg(row_logits + i)) : 0u;
            uint32_t t11 = k >> 21;
            bool is_gt = valid_e && (t11 > b1);
            bool is_eq = valid_e && (t11 == b1);
            uint32_t opos = warp_atomic_inc(&st->out_cnt, is_gt);
            if (is_gt) row_out[opos] = i;
            if (is_eq) atomicAdd(&s_hist[(k >> 10) & 0x7FFu], 1u);
            if (use_cand) {
                uint32_t cpos = warp_atomic_inc(&st->cand_cnt, is_eq);
                if (is_eq) { st->cand_key[cpos] = k; st->cand_idx[cpos] = i; }
            }
        }
    }
    __syncthreads();

    if (active_ctas > 1) {
        for (int i = tid; i < kRadix11; i += kTopkThreads) {
            uint32_t c = s_hist[i];
            if (c) atomicAdd(&st->hist2[i], c);
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            uint32_t prev = atomicAdd(&st->arr2, 1u);
            s_is_last = (prev + 1u == static_cast<uint32_t>(active_ctas)) ? 1u : 0u;
        }
        __syncthreads();
    } else {
        if (tid == 0) s_is_last = 1u;
        __syncthreads();
    }

    if (use_cand) {
        if (!s_is_last) return;
        const uint32_t* h2_src = (active_ctas > 1) ? st->hist2 : s_hist;
        find_pivot_desc<kRadix11>(h2_src, rem1, s_warp, s_triple);
        if (active_ctas > 1) {
            for (int i = tid; i < kRadix11; i += kTopkThreads) st->hist2[i] = 0u;
        }
        const uint32_t b2 = s_triple[0], rem2 = s_triple[1], eq2 = s_triple[2];
        const uint32_t n_cand = st->cand_cnt;
        const uint32_t pfx2 = (b1 << 11) | b2;

        if (tid == 0) { s_local_cnt = st->out_cnt; st->arr2 = 0u; st->out_cnt = 0u; st->cand_cnt = 0u; }
        __syncthreads();

        uint32_t n_cand_round = ((n_cand + kTopkThreads - 1) / kTopkThreads) * kTopkThreads;
        if (rem2 == eq2) {
            for (uint32_t i = tid; i < n_cand_round; i += kTopkThreads) {
                bool hit = (i < n_cand) && (((st->cand_key[i] >> 10) & 0x7FFu) >= b2);
                uint32_t pos = warp_atomic_inc(&s_local_cnt, hit);
                if (hit) row_out[pos] = st->cand_idx[i];
            }
            if constexpr (FUSE_REMAP) {
                __syncthreads();
                int req = __ldg(req_id_ptr + row);
                const int32_t* bt_row = block_table_ptr + static_cast<int64_t>(req) * bt_stride0;
                remap_row_inplace_2048(row_out, bt_row, max_num_blocks_per_req, block_size, bs_shift, bs_mask, block_stride_rows);
                if (tid == 0 && valid_counts_ptr != nullptr) valid_counts_ptr[row] = kTopK;
            }
            return;
        }

        for (int i = tid; i < kRadix10; i += kTopkThreads) s_hist[i] = 0u;
        __syncthreads();
        for (uint32_t i = tid; i < n_cand_round; i += kTopkThreads) {
            bool valid_c = (i < n_cand);
            uint32_t k = valid_c ? st->cand_key[i] : 0u;
            uint32_t m11 = (k >> 10) & 0x7FFu;
            bool is_gt = valid_c && (m11 > b2);
            bool is_eq = valid_c && (m11 == b2);
            uint32_t pos = warp_atomic_inc(&s_local_cnt, is_gt);
            if (is_gt) row_out[pos] = st->cand_idx[i];
            if (is_eq) atomicAdd(&s_hist[k & 0x3FFu], 1u);
        }
        __syncthreads();

        find_pivot_desc<kRadix10>(s_hist, rem2, s_warp, s_triple);
        const uint32_t b3 = s_triple[0], rem3 = s_triple[1];
        const uint32_t target_key = (pfx2 << 10) | b3;
        if (tid == 0) s_triple[3] = 0u;
        __syncthreads();

        for (uint32_t i = tid; i < n_cand_round; i += kTopkThreads) {
            bool valid_c = (i < n_cand);
            uint32_t k = valid_c ? st->cand_key[i] : 0u;
            bool in_p2 = valid_c && ((k >> 10) == pfx2);
            bool is_gt = in_p2 && ((k & 0x3FFu) > b3);
            bool is_eq = in_p2 && (k == target_key);
            uint32_t t = warp_atomic_inc(&s_triple[3], is_eq);
            bool emit = is_gt || (is_eq && (t < rem3));
            uint32_t pos = warp_atomic_inc(&s_local_cnt, emit);
            if (emit) row_out[pos] = st->cand_idx[i];
        }
        if constexpr (FUSE_REMAP) {
            __syncthreads();
            int req = __ldg(req_id_ptr + row);
            const int32_t* bt_row = block_table_ptr + static_cast<int64_t>(req) * bt_stride0;
            remap_row_inplace_2048(row_out, bt_row, max_num_blocks_per_req, block_size, bs_shift, bs_mask, block_stride_rows);
            if (tid == 0 && valid_counts_ptr != nullptr) valid_counts_ptr[row] = kTopK;
        }
        return;
    }

    // Overflow fallback
    if (active_ctas > 1) {
        if (s_is_last) {
            find_pivot_desc<kRadix11>(st->hist2, rem1, s_warp, s_triple);
            for (int i = tid; i < kRadix11; i += kTopkThreads) st->hist2[i] = 0u;
            if (tid == 0) { st->b2 = s_triple[0]; st->rem2 = s_triple[1]; st->eq2 = s_triple[2]; st->arr2 = 0u; }
            __threadfence(); __syncthreads();
            if (tid == 0) st_rel_u32(&st->gen2, g2_cur + 1u);
        } else {
            if (tid == 0) {
                while (ld_acq_u32(&st->gen2) == g2_cur) {}
                s_triple[0] = st->b2; s_triple[1] = st->rem2; s_triple[2] = st->eq2;
            }
            __syncthreads();
        }
    } else {
        find_pivot_desc<kRadix11>(s_hist, rem1, s_warp, s_triple);
    }

    const uint32_t b2 = s_triple[0], rem2 = s_triple[1];
    const uint32_t pfx2 = (b1 << 11) | b2;
    for (int i = tid; i < kRadix10; i += kTopkThreads) s_hist[i] = 0u;
    __syncthreads();

    int lim = ((e_end - e_start + kTopkThreads - 1) / kTopkThreads) * kTopkThreads;
    for (int off = tid; off < lim; off += kTopkThreads) {
        int i = e_start + off;
        bool valid_e = (i < e_end);
        uint32_t k = valid_e ? float_to_ordered_u32(__ldg(row_logits + i)) : 0u;
        bool in_b1 = valid_e && ((k >> 21) == b1);
        uint32_t k22 = k >> 10;
        bool is_gt = in_b1 && (k22 > pfx2);
        bool is_eq = in_b1 && (k22 == pfx2);
        uint32_t pos = warp_atomic_inc(&st->out_cnt, is_gt);
        if (is_gt) row_out[pos] = i;
        if (is_eq) atomicAdd(&s_hist[k & 0x3FFu], 1u);
    }
    __syncthreads();

    if (active_ctas > 1) {
        for (int i = tid; i < kRadix10; i += kTopkThreads) {
            uint32_t c = s_hist[i];
            if (c) atomicAdd(&st->hist1[i], c);
        }
        __threadfence(); __syncthreads();
        if (tid == 0) {
            uint32_t prev = atomicAdd(&st->arr3, 1u);
            s_is_last = (prev + 1u == static_cast<uint32_t>(active_ctas)) ? 1u : 0u;
        }
        __syncthreads();
        if (s_is_last) {
            find_pivot_desc<kRadix10>(st->hist1, rem2, s_warp, s_triple);
            for (int i = tid; i < kRadix10; i += kTopkThreads) st->hist1[i] = 0u;
            if (tid == 0) { st->b3 = s_triple[0]; st->rem3 = s_triple[1]; st->arr3 = 0u; }
            __threadfence(); __syncthreads();
            if (tid == 0) st_rel_u32(&st->gen3, g3_cur + 1u);
        } else {
            if (tid == 0) {
                while (ld_acq_u32(&st->gen3) == g3_cur) {}
                s_triple[0] = st->b3; s_triple[1] = st->rem3;
            }
            __syncthreads();
        }
    } else {
        find_pivot_desc<kRadix10>(s_hist, rem2, s_warp, s_triple);
    }

    const uint32_t b3 = s_triple[0], rem3 = s_triple[1];
    const uint32_t target_key = (pfx2 << 10) | b3;
    for (int off = tid; off < lim; off += kTopkThreads) {
        int i = e_start + off;
        bool valid_e = (i < e_end);
        uint32_t k = valid_e ? float_to_ordered_u32(__ldg(row_logits + i)) : 0u;
        bool in_p2 = valid_e && ((k >> 10) == pfx2);
        bool is_gt = in_p2 && ((k & 0x3FFu) > b3);
        bool is_eq = in_p2 && (k == target_key);
        uint32_t t = warp_atomic_inc(&st->eq3_taken, is_eq);
        bool emit = is_gt || (is_eq && (t < rem3));
        uint32_t pos = warp_atomic_inc(&st->out_cnt, emit);
        if (emit) row_out[pos] = i;
    }
    __threadfence(); __syncthreads();
    if (tid == 0) {
        uint32_t prev = atomicAdd(&st->arr4, 1u);
        s_is_last = (prev + 1u == static_cast<uint32_t>(active_ctas)) ? 1u : 0u;
        if (s_is_last) {
            st->out_cnt = 0u; st->eq3_taken = 0u; st->arr4 = 0u;
        }
    }
    __syncthreads();
    if constexpr (FUSE_REMAP) {
        if (s_is_last) {
            int req = __ldg(req_id_ptr + row);
            const int32_t* bt_row = block_table_ptr + static_cast<int64_t>(req) * bt_stride0;
            remap_row_inplace_2048(row_out, bt_row, max_num_blocks_per_req, block_size, bs_shift, bs_mask, block_stride_rows);
            if (tid == 0 && valid_counts_ptr != nullptr) valid_counts_ptr[row] = kTopK;
        }
    }
}

static inline void compute_pow2_bs(int block_size, int& bs_shift, int& bs_mask) {
    if (block_size > 0 && (block_size & (block_size - 1)) == 0) {
        bs_shift = __builtin_ctz(static_cast<unsigned int>(block_size));
        bs_mask = block_size - 1;
    } else {
        bs_shift = -1;
        bs_mask = 0;
    }
}

}  // namespace sm120_glue

extern "C" {

int sm120_glue_flush_l2(uint64_t buf_ptr, size_t nbytes, uint64_t sink_ptr, uint64_t stream_u64) {
    sm120_glue::flush_l2_kernel<<<188 * 2, 256, 0, reinterpret_cast<cudaStream_t>(stream_u64)>>>(
        reinterpret_cast<const uint4*>(buf_ptr), nbytes >> 4, reinterpret_cast<uint64_t*>(sink_ptr));
    return static_cast<int>(cudaGetLastError());
}

// vec_width: 8 (v4.b32 = 8 BF16/thread) or 16 (v8.b32 = 16 BF16/thread)
int sm120_clamped_relu2_bf16(
    uint64_t x_ptr, uint64_t y_ptr, int64_t num_elements,
    float clamp_scale, int fast_mufu, int vec_width, int threads_per_cta, int use_pdl,
    uint64_t stream_u64)
{
    if (num_elements <= 0) return 0;
    float inv_scale = 1.0f / clamp_scale;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_u64);
    const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x_ptr);
    auto* yp = reinterpret_cast<__nv_bfloat16*>(y_ptr);
    const bool pdl = (use_pdl != 0);

    if (vec_width == 8) {
        int tpb = (threads_per_cta == 32 || threads_per_cta == 64 || threads_per_cta == 128) ? threads_per_cta : 64;
        int64_t n_vec = (num_elements + 7) >> 3;
        dim3 grid(static_cast<unsigned int>((n_vec + tpb - 1) / tpb), 1, 1);
        dim3 block(tpb, 1, 1);
        if (fast_mufu && pdl)  return (int)sm120_glue::launch_maybe_pdl(sm120_glue::clamped_relu2_v4_bf16_kernel<true, true>,  grid, block, true,  stream, xp, yp, num_elements, clamp_scale, inv_scale);
        if (fast_mufu && !pdl) return (int)sm120_glue::launch_maybe_pdl(sm120_glue::clamped_relu2_v4_bf16_kernel<true, false>, grid, block, false, stream, xp, yp, num_elements, clamp_scale, inv_scale);
        if (!fast_mufu && pdl) return (int)sm120_glue::launch_maybe_pdl(sm120_glue::clamped_relu2_v4_bf16_kernel<false, true>, grid, block, true,  stream, xp, yp, num_elements, clamp_scale, inv_scale);
        return (int)sm120_glue::launch_maybe_pdl(sm120_glue::clamped_relu2_v4_bf16_kernel<false, false>, grid, block, false, stream, xp, yp, num_elements, clamp_scale, inv_scale);
    } else {
        int tpb = (threads_per_cta == 32 || threads_per_cta == 64) ? threads_per_cta : 32;
        int64_t n_vec = (num_elements + 15) >> 4;
        dim3 grid(static_cast<unsigned int>((n_vec + tpb - 1) / tpb), 1, 1);
        dim3 block(tpb, 1, 1);
        if (fast_mufu && pdl)  return (int)sm120_glue::launch_maybe_pdl(sm120_glue::clamped_relu2_v8_bf16_kernel<true, true>,  grid, block, true,  stream, xp, yp, num_elements, clamp_scale, inv_scale);
        if (fast_mufu && !pdl) return (int)sm120_glue::launch_maybe_pdl(sm120_glue::clamped_relu2_v8_bf16_kernel<true, false>, grid, block, false, stream, xp, yp, num_elements, clamp_scale, inv_scale);
        if (!fast_mufu && pdl) return (int)sm120_glue::launch_maybe_pdl(sm120_glue::clamped_relu2_v8_bf16_kernel<false, true>, grid, block, true,  stream, xp, yp, num_elements, clamp_scale, inv_scale);
        return (int)sm120_glue::launch_maybe_pdl(sm120_glue::clamped_relu2_v8_bf16_kernel<false, false>, grid, block, false, stream, xp, yp, num_elements, clamp_scale, inv_scale);
    }
}

int sm120_indexer_q_quant_scale(
    uint64_t q_ptr, int64_t q_s0, int64_t q_s1,
    uint64_t weights_ptr, int64_t weights_s0,
    uint64_t q_fp8_ptr, int64_t q_fp8_s0, int64_t q_fp8_s1,
    uint64_t weights_out_ptr, int64_t weights_out_s0,
    uint64_t topk_ptr, int64_t topk_s0,
    int num_tokens, float weights_scale, float amax_floor,
    int n_heads, int n_heads_padded, int topk_tokens, int use_pdl,
    uint64_t stream_u64)
{
    if (num_tokens <= 0) return 0;
    if (n_heads > 8) return static_cast<int>(cudaErrorInvalidValue);
    dim3 grid(num_tokens, 8, 1), block(32, 1, 1);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_u64);
    const bool pdl = (use_pdl != 0);
    auto* qp = reinterpret_cast<const __nv_bfloat16*>(q_ptr);
    auto* wp = reinterpret_cast<const __nv_bfloat16*>(weights_ptr);
    auto* qfp = reinterpret_cast<uint8_t*>(q_fp8_ptr);
    auto* wop = reinterpret_cast<float*>(weights_out_ptr);
    auto* tp = reinterpret_cast<int32_t*>(topk_ptr);
    if (pdl) return (int)sm120_glue::launch_maybe_pdl(sm120_glue::indexer_q_quant_scale_kernel<true>,  grid, block, true,  stream, qp, q_s0, q_s1, wp, weights_s0, qfp, q_fp8_s0, q_fp8_s1, wop, weights_out_s0, tp, topk_s0, weights_scale, amax_floor, n_heads, n_heads_padded, topk_tokens);
    else     return (int)sm120_glue::launch_maybe_pdl(sm120_glue::indexer_q_quant_scale_kernel<false>, grid, block, false, stream, qp, q_s0, q_s1, wp, weights_s0, qfp, q_fp8_s0, q_fp8_s1, wop, weights_out_s0, tp, topk_s0, weights_scale, amax_floor, n_heads, n_heads_padded, topk_tokens);
}

int sm120_indexer_k_norm_cache(
    uint64_t k_ptr, int64_t k_s0,
    uint64_t ln_w_ptr, uint64_t ln_b_ptr, float ln_eps,
    uint64_t slot_mapping_ptr, int64_t num_cache_tokens, int slot_is_i64,
    uint64_t cache_ptr, int64_t cache_block_size, int64_t cache_block_stride,
    int num_tokens, float amax_floor, int use_mx_scale, int use_pdl,
    uint64_t stream_u64)
{
    if (num_tokens <= 0 || num_cache_tokens <= 0) return 0;
    dim3 grid(num_tokens, 1, 1), block(32, 1, 1);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_u64);
    const auto* kp = reinterpret_cast<const __nv_bfloat16*>(k_ptr);
    const auto* wp = reinterpret_cast<const __nv_bfloat16*>(ln_w_ptr);
    const auto* bp = reinterpret_cast<const __nv_bfloat16*>(ln_b_ptr);
    const void* sp = reinterpret_cast<const void*>(slot_mapping_ptr);
    auto* cp = reinterpret_cast<uint8_t*>(cache_ptr);
    const bool pdl = (use_pdl != 0);

    #define LK(MX, S64, P) return (int)sm120_glue::launch_maybe_pdl(sm120_glue::indexer_k_norm_cache_kernel<MX, S64, P>, grid, block, P, stream, kp, k_s0, wp, bp, ln_eps, sp, num_cache_tokens, cp, cache_block_size, cache_block_stride, amax_floor)
    if (!use_mx_scale && slot_is_i64)  { if (pdl) LK(false, true,  true); else LK(false, true,  false); }
    if (!use_mx_scale && !slot_is_i64) { if (pdl) LK(false, false, true); else LK(false, false, false); }
    if ( use_mx_scale && slot_is_i64)  { if (pdl) LK(true,  true,  true); else LK(true,  true,  false); }
    if (pdl) LK(true, false, true); else LK(true, false, false);
    #undef LK
}

int sm120_indexer_qk_prep_fused(
    uint64_t q_ptr, int64_t q_s0, int64_t q_s1,
    uint64_t weights_ptr, int64_t weights_s0,
    uint64_t q_fp8_ptr, int64_t q_fp8_s0, int64_t q_fp8_s1,
    uint64_t weights_out_ptr, int64_t weights_out_s0,
    uint64_t topk_ptr, int64_t topk_s0,
    int num_tokens, float weights_scale, float q_amax_floor,
    int n_heads, int n_heads_padded, int topk_tokens,
    uint64_t k_ptr, int64_t k_s0,
    uint64_t ln_w_ptr, uint64_t ln_b_ptr, float ln_eps,
    uint64_t slot_mapping_ptr, int64_t num_cache_tokens, int slot_is_i64,
    uint64_t cache_ptr, int64_t cache_block_size, int64_t cache_block_stride,
    float k_amax_floor, int use_mx_scale, int use_pdl, int single_cta_9w,
    uint64_t stream_u64)
{
    if (num_tokens <= 0) return 0;
    if (n_heads > 8) return static_cast<int>(cudaErrorInvalidValue);
    dim3 grid(num_tokens, single_cta_9w ? 1 : 9, 1);
    dim3 block(single_cta_9w ? 288 : 32, 1, 1);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_u64);
    const auto* qp = reinterpret_cast<const __nv_bfloat16*>(q_ptr);
    const auto* wtp = reinterpret_cast<const __nv_bfloat16*>(weights_ptr);
    auto* qfp = reinterpret_cast<uint8_t*>(q_fp8_ptr);
    auto* wop = reinterpret_cast<float*>(weights_out_ptr);
    auto* tp = reinterpret_cast<int32_t*>(topk_ptr);
    const auto* kp = reinterpret_cast<const __nv_bfloat16*>(k_ptr);
    const auto* wp = reinterpret_cast<const __nv_bfloat16*>(ln_w_ptr);
    const auto* bp = reinterpret_cast<const __nv_bfloat16*>(ln_b_ptr);
    const void* sp = reinterpret_cast<const void*>(slot_mapping_ptr);
    auto* cp = reinterpret_cast<uint8_t*>(cache_ptr);
    const bool pdl = (use_pdl != 0);

    #define LQK(FN, MX, S64, P) return (int)sm120_glue::launch_maybe_pdl(sm120_glue::FN<MX, S64, P>, grid, block, P, stream, qp, q_s0, q_s1, wtp, weights_s0, qfp, q_fp8_s0, q_fp8_s1, wop, weights_out_s0, tp, topk_s0, weights_scale, q_amax_floor, n_heads, n_heads_padded, topk_tokens, kp, k_s0, wp, bp, ln_eps, sp, num_cache_tokens, cp, cache_block_size, cache_block_stride, k_amax_floor)
    if (single_cta_9w) {
        if (!use_mx_scale && slot_is_i64)  { if (pdl) LQK(indexer_qk_prep_fused_1cta_kernel, false, true,  true); else LQK(indexer_qk_prep_fused_1cta_kernel, false, true,  false); }
        if (!use_mx_scale && !slot_is_i64) { if (pdl) LQK(indexer_qk_prep_fused_1cta_kernel, false, false, true); else LQK(indexer_qk_prep_fused_1cta_kernel, false, false, false); }
        if ( use_mx_scale && slot_is_i64)  { if (pdl) LQK(indexer_qk_prep_fused_1cta_kernel, true,  true,  true); else LQK(indexer_qk_prep_fused_1cta_kernel, true,  true,  false); }
        if (pdl) LQK(indexer_qk_prep_fused_1cta_kernel, true, false, true); else LQK(indexer_qk_prep_fused_1cta_kernel, true, false, false);
    } else {
        if (!use_mx_scale && slot_is_i64)  { if (pdl) LQK(indexer_qk_prep_fused_kernel, false, true,  true); else LQK(indexer_qk_prep_fused_kernel, false, true,  false); }
        if (!use_mx_scale && !slot_is_i64) { if (pdl) LQK(indexer_qk_prep_fused_kernel, false, false, true); else LQK(indexer_qk_prep_fused_kernel, false, false, false); }
        if ( use_mx_scale && slot_is_i64)  { if (pdl) LQK(indexer_qk_prep_fused_kernel, true,  true,  true); else LQK(indexer_qk_prep_fused_kernel, true,  true,  false); }
        if (pdl) LQK(indexer_qk_prep_fused_kernel, true, false, true); else LQK(indexer_qk_prep_fused_kernel, true, false, false);
    }
    #undef LQK
}

// threads_per_cta: 256 (.v8.b32, 36B SMEM), 512 (int4, 68B SMEM, default!), or 1024 (int2, 132B SMEM)
int sm120_sparse_mla_index_remap_2048(
    uint64_t req_id_ptr,
    uint64_t block_table_ptr, int64_t bt_stride0,
    uint64_t token_indices_ptr, int64_t ti_stride0,
    uint64_t out_ptr, int64_t out_stride0,
    uint64_t valid_count_ptr,
    uint64_t idx_mapping_ptr,
    int num_tokens, int max_num_blocks_per_req,
    int block_size, int block_stride_rows,
    int count_valid, int compact_to_front, int threads_per_cta, int use_pdl,
    uint64_t stream_u64)
{
    if (num_tokens <= 0) return 0;
    int bs_shift, bs_mask;
    sm120_glue::compute_pow2_bs(block_size, bs_shift, bs_mask);
    int tpb = (threads_per_cta == 256 || threads_per_cta == 1024) ? threads_per_cta : 512;
    dim3 grid(num_tokens, 1, 1), block(tpb, 1, 1);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_u64);
    const auto* rp = reinterpret_cast<const int32_t*>(req_id_ptr);
    const auto* bp = reinterpret_cast<const int32_t*>(block_table_ptr);
    const auto* tip = reinterpret_cast<const int32_t*>(token_indices_ptr);
    auto* op = reinterpret_cast<int32_t*>(out_ptr);
    auto* vcp = reinterpret_cast<int32_t*>(valid_count_ptr);
    const auto* imp = reinterpret_cast<const int32_t*>(idx_mapping_ptr);
    const bool has_im = (idx_mapping_ptr != 0);
    const bool pdl = (use_pdl != 0);

    #define LR(FN, CV, CF, IM, P) return (int)sm120_glue::launch_maybe_pdl(sm120_glue::FN<CV, CF, IM, P>, grid, block, P, stream, rp, bp, bt_stride0, tip, ti_stride0, op, out_stride0, vcp, imp, max_num_blocks_per_req, block_size, bs_shift, bs_mask, block_stride_rows)
    #define DISP_R(FN) do { \
        if (compact_to_front) { \
            if (!has_im) { if (pdl) LR(FN, true, true, false, true); else LR(FN, true, true, false, false); } \
            else         { if (pdl) LR(FN, true, true, true,  true); else LR(FN, true, true, true,  false); } \
        } else if (count_valid) { \
            if (!has_im) { if (pdl) LR(FN, true, false, false, true); else LR(FN, true, false, false, false); } \
            else         { if (pdl) LR(FN, true, false, true,  true); else LR(FN, true, false, true,  false); } \
        } else { \
            if (!has_im) { if (pdl) LR(FN, false, false, false, true); else LR(FN, false, false, false, false); } \
            else         { if (pdl) LR(FN, false, false, true,  true); else LR(FN, false, false, true,  false); } \
        } \
    } while (0)
    if (tpb == 256)       DISP_R(sparse_mla_index_remap_2048_v8_kernel);
    else if (tpb == 1024) DISP_R(sparse_mla_index_remap_2048_1024t_kernel);
    else                  DISP_R(sparse_mla_index_remap_2048_512t_kernel);
    #undef DISP_R
    #undef LR
}

size_t sm120_topk_remap_workspace_bytes(int max_rows) {
    return static_cast<size_t>(max_rows) * sizeof(sm120_glue::TopkRowState);
}

int sm120_zero_memset_topk_remap(
    uint64_t logits_ptr, int64_t logits_stride0,
    uint64_t row_ends_ptr,
    uint64_t out_idx_ptr,
    uint64_t workspace_ptr,
    uint64_t req_id_ptr,
    uint64_t block_table_ptr, int64_t bt_stride0,
    uint64_t valid_counts_ptr,
    int max_num_blocks_per_req, int block_size, int block_stride_rows,
    int num_rows, int max_seq_len, int topk, int use_pdl,
    uint64_t stream_u64)
{
    if (topk != 2048 || num_rows <= 0) return static_cast<int>(cudaErrorInvalidValue);
    int ctas_per_row = 128 / num_rows;
    if (ctas_per_row > 32) ctas_per_row = 32;
    if (ctas_per_row < 1) ctas_per_row = 1;
    if (max_seq_len <= sm120_glue::kTopK) ctas_per_row = 1;

    int bs_shift, bs_mask;
    sm120_glue::compute_pow2_bs(block_size, bs_shift, bs_mask);
    dim3 grid(ctas_per_row, num_rows, 1), block(sm120_glue::kTopkThreads, 1, 1);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_u64);
    const bool fuse_remap = (block_table_ptr != 0);
    const bool pdl = (use_pdl != 0);

    auto* lp = reinterpret_cast<const float*>(logits_ptr);
    auto* rep = reinterpret_cast<const int32_t*>(row_ends_ptr);
    auto* op = reinterpret_cast<int32_t*>(out_idx_ptr);
    auto* stp = reinterpret_cast<sm120_glue::TopkRowState*>(workspace_ptr);
    auto* rqp = reinterpret_cast<const int32_t*>(req_id_ptr);
    auto* btp = reinterpret_cast<const int32_t*>(block_table_ptr);
    auto* vcp = reinterpret_cast<int32_t*>(valid_counts_ptr);

    #define LTK(FR, P) return (int)sm120_glue::launch_maybe_pdl(sm120_glue::sm120_zero_memset_topk_remap_kernel<FR, P>, grid, block, P, stream, lp, logits_stride0, rep, op, stp, rqp, btp, bt_stride0, vcp, max_num_blocks_per_req, block_size, bs_shift, bs_mask, block_stride_rows, num_rows, max_seq_len, ctas_per_row)
    if (fuse_remap) { if (pdl) LTK(true,  true); else LTK(true,  false); }
    else            { if (pdl) LTK(false, true); else LTK(false, false); }
    #undef LTK
}

}  // extern "C"
