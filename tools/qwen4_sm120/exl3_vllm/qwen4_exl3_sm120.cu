// SPDX-License-Identifier: Apache-2.0
// qwen4_exl3_sm120.cu — SM120 Blackwell CUDA/SASS runtime for Qwen4-35B-A3B EXL3 (MUL1):
//
// 1. Engine A (Routed MoE, T <= 256, CUDA-graph capture-safe):
//    Direct cubit SM120 SASS L2::evict_first decode-wave canons (uk{5,6}_m8w_wk8_k2048_n512 +
//    dk{5,6}_m8g_k512_n2048, .regcount 64, UR6:UR7=0x12f00000 weight LDGSTS.E.BYPASS.128)
//    with fast SMEM slot-builder, register-cached suh/svh stage_in & act, and 8-warp
//    parallel deterministic BF16 gather_out.
//
// 2. Engine B (Dense EXL3 Linears, K in {6, 7}, M = 1..32, CUDA-graph capture-safe):
//    Single-launch fused multi-shard (1..4 shards) multi-row (M_TILE in {1, 2, 4, 8})
//    BF16-native EXL3-MUL1 GEMV with 1 N-tile/warp (8 warps = 128 cols/CTA, <=64-80 regs),
//    D_PIPE=4 cp.async.cg / zero-reg LDG.E.EF.128 weight streaming, dp4a MUL1 dequant,
//    fused Hadamard-128, and last-arriver split-K reduction.
//
// 3. Engine C (Unquantized BF16 Linears, M = 1..16, CUDA-graph capture-safe):
//    Zero-reg LDG.E.NA.128 BF16 multi-row warp-GEMV replacing cutlass_80_wmma / gemvx
//    on hyper_connection.input_mix_weight_up [8192,256], mlp.gate [256,2048],
//    in_proj_ba [64,2048], shared_expert_gate [1,2048], etc.

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <unordered_map>

namespace {

// ============================================================================
// Common helpers: Hadamard-128, MUL1 dp4a dequant, SiLU, PTX loads
// ============================================================================

constexpr float R_SCALE = 0.088388347648f;  // 1/sqrt(128)
constexpr uint32_t MUL1_M  = 0x83DCD12Du;
constexpr uint32_t MAGIC_U = 0x4B000000u;
constexpr float    MAGIC_F = 8389118.0f;
constexpr float    K_INV   = 0.00676727294921875f;
constexpr float    K_RESID = -0.0018157958984375f;

struct __align__(8) half4 {
    half2 x;
    half2 y;
};

struct __align__(8) bf16x4 {
    __nv_bfloat162 x;
    __nv_bfloat162 y;
};

__device__ __forceinline__ uint32_t dp4a_uu(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ float mul1_w_fp32(uint32_t w) {
    uint32_t fb = dp4a_uu(w * MUL1_M, 0x01010101u, MAGIC_U);
    return __uint_as_float(fb) - MAGIC_F;
}

__device__ __forceinline__ uint4 ld_na_v4(const void* ptr) {
    uint4 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr)
    );
    return v;
}

__device__ __forceinline__ void cp_async_cg_16_ef(void* smem_ptr, const void* glob_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const uint64_t l2_ef = 0x12f0000000000000ULL;  // SM120 L2::evict_first policy descriptor
    asm volatile(
        "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(glob_ptr), "l"(l2_ef)
    );
}

__device__ __forceinline__ void cp_async_fence() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void shuffle_had_f4x32(
    float& h0, float& h1, float& h2, float& h3, const int lane
) {
#pragma unroll
    for (int i = 1; i < 32; i <<= 1) {
        float o0 = __shfl_xor_sync(0xffffffffu, h0, i);
        float o1 = __shfl_xor_sync(0xffffffffu, h1, i);
        float o2 = __shfl_xor_sync(0xffffffffu, h2, i);
        float o3 = __shfl_xor_sync(0xffffffffu, h3, i);
        bool neg = (lane & i) != 0;
        h0 = neg ? (o0 - h0) : (h0 + o0);
        h1 = neg ? (o1 - h1) : (h1 + o1);
        h2 = neg ? (o2 - h2) : (h2 + o2);
        h3 = neg ? (o3 - h3) : (h3 + o3);
    }
}

__device__ __forceinline__ void had128_reg(
    float& v0, float& v1, float& v2, float& v3, const int lane
) {
    float s0 = v0 + v1, d0 = v0 - v1;
    float s1 = v2 + v3, d1 = v2 - v3;
    float h0 = s0 + s1, h1 = d0 + d1;
    float h2 = s0 - s1, h3 = d0 - d1;
    shuffle_had_f4x32(h0, h1, h2, h3, lane);
    v0 = h0 * R_SCALE;
    v1 = h1 * R_SCALE;
    v2 = h2 * R_SCALE;
    v3 = h3 * R_SCALE;
}

__device__ __forceinline__ half4 had128_h4(half4 v, int lane) {
    float v0 = __low2float(v.x), v1 = __high2float(v.x);
    float v2 = __low2float(v.y), v3 = __high2float(v.y);
    had128_reg(v0, v1, v2, v3, lane);
    half4 o;
    o.x = __floats2half2_rn(v0, v1);
    o.y = __floats2half2_rn(v2, v3);
    return o;
}

__device__ __forceinline__ half2 silu_h2(const half2& x) {
    half2 one = __float2half2_rn(1.0f);
    half2 e = h2exp(__hneg2(x));
    half2 r = h2rcp(__hadd2(one, e));
    return __hmul2(x, r);
}

// ============================================================================
// ENGINE A: Cubit SM120 direct SASS WIDE MoE (uniform K in {5, 6}, H=2048, I=512)
// ============================================================================

// Launch 0: Fast SMEM-cached slot builder (T <= 32, E = 256, k = 8)
__global__ __launch_bounds__(256)
void q4_wide_build_slots_fast_kernel(
    const void* __restrict__ ids_v,
    const void* __restrict__ wts_v,
    const int64_t* __restrict__ ptab,       // [9, E]
    int* __restrict__ row_map,              // [n_cap, 8]
    int64_t* __restrict__ stab,             // [9 * n_cap]
    int* __restrict__ tok_slots,            // [T, k] -> (slot * 8 + r) or -1
    float* __restrict__ tok_wts,            // [T, k]
    int T, int k, int E, int n_cap,
    int ids_is_i32, int wts_dtype
) {
    __shared__ uint32_t mask[256];
    __shared__ uint32_t base[256];
    __shared__ uint32_t tcnt[32];
    __shared__ int32_t  s_ids[256];         // T*k <= 256
    __shared__ float    s_wts[256];
    __shared__ uint32_t wsum[8];

    const int tid = threadIdx.x;
    const int pairs = T * k;

    mask[tid] = 0u;
    if (tid < T) tcnt[tid] = 0u;
    if (tid < pairs) {
        int e = ids_is_i32 ? ((const int32_t*)ids_v)[tid] : (int)((const int64_t*)ids_v)[tid];
        float w = (wts_dtype == 0) ? ((const float*)wts_v)[tid]
                : (wts_dtype == 1 ? __half2float(((const half*)wts_v)[tid])
                                  : __bfloat162float(((const __nv_bfloat16*)wts_v)[tid]));
        s_ids[tid] = e;
        s_wts[tid] = w;
        tok_slots[tid] = -1;
        tok_wts[tid] = 0.0f;
    }
    __syncthreads();

    if (tid < pairs) {
        const int e = s_ids[tid];
        if (e >= 0 && e < E && s_wts[tid] != 0.0f) {
            const int t = tid / k;
            atomicOr(&mask[e], 1u << t);
        }
    }
    __syncthreads();

    uint32_t m_e = (tid < E) ? mask[tid] : 0u;
    uint32_t ns_e = (uint32_t)((__popc(m_e) + 7) >> 3);

    // 8-warp inclusive prefix sum over 256 experts
    {
        uint32_t v = ns_e;
        const int lane = tid & 31;
        const int warp = tid >> 5;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t n = __shfl_up_sync(0xffffffffu, v, off);
            if (lane >= off) v += n;
        }
        if (lane == 31) wsum[warp] = v;
        __syncthreads();
        if (warp == 0 && lane < 8) {
            uint32_t ws = wsum[lane];
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                uint32_t n = __shfl_up_sync(0xffu, ws, off);
                if (lane >= off) ws += n;
            }
            wsum[lane] = ws;
        }
        __syncthreads();
        uint32_t pref = (warp > 0) ? wsum[warp - 1] : 0u;
        base[tid] = pref + v - ns_e;
    }
    __syncthreads();

    const int n_live = (int)wsum[7];
    const size_t nc = (size_t)n_cap;

    if (tid < E && ns_e > 0) {
        const int e = tid;
        const int s0 = (int)base[e];
        for (int j = 0; j < (int)ns_e; ++j) {
            const int s = s0 + j;
            if (s >= n_cap) break;
            stab[2 * (size_t)s]              = ptab[0 * (size_t)E + e];
            stab[2 * (size_t)s + 1]          = ptab[1 * (size_t)E + e];
            stab[2 * nc + 2 * (size_t)s]     = ptab[2 * (size_t)E + e];
            stab[2 * nc + 2 * (size_t)s + 1] = ptab[3 * (size_t)E + e];
            stab[4 * nc + 2 * (size_t)s]     = ptab[4 * (size_t)E + e];
            stab[4 * nc + 2 * (size_t)s + 1] = ptab[5 * (size_t)E + e];
            stab[6 * nc + s]                 = ptab[6 * (size_t)E + e];
            stab[7 * nc + s]                 = ptab[7 * (size_t)E + e];
            stab[8 * nc + s]                 = ptab[8 * (size_t)E + e];
        }
        int r = 0;
        uint32_t m = m_e;
        while (m) {
            const int t = __ffs((int)m) - 1;
            m &= m - 1u;
            float acc = 0.0f;
            const int p0 = t * k;
            for (int j = 0; j < k; ++j) {
                if (s_ids[p0 + j] == e) acc += s_wts[p0 + j];
            }
            const int s = s0 + (r >> 3);
            if (s < n_cap) {
                const int sr = s * 8 + (r & 7);
                row_map[sr] = t;
                const uint32_t idx = atomicAdd(&tcnt[t], 1u);
                if ((int)idx < k) {
                    tok_slots[p0 + (int)idx] = sr;
                    tok_wts[p0 + (int)idx] = acc;
                }
            }
            ++r;
        }
        for (; r < (int)ns_e * 8; ++r) {
            const int s = s0 + (r >> 3);
            if (s < n_cap) row_map[s * 8 + (r & 7)] = -1;
        }
    }

    // Trailing empty slots: only row_map[s * 8] = -1 is needed! Guarded SASS & stage/act exit immediately.
    for (int s = n_live + tid; s < n_cap; s += 256) {
        row_map[s * 8] = -1;
    }
}

// Launch 1: BF16/FP16 native stage_in — 1 warp per (up_slot, chunk) caches suh ONCE across 8 rows!
template <bool IS_BF16>
__global__ __launch_bounds__(128)
void q4_wide_stage_in_v2_kernel(
    const void* __restrict__ xs_v,
    const int* __restrict__ row_map,
    const uintptr_t* __restrict__ suh_ptrs,
    half* __restrict__ a_had,
    int n_up_slots, int size_k
) {
    const int chunks = size_k >> 7;  // 16
    const int wid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (wid >= n_up_slots * chunks) return;
    const int slot = wid / chunks;
    const int e = slot >> 1;
    if (row_map[e * 8] < 0) return;

    const int off = (wid % chunks) << 7;
    const int lane = threadIdx.x & 31;
    const half4 sc = ((const half4*)(((const half*)suh_ptrs[slot]) + off))[lane];
    const float sc0 = __low2float(sc.x), sc1 = __high2float(sc.x);
    const float sc2 = __low2float(sc.y), sc3 = __high2float(sc.y);
    half* dst_base = a_had + (size_t)slot * 8 * size_k + off;

#pragma unroll
    for (int row = 0; row < 8; ++row) {
        const int tok = row_map[e * 8 + row];
        half* dst = dst_base + (size_t)row * size_k;
        if (tok < 0) {
            ((uint64_t*)dst)[lane] = 0ull;
            continue;
        }
        float v0, v1, v2, v3;
        if constexpr (IS_BF16) {
            bf16x4 xv = ((const bf16x4*)(((const __nv_bfloat16*)xs_v) + (size_t)tok * size_k + off))[lane];
            v0 = __bfloat162float(__low2bfloat16(xv.x)) * sc0;
            v1 = __bfloat162float(__high2bfloat16(xv.x)) * sc1;
            v2 = __bfloat162float(__low2bfloat16(xv.y)) * sc2;
            v3 = __bfloat162float(__high2bfloat16(xv.y)) * sc3;
        } else {
            half4 xv = ((const half4*)(((const half*)xs_v) + (size_t)tok * size_k + off))[lane];
            v0 = __low2float(xv.x) * sc0;
            v1 = __high2float(xv.x) * sc1;
            v2 = __low2float(xv.y) * sc2;
            v3 = __high2float(xv.y) * sc3;
        }
        had128_reg(v0, v1, v2, v3, lane);
        half4 o;
        o.x = __floats2half2_rn(v0, v1);
        o.y = __floats2half2_rn(v2, v3);
        ((half4*)dst)[lane] = o;
    }
}

// Launch 3: WIDE SiLU-gated activation — 1 warp per (slot, chunk) caches svh_g/svh_u/suh_d ONCE!
__global__ __launch_bounds__(128)
void q4_wide_act_v2_kernel(
    const half* __restrict__ c_up,
    half* __restrict__ d_in,
    const int* __restrict__ row_map,
    const uintptr_t* __restrict__ up_svh,
    const uintptr_t* __restrict__ dn_suh,
    int n, int size_i, float act_limit
) {
    const int chunks = size_i >> 7;  // 4
    const int wid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (wid >= n * chunks) return;
    const int e = wid / chunks;
    if (row_map[e * 8] < 0) return;

    const int off = (wid % chunks) << 7;
    const int t = threadIdx.x & 31;
    const size_t rw = (size_t)size_i;

    const half4 sc_g = ((const half4*)(((const half*)up_svh[2 * e]) + off))[t];
    const half4 sc_u = ((const half4*)(((const half*)up_svh[2 * e + 1]) + off))[t];
    const half4 sc_d = ((const half4*)(((const half*)dn_suh[e]) + off))[t];

    for (int row = 0; row < 8; ++row) {
        if (row_map[e * 8 + row] < 0) break;  // live rows are tightly packed from 0..r-1!
        half4 vu = ((const half4*)(c_up + ((size_t)(2 * e + 1) * 8 + row) * rw + off))[t];
        vu = had128_h4(vu, t);
        vu.x = __hmul2(vu.x, sc_u.x);
        vu.y = __hmul2(vu.y, sc_u.y);

        half4 vg = ((const half4*)(c_up + ((size_t)(2 * e) * 8 + row) * rw + off))[t];
        vg = had128_h4(vg, t);
        vg.x = __hmul2(vg.x, sc_g.x);
        vg.y = __hmul2(vg.y, sc_g.y);

        vg.x = silu_h2(vg.x);
        vg.y = silu_h2(vg.y);

        if (act_limit != 0.0f) {
            half2 lim = __float2half2_rn(act_limit);
            half2 nlim = __float2half2_rn(-act_limit);
            vu.x = __hmin2(__hmax2(vu.x, nlim), lim);
            vu.y = __hmin2(__hmax2(vu.y, nlim), lim);
            vg.x = __hmin2(vg.x, lim);
            vg.y = __hmin2(vg.y, lim);
        }

        vg.x = __hmul2(vg.x, vu.x);
        vg.y = __hmul2(vg.y, vu.y);
        vg.x = __hmul2(vg.x, sc_d.x);
        vg.y = __hmul2(vg.y, sc_d.y);
        vg = had128_h4(vg, t);
        ((half4*)(d_in + ((size_t)e * 8 + row) * rw + off))[t] = vg;
    }
}

// Launch 5: 8-warp PARALLEL deterministic token-major gather_out (1 CTA per (tok, chunk)!)
// All 8 experts run Hadamard-128 simultaneously -> SMEM reduce -> direct BF16/FP16 store!
template <bool IS_BF16>
__global__ __launch_bounds__(256)
void q4_wide_out_det_par8_kernel(
    const half* __restrict__ c_down,
    void* __restrict__ out_v,
    const int* __restrict__ tok_slots,      // [T, 8]
    const float* __restrict__ tok_wts,      // [T, 8]
    const uintptr_t* __restrict__ dn_svh,
    int T, int k, int size_h
) {
    __shared__ float sm[8][128];            // 4 KB
    const int chunks = size_h >> 7;         // 16
    const int tok = blockIdx.x / chunks;
    const int off = (blockIdx.x % chunks) << 7;
    const int warp = threadIdx.x >> 5;      // 0..7 -> expert j
    const int lane = threadIdx.x & 31;

    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    if (warp < k) {
        const int sr = tok_slots[tok * k + warp];
        if (sr >= 0) {
            const int e = sr >> 3;
            const float w = tok_wts[tok * k + warp];
            half4 v = ((const half4*)(c_down + (size_t)sr * size_h + off))[lane];
            float v0 = __low2float(v.x), v1 = __high2float(v.x);
            float v2 = __low2float(v.y), v3 = __high2float(v.y);
            had128_reg(v0, v1, v2, v3, lane);
            half4 sc = ((const half4*)(((const half*)dn_svh[e]) + off))[lane];
            r0 = v0 * __low2float(sc.x) * w;
            r1 = v1 * __high2float(sc.x) * w;
            r2 = v2 * __low2float(sc.y) * w;
            r3 = v3 * __high2float(sc.y) * w;
        }
    }
    ((float4*)sm[warp])[lane] = make_float4(r0, r1, r2, r3);
    __syncthreads();

    if (warp == 0) {
        float4 acc = ((const float4*)sm[0])[lane];
#pragma unroll
        for (int j = 1; j < 8; ++j) {
            float4 b = ((const float4*)sm[j])[lane];
            acc.x += b.x; acc.y += b.y; acc.z += b.z; acc.w += b.w;
        }
        if constexpr (IS_BF16) {
            bf16x4 o;
            o.x = __floats2bfloat162_rn(acc.x, acc.y);
            o.y = __floats2bfloat162_rn(acc.z, acc.w);
            ((bf16x4*)(((__nv_bfloat16*)out_v) + (size_t)tok * size_h + off))[lane] = o;
        } else {
            half4 o;
            o.x = __floats2half2_rn(acc.x, acc.y);
            o.y = __floats2half2_rn(acc.z, acc.w);
            ((half4*)(((half*)out_v) + (size_t)tok * size_h + off))[lane] = o;
        }
    }
}

// CUDA Driver API loader for cubit SM120 SASS cubins
using fn_cuModuleLoad = CUresult (*)(CUmodule*, const char*);
using fn_cuModuleGetFunction = CUresult (*)(CUfunction*, CUmodule, const char*);
using fn_cuLaunchKernel = CUresult (*)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, CUstream, void**, void**);

struct DrvApi {
    fn_cuModuleLoad load = nullptr;
    fn_cuModuleGetFunction getfn = nullptr;
    fn_cuLaunchKernel launch = nullptr;
    bool ok = false;
    DrvApi() {
        void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!h) return;
        load = (fn_cuModuleLoad)dlsym(h, "cuModuleLoad");
        getfn = (fn_cuModuleGetFunction)dlsym(h, "cuModuleGetFunction");
        launch = (fn_cuLaunchKernel)dlsym(h, "cuLaunchKernel");
        ok = (load && getfn && launch);
    }
};

DrvApi& drv() { static DrvApi api; return api; }

struct Q4CubinPair {
    CUmodule m_up = nullptr, m_dn = nullptr;
    CUfunction up = nullptr, dn = nullptr;
    unsigned up_block = 256;
    unsigned dn_block = 256;
    bool ok = false;
};

std::mutex g_cubin_mu;
std::unordered_map<uint64_t, Q4CubinPair> g_q4_pairs;

Q4CubinPair* get_q4_pair(int dev, int bits, int up_wk, const std::string& cubin_dir) {
    uint64_t key = ((uint64_t)dev << 32) | ((uint64_t)bits << 8) | (uint64_t)(up_wk == 8 ? 1 : 0);
    std::lock_guard<std::mutex> lk(g_cubin_mu);
    auto it = g_q4_pairs.find(key);
    if (it != g_q4_pairs.end()) return it->second.ok ? &it->second : nullptr;

    Q4CubinPair& p = g_q4_pairs[key];
    if (!drv().ok) return nullptr;
    std::string dir = cubin_dir;
    if (dir.empty()) {
        const char* env_d = std::getenv("VLLM_MOET_QWEN4_CUBIN_DIR");
        if (env_d && *env_d) dir = env_d;
    }
    if (dir.empty()) return nullptr;
    std::string up_fn = dir + "/uk" + std::to_string(bits) + "_m8w" +
                        (up_wk == 8 ? "_wk8" : "") + "_k2048_n512.cubin";
    std::string dn_fn = dir + "/dk" + std::to_string(bits) + "_m8g_k512_n2048.cubin";
    std::string up_sym = "exl3_wave_uk" + std::to_string(bits) + "cb2";
    std::string dn_sym = "exl3_wave_dk" + std::to_string(bits) + "cb2";
    if (drv().load(&p.m_up, up_fn.c_str()) != CUDA_SUCCESS) return nullptr;
    if (drv().getfn(&p.up, p.m_up, up_sym.c_str()) != CUDA_SUCCESS) return nullptr;
    if (drv().load(&p.m_dn, dn_fn.c_str()) != CUDA_SUCCESS) return nullptr;
    if (drv().getfn(&p.dn, p.m_dn, dn_sym.c_str()) != CUDA_SUCCESS) return nullptr;
    p.up_block = (up_wk == 8) ? 256u : 512u;
    p.dn_block = 256u;
    p.ok = true;
    return &p;
}

struct DenseK7Cubin {
    CUmodule mod = nullptr;
    CUfunction fn = nullptr;
    unsigned block = 256;
    bool ok = false;
};

std::unordered_map<uint64_t, DenseK7Cubin> g_dk7;

DenseK7Cubin* get_dk7_cubin(int dev, int m_pad, int k_dim, const std::string& cubin_dir) {
    uint64_t key = ((uint64_t)dev << 32) | ((uint64_t)m_pad << 16) | (uint64_t)k_dim;
    std::lock_guard<std::mutex> lk(g_cubin_mu);
    auto it = g_dk7.find(key);
    if (it != g_dk7.end()) return it->second.ok ? &it->second : nullptr;

    DenseK7Cubin& c = g_dk7[key];
    if (!drv().ok) return nullptr;
    std::string dir = cubin_dir;
    if (dir.empty()) {
        const char* env_d = std::getenv("VLLM_MOET_QWEN4_CUBIN_DIR");
        if (env_d && *env_d) dir = env_d;
    }
    if (dir.empty()) return nullptr;
    std::string tag = "dense_k7_m" + std::to_string(m_pad) + "_k" + std::to_string(k_dim);
    std::string fn_path = dir + "/" + tag + ".cubin";
    std::string sym = "exl3_" + tag;
    if (drv().load(&c.mod, fn_path.c_str()) != CUDA_SUCCESS) return nullptr;
    if (drv().getfn(&c.fn, c.mod, sym.c_str()) != CUDA_SUCCESS) return nullptr;
    c.block = (k_dim == 4096) ? 512u : 256u;
    c.ok = true;
    return &c;
}

// ============================================================================
// ENGINE B-SASS: Glue kernels for direct cubit SM120 SASS K=7 L2EF dense canons
// ============================================================================

struct DenseSuhTable {
    const half* suh[4];
    int num_shards;
};

struct DenseSvhTable {
    const half* svh[4];
    int nb_end[4];
    int num_shards;
};

template <int M_PAD>
__global__ __launch_bounds__(128)
void q4_dense_k7_stage_in_kernel(
    const __nv_bfloat16* __restrict__ X,   // [M, K]
    half* __restrict__ A_had,              // [num_shards, M_PAD * K] fp16 (interleaved for M_PAD==16)
    const DenseSuhTable st,
    int M, int K
) {
    const int kchunks = K >> 7;
    const int wid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int total = st.num_shards * M_PAD * kchunks;
    if (wid >= total) return;

    const int shard = wid / (M_PAD * kchunks);
    const int rem   = wid % (M_PAD * kchunks);
    const int m     = rem / kchunks;
    const int off   = (rem % kchunks) << 7;
    const int lane  = threadIdx.x & 31;
    half* dst_shard = A_had + (size_t)shard * M_PAD * K;

    half2 h01, h23;
    if (m < M) {
        const bf16x4 xv = ((const bf16x4*)(X + (size_t)m * K + off))[lane];
        const half4 sc  = ((const half4*)(st.suh[shard] + off))[lane];
        float v0 = __bfloat162float(__low2bfloat16(xv.x)) * __low2float(sc.x);
        float v1 = __bfloat162float(__high2bfloat16(xv.x)) * __high2float(sc.x);
        float v2 = __bfloat162float(__low2bfloat16(xv.y)) * __low2float(sc.y);
        float v3 = __bfloat162float(__high2bfloat16(xv.y)) * __high2float(sc.y);
        had128_reg(v0, v1, v2, v3, lane);
        h01 = __floats2half2_rn(v0, v1);
        h23 = __floats2half2_rn(v2, v3);
    } else {
        h01 = __float2half2_rn(0.0f);
        h23 = __float2half2_rn(0.0f);
    }

    if constexpr (M_PAD == 8) {
        half4 o{h01, h23};
        ((half4*)(dst_shard + (size_t)m * K + off))[lane] = o;
    } else {
        // Interleaved m16 layout: [m&7, kp, m>>3, sub]
        const int r8 = m & 7;
        const int hi = m >> 3;
        const int kp0 = (off >> 1) + (lane << 1);
        half* row_base = dst_shard + (size_t)r8 * (2 * K) + (size_t)hi * 2;
        *reinterpret_cast<half2*>(row_base + (size_t)kp0 * 4)       = h01;
        *reinterpret_cast<half2*>(row_base + (size_t)(kp0 + 1) * 4) = h23;
    }
}

__global__ __launch_bounds__(128)
void q4_dense_k7_epilogue_bf16_kernel(
    const half* __restrict__ C_in,         // [M_PAD, total_out] fp16
    __nv_bfloat16* __restrict__ Y,         // [M, total_out] bf16
    const DenseSvhTable st,
    int M, int total_out
) {
    const int total_nb = total_out >> 7;
    const int wid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (wid >= M * total_nb) return;

    const int m = wid / total_nb;
    const int g_nb = wid % total_nb;
    const int lane = threadIdx.x & 31;

    int shard = 0;
    while (shard + 1 < st.num_shards && g_nb >= st.nb_end[shard]) ++shard;
    const int local_nb = g_nb - ((shard == 0) ? 0 : st.nb_end[shard - 1]);

    const half4 cv = ((const half4*)(C_in + (size_t)m * total_out + g_nb * 128))[lane];
    float v0 = __low2float(cv.x), v1 = __high2float(cv.x);
    float v2 = __low2float(cv.y), v3 = __high2float(cv.y);
    had128_reg(v0, v1, v2, v3, lane);
    const half4 sv = ((const half4*)(st.svh[shard] + local_nb * 128))[lane];
    v0 *= __low2float(sv.x); v1 *= __high2float(sv.x);
    v2 *= __low2float(sv.y); v3 *= __high2float(sv.y);
    bf16x4 o;
    o.x = __floats2bfloat162_rn(v0, v1);
    o.y = __floats2bfloat162_rn(v2, v3);
    ((bf16x4*)(Y + (size_t)m * total_out + g_nb * 128))[lane] = o;
}

// ============================================================================
// ENGINE B v2: High-occupancy 8-warp (1 N-tile/warp) SM120 Multi-Row Fused
// Multi-Shard BF16-Native EXL3 Dense GEMV (K in {6, 7}, D_PIPE=4, <=64-80 regs!)
// ============================================================================

constexpr int D2_THREADS = 256;       // 8 warps x 1 N-tile (16 cols) = 128 cols/CTA
constexpr int D2_PIPE    = 4;         // 4-stage cp.async ring -> 3 in-flight tiles/warp
constexpr int MAX_SHARDS = 4;

struct DenseShardTable {
    const uint32_t* B[MAX_SHARDS];
    const half* suh[MAX_SHARDS];
    const half* svh[MAX_SHARDS];
    int nb_end[MAX_SHARDS];
    int n_tiles_per_row[MAX_SHARDS];
    int num_shards;
};

template <int bits>
struct LaneExt {
    int idx0, idx1, idx2, sh;
};

template <int bits>
__device__ __forceinline__ LaneExt<bits> make_lane_ext(int lane) {
    LaneExt<bits> c;
    if constexpr (bits == 6) {
        const int i2 = ((48 * lane + 1583) >> 5) - 48;
        c.idx2 = i2;
        c.idx1 = i2 - 1;
        c.idx0 = c.idx1 ? c.idx1 - 1 : 47;
        c.sh   = (lane & 1) ? 0 : 16;
    } else { // bits == 7
        const int i0 = (56 * lane + 1783) >> 5;
        c.idx0 = i0 >= 56 ? i0 - 56 : i0;
        c.idx1 = c.idx0 == 55 ? 0 : c.idx0 + 1;
        c.idx2 = c.idx1 == 55 ? 0 : c.idx1 + 1;
        c.sh   = ((lane + 1) & 3) << 3;
    }
    return c;
}

__device__ __forceinline__ uint32_t bfe16(uint32_t src, int pos) {
    uint32_t d;
    asm("bfe.u32 %0, %1, %2, 16;" : "=r"(d) : "r"(src), "r"(pos));
    return d;
}

template <int bits>
__device__ __forceinline__ void ext8_k67(
    const uint32_t* __restrict__ ptr,
    const LaneExt<bits>& lc,
    uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3,
    uint32_t& w4, uint32_t& w5, uint32_t& w6, uint32_t& w7
) {
    const uint32_t u0 = ptr[lc.idx0];
    const uint32_t u1 = ptr[lc.idx1];
    const uint32_t u2 = ptr[lc.idx2];
    const uint32_t lo  = __funnelshift_r(u2, u1, lc.sh);
    const uint32_t mid = __funnelshift_r(u1, u0, lc.sh);
    if constexpr (bits == 6) {
        const uint32_t m0 = __funnelshift_r(lo, mid, 18);
        w7 = lo & 0xffffu;
        w6 = bfe16(lo, 6);
        w5 = bfe16(lo, 12);
        w4 = m0 & 0xffffu;
        w3 = bfe16(m0, 6);
        w2 = bfe16(m0, 12);
        w1 = bfe16(mid, 4);
        w0 = bfe16(mid, 10);
    } else { // bits == 7
        const uint32_t hi = u0 >> lc.sh;
        const uint32_t m0 = __funnelshift_r(lo, mid, 21);
        w7 = lo & 0xffffu;
        w6 = bfe16(lo, 7);
        w5 = bfe16(lo, 14);
        w4 = m0 & 0xffffu;
        w3 = bfe16(m0, 7);
        w2 = bfe16(m0, 14);
        w1 = bfe16(mid, 10);
        w0 = __funnelshift_r(mid, hi, 17) & 0xffffu;
    }
}

// 1 N-tile (16 cols) per warp, 8 warps = 128 cols/CTA, D_PIPE=4 cp.async.cg (half the acc regs -> high SM120 occupancy!)
template <int bits, int M_TILE>
__global__ __launch_bounds__(D2_THREADS, 4)
void q4_exl3_dense_v2_kernel(
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    const DenseShardTable st,
    int* __restrict__ counters,
    float* __restrict__ partials,
    int M, int size_k, int total_n, int total_nb128, int ksplit
) {
    constexpr int TWORDS = 8 * bits;        // 48 (K=6) or 56 (K=7)
    constexpr int CHUNKS = TWORDS / 4;      // 12 (K=6) or 14 (K=7) uint4s per tile
    constexpr int KC_TILE = (M_TILE >= 8) ? 2 : 4;
    constexpr int SH_AH_STRIDE = KC_TILE * 128;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;              // 0..7 -> N-tile within 128-col block
    const int lane = tid & 31;

    const int g_nb128 = blockIdx.x % total_nb128;
    const int slice   = blockIdx.x / total_nb128;
    const int m_chunk = blockIdx.y;
    const int m0      = m_chunk * M_TILE;
    const int m_valid = min(M_TILE, M - m0);
    if (m_valid <= 0) return;

    int shard = 0;
    while (shard + 1 < st.num_shards && g_nb128 >= st.nb_end[shard]) ++shard;
    const int shard_nb0 = (shard == 0) ? 0 : st.nb_end[shard - 1];
    const int local_nb  = g_nb128 - shard_nb0;

    const int kchunks_total = size_k >> 7;
    const int kc0 = (kchunks_total * slice) / ksplit;
    const int kc1 = (kchunks_total * (slice + 1)) / ksplit;
    const int nkc = kc1 - kc0;
    if (nkc <= 0) return;

    extern __shared__ uint32_t smem[];
    float* sh_ah = reinterpret_cast<float*>(smem);                           // [M_TILE * SH_AH_STRIDE]
    uint32_t* sh_b = smem + (size_t)M_TILE * SH_AH_STRIDE;                   // [8 * D2_PIPE * TWORDS]
    float* sh_wsum = reinterpret_cast<float*>(sh_b + 8 * D2_PIPE * TWORDS);  // [8 * M_TILE]

    const half* suh = st.suh[shard];
    const size_t row_stride = (size_t)st.n_tiles_per_row[shard] * TWORDS;
    const int n_tile = local_nb * 8 + warp;
    uint32_t* sb = sh_b + warp * (D2_PIPE * TWORDS);

    const LaneExt<bits> lc = make_lane_ext<bits>(lane);
    const int c2 = 2 * (lane & 3);

    float sum_a[M_TILE];
    float acc0[M_TILE], acc1[M_TILE];
#pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
        sum_a[m] = 0.0f;
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    for (int kc_off = 0; kc_off < nkc; kc_off += KC_TILE) {
        const int cur_nkc = min(KC_TILE, nkc - kc_off);
        const int cur_kc0 = kc0 + kc_off;
        const int cur_kb0 = cur_kc0 << 3;
        const int cur_nrows = cur_nkc << 3;

        if (tid < 8 * M_TILE) sh_wsum[tid] = 0.0f;
        __syncthreads();
        const int total_h = m_valid * cur_nkc;
        for (int job = warp; job < total_h; job += 8) {
            const int m = job / cur_nkc;
            const int kc = job % cur_nkc;
            const int k_off = (cur_kc0 + kc) << 7;
            const bf16x4 xv = ((const bf16x4*)(X + (size_t)(m0 + m) * size_k + k_off))[lane];
            const half4 sc = ((const half4*)(suh + k_off))[lane];
            float v0 = __bfloat162float(__low2bfloat16(xv.x)) * __low2float(sc.x);
            float v1 = __bfloat162float(__high2bfloat16(xv.x)) * __high2float(sc.x);
            float v2 = __bfloat162float(__low2bfloat16(xv.y)) * __low2float(sc.y);
            float v3 = __bfloat162float(__high2bfloat16(xv.y)) * __high2float(sc.y);
            had128_reg(v0, v1, v2, v3, lane);
            ((float4*)(sh_ah + m * SH_AH_STRIDE + (kc << 7)))[lane] = make_float4(v0, v1, v2, v3);
            float s = v0 + v1 + v2 + v3;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (lane == 0) sh_wsum[warp * M_TILE + m] += s;
        }
        __syncthreads();
#pragma unroll
        for (int m = 0; m < M_TILE; ++m) {
            float sa = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sa += sh_wsum[w * M_TILE + m];
            sum_a[m] += sa;
        }

        // 4-stage cp.async.cg L2::evict_first pipeline: 3 tiles in flight per warp x 32 warps/SM!
        const uint32_t* bp = st.B[shard] + (size_t)cur_kb0 * row_stride + (size_t)n_tile * TWORDS;
        auto stage = [&](int kb) {
            if (kb < cur_nrows && lane < CHUNKS) {
                cp_async_cg_16_ef(sb + (kb & 3) * TWORDS + lane * 4, bp + (size_t)kb * row_stride + lane * 4);
            }
            cp_async_fence();
        };
#pragma unroll
        for (int r = 0; r < D2_PIPE - 1; ++r) stage(r);

        for (int kb = 0; kb < cur_nrows; ++kb) {
            cp_async_wait<D2_PIPE - 2>();
            __syncwarp();
            stage(kb + D2_PIPE - 1);

            const uint32_t* blk = sb + (kb & 3) * TWORDS;
            uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
            ext8_k67<bits>(blk, lc, w0, w1, w2, w3, w4, w5, w6, w7);
            const float fw0 = mul1_w_fp32(w0), fw1 = mul1_w_fp32(w1);
            const float fw2 = mul1_w_fp32(w2), fw3 = mul1_w_fp32(w3);
            const float fw4 = mul1_w_fp32(w4), fw5 = mul1_w_fp32(w5);
            const float fw6 = mul1_w_fp32(w6), fw7 = mul1_w_fp32(w7);
            const int aoff = (kb << 4) + c2;
#pragma unroll
            for (int m = 0; m < M_TILE; ++m) {
                const float* arow = sh_ah + m * SH_AH_STRIDE + aoff;
                const float2 a01 = *(const float2*)(arow);
                const float2 a89 = *(const float2*)(arow + 8);
                acc0[m] = fmaf(a01.x, fw0, acc0[m]);
                acc0[m] = fmaf(a01.y, fw1, acc0[m]);
                acc0[m] = fmaf(a89.x, fw2, acc0[m]);
                acc0[m] = fmaf(a89.y, fw3, acc0[m]);
                acc1[m] = fmaf(a01.x, fw4, acc1[m]);
                acc1[m] = fmaf(a01.y, fw5, acc1[m]);
                acc1[m] = fmaf(a89.x, fw6, acc1[m]);
                acc1[m] = fmaf(a89.y, fw7, acc1[m]);
            }
        }
        cp_async_wait<0>();
        __syncthreads();
    }

#pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
        acc0[m] += __shfl_xor_sync(0xffffffffu, acc0[m], 1);
        acc0[m] += __shfl_xor_sync(0xffffffffu, acc0[m], 2);
        acc1[m] += __shfl_xor_sync(0xffffffffu, acc1[m], 1);
        acc1[m] += __shfl_xor_sync(0xffffffffu, acc1[m], 2);
    }

    const half* svh_blk = st.svh[shard] + local_nb * 128;
    const int out_col_base = g_nb128 * 128;

    auto finish_epilogue = [&]() {
        if (warp < m_valid) {
            const half4 sv = ((const half4*)svh_blk)[lane];
            float4 v = ((const float4*)(sh_ah + warp * 128))[lane];
            had128_reg(v.x, v.y, v.z, v.w, lane);
            v.x *= __low2float(sv.x);
            v.y *= __high2float(sv.x);
            v.z *= __low2float(sv.y);
            v.w *= __high2float(sv.y);
            bf16x4 o;
            o.x = __floats2bfloat162_rn(v.x, v.y);
            o.y = __floats2bfloat162_rn(v.z, v.w);
            ((bf16x4*)(Y + (size_t)(m0 + warp) * total_n + out_col_base))[lane] = o;
        }
    };

    if (ksplit == 1) {
        if ((lane & 3) == 0) {
            const int cA = warp * 16 + (lane >> 2);
#pragma unroll
            for (int m = 0; m < M_TILE; ++m) {
                const float aff = K_RESID * sum_a[m];
                float* dst = sh_ah + m * 128;
                dst[cA]     = fmaf(K_INV, acc0[m], aff);
                dst[cA + 8] = fmaf(K_INV, acc1[m], aff);
            }
        }
        __syncthreads();
        finish_epilogue();
        return;
    }

    const int ctr_idx = m_chunk * total_nb128 + g_nb128;
    const size_t part_base = ((size_t)ctr_idx * ksplit + slice) * (M_TILE * 128);
    if ((lane & 3) == 0) {
        const int cA = warp * 16 + (lane >> 2);
#pragma unroll
        for (int m = 0; m < M_TILE; ++m) {
            const float aff = K_RESID * sum_a[m];
            float* p = partials + part_base + m * 128;
            p[cA]     = fmaf(K_INV, acc0[m], aff);
            p[cA + 8] = fmaf(K_INV, acc1[m], aff);
        }
    }
    __threadfence();
    __syncthreads();
    __shared__ int s_is_last;
    if (tid == 0) {
        s_is_last = (atomicAdd(&counters[ctr_idx], 1) == ksplit - 1) ? 1 : 0;
    }
    __syncthreads();
    if (!s_is_last) return;

    const size_t blk_part_base = (size_t)ctr_idx * ksplit * (M_TILE * 128);
    // 256 threads sum m_valid * 128 elements in parallel
    const int tot_el = m_valid * 128;
    for (int idx = tid; idx < tot_el; idx += D2_THREADS) {
        float acc = 0.0f;
        for (int sl = 0; sl < ksplit; ++sl) {
            acc += __ldcg(partials + blk_part_base + (size_t)sl * (M_TILE * 128) + idx);
        }
        sh_ah[idx] = acc;
    }
    if (tid == 0) counters[ctr_idx] = 0;
    __syncthreads();
    finish_epilogue();
}

// ============================================================================
// ENGINE B v3: SM120 Tensor-Core HMMA.16816 Multi-Row Fused Multi-Shard
// BF16-Native EXL3 Dense Kernel (K in {6, 7}, M = 2..32, L2::evict_first!)
// ============================================================================

__device__ __forceinline__ uint32_t decode_mul1_h2(uint32_t w0, uint32_t w1) {
    uint32_t s0 = dp4a_uu(w0 * MUL1_M, 0x01010101u, 0x6400u);
    uint32_t s1 = dp4a_uu(w1 * MUL1_M, 0x01010101u, 0x6400u);
    uint32_t packed = __byte_perm(s0, s1, 0x5410u);
    const uint32_t kinv_u  = 0x1eee1eeeu;
    const uint32_t kbias_u = 0xc931c931u;
    half2 h  = *reinterpret_cast<const half2*>(&packed);
    half2 ki = *reinterpret_cast<const half2*>(&kinv_u);
    half2 kb = *reinterpret_cast<const half2*>(&kbias_u);
    half2 r  = __hfma2(h, ki, kb);
    return *reinterpret_cast<const uint32_t*>(&r);
}

__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float (&c)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
}

// 2 N-tiles (32 cols) per warp, 4 warps = 128 threads = 128 cols/CTA!
// 28/32 (K=7) or 24/32 (K=6) lanes issue 1 coalesced 448B/384B cp.async.cg.L2::evict_first,
// A-fragment is loaded ONCE and reused across BOTH N-tiles (4x HMMA.16816 per A load!).
template <int bits, bool FULL16>
__global__ __launch_bounds__(128, 6)
void q4_exl3_dense_hmma2_kernel(
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    const DenseShardTable st,
    int* __restrict__ counters,
    float* __restrict__ partials,
    int M, int size_k, int total_n, int total_nb128, int ksplit
) {
    constexpr int M_TILE = FULL16 ? 16 : 8;
    constexpr int TWORDS = 8 * bits;        // 48 (K=6) or 56 (K=7)
    constexpr int PAIRWORDS = 2 * TWORDS;   // 96 (K=6) or 112 (K=7)
    constexpr int CHUNKS = PAIRWORDS / 4;   // 24 (K=6) or 28 (K=7) lanes -> 87.5% warp coalesced!
    constexpr int KC_TILE = 4;
    constexpr int SH_AH_STRIDE = KC_TILE * 128;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;              // 0..3 -> 32 cols/warp
    const int lane = tid & 31;
    const int grp  = lane >> 2;
    const int tid4 = lane & 3;

    const int g_nb128 = blockIdx.x % total_nb128;
    const int slice   = blockIdx.x / total_nb128;
    const int m_chunk = blockIdx.y;
    const int m0      = m_chunk * M_TILE;
    const int m_valid = min(M_TILE, M - m0);
    if (m_valid <= 0) return;

    int shard = 0;
    while (shard + 1 < st.num_shards && g_nb128 >= st.nb_end[shard]) ++shard;
    const int shard_nb0 = (shard == 0) ? 0 : st.nb_end[shard - 1];
    const int local_nb  = g_nb128 - shard_nb0;

    const int kchunks_total = size_k >> 7;
    const int kc0 = (kchunks_total * slice) / ksplit;
    const int kc1 = (kchunks_total * (slice + 1)) / ksplit;
    const int nkc = kc1 - kc0;
    if (nkc <= 0) return;

    extern __shared__ uint32_t smem[];
    half* sh_ah = reinterpret_cast<half*>(smem);
    uint32_t* sh_b = smem + ((size_t)M_TILE * SH_AH_STRIDE) / 2;

    const half* suh = st.suh[shard];
    const size_t row_stride = (size_t)st.n_tiles_per_row[shard] * TWORDS;
    const int nbp = local_nb * 4 + warp;
    uint32_t* sb = sh_b + warp * (D2_PIPE * PAIRWORDS);
    const LaneExt<bits> lc = make_lane_ext<bits>(lane);

    float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float c2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float c3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int kc_off = 0; kc_off < nkc; kc_off += KC_TILE) {
        const int cur_nkc = min(KC_TILE, nkc - kc_off);
        const int cur_kc0 = kc0 + kc_off;
        const int cur_kb0 = cur_kc0 << 3;
        const int cur_nrows = cur_nkc << 3;

        const int total_h = m_valid * cur_nkc;
        for (int job = warp; job < total_h; job += 4) {
            const int m = job / cur_nkc;
            const int kc = job % cur_nkc;
            const int k_off = (cur_kc0 + kc) << 7;
            const bf16x4 xv = ((const bf16x4*)(X + (size_t)(m0 + m) * size_k + k_off))[lane];
            const half4 sc = ((const half4*)(suh + k_off))[lane];
            float v0 = __bfloat162float(__low2bfloat16(xv.x)) * __low2float(sc.x);
            float v1 = __bfloat162float(__high2bfloat16(xv.x)) * __high2float(sc.x);
            float v2 = __bfloat162float(__low2bfloat16(xv.y)) * __low2float(sc.y);
            float v3 = __bfloat162float(__high2bfloat16(xv.y)) * __high2float(sc.y);
            had128_reg(v0, v1, v2, v3, lane);
            half4 o;
            o.x = __floats2half2_rn(v0, v1);
            o.y = __floats2half2_rn(v2, v3);
            ((half4*)(sh_ah + m * SH_AH_STRIDE + (kc << 7)))[lane] = o;
        }
        __syncthreads();

        const uint32_t* bp = st.B[shard] + (size_t)cur_kb0 * row_stride + (size_t)nbp * PAIRWORDS;
        auto stage = [&](int kb) {
            if (kb < cur_nrows && lane < CHUNKS) {
                cp_async_cg_16_ef(sb + (kb & 3) * PAIRWORDS + lane * 4, bp + (size_t)kb * row_stride + lane * 4);
            }
            cp_async_fence();
        };
#pragma unroll
        for (int r = 0; r < D2_PIPE - 1; ++r) stage(r);

        const bool row0_ok = (grp < m_valid);
        const bool row1_ok = FULL16 && ((grp + 8) < m_valid);

        for (int kb = 0; kb < cur_nrows; ++kb) {
            cp_async_wait<D2_PIPE - 2>();
            __syncwarp();
            stage(kb + D2_PIPE - 1);

            const int k_base = (kb << 4) + (tid4 << 1);
            const uint32_t a0 = row0_ok ? *reinterpret_cast<const uint32_t*>(sh_ah + grp * SH_AH_STRIDE + k_base) : 0u;
            const uint32_t a2 = row0_ok ? *reinterpret_cast<const uint32_t*>(sh_ah + grp * SH_AH_STRIDE + k_base + 8) : 0u;
            const uint32_t a1 = row1_ok ? *reinterpret_cast<const uint32_t*>(sh_ah + (grp + 8) * SH_AH_STRIDE + k_base) : 0u;
            const uint32_t a3 = row1_ok ? *reinterpret_cast<const uint32_t*>(sh_ah + (grp + 8) * SH_AH_STRIDE + k_base + 8) : 0u;

            const uint32_t* blkA = sb + (kb & 3) * PAIRWORDS;
            {
                uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
                ext8_k67<bits>(blkA, lc, w0, w1, w2, w3, w4, w5, w6, w7);
                mma_m16n8k16_f32_f16(c0, a0, a1, a2, a3, decode_mul1_h2(w0, w1), decode_mul1_h2(w2, w3));
                mma_m16n8k16_f32_f16(c1, a0, a1, a2, a3, decode_mul1_h2(w4, w5), decode_mul1_h2(w6, w7));
            }
            {
                uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
                ext8_k67<bits>(blkA + TWORDS, lc, w0, w1, w2, w3, w4, w5, w6, w7);
                mma_m16n8k16_f32_f16(c2, a0, a1, a2, a3, decode_mul1_h2(w0, w1), decode_mul1_h2(w2, w3));
                mma_m16n8k16_f32_f16(c3, a0, a1, a2, a3, decode_mul1_h2(w4, w5), decode_mul1_h2(w6, w7));
            }
        }
        cp_async_wait<0>();
        __syncthreads();
    }

    const half* svh_blk = st.svh[shard] + local_nb * 128;
    const int out_col_base = g_nb128 * 128;
    float* sh_out = reinterpret_cast<float*>(smem);

    auto finish_epilogue = [&]() {
        const half4 sv = ((const half4*)svh_blk)[lane];
        for (int m = warp; m < m_valid; m += 4) {
            float4 v = ((const float4*)(sh_out + m * 128))[lane];
            had128_reg(v.x, v.y, v.z, v.w, lane);
            v.x *= __low2float(sv.x);
            v.y *= __high2float(sv.x);
            v.z *= __low2float(sv.y);
            v.w *= __high2float(sv.y);
            bf16x4 o;
            o.x = __floats2bfloat162_rn(v.x, v.y);
            o.y = __floats2bfloat162_rn(v.z, v.w);
            ((bf16x4*)(Y + (size_t)(m0 + m) * total_n + out_col_base))[lane] = o;
        }
    };

    const int col0 = warp * 32 + tid4 * 2;
    auto write_rows = [&](float* base_ptr) {
        if (grp < m_valid) {
            float* r = base_ptr + grp * 128;
            r[col0]      = c0[0]; r[col0 + 1]  = c0[1];
            r[col0 + 8]  = c1[0]; r[col0 + 9]  = c1[1];
            r[col0 + 16] = c2[0]; r[col0 + 17] = c2[1];
            r[col0 + 24] = c3[0]; r[col0 + 25] = c3[1];
        }
        if constexpr (FULL16) {
            if ((grp + 8) < m_valid) {
                float* r = base_ptr + (grp + 8) * 128;
                r[col0]      = c0[2]; r[col0 + 1]  = c0[3];
                r[col0 + 8]  = c1[2]; r[col0 + 9]  = c1[3];
                r[col0 + 16] = c2[2]; r[col0 + 17] = c2[3];
                r[col0 + 24] = c3[2]; r[col0 + 25] = c3[3];
            }
        }
    };

    if (ksplit == 1) {
        write_rows(sh_out);
        __syncthreads();
        finish_epilogue();
        return;
    }

    const int ctr_idx = m_chunk * total_nb128 + g_nb128;
    const size_t part_base = ((size_t)ctr_idx * ksplit + slice) * (M_TILE * 128);
    write_rows(partials + part_base);
    __threadfence();
    __syncthreads();
    __shared__ int s_is_last;
    if (tid == 0) {
        s_is_last = (atomicAdd(&counters[ctr_idx], 1) == ksplit - 1) ? 1 : 0;
    }
    __syncthreads();
    if (!s_is_last) return;

    const size_t blk_part_base = (size_t)ctr_idx * ksplit * (M_TILE * 128);
    const int tot_el = m_valid * 128;
    for (int idx = tid; idx < tot_el; idx += 128) {
        float acc = 0.0f;
        for (int sl = 0; sl < ksplit; ++sl) {
            acc += __ldcg(partials + blk_part_base + (size_t)sl * (M_TILE * 128) + idx);
        }
        sh_out[idx] = acc;
    }
    if (tid == 0) counters[ctr_idx] = 0;
    __syncthreads();
    finish_epilogue();
}

// 1 N-tile (16 cols) per warp, 8 warps = 128 cols/CTA, D2_PIPE=4 cp.async.cg L2::evict_first.
// M_TILE in {8, 16, 32}: reads every EXL3 weight tile ONCE and dequants ONCE for up to 32 tokens!
template <int bits, int M_TILE>
__global__ __launch_bounds__(D2_THREADS, 4)
void q4_exl3_dense_hmma_kernel(
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    const DenseShardTable st,
    int* __restrict__ counters,
    float* __restrict__ partials,
    int M, int size_k, int total_n, int total_nb128, int ksplit
) {
    static_assert(M_TILE == 8 || M_TILE == 16 || M_TILE == 32);
    constexpr int TWORDS = 8 * bits;        // 48 (K=6) or 56 (K=7)
    constexpr int CHUNKS = TWORDS / 4;      // 12 (K=6) or 14 (K=7)
    constexpr int KC_TILE = (M_TILE == 32) ? 2 : 4;  // keeps sh_ah <= 16 KB even at M_TILE=32!
    constexpr int SH_AH_STRIDE = KC_TILE * 128;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;              // 0..7 -> N-tile within 128-col block
    const int lane = tid & 31;
    const int grp  = lane >> 2;             // 0..7
    const int tid4 = lane & 3;              // 0..3

    const int g_nb128 = blockIdx.x % total_nb128;
    const int slice   = blockIdx.x / total_nb128;
    const int m_chunk = blockIdx.y;
    const int m0      = m_chunk * M_TILE;
    const int m_valid = min(M_TILE, M - m0);
    if (m_valid <= 0) return;

    int shard = 0;
    while (shard + 1 < st.num_shards && g_nb128 >= st.nb_end[shard]) ++shard;
    const int shard_nb0 = (shard == 0) ? 0 : st.nb_end[shard - 1];
    const int local_nb  = g_nb128 - shard_nb0;

    const int kchunks_total = size_k >> 7;
    const int kc0 = (kchunks_total * slice) / ksplit;
    const int kc1 = (kchunks_total * (slice + 1)) / ksplit;
    const int nkc = kc1 - kc0;
    if (nkc <= 0) return;

    extern __shared__ uint32_t smem[];
    // sh_ah: [M_TILE, SH_AH_STRIDE] fp16 (also reused as [M_TILE, 128] fp32 in epilogue)
    half* sh_ah = reinterpret_cast<half*>(smem);
    uint32_t* sh_b = smem + ((size_t)M_TILE * SH_AH_STRIDE) / 2;

    const half* suh = st.suh[shard];
    const size_t row_stride = (size_t)st.n_tiles_per_row[shard] * TWORDS;
    const int n_tile = local_nb * 8 + warp;
    uint32_t* sb = sh_b + warp * (D2_PIPE * TWORDS);
    const LaneExt<bits> lc = make_lane_ext<bits>(lane);

    float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float c0_hi[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float c1_hi[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int kc_off = 0; kc_off < nkc; kc_off += KC_TILE) {
        const int cur_nkc = min(KC_TILE, nkc - kc_off);
        const int cur_kc0 = kc0 + kc_off;
        const int cur_kb0 = cur_kc0 << 3;
        const int cur_nrows = cur_nkc << 3;

        const int total_h = m_valid * cur_nkc;
        for (int job = warp; job < total_h; job += 8) {
            const int m = job / cur_nkc;
            const int kc = job % cur_nkc;
            const int k_off = (cur_kc0 + kc) << 7;
            const bf16x4 xv = ((const bf16x4*)(X + (size_t)(m0 + m) * size_k + k_off))[lane];
            const half4 sc = ((const half4*)(suh + k_off))[lane];
            float v0 = __bfloat162float(__low2bfloat16(xv.x)) * __low2float(sc.x);
            float v1 = __bfloat162float(__high2bfloat16(xv.x)) * __high2float(sc.x);
            float v2 = __bfloat162float(__low2bfloat16(xv.y)) * __low2float(sc.y);
            float v3 = __bfloat162float(__high2bfloat16(xv.y)) * __high2float(sc.y);
            had128_reg(v0, v1, v2, v3, lane);
            half4 o;
            o.x = __floats2half2_rn(v0, v1);
            o.y = __floats2half2_rn(v2, v3);
            ((half4*)(sh_ah + m * SH_AH_STRIDE + (kc << 7)))[lane] = o;
        }
        __syncthreads();

        const uint32_t* bp = st.B[shard] + (size_t)cur_kb0 * row_stride + (size_t)n_tile * TWORDS;
        auto stage = [&](int kb) {
            if (kb < cur_nrows && lane < CHUNKS) {
                cp_async_cg_16_ef(sb + (kb & 3) * TWORDS + lane * 4, bp + (size_t)kb * row_stride + lane * 4);
            }
            cp_async_fence();
        };
#pragma unroll
        for (int r = 0; r < D2_PIPE - 1; ++r) stage(r);

        const bool row0_ok = (grp < m_valid);
        const bool row1_ok = (M_TILE >= 16) && ((grp + 8) < m_valid);
        const bool row2_ok = (M_TILE == 32) && ((grp + 16) < m_valid);
        const bool row3_ok = (M_TILE == 32) && ((grp + 24) < m_valid);

        for (int kb = 0; kb < cur_nrows; ++kb) {
            cp_async_wait<D2_PIPE - 2>();
            __syncwarp();
            stage(kb + D2_PIPE - 1);

            const int k_base = (kb << 4) + (tid4 << 1);
            const uint32_t* blk = sb + (kb & 3) * TWORDS;
            uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
            ext8_k67<bits>(blk, lc, w0, w1, w2, w3, w4, w5, w6, w7);
            const uint32_t b0 = decode_mul1_h2(w0, w1);
            const uint32_t b1 = decode_mul1_h2(w2, w3);
            const uint32_t b2 = decode_mul1_h2(w4, w5);
            const uint32_t b3 = decode_mul1_h2(w6, w7);

            const uint32_t a0 = row0_ok ? *reinterpret_cast<const uint32_t*>(sh_ah + grp * SH_AH_STRIDE + k_base) : 0u;
            const uint32_t a2 = row0_ok ? *reinterpret_cast<const uint32_t*>(sh_ah + grp * SH_AH_STRIDE + k_base + 8) : 0u;
            const uint32_t a1 = row1_ok ? *reinterpret_cast<const uint32_t*>(sh_ah + (grp + 8) * SH_AH_STRIDE + k_base) : 0u;
            const uint32_t a3 = row1_ok ? *reinterpret_cast<const uint32_t*>(sh_ah + (grp + 8) * SH_AH_STRIDE + k_base + 8) : 0u;
            mma_m16n8k16_f32_f16(c0, a0, a1, a2, a3, b0, b1);
            mma_m16n8k16_f32_f16(c1, a0, a1, a2, a3, b2, b3);

            if constexpr (M_TILE == 32) {
                const uint32_t ah0 = row2_ok ? *reinterpret_cast<const uint32_t*>(sh_ah + (grp + 16) * SH_AH_STRIDE + k_base) : 0u;
                const uint32_t ah2 = row2_ok ? *reinterpret_cast<const uint32_t*>(sh_ah + (grp + 16) * SH_AH_STRIDE + k_base + 8) : 0u;
                const uint32_t ah1 = row3_ok ? *reinterpret_cast<const uint32_t*>(sh_ah + (grp + 24) * SH_AH_STRIDE + k_base) : 0u;
                const uint32_t ah3 = row3_ok ? *reinterpret_cast<const uint32_t*>(sh_ah + (grp + 24) * SH_AH_STRIDE + k_base + 8) : 0u;
                mma_m16n8k16_f32_f16(c0_hi, ah0, ah1, ah2, ah3, b0, b1);
                mma_m16n8k16_f32_f16(c1_hi, ah0, ah1, ah2, ah3, b2, b3);
            }
        }
        cp_async_wait<0>();
        __syncthreads();
    }

    const half* svh_blk = st.svh[shard] + local_nb * 128;
    const int out_col_base = g_nb128 * 128;
    float* sh_out = reinterpret_cast<float*>(smem);

    auto finish_epilogue = [&]() {
        const half4 sv = ((const half4*)svh_blk)[lane];
        for (int m = warp; m < m_valid; m += 8) {
            float4 v = ((const float4*)(sh_out + m * 128))[lane];
            had128_reg(v.x, v.y, v.z, v.w, lane);
            v.x *= __low2float(sv.x);
            v.y *= __high2float(sv.x);
            v.z *= __low2float(sv.y);
            v.w *= __high2float(sv.y);
            bf16x4 o;
            o.x = __floats2bfloat162_rn(v.x, v.y);
            o.y = __floats2bfloat162_rn(v.z, v.w);
            ((bf16x4*)(Y + (size_t)(m0 + m) * total_n + out_col_base))[lane] = o;
        }
    };

    const int col0 = warp * 16 + tid4 * 2;
    auto write_rows = [&](float* base_ptr) {
        if (grp < m_valid) {
            float* r = base_ptr + grp * 128;
            r[col0]     = c0[0]; r[col0 + 1] = c0[1];
            r[col0 + 8] = c1[0]; r[col0 + 9] = c1[1];
        }
        if constexpr (M_TILE >= 16) {
            if ((grp + 8) < m_valid) {
                float* r = base_ptr + (grp + 8) * 128;
                r[col0]     = c0[2]; r[col0 + 1] = c0[3];
                r[col0 + 8] = c1[2]; r[col0 + 9] = c1[3];
            }
        }
        if constexpr (M_TILE == 32) {
            if ((grp + 16) < m_valid) {
                float* r = base_ptr + (grp + 16) * 128;
                r[col0]     = c0_hi[0]; r[col0 + 1] = c0_hi[1];
                r[col0 + 8] = c1_hi[0]; r[col0 + 9] = c1_hi[1];
            }
            if ((grp + 24) < m_valid) {
                float* r = base_ptr + (grp + 24) * 128;
                r[col0]     = c0_hi[2]; r[col0 + 1] = c0_hi[3];
                r[col0 + 8] = c1_hi[2]; r[col0 + 9] = c1_hi[3];
            }
        }
    };

    if (ksplit == 1) {
        write_rows(sh_out);
        __syncthreads();
        finish_epilogue();
        return;
    }

    const int ctr_idx = m_chunk * total_nb128 + g_nb128;
    const size_t part_base = ((size_t)ctr_idx * ksplit + slice) * (M_TILE * 128);
    write_rows(partials + part_base);
    __threadfence();
    __syncthreads();
    __shared__ int s_is_last;
    if (tid == 0) {
        s_is_last = (atomicAdd(&counters[ctr_idx], 1) == ksplit - 1) ? 1 : 0;
    }
    __syncthreads();
    if (!s_is_last) return;

    const size_t blk_part_base = (size_t)ctr_idx * ksplit * (M_TILE * 128);
    const int tot_el = m_valid * 128;
    for (int idx = tid; idx < tot_el; idx += D2_THREADS) {
        float acc = 0.0f;
        for (int sl = 0; sl < ksplit; ++sl) {
            acc += __ldcg(partials + blk_part_base + (size_t)sl * (M_TILE * 128) + idx);
        }
        sh_out[idx] = acc;
    }
    if (tid == 0) counters[ctr_idx] = 0;
    __syncthreads();
    finish_epilogue();
}

// ============================================================================
// ENGINE C: SM120 Zero-Reg LDG.E.NA.128 BF16 Multi-Row GEMV (replaces cutlass_80)
// ============================================================================

// Mode 1: Wide N, Small K (e.g. hyper_connection.input_mix_weight_up [8192, 256])
// 1 CTA = 128 threads = 32 output rows (4 threads per row), X cached in SMEM!
template <int M_TILE>
__global__ __launch_bounds__(128, 6)
void q4_bf16_gemv_wide_n_kernel(
    const __nv_bfloat16* __restrict__ X,   // [M, K]
    const __nv_bfloat16* __restrict__ W,   // [N, K]
    const __nv_bfloat16* __restrict__ bias,// [N] or nullptr
    __nv_bfloat16* __restrict__ Y,         // [M, N]
    int M, int N, int K
) {
    extern __shared__ __nv_bfloat16 sx[];  // [M_TILE * K]
    const int tid = threadIdx.x;
    const int m_chunk = blockIdx.y;
    const int m0 = m_chunk * M_TILE;
    const int m_valid = min(M_TILE, M - m0);
    if (m_valid <= 0) return;

    // Stage X rows into SMEM via uint4 (8 bf16/load)
    const int k8 = K >> 3;
    const int tot8 = m_valid * k8;
    const uint4* X4 = reinterpret_cast<const uint4*>(X + (size_t)m0 * K);
    uint4* sx4 = reinterpret_cast<uint4*>(sx);
    for (int i = tid; i < tot8; i += 128) sx4[i] = X4[i];
    __syncthreads();

    // 4 threads per output row -> 32 rows per CTA
    const int row_local = tid >> 2;
    const int sub = tid & 3;
    const int n = blockIdx.x * 32 + row_local;
    if (n >= N) return;

    float acc[M_TILE];
#pragma unroll
    for (int m = 0; m < M_TILE; ++m) acc[m] = 0.0f;

    const uint4* W4 = reinterpret_cast<const uint4*>(W + (size_t)n * K);
    for (int j = sub; j < k8; j += 4) {
        const uint4 wv = ld_na_v4(W4 + j);
        const __nv_bfloat162 w0 = *reinterpret_cast<const __nv_bfloat162*>(&wv.x);
        const __nv_bfloat162 w1 = *reinterpret_cast<const __nv_bfloat162*>(&wv.y);
        const __nv_bfloat162 w2 = *reinterpret_cast<const __nv_bfloat162*>(&wv.z);
        const __nv_bfloat162 w3 = *reinterpret_cast<const __nv_bfloat162*>(&wv.w);
        const float fw0 = __bfloat162float(__low2bfloat16(w0)), fw1 = __bfloat162float(__high2bfloat16(w0));
        const float fw2 = __bfloat162float(__low2bfloat16(w1)), fw3 = __bfloat162float(__high2bfloat16(w1));
        const float fw4 = __bfloat162float(__low2bfloat16(w2)), fw5 = __bfloat162float(__high2bfloat16(w2));
        const float fw6 = __bfloat162float(__low2bfloat16(w3)), fw7 = __bfloat162float(__high2bfloat16(w3));
#pragma unroll
        for (int m = 0; m < M_TILE; ++m) {
            const uint4 xv = sx4[m * k8 + j];
            const __nv_bfloat162 x0 = *reinterpret_cast<const __nv_bfloat162*>(&xv.x);
            const __nv_bfloat162 x1 = *reinterpret_cast<const __nv_bfloat162*>(&xv.y);
            const __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(&xv.z);
            const __nv_bfloat162 x3 = *reinterpret_cast<const __nv_bfloat162*>(&xv.w);
            acc[m] = fmaf(__bfloat162float(__low2bfloat16(x0)),  fw0, acc[m]);
            acc[m] = fmaf(__bfloat162float(__high2bfloat16(x0)), fw1, acc[m]);
            acc[m] = fmaf(__bfloat162float(__low2bfloat16(x1)),  fw2, acc[m]);
            acc[m] = fmaf(__bfloat162float(__high2bfloat16(x1)), fw3, acc[m]);
            acc[m] = fmaf(__bfloat162float(__low2bfloat16(x2)),  fw4, acc[m]);
            acc[m] = fmaf(__bfloat162float(__high2bfloat16(x2)), fw5, acc[m]);
            acc[m] = fmaf(__bfloat162float(__low2bfloat16(x3)),  fw6, acc[m]);
            acc[m] = fmaf(__bfloat162float(__high2bfloat16(x3)), fw7, acc[m]);
        }
    }

    const float bv = bias ? __bfloat162float(bias[n]) : 0.0f;
#pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
        acc[m] += __shfl_xor_sync(0xffffffffu, acc[m], 1);
        acc[m] += __shfl_xor_sync(0xffffffffu, acc[m], 2);
        if (sub == 0 && m < m_valid) {
            Y[(size_t)(m0 + m) * N + n] = __float2bfloat16_rn(acc[m] + bv);
        }
    }
}

// Mode 2: Small N, Wide K (e.g. mlp.gate [256,2048], in_proj_ba [64,2048], shared_expert_gate [1,2048])
// WARPS_PER_ROW warps cooperate on 1 output row -> zero split-K, zero atomics!
template <int M_TILE, int WARPS_PER_ROW>
__global__ __launch_bounds__(WARPS_PER_ROW * 32)
void q4_bf16_gemv_small_n_kernel(
    const __nv_bfloat16* __restrict__ X,   // [M, K]
    const __nv_bfloat16* __restrict__ W,   // [N, K]
    const __nv_bfloat16* __restrict__ bias,// [N] or nullptr
    __nv_bfloat16* __restrict__ Y,         // [M, N]
    int M, int N, int K
) {
    const int n = blockIdx.x;
    if (n >= N) return;
    const int m_chunk = blockIdx.y;
    const int m0 = m_chunk * M_TILE;
    const int m_valid = min(M_TILE, M - m0);
    if (m_valid <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k8 = K >> 3;
    const uint4* W4 = reinterpret_cast<const uint4*>(W + (size_t)n * K);

    float acc[M_TILE];
#pragma unroll
    for (int m = 0; m < M_TILE; ++m) acc[m] = 0.0f;

    for (int j = tid; j < k8; j += WARPS_PER_ROW * 32) {
        const uint4 wv = ld_na_v4(W4 + j);
        const __nv_bfloat162 w0 = *reinterpret_cast<const __nv_bfloat162*>(&wv.x);
        const __nv_bfloat162 w1 = *reinterpret_cast<const __nv_bfloat162*>(&wv.y);
        const __nv_bfloat162 w2 = *reinterpret_cast<const __nv_bfloat162*>(&wv.z);
        const __nv_bfloat162 w3 = *reinterpret_cast<const __nv_bfloat162*>(&wv.w);
        const float fw0 = __bfloat162float(__low2bfloat16(w0)), fw1 = __bfloat162float(__high2bfloat16(w0));
        const float fw2 = __bfloat162float(__low2bfloat16(w1)), fw3 = __bfloat162float(__high2bfloat16(w1));
        const float fw4 = __bfloat162float(__low2bfloat16(w2)), fw5 = __bfloat162float(__high2bfloat16(w2));
        const float fw6 = __bfloat162float(__low2bfloat16(w3)), fw7 = __bfloat162float(__high2bfloat16(w3));
#pragma unroll
        for (int m = 0; m < M_TILE; ++m) {
            if (m < m_valid) {
                const uint4 xv = reinterpret_cast<const uint4*>(X + (size_t)(m0 + m) * K)[j];
                const __nv_bfloat162 x0 = *reinterpret_cast<const __nv_bfloat162*>(&xv.x);
                const __nv_bfloat162 x1 = *reinterpret_cast<const __nv_bfloat162*>(&xv.y);
                const __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(&xv.z);
                const __nv_bfloat162 x3 = *reinterpret_cast<const __nv_bfloat162*>(&xv.w);
                acc[m] = fmaf(__bfloat162float(__low2bfloat16(x0)),  fw0, acc[m]);
                acc[m] = fmaf(__bfloat162float(__high2bfloat16(x0)), fw1, acc[m]);
                acc[m] = fmaf(__bfloat162float(__low2bfloat16(x1)),  fw2, acc[m]);
                acc[m] = fmaf(__bfloat162float(__high2bfloat16(x1)), fw3, acc[m]);
                acc[m] = fmaf(__bfloat162float(__low2bfloat16(x2)),  fw4, acc[m]);
                acc[m] = fmaf(__bfloat162float(__high2bfloat16(x2)), fw5, acc[m]);
                acc[m] = fmaf(__bfloat162float(__low2bfloat16(x3)),  fw6, acc[m]);
                acc[m] = fmaf(__bfloat162float(__high2bfloat16(x3)), fw7, acc[m]);
            }
        }
    }

    __shared__ float red[WARPS_PER_ROW][M_TILE];
#pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc[m] += __shfl_xor_sync(0xffffffffu, acc[m], o);
        if (lane == 0) red[warp][m] = acc[m];
    }
    __syncthreads();
    if (tid == 0) {
        const float bv = bias ? __bfloat162float(bias[n]) : 0.0f;
#pragma unroll
        for (int m = 0; m < M_TILE; ++m) {
            if (m < m_valid) {
                float s = bv;
#pragma unroll
                for (int w = 0; w < WARPS_PER_ROW; ++w) s += red[w][m];
                Y[(size_t)(m0 + m) * N + n] = __float2bfloat16_rn(s);
            }
        }
    }
}

}  // namespace

// ============================================================================
// PyBind11 entry points
// ============================================================================

int qwen4_moe_wide_init(int dev, int bits, int up_wk, const std::string& cubin_dir) {
    if (cudaSetDevice(dev) != cudaSuccess) return -1;
    cudaFree(nullptr);
    return get_q4_pair(dev, bits, up_wk, cubin_dir) ? 0 : -2;
}

void qwen4_moe_wide_forward(
    torch::Tensor x,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    torch::Tensor ptab,
    torch::Tensor out,
    torch::Tensor row_map,
    torch::Tensor stab,
    torch::Tensor tok_slots,
    torch::Tensor tok_wts,
    torch::Tensor a_had,
    torch::Tensor c_up,
    torch::Tensor d_in,
    torch::Tensor c_down,
    int64_t bits,
    int64_t n_cap,
    int64_t up_wk,
    double act_limit,
    const std::string& cubin_dir
) {
    const int T = (int)x.size(0);
    if (T == 0) return;
    const int H = (int)x.size(1);
    const int k = (int)topk_ids.size(1);
    const int E = (int)ptab.size(1);
    const int I = (int)c_up.size(2);
    const int dev = x.device().index();

    Q4CubinPair* pair = get_q4_pair(dev, (int)bits, (int)up_wk, cubin_dir);
    TORCH_CHECK(pair != nullptr, "qwen4_moe_wide_forward: cubin load failed");

    const c10::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    const int ids_is_i32 = (topk_ids.scalar_type() == torch::kInt32) ? 1 : 0;
    const int wts_dtype = (topk_weights.scalar_type() == torch::kFloat32) ? 0
                        : (topk_weights.scalar_type() == torch::kHalf ? 1 : 2);
    const bool is_bf16 = (x.scalar_type() == torch::kBFloat16);

    int* rmap_p = row_map.data_ptr<int>();
    int64_t* stab_p = stab.data_ptr<int64_t>();
    int* tslots_p = tok_slots.data_ptr<int>();
    float* twts_p = tok_wts.data_ptr<float>();
    half* a_had_p = reinterpret_cast<half*>(a_had.data_ptr<at::Half>());
    half* c_up_p  = reinterpret_cast<half*>(c_up.data_ptr<at::Half>());
    half* d_in_p  = reinterpret_cast<half*>(d_in.data_ptr<at::Half>());
    half* c_dn_p  = reinterpret_cast<half*>(c_down.data_ptr<at::Half>());

    const size_t nc = (size_t)n_cap;
    const uintptr_t* up_tr  = (const uintptr_t*)(stab_p);
    const uintptr_t* up_suh = (const uintptr_t*)(stab_p + 2 * nc);
    const uintptr_t* up_svh = (const uintptr_t*)(stab_p + 4 * nc);
    const uintptr_t* dn_tr  = (const uintptr_t*)(stab_p + 6 * nc);
    const uintptr_t* dn_suh = (const uintptr_t*)(stab_p + 7 * nc);
    const uintptr_t* dn_svh = (const uintptr_t*)(stab_p + 8 * nc);

    // Launch 0: fast SMEM slot builder
    q4_wide_build_slots_fast_kernel<<<1, 256, 0, stream>>>(
        topk_ids.data_ptr(), topk_weights.data_ptr(), ptab.data_ptr<int64_t>(),
        rmap_p, stab_p, tslots_p, twts_p,
        T, k, E, (int)n_cap, ids_is_i32, wts_dtype
    );

    // Launch 1: register-cached suh BF16/FP16 native stage_in
    {
        const int warps = (int)(2 * n_cap) * (H >> 7);
        const int blocks = (warps + 3) >> 2;
        if (is_bf16) {
            q4_wide_stage_in_v2_kernel<true><<<blocks, 128, 0, stream>>>(
                x.data_ptr(), rmap_p, up_suh, a_had_p, (int)(2 * n_cap), H);
        } else {
            q4_wide_stage_in_v2_kernel<false><<<blocks, 128, 0, stream>>>(
                x.data_ptr(), rmap_p, up_suh, a_had_p, (int)(2 * n_cap), H);
        }
    }

    // Launch 2: cubit SM120 direct SASS L2::evict_first gate/up canon
    {
        const unsigned up_groups = (unsigned)(I / 32);
        void* args[] = { (void*)&up_tr, (void*)&a_had_p, (void*)&c_up_p, (void*)&rmap_p };
        CUresult rc = drv().launch(
            pair->up, (unsigned)(2 * n_cap) * up_groups, 1, 1,
            pair->up_block, 1, 1, 0, (CUstream)stream, args, nullptr
        );
        TORCH_CHECK(rc == CUDA_SUCCESS, "cuLaunchKernel up failed rc=", (int)rc);
    }

    // Launch 3: register-cached svh/suh WIDE activation
    {
        const int warps = (int)n_cap * (I >> 7);
        q4_wide_act_v2_kernel<<<(warps + 3) >> 2, 128, 0, stream>>>(
            c_up_p, d_in_p, rmap_p, up_svh, dn_suh, (int)n_cap, I, (float)act_limit);
    }

    // Launch 4: cubit SM120 direct SASS L2::evict_first down canon
    {
        const unsigned dn_groups = (unsigned)(H / 32);
        void* args[] = { (void*)&dn_tr, (void*)&d_in_p, (void*)&c_dn_p, (void*)&rmap_p };
        CUresult rc = drv().launch(
            pair->dn, (unsigned)n_cap * dn_groups, 1, 1,
            pair->dn_block, 1, 1, 0, (CUstream)stream, args, nullptr
        );
        TORCH_CHECK(rc == CUDA_SUCCESS, "cuLaunchKernel dn failed rc=", (int)rc);
    }

    // Launch 5: 8-warp parallel deterministic BF16/FP16 gather_out
    {
        const int blocks = T * (H >> 7);
        if (is_bf16) {
            q4_wide_out_det_par8_kernel<true><<<blocks, 256, 0, stream>>>(
                c_dn_p, out.data_ptr(), tslots_p, twts_p, dn_svh, T, k, H);
        } else {
            q4_wide_out_det_par8_kernel<false><<<blocks, 256, 0, stream>>>(
                c_dn_p, out.data_ptr(), tslots_p, twts_p, dn_svh, T, k, H);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void qwen4_exl3_dense_bf16(
    torch::Tensor x,
    torch::Tensor y,
    std::vector<int64_t> b_ptrs,
    std::vector<int64_t> suh_ptrs,
    std::vector<int64_t> svh_ptrs,
    std::vector<int64_t> out_widths,
    torch::Tensor counters,
    torch::Tensor partials,
    int64_t bits,
    int64_t ksplit_override,
    int64_t ld_mode
) {
    (void)ld_mode;
    const int M = (int)x.size(0);
    if (M == 0) return;
    const int size_k = (int)x.size(1);
    const int total_n = (int)y.size(1);
    const int nshards = (int)b_ptrs.size();
    TORCH_CHECK(nshards >= 1 && nshards <= MAX_SHARDS, "nshards must be 1..4");
    TORCH_CHECK(bits == 6 || bits == 7, "bits must be 6 or 7");
    TORCH_CHECK((size_k & 127) == 0 && (total_n & 127) == 0, "K and N must be multiples of 128");

    DenseShardTable st{};
    st.num_shards = nshards;
    int nb_acc = 0;
    for (int s = 0; s < nshards; ++s) {
        st.B[s] = reinterpret_cast<const uint32_t*>(b_ptrs[s]);
        st.suh[s] = reinterpret_cast<const half*>(suh_ptrs[s]);
        st.svh[s] = reinterpret_cast<const half*>(svh_ptrs[s]);
        int w = (int)out_widths[s];
        nb_acc += w >> 7;
        st.nb_end[s] = nb_acc;
        st.n_tiles_per_row[s] = w >> 4;
    }
    const int total_nb128 = nb_acc;
    const int kchunks = size_k >> 7;

    // Empirically tuned split-K on cold 170-SM RTX 5090 (HMMA.16816 + L2::evict_first):
    //   - lm_head (nb >= 340): ksplit=1 (4w2t -> 1482 GB/s M=4, 0 atomics)
    //   - qkvz / qkv+idx (nb 64..128): ksplit=4 (8w -> 1183-1289 GB/s cold)
    //   - down_proj (kchunks == 4, nb == 16): ksplit=4 (8w -> 3.50 us cold)
    //   - out_proj / gate_up (nb <= 32, kchunks >= 16): ksplit=16 for M<=8 (6.41 us out, 4.26 us gate_up!), 8 for M>8
    int ksplit = (int)ksplit_override;
    if (ksplit <= 0) {
        if (total_nb128 >= 340) {
            ksplit = 1;
        } else if (total_nb128 >= 64) {
            ksplit = std::min(kchunks, 4);
        } else if (kchunks >= 16) {
            ksplit = (M <= 8 || total_nb128 <= 8) ? std::min(kchunks, 16) : 8;
        } else {
            ksplit = std::min(kchunks, 4);
        }
    }
    ksplit = std::max(1, std::min(kchunks, ksplit));

    const int twords = 8 * (int)bits;
    const c10::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
    __nv_bfloat16* yp = reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>());
    int* ctr_p = counters.data_ptr<int>();
    float* part_p = partials.data_ptr<float>();

    auto dispatch_scalar = [&](auto bits_tag, auto m_tag) {
        constexpr int B = decltype(bits_tag)::value;
        constexpr int MT = decltype(m_tag)::value;
        constexpr int KC_TILE = (MT >= 8) ? 2 : 4;
        const int m_chunks = (M + MT - 1) / MT;
        const size_t smem = ((size_t)MT * (KC_TILE * 128) + 8 * D2_PIPE * twords + 8 * MT) * sizeof(uint32_t);
        dim3 grid(total_nb128 * ksplit, m_chunks, 1);
        q4_exl3_dense_v2_kernel<B, MT><<<grid, D2_THREADS, smem, stream>>>(
            xp, yp, st, ctr_p, part_p, M, size_k, total_n, total_nb128, ksplit);
    };

    auto dispatch_hmma = [&](auto bits_tag, auto mt_tag) {
        constexpr int B = decltype(bits_tag)::value;
        constexpr int MT = decltype(mt_tag)::value;
        const int m_chunks = (M + MT - 1) / MT;
        const bool use_4w2t = (MT <= 16) && ((ld_mode == 2) || (ld_mode < 0 && total_nb128 >= 340));
        if constexpr (MT <= 16) {
            if (use_4w2t) {
                const size_t smem = ((size_t)MT * 256 + 4 * D2_PIPE * (2 * twords)) * sizeof(uint32_t);
                dim3 grid(total_nb128 * ksplit, m_chunks, 1);
                q4_exl3_dense_hmma2_kernel<B, (MT == 16)><<<grid, 128, smem, stream>>>(
                    xp, yp, st, ctr_p, part_p, M, size_k, total_n, total_nb128, ksplit);
                return;
            }
        }
        constexpr int KC_TILE = (MT == 32) ? 2 : 4;
        // sh_ah: MT * KC_TILE * 128 halfs = MT * KC_TILE * 64 u32; epilogue sh_out: MT * 128 floats -> max!
        const size_t sh_u32 = std::max<size_t>((size_t)MT * KC_TILE * 64, (size_t)MT * 128);
        const size_t smem = (sh_u32 + 8 * D2_PIPE * twords) * sizeof(uint32_t);
        dim3 grid(total_nb128 * ksplit, m_chunks, 1);
        q4_exl3_dense_hmma_kernel<B, MT><<<grid, D2_THREADS, smem, stream>>>(
            xp, yp, st, ctr_p, part_p, M, size_k, total_n, total_nb128, ksplit);
    };

    // ld_mode == 10 forces scalar for A/B testing; default uses Tensor-Core HMMA for M >= 2 (up to M=32 single-pass)!
    auto dispatch_m = [&](auto bits_tag) {
        if (M == 1 || ld_mode == 10) {
            if (M == 1) dispatch_scalar(bits_tag, std::integral_constant<int, 1>{});
            else if (M == 2) dispatch_scalar(bits_tag, std::integral_constant<int, 2>{});
            else if (M <= 4) dispatch_scalar(bits_tag, std::integral_constant<int, 4>{});
            else dispatch_scalar(bits_tag, std::integral_constant<int, 8>{});
        } else if (M <= 8) {
            dispatch_hmma(bits_tag, std::integral_constant<int, 8>{});
        } else if (M <= 16) {
            dispatch_hmma(bits_tag, std::integral_constant<int, 16>{});
        } else {
            dispatch_hmma(bits_tag, std::integral_constant<int, 32>{});
        }
    };

    if (bits == 6) dispatch_m(std::integral_constant<int, 6>{});
    else dispatch_m(std::integral_constant<int, 7>{});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void qwen4_bf16_gemv_sm120(
    torch::Tensor x,                  // [M, K] bf16 contiguous
    torch::Tensor w,                  // [N, K] bf16 contiguous
    c10::optional<torch::Tensor> bias,// [N] bf16 or None
    torch::Tensor y                   // [M, N] bf16 contiguous
) {
    const int M = (int)x.size(0);
    if (M == 0) return;
    const int K = (int)x.size(1);
    const int N = (int)w.size(0);
    TORCH_CHECK((K & 7) == 0, "qwen4_bf16_gemv_sm120 requires K % 8 == 0");

    const c10::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
    const __nv_bfloat16* wp = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>());
    const __nv_bfloat16* bp = (bias.has_value() && bias->defined())
        ? reinterpret_cast<const __nv_bfloat16*>(bias->data_ptr<at::BFloat16>())
        : nullptr;
    __nv_bfloat16* yp = reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>());

    // Mode 1: Wide N, Small/Medium K (e.g. [8192, 256] HC up) -> SMEM X + 32 rows/CTA
    if (N >= 1024 && K <= 2048) {
        auto run_wide = [&](auto m_tag) {
            constexpr int MT = decltype(m_tag)::value;
            const int m_chunks = (M + MT - 1) / MT;
            const size_t smem = (size_t)MT * K * sizeof(__nv_bfloat16);
            dim3 grid((N + 31) / 32, m_chunks, 1);
            q4_bf16_gemv_wide_n_kernel<MT><<<grid, 128, smem, stream>>>(xp, wp, bp, yp, M, N, K);
        };
        if (M == 1) run_wide(std::integral_constant<int, 1>{});
        else if (M == 2) run_wide(std::integral_constant<int, 2>{});
        else if (M <= 4) run_wide(std::integral_constant<int, 4>{});
        else run_wide(std::integral_constant<int, 8>{});
    } else {
        // Mode 2: Small N, Wide K (e.g. [256, 2048] router, [64, 2048] in_proj_ba, [1, 2048] shared_gate)
        auto run_small = [&](auto m_tag) {
            constexpr int MT = decltype(m_tag)::value;
            const int m_chunks = (M + MT - 1) / MT;
            dim3 grid(N, m_chunks, 1);
            if (N <= 16) {
                q4_bf16_gemv_small_n_kernel<MT, 8><<<grid, 256, 0, stream>>>(xp, wp, bp, yp, M, N, K);
            } else if (N <= 128) {
                q4_bf16_gemv_small_n_kernel<MT, 4><<<grid, 128, 0, stream>>>(xp, wp, bp, yp, M, N, K);
            } else {
                q4_bf16_gemv_small_n_kernel<MT, 2><<<grid, 64, 0, stream>>>(xp, wp, bp, yp, M, N, K);
            }
        };
        if (M == 1) run_small(std::integral_constant<int, 1>{});
        else if (M == 2) run_small(std::integral_constant<int, 2>{});
        else if (M <= 4) run_small(std::integral_constant<int, 4>{});
        else run_small(std::integral_constant<int, 8>{});
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

int qwen4_dense_k7_init(int dev, int m_pad, int k_dim, const std::string& cubin_dir) {
    if (cudaSetDevice(dev) != cudaSuccess) return -1;
    cudaFree(nullptr);
    return get_dk7_cubin(dev, m_pad, k_dim, cubin_dir) ? 0 : -2;
}

void qwen4_exl3_dense_sass_k7_bf16(
    torch::Tensor x,                    // [M, K] bf16 contiguous (K in {2048, 4096}, 1 <= M <= 16)
    torch::Tensor y,                    // [M, total_out] bf16 contiguous
    torch::Tensor d_desc,               // [total_groups * 32] uint8 static DenseCtaDesc
    torch::Tensor a_had,                // [max_shards * 16 * 4096] fp16 shared scratch
    torch::Tensor c_buf,                // [16 * max_out] fp16 shared scratch
    std::vector<int64_t> suh_ptrs,
    std::vector<int64_t> svh_ptrs,
    std::vector<int64_t> out_widths,
    int64_t m_pad,                      // 8 or 16
    const std::string& cubin_dir
) {
    const int M = (int)x.size(0);
    if (M == 0) return;
    const int K = (int)x.size(1);
    const int total_out = (int)y.size(1);
    const int nshards = (int)suh_ptrs.size();
    const int dev = x.device().index();

    DenseK7Cubin* cub = get_dk7_cubin(dev, (int)m_pad, K, cubin_dir);
    TORCH_CHECK(cub != nullptr, "qwen4_exl3_dense_sass_k7_bf16: cubin load failed m=", m_pad, " K=", K);

    const c10::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    DenseSuhTable suh_t{}; suh_t.num_shards = nshards;
    DenseSvhTable svh_t{}; svh_t.num_shards = nshards;
    int nb_acc = 0;
    for (int s = 0; s < nshards; ++s) {
        suh_t.suh[s] = reinterpret_cast<const half*>(suh_ptrs[s]);
        svh_t.svh[s] = reinterpret_cast<const half*>(svh_ptrs[s]);
        nb_acc += (int)out_widths[s] >> 7;
        svh_t.nb_end[s] = nb_acc;
    }

    const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
    __nv_bfloat16* yp = reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>());
    half* ap = reinterpret_cast<half*>(a_had.data_ptr<at::Half>());
    half* cp = reinterpret_cast<half*>(c_buf.data_ptr<at::Half>());

    // Launch 0: BF16 -> Hadamard-128 -> FP16 (contiguous m8 or interleaved m16)
    {
        const int warps = nshards * (int)m_pad * (K >> 7);
        const int blocks = (warps + 3) >> 2;
        if (m_pad == 8) {
            q4_dense_k7_stage_in_kernel<8><<<blocks, 128, 0, stream>>>(xp, ap, suh_t, M, K);
        } else {
            q4_dense_k7_stage_in_kernel<16><<<blocks, 128, 0, stream>>>(xp, ap, suh_t, M, K);
        }
    }

    // Launch 1: Direct cubit SM120 SASS L2::evict_first K=7 HMMA.16816 canon!
    {
        uint64_t desc_p = (uint64_t)d_desc.data_ptr();
        void* args[] = { (void*)&desc_p };
        const unsigned grid_x = (unsigned)(total_out / 32);
        CUresult rc = drv().launch(
            cub->fn, grid_x, 1, 1, cub->block, 1, 1, 0, (CUstream)stream, args, nullptr
        );
        TORCH_CHECK(rc == CUDA_SUCCESS, "cuLaunchKernel dense_k7 failed rc=", (int)rc);
    }

    // Launch 2: FP16 -> Hadamard-128 * svh -> BF16 direct store
    {
        const int warps = M * (total_out >> 7);
        const int blocks = (warps + 3) >> 2;
        q4_dense_k7_epilogue_bf16_kernel<<<blocks, 128, 0, stream>>>(cp, yp, svh_t, M, total_out);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("qwen4_moe_wide_init", &qwen4_moe_wide_init,
          "Preload cubit SM120 SASS L2::evict_first MoE cubins before CUDA graph capture");
    m.def("qwen4_moe_wide_forward", &qwen4_moe_wide_forward,
          "Cubit SM120 direct SASS L2::evict_first WIDE MoE forward (BF16-native, 8-warp parallel gather)");
    m.def("qwen4_dense_k7_init", &qwen4_dense_k7_init,
          "Preload cubit SM120 SASS L2::evict_first K=7 dense cubins before CUDA graph capture");
    m.def("qwen4_exl3_dense_sass_k7_bf16", &qwen4_exl3_dense_sass_k7_bf16,
          "Cubit SM120 direct SASS L2::evict_first K=7 multi-shard BF16 dense forward (M=2..16)");
    m.def("qwen4_exl3_dense_bf16", &qwen4_exl3_dense_bf16,
          "SM120 8-warp D_PIPE=4 fused multi-shard BF16-native EXL3 MUL1 dense GEMV (K=6,7)");
    m.def("qwen4_bf16_gemv_sm120", &qwen4_bf16_gemv_sm120,
          "SM120 zero-reg LDG.E.NA.128 BF16 multi-row warp-GEMV for tiny/skinny Linears");
}
