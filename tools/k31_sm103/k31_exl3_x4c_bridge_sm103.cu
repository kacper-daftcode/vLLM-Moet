// SM103a (NVIDIA B300) CUDA Driver API Bridge for Kimi-K3.1-Pro Native x4c-ws8-v3 EXL3 Prefill Cubins
// Loads and dispatches the 4 CUBIT_VERIFY=1 mmajor SM120 SASS cubins:
//   - uk3_m16x4c_k3584_n384.cubin (entry: exl3_wave_uk3cb2, K=3584, N=384,  GROUPS=3,  3 params)
//   - uk4_m16x4c_k3584_n384.cubin (entry: exl3_wave_uk4cb2, K=3584, N=384,  GROUPS=3,  3 params)
//   - dk3_m16x4c_k384_n3584.cubin (entry: exl3_wave_dk3cb2, K=384,  N=3584, GROUPS=28, 3 params)
//   - dk4_m16x4c_k384_n3584.cubin (entry: exl3_wave_dk4cb2, K=384,  N=3584, GROUPS=28, 3 params)
//
// K3.1-native helper kernels around the 4 cubins:
//   1. k31_x4c_stage_in_bf16_cs_kernel   : BF16 x -> H128(x * suh) -> x4c 4-slab paired layout (.cs)
//   2. k31_x4c_act_situ_kernel           : pre-H128 c_up -> H128*svh -> exact SiTU(4,25) -> H128(*dn_suh) -> di16x4
//   3. k31_x4c_build_inv_map_kernel      : 64-row slot row_map -> token-major inverse gather list
//   4. k31_x4c_out_det_gather_kernel     : pre-H128 c_down -> H128*dn_svh*w -> deterministic BF16/FP32 gather (0 atomics)
//
// Pure CUDA Runtime + dynamic dlopen("libcuda.so.1"): zero -lcuda link dependency, zero PyTorch headers.
// Build (CPU-only safe):
//   nvcc -O3 -arch=sm_103a --shared -Xcompiler -fPIC -std=c++17 k31_exl3_x4c_bridge_sm103.cu -o libk31_exl3_x4c_bridge_sm103.so

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <dlfcn.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <unordered_map>

namespace k31_x4c_bridge {

constexpr int kHidden       = 3584;              // 28 * 128, 224 K16-slices
constexpr int kInter        = 384;               //  3 * 128,  24 K16-slices
constexpr int kSlotRows     = 64;                // 4 slabs x 16 rows per x4c slot
constexpr int kUpGroups     = kInter / 128;      // 3
constexpr int kDnGroups     = kHidden / 128;     // 28
constexpr int kBlockThreads = 512;               // 16 warps (8 MMA + 8 DECODE/ALOAD)
constexpr int kCubinParams  = 3;                 // (d_tr, d_a, d_c)
constexpr int kMaxTopK      = 16;

constexpr float kRScale         = 0.08838834764831845f;  // 1 / sqrt(128)
constexpr float kSituBeta       = 4.0f;
constexpr float kSituInvBeta    = 0.25f;
constexpr float kSituLinBeta    = 25.0f;
constexpr float kSituInvLinBeta = 0.04f;

struct __align__(8) half4 {
    half2 x;
    half2 y;
};

static __device__ __forceinline__ float fp16_bits_to_f32(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

// 128-point Sylvester Hadamard across 1 warp (4 elements/lane), matching exllamav3 & k31_exl3_moe_sm120.cu.
static __device__ __forceinline__ void had128_warp(float& v0, float& v1, float& v2, float& v3, int lane) {
    const float s0 = v0 + v1, d0 = v0 - v1;
    const float s1 = v2 + v3, d1 = v2 - v3;
    v0 = s0 + s1;
    v1 = d0 + d1;
    v2 = s0 - s1;
    v3 = d0 - d1;
#pragma unroll
    for (int i = 1; i < 32; i <<= 1) {
        const float p0 = __shfl_xor_sync(0xffffffffu, v0, i);
        const float p1 = __shfl_xor_sync(0xffffffffu, v1, i);
        const float p2 = __shfl_xor_sync(0xffffffffu, v2, i);
        const float p3 = __shfl_xor_sync(0xffffffffu, v3, i);
        const float sg = (lane & i) ? -1.0f : 1.0f;
        v0 = sg * v0 + p0;
        v1 = sg * v1 + p1;
        v2 = sg * v2 + p2;
        v3 = sg * v3 + p3;
    }
}

// Exact Kimi-K3.1-Pro SiTU(beta=4.0, linear_beta=25.0) activation in FP32.
template <bool FAST_MATH>
static __device__ __forceinline__ float situ_f32(float g, float u) {
    float sg, tg, tu;
    if constexpr (FAST_MATH) {
        float t, e;
        asm("mul.rn.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(g));
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
        asm("add.rn.f32 %0, %1, 0f3F800000;" : "=f"(sg) : "f"(e));
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(sg) : "f"(sg));
        const float g4  = __fmul_rn(g, kSituInvBeta);
        const float u25 = __fmul_rn(u, kSituInvLinBeta);
        asm("tanh.approx.f32 %0, %1;" : "=f"(tg) : "f"(g4));
        asm("tanh.approx.f32 %0, %1;" : "=f"(tu) : "f"(u25));
    } else {
        sg = 1.0f / (1.0f + expf(-g));
        tg = tanhf(g * kSituInvBeta);
        tu = tanhf(u * kSituInvLinBeta);
    }
    const float situ_gate = __fmul_rn(__fmul_rn(kSituBeta, tg), sg);
    const float situ_up   = __fmul_rn(kSituLinBeta, tu);
    return __fmul_rn(situ_gate, situ_up);
}

static __device__ __forceinline__ void st_cs_v4(uint4* p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

static __device__ __forceinline__ void x4c_store_pairs_cs(half* dst, int c128, int r8, const half* s0, const half* s1) {
    const int lane = threadIdx.x & 31;
    const int sl = lane >> 2;
    const int cq = lane & 3;
    const int S = c128 * 8 + sl;
    const uint32_t* q0 = reinterpret_cast<const uint32_t*>(s0);
    const uint32_t* q1 = reinterpret_cast<const uint32_t*>(s1);
    const uint4 v = make_uint4(q0[sl * 8 + cq], q1[sl * 8 + cq], q0[sl * 8 + cq + 4], q1[sl * 8 + cq + 4]);
    st_cs_v4(reinterpret_cast<uint4*>(dst + (static_cast<size_t>(S) * 32 + (r8 * 4 + cq)) * 8), v);
}

static __device__ __forceinline__ void x4c_store_pairs_wb(half* dst, int c128, int r8, const half* s0, const half* s1) {
    const int lane = threadIdx.x & 31;
    const int sl = lane >> 2;
    const int cq = lane & 3;
    const int S = c128 * 8 + sl;
    const uint32_t* q0 = reinterpret_cast<const uint32_t*>(s0);
    const uint32_t* q1 = reinterpret_cast<const uint32_t*>(s1);
    const uint4 v = make_uint4(q0[sl * 8 + cq], q1[sl * 8 + cq], q0[sl * 8 + cq + 4], q1[sl * 8 + cq + 4]);
    *reinterpret_cast<uint4*>(dst + (static_cast<size_t>(S) * 32 + (r8 * 4 + cq)) * 8) = v;
}

// ============================================================================
// Launch 1: BF16 input -> H128(x * suh) -> x4c 4-slab paired layout (streaming .cs)
// ============================================================================
__global__ __launch_bounds__(128)
void k31_x4c_stage_in_bf16_cs_kernel(
    const __nv_bfloat16* __restrict__ xs,
    const int* __restrict__ row_map,
    const uintptr_t* __restrict__ up_suh_ptrs,
    half* __restrict__ a16x4,
    const int n_up_slots
) {
    constexpr int chunks = kHidden / 128;  // 28
    constexpr int slices = kHidden / 16;   // 224
    __shared__ __align__(16) half sm[4 * 2 * 128];

    const int total = n_up_slots * 4 * 8 * chunks;
    const int warps_grid = (gridDim.x * blockDim.x) >> 5;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    half* s0 = sm + wid * 256;
    half* s1 = s0 + 128;

    for (int task = blockIdx.x * (blockDim.x >> 5) + wid; task < total; task += warps_grid) {
        const int slot = task / (4 * 8 * chunks);
        int rem = task - slot * (4 * 8 * chunks);
        const int slab = rem / (8 * chunks);
        rem -= slab * (8 * chunks);
        const int r8 = rem / chunks;
        const int c128 = rem - r8 * chunks;
        const int off = c128 * 128;
        const int e = slot >> 1;

        const int tok_lo = row_map[e * kSlotRows + slab * 16 + r8];
        const int tok_hi = row_map[e * kSlotRows + slab * 16 + r8 + 8];
        const uint16_t* suh = reinterpret_cast<const uint16_t*>(up_suh_ptrs[slot]) + off + lane * 4;
        const float sc0 = fp16_bits_to_f32(suh[0]);
        const float sc1 = fp16_bits_to_f32(suh[1]);
        const float sc2 = fp16_bits_to_f32(suh[2]);
        const float sc3 = fp16_bits_to_f32(suh[3]);

        if (tok_lo >= 0) {
            const __nv_bfloat16* xp = xs + static_cast<size_t>(tok_lo) * kHidden + off + lane * 4;
            float v0 = __bfloat162float(xp[0]) * sc0;
            float v1 = __bfloat162float(xp[1]) * sc1;
            float v2 = __bfloat162float(xp[2]) * sc2;
            float v3 = __bfloat162float(xp[3]) * sc3;
            had128_warp(v0, v1, v2, v3, lane);
            half4 o;
            o.x = __floats2half2_rn(v0 * kRScale, v1 * kRScale);
            o.y = __floats2half2_rn(v2 * kRScale, v3 * kRScale);
            reinterpret_cast<half4*>(s0)[lane] = o;
        } else {
            reinterpret_cast<uint2*>(s0)[lane] = make_uint2(0u, 0u);
        }

        if (tok_hi >= 0) {
            const __nv_bfloat16* xp = xs + static_cast<size_t>(tok_hi) * kHidden + off + lane * 4;
            float v0 = __bfloat162float(xp[0]) * sc0;
            float v1 = __bfloat162float(xp[1]) * sc1;
            float v2 = __bfloat162float(xp[2]) * sc2;
            float v3 = __bfloat162float(xp[3]) * sc3;
            had128_warp(v0, v1, v2, v3, lane);
            half4 o;
            o.x = __floats2half2_rn(v0 * kRScale, v1 * kRScale);
            o.y = __floats2half2_rn(v2 * kRScale, v3 * kRScale);
            reinterpret_cast<half4*>(s1)[lane] = o;
        } else {
            reinterpret_cast<uint2*>(s1)[lane] = make_uint2(0u, 0u);
        }

        __syncwarp();
        x4c_store_pairs_cs(a16x4 + (static_cast<size_t>(slot) * 4 + slab) * slices * 256, c128, r8, s0, s1);
    }
}

// ============================================================================
// Launch 3: Fused H128(c_up)*svh + Exact K3.1 SiTU(4,25) + H128(*dn_suh) -> di16x4
// ============================================================================
template <bool FAST_MATH>
__global__ __launch_bounds__(128)
void k31_x4c_act_situ_kernel(
    const half* __restrict__ c_up,
    const int* __restrict__ row_map,
    half* __restrict__ di16x4,
    const uintptr_t* __restrict__ up_svh,
    const uintptr_t* __restrict__ dn_suh,
    const int n_slots
) {
    constexpr int chunks = kInter / 128;  // 3
    constexpr int slices = kInter / 16;   // 24
    __shared__ __align__(16) half sm[4 * 2 * 128];

    const int total = n_slots * 4 * 8 * chunks;
    const int warps_grid = (gridDim.x * blockDim.x) >> 5;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    half* s0 = sm + wid * 256;
    half* s1 = s0 + 128;

    for (int task = blockIdx.x * (blockDim.x >> 5) + wid; task < total; task += warps_grid) {
        const int e = task / (4 * 8 * chunks);
        int rem = task - e * (4 * 8 * chunks);
        const int slab = rem / (8 * chunks);
        rem -= slab * (8 * chunks);
        const int r8 = rem / chunks;
        const int c128 = rem - r8 * chunks;
        const int off = c128 * 128;

        const uint16_t* sg_p = reinterpret_cast<const uint16_t*>(up_svh[2 * e]) + off + lane * 4;
        const uint16_t* su_p = reinterpret_cast<const uint16_t*>(up_svh[2 * e + 1]) + off + lane * 4;
        const uint16_t* sd_p = reinterpret_cast<const uint16_t*>(dn_suh[e]) + off + lane * 4;
        const float sg0 = fp16_bits_to_f32(sg_p[0]) * kRScale;
        const float sg1 = fp16_bits_to_f32(sg_p[1]) * kRScale;
        const float sg2 = fp16_bits_to_f32(sg_p[2]) * kRScale;
        const float sg3 = fp16_bits_to_f32(sg_p[3]) * kRScale;
        const float su0 = fp16_bits_to_f32(su_p[0]) * kRScale;
        const float su1 = fp16_bits_to_f32(su_p[1]) * kRScale;
        const float su2 = fp16_bits_to_f32(su_p[2]) * kRScale;
        const float su3 = fp16_bits_to_f32(su_p[3]) * kRScale;
        const float sd0 = fp16_bits_to_f32(sd_p[0]);
        const float sd1 = fp16_bits_to_f32(sd_p[1]);
        const float sd2 = fp16_bits_to_f32(sd_p[2]);
        const float sd3 = fp16_bits_to_f32(sd_p[3]);

#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int m = slab * 16 + r8 + 8 * hh;
            half* dst_s = hh ? s1 : s0;
            if (row_map[e * kSlotRows + m] < 0) {
                reinterpret_cast<uint2*>(dst_s)[lane] = make_uint2(0u, 0u);
                continue;
            }
            const half4 gv = reinterpret_cast<const half4*>(
                c_up + (static_cast<size_t>(2 * e) * kSlotRows + m) * kInter + off)[lane];
            const half4 uv = reinterpret_cast<const half4*>(
                c_up + (static_cast<size_t>(2 * e + 1) * kSlotRows + m) * kInter + off)[lane];

            float g0 = __half2float(__low2half(gv.x)), g1 = __half2float(__high2half(gv.x));
            float g2 = __half2float(__low2half(gv.y)), g3 = __half2float(__high2half(gv.y));
            had128_warp(g0, g1, g2, g3, lane);

            float u0 = __half2float(__low2half(uv.x)), u1 = __half2float(__high2half(uv.x));
            float u2 = __half2float(__low2half(uv.y)), u3 = __half2float(__high2half(uv.y));
            had128_warp(u0, u1, u2, u3, lane);

            float h0 = situ_f32<FAST_MATH>(g0 * sg0, u0 * su0) * sd0;
            float h1 = situ_f32<FAST_MATH>(g1 * sg1, u1 * su1) * sd1;
            float h2 = situ_f32<FAST_MATH>(g2 * sg2, u2 * su2) * sd2;
            float h3 = situ_f32<FAST_MATH>(g3 * sg3, u3 * su3) * sd3;
            had128_warp(h0, h1, h2, h3, lane);

            half4 o;
            o.x = __floats2half2_rn(h0 * kRScale, h1 * kRScale);
            o.y = __floats2half2_rn(h2 * kRScale, h3 * kRScale);
            reinterpret_cast<half4*>(dst_s)[lane] = o;
        }

        __syncwarp();
        x4c_store_pairs_wb(di16x4 + (static_cast<size_t>(e) * 4 + slab) * slices * 256, c128, r8, s0, s1);
    }
}

// ============================================================================
// Launch 5a + 5b: Deterministic Token-Major Gather Epilogue (0 atomics, BF16 or FP32)
// ============================================================================
__global__ __launch_bounds__(256)
void k31_x4c_build_inv_map_kernel(
    const int* __restrict__ row_map,
    const int n_slots,
    int* __restrict__ tok_cnt,
    int* __restrict__ tok_src
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_slots * kSlotRows) return;
    const int tok = row_map[idx];
    if (tok < 0) return;
    const int pos = atomicAdd(tok_cnt + tok, 1);
    if (pos < kMaxTopK) {
        tok_src[tok * kMaxTopK + pos] = idx;
    }
}

template <bool OUT_FP32>
__global__ __launch_bounds__(256)
void k31_x4c_out_det_gather_kernel(
    const half* __restrict__ c_down,
    void* __restrict__ out_v,
    const float* __restrict__ row_w,
    const uintptr_t* __restrict__ dn_svh,
    const int* __restrict__ tok_cnt,
    const int* __restrict__ tok_src,
    const int T,
    const int overwrite_zeroed
) {
    constexpr int chunks = kHidden / 128;  // 28
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int task = blockIdx.x * 8 + wid;
    if (task >= T * chunks) return;
    const int tok = task / chunks;
    const int off = (task - tok * chunks) * 128;
    const int cnt = tok_cnt[tok];

    if (cnt == 0) {
        if (overwrite_zeroed) {
            if constexpr (OUT_FP32) {
                float4* op = reinterpret_cast<float4*>(reinterpret_cast<float*>(out_v) + static_cast<size_t>(tok) * kHidden + off) + lane;
                *op = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            } else {
                uint2* op = reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(out_v) + static_cast<size_t>(tok) * kHidden + off) + lane;
                *op = make_uint2(0u, 0u);
            }
        }
        return;
    }

    __shared__ int s_idxs[8][kMaxTopK];
    const int n_use = cnt < kMaxTopK ? cnt : kMaxTopK;
    if (lane < n_use) {
        s_idxs[wid][lane] = tok_src[tok * kMaxTopK + lane];
    }
    __syncwarp();
    if (lane == 0) {
        int* idxs = s_idxs[wid];
        for (int i = 1; i < n_use; ++i) {
            const int key = idxs[i];
            int j = i - 1;
            while (j >= 0 && idxs[j] > key) {
                idxs[j + 1] = idxs[j];
                --j;
            }
            idxs[j + 1] = key;
        }
    }
    __syncwarp();

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int k = 0; k < n_use; ++k) {
        const int idx = s_idxs[wid][k];
        const int e = idx >> 6;
        const half4 v = reinterpret_cast<const half4*>(c_down + static_cast<size_t>(idx) * kHidden + off)[lane];
        float v0 = __half2float(__low2half(v.x)), v1 = __half2float(__high2half(v.x));
        float v2 = __half2float(__low2half(v.y)), v3 = __half2float(__high2half(v.y));
        had128_warp(v0, v1, v2, v3, lane);

        const uint16_t* sv = reinterpret_cast<const uint16_t*>(dn_svh[e]) + off + lane * 4;
        const float rw = kRScale * row_w[idx];
        a0 += v0 * rw * fp16_bits_to_f32(sv[0]);
        a1 += v1 * rw * fp16_bits_to_f32(sv[1]);
        a2 += v2 * rw * fp16_bits_to_f32(sv[2]);
        a3 += v3 * rw * fp16_bits_to_f32(sv[3]);
    }

    if constexpr (OUT_FP32) {
        float4* op = reinterpret_cast<float4*>(reinterpret_cast<float*>(out_v) + static_cast<size_t>(tok) * kHidden + off) + lane;
        if (overwrite_zeroed) {
            *op = make_float4(a0, a1, a2, a3);
        } else {
            float4 cur = *op;
            cur.x += a0; cur.y += a1; cur.z += a2; cur.w += a3;
            *op = cur;
        }
    } else {
        uint2* op = reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(out_v) + static_cast<size_t>(tok) * kHidden + off) + lane;
        if (!overwrite_zeroed) {
            const uint2 cur = *op;
            const float2 c0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cur.x));
            const float2 c1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cur.y));
            a0 += c0.x; a1 += c0.y; a2 += c1.x; a3 += c1.y;
        }
        const __nv_bfloat162 o0 = __floats2bfloat162_rn(a0, a1);
        const __nv_bfloat162 o1 = __floats2bfloat162_rn(a2, a3);
        *op = make_uint2(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1));
    }
}

// ============================================================================
// Dynamic CUDA Driver API Loader (dlopen("libcuda.so.1")) & Per-Device Cache
// ============================================================================
using fn_cuModuleLoad        = CUresult (*)(CUmodule*, const char*);
using fn_cuModuleLoadData    = CUresult (*)(CUmodule*, const void*);
using fn_cuModuleGetFunction = CUresult (*)(CUfunction*, CUmodule, const char*);
using fn_cuLaunchKernel      = CUresult (*)(CUfunction, unsigned, unsigned, unsigned,
                                            unsigned, unsigned, unsigned, unsigned,
                                            CUstream, void**, void**);
using fn_cuCtxGetDevice      = CUresult (*)(CUdevice*);
using fn_cuDeviceGetAttribute = CUresult (*)(int*, CUdevice_attribute, CUdevice);

struct DrvApi {
    fn_cuModuleLoad load = nullptr;
    fn_cuModuleLoadData load_data = nullptr;
    fn_cuModuleGetFunction getfn = nullptr;
    fn_cuLaunchKernel launch = nullptr;
    fn_cuCtxGetDevice ctx_get_dev = nullptr;
    fn_cuDeviceGetAttribute dev_get_attr = nullptr;
    bool ok = false;

    DrvApi() {
        void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!h) return;
        load         = reinterpret_cast<fn_cuModuleLoad>(dlsym(h, "cuModuleLoad"));
        load_data    = reinterpret_cast<fn_cuModuleLoadData>(dlsym(h, "cuModuleLoadData"));
        getfn        = reinterpret_cast<fn_cuModuleGetFunction>(dlsym(h, "cuModuleGetFunction"));
        launch       = reinterpret_cast<fn_cuLaunchKernel>(dlsym(h, "cuLaunchKernel"));
        ctx_get_dev  = reinterpret_cast<fn_cuCtxGetDevice>(dlsym(h, "cuCtxGetDevice"));
        dev_get_attr = reinterpret_cast<fn_cuDeviceGetAttribute>(dlsym(h, "cuDeviceGetAttribute"));
        ok = (load && load_data && getfn && launch && ctx_get_dev && dev_get_attr);
    }

    bool is_sm103_current_ctx() const {
        if (!ok) return false;
        CUdevice cu_dev = 0;
        int maj = 0, min = 0;
        if (ctx_get_dev(&cu_dev) != CUDA_SUCCESS) return false;
        if (dev_get_attr(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, cu_dev) != CUDA_SUCCESS) return false;
        if (dev_get_attr(&min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, cu_dev) != CUDA_SUCCESS) return false;
        return (maj == 10 && min == 3);
    }
};

static DrvApi& drv() {
    static DrvApi api;
    return api;
}

struct K31CubinSet {
    CUmodule m_uk3 = nullptr, m_uk4 = nullptr, m_dk3 = nullptr, m_dk4 = nullptr;
    CUfunction uk3 = nullptr, uk4 = nullptr, dk3 = nullptr, dk4 = nullptr;
    bool ok = false;
};

static std::mutex g_mu;
static std::unordered_map<int, K31CubinSet> g_cubins;

static int load_cubin_pair_from_dir(K31CubinSet& cs, const std::string& dir) {
    if (!drv().ok) return -10;
    if (!drv().is_sm103_current_ctx()) return -19;
    const std::string f_uk3 = dir + "/uk3_m16x4c_k3584_n384.cubin";
    const std::string f_uk4 = dir + "/uk4_m16x4c_k3584_n384.cubin";
    const std::string f_dk3 = dir + "/dk3_m16x4c_k384_n3584.cubin";
    const std::string f_dk4 = dir + "/dk4_m16x4c_k384_n3584.cubin";

    if (drv().load(&cs.m_uk3, f_uk3.c_str()) != CUDA_SUCCESS) return -11;
    if (drv().getfn(&cs.uk3, cs.m_uk3, "exl3_wave_uk3cb2") != CUDA_SUCCESS) return -12;
    if (drv().load(&cs.m_uk4, f_uk4.c_str()) != CUDA_SUCCESS) return -13;
    if (drv().getfn(&cs.uk4, cs.m_uk4, "exl3_wave_uk4cb2") != CUDA_SUCCESS) return -14;
    if (drv().load(&cs.m_dk3, f_dk3.c_str()) != CUDA_SUCCESS) return -15;
    if (drv().getfn(&cs.dk3, cs.m_dk3, "exl3_wave_dk3cb2") != CUDA_SUCCESS) return -16;
    if (drv().load(&cs.m_dk4, f_dk4.c_str()) != CUDA_SUCCESS) return -17;
    if (drv().getfn(&cs.dk4, cs.m_dk4, "exl3_wave_dk4cb2") != CUDA_SUCCESS) return -18;
    cs.ok = true;
    return 0;
}

}  // namespace k31_x4c_bridge

// ============================================================================
// Pure C ABI (ctypes-compatible)
// ============================================================================

extern "C" int k31_x4c_driver_available_c() {
    return k31_x4c_bridge::drv().ok ? 1 : 0;
}

extern "C" int k31_x4c_get_abi_info_c(int* out7) {
    if (!out7) return -1;
    using namespace k31_x4c_bridge;
    out7[0] = kHidden;
    out7[1] = kInter;
    out7[2] = kSlotRows;
    out7[3] = kUpGroups;
    out7[4] = kDnGroups;
    out7[5] = kBlockThreads;
    out7[6] = kCubinParams;
    return 0;
}

extern "C" int k31_x4c_init_cubins_c(int dev, const char* cubin_dir) {
    using namespace k31_x4c_bridge;
    if (!cubin_dir || !*cubin_dir) return -2;
    if (cudaSetDevice(dev) != cudaSuccess) return -1;
    cudaFree(nullptr);  // ensure primary CUDA context is active before cuModuleLoad
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_cubins.find(dev);
    if (it != g_cubins.end() && it->second.ok) return 0;
    K31CubinSet& cs = g_cubins[dev];
    return load_cubin_pair_from_dir(cs, std::string(cubin_dir));
}

extern "C" int k31_x4c_init_cubin_bytes_c(
    int dev,
    const void* uk3_bytes, const void* uk4_bytes,
    const void* dk3_bytes, const void* dk4_bytes
) {
    using namespace k31_x4c_bridge;
    if (!uk3_bytes || !uk4_bytes || !dk3_bytes || !dk4_bytes) return -2;
    if (!drv().ok) return -10;
    if (cudaSetDevice(dev) != cudaSuccess) return -1;
    cudaFree(nullptr);
    if (!drv().is_sm103_current_ctx()) return -19;
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_cubins.find(dev);
    if (it != g_cubins.end() && it->second.ok) return 0;
    K31CubinSet& cs = g_cubins[dev];
    if (drv().load_data(&cs.m_uk3, uk3_bytes) != CUDA_SUCCESS) return -11;
    if (drv().getfn(&cs.uk3, cs.m_uk3, "exl3_wave_uk3cb2") != CUDA_SUCCESS) return -12;
    if (drv().load_data(&cs.m_uk4, uk4_bytes) != CUDA_SUCCESS) return -13;
    if (drv().getfn(&cs.uk4, cs.m_uk4, "exl3_wave_uk4cb2") != CUDA_SUCCESS) return -14;
    if (drv().load_data(&cs.m_dk3, dk3_bytes) != CUDA_SUCCESS) return -15;
    if (drv().getfn(&cs.dk3, cs.m_dk3, "exl3_wave_dk3cb2") != CUDA_SUCCESS) return -16;
    if (drv().load_data(&cs.m_dk4, dk4_bytes) != CUDA_SUCCESS) return -17;
    if (drv().getfn(&cs.dk4, cs.m_dk4, "exl3_wave_dk4cb2") != CUDA_SUCCESS) return -18;
    cs.ok = true;
    return 0;
}

extern "C" int k31_x4c_layer_mixed_k3k4_c(
    int dev, uintptr_t stream_u64,
    uintptr_t x_ptr, uintptr_t out_ptr,
    uintptr_t rmap_ptr, uintptr_t rw_ptr,
    uintptr_t up_tr_ptr, uintptr_t up_suh_ptr, uintptr_t up_svh_ptr,
    uintptr_t dn_tr_ptr, uintptr_t dn_suh_ptr, uintptr_t dn_svh_ptr,
    uintptr_t a_ptr, uintptr_t cu_ptr, uintptr_t di_ptr, uintptr_t cd_ptr,
    uintptr_t tok_cnt_ptr, uintptr_t tok_src_ptr,
    int T, int n_k3, int n_k4, int chunk,
    int fast_math, int add_to_out, int out_fp32
) {
    using namespace k31_x4c_bridge;
    if (cudaSetDevice(dev) != cudaSuccess) return -1;
    if (T <= 0) return 0;

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_u64);
    const int n_tot = n_k3 + n_k4;
    if (n_tot <= 0) {
        if (!add_to_out) {
            const size_t elem_b = out_fp32 ? sizeof(float) : sizeof(__nv_bfloat16);
            cudaMemsetAsync(reinterpret_cast<void*>(out_ptr), 0, static_cast<size_t>(T) * kHidden * elem_b, stream);
        }
        return 0;
    }

    K31CubinSet cs;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        auto it = g_cubins.find(dev);
        if (it == g_cubins.end() || !it->second.ok) return -2;
        cs = it->second;
    }

    const int c = (chunk > 0) ? chunk : n_tot;
    constexpr size_t a_up_stride  = static_cast<size_t>(4) * (kHidden / 16) * 256;
    constexpr size_t cu_up_stride = static_cast<size_t>(kSlotRows) * kInter;
    constexpr size_t di_dn_stride = static_cast<size_t>(4) * (kInter / 16) * 256;
    constexpr size_t cd_dn_stride = static_cast<size_t>(kSlotRows) * kHidden;

    const __nv_bfloat16* x   = reinterpret_cast<const __nv_bfloat16*>(x_ptr);
    void* out_v              = reinterpret_cast<void*>(out_ptr);
    const int* rmap0         = reinterpret_cast<const int*>(rmap_ptr);
    const float* rw0         = reinterpret_cast<const float*>(rw_ptr);
    const uintptr_t* up_tr0  = reinterpret_cast<const uintptr_t*>(up_tr_ptr);
    const uintptr_t* up_suh0 = reinterpret_cast<const uintptr_t*>(up_suh_ptr);
    const uintptr_t* up_svh0 = reinterpret_cast<const uintptr_t*>(up_svh_ptr);
    const uintptr_t* dn_tr0  = reinterpret_cast<const uintptr_t*>(dn_tr_ptr);
    const uintptr_t* dn_suh0 = reinterpret_cast<const uintptr_t*>(dn_suh_ptr);
    const uintptr_t* dn_svh0 = reinterpret_cast<const uintptr_t*>(dn_svh_ptr);
    half* a_p                = reinterpret_cast<half*>(a_ptr);
    half* cu_p               = reinterpret_cast<half*>(cu_ptr);
    half* di_p               = reinterpret_cast<half*>(di_ptr);
    half* cd_p               = reinterpret_cast<half*>(cd_ptr);
    int* tok_cnt             = reinterpret_cast<int*>(tok_cnt_ptr);
    int* tok_src             = reinterpret_cast<int*>(tok_src_ptr);

    for (int s0 = 0; s0 < n_tot; s0 += c) {
        const int cnt  = std::min(c, n_tot - s0);
        const int c_k3 = (s0 < n_k3) ? std::min(n_k3 - s0, cnt) : 0;
        const int c_k4 = cnt - c_k3;

        const uintptr_t* u_tr  = up_tr0 + 2 * static_cast<size_t>(s0);
        const uintptr_t* u_suh = up_suh0 + 2 * static_cast<size_t>(s0);
        const uintptr_t* u_svh = up_svh0 + 2 * static_cast<size_t>(s0);
        const uintptr_t* d_tr  = dn_tr0 + static_cast<size_t>(s0);
        const uintptr_t* d_suh = dn_suh0 + static_cast<size_t>(s0);
        const uintptr_t* d_svh = dn_svh0 + static_cast<size_t>(s0);
        const int* rmap        = rmap0 + static_cast<size_t>(s0) * kSlotRows;
        const float* rw        = rw0 + static_cast<size_t>(s0) * kSlotRows;

        // 1. Stage BF16 input -> H128(x * suh) -> x4c paired layout (.cs)
        {
            const int64_t tasks = static_cast<int64_t>(2 * cnt) * 4 * 8 * (kHidden / 128);
            const int grid = static_cast<int>(std::min<int64_t>((tasks + 3) / 4, 65535));
            k31_x4c_stage_in_bf16_cs_kernel<<<grid, 128, 0, stream>>>(x, rmap, u_suh, a_p, 2 * cnt);
        }

        // 2a/2b. Native SM120 x4c Up/Gate cubins (exact 3-arg ABI: d_tr, d_a, d_c)
        if (c_k3 > 0) {
            const uintptr_t* arg_tr = u_tr;
            half* arg_a  = a_p;
            half* arg_cu = cu_p;
            void* args[3] = { (void*)&arg_tr, (void*)&arg_a, (void*)&arg_cu };
            if (drv().launch(cs.uk3, static_cast<unsigned>(2 * c_k3) * kUpGroups, 1, 1,
                             kBlockThreads, 1, 1, 0, reinterpret_cast<CUstream>(stream),
                             args, nullptr) != CUDA_SUCCESS) {
                return -4;
            }
        }
        if (c_k4 > 0) {
            const uintptr_t* arg_tr = u_tr + 2 * static_cast<size_t>(c_k3);
            half* arg_a  = a_p + 2 * static_cast<size_t>(c_k3) * a_up_stride;
            half* arg_cu = cu_p + 2 * static_cast<size_t>(c_k3) * cu_up_stride;
            void* args[3] = { (void*)&arg_tr, (void*)&arg_a, (void*)&arg_cu };
            if (drv().launch(cs.uk4, static_cast<unsigned>(2 * c_k4) * kUpGroups, 1, 1,
                             kBlockThreads, 1, 1, 0, reinterpret_cast<CUstream>(stream),
                             args, nullptr) != CUDA_SUCCESS) {
                return -4;
            }
        }

        // 3. Fused H128(c_up)*svh + Exact K3.1 SiTU(4,25) + H128(*dn_suh) -> di16x4
        {
            const int64_t tasks = static_cast<int64_t>(cnt) * 4 * 8 * (kInter / 128);
            const int grid = static_cast<int>(std::min<int64_t>((tasks + 3) / 4, 65535));
            if (fast_math) {
                k31_x4c_act_situ_kernel<true><<<grid, 128, 0, stream>>>(cu_p, rmap, di_p, u_svh, d_suh, cnt);
            } else {
                k31_x4c_act_situ_kernel<false><<<grid, 128, 0, stream>>>(cu_p, rmap, di_p, u_svh, d_suh, cnt);
            }
        }

        // 4a/4b. Native SM120 x4c Down cubins (exact 3-arg ABI: d_tr, d_a, d_c)
        if (c_k3 > 0) {
            const uintptr_t* arg_tr = d_tr;
            half* arg_di = di_p;
            half* arg_cd = cd_p;
            void* args[3] = { (void*)&arg_tr, (void*)&arg_di, (void*)&arg_cd };
            if (drv().launch(cs.dk3, static_cast<unsigned>(c_k3) * kDnGroups, 1, 1,
                             kBlockThreads, 1, 1, 0, reinterpret_cast<CUstream>(stream),
                             args, nullptr) != CUDA_SUCCESS) {
                return -5;
            }
        }
        if (c_k4 > 0) {
            const uintptr_t* arg_tr = d_tr + static_cast<size_t>(c_k3);
            half* arg_di = di_p + static_cast<size_t>(c_k3) * di_dn_stride;
            half* arg_cd = cd_p + static_cast<size_t>(c_k3) * cd_dn_stride;
            void* args[3] = { (void*)&arg_tr, (void*)&arg_di, (void*)&arg_cd };
            if (drv().launch(cs.dk4, static_cast<unsigned>(c_k4) * kDnGroups, 1, 1,
                             kBlockThreads, 1, 1, 0, reinterpret_cast<CUstream>(stream),
                             args, nullptr) != CUDA_SUCCESS) {
                return -5;
            }
        }

        // 5. Deterministic token-major H128*svh*w gather (0 atomics!)
        cudaMemsetAsync(tok_cnt, 0, static_cast<size_t>(T) * sizeof(int), stream);
        k31_x4c_build_inv_map_kernel<<<(cnt * kSlotRows + 255) / 256, 256, 0, stream>>>(
            rmap, cnt, tok_cnt, tok_src);

        const int64_t gather_tasks = static_cast<int64_t>(T) * (kHidden / 128);
        const int gather_grid = static_cast<int>((gather_tasks + 7) / 8);
        const int overwrite = (add_to_out == 0 && s0 == 0) ? 1 : 0;
        if (out_fp32) {
            k31_x4c_out_det_gather_kernel<true><<<gather_grid, 256, 0, stream>>>(
                cd_p, out_v, rw, d_svh, tok_cnt, tok_src, T, overwrite);
        } else {
            k31_x4c_out_det_gather_kernel<false><<<gather_grid, 256, 0, stream>>>(
                cd_p, out_v, rw, d_svh, tok_cnt, tok_src, T, overwrite);
        }
    }

    return (cudaPeekAtLastError() == cudaSuccess) ? 0 : -6;
}
