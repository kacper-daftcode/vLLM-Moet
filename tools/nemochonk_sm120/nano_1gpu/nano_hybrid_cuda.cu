// SPDX-License-Identifier: Apache-2.0
// nano_hybrid_cuda.cu — In-graph CUDA kernels for NemoChonk-Nano 1x RTX 5090 MoET Hybrid:
//   1. publish_nano_hybrid: single-read slot_map[512] -> mapped_ids + pinned NanoRequest + release.sys
//   2. wait_inject_nano_hybrid: bounded spin on NanoAck::seq -> fp32 staging add into bf16 routed_output
//   3. repack_slots_nano_hybrid: bit-exact copy-stream repack of raw MXFP4 records straight into resident pool slots
//   4. update_slot_map_nano_hybrid: stream-ordered slot_map updates (no host sync, no graph recapture)
//   5. prefill_remap_nano_hybrid: fast remap of topk_ids through slot_map / round_map for eager prefill

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <algorithm>
#include <cstdint>

#include "nano_hybrid_abi.h"

namespace {

__device__ __forceinline__ uint64_t read_globaltimer_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const volatile uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void st_release_sys_u32(volatile uint32_t* p, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

// Single CTA (256 threads): reads slot_map[512] ONCE per pair, writes mapped_ids,
// copies x_bf16 [M, 768] if any miss (or always for <=32 tokens: only 1.5-18 KB!),
// writes NanoRequest, bumps req->seq with release.sys!
__global__ void publish_nano_hybrid_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,      // [M, 768]
    const int32_t* __restrict__ topk_ids,          // [M * topk]
    const float* __restrict__ topk_weights,        // [M * topk]
    const int32_t* __restrict__ slot_map,          // [512] (-1 = not resident)
    int32_t* __restrict__ mapped_ids,              // [M * topk] output for GPU Sm120Mxfp4W4A8Experts
    uint32_t* __restrict__ dev_seq,                // [1] per-layer monotonic sequence counter
    NanoRequest* __restrict__ req,                 // pinned device-mapped host mailbox
    int M, int topk
) {
    __shared__ int s_n_miss;
    __shared__ uint32_t s_next_seq;
    const int tid = threadIdx.x;
    const int num_pairs = M * topk;

    if (tid == 0) {
        s_n_miss = 0;
        s_next_seq = (*dev_seq) + 1u;
        *dev_seq = s_next_seq;
    }
    __syncthreads();

    // Step 1: Every pair reads slot_map ONCE (guaranteed consistent split between GPU and CPU!)
    for (int p = tid; p < num_pairs; p += blockDim.x) {
        int e = topk_ids[p];
        req->all_ids[p] = (int16_t)e;
        if (e < 0 || e >= NANO_E) {
            mapped_ids[p] = -1;
            continue;
        }
        int sl = slot_map[e];
        if (sl >= 0) {
            mapped_ids[p] = sl;
        } else {
            mapped_ids[p] = -1;
            int idx = atomicAdd(&s_n_miss, 1);
            req->miss_tok[idx] = (int16_t)(p / topk);
            req->miss_exp[idx] = (int16_t)e;
            req->miss_wt[idx] = topk_weights[p];
        }
    }
    __syncthreads();

    const int n_miss = s_n_miss;
    // Step 2: Copy latent x_bf16 [M, 768] into mailbox ONLY when there is at least 1 miss!
    if (n_miss > 0) {
        const int total_u4 = (M * NANO_H) / 8;  // 96 uint4 per token
        const uint4* src = reinterpret_cast<const uint4*>(x_bf16);
        uint4* dst = reinterpret_cast<uint4*>(req->x_bf16);
        for (int i = tid; i < total_u4; i += blockDim.x) {
            dst[i] = src[i];
        }
    }

    if (tid == 0) {
        req->num_tokens = M;
        req->num_misses = n_miss;
        req->num_all_pairs = num_pairs;
        req->t_pub_gpu_ns = read_globaltimer_ns();
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence_system();
        st_release_sys_u32(&req->seq, s_next_seq);
    }
}

// Single CTA (192 threads -> 192 x 4 = 768 cols!): waits on ack->seq >= *dev_seq (bounded timeout -> fail-closed),
// then adds ack->staging [M, 768] fp32 into routed_out [M, 768] bf16!
__global__ void wait_inject_nano_hybrid_kernel(
    __nv_bfloat16* __restrict__ routed_out,        // [M, 768] in/out
    const uint32_t* __restrict__ dev_seq,          // [1] expected seq published by publish()
    const NanoRequest* __restrict__ req,           // check num_misses == 0 fast path? Wait: MUST wait for ack->seq to keep seq lockstep!
    NanoAck* __restrict__ ack,                     // pinned device-mapped ack + fp32 staging
    int32_t* __restrict__ err_flag,                // [1] fail-closed error word
    int M, uint64_t timeout_ns
) {
    __shared__ int s_n_miss;
    __shared__ int s_ok;
    const int tid = threadIdx.x;

    if (tid == 0) {
        const uint32_t want = *dev_seq;
        const uint64_t t0 = read_globaltimer_ns();
        int ok = 1;
        while (ld_acquire_sys_u32(&ack->seq) < want) {
            if ((read_globaltimer_ns() - t0) > timeout_ns) {
                ok = 0;
                *err_flag = 1;
                break;
            }
            __nanosleep(64);
        }
        const uint64_t t1 = read_globaltimer_ns();
        ack->t_wait_begin_gpu_ns = t0;
        ack->t_wait_end_gpu_ns = t1;
        if (ok && ack->status != 0) {
            ok = 0;
            *err_flag = ack->status;
        }
        s_ok = ok;
        s_n_miss = req->num_misses;
    }
    __syncthreads();

    if (!s_ok || s_n_miss == 0) return;

    const int total = M * NANO_H;
    for (int i = tid; i < total; i += blockDim.x) {
        float v = __bfloat162float(routed_out[i]) + ack->staging[i];
        routed_out[i] = __float2bfloat16_rn(v);
    }
}

// Bit-exact slot repack matching nemochonk_moe_w4a8_sm120.cu::prepare_weights_kernel!
// Repacks K_cnt contiguous raw records (each NANO_REC_BYTES) from `raw_recs` directly into
// destination slots `dst_slots[0..K_cnt-1]` of the layer's prepared w1/w1_sf/w2/w2_sf pools!
__global__ void repack_one_proj_slots_kernel(
    const uint8_t* __restrict__ raw_recs,   // [K_cnt, NANO_REC_BYTES]
    int64_t off_w, int64_t off_sf,
    const int32_t* __restrict__ dst_slots,  // [K_cnt]
    uint32_t* __restrict__ w_pool,          // [R, N/128, K/32, 4, 32, 4] u32
    uint32_t* __restrict__ sf_pool,         // [R, N/128, K/128, 128] u32
    int K_cnt, int N_dim, int K_dim
) {
    const int n_tiles = N_dim / 128;
    const int k32_cnt = K_dim / 32;
    const int k128_cnt = K_dim / 128;
    const int64_t lanes_per_exp = (int64_t)n_tiles * k32_cnt * 128;
    const int64_t total_lanes = (int64_t)K_cnt * lanes_per_exp;
    const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;

    for (int64_t idx = tid; idx < total_lanes; idx += stride) {
        const int64_t e_idx = idx / lanes_per_exp;
        const int64_t local = idx - e_idx * lanes_per_exp;
        const int slot = dst_slots[e_idx];
        const int l = (int)(local & 31);
        const int w = (int)((local >> 5) & 3);
        int64_t tmp = local >> 7;
        const int kb = (int)(tmp % k32_cnt);
        const int nt128 = (int)(tmp / k32_cnt);

        const int q = l >> 2;
        const int c = l & 3;
        const uint8_t* w_raw = raw_recs + e_idx * NANO_REC_BYTES + off_w;
        uint4 pack;
        uint32_t* pw = reinterpret_cast<uint32_t*>(&pack);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int row = nt128 * 128 + w * 32 + nt * 8 + q;
            const uint8_t* src = w_raw + (int64_t)row * (K_dim / 2) + kb * 16;
            const uint16_t lo16 = *reinterpret_cast<const uint16_t*>(src + 2 * c);
            const uint16_t hi16 = *reinterpret_cast<const uint16_t*>(src + 8 + 2 * c);
            pw[nt] = (uint32_t)lo16 | ((uint32_t)hi16 << 16);
        }
        const int64_t out_lane = (int64_t)slot * lanes_per_exp + local;
        *reinterpret_cast<uint4*>(w_pool + out_lane * 4) = pack;
    }

    const int64_t sf_per_exp = (int64_t)n_tiles * k128_cnt * 128;
    const int64_t total_sf = (int64_t)K_cnt * sf_per_exp;
    for (int64_t idx = tid; idx < total_sf; idx += stride) {
        const int64_t e_idx = idx / sf_per_exp;
        const int64_t local = idx - e_idx * sf_per_exp;
        const int slot = dst_slots[e_idx];
        const int col = (int)(local & 127);
        int64_t tmp = local >> 7;
        const int s = (int)(tmp % k128_cnt);
        const int nt128 = (int)(tmp / k128_cnt);
        const int row = nt128 * 128 + col;
        const uint8_t* sf_raw = raw_recs + e_idx * NANO_REC_BYTES + off_sf;
        sf_pool[(int64_t)slot * sf_per_exp + local] = *reinterpret_cast<const uint32_t*>(sf_raw + (int64_t)row * k32_cnt + s * 4);
    }
}

__global__ void update_slot_map_kernel(int32_t* __restrict__ slot_map, const int32_t* __restrict__ keys,
                                       const int32_t* __restrict__ vals, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int k = keys[i];
        if (k >= 0 && k < NANO_E) slot_map[k] = vals[i];
    }
}

__global__ void prefill_remap_kernel(const int32_t* __restrict__ topk_ids, const int32_t* __restrict__ table,
                                     int32_t* __restrict__ mapped_ids, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int e = topk_ids[i];
        mapped_ids[i] = (e >= 0 && e < NANO_E) ? table[e] : -1;
    }
}

}  // namespace

int64_t alloc_mapped_host_bytes(int64_t nbytes) {
    void* ptr = nullptr;
    cudaError_t err = cudaHostAlloc(&ptr, (size_t)nbytes, cudaHostAllocMapped);
    TORCH_CHECK(err == cudaSuccess, "cudaHostAlloc failed: ", cudaGetErrorString(err));
    memset(ptr, 0, (size_t)nbytes);
    return reinterpret_cast<int64_t>(ptr);
}

int64_t host_ptr_to_dev_ptr(int64_t host_ptr) {
    void* dev_ptr = nullptr;
    cudaError_t err = cudaHostGetDevicePointer(&dev_ptr, reinterpret_cast<void*>(host_ptr), 0);
    TORCH_CHECK(err == cudaSuccess, "cudaHostGetDevicePointer failed: ", cudaGetErrorString(err));
    return reinterpret_cast<int64_t>(dev_ptr);
}

int64_t mmap_and_pin_file(const std::string& path, int64_t expected_bytes) {
    int fd = open(path.c_str(), O_RDONLY);
    TORCH_CHECK(fd >= 0, "open failed for ", path);
    void* ptr = mmap(nullptr, (size_t)expected_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    TORCH_CHECK(ptr != MAP_FAILED, "mmap failed");
    madvise(ptr, (size_t)expected_bytes, MADV_HUGEPAGE);
    // Read file sequentially into anonymous THP RAM
    size_t done = 0;
    uint8_t* dst = reinterpret_cast<uint8_t*>(ptr);
    while (done < (size_t)expected_bytes) {
        ssize_t r = read(fd, dst + done, std::min<size_t>(1 << 26, (size_t)expected_bytes - done));
        TORCH_CHECK(r > 0, "short read on ", path);
        done += (size_t)r;
    }
    close(fd);
    cudaError_t err = cudaHostRegister(ptr, (size_t)expected_bytes, cudaHostRegisterDefault);
    TORCH_CHECK(err == cudaSuccess, "cudaHostRegister store failed: ", cudaGetErrorString(err));
    return reinterpret_cast<int64_t>(ptr);
}

void publish_nano_hybrid(
    torch::Tensor x_bf16, torch::Tensor topk_ids, torch::Tensor topk_weights,
    torch::Tensor slot_map, torch::Tensor mapped_ids, torch::Tensor dev_seq,
    int64_t req_dev_ptr
) {
    const int M = (int)topk_ids.size(0);
    const int topk = (int)topk_ids.size(1);
    if (M == 0) return;
    const c10::cuda::OptionalCUDAGuard guard(x_bf16.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    publish_nano_hybrid_kernel<<<1, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16.data_ptr()),
        topk_ids.data_ptr<int32_t>(),
        topk_weights.data_ptr<float>(),
        slot_map.data_ptr<int32_t>(),
        mapped_ids.data_ptr<int32_t>(),
        reinterpret_cast<uint32_t*>(dev_seq.data_ptr<int32_t>()),
        reinterpret_cast<NanoRequest*>(req_dev_ptr),
        M, topk
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void wait_inject_nano_hybrid(
    torch::Tensor routed_out, torch::Tensor dev_seq,
    int64_t req_dev_ptr, int64_t ack_dev_ptr, torch::Tensor err_flag, int64_t timeout_ms
) {
    const int M = (int)routed_out.size(0);
    if (M == 0) return;
    const c10::cuda::OptionalCUDAGuard guard(routed_out.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    wait_inject_nano_hybrid_kernel<<<1, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(routed_out.data_ptr()),
        reinterpret_cast<const uint32_t*>(dev_seq.data_ptr<int32_t>()),
        reinterpret_cast<const NanoRequest*>(req_dev_ptr),
        reinterpret_cast<NanoAck*>(ack_dev_ptr),
        err_flag.data_ptr<int32_t>(),
        M, (uint64_t)timeout_ms * 1000000ULL
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void h2d_and_repack_slots(
    int64_t store_host_ptr,
    torch::Tensor src_experts_cpu,    // [K] int32 CPU
    torch::Tensor dst_slots_gpu,      // [K] int32 GPU
    torch::Tensor raw_stage_gpu,      // [>=K, NANO_REC_BYTES] uint8 GPU
    torch::Tensor w1_pool, torch::Tensor w1_sf_pool,
    torch::Tensor w2_pool, torch::Tensor w2_sf_pool
) {
    const int K_cnt = (int)src_experts_cpu.numel();
    if (K_cnt == 0) return;
    const c10::cuda::OptionalCUDAGuard guard(w1_pool.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    const uint8_t* store_base = reinterpret_cast<const uint8_t*>(store_host_ptr);
    uint8_t* stage_base = raw_stage_gpu.data_ptr<uint8_t>();
    const int32_t* exps = src_experts_cpu.data_ptr<int32_t>();
    for (int i = 0; i < K_cnt; ++i) {
        cudaMemcpyAsync(
            stage_base + (int64_t)i * NANO_REC_BYTES,
            store_base + (int64_t)exps[i] * NANO_REC_BYTES,
            NANO_REC_BYTES, cudaMemcpyHostToDevice, stream
        );
    }

    const int grid = std::min(K_cnt * 128, 4096);
    // Repack w1 (N=4096, K=768)
    repack_one_proj_slots_kernel<<<grid, 256, 0, stream>>>(
        stage_base, 0, NANO_W1_BYTES,
        dst_slots_gpu.data_ptr<int32_t>(),
        reinterpret_cast<uint32_t*>(w1_pool.data_ptr()),
        reinterpret_cast<uint32_t*>(w1_sf_pool.data_ptr()),
        K_cnt, NANO_N, NANO_H
    );
    // Repack w2 (N=768, K=4096)
    repack_one_proj_slots_kernel<<<grid, 256, 0, stream>>>(
        stage_base, NANO_W1_BYTES + NANO_W1S_BYTES, NANO_W1_BYTES + NANO_W1S_BYTES + NANO_W2_BYTES,
        dst_slots_gpu.data_ptr<int32_t>(),
        reinterpret_cast<uint32_t*>(w2_pool.data_ptr()),
        reinterpret_cast<uint32_t*>(w2_sf_pool.data_ptr()),
        K_cnt, NANO_H, NANO_N
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void update_slot_map(torch::Tensor slot_map, torch::Tensor keys, torch::Tensor vals) {
    const int n = (int)keys.numel();
    if (n == 0) return;
    const c10::cuda::OptionalCUDAGuard guard(slot_map.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    update_slot_map_kernel<<<(n + 63) / 64, 64, 0, stream>>>(
        slot_map.data_ptr<int32_t>(), keys.data_ptr<int32_t>(), vals.data_ptr<int32_t>(), n
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void prefill_remap(torch::Tensor topk_ids, torch::Tensor table, torch::Tensor mapped_ids) {
    const int n = (int)topk_ids.numel();
    if (n == 0) return;
    const c10::cuda::OptionalCUDAGuard guard(topk_ids.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    prefill_remap_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
        topk_ids.data_ptr<int32_t>(), table.data_ptr<int32_t>(), mapped_ids.data_ptr<int32_t>(), n
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("alloc_mapped_host_bytes", &alloc_mapped_host_bytes);
    m.def("host_ptr_to_dev_ptr", &host_ptr_to_dev_ptr);
    m.def("mmap_and_pin_file", &mmap_and_pin_file);
    m.def("publish_nano_hybrid", &publish_nano_hybrid);
    m.def("wait_inject_nano_hybrid", &wait_inject_nano_hybrid);
    m.def("h2d_and_repack_slots", &h2d_and_repack_slots);
    m.def("update_slot_map", &update_slot_map);
    m.def("prefill_remap", &prefill_remap);
}
