// cpu_tier_cuda.cu — the GPU side of the CPU expert tier for Kimi-K3.1-Pro as a torch extension (the kernels of
// tools/dsv41_5090/cpu_tier/cpu_tier_cuda.cu in the K3.1 geometry: cpu_tier_abi.h for the mailbox, MOE_INTER_R for
// the slice a record holds; one slice per rank, so the virtual-rank kernels are not here). NOT YET RUN ON A GPU: a
// port by constants, waiting for its op-level tests; without a GPU the same source is built for the host and its
// logic tested there (cuda_host_emu.py, which rewrites the launches and the PTX statements of this file by a fixed
// list - a new launch or PTX statement has to be added to that list). The step counter bumped in-graph, the
// publish kernel (split the routing against the resident slot table, hand the missing pairs and the quantized tokens
// to the host through a mapped mailbox, system-scope release of the step id), and the wait + inject kernel (spin on
// the host's ack with system-scope acquire loads and a bounded timeout, then copy the host's bf16 rows into
// route_output; on a timeout arm the error word so that the engine fails the step closed and later waits short-
// circuit). Everything is capturable: no host syncs, no allocations, the stream's order only.
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <vector>

#include "cpu_tier_abi.h"

#ifndef MOE_INTER_R
#define MOE_INTER_R 384   // intermediate rows per TP rank: 3072 / 8 (TP4: 768)
#endif

namespace {

__device__ __forceinline__ unsigned long long gtimer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
__device__ __forceinline__ uint32_t ld_acquire_sys(const volatile uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void st_release_sys(volatile uint32_t* p, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__global__ void step_begin_kernel(int* step_dev) {
    if (threadIdx.x == 0) step_dev[0] += 1;
}

// one CTA: remap, compact the misses in shared memory (zero serial PCIe writes!), copy tokens + pairs in parallel,
// release the request under ONE single __threadfence_system() + st.release.sys
__global__ void publish_kernel(CpuTierRequest* req, int* seq_dev, const int* ids, const float* wts,
                               const int* slot, int* remapped, int n_pairs, int topk, const uint8_t* a_values,
                               const uint8_t* a_scales, int n_tokens) {
    __shared__ int s_n;
    __shared__ int s_ids[CPU_TIER_MAX_PAIRS];
    __shared__ int s_rem[CPU_TIER_MAX_PAIRS];
    __shared__ CpuTierPair s_pairs[CPU_TIER_MAX_PAIRS];
    const int tid = threadIdx.x;
    // Read slot table ONCE per pair (race-free with concurrent copy-stream promotions)
    for (int p = tid; p < n_pairs; p += blockDim.x) {
        const int e = ids[p];
        const int r = e >= 0 ? slot[e] : -1;
        remapped[p] = r;
        s_ids[p] = e;
        s_rem[p] = r;
        req->ids[p] = (int16_t)e;
    }
    __syncthreads();
    if (tid == 0) {
        int n = 0;
        for (int p = 0; p < n_pairs; ++p) {
            const int e = s_ids[p];
            if (e >= 0 && s_rem[p] < 0 && n < CPU_TIER_MAX_PAIRS) {
                CpuTierPair pr;
                pr.token = (uint16_t)(p / topk);
                pr.expert = (uint16_t)e;
                pr.row = (uint16_t)p;
                pr.pad = 0;
                pr.weight = wts[p];
                s_pairs[n++] = pr;
            }
        }
        s_n = n;
    }
    // Copy quantized activations in parallel (16-B vector stores) while tid 0 compacts in smem
    {
        const uint4* src = reinterpret_cast<const uint4*>(a_values);
        uint4* dst = reinterpret_cast<uint4*>(&req->a_values[0][0]);
        const int nv = n_tokens * (CPU_TIER_HID / 16);
        for (int i = tid; i < nv; i += blockDim.x) dst[i] = src[i];
        const uint4* ssrc = reinterpret_cast<const uint4*>(a_scales);
        uint4* sdst = reinterpret_cast<uint4*>(&req->a_scales[0][0]);
        const int ns = n_tokens * (CPU_TIER_SCALES / 16);
        for (int i = tid; i < ns; i += blockDim.x) sdst[i] = ssrc[i];
    }
    __syncthreads();
    // Copy compacted pairs from smem -> mapped host memory in parallel (12 B/pair)
    const int n_miss = s_n;
    for (int i = tid; i < n_miss; i += blockDim.x) req->pairs[i] = s_pairs[i];
    if (tid == 0) {
        req->n_pairs = (uint32_t)n_miss;
        req->n_tokens = (uint32_t)n_tokens;
        req->n_all = (uint32_t)n_pairs;
        req->flags = 0;
        req->t_publish_ns = gtimer();
        seq_dev[0] = seq_dev[0] + 1;
    }
    __syncthreads();
    __threadfence_system();
    if (tid == 0) {
        st_release_sys(&req->step, (uint32_t)seq_dev[0]);
    }
}

// every CTA spins on the ack (thread 0), then copies its share of the rows from the staging area
__global__ void wait_inject_kernel(const CpuTierAck* ack, const CpuTierRequest* req, const uint16_t* staging,
                                   const int* seq_dev, uint16_t* route, int route_stride, volatile uint32_t* err,
                                   long long timeout_ns) {
    __shared__ int s_n;
    const int tid = threadIdx.x;
    if (tid == 0) {
        const uint32_t step = (uint32_t)seq_dev[0];  // the sequence number the layer's publish used
        int n = 0;
        if (ld_acquire_sys(err) == 0) {
            const unsigned long long t0 = gtimer();
            bool ok = false;
            for (;;) {
                const uint32_t a = ld_acquire_sys(&ack->step);
                if (a == step) { ok = true; break; }
                if ((long long)(gtimer() - t0) > timeout_ns) break;
            }
            if (!ok) {
                st_release_sys(err, CPU_TIER_ERR_TIMEOUT);
            } else if (ack->status != 0) {
                st_release_sys(err, 16u + ack->status);
            } else {
                n = (int)req->n_pairs;
            }
        }
        s_n = n;
    }
    __syncthreads();
    __threadfence_system();
    const int n = s_n;
    for (int i = blockIdx.x; i < n; i += gridDim.x) {
        const int row = req->pairs[i].row;
        const uint4* src = reinterpret_cast<const uint4*>(staging + (size_t)i * CPU_TIER_HID);
        uint4* dst = reinterpret_cast<uint4*>(route + (size_t)row * route_stride);
        for (int j = tid; j < CPU_TIER_HID / 8; j += blockDim.x) dst[j] = src[j];
    }
}

// ---- promotion: a checkpoint-layout record -> b12x's prepared layout at pool slot s (the permutations measured by
// a layout probe on the GPU). Record, with I = MOE_INTER_R and K = 3584: w1n [I][K / 2] | w1s [I][K / 32] | w3n | w3s |
// w2n [K][I / 2] | w2s [K][I / 32] (../cpu_moe/k31_mxfp4.py).
// The w13 input b12x saw is [w1; w3] nibbles (gate rows then up rows), its scales [w1s; w3s] bytes.
// A record holds the checkpoint's bytes, FP4 -0 codes (0x8) included. vLLM clears the sign of every zero code
// before b12x prepares the weights, so a resident slot never holds a -0; a repacked slot must not either - then
// it is, byte for byte, what b12x would have prepared for that expert.
constexpr int64_t GEO_K = CPU_TIER_HID, GEO_I = MOE_INTER_R;
constexpr int64_t W1N_BYTES = GEO_I * (GEO_K / 2), W1S_BYTES = GEO_I * (GEO_K / 32), W2N_BYTES = GEO_K * (GEO_I / 2);
constexpr int64_t REC_W1N = 0, REC_W1S = W1N_BYTES, REC_W3N = REC_W1S + W1S_BYTES, REC_W3S = REC_W3N + W1N_BYTES,
                  REC_W2N = REC_W3S + W1S_BYTES, REC_W2S = REC_W2N + W2N_BYTES;
constexpr int64_t REC_BYTES = REC_W2S + GEO_K * (GEO_I / 32);   // 2,193,408 at 384 rows, 4,386,816 at 768
constexpr int64_t W13_NIB = 4 * W1N_BYTES, W13S_B = 2 * W1S_BYTES, W2_NIB = 2 * W2N_BYTES, W2S_B = GEO_K * (GEO_I / 32);
static_assert(REC_BYTES % 512 == 0, "a record is a whole number of 512-B sectors");

__device__ __forceinline__ uint8_t fp4_canonical(uint8_t code) { return code == 0x8 ? 0 : code; }   // -0 -> +0

__device__ __forceinline__ uint8_t rec_nibble_w13(const uint8_t* rec, int64_t i) {  // input nibble i of [w1n; w3n]
    const int64_t byte = i >> 1;
    const uint8_t b = byte < W1N_BYTES ? rec[REC_W1N + byte] : rec[REC_W3N + byte - W1N_BYTES];
    return fp4_canonical((i & 1) ? (b >> 4) : (b & 0xF));
}
__device__ __forceinline__ uint8_t rec_nibble_w2(const uint8_t* rec, int64_t i) {
    const uint8_t b = rec[REC_W2N + (i >> 1)];
    return fp4_canonical((i & 1) ? (b >> 4) : (b & 0xF));
}
__device__ __forceinline__ uint8_t rec_scale_w13(const uint8_t* rec, int64_t i) {
    return i < W1S_BYTES ? rec[REC_W1S + i] : rec[REC_W3S + i - W1S_BYTES];
}

__global__ void repack_kernel(const uint8_t* rec, const int32_t* idx_w13, const int32_t* idx_w13s, const int32_t* idx_w2,
                              const int32_t* idx_w2s, uint8_t* out_w13, uint8_t* out_w13s, uint8_t* out_w2, uint8_t* out_w2s) {
    const int64_t j = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    // output bytes: w13 (W13_NIB / 2), w2 (W2_NIB / 2), w13s (W13S_B), w2s (W2S_B) — one grid, ranges in that order
    if (j < W13_NIB / 2) {
        out_w13[j] = rec_nibble_w13(rec, idx_w13[2 * j]) | (rec_nibble_w13(rec, idx_w13[2 * j + 1]) << 4);
    } else if (j < W13_NIB / 2 + W2_NIB / 2) {
        const int64_t k = j - W13_NIB / 2;
        out_w2[k] = rec_nibble_w2(rec, idx_w2[2 * k]) | (rec_nibble_w2(rec, idx_w2[2 * k + 1]) << 4);
    } else if (j < W13_NIB / 2 + W2_NIB / 2 + W13S_B) {
        const int64_t k = j - W13_NIB / 2 - W2_NIB / 2;
        out_w13s[k] = rec_scale_w13(rec, idx_w13s[k]);
    } else if (j < W13_NIB / 2 + W2_NIB / 2 + W13S_B + W2S_B) {
        const int64_t k = j - W13_NIB / 2 - W2_NIB / 2 - W13S_B;
        out_w2s[k] = rec[REC_W2S + idx_w2s[k]];
    }
}

}  // namespace

// record (device uint8 [REC_BYTES]) -> slot `slot` of the pool tensors ([R, words] int32 each, b12x's prepared layout)
void repack_record(torch::Tensor record, torch::Tensor idx_w13, torch::Tensor idx_w13s, torch::Tensor idx_w2,
                   torch::Tensor idx_w2s, torch::Tensor pool_w13, torch::Tensor pool_w13s, torch::Tensor pool_w2,
                   torch::Tensor pool_w2s, int64_t slot) {
    TORCH_CHECK(record.scalar_type() == torch::kUInt8 && record.numel() == REC_BYTES && record.is_cuda());
    TORCH_CHECK(idx_w13.numel() == W13_NIB && idx_w2.numel() == W2_NIB && idx_w13s.numel() == W13S_B && idx_w2s.numel() == W2S_B);
    TORCH_CHECK(pool_w13.size(1) * (int64_t)pool_w13.element_size() == W13_NIB / 2 && pool_w2.size(1) * (int64_t)pool_w2.element_size() == W2_NIB / 2);
    TORCH_CHECK(pool_w13s.size(1) * (int64_t)pool_w13s.element_size() == W13S_B && pool_w2s.size(1) * (int64_t)pool_w2s.element_size() == W2S_B);
    TORCH_CHECK(slot >= 0 && slot < pool_w13.size(0));
    const int64_t total = W13_NIB / 2 + W2_NIB / 2 + W13S_B + W2S_B;
    const int threads = 256;
    const int blocks = (int)((total + threads - 1) / threads);
    repack_kernel<<<blocks, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        record.data_ptr<uint8_t>(), idx_w13.data_ptr<int32_t>(), idx_w13s.data_ptr<int32_t>(), idx_w2.data_ptr<int32_t>(),
        idx_w2s.data_ptr<int32_t>(), reinterpret_cast<uint8_t*>(pool_w13.data_ptr()) + slot * (W13_NIB / 2),
        reinterpret_cast<uint8_t*>(pool_w13s.data_ptr()) + slot * W13S_B, reinterpret_cast<uint8_t*>(pool_w2.data_ptr()) + slot * (W2_NIB / 2),
        reinterpret_cast<uint8_t*>(pool_w2s.data_ptr()) + slot * W2S_B);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

// N records (a device staging [N, REC_BYTES]) into N slots in one launch (blockIdx.y = the record): the prefill's
// streamed experts (phase 2.5); the per-record repack above is launch/latency-bound at ~100 us
struct RepackBatch { int n; int slot[256]; };

__global__ void repack_batch_kernel(const uint8_t* staging, const int32_t* idx_w13, const int32_t* idx_w13s,
                                    const int32_t* idx_w2, const int32_t* idx_w2s, uint8_t* pool_w13, uint8_t* pool_w13s,
                                    uint8_t* pool_w2, uint8_t* pool_w2s, RepackBatch b) {
    const int r = blockIdx.y;
    if (r >= b.n) return;
    const uint8_t* rec = staging + (int64_t)r * REC_BYTES;
    const int64_t s = b.slot[r];
    const int64_t j = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j < W13_NIB / 2) {
        pool_w13[s * (W13_NIB / 2) + j] = rec_nibble_w13(rec, idx_w13[2 * j]) | (rec_nibble_w13(rec, idx_w13[2 * j + 1]) << 4);
    } else if (j < W13_NIB / 2 + W2_NIB / 2) {
        const int64_t k = j - W13_NIB / 2;
        pool_w2[s * (W2_NIB / 2) + k] = rec_nibble_w2(rec, idx_w2[2 * k]) | (rec_nibble_w2(rec, idx_w2[2 * k + 1]) << 4);
    } else if (j < W13_NIB / 2 + W2_NIB / 2 + W13S_B) {
        const int64_t k = j - W13_NIB / 2 - W2_NIB / 2;
        pool_w13s[s * W13S_B + k] = rec_scale_w13(rec, idx_w13s[k]);
    } else if (j < W13_NIB / 2 + W2_NIB / 2 + W13S_B + W2S_B) {
        const int64_t k = j - W13_NIB / 2 - W2_NIB / 2 - W13S_B;
        pool_w2s[s * W2S_B + k] = rec[REC_W2S + idx_w2s[k]];
    }
}

void repack_batch(torch::Tensor staging, torch::Tensor idx_w13, torch::Tensor idx_w13s, torch::Tensor idx_w2,
                  torch::Tensor idx_w2s, torch::Tensor pool_w13, torch::Tensor pool_w13s, torch::Tensor pool_w2,
                  torch::Tensor pool_w2s, std::vector<int64_t> slots) {
    TORCH_CHECK(staging.scalar_type() == torch::kUInt8 && staging.is_cuda() && staging.dim() == 2 && staging.size(1) == REC_BYTES);
    TORCH_CHECK(slots.size() <= 256 && (int64_t)slots.size() <= staging.size(0));
    TORCH_CHECK(pool_w13.size(1) * (int64_t)pool_w13.element_size() == W13_NIB / 2 && pool_w2.size(1) * (int64_t)pool_w2.element_size() == W2_NIB / 2);
    TORCH_CHECK(pool_w13s.size(1) * (int64_t)pool_w13s.element_size() == W13S_B && pool_w2s.size(1) * (int64_t)pool_w2s.element_size() == W2S_B);
    if (slots.empty()) return;
    RepackBatch b;
    b.n = (int)slots.size();
    for (int i = 0; i < b.n; ++i) {
        TORCH_CHECK(slots[i] >= 0 && slots[i] < pool_w13.size(0));
        b.slot[i] = (int)slots[i];
    }
    const int64_t total = W13_NIB / 2 + W2_NIB / 2 + W13S_B + W2S_B;
    const int threads = 256;
    dim3 grid((unsigned)((total + threads - 1) / threads), (unsigned)b.n);
    repack_batch_kernel<<<grid, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        staging.data_ptr<uint8_t>(), idx_w13.data_ptr<int32_t>(), idx_w13s.data_ptr<int32_t>(), idx_w2.data_ptr<int32_t>(),
        idx_w2s.data_ptr<int32_t>(), reinterpret_cast<uint8_t*>(pool_w13.data_ptr()), reinterpret_cast<uint8_t*>(pool_w13s.data_ptr()),
        reinterpret_cast<uint8_t*>(pool_w2.data_ptr()), reinterpret_cast<uint8_t*>(pool_w2s.data_ptr()), b);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

// N pinned host records into a device staging [N, REC_BYTES] (cudaMemcpyAsync each, current stream)
void stage_records(torch::Tensor staging, std::vector<int64_t> host_ptrs) {
    TORCH_CHECK(staging.scalar_type() == torch::kUInt8 && staging.is_cuda() && staging.dim() == 2 && staging.size(1) == REC_BYTES);
    TORCH_CHECK((int64_t)host_ptrs.size() <= staging.size(0));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    for (size_t i = 0; i < host_ptrs.size(); ++i)
        TORCH_CHECK(cudaMemcpyAsync(staging.data_ptr<uint8_t>() + i * REC_BYTES, (const void*)(uintptr_t)host_ptrs[i], REC_BYTES,
                                    cudaMemcpyHostToDevice, stream) == cudaSuccess, "staging H2D failed");
}

// ---- batched promotions (phase 2.4: the host side of ~30 promotions per step was 20 ms of torch ops) ----------
struct TableWrites { int n; int e[64]; int v[64]; };

__global__ void table_write_kernel(int* table, TableWrites w) {
    const int i = threadIdx.x;
    if (i < w.n) table[w.e[i]] = w.v[i];
}

// slot_table[experts[i]] = values[i] (<= 64 entries), one launch on the current stream
void table_write(torch::Tensor slot_table, std::vector<int64_t> experts, std::vector<int64_t> values) {
    TORCH_CHECK(slot_table.scalar_type() == torch::kInt32 && slot_table.is_cuda());
    TORCH_CHECK(experts.size() == values.size() && experts.size() <= 64);
    if (experts.empty()) return;
    TableWrites w;
    w.n = (int)experts.size();
    for (int i = 0; i < w.n; ++i) {
        TORCH_CHECK(experts[i] >= 0 && experts[i] < slot_table.numel());
        w.e[i] = (int)experts[i];
        w.v[i] = (int)values[i];
    }
    table_write_kernel<<<1, 64, 0, c10::cuda::getCurrentCUDAStream()>>>(slot_table.data_ptr<int>(), w);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

// one layer's promotions on the current stream: for each (host record, expert, slot): H2D into the staging record,
// repack into the slot, slot_table[expert] = slot (after the repack, in stream order)
void promote_batch(torch::Tensor staging, torch::Tensor idx_w13, torch::Tensor idx_w13s, torch::Tensor idx_w2,
                   torch::Tensor idx_w2s, torch::Tensor pool_w13, torch::Tensor pool_w13s, torch::Tensor pool_w2,
                   torch::Tensor pool_w2s, torch::Tensor slot_table, std::vector<int64_t> host_ptrs,
                   std::vector<int64_t> experts, std::vector<int64_t> slots) {
    TORCH_CHECK(host_ptrs.size() == experts.size() && experts.size() == slots.size());
    TORCH_CHECK(staging.scalar_type() == torch::kUInt8 && staging.numel() == REC_BYTES && staging.is_cuda());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    for (size_t i = 0; i < experts.size(); ++i) {
        TORCH_CHECK(cudaMemcpyAsync(staging.data_ptr<uint8_t>(), (const void*)(uintptr_t)host_ptrs[i], REC_BYTES,
                                    cudaMemcpyHostToDevice, stream) == cudaSuccess, "promotion H2D failed");
        repack_record(staging, idx_w13, idx_w13s, idx_w2, idx_w2s, pool_w13, pool_w13s, pool_w2, pool_w2s, slots[i]);
        table_write(slot_table, {experts[i]}, {slots[i]});
    }
}

// slot_table[experts[i]] = values[i] (arbitrary count, chunked in 64-entry launches on current stream)
void table_write_many(torch::Tensor slot_table, std::vector<int64_t> experts, std::vector<int64_t> values) {
    TORCH_CHECK(slot_table.scalar_type() == torch::kInt32 && slot_table.is_cuda());
    TORCH_CHECK(experts.size() == values.size());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    for (size_t base = 0; base < experts.size(); base += 64) {
        TableWrites w;
        w.n = (int)std::min<size_t>(64, experts.size() - base);
        for (int i = 0; i < w.n; ++i) {
            TORCH_CHECK(experts[base + i] >= 0 && experts[base + i] < slot_table.numel());
            w.e[i] = (int)experts[base + i];
            w.v[i] = (int)values[base + i];
        }
        table_write_kernel<<<1, 64, 0, stream>>>(slot_table.data_ptr<int>(), w);
    }
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

// ---- Fast vectorized D2D copy of prepared slots (prefill scratch pool -> resident pool, zero PCIe H2D!) ------
static_assert((W13_NIB / 2) % 16 == 0 && (W2_NIB / 2) % 16 == 0 && W13S_B % 16 == 0 && W2S_B % 16 == 0,
              "prepared slot tensors are 16-byte aligned for vectorized D2D copy");
constexpr int64_t W13_V4  = (W13_NIB / 2) / 16;
constexpr int64_t W2_V4   = (W2_NIB / 2) / 16;
constexpr int64_t W13S_V4 = W13S_B / 16;
constexpr int64_t W2S_V4  = W2S_B / 16;
constexpr int64_t TOTAL_V4 = W13_V4 + W2_V4 + W13S_V4 + W2S_V4;

struct CopySlotsArgs { int n; int src[64]; int dst[64]; };

__global__ void copy_slots_d2d_kernel(const uint4* src_w13, const uint4* src_w13s, const uint4* src_w2, const uint4* src_w2s,
                                      uint4* dst_w13, uint4* dst_w13s, uint4* dst_w2, uint4* dst_w2s, CopySlotsArgs a) {
    const int r = blockIdx.y;
    if (r >= a.n) return;
    const int64_t s = a.src[r];
    const int64_t d = a.dst[r];
    const int64_t j = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j < W13_V4) {
        dst_w13[d * W13_V4 + j] = src_w13[s * W13_V4 + j];
    } else if (j < W13_V4 + W2_V4) {
        const int64_t k = j - W13_V4;
        dst_w2[d * W2_V4 + k] = src_w2[s * W2_V4 + k];
    } else if (j < W13_V4 + W2_V4 + W13S_V4) {
        const int64_t k = j - W13_V4 - W2_V4;
        dst_w13s[d * W13S_V4 + k] = src_w13s[s * W13S_V4 + k];
    } else if (j < TOTAL_V4) {
        const int64_t k = j - W13_V4 - W2_V4 - W13S_V4;
        dst_w2s[d * W2S_V4 + k] = src_w2s[s * W2S_V4 + k];
    }
}

void copy_slots_d2d(torch::Tensor src_w13, torch::Tensor src_w13s, torch::Tensor src_w2, torch::Tensor src_w2s,
                    torch::Tensor dst_w13, torch::Tensor dst_w13s, torch::Tensor dst_w2, torch::Tensor dst_w2s,
                    std::vector<int64_t> src_slots, std::vector<int64_t> dst_slots) {
    TORCH_CHECK(src_slots.size() == dst_slots.size());
    if (src_slots.empty()) return;
    TORCH_CHECK(src_w13.is_cuda() && dst_w13.is_cuda());
    TORCH_CHECK(src_w13.size(1) * (int64_t)src_w13.element_size() == W13_NIB / 2 &&
                dst_w13.size(1) * (int64_t)dst_w13.element_size() == W13_NIB / 2);
    TORCH_CHECK(src_w2.size(1) * (int64_t)src_w2.element_size() == W2_NIB / 2 &&
                dst_w2.size(1) * (int64_t)dst_w2.element_size() == W2_NIB / 2);
    TORCH_CHECK(src_w13s.size(1) * (int64_t)src_w13s.element_size() == W13S_B &&
                dst_w13s.size(1) * (int64_t)dst_w13s.element_size() == W13S_B);
    TORCH_CHECK(src_w2s.size(1) * (int64_t)src_w2s.element_size() == W2S_B &&
                dst_w2s.size(1) * (int64_t)dst_w2s.element_size() == W2S_B);
    TORCH_CHECK(((uintptr_t)src_w13.data_ptr() & 15) == 0 && ((uintptr_t)dst_w13.data_ptr() & 15) == 0 &&
                ((uintptr_t)src_w2.data_ptr() & 15) == 0 && ((uintptr_t)dst_w2.data_ptr() & 15) == 0 &&
                ((uintptr_t)src_w13s.data_ptr() & 15) == 0 && ((uintptr_t)dst_w13s.data_ptr() & 15) == 0 &&
                ((uintptr_t)src_w2s.data_ptr() & 15) == 0 && ((uintptr_t)dst_w2s.data_ptr() & 15) == 0);
    const int threads = 256;
    const int blocks = (int)((TOTAL_V4 + threads - 1) / threads);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    for (size_t base = 0; base < src_slots.size(); base += 64) {
        CopySlotsArgs a;
        a.n = (int)std::min<size_t>(64, src_slots.size() - base);
        for (int i = 0; i < a.n; ++i) {
            TORCH_CHECK(src_slots[base + i] >= 0 && src_slots[base + i] < src_w13.size(0));
            TORCH_CHECK(dst_slots[base + i] >= 0 && dst_slots[base + i] < dst_w13.size(0));
            a.src[i] = (int)src_slots[base + i];
            a.dst[i] = (int)dst_slots[base + i];
        }
        dim3 grid((unsigned)blocks, (unsigned)a.n);
        copy_slots_d2d_kernel<<<grid, threads, 0, stream>>>(
            reinterpret_cast<const uint4*>(src_w13.data_ptr()), reinterpret_cast<const uint4*>(src_w13s.data_ptr()),
            reinterpret_cast<const uint4*>(src_w2.data_ptr()), reinterpret_cast<const uint4*>(src_w2s.data_ptr()),
            reinterpret_cast<uint4*>(dst_w13.data_ptr()), reinterpret_cast<uint4*>(dst_w13s.data_ptr()),
            reinterpret_cast<uint4*>(dst_w2.data_ptr()), reinterpret_cast<uint4*>(dst_w2s.data_ptr()), a);
    }
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

// ---- Fast multi-layer batched promoter (shared staging + batched repack_multi + batched map_all) -------------
namespace {
constexpr int FAST_MAX_LAYERS  = 128;
constexpr int FAST_UNMAP_CAP   = 256;
constexpr int FAST_STAGE_BATCH = 32;

struct UnmapAllArgs {
    int n;
    int* tables[FAST_UNMAP_CAP];
    int victims[FAST_UNMAP_CAP];
};

__global__ void unmap_all_kernel(UnmapAllArgs a) {
    const int i = threadIdx.x;
    if (i < a.n) a.tables[i][a.victims[i]] = -1;
}

struct RepackMultiArgs {
    int n;
    uint8_t* w13[FAST_STAGE_BATCH];
    uint8_t* w13s[FAST_STAGE_BATCH];
    uint8_t* w2[FAST_STAGE_BATCH];
    uint8_t* w2s[FAST_STAGE_BATCH];
};

__global__ void repack_multi_kernel(const uint8_t* staging, const int32_t* idx_w13, const int32_t* idx_w13s,
                                    const int32_t* idx_w2, const int32_t* idx_w2s, RepackMultiArgs a) {
    const int r = blockIdx.y;
    if (r >= a.n) return;
    const uint8_t* rec = staging + (int64_t)r * REC_BYTES;
    const int64_t j = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j < W13_NIB / 2) {
        a.w13[r][j] = rec_nibble_w13(rec, idx_w13[2 * j]) | (rec_nibble_w13(rec, idx_w13[2 * j + 1]) << 4);
    } else if (j < W13_NIB / 2 + W2_NIB / 2) {
        const int64_t k = j - W13_NIB / 2;
        a.w2[r][k] = rec_nibble_w2(rec, idx_w2[2 * k]) | (rec_nibble_w2(rec, idx_w2[2 * k + 1]) << 4);
    } else if (j < W13_NIB / 2 + W2_NIB / 2 + W13S_B) {
        const int64_t k = j - W13_NIB / 2 - W2_NIB / 2;
        a.w13s[r][k] = rec_scale_w13(rec, idx_w13s[k]);
    } else if (j < W13_NIB / 2 + W2_NIB / 2 + W13S_B + W2S_B) {
        const int64_t k = j - W13_NIB / 2 - W2_NIB / 2 - W13S_B;
        a.w2s[r][k] = rec[REC_W2S + idx_w2s[k]];
    }
}

struct MapAllArgs {
    int n;
    int* tables[FAST_STAGE_BATCH];
    int experts[FAST_STAGE_BATCH];
    int slots[FAST_STAGE_BATCH];
};

__global__ void map_all_kernel(MapAllArgs a) {
    const int i = threadIdx.x;
    if (i < a.n) a.tables[i][a.experts[i]] = a.slots[i];
}

// Coalesced 128-bit GPU H2D staging kernel over UVA-mapped pinned host memory:
// replaces N per-record cudaMemcpyAsync driver calls (~1.8-4.4 ms host hook across 8 ranks)
// with a single lightweight kernel launch using a bounded CTA count (leaves >85% of SMs free for decode).
static_assert(REC_BYTES % 16 == 0, "record size must be 16-byte aligned for uint4 H2D copy");
constexpr int64_t REC_V4 = REC_BYTES / 16;

struct StageH2DArgs {
    int n;
    const uint4* src[FAST_STAGE_BATCH];
};

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__global__ void stage_h2d_multi_kernel(uint4* __restrict__ dst_base, StageH2DArgs a) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const int64_t stride4 = (int64_t)stride * 4;
    for (int r = 0; r < a.n; ++r) {
        const uint4* __restrict__ src = a.src[r];
        uint4* __restrict__ dst = dst_base + (int64_t)r * REC_V4;
        int64_t i = tid;
        for (; i + (int64_t)stride * 3 < REC_V4; i += stride4) {
            uint4 v0 = ld_cs_u4(src + i);
            uint4 v1 = ld_cs_u4(src + i + stride);
            uint4 v2 = ld_cs_u4(src + i + stride * 2);
            uint4 v3 = ld_cs_u4(src + i + stride * 3);
            dst[i]              = v0;
            dst[i + stride]     = v1;
            dst[i + stride * 2] = v2;
            dst[i + stride * 3] = v3;
        }
        for (; i < REC_V4; i += stride) {
            dst[i] = ld_cs_u4(src + i);
        }
    }
}

struct FastPromoter {
    int n_layers = 0;
    uint8_t* shared_staging = nullptr;
    int stage_slots = 0;
    uint8_t* w13[FAST_MAX_LAYERS] = {};
    uint8_t* w13s[FAST_MAX_LAYERS] = {};
    uint8_t* w2[FAST_MAX_LAYERS] = {};
    uint8_t* w2s[FAST_MAX_LAYERS] = {};
    int* slot_tables[FAST_MAX_LAYERS] = {};
    const int32_t* idx_w13 = nullptr;
    const int32_t* idx_w13s = nullptr;
    const int32_t* idx_w2 = nullptr;
    const int32_t* idx_w2s = nullptr;
    cudaEvent_t ev_done = nullptr;
    cudaEvent_t ev_unmap = nullptr;
    cudaEvent_t ev_map[2] = {nullptr, nullptr};
    int cur_map = 0;
    bool has_unmap = false;
    bool has_map_last = false;
    bool has_map_prev = false;
    bool sync_maps = false;
    bool use_gpu_copy = false;
    int copy_ctas = 24;
};
}  // namespace

int64_t fast_promoter_create(torch::Tensor idx_w13, torch::Tensor idx_w13s, torch::Tensor idx_w2, torch::Tensor idx_w2s,
                             torch::Tensor shared_staging, std::vector<torch::Tensor> w13s_p,
                             std::vector<torch::Tensor> w13ss_p, std::vector<torch::Tensor> w2s_p,
                             std::vector<torch::Tensor> w2ss_p, std::vector<torch::Tensor> slot_tables,
                             bool sync_maps, bool use_gpu_copy = false, int64_t copy_ctas = 24) {
    const int L = (int)w13s_p.size();
    TORCH_CHECK(L > 0 && L <= FAST_MAX_LAYERS);
    TORCH_CHECK(shared_staging.scalar_type() == torch::kUInt8 && shared_staging.is_cuda() &&
                shared_staging.dim() == 2 && shared_staging.size(1) == REC_BYTES && shared_staging.size(0) >= 1);
    TORCH_CHECK(((uintptr_t)shared_staging.data_ptr() & 15) == 0, "shared_staging must be 16-byte aligned");
    auto* F = new FastPromoter();
    F->n_layers = L;
    F->sync_maps = sync_maps;
    F->use_gpu_copy = use_gpu_copy;
    F->copy_ctas = (int)std::max<int64_t>(4, std::min<int64_t>(copy_ctas, 128));
    F->shared_staging = shared_staging.data_ptr<uint8_t>();
    F->stage_slots = (int)shared_staging.size(0);
    F->idx_w13  = idx_w13.data_ptr<int32_t>();
    F->idx_w13s = idx_w13s.data_ptr<int32_t>();
    F->idx_w2   = idx_w2.data_ptr<int32_t>();
    F->idx_w2s  = idx_w2s.data_ptr<int32_t>();
    for (int i = 0; i < L; ++i) {
        F->w13[i]         = reinterpret_cast<uint8_t*>(w13s_p[i].data_ptr());
        F->w13s[i]        = reinterpret_cast<uint8_t*>(w13ss_p[i].data_ptr());
        F->w2[i]          = reinterpret_cast<uint8_t*>(w2s_p[i].data_ptr());
        F->w2s[i]         = reinterpret_cast<uint8_t*>(w2ss_p[i].data_ptr());
        F->slot_tables[i] = slot_tables[i].data_ptr<int>();
    }
    TORCH_CHECK(cudaEventCreateWithFlags(&F->ev_done, cudaEventDisableTiming) == cudaSuccess);
    TORCH_CHECK(cudaEventCreateWithFlags(&F->ev_unmap, cudaEventDisableTiming) == cudaSuccess);
    TORCH_CHECK(cudaEventCreateWithFlags(&F->ev_map[0], cudaEventDisableTiming) == cudaSuccess);
    TORCH_CHECK(cudaEventCreateWithFlags(&F->ev_map[1], cudaEventDisableTiming) == cudaSuccess);
    return (int64_t)(uintptr_t)F;
}

void fast_promoter_destroy(int64_t handle) {
    auto* F = (FastPromoter*)(uintptr_t)handle;
    if (!F) return;
    cudaEventDestroy(F->ev_done);
    cudaEventDestroy(F->ev_unmap);
    cudaEventDestroy(F->ev_map[0]);
    cudaEventDestroy(F->ev_map[1]);
    delete F;
}

void fast_promoter_before_launch(int64_t handle) {
    auto* F = (FastPromoter*)(uintptr_t)handle;
    if (!F) return;
    cudaStream_t ms = c10::cuda::getCurrentCUDAStream();
    if (F->has_map_prev) {
        TORCH_CHECK(cudaStreamWaitEvent(ms, F->ev_map[1 - F->cur_map], 0) == cudaSuccess);
    }
    if (F->has_unmap) {
        TORCH_CHECK(cudaStreamWaitEvent(ms, F->ev_unmap, 0) == cudaSuccess);
        F->has_unmap = false;
    }
    if (F->sync_maps && F->has_map_last) {
        TORCH_CHECK(cudaStreamWaitEvent(ms, F->ev_map[F->cur_map], 0) == cudaSuccess);
    }
    F->has_map_prev = F->has_map_last;
    F->has_map_last = false;
    F->cur_map ^= 1;
}

void fast_promoter_after_launch(int64_t handle, int64_t copy_stream_raw, int64_t n_promos,
                                int64_t layers_ptr, int64_t victims_ptr, int64_t experts_ptr,
                                int64_t slots_ptr, int64_t host_ptrs_ptr) {
    auto* F = (FastPromoter*)(uintptr_t)handle;
    if (!F || n_promos <= 0) return;
    const int32_t* layers  = (const int32_t*)(uintptr_t)layers_ptr;
    const int32_t* victims = (const int32_t*)(uintptr_t)victims_ptr;
    const int32_t* experts = (const int32_t*)(uintptr_t)experts_ptr;
    const int32_t* slots   = (const int32_t*)(uintptr_t)slots_ptr;
    const int64_t* ptrs    = (const int64_t*)(uintptr_t)host_ptrs_ptr;

    cudaStream_t ms = c10::cuda::getCurrentCUDAStream();
    cudaStream_t cs = (cudaStream_t)(uintptr_t)copy_stream_raw;
    TORCH_CHECK(cudaEventRecord(F->ev_done, ms) == cudaSuccess);
    TORCH_CHECK(cudaStreamWaitEvent(cs, F->ev_done, 0) == cudaSuccess);

    // Phase 1: unmap ALL victims across ALL layers in batches of 256 (1 launch for <= 256 victims!)
    UnmapAllArgs u;
    u.n = 0;
    for (int64_t i = 0; i < n_promos; ++i) {
        if (victims[i] >= 0) {
            u.tables[u.n] = F->slot_tables[layers[i]];
            u.victims[u.n] = victims[i];
            if (++u.n == FAST_UNMAP_CAP) {
                unmap_all_kernel<<<1, FAST_UNMAP_CAP, 0, cs>>>(u);
                u.n = 0;
            }
        }
    }
    if (u.n > 0) unmap_all_kernel<<<1, FAST_UNMAP_CAP, 0, cs>>>(u);
    TORCH_CHECK(cudaEventRecord(F->ev_unmap, cs) == cudaSuccess);
    F->has_unmap = true;

    // Phase 2: chunked H2D (single GPU kernel over mapped host memory, or cudaMemcpyAsync fallback)
    // -> batched repack_multi -> batched map_all
    const int64_t total = W13_NIB / 2 + W2_NIB / 2 + W13S_B + W2S_B;
    const int threads = 256;
    const int blocks = (int)((total + threads - 1) / threads);
    const int chunk_cap = F->stage_slots < FAST_STAGE_BATCH ? F->stage_slots : FAST_STAGE_BATCH;
    for (int64_t base = 0; base < n_promos; base += chunk_cap) {
        const int bn = (int)((n_promos - base) < chunk_cap ? (n_promos - base) : chunk_cap);
        RepackMultiArgs ra;
        MapAllArgs ma;
        StageH2DArgs sa;
        ra.n = bn;
        ma.n = bn;
        sa.n = bn;
        bool chunk_gpu_copy = F->use_gpu_copy;
        for (int r = 0; r < bn; ++r) {
            const int64_t i = base + r;
            const int l = layers[i];
            const int64_t s = slots[i];
            const uintptr_t hp = (uintptr_t)ptrs[i];
            if (chunk_gpu_copy && (hp & 15) != 0) chunk_gpu_copy = false;
            sa.src[r]     = reinterpret_cast<const uint4*>(hp);
            ra.w13[r]     = F->w13[l]  + s * (W13_NIB / 2);
            ra.w13s[r]    = F->w13s[l] + s * W13S_B;
            ra.w2[r]      = F->w2[l]   + s * (W2_NIB / 2);
            ra.w2s[r]     = F->w2s[l]  + s * W2S_B;
            ma.tables[r]  = F->slot_tables[l];
            ma.experts[r] = experts[i];
            ma.slots[r]   = (int)s;
        }
        if (chunk_gpu_copy) {
            stage_h2d_multi_kernel<<<F->copy_ctas, 256, 0, cs>>>(
                reinterpret_cast<uint4*>(F->shared_staging), sa);
        } else {
            for (int r = 0; r < bn; ++r) {
                const int64_t i = base + r;
                TORCH_CHECK(cudaMemcpyAsync(F->shared_staging + (int64_t)r * REC_BYTES,
                                            (const void*)(uintptr_t)ptrs[i], REC_BYTES,
                                            cudaMemcpyHostToDevice, cs) == cudaSuccess, "fast promotion H2D failed");
            }
        }
        dim3 grid((unsigned)blocks, (unsigned)bn);
        repack_multi_kernel<<<grid, threads, 0, cs>>>(
            F->shared_staging, F->idx_w13, F->idx_w13s, F->idx_w2, F->idx_w2s, ra);
        map_all_kernel<<<1, FAST_STAGE_BATCH, 0, cs>>>(ma);
    }
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
    TORCH_CHECK(cudaEventRecord(F->ev_map[F->cur_map], cs) == cudaSuccess);
    F->has_map_last = true;
}

// pinned (page-locked, portable, device-mapped) host memory for the expert store: H2D promotions DMA or GPU-kernel
// copy directly from it; not zeroed.
int64_t alloc_pinned(int64_t nbytes) {
    void* p = nullptr;
    const char* thp = getenv("MOET_CPU_TIER_STORE_THP");
    if (thp && thp[0] == '1') {
        const size_t huge = 2u << 20;
        const size_t len = ((size_t)nbytes + huge - 1) / huge * huge + huge;  // room to align the start
        void* raw = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (raw != MAP_FAILED) {
            uintptr_t a = ((uintptr_t)raw + huge - 1) / huge * huge;
            p = (void*)a;
            madvise(p, (size_t)nbytes, MADV_HUGEPAGE);
            // touch one byte per huge page so that the faults happen under the THP advice (and in this thread's
            // NUMA policy) before the driver pins the range
            for (size_t off = 0; off < (size_t)nbytes; off += huge) ((volatile char*)p)[off] = 0;
            if (cudaHostRegister(p, (size_t)nbytes, cudaHostRegisterPortable | cudaHostRegisterMapped) == cudaSuccess ||
                cudaHostRegister(p, (size_t)nbytes, cudaHostRegisterPortable) == cudaSuccess) return (int64_t)a;
            munmap(raw, len);
            p = nullptr;
            fprintf(stderr, "[cpu_tier_cuda] cudaHostRegister of the THP store failed; falling back to cudaHostAlloc\n");
        }
    }
    if (cudaHostAlloc(&p, (size_t)nbytes, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
        cudaGetLastError();
        TORCH_CHECK(cudaHostAlloc(&p, (size_t)nbytes, cudaHostAllocPortable) == cudaSuccess, "cudaHostAlloc (pinned) failed");
    }
    return (int64_t)(uintptr_t)p;
}

// Page-lock and GPU-map host memory somebody else allocated (the expert store's arena: anonymous huge pages on the
// rank's NUMA node), so both Copy Engine DMA and GPU zero-copy kernels can read it; returns 0, or the CUDA error.
int64_t host_register(int64_t ptr, int64_t nbytes) {
    cudaError_t err = cudaHostRegister((void*)(uintptr_t)ptr, (size_t)nbytes,
                                       cudaHostRegisterPortable | cudaHostRegisterMapped);
    if (err != cudaSuccess) {
        cudaGetLastError();
        err = cudaHostRegister((void*)(uintptr_t)ptr, (size_t)nbytes, cudaHostRegisterPortable);
    }
    return (int64_t)err;
}

int64_t try_device_ptr(int64_t host_ptr) {
    void* d = nullptr;
    if (cudaHostGetDevicePointer(&d, (void*)(uintptr_t)host_ptr, 0) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return (int64_t)(uintptr_t)d;
}

int64_t host_unregister(int64_t ptr) { return (int64_t)cudaHostUnregister((void*)(uintptr_t)ptr); }

// a CPU uint8 tensor view of host memory (the store's records as copy sources)
torch::Tensor host_view(int64_t ptr, int64_t nbytes) {
    return torch::from_blob((void*)(uintptr_t)ptr, {nbytes}, torch::TensorOptions().dtype(torch::kUInt8));
}

int64_t alloc_mapped(int64_t nbytes) {
    void* p = nullptr;
    TORCH_CHECK(cudaHostAlloc(&p, (size_t)nbytes, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess, "cudaHostAlloc failed");
    memset(p, 0, (size_t)nbytes);
    return (int64_t)(uintptr_t)p;
}

void free_mapped(int64_t p) { cudaFreeHost((void*)(uintptr_t)p); }

int64_t device_ptr(int64_t host_ptr) {
    void* d = nullptr;
    TORCH_CHECK(cudaHostGetDevicePointer(&d, (void*)(uintptr_t)host_ptr, 0) == cudaSuccess, "cudaHostGetDevicePointer failed");
    return (int64_t)(uintptr_t)d;
}

void step_begin(torch::Tensor step_dev) {
    step_begin_kernel<<<1, 32, 0, c10::cuda::getCurrentCUDAStream()>>>(step_dev.data_ptr<int>());
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

void publish(int64_t req_dev_ptr, torch::Tensor seq_dev, torch::Tensor topk_ids, torch::Tensor topk_weights,
             torch::Tensor slot_table, torch::Tensor remapped, torch::Tensor a_values, torch::Tensor a_scales,
             int64_t n_tokens) {
    TORCH_CHECK(topk_ids.scalar_type() == torch::kInt32 && topk_weights.scalar_type() == torch::kFloat32);
    TORCH_CHECK(slot_table.scalar_type() == torch::kInt32 && remapped.scalar_type() == torch::kInt32);
    TORCH_CHECK(topk_ids.is_contiguous() && topk_weights.is_contiguous() && remapped.is_contiguous());
    TORCH_CHECK(a_values.scalar_type() == torch::kUInt8 && a_scales.scalar_type() == torch::kUInt8);
    TORCH_CHECK(n_tokens >= 0 && n_tokens <= CPU_TIER_MAX_TOKENS, "at most CPU_TIER_MAX_TOKENS tokens per step on the CPU tier");
    const int n_pairs = (int)topk_ids.numel();
    TORCH_CHECK(n_pairs <= CPU_TIER_MAX_PAIRS && topk_ids.dim() == 2);
    publish_kernel<<<1, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
        (CpuTierRequest*)(uintptr_t)req_dev_ptr, seq_dev.data_ptr<int>(), topk_ids.data_ptr<int>(),
        topk_weights.data_ptr<float>(), slot_table.data_ptr<int>(), remapped.data_ptr<int>(), n_pairs,
        (int)topk_ids.size(1), a_values.data_ptr<uint8_t>(), a_scales.data_ptr<uint8_t>(), (int)n_tokens);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

void wait_inject(int64_t ack_dev_ptr, int64_t req_dev_ptr, int64_t staging_dev_ptr, torch::Tensor seq_dev,
                 torch::Tensor route_output, int64_t err_dev_ptr, int64_t timeout_ns) {
    TORCH_CHECK(route_output.scalar_type() == torch::kBFloat16 && route_output.dim() == 2 &&
                route_output.size(1) == CPU_TIER_HID && route_output.stride(1) == 1);
    wait_inject_kernel<<<8, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
        (const CpuTierAck*)(uintptr_t)ack_dev_ptr, (const CpuTierRequest*)(uintptr_t)req_dev_ptr,
        (const uint16_t*)(uintptr_t)staging_dev_ptr, seq_dev.data_ptr<int>(),
        reinterpret_cast<uint16_t*>(route_output.data_ptr()), (int)route_output.stride(0),
        (volatile uint32_t*)(uintptr_t)err_dev_ptr, timeout_ns);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}


// ---- [vllm-moet] k31 r9 core (Patch D): Fused prefill resident remap + histogram + async D2H, and zero-H2D scratch remap ----
__global__ void prefill_remap_and_count_kernel(const int32_t* __restrict__ topk_ids,
                                               const int32_t* __restrict__ slot_table,
                                               int32_t* __restrict__ remapped,
                                               int32_t* __restrict__ signed_counts,
                                               int n_pairs, int E) {
    extern __shared__ int32_t s_cnt[];
    const int tid = threadIdx.x;
    for (int e = tid; e < E; e += blockDim.x) s_cnt[e] = 0;
    __syncthreads();
    for (int p = tid; p < n_pairs; p += blockDim.x) {
        const int e = topk_ids[p];
        if (e >= 0 && e < E) {
            remapped[p] = slot_table[e];
            atomicAdd(&s_cnt[e], 1);
        } else {
            remapped[p] = -1;
        }
    }
    __syncthreads();
    for (int e = tid; e < E; e += blockDim.x) {
        const int c = s_cnt[e];
        signed_counts[e] = (c > 0 && slot_table[e] < 0) ? -c : c;
    }
}

void prefill_remap_and_count(torch::Tensor topk_ids, torch::Tensor slot_table, torch::Tensor remapped,
                             torch::Tensor signed_counts, torch::Tensor counts_host) {
    TORCH_CHECK(topk_ids.scalar_type() == torch::kInt32 && topk_ids.is_cuda() && topk_ids.is_contiguous());
    TORCH_CHECK(slot_table.scalar_type() == torch::kInt32 && slot_table.is_cuda() && slot_table.is_contiguous());
    TORCH_CHECK(remapped.scalar_type() == torch::kInt32 && remapped.is_cuda() && remapped.is_contiguous());
    TORCH_CHECK(signed_counts.scalar_type() == torch::kInt32 && signed_counts.is_cuda() && signed_counts.is_contiguous());
    TORCH_CHECK(counts_host.scalar_type() == torch::kInt32 && counts_host.is_cpu() && counts_host.is_contiguous());
    const int E = (int)slot_table.numel();
    TORCH_CHECK(E > 0 && E <= 8192 && signed_counts.numel() >= E && counts_host.numel() >= E);
    const int n_pairs = (int)topk_ids.numel();
    TORCH_CHECK(remapped.numel() >= n_pairs);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const int threads = 512;
    const size_t smem = (size_t)E * sizeof(int32_t);
    prefill_remap_and_count_kernel<<<1, threads, smem, stream>>>(
        topk_ids.data_ptr<int32_t>(), slot_table.data_ptr<int32_t>(),
        remapped.data_ptr<int32_t>(), signed_counts.data_ptr<int32_t>(), n_pairs, E);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
    TORCH_CHECK(cudaMemcpyAsync(counts_host.data_ptr<int32_t>(), signed_counts.data_ptr<int32_t>(),
                                (size_t)E * sizeof(int32_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess,
                "prefill_remap_and_count D2H failed");
}

struct ScratchRoundArgs {
    int n;
    int experts[256];
};

__global__ void scratch_remap_kernel(const int32_t* __restrict__ topk_ids, int32_t* __restrict__ rids_out,
                                     int n_pairs, int E, ScratchRoundArgs args) {
    extern __shared__ int32_t s_tbl[];
    const int tid = threadIdx.x;
    for (int e = tid; e < E; e += blockDim.x) s_tbl[e] = -1;
    __syncthreads();
    if (tid < args.n) {
        const int e = args.experts[tid];
        if (e >= 0 && e < E) s_tbl[e] = tid;
    }
    __syncthreads();
    const int stride = gridDim.x * blockDim.x;
    for (int p = blockIdx.x * blockDim.x + tid; p < n_pairs; p += stride) {
        const int e = topk_ids[p];
        rids_out[p] = (e >= 0 && e < E) ? s_tbl[e] : -1;
    }
}

void scratch_remap(torch::Tensor topk_ids, torch::Tensor rids_out, int64_t E, std::vector<int64_t> round_experts) {
    TORCH_CHECK(topk_ids.scalar_type() == torch::kInt32 && topk_ids.is_cuda() && topk_ids.is_contiguous());
    TORCH_CHECK(rids_out.scalar_type() == torch::kInt32 && rids_out.is_cuda() && rids_out.is_contiguous());
    TORCH_CHECK(E > 0 && E <= 8192 && round_experts.size() <= 256);
    const int n_pairs = (int)topk_ids.numel();
    TORCH_CHECK(rids_out.numel() >= n_pairs);
    if (n_pairs == 0) return;
    ScratchRoundArgs args;
    args.n = (int)round_experts.size();
    for (int i = 0; i < args.n; ++i) args.experts[i] = (int)round_experts[i];
    const int threads = 256;
    const int blocks = std::min(64, std::max(1, (n_pairs + threads - 1) / threads));
    const size_t smem = (size_t)E * sizeof(int32_t);
    scratch_remap_kernel<<<blocks, threads, smem, c10::cuda::getCurrentCUDAStream()>>>(
        topk_ids.data_ptr<int32_t>(), rids_out.data_ptr<int32_t>(), n_pairs, (int)E, args);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

int64_t request_bytes() { return (int64_t)sizeof(CpuTierRequest); }
int64_t ack_bytes() { return (int64_t)sizeof(CpuTierAck); }
int64_t staging_bytes() { return (int64_t)CPU_TIER_MAX_PAIRS * CPU_TIER_HID * 2; }

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("alloc_mapped", &alloc_mapped);
    m.def("alloc_pinned", &alloc_pinned);
    m.def("host_register", &host_register);
    m.def("host_unregister", &host_unregister);
    m.def("host_view", &host_view);
    m.def("free_mapped", &free_mapped);
    m.def("device_ptr", &device_ptr);
    m.def("try_device_ptr", &try_device_ptr);
    m.def("step_begin", &step_begin);
    m.def("publish", &publish);
    m.def("wait_inject", &wait_inject);
    m.def("repack_record", &repack_record);
    m.def("table_write", &table_write);
    m.def("table_write_many", &table_write_many);
    m.def("copy_slots_d2d", &copy_slots_d2d);
    m.def("promote_batch", &promote_batch);
    m.def("repack_batch", &repack_batch);
    m.def("stage_records", &stage_records);
    m.def("fast_promoter_create", &fast_promoter_create,
          py::arg("idx_w13"), py::arg("idx_w13s"), py::arg("idx_w2"), py::arg("idx_w2s"),
          py::arg("shared_staging"), py::arg("w13s_p"), py::arg("w13ss_p"), py::arg("w2s_p"), py::arg("w2ss_p"),
          py::arg("slot_tables"), py::arg("sync_maps"),
          py::arg("use_gpu_copy") = false, py::arg("copy_ctas") = 24);
    m.def("fast_promoter_destroy", &fast_promoter_destroy);
    m.def("fast_promoter_before_launch", &fast_promoter_before_launch);
    m.def("fast_promoter_after_launch", &fast_promoter_after_launch);
    m.def("request_bytes", &request_bytes);
    m.def("ack_bytes", &ack_bytes);
    m.def("staging_bytes", &staging_bytes);
    m.def("prefill_remap_and_count", &prefill_remap_and_count);
    m.def("scratch_remap", &scratch_remap);
}
