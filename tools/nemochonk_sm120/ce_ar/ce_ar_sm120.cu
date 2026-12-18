// SPDX-License-Identifier: Apache-2.0
// SM120 Zero-SM Copy-Engine Asymmetric-Aware TP4 All-Reduce (`ce_ar_sm120`) for large prefill messages.
//
// Exploits 128 GiB ReBAR BAR1 + hardware Copy Engines (cudaMemcpyPeerAsync) with topology-aware
// slice ownership:
//   - Asymmetric PCIe (1x x8 GPU + 3x x16 GPUs, e.g., Socket-1 GPUs 4,5,6,7):
//       The three x16 ranks own 1/3 of the message each; the x8 rank owns 0 slices!
//       Traffic across the x8 bottleneck drops from 1.50*S (uniform ring) -> 1.00*S (+50% theoretical BW!),
//       while x16 ranks stay well below their 2x higher 54 GB/s wire speed.
//   - Symmetric PCIe (4x x16 GPUs):
//       All four ranks own 1/4 of the message each (chunked K-stage Copy-Engine RS + AG).
//   - Reduction runs on a tiny high-priority CUDA kernel in EXACT fixed rank order (((r0+r1)+r2)+r3),
//     100% deterministic, zero FP atomics, and ZERO SM usage during all PCIe transfers!
//   - Cross-rank synchronization uses system-scope relaxed spin + fence.acquire.sys (RD7 #025: 0 CCTL.IVALL).

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

#include <vector>

namespace nemochonk_ce_ar {

constexpr int kMaxRanks = 4;
constexpr int kFlagStride = 32;  // 128 B cacheline per flag

__device__ __forceinline__ void st_release_sys_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t ld_relaxed_sys_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void fence_acquire_sys() {
  asm volatile("fence.acquire.sys;" ::: "memory");
}

// Signal a remote peer's flag (1 thread, zero SM contention!) after a cudaMemcpyPeerAsync completes on the same stream.
__global__ void signal_peer_kernel(uint32_t* peer_flag, uint32_t seq) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    __threadfence_system();
    st_release_sys_u32(peer_flag, seq);
  }
}

// Wait for 1..3 local flags to reach >= seq (1 thread, relaxed sys poll + fence.acquire.sys, 0 CCTL.IVALL).
__global__ void wait_flags_kernel(const uint32_t* __restrict__ flags_base, int f0, int f1, int f2, uint32_t seq) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    if (f0 >= 0) while (ld_relaxed_sys_u32(flags_base + f0 * kFlagStride) < seq) {}
    if (f1 >= 0) while (ld_relaxed_sys_u32(flags_base + f1 * kFlagStride) < seq) {}
    if (f2 >= 0) while (ld_relaxed_sys_u32(flags_base + f2 * kFlagStride) < seq) {}
    fence_acquire_sys();
  }
}

// Deterministic 4-way BF16 reduction in fixed order (((r0 + r1) + r2) + r3) with 128-bit vectorized loads/stores.
// `s0..s3` point to the 4 ranks' slice data (length `n_u4` uint4s = n_elems / 8), written to `dst`.
// Uses only 16..32 CTAs so compute stream keeps 85-90% of SMs free during overlapped prefill!
__global__ void __launch_bounds__(256)
    reduce4_bf16_kernel(const uint4* __restrict__ s0, const uint4* __restrict__ s1, const uint4* __restrict__ s2,
                        const uint4* __restrict__ s3, uint4* __restrict__ dst, int64_t n_u4) {
  const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  for (int64_t i = tid; i < n_u4; i += stride) {
    const uint4 v0 = __ldcg(s0 + i);
    const uint4 v1 = __ldcg(s1 + i);
    const uint4 v2 = __ldcg(s2 + i);
    const uint4 v3 = __ldcg(s3 + i);
    const __nv_bfloat162* a0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* a1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&v2);
    const __nv_bfloat162* a3 = reinterpret_cast<const __nv_bfloat162*>(&v3);
    uint4 out;
    __nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      o[k] = __hadd2(__hadd2(__hadd2(a0[k], a1[k]), a2[k]), a3[k]);
    }
    dst[i] = out;
  }
}

// Wait for 1 peer flag and compute bf16 `dst = s0 + s1` (used on hub for r0 + r1).
__global__ void __launch_bounds__(256)
    wait_and_add2_bf16_kernel(const uint32_t* __restrict__ flags_base, int f0, uint32_t seq,
                              const uint4* __restrict__ s0, const uint4* __restrict__ s1, uint4* __restrict__ dst,
                              int64_t n_u4) {
  if (threadIdx.x == 0) {
    if (f0 >= 0) while (ld_relaxed_sys_u32(flags_base + f0 * kFlagStride) < seq) {}
    fence_acquire_sys();
  }
  __syncthreads();
  const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  for (int64_t i = tid; i < n_u4; i += stride) {
    const uint4 v0 = __ldcg(s0 + i);
    const uint4 v1 = __ldcg(s1 + i);
    const __nv_bfloat162* a0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* a1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
    uint4 out;
    __nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
    for (int k = 0; k < 4; ++k) o[k] = __hadd2(a0[k], a1[k]);
    dst[i] = out;
  }
}

// Wait for 2 peer flags and compute bf16 `dst = ((s0 + s1) + s2)` (exact (((r0+r1)+r2)+r3) order!).
__global__ void __launch_bounds__(256)
    wait_and_reduce3_bf16_kernel(const uint32_t* __restrict__ flags_base, int f0, int f1, uint32_t seq,
                                 const uint4* __restrict__ s0, const uint4* __restrict__ s1,
                                 const uint4* __restrict__ s2, uint4* __restrict__ dst, int64_t n_u4) {
  if (threadIdx.x == 0) {
    if (f0 >= 0) while (ld_relaxed_sys_u32(flags_base + f0 * kFlagStride) < seq) {}
    if (f1 >= 0) while (ld_relaxed_sys_u32(flags_base + f1 * kFlagStride) < seq) {}
    fence_acquire_sys();
  }
  __syncthreads();
  const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  for (int64_t i = tid; i < n_u4; i += stride) {
    const uint4 v0 = __ldcg(s0 + i);
    const uint4 v1 = __ldcg(s1 + i);
    const uint4 v2 = __ldcg(s2 + i);
    const __nv_bfloat162* a0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* a1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&v2);
    uint4 out;
    __nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
    for (int k = 0; k < 4; ++k) o[k] = __hadd2(__hadd2(a0[k], a1[k]), a2[k]);
    dst[i] = out;
  }
}

// Wait for 3 remote peers' reduced inputs and immediately reduce into `dst` (fuses wait + reduce into 1 launch!).
__global__ void __launch_bounds__(256)
    wait_and_reduce4_bf16_kernel(const uint32_t* __restrict__ flags_base, int f0, int f1, int f2, uint32_t seq,
                                 const uint4* __restrict__ s0, const uint4* __restrict__ s1,
                                 const uint4* __restrict__ s2, const uint4* __restrict__ s3, uint4* __restrict__ dst,
                                 int64_t n_u4) {
  if (threadIdx.x == 0) {
    if (f0 >= 0) while (ld_relaxed_sys_u32(flags_base + f0 * kFlagStride) < seq) {}
    if (f1 >= 0) while (ld_relaxed_sys_u32(flags_base + f1 * kFlagStride) < seq) {}
    if (f2 >= 0) while (ld_relaxed_sys_u32(flags_base + f2 * kFlagStride) < seq) {}
    fence_acquire_sys();
  }
  __syncthreads();
  const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  for (int64_t i = tid; i < n_u4; i += stride) {
    const uint4 v0 = __ldcg(s0 + i);
    const uint4 v1 = __ldcg(s1 + i);
    const uint4 v2 = __ldcg(s2 + i);
    const uint4 v3 = __ldcg(s3 + i);
    const __nv_bfloat162* a0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* a1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&v2);
    const __nv_bfloat162* a3 = reinterpret_cast<const __nv_bfloat162*>(&v3);
    uint4 out;
    __nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      o[k] = __hadd2(__hadd2(__hadd2(a0[k], a1[k]), a2[k]), a3[k]);
    }
    dst[i] = out;
  }
}

}  // namespace nemochonk_ce_ar

// IPC memory helpers (raw cudaMalloc so cudaIpcGetMemHandle is 100% isolated from PyTorch caching allocator!)
int64_t alloc_raw(int64_t nbytes) {
  void* ptr = nullptr;
  TORCH_CHECK(cudaMalloc(&ptr, (size_t)nbytes) == cudaSuccess, "cudaMalloc failed for ", nbytes);
  TORCH_CHECK(cudaMemset(ptr, 0, (size_t)nbytes) == cudaSuccess);
  return reinterpret_cast<int64_t>(ptr);
}

void free_raw(int64_t ptr) {
  if (ptr) cudaFree(reinterpret_cast<void*>(ptr));
}

torch::Tensor get_ipc_handle(int64_t ptr) {
  cudaIpcMemHandle_t h;
  TORCH_CHECK(cudaIpcGetMemHandle(&h, reinterpret_cast<void*>(ptr)) == cudaSuccess, "cudaIpcGetMemHandle failed");
  auto t = torch::empty({(int64_t)sizeof(h)}, torch::kUInt8);
  memcpy(t.data_ptr(), &h, sizeof(h));
  return t;
}

int64_t open_ipc_handle(torch::Tensor h_bytes) {
  cudaIpcMemHandle_t h;
  TORCH_CHECK(h_bytes.numel() == (int64_t)sizeof(h));
  memcpy(&h, h_bytes.data_ptr(), sizeof(h));
  void* ptr = nullptr;
  TORCH_CHECK(cudaIpcOpenMemHandle(&ptr, h, cudaIpcMemLazyEnablePeerAccess) == cudaSuccess,
              "cudaIpcOpenMemHandle failed");
  return reinterpret_cast<int64_t>(ptr);
}

void ce_memcpy_async(int64_t dst_ptr, int64_t src_ptr, int64_t nbytes, int64_t stream_u64) {
  if (nbytes <= 0) return;
  cudaStream_t st = stream_u64 ? reinterpret_cast<cudaStream_t>(stream_u64) : c10::cuda::getCurrentCUDAStream().stream();
  TORCH_CHECK(cudaMemcpyAsync(reinterpret_cast<void*>(dst_ptr), reinterpret_cast<const void*>(src_ptr),
                              (size_t)nbytes, cudaMemcpyDeviceToDevice, st) == cudaSuccess);
}

void signal_peer(int64_t peer_flags_base, int64_t flag_idx, int64_t seq, int64_t stream_u64) {
  cudaStream_t st = stream_u64 ? reinterpret_cast<cudaStream_t>(stream_u64) : c10::cuda::getCurrentCUDAStream().stream();
  uint32_t* p = reinterpret_cast<uint32_t*>(peer_flags_base) + flag_idx * nemochonk_ce_ar::kFlagStride;
  nemochonk_ce_ar::signal_peer_kernel<<<1, 1, 0, st>>>(p, (uint32_t)seq);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

void wait_flags(int64_t local_flags_base, int64_t f0, int64_t f1, int64_t f2, int64_t seq, int64_t stream_u64) {
  cudaStream_t st = stream_u64 ? reinterpret_cast<cudaStream_t>(stream_u64) : c10::cuda::getCurrentCUDAStream().stream();
  nemochonk_ce_ar::wait_flags_kernel<<<1, 1, 0, st>>>(
      reinterpret_cast<const uint32_t*>(local_flags_base), (int)f0, (int)f1, (int)f2, (uint32_t)seq);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

void wait_and_add2(int64_t local_flags_base, int64_t f0, int64_t seq, int64_t s0, int64_t s1, int64_t dst,
                   int64_t n_elems, int64_t n_ctas, int64_t stream_u64) {
  TORCH_CHECK((n_elems % 8) == 0);
  cudaStream_t st = stream_u64 ? reinterpret_cast<cudaStream_t>(stream_u64) : c10::cuda::getCurrentCUDAStream().stream();
  nemochonk_ce_ar::wait_and_add2_bf16_kernel<<<(int)n_ctas, 256, 0, st>>>(
      reinterpret_cast<const uint32_t*>(local_flags_base), (int)f0, (uint32_t)seq,
      reinterpret_cast<const uint4*>(s0), reinterpret_cast<const uint4*>(s1), reinterpret_cast<uint4*>(dst),
      n_elems / 8);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

void wait_and_reduce3(int64_t local_flags_base, int64_t f0, int64_t f1, int64_t seq, int64_t s0, int64_t s1,
                      int64_t s2, int64_t dst, int64_t n_elems, int64_t n_ctas, int64_t stream_u64) {
  TORCH_CHECK((n_elems % 8) == 0);
  cudaStream_t st = stream_u64 ? reinterpret_cast<cudaStream_t>(stream_u64) : c10::cuda::getCurrentCUDAStream().stream();
  nemochonk_ce_ar::wait_and_reduce3_bf16_kernel<<<(int)n_ctas, 256, 0, st>>>(
      reinterpret_cast<const uint32_t*>(local_flags_base), (int)f0, (int)f1, (uint32_t)seq,
      reinterpret_cast<const uint4*>(s0), reinterpret_cast<const uint4*>(s1), reinterpret_cast<const uint4*>(s2),
      reinterpret_cast<uint4*>(dst), n_elems / 8);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

void wait_and_reduce4(int64_t local_flags_base, int64_t f0, int64_t f1, int64_t f2, int64_t seq,
                      int64_t s0, int64_t s1, int64_t s2, int64_t s3, int64_t dst, int64_t n_elems,
                      int64_t n_ctas, int64_t stream_u64) {
  TORCH_CHECK((n_elems % 8) == 0);
  cudaStream_t st = stream_u64 ? reinterpret_cast<cudaStream_t>(stream_u64) : c10::cuda::getCurrentCUDAStream().stream();
  nemochonk_ce_ar::wait_and_reduce4_bf16_kernel<<<(int)n_ctas, 256, 0, st>>>(
      reinterpret_cast<const uint32_t*>(local_flags_base), (int)f0, (int)f1, (int)f2, (uint32_t)seq,
      reinterpret_cast<const uint4*>(s0), reinterpret_cast<const uint4*>(s1),
      reinterpret_cast<const uint4*>(s2), reinterpret_cast<const uint4*>(s3),
      reinterpret_cast<uint4*>(dst), n_elems / 8);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("alloc_raw", &alloc_raw);
  m.def("free_raw", &free_raw);
  m.def("get_ipc_handle", &get_ipc_handle);
  m.def("open_ipc_handle", &open_ipc_handle);
  m.def("ce_memcpy_async", &ce_memcpy_async);
  m.def("signal_peer", &signal_peer);
  m.def("wait_flags", &wait_flags);
  m.def("wait_and_add2", &wait_and_add2);
  m.def("wait_and_reduce3", &wait_and_reduce3);
  m.def("wait_and_reduce4", &wait_and_reduce4);
}
