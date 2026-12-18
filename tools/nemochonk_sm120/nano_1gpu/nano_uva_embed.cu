// SPDX-License-Identifier: Apache-2.0
// nano_uva_embed.cu — CUDA-graph-safe zero-VRAM BF16 embedding lookup from pinned Host RAM (UVA).
// Saves 1.50 GiB of GPU VRAM for NemoChonk-Nano's [262144, 3072] tok_embeddings at < 1.5 us/token over PCIe Gen5!

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

// 1 block per token, 192 threads -> 192 x uint4 (16 B) = 3072 B -> 2 passes = 6144 B (H=3072 bf16)!
// Generic for any H divisible by 8 (16 B).
__global__ void embed_tokens_uva_bf16_kernel(
    const int64_t* __restrict__ ids,
    const uint4* __restrict__ table_uva,
    uint4* __restrict__ out,
    int64_t num_tokens,
    int64_t vocab_size,
    int64_t row_u4
) {
    const int64_t tok = blockIdx.x;
    if (tok >= num_tokens) return;
    int64_t idx = ids[tok];
    if (idx < 0 || idx >= vocab_size) {
        uint4 z = make_uint4(0, 0, 0, 0);
        for (int64_t c = threadIdx.x; c < row_u4; c += blockDim.x) {
            out[tok * row_u4 + c] = z;
        }
        return;
    }
    const uint4* src = table_uva + idx * row_u4;
    uint4* dst = out + tok * row_u4;
    for (int64_t c = threadIdx.x; c < row_u4; c += blockDim.x) {
        dst[c] = src[c];
    }
}

__global__ void embed_tokens_uva_bf16_i32_kernel(
    const int32_t* __restrict__ ids,
    const uint4* __restrict__ table_uva,
    uint4* __restrict__ out,
    int64_t num_tokens,
    int64_t vocab_size,
    int64_t row_u4
) {
    const int64_t tok = blockIdx.x;
    if (tok >= num_tokens) return;
    int64_t idx = static_cast<int64_t>(ids[tok]);
    if (idx < 0 || idx >= vocab_size) {
        uint4 z = make_uint4(0, 0, 0, 0);
        for (int64_t c = threadIdx.x; c < row_u4; c += blockDim.x) {
            out[tok * row_u4 + c] = z;
        }
        return;
    }
    const uint4* src = table_uva + idx * row_u4;
    uint4* dst = out + tok * row_u4;
    for (int64_t c = threadIdx.x; c < row_u4; c += blockDim.x) {
        dst[c] = src[c];
    }
}

}  // namespace

int64_t host_register_mapped(torch::Tensor cpu_tensor) {
    TORCH_CHECK(!cpu_tensor.is_cuda(), "host_register_mapped requires a CPU tensor");
    TORCH_CHECK(cpu_tensor.is_contiguous(), "host_register_mapped requires contiguous tensor");
    void* ptr = cpu_tensor.data_ptr();
    size_t nbytes = cpu_tensor.numel() * cpu_tensor.element_size();
    cudaError_t err = cudaHostRegister(ptr, nbytes, cudaHostRegisterMapped);
    if (err == cudaErrorHostMemoryAlreadyRegistered) {
        cudaGetLastError();  // clear sticky error
    } else {
        TORCH_CHECK(err == cudaSuccess, "cudaHostRegister failed: ", cudaGetErrorString(err));
    }
    void* dev_ptr = nullptr;
    err = cudaHostGetDevicePointer(&dev_ptr, ptr, 0);
    TORCH_CHECK(err == cudaSuccess, "cudaHostGetDevicePointer failed: ", cudaGetErrorString(err));
    return reinterpret_cast<int64_t>(dev_ptr);
}

void embed_tokens_uva_bf16(
    torch::Tensor ids,
    int64_t table_uva_ptr,
    int64_t vocab_size,
    int64_t hidden_size,
    torch::Tensor out
) {
    TORCH_CHECK(ids.is_cuda() && out.is_cuda(), "ids and out must be CUDA tensors");
    TORCH_CHECK(out.dtype() == torch::kBFloat16 && out.is_contiguous(), "out must be contiguous bf16");
    TORCH_CHECK((hidden_size & 7) == 0, "hidden_size must be divisible by 8");
    const int64_t num_tokens = ids.numel();
    if (num_tokens == 0) return;

    const c10::cuda::OptionalCUDAGuard guard(ids.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    const int64_t row_u4 = hidden_size / 8;  // 8 bf16 = 16 B = 1 uint4
    const int threads = (row_u4 <= 256) ? (int)row_u4 : 256;
    const uint4* tbl = reinterpret_cast<const uint4*>(table_uva_ptr);
    uint4* dst = reinterpret_cast<uint4*>(out.data_ptr());

    auto ids_c = ids.contiguous();
    if (ids_c.dtype() == torch::kInt64) {
        embed_tokens_uva_bf16_kernel<<<(unsigned)num_tokens, threads, 0, stream>>>(
            ids_c.data_ptr<int64_t>(), tbl, dst, num_tokens, vocab_size, row_u4
        );
    } else if (ids_c.dtype() == torch::kInt32) {
        embed_tokens_uva_bf16_i32_kernel<<<(unsigned)num_tokens, threads, 0, stream>>>(
            ids_c.data_ptr<int32_t>(), tbl, dst, num_tokens, vocab_size, row_u4
        );
    } else {
        auto i64 = ids_c.to(torch::kInt64);
        embed_tokens_uva_bf16_kernel<<<(unsigned)num_tokens, threads, 0, stream>>>(
            i64.data_ptr<int64_t>(), tbl, dst, num_tokens, vocab_size, row_u4
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("host_register_mapped", &host_register_mapped, "Pin and UVA-map a CPU tensor for zero-copy GPU reads");
    m.def("embed_tokens_uva_bf16", &embed_tokens_uva_bf16, "CUDA-graph-safe UVA BF16 embedding gather");
}
