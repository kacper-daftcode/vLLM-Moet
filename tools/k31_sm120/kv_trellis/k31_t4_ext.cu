// k31_t4_ext.cu - a torch extension around k31_t4_expand.cuh: the expansion of trellis-coded KV rows, run the way an
// attention kernel runs it (rows gathered into shared-memory records, one warp per record, in place), outside any
// attention kernel. For checking the expansion on a GPU against the numpy reference and for timing it.
//
//   expand(rows uint8 [T, 400], expand=True) -> uint8 [T, 528]
//
// One CTA of 8 warps handles 64 rows, as a candidate tile of the FP8 kernels does (64 records of 528 bytes): a warp
// copies a row's 272 latent bytes to the end of its record, expands the record, and copies the 528 bytes out. With
// expand=False the middle step is left out (the first 256 bytes of the output are then undefined): the difference
// of the two timings is the expansion alone.
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

#include "k31_t4_table.h"

#include "k31_t4_expand.cuh"

namespace {

constexpr int kTileRows = 64;
constexpr int kWarps = 8;
constexpr int kRowsPerWarp = kTileRows / kWarps;

__global__ void __launch_bounds__(kWarps * 32) k_expand(const uint8_t* __restrict__ rows, uint8_t* __restrict__ out,
                                                        int num_rows, int do_expand) {
  __shared__ __align__(16) uint8_t records[kTileRows * k31_t4::kRecordBytes];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  for (int i = 0; i < kRowsPerWarp; ++i) {
    const int entry = warp * kRowsPerWarp + i;
    const long row = (long)blockIdx.x * kTileRows + entry;
    if (row >= num_rows) break;   // the same for every lane of the warp
    uint8_t* record = records + entry * k31_t4::kRecordBytes;
    const uint8_t* src = rows + row * k31_t4::kRowBytes;
    for (int k = lane; k < k31_t4::kLatentBytes / 4; k += 32)
      k31_t4::store32(record + k31_t4::kLanding + 4 * k, k31_t4::load32(src + 4 * k));
    __syncwarp();
    if (do_expand) k31_t4::expand_record_warp(record, lane, K31_T4_TABLE_INIT, K31_T4_TABLE_SHIFT);
    __syncwarp();
    uint8_t* dst = out + row * k31_t4::kRecordBytes;
    for (int k = lane; k < k31_t4::kRecordBytes / 4; k += 32) k31_t4::store32(dst + 4 * k, k31_t4::load32(record + 4 * k));
    __syncwarp();
  }
}

}  // namespace

torch::Tensor expand(torch::Tensor rows, bool do_expand) {
  TORCH_CHECK(rows.is_cuda() && rows.scalar_type() == torch::kUInt8 && rows.dim() == 2 &&
                  rows.size(1) == k31_t4::kRowBytes && rows.is_contiguous(),
              "rows must be a contiguous uint8 CUDA tensor [T, 400]");
  const c10::cuda::OptionalCUDAGuard guard(rows.device());
  auto stream = c10::cuda::getCurrentCUDAStream();
  const int64_t T = rows.size(0);
  auto out = torch::empty({T, (int64_t)k31_t4::kRecordBytes}, rows.options());
  if (T == 0) return out;
  TORCH_CHECK(T <= INT32_MAX, "too many rows");
  const int blocks = (int)((T + kTileRows - 1) / kTileRows);
  k_expand<<<blocks, kWarps * 32, 0, stream>>>(rows.data_ptr<uint8_t>(), out.data_ptr<uint8_t>(), (int)T, do_expand ? 1 : 0);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("expand", &expand, "trellis KV rows -> FP8 shared-memory records", py::arg("rows"), py::arg("expand") = true);
  m.attr("ROW_BYTES") = (int)k31_t4::kRowBytes;
  m.attr("RECORD_BYTES") = (int)k31_t4::kRecordBytes;
  m.attr("TABLE_SHIFT") = (int)K31_T4_TABLE_SHIFT;
}
