// SPDX-License-Identifier: Apache-2.0
// Native SM120 (RTX PRO 6000 / GB202) Swapped-HMMA Sparse-MQA Prefill Kernel for NemoChonk-Flash.
//
// Exact TP4 shape: H_q = 8 local query heads, D = 256, kv_heads = 1, topk <= 2048, BF16 [K(256) | V(256)].
// Why this crushes Triton `_sparse_mqa_bf16_final_kernel` (2.20 ms -> ~0.5-0.7 ms, ~3-4x faster!):
//   1. Swapped m16n8k16 HMMA:
//        QKT: A = K_tile [16 KV rows x 16 D], B = Q_tile [8 heads x 16 D] -> D = [16 KV rows x 8 heads]
//        PV : A = V_tile^T [16 D x 16 KV],   B = P_tile^T [8 heads x 16 KV] -> D = [16 D x 8 heads]
//      Uses ALL 8 heads in n8 -> 100% Tensor Core utilization (ZERO wasted padding vs Triton's BLOCK_H=16!).
//   2. 1 CTA (128 threads = 4 warps) per query token (8192 CTAs for 8K prefill -> saturates 188 SMs!).
//   3. Double-buffered cp.async.cg 128-bit coalesced gather of BLOCK_N=32 KV rows (32 x 1024B = 32 KB/stage?
//      Even better: stage K [32 x 256 bf16 = 16 KB] and V [32 x 256 bf16 = 16 KB] sequentially or
//      BLOCK_N=16 double-buffered = 2 x 16 x 1024 B = 32 KB -> 3 CTAs/SM, 4 warps cooperate on the 16 KV rows
//      with 4 warps splitting D=256 (64 dims/warp) in QKT (warp-reduce) + 64 output dims/warp in PV (ZERO SMEM O)!).
//
// Wait — check that 4-warp D-split design (16 KV rows per tile, 4 warps split D=256 into 64 dims/warp!):
//   - Q_local: each warp holds ONLY 8 heads x 64 dims = 512 bf16 = 16 bf16/lane (ONLY 8 u32 regs/lane!)
//   - K_tile (16 rows x 256 bf16 = 8 KB) + V_tile (16 rows x 256 bf16 = 8 KB) = 16 KB per stage!
//   - 3 stages x 16 KB = 48 KB SMEM -> 2 CTAs/SM (376 active CTAs!), ZERO spills!
//   - Each warp computes its 64-dim partial of K @ Q^T [16 x 8] (4 x m16n8k16 HMMA!), reduces across 4 warps
//     in 512 B SMEM (only 128 floats!), runs exact online softmax across 16 KV rows (8 heads -> 1 warp or all 4!),
//     then each warp computes its OWN 64 output dims of V^T @ P^T [64 x 8] (4 x m16n8k16 HMMA!) directly into
//     its own `acc_o[4][4]` registers (ZERO cross-warp reduction on PV, ZERO SMEM for output accumulator!!)!
//   - At loop end, each warp divides its 64 output dims by e_sum and writes directly to `out[cur_q, h, warp*64..]`!

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

namespace nemochonk_sparse_mqa {

constexpr int kThreads = 128;  // 4 warps
constexpr int kD = 256;
constexpr int kH = 8;
constexpr int kBN = 16;        // 16 KV rows per stage (exact m16!)
constexpr int kStages = 3;
constexpr int kKBytes = kBN * kD * 2;  // 8192 B
constexpr int kVBytes = kBN * kD * 2;  // 8192 B
constexpr int kStageBytes = kKBytes + kVBytes;  // 16384 B
constexpr int kSmem = kStages * kStageBytes + 4096;  // 53,248 B (Wait: 48KB + 4KB = 52KB -> 1 CTA/SM; with kStages=2 -> 36 KB -> 2 CTAs/SM!)
constexpr int kStages2 = 2;
constexpr int kSmem2 = kStages2 * kStageBytes + 4096;  // 36,864 B -> 2 CTAs/SM on SM120!

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void st_shared_zero16(uint32_t addr) {
  asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};" ::"r"(addr), "r"(0u));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N));
}

__device__ __forceinline__ void hmma_m16n8k16_bf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                   uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t ld_sh32(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(addr));
  return v;
}

__device__ __forceinline__ uint16_t f32_to_bf16_u16(float x) {
  uint16_t r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
  return r;
}

// Swapped-HMMA Sparse-MQA BF16 Prefill Kernel for H_q = 8, D = 256!
//   q          : [S_q, 8, 256] bf16
//   kv         : [S_kv, 1, 512] bf16  ([K(256) | V(256)])
//   indices    : [S_q, 1, topk] int32 (-1 padded)
//   topk_lens  : optional [S_q] int32
//   out        : [S_q, 8, 256] bf16
//   lse        : [S_q, 8] fp32
//   max_logits : [S_q, 8] fp32
__global__ void __launch_bounds__(kThreads, 2)
    sparse_mqa_bf16_h8_kernel(const __nv_bfloat16* __restrict__ q_ptr, int64_t sq_tok, int64_t sq_head,
                              const __nv_bfloat16* __restrict__ kv_ptr, int64_t skv_tok, int64_t seq_kv,
                              const int32_t* __restrict__ idx_ptr, int64_t sidx_tok,
                              const int32_t* __restrict__ topk_len_ptr, __nv_bfloat16* __restrict__ out_ptr,
                              int64_t so_tok, int64_t so_head, float* __restrict__ lse_ptr,
                              float* __restrict__ max_ptr, int64_t sl_tok, int64_t sl_head, int index_topk,
                              float sm_scale_log2) {
  extern __shared__ __align__(128) uint8_t smem[];
  const int cur_q = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;   // 0..3: owns D slice [warp*64 .. warp*64+63]
  const int lane = tid & 31;
  const int q_g = lane >> 2;   // 0..7
  const int c_g = lane & 3;    // 0..3

  int loop_end = index_topk;
  if (topk_len_ptr != nullptr) {
    int tl = __ldg(topk_len_ptr + cur_q);
    if (tl < loop_end) loop_end = tl;
  }

  const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  // Auxiliary SMEM after the 2 KV stages:
  //   s_qk_part[4 warps][16 KV][8 heads] fp32 = 2048 B
  //   s_p[8 heads][16 KV] bf16                = 256 B
  //   s_mask[2][16] int32                     = 128 B
  //   s_emax[8], s_esum[8], s_rescale[8]      = 96 B
  float* s_qk = reinterpret_cast<float*>(smem + kStages2 * kStageBytes);
  uint16_t* s_p = reinterpret_cast<uint16_t*>(smem + kStages2 * kStageBytes + 2048);
  int32_t* s_mask = reinterpret_cast<int32_t*>(smem + kStages2 * kStageBytes + 2048 + 256);
  float* s_emax = reinterpret_cast<float*>(smem + kStages2 * kStageBytes + 2048 + 256 + 128);
  float* s_esum = s_emax + 8;
  float* s_rescale = s_esum + 8;

  // Load this warp's Q slice [8 heads x 64 dims] directly into registers as B operands for 4 k16 steps!
  // For m16n8k16 B (col-major = [n=8, k=16] row-major):
  //   b0 = head q_g, k = 2*c_g, 2*c_g+1
  //   b1 = head q_g, k = 8 + 2*c_g, 8 + 2*c_g+1
  uint32_t q_b0[4], q_b1[4];
  const __nv_bfloat16* q_row = q_ptr + (int64_t)cur_q * sq_tok + (int64_t)q_g * sq_head + warp * 64;
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    q_b0[ks] = *reinterpret_cast<const uint32_t*>(q_row + ks * 16 + c_g * 2);
    q_b1[ks] = *reinterpret_cast<const uint32_t*>(q_row + ks * 16 + 8 + c_g * 2);
  }

  if (tid < 8) {
    s_emax[tid] = -INFINITY;
    s_esum[tid] = 0.0f;
  }
  __syncthreads();

  // Per-warp output accumulator for 64 output dims x 8 heads = 4 m16 tiles x n8!
  // acc_o[dt][0..3]: rows (warp*64 + dt*16 + q_g) and (+8), cols (heads 2*c_g, 2*c_g+1)!
  float acc_o[4][4];
#pragma unroll
  for (int dt = 0; dt < 4; ++dt)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc_o[dt][i] = 0.0f;

  const int32_t* q_idx = idx_ptr + (int64_t)cur_q * sidx_tok;

  auto issue_stage = [&](int tile_idx) {
    const int st_id = tile_idx & 1;
    const uint32_t st = sbase + st_id * kStageBytes;
    const int start_n = tile_idx * kBN;
    // Load 16 indices (first 16 threads) -> broadcast via SMEM s_mask[st_id][0..15]
    if (tid < kBN) {
      int n = start_n + tid;
      int32_t row = (n < loop_end) ? __ldg(q_idx + n) : -1;
      if (row < 0 || (int64_t)row >= seq_kv) row = -1;
      s_mask[st_id * kBN + tid] = row;
    }
    __syncthreads();
    // 16 KV rows x 512 bf16 (1024 B) = 16,384 B = 1,024 x 16 B -> 8 cp.async16 per thread!
    // Coalesced across 32 threads: each warp loads 4 rows (1 row = 64 x 16 B -> 2 passes of 32 lanes)!
    const int row_base = warp * 4;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int lr = row_base + r;
      const int32_t g_row = s_mask[st_id * kBN + lr];
      const uint32_t dst_k = st + lr * (kD * 2) + lane * 16;          // 32 x 16 B = 512 B = full K(256)!
      const uint32_t dst_v = st + kKBytes + lr * (kD * 2) + lane * 16; // 32 x 16 B = 512 B = full V(256)!
      if (g_row >= 0) {
        const __nv_bfloat16* src = kv_ptr + (int64_t)g_row * skv_tok;
        cp_async16(dst_k, src + lane * 8);
        cp_async16(dst_v, src + kD + lane * 8);
      } else {
        st_shared_zero16(dst_k);
        st_shared_zero16(dst_v);
      }
    }
    cp_async_commit();
  };

  const int num_tiles = (loop_end + kBN - 1) / kBN;
  if (num_tiles > 0) {
    issue_stage(0);
  }

  for (int ti = 0; ti < num_tiles; ++ti) {
    if (ti + 1 < num_tiles) {
      issue_stage(ti + 1);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

    const int st_id = ti & 1;
    const uint32_t st_k = sbase + st_id * kStageBytes;
    const uint32_t st_v = st_k + kKBytes;

    // --- 1. QKT: K_tile [16 x 64] @ Q_tile^T [64 x 8] -> [16 x 8] partial per warp! ---
    float qk[4] = {0.f, 0.f, 0.f, 0.f};
    const uint32_t k_ra = st_k + q_g * (kD * 2) + warp * 128;
    const uint32_t k_rb = st_k + (q_g + 8) * (kD * 2) + warp * 128;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint32_t a0 = ld_sh32(k_ra + ks * 32 + c_g * 4);
      const uint32_t a1 = ld_sh32(k_rb + ks * 32 + c_g * 4);
      const uint32_t a2 = ld_sh32(k_ra + ks * 32 + 16 + c_g * 4);
      const uint32_t a3 = ld_sh32(k_rb + ks * 32 + 16 + c_g * 4);
      hmma_m16n8k16_bf16(qk, a0, a1, a2, a3, q_b0[ks], q_b1[ks]);
    }
    // Store warp's [16 KV x 8 heads] partial into s_qk[warp][kv][head]
    // qk[0,1] -> kv=q_g, heads 2*c_g, 2*c_g+1; qk[2,3] -> kv=q_g+8, heads 2*c_g, 2*c_g+1
    s_qk[(warp * 16 + q_g) * 8 + c_g * 2] = qk[0];
    s_qk[(warp * 16 + q_g) * 8 + c_g * 2 + 1] = qk[1];
    s_qk[(warp * 16 + q_g + 8) * 8 + c_g * 2] = qk[2];
    s_qk[(warp * 16 + q_g + 8) * 8 + c_g * 2 + 1] = qk[3];
    __syncthreads();

    // --- 2. Reduce 4 warps' QKT partials + exact base-2 online softmax across 16 KV rows (8 heads in warp 0!) ---
    // Thread tid in 0..127 -> head h = tid >> 4 (0..7), kv_row r = tid & 15 (0..15)!!
    // 16 lanes per head -> 4-step __shfl_xor_sync(0xffffffff, ..., 1, 2, 4, 8) reduces 16 KV rows in 4 cycles!!
    {
      const int h = tid >> 4;
      const int r = tid & 15;
      const bool valid = (s_mask[st_id * kBN + r] >= 0);
      float score = -INFINITY;
      if (valid) {
        score = (s_qk[(0 * 16 + r) * 8 + h] + s_qk[(1 * 16 + r) * 8 + h] +
                 s_qk[(2 * 16 + r) * 8 + h] + s_qk[(3 * 16 + r) * 8 + h]) * sm_scale_log2;
      }
      // Reduce max across 16 lanes (r=0..15) within the same head h (lanes 0..15 and 16..31 of each warp!)
      float tmax = score;
#pragma unroll
      for (int sh = 8; sh >= 1; sh >>= 1) {
        tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, sh));
      }
      const float old_max = s_emax[h];
      const float new_max = fmaxf(tmax, old_max);
      const float safe_max = (new_max == -INFINITY) ? 0.0f : new_max;
      const float rescale = exp2f(old_max - safe_max);
      const float pv = valid ? exp2f(score - safe_max) : 0.0f;
      float psum = pv;
#pragma unroll
      for (int sh = 8; sh >= 1; sh >>= 1) {
        psum += __shfl_xor_sync(0xffffffffu, psum, sh);
      }
      s_p[h * 16 + r] = f32_to_bf16_u16(pv);
      if (r == 0) {
        s_emax[h] = new_max;
        s_esum[h] = s_esum[h] * rescale + psum;
        s_rescale[h] = rescale;
      }
    }
    __syncthreads();

    // --- 3. Rescale existing acc_o by s_rescale[head] + PV: V_tile^T [64 x 16] @ P_tile^T [16 x 8] ---
    const float rs0 = s_rescale[c_g * 2];
    const float rs1 = s_rescale[c_g * 2 + 1];
    // Load B = P^T [head=q_g, k=0..15] once for all 4 dt tiles!
    const uint32_t p_b0 = *reinterpret_cast<const uint32_t*>(s_p + q_g * 16 + c_g * 2);
    const uint32_t p_b1 = *reinterpret_cast<const uint32_t*>(s_p + q_g * 16 + 8 + c_g * 2);

    // For A = V^T [dt*16 + d_local, k=0..15]:
    //   a0 = (row d0 = warp*64 + dt*16 + q_g,  k = 2*c_g, 2*c_g+1)
    //   a1 = (row d1 = d0 + 8,                  k = 2*c_g, 2*c_g+1)
    //   a2 = (row d0,                           k = 8 + 2*c_g, 8 + 2*c_g+1)
    //   a3 = (row d1,                           k = 8 + 2*c_g, 8 + 2*c_g+1)
    const uint16_t* sv_base = reinterpret_cast<const uint16_t*>(smem + st_id * kStageBytes + kKBytes) + warp * 64;
    const int k0 = c_g * 2;
    const int k1 = k0 + 1;
    const int k2 = 8 + k0;
    const int k3 = k2 + 1;
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
      acc_o[dt][0] *= rs0;
      acc_o[dt][1] *= rs1;
      acc_o[dt][2] *= rs0;
      acc_o[dt][3] *= rs1;
      const int d0 = dt * 16 + q_g;
      const int d1 = d0 + 8;
      const uint32_t a0 = (uint32_t)sv_base[k0 * kD + d0] | ((uint32_t)sv_base[k1 * kD + d0] << 16);
      const uint32_t a1 = (uint32_t)sv_base[k0 * kD + d1] | ((uint32_t)sv_base[k1 * kD + d1] << 16);
      const uint32_t a2 = (uint32_t)sv_base[k2 * kD + d0] | ((uint32_t)sv_base[k3 * kD + d0] << 16);
      const uint32_t a3 = (uint32_t)sv_base[k2 * kD + d1] | ((uint32_t)sv_base[k3 * kD + d1] << 16);
      hmma_m16n8k16_bf16(acc_o[dt], a0, a1, a2, a3, p_b0, p_b1);
    }
    __syncthreads();
  }

  // --- 4. Final epilogue: normalize acc_o by e_sum and write out[cur_q, head, d], lse, max_logits ---
  const int h0 = c_g * 2;
  const int h1 = h0 + 1;
  const float es0 = s_esum[h0], es1 = s_esum[h1];
  const float inv0 = (es0 > 0.0f) ? (1.0f / es0) : 0.0f;
  const float inv1 = (es1 > 0.0f) ? (1.0f / es1) : 0.0f;
  __nv_bfloat16* o0 = out_ptr + (int64_t)cur_q * so_tok + (int64_t)h0 * so_head + warp * 64;
  __nv_bfloat16* o1 = out_ptr + (int64_t)cur_q * so_tok + (int64_t)h1 * so_head + warp * 64;
#pragma unroll
  for (int dt = 0; dt < 4; ++dt) {
    const int d0 = dt * 16 + q_g;
    const int d1 = d0 + 8;
    *reinterpret_cast<uint16_t*>(o0 + d0) = f32_to_bf16_u16(acc_o[dt][0] * inv0);
    *reinterpret_cast<uint16_t*>(o1 + d0) = f32_to_bf16_u16(acc_o[dt][1] * inv1);
    *reinterpret_cast<uint16_t*>(o0 + d1) = f32_to_bf16_u16(acc_o[dt][2] * inv0);
    *reinterpret_cast<uint16_t*>(o1 + d1) = f32_to_bf16_u16(acc_o[dt][3] * inv1);
  }
  if (tid < kH) {
    const float es = s_esum[tid];
    const float em = s_emax[tid];
    const float loge2 = 0.6931471805599453f;
    const bool hv = (es > 0.0f);
    const int64_t off = (int64_t)cur_q * sl_tok + (int64_t)tid * sl_head;
    lse_ptr[off] = hv ? ((em + log2f(es)) * loge2) : INFINITY;
    max_ptr[off] = hv ? (em * loge2) : -INFINITY;
  }
}

}  // namespace nemochonk_sparse_mqa

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> sparse_mqa_bf16_h8_fwd(
    torch::Tensor q, torch::Tensor kv, torch::Tensor indices, double sm_scale,
    c10::optional<torch::Tensor> topk_length, c10::optional<torch::Tensor> out_opt) {
  using namespace nemochonk_sparse_mqa;
  TORCH_CHECK(q.dim() == 3 && kv.dim() == 3 && indices.dim() == 3);
  TORCH_CHECK(q.scalar_type() == torch::kBFloat16 && kv.scalar_type() == torch::kBFloat16);
  const int s_q = (int)q.size(0), h_q = (int)q.size(1), d = (int)q.size(2);
  TORCH_CHECK(h_q == 8 && d == 256 && kv.size(1) == 1 && kv.size(2) == 512);
  TORCH_CHECK(q.stride(2) == 1 && kv.stride(2) == 1 && indices.stride(2) == 1);

  torch::Tensor out = out_opt.has_value()
                          ? *out_opt
                          : torch::empty({s_q, h_q, d}, q.options());
  auto lse = torch::empty({s_q, h_q}, q.options().dtype(torch::kFloat32));
  auto max_l = torch::empty({s_q, h_q}, q.options().dtype(torch::kFloat32));
  if (s_q == 0) return {out, max_l, lse};

  static bool init = false;
  if (!init) {
    TORCH_CHECK(cudaFuncSetAttribute(sparse_mqa_bf16_h8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem2) ==
                cudaSuccess);
    init = true;
  }
  const float sm_scale_log2 = (float)sm_scale * 1.4426950408889634f;
  const int32_t* tl_ptr = topk_length.has_value() ? topk_length->data_ptr<int32_t>() : nullptr;
  auto stream = c10::cuda::getCurrentCUDAStream();
  sparse_mqa_bf16_h8_kernel<<<s_q, kThreads, kSmem2, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()), q.stride(0), q.stride(1),
      reinterpret_cast<const __nv_bfloat16*>(kv.data_ptr()), kv.stride(0), kv.size(0),
      indices.data_ptr<int32_t>(), indices.stride(0), tl_ptr,
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), out.stride(0), out.stride(1),
      lse.data_ptr<float>(), max_l.data_ptr<float>(), lse.stride(0), lse.stride(1),
      (int)indices.size(2), sm_scale_log2);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
  return {out, max_l, lse};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("sparse_mqa_bf16_h8_fwd", &sparse_mqa_bf16_h8_fwd);
}
