// vLLM-Moet sm_120:
//   1. Persistent 1-launch Transposed CUDA C++ TP4 Sharded Markov (exact K_CHUNK=64 binary-tree
//      fp32 dot-product order, exact murmur3 Gumbel-max fp32/fp64, GPU-side greedy skip of
//      draft_logits push/scatter -> 100% bit-exact with Triton fused_markov.py).
//   2. Vocab-Sharded Greedy Target Verify (skips target lm_head AllGather + 8 RejectionSampler
//      Triton launches on greedy batches -> 100% bit-exact with RejectionSampler).
//   3. Legacy per-step reduce_exchange / push_logits_step / scatter_logits retained as fallback.
//
// 100% CUDA-graph safe (GPU-side monotonic sequence counters, fixed staging addresses).

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <vector>

namespace {

constexpr int kWorld = 4;
constexpr int kExchSlots = 16;
constexpr int kLogitsSlots = 4;
constexpr int kVerifySlots = 16;
constexpr int kMaxRows = 8;
constexpr int kMaxVerifyRows = 128;
constexpr int kMaxK = 8;
constexpr int kMaxShard = 32768;  // >= 32320 (129280 / 4)
constexpr int kRank = 256;
constexpr int kBlock = 256;       // 127 CTAs for 32320 (< 188 SMs -> 100% co-resident persistent!)

struct ExchPair {
  uint64_t key_bits;
  int64_t tok;
};

struct Peers3Ptr {
  uint64_t p[3];
};

__device__ __forceinline__ int peer_index(int rank, int dest) {
  return dest - (dest > rank ? 1 : 0);
}

__device__ __forceinline__ void st_rel_sys_u32(uint32_t* addr, uint32_t val) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(addr), "r"(val) : "memory");
}

__device__ __forceinline__ uint32_t ld_rlx_sys_u32(const uint32_t* addr) {
  uint32_t val;
  asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(addr) : "memory");
  return val;
}

__device__ __forceinline__ void fence_acq_sys() {
  asm volatile("fence.acquire.sys;" ::: "memory");
}

__device__ __forceinline__ void st_rel_gpu_u32(uint32_t* addr, uint32_t val) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(addr), "r"(val) : "memory");
}

__device__ __forceinline__ uint32_t ld_rlx_gpu_u32(const uint32_t* addr) {
  uint32_t val;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(val) : "l"(addr) : "memory");
  return val;
}

__device__ __forceinline__ void fence_acq_gpu() {
  asm volatile("fence.acquire.gpu;" ::: "memory");
}

template <bool FP64>
struct ValType;
template <>
struct ValType<false> {
  using T = float;
  __device__ __forceinline__ static float neg_inf() { return -__int_as_float(0x7f800000); }
  __device__ __forceinline__ static uint64_t to_bits(float v) { return (uint64_t)(uint32_t)__float_as_int(v); }
  __device__ __forceinline__ static float from_bits(uint64_t b) { return __int_as_float((int)(uint32_t)b); }
  __device__ __forceinline__ static float sanitize(float v) { return isnan(v) ? neg_inf() : v; }
};
template <>
struct ValType<true> {
  using T = double;
  __device__ __forceinline__ static double neg_inf() { return -__longlong_as_double(0x7ff0000000000000LL); }
  __device__ __forceinline__ static uint64_t to_bits(double v) { return (uint64_t)__double_as_longlong(v); }
  __device__ __forceinline__ static double from_bits(uint64_t b) { return __longlong_as_double((long long)b); }
  __device__ __forceinline__ static double sanitize(double v) { return isnan(v) ? neg_inf() : v; }
};

// ---- Exact port of vllm/v1/worker/gpu/sample/gumbel.py ----
__device__ __forceinline__ uint32_t murmur3_rotl32(uint32_t v, int shift) {
  return (v << shift) | (v >> (32 - shift));
}

__device__ __forceinline__ uint32_t murmur3_mix(uint32_t h, uint32_t k) {
  k *= 0xCC9E2D51u;
  k = murmur3_rotl32(k, 15);
  k *= 0x1B873593u;
  h ^= k;
  h = murmur3_rotl32(h, 13);
  return h * 5u + 0xE6546B64u;
}

__device__ __forceinline__ uint32_t murmur3_fmix32(uint32_t h) {
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  h *= 0xC2B2AE35u;
  return h ^ (h >> 16);
}

__device__ __forceinline__ uint32_t murmur3_hash32(int64_t seed, int64_t pos, uint32_t offset, uint32_t domain) {
  uint32_t h = domain;
  h = murmur3_mix(h, (uint32_t)(seed & 0xFFFFFFFFLL));
  h = murmur3_mix(h, (uint32_t)(((uint64_t)seed >> 32) & 0xFFFFFFFFULL));
  h = murmur3_mix(h, (uint32_t)(pos & 0xFFFFFFFFLL));
  h = murmur3_mix(h, offset);
  return murmur3_fmix32(h ^ 16u);
}

__device__ __forceinline__ float murmur3_uniform32(int64_t seed, int64_t pos, uint32_t offset) {
  uint32_t r32 = murmur3_hash32(seed, pos, offset, 0u);
  int32_t hi16 = (int32_t)(r32 >> 16);
  int32_t lo16 = (int32_t)(r32 & 0xFFFFu);
  return __fadd_rn(__fmul_rn((float)hi16, 1.52587890625e-05f),
                   __fmul_rn(__fadd_rn((float)lo16, 0.5f), 2.3283064365386963e-10f));
}

__device__ __forceinline__ double murmur3_uniform64(int64_t seed, int64_t pos, uint32_t offset) {
  uint64_t lo = (uint64_t)murmur3_hash32(seed, pos, offset, 0u);
  uint64_t hi = (uint64_t)murmur3_hash32(seed, pos, offset, 0x9E3779B9u);
  uint64_t r53 = ((hi << 32) | lo) >> 11;
  double u = ((double)r53 + 0.5) * 1.1102230246251565e-16;
  return (u == 1.0) ? (u - 1.1102230246251565e-16) : u;
}

__device__ __forceinline__ float log1p_neg_stable(float value) {
  float poly = 1.0f / 8.0f;
  poly = __fadd_rn(1.0f / 7.0f, __fmul_rn(value, poly));
  poly = __fadd_rn(1.0f / 6.0f, __fmul_rn(value, poly));
  poly = __fadd_rn(1.0f / 5.0f, __fmul_rn(value, poly));
  poly = __fadd_rn(1.0f / 4.0f, __fmul_rn(value, poly));
  poly = __fadd_rn(1.0f / 3.0f, __fmul_rn(value, poly));
  poly = __fadd_rn(1.0f / 2.0f, __fmul_rn(value, poly));
  poly = __fadd_rn(1.0f, __fmul_rn(value, poly));
  float series = __fmul_rn(-value, poly);
  float darg = fmaxf(__fadd_rn(1.0f, -value), 5.960464477539063e-08f);
  float direct = logf(darg);
  return (value < 0.25f) ? series : direct;
}

// Exact f32x2 pairwise tree sum of 8 products matching Triton's add.f32x2 + scalar add.f32
__device__ __forceinline__ float sum8_tree(const uint4 wv, const float* __restrict__ s_e, int bk) {
  const __nv_bfloat162* w2p = reinterpret_cast<const __nv_bfloat162*>(&wv);
  float2 f0 = __bfloat1622float2(w2p[0]);
  float2 f1 = __bfloat1622float2(w2p[1]);
  float2 f2 = __bfloat1622float2(w2p[2]);
  float2 f3 = __bfloat1622float2(w2p[3]);
  float p0 = __fmul_rn(f0.x, s_e[bk + 0]), p1 = __fmul_rn(f0.y, s_e[bk + 1]);
  float p2 = __fmul_rn(f1.x, s_e[bk + 2]), p3 = __fmul_rn(f1.y, s_e[bk + 3]);
  float p4 = __fmul_rn(f2.x, s_e[bk + 4]), p5 = __fmul_rn(f2.y, s_e[bk + 5]);
  float p6 = __fmul_rn(f3.x, s_e[bk + 6]), p7 = __fmul_rn(f3.y, s_e[bk + 7]);
  float even = __fadd_rn(__fadd_rn(p0, p2), __fadd_rn(p4, p6));
  float odd  = __fadd_rn(__fadd_rn(p1, p3), __fadd_rn(p5, p7));
  return __fadd_rn(even, odd);
}

// L2-coherent read of an ExchPair written by a remote GPU over PCIe P2P (bypasses L1 to prevent
// stale hits on ring-slot wrap-around).
__device__ __forceinline__ ExchPair ldcg_exch(const ExchPair* ptr) {
  const uint4 v = __ldcg(reinterpret_cast<const uint4*>(ptr));
  ExchPair ep;
  ep.key_bits = ((uint64_t)v.y << 32) | (uint64_t)v.x;
  ep.tok = (int64_t)(((uint64_t)v.w << 32) | (uint64_t)v.z);
  return ep;
}

// =================================================================================================
// 1. PERSISTENT 1-LAUNCH TRANSPOSED CUDA C++ SHARDED MARKOV (ALL n_spec STEPS IN 1 KERNEL LAUNCH!)
// =================================================================================================
template <bool FP64, bool TOK_I32>
__global__ void __launch_bounds__(256, 1) markov_persistent_kernel(
    const int32_t* __restrict__ input_ids,
    const void* __restrict__ anchor_idx_void,
    int anchor_i64,
    const __nv_bfloat16* __restrict__ w1,        // [vocab, 256] bf16
    const uint4* __restrict__ w2_t,              // [32, shard] uint4 (transposed w2_shard)
    const __nv_bfloat16* __restrict__ base_shard,// [rows, n_spec, shard] bf16
    int64_t base_s0, int64_t base_s1,
    __nv_bfloat16* __restrict__ local_staging,   // [kMaxK, kMaxRows, kMaxShard] bf16
    const int64_t* __restrict__ idx_map, int64_t idx_stride,
    const void* __restrict__ sample_pos_void, int64_t pos_stride,
    int pos_i64,
    const float* __restrict__ temperature,
    const int64_t* __restrict__ seeds,
    typename ValType<FP64>::T* __restrict__ local_max,  // [kMaxRows, nb]
    int64_t* __restrict__ local_arg,                    // [kMaxRows, nb]
    int64_t* __restrict__ prev_tok,                     // [kMaxRows]
    void* __restrict__ draft_tokens_void, int tokens_stride,
    uint32_t* __restrict__ block_done,           // [16] per-step arrival counters
    uint32_t* __restrict__ step_ready,           // [1] GPU-scope generation broadcast
    uint32_t* __restrict__ need_logits_push,     // [1] 0 if all active reqs greedy, else 1
    ExchPair* __restrict__ my_data,              // [kExchSlots][4][kMaxRows]
    uint32_t* __restrict__ my_flags,             // [kExchSlots][4]
    Peers3Ptr peers_data,
    Peers3Ptr peers_flags,
    uint32_t* __restrict__ ctrl,                 // [4] ctrl[0]=exch_seq, ctrl[1]=step_gen
    uint32_t* __restrict__ timeout_cnt,
    int rows, int n_spec, int voff, int vocab_local, int shard, int nb, int rank,
    int force_store_logits
) {
  using V = ValType<FP64>;
  using T = typename V::T;
  __shared__ float s_e[kRank];
  __shared__ T s_val[8];
  __shared__ int64_t s_tok[8];
  __shared__ ExchPair s_local[kMaxRows];
  __shared__ int s_is_last;
  __shared__ int s_store_logits;
  __shared__ int64_t s_prev;

  const int bid = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int vl = bid * kBlock + tid;
  const bool vmask = vl < vocab_local;
  const uint32_t vg = (uint32_t)(voff + vl);

  // Check once whether any active request is non-greedy (temp != 0.0f).
  // If all are greedy and force_store_logits == 0, we skip staging/pushing/scattering draft_logits!
  if (tid == 0) {
    int need = force_store_logits ? 1 : 0;
    if (!need) {
      for (int r = 0; r < rows && !need; ++r) {
        for (int s = 0; s < n_spec; ++s) {
          int64_t req = idx_map[(size_t)r * idx_stride + s];
          if (req >= 0 && temperature[req] != 0.0f) { need = 1; break; }
        }
      }
    }
    s_store_logits = need;
    if (bid == 0) need_logits_push[0] = (uint32_t)need;
  }
  __syncthreads();
  const bool store_logits = (s_store_logits != 0);

  const uint32_t seq0 = ctrl[0];
  const uint32_t gen0 = ctrl[1];

  for (int step = 0; step < n_spec; ++step) {
    const uint32_t seq = seq0 + (uint32_t)step + 1u;
    const uint32_t gen = gen0 + (uint32_t)step + 1u;
    const int slot = (int)(seq & (kExchSlots - 1));

    for (int r = 0; r < rows; ++r) {
      if (tid == 0) {
        if (step == 0) {
          int64_t aidx = anchor_i64
              ? reinterpret_cast<const int64_t*>(anchor_idx_void)[r]
              : (int64_t)reinterpret_cast<const int32_t*>(anchor_idx_void)[r];
          s_prev = (int64_t)input_ids[aidx];
        } else {
          s_prev = __ldcg(prev_tok + r);
        }
      }
      __syncthreads();
      s_e[tid] = __bfloat162float(__ldg(w1 + s_prev * kRank + tid));
      __syncthreads();

      T key_val = V::neg_inf();
      if (vmask) {
        float acc = 0.0f;
#pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
          float s0 = sum8_tree(__ldg(w2_t + (size_t)(kc * 8 + 0) * shard + vl), s_e, (kc * 8 + 0) * 8);
          float s1 = sum8_tree(__ldg(w2_t + (size_t)(kc * 8 + 1) * shard + vl), s_e, (kc * 8 + 1) * 8);
          float s2 = sum8_tree(__ldg(w2_t + (size_t)(kc * 8 + 2) * shard + vl), s_e, (kc * 8 + 2) * 8);
          float s3 = sum8_tree(__ldg(w2_t + (size_t)(kc * 8 + 3) * shard + vl), s_e, (kc * 8 + 3) * 8);
          float s4 = sum8_tree(__ldg(w2_t + (size_t)(kc * 8 + 4) * shard + vl), s_e, (kc * 8 + 4) * 8);
          float s5 = sum8_tree(__ldg(w2_t + (size_t)(kc * 8 + 5) * shard + vl), s_e, (kc * 8 + 5) * 8);
          float s6 = sum8_tree(__ldg(w2_t + (size_t)(kc * 8 + 6) * shard + vl), s_e, (kc * 8 + 6) * 8);
          float s7 = sum8_tree(__ldg(w2_t + (size_t)(kc * 8 + 7) * shard + vl), s_e, (kc * 8 + 7) * 8);
          float csum = __fadd_rn(__fadd_rn(__fadd_rn(s0, s4), __fadd_rn(s2, s6)),
                                 __fadd_rn(__fadd_rn(s1, s5), __fadd_rn(s3, s7)));
          acc = __fadd_rn(acc, csum);
        }
        float bias = __bfloat162float(__float2bfloat16(acc));
        float base = __bfloat162float(__ldg(base_shard + (size_t)r * base_s0 + (size_t)step * base_s1 + vl));
        __nv_bfloat16 lb = __float2bfloat16(__fadd_rn(base, bias));
        if (store_logits) {
          local_staging[((size_t)step * kMaxRows + r) * kMaxShard + vl] = lb;
        }
        float lf = __bfloat162float(lb);

        int64_t req = idx_map[(size_t)r * idx_stride + step];
        float temp = (req >= 0) ? temperature[req] : 0.0f;
        if (temp != 0.0f) {
          lf = __fdiv_rn(lf, temp);
          int64_t sd = (req >= 0) ? seeds[req] : 0LL;
          sd = sd ^ ((int64_t)step << 32);
          size_t poff = (size_t)r * pos_stride + step;
          int64_t raw_pos = pos_i64
              ? reinterpret_cast<const int64_t*>(sample_pos_void)[poff]
              : (int64_t)reinterpret_cast<const int32_t*>(sample_pos_void)[poff];
          int64_t ps = raw_pos - 1LL + (1LL << 30);
          if constexpr (FP64) {
            double u = murmur3_uniform64(sd, ps, vg);
            double gnoise = -log(-log(u));
            key_val = (double)lf + gnoise;
          } else {
            float u = murmur3_uniform32(sd, ps, vg);
            float gnoise = -logf(-log1p_neg_stable(u));
            key_val = __fadd_rn(lf, gnoise);
          }
        } else {
          if constexpr (FP64) {
            key_val = (double)lf;
          } else {
            key_val = lf;
          }
        }
      }

      key_val = V::sanitize(key_val);
      int64_t tok = (int64_t)vg;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        uint64_t ob = __shfl_down_sync(0xffffffffu, V::to_bits(key_val), off);
        T ov = V::from_bits(ob);
        int64_t ot = __shfl_down_sync(0xffffffffu, tok, off);
        if (ov > key_val || (ov == key_val && ot < tok)) {
          key_val = ov;
          tok = ot;
        }
      }
      if (lane == 0) {
        s_val[warp] = key_val;
        s_tok[warp] = tok;
      }
      __syncthreads();
      if (tid == 0) {
        T bv = s_val[0];
        int64_t bt = s_tok[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
          if (s_val[w] > bv || (s_val[w] == bv && s_tok[w] < bt)) {
            bv = s_val[w];
            bt = s_tok[w];
          }
        }
        local_max[r * nb + bid] = bv;
        local_arg[r * nb + bid] = bt;
      }
      __syncthreads();
    }

    __threadfence();
    if (tid == 0) {
      uint32_t arrived = atomicAdd(block_done + step, 1u);
      s_is_last = (arrived == (uint32_t)(nb - 1)) ? 1 : 0;
      if (s_is_last) block_done[step] = 0u;
    }
    __syncthreads();

    if (s_is_last) {
      for (int r = 0; r < rows; ++r) {
        T v = V::neg_inf();
        int64_t tok = 0x7fffffffffffffffLL;
        if (tid < nb) {
          v = V::sanitize(__ldcg(local_max + r * nb + tid));
          tok = __ldcg(local_arg + r * nb + tid);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          uint64_t ob = __shfl_down_sync(0xffffffffu, V::to_bits(v), off);
          T ov = V::from_bits(ob);
          int64_t ot = __shfl_down_sync(0xffffffffu, tok, off);
          if (ov > v || (ov == v && ot < tok)) {
            v = ov;
            tok = ot;
          }
        }
        if (lane == 0) {
          s_val[warp] = v;
          s_tok[warp] = tok;
        }
        __syncthreads();
        if (tid == 0) {
          T bv = s_val[0];
          int64_t bt = s_tok[0];
#pragma unroll
          for (int w = 1; w < 8; ++w) {
            if (s_val[w] > bv || (s_val[w] == bv && s_tok[w] < bt)) {
              bv = s_val[w];
              bt = s_tok[w];
            }
          }
          ExchPair ep{V::to_bits(bv), bt};
          s_local[r] = ep;
          my_data[(slot * kWorld + rank) * kMaxRows + r] = ep;
        }
        __syncthreads();
      }
      if (tid == 0) {
        // XOR peer order for tiny 16B push (PIX first)
        for (int ph = 0; ph < 3; ++ph) {
          int d = rank ^ (ph + 1);
          int p = peer_index(rank, d);
          ExchPair* pd = reinterpret_cast<ExchPair*>(peers_data.p[p]) + (slot * kWorld + rank) * kMaxRows;
          for (int r = 0; r < rows; ++r) pd[r] = s_local[r];
        }
        __threadfence_system();
        for (int ph = 0; ph < 3; ++ph) {
          int d = rank ^ (ph + 1);
          int p = peer_index(rank, d);
          uint32_t* pf = reinterpret_cast<uint32_t*>(peers_flags.p[p]) + slot * kWorld + rank;
          st_rel_sys_u32(pf, seq);
        }
        for (int ph = 0; ph < 3; ++ph) {
          int d = rank ^ (ph + 1);
          const uint32_t* fl = my_flags + slot * kWorld + d;
          uint64_t spins = 0;
          while (ld_rlx_sys_u32(fl) != seq) {
            if (++spins == 400000000ULL) {
              atomicAdd(timeout_cnt, 1u);
              break;
            }
          }
        }
        fence_acq_sys();
        for (int r = 0; r < rows; ++r) {
          ExchPair ep0 = (0 == rank) ? s_local[r] : ldcg_exch(my_data + (slot * kWorld + 0) * kMaxRows + r);
          T bv = V::from_bits(ep0.key_bits);
          int64_t bt = ep0.tok;
#pragma unroll
          for (int src = 1; src < kWorld; ++src) {
            ExchPair ep = (src == rank) ? s_local[r] : ldcg_exch(my_data + (slot * kWorld + src) * kMaxRows + r);
            T cv = V::from_bits(ep.key_bits);
            int64_t ct = ep.tok;
            if (cv > bv || (cv == bv && ct < bt)) {
              bv = cv;
              bt = ct;
            }
          }
          prev_tok[r] = bt;
          if constexpr (TOK_I32) {
            reinterpret_cast<int32_t*>(draft_tokens_void)[(size_t)r * tokens_stride + step] = (int32_t)bt;
          } else {
            reinterpret_cast<int64_t*>(draft_tokens_void)[(size_t)r * tokens_stride + step] = bt;
          }
        }
        if (step == n_spec - 1) {
          ctrl[0] = seq;
          ctrl[1] = gen;
        }
        __threadfence();
        st_rel_gpu_u32(step_ready, gen);
      }
    } else if (step < n_spec - 1) {
      if (tid == 0) {
        while (ld_rlx_gpu_u32(step_ready) < gen) {}
        fence_acq_gpu();
      }
    }
    __syncthreads();
  }
}

// Non-greedy conditional push & scatter of all n_spec steps (zero-cost early exit when greedy!)
// Grid = (ctas_per_dest * 3), block = 256: strict 1-peer-at-a-time XOR phased push!
__global__ void markov_push_logits_all_cond_kernel(
    const uint4* __restrict__ local_staging,  // [kMaxK][kMaxRows][kMaxShard/8]
    const uint32_t* __restrict__ need_push,
    Peers3Ptr peers_logits,
    Peers3Ptr peers_flags,
    uint32_t* __restrict__ logits_ctrl,
    uint32_t* __restrict__ push_done,
    int rank, int n_spec, int rows, int shard_u4, int ctas_per_dest
) {
  if (need_push[0] == 0u) return;
  const uint32_t lseq = logits_ctrl[0] + 1u;
  const int lslot = (int)(lseq & (kLogitsSlots - 1));
  const int phase = blockIdx.x / ctas_per_dest;
  const int b = blockIdx.x - phase * ctas_per_dest;
  uint32_t* phase_cnt = push_done + lslot * 4;
  if (phase > 0) {
    if (threadIdx.x == 0) {
      while (ld_rlx_gpu_u32(phase_cnt + phase - 1) < (uint32_t)ctas_per_dest) {}
    }
    __syncthreads();
  }
  const size_t per_step_u4 = (size_t)rows * shard_u4;
  const size_t total_u4 = (size_t)n_spec * per_step_u4;
  const int tid = b * blockDim.x + threadIdx.x;
  const int stride = ctas_per_dest * blockDim.x;
  const int d = rank ^ (phase + 1);
  const int p = peer_index(rank, d);
  uint4* dst_rank = reinterpret_cast<uint4*>(peers_logits.p[p]) +
                    ((size_t)lslot * kWorld + rank) * kMaxK * kMaxRows * (kMaxShard / 8);
  for (size_t i = tid; i < total_u4; i += stride) {
    const int s = (int)(i / per_step_u4);
    const size_t rem = i - (size_t)s * per_step_u4;
    const int r = (int)(rem / shard_u4);
    const int c = (int)(rem - (size_t)r * shard_u4);
    const size_t off = ((size_t)s * kMaxRows + r) * (kMaxShard / 8) + c;
    dst_rank[off] = local_staging[off];
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    uint32_t arrived = atomicAdd(phase_cnt + phase, 1u);
    if (arrived == (uint32_t)(ctas_per_dest - 1)) {
      __threadfence_system();
      uint32_t* pf = reinterpret_cast<uint32_t*>(peers_flags.p[p]) +
                     ((lslot * kMaxK + (n_spec - 1)) * kWorld + rank);
      st_rel_sys_u32(pf, lseq);
      if (phase == 2) {
        phase_cnt[0] = 0u;
        phase_cnt[1] = 0u;
        phase_cnt[2] = 0u;
      }
    }
  }
}

__global__ void markov_wait_logits_flags_cond_kernel(
    const uint32_t* __restrict__ need_push,
    const uint32_t* __restrict__ my_flags,
    const uint32_t* __restrict__ logits_ctrl,
    uint32_t* __restrict__ timeout_cnt,
    int rank, int last_step
) {
  if (need_push != nullptr && need_push[0] == 0u) return;
  const uint32_t lseq = logits_ctrl[0] + 1u;
  const int lslot = (int)(lseq & (kLogitsSlots - 1));
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    for (int r = 0; r < kWorld; ++r) {
      if (r == rank) continue;
      const uint32_t* fl = my_flags + ((lslot * kMaxK + last_step) * kWorld + r);
      uint64_t spins = 0;
      while (ld_rlx_sys_u32(fl) != lseq) {
        if (++spins == 400000000ULL) {
          atomicAdd(timeout_cnt, 1u);
          break;
        }
      }
    }
    fence_acq_sys();
  }
}

__global__ void markov_scatter_logits_cond_kernel(
    const uint32_t* __restrict__ need_push,
    const uint4* __restrict__ local_staging,
    const uint4* __restrict__ my_logits,
    __nv_bfloat16* __restrict__ cache,
    int64_t cache_stride0, int64_t cache_stride1,
    const int64_t* __restrict__ idx_map, int64_t idx_stride,
    uint32_t* __restrict__ logits_ctrl,
    uint32_t* __restrict__ scatter_done,
    int rank, int rows, int n_spec, int shard, int vocab
) {
  if (need_push != nullptr && need_push[0] == 0u) return;
  const uint32_t lseq = logits_ctrl[0] + 1u;
  const int lslot = (int)(lseq & (kLogitsSlots - 1));
  const int bid = blockIdx.x;
  const int src_r = bid & 3;
  const int rs = bid >> 2;
  const int r = rs / n_spec;
  const int s = rs - r * n_spec;

  const int64_t req = idx_map[(size_t)r * idx_stride + s];
  if (req >= 0) {
    const int voff = src_r * shard;
    const int valid_cols = min(shard, max(0, vocab - voff));
    const int valid_u4 = valid_cols >> 3;
    const uint4* src_ptr = (src_r == rank)
        ? (local_staging + ((size_t)s * kMaxRows + r) * (kMaxShard / 8))
        : (my_logits + ((((size_t)lslot * kWorld + src_r) * kMaxK + s) * kMaxRows + r) * (kMaxShard / 8));
    uint4* dst_ptr = reinterpret_cast<uint4*>(cache + req * cache_stride0 + (int64_t)s * cache_stride1 + voff);
    for (int c = threadIdx.x; c < valid_u4; c += blockDim.x) {
      dst_ptr[c] = (src_r == rank) ? src_ptr[c] : __ldcg(src_ptr + c);
    }
    const int rem_start = valid_u4 << 3;
    if (rem_start < valid_cols) {
      const __nv_bfloat16* sb = reinterpret_cast<const __nv_bfloat16*>(src_ptr);
      __nv_bfloat16* db = cache + req * cache_stride0 + (int64_t)s * cache_stride1 + voff;
      for (int c = rem_start + threadIdx.x; c < valid_cols; c += blockDim.x) {
        db[c] = (src_r == rank) ? sb[c] : __ldcg(sb + c);
      }
    }
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    uint32_t arrived = atomicAdd(scatter_done, 1u);
    if (arrived == (uint32_t)(gridDim.x - 1)) {
      *scatter_done = 0u;
      logits_ctrl[0] = lseq;
    }
  }
}

// =================================================================================================
// 2. VOCAB-SHARDED GREEDY TARGET VERIFY (ZERO TARGET LM_HEAD ALLGATHER, 100% BIT-EXACT!)
// =================================================================================================
// Phase 1 + Phase 2 in ONE kernel launch (grid = (num_logits, kVerBlocks)):
//   kVerBlocks = 16 CTAs per logit row (16 * 256 = 4096 threads/row -> 8 elements/thread over 32320!).
//   Each CTA reduces 2048 bf16 cols -> local_max/local_arg; the VERY LAST CTA of the whole grid
//   reduces across the 16 blocks for all num_logits rows, pushes [num_logits, 16B] to 3 peers in
//   XOR order, waits for 3 peers, picks global tie_break_left argmax, and runs exact greedy
//   verification -> writes sampled[num_reqs, n_spec+1], num_sampled[num_reqs], num_rejected[num_reqs]!
constexpr int kVerBlocks = 16;

__global__ void __launch_bounds__(256) sharded_greedy_verify_kernel(
    const __nv_bfloat16* __restrict__ local_logits, int64_t logits_stride,
    const int32_t* __restrict__ input_ids,
    const void* __restrict__ positions_void, int pos_i64,
    const int64_t* __restrict__ logits_indices,
    const int32_t* __restrict__ cu_num_logits,
    const void* __restrict__ idx_mapping_void, int idx_i64,
    const void* __restrict__ expanded_idx_mapping_void, int exp_idx_i64,
    const int32_t* __restrict__ expanded_local_pos,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ prefill_len,   // UVA or device
    float* __restrict__ block_max,             // [kMaxVerifyRows, kVerBlocks]
    int64_t* __restrict__ block_arg,           // [kMaxVerifyRows, kVerBlocks]
    uint32_t* __restrict__ verify_done,        // [1]
    ExchPair* __restrict__ my_vdata,           // [kVerifySlots][4][kMaxVerifyRows]
    uint32_t* __restrict__ my_vflags,          // [kVerifySlots][4]
    Peers3Ptr peers_vdata,
    Peers3Ptr peers_vflags,
    uint32_t* __restrict__ vctrl,              // [4]
    uint32_t* __restrict__ timeout_cnt,
    int32_t* __restrict__ sampled, int64_t sampled_stride,
    int32_t* __restrict__ num_sampled_out,
    int32_t* __restrict__ num_rejected_out,
    int num_reqs, int num_logits, int voff, int vocab_local, int rank
) {
  __shared__ float s_val[8];
  __shared__ int64_t s_tok[8];
  __shared__ int s_is_last;

  const int row = blockIdx.x;
  const int blk = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;

  // Each CTA scans its contiguous slice of vocab_local (2048 elements/CTA for 32320)
  const int cols_per_blk = (vocab_local + kVerBlocks - 1) / kVerBlocks;
  const int c_begin = blk * cols_per_blk;
  const int c_end = min(vocab_local, c_begin + cols_per_blk);
  const __nv_bfloat16* row_ptr = local_logits + (size_t)row * logits_stride;

  float best_v = -__int_as_float(0x7f800000);
  int64_t best_t = 0x7fffffffffffffffLL;

  // Vectorized uint4 (8 bf16) scan where aligned!
  const int c_begin_u4 = (c_begin + 7) >> 3;
  const int c_end_u4 = c_end >> 3;
  // Prefix scalar
  for (int c = c_begin + tid; c < min(c_end, c_begin_u4 << 3); c += 256) {
    float v = __bfloat162float(row_ptr[c]);
    if (isnan(v)) v = -__int_as_float(0x7f800000);
    int64_t t = (int64_t)(voff + c);
    if (v > best_v || (v == best_v && t < best_t)) { best_v = v; best_t = t; }
  }
  // Main uint4 loop
  const uint4* row_u4 = reinterpret_cast<const uint4*>(row_ptr);
  for (int u = c_begin_u4 + tid; u < c_end_u4; u += 256) {
    const uint4 wv = __ldg(row_u4 + u);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    const int base_c = u << 3;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      float2 f = __bfloat1622float2(b2[p]);
      float v0 = isnan(f.x) ? -__int_as_float(0x7f800000) : f.x;
      int64_t t0 = (int64_t)(voff + base_c + 2 * p);
      if (v0 > best_v || (v0 == best_v && t0 < best_t)) { best_v = v0; best_t = t0; }
      float v1 = isnan(f.y) ? -__int_as_float(0x7f800000) : f.y;
      int64_t t1 = t0 + 1;
      if (v1 > best_v || (v1 == best_v && t1 < best_t)) { best_v = v1; best_t = t1; }
    }
  }
  // Suffix scalar
  const int c_suf = max(c_begin, c_end_u4 << 3);
  for (int c = c_suf + tid; c < c_end; c += 256) {
    float v = __bfloat162float(row_ptr[c]);
    if (isnan(v)) v = -__int_as_float(0x7f800000);
    int64_t t = (int64_t)(voff + c);
    if (v > best_v || (v == best_v && t < best_t)) { best_v = v; best_t = t; }
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_down_sync(0xffffffffu, best_v, off);
    int64_t ot = __shfl_down_sync(0xffffffffu, best_t, off);
    if (ov > best_v || (ov == best_v && ot < best_t)) { best_v = ov; best_t = ot; }
  }
  if (lane == 0) { s_val[warp] = best_v; s_tok[warp] = best_t; }
  __syncthreads();
  if (tid == 0) {
    float bv = s_val[0]; int64_t bt = s_tok[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
      if (s_val[w] > bv || (s_val[w] == bv && s_tok[w] < bt)) { bv = s_val[w]; bt = s_tok[w]; }
    }
    block_max[row * kVerBlocks + blk] = bv;
    block_arg[row * kVerBlocks + blk] = bt;
  }

  __threadfence();
  __syncthreads();
  const uint32_t total_ctas = (uint32_t)(num_logits * kVerBlocks);
  if (tid == 0) {
    uint32_t arrived = atomicAdd(verify_done, 1u);
    s_is_last = (arrived == total_ctas - 1u) ? 1 : 0;
    if (s_is_last) *verify_done = 0u;
  }
  __syncthreads();
  if (!s_is_last) return;

  // Last CTA of the grid: reduce 16 blocks per row (warp r or thread r handles row r!), exchange, and verify!
  const uint32_t vseq = vctrl[0] + 1u;
  const int vslot = (int)(vseq & (kVerifySlots - 1));
  __shared__ ExchPair s_rows[kMaxVerifyRows];
  __shared__ int32_t s_target_argmax[kMaxVerifyRows];
  __shared__ int32_t s_draft_sampled[kMaxVerifyRows];

  // Each thread tid < num_logits reduces the 16 blocks of row tid AND computes draft_sampled[tid]!
  if (tid < num_logits) {
    float bv = -__int_as_float(0x7f800000);
    int64_t bt = 0x7fffffffffffffffLL;
#pragma unroll
    for (int b = 0; b < kVerBlocks; ++b) {
      float cv = __ldcg(block_max + tid * kVerBlocks + b);
      int64_t ct = __ldcg(block_arg + tid * kVerBlocks + b);
      if (cv > bv || (cv == bv && ct < bt)) { bv = cv; bt = ct; }
    }
    ExchPair ep{(uint64_t)(uint32_t)__float_as_int(bv), bt};
    s_rows[tid] = ep;
    my_vdata[(vslot * kWorld + rank) * kMaxVerifyRows + tid] = ep;

    // Exact gather_draft_sampled logic
    int64_t tok_idx = logits_indices[tid];
    int32_t tok_id = input_ids[tok_idx];
    int64_t pos = pos_i64
        ? reinterpret_cast<const int64_t*>(positions_void)[tok_idx]
        : (int64_t)reinterpret_cast<const int32_t*>(positions_void)[tok_idx];
    int64_t req_st = exp_idx_i64
        ? reinterpret_cast<const int64_t*>(expanded_idx_mapping_void)[tid]
        : (int64_t)reinterpret_cast<const int32_t*>(expanded_idx_mapping_void)[tid];
    int64_t loc_pos = (int64_t)expanded_local_pos[tid];
    int64_t pf_len = (int64_t)prefill_len[req_st];
    bool is_placeholder = (loc_pos > 0) && (pos - loc_pos < pf_len);
    s_draft_sampled[tid] = is_placeholder ? -1 : tok_id;
  }
  __syncthreads();

  // Parallel P2P push of s_rows[0..num_logits-1] in XOR peer order (3 phases, 1 peer at a time)
  for (int ph = 0; ph < 3; ++ph) {
    int d = rank ^ (ph + 1);
    int p = peer_index(rank, d);
    ExchPair* pd = reinterpret_cast<ExchPair*>(peers_vdata.p[p]) + (vslot * kWorld + rank) * kMaxVerifyRows;
    if (tid < num_logits) pd[tid] = s_rows[tid];
    __syncthreads();
  }
  __threadfence_system();
  __syncthreads();
  if (tid < 3) {
    int d = rank ^ (tid + 1);
    int p = peer_index(rank, d);
    uint32_t* pf = reinterpret_cast<uint32_t*>(peers_vflags.p[p]) + vslot * kWorld + rank;
    st_rel_sys_u32(pf, vseq);
  }
  if (tid < 3) {
    int d = rank ^ (tid + 1);
    const uint32_t* fl = my_vflags + vslot * kWorld + d;
    uint64_t spins = 0;
    while (ld_rlx_sys_u32(fl) != vseq) {
      if (++spins == 400000000ULL) {
        atomicAdd(timeout_cnt, 1u);
        break;
      }
    }
    fence_acq_sys();
  }
  __syncthreads();
  __threadfence();

  // Global argmax across ranks 0..3 with exact tie_break_left=True
  if (tid < num_logits) {
    ExchPair ep0 = (0 == rank) ? s_rows[tid] : ldcg_exch(my_vdata + (vslot * kWorld + 0) * kMaxVerifyRows + tid);
    float bv = __int_as_float((int)(uint32_t)ep0.key_bits);
    int64_t bt = ep0.tok;
#pragma unroll
    for (int src = 1; src < kWorld; ++src) {
      ExchPair ep = (src == rank) ? s_rows[tid] : ldcg_exch(my_vdata + (vslot * kWorld + src) * kMaxVerifyRows + tid);
      float cv = __int_as_float((int)(uint32_t)ep.key_bits);
      int64_t ct = ep.tok;
      if (cv > bv || (cv == bv && ct < bt)) { bv = cv; bt = ct; }
    }
    s_target_argmax[tid] = (int32_t)bt;
  }
  __syncthreads();

  // Per-request exact greedy verification + finalization (matches _rejection_kernel + _resample_kernel + get_num_sampled_and_rejected)
  if (tid < num_reqs) {
    int r = tid;
    int start = cu_num_logits[r];
    int end = cu_num_logits[r + 1];
    int n_log = end - start;
    if (n_log <= 0) {
      num_sampled_out[r] = 0;
      num_rejected_out[r] = 0;
    } else {
      int n_draft = n_log - 1;
      int rejected_step = n_draft;
      for (int i = 0; i < n_draft; ++i) {
        int32_t t_tok = s_target_argmax[start + i];
        int32_t d_tok = s_draft_sampled[start + i + 1];
        sampled[(size_t)r * sampled_stride + i] = t_tok;
        if (d_tok < 0 || t_tok != d_tok) {
          rejected_step = i;
          break;
        }
      }
      if (rejected_step == n_draft) {
        sampled[(size_t)r * sampled_stride + n_draft] = s_target_argmax[start + n_draft];
      }
      int32_t raw_ns = rejected_step + 1;
      int64_t req_st = idx_i64
          ? reinterpret_cast<const int64_t*>(idx_mapping_void)[r]
          : (int64_t)reinterpret_cast<const int32_t*>(idx_mapping_void)[r];
      bool is_chunked = (seq_lens[r] < prefill_len[req_st]);
      num_sampled_out[r] = is_chunked ? 0 : raw_ns;
      num_rejected_out[r] = is_chunked ? 0 : (n_log - raw_ns);
    }
  }
  if (tid == 0) {
    vctrl[0] = vseq;
  }
}

// =================================================================================================
// 3. LEGACY PER-STEP KERNELS (kept as fallback when VLLM_MOET_SHARDED_MARKOV_PERSISTENT=0)
// =================================================================================================
template <bool FP64, bool TOK_I32>
__global__ void markov_reduce_exchange_kernel(
    const typename ValType<FP64>::T* __restrict__ local_max,
    const int64_t* __restrict__ local_arg,
    int64_t* __restrict__ prev_tok_out,
    void* __restrict__ draft_tokens_void,
    int tokens_stride, int step, int rows, int nb, int rank,
    ExchPair* __restrict__ my_data, uint32_t* __restrict__ my_flags,
    Peers3Ptr peers_data, Peers3Ptr peers_flags,
    uint32_t* __restrict__ ctrl, uint32_t* __restrict__ timeout_cnt
) {
  using V = ValType<FP64>;
  using T = typename V::T;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ T s_val[4];
  __shared__ int64_t s_tok[4];
  __shared__ ExchPair s_local[kMaxRows];

  const uint32_t seq = ctrl[0] + 1u;
  const int slot = (int)(seq & (kExchSlots - 1));
  for (int r = 0; r < rows; ++r) {
    T v = V::neg_inf();
    int64_t tok = 0x7fffffffffffffffLL;
    for (int idx = tid; idx < nb; idx += 128) {
      T cand = V::sanitize(local_max[r * nb + idx]);
      int64_t ct = local_arg[r * nb + idx];
      if (cand > v || (cand == v && ct < tok)) { v = cand; tok = ct; }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      uint64_t ob = __shfl_down_sync(0xffffffffu, V::to_bits(v), off);
      T ov = V::from_bits(ob);
      int64_t ot = __shfl_down_sync(0xffffffffu, tok, off);
      if (ov > v || (ov == v && ot < tok)) { v = ov; tok = ot; }
    }
    if (lane == 0) { s_val[warp] = v; s_tok[warp] = tok; }
    __syncthreads();
    if (tid == 0) {
      T bv = s_val[0]; int64_t bt = s_tok[0];
#pragma unroll
      for (int w = 1; w < 4; ++w) {
        if (s_val[w] > bv || (s_val[w] == bv && s_tok[w] < bt)) { bv = s_val[w]; bt = s_tok[w]; }
      }
      ExchPair ep{V::to_bits(bv), bt};
      s_local[r] = ep;
      my_data[(slot * kWorld + rank) * kMaxRows + r] = ep;
    }
    __syncthreads();
  }
  if (tid == 0) {
    for (int ph = 0; ph < 3; ++ph) {
      int p = peer_index(rank, rank ^ (ph + 1));
      ExchPair* pd = reinterpret_cast<ExchPair*>(peers_data.p[p]) + (slot * kWorld + rank) * kMaxRows;
      for (int r = 0; r < rows; ++r) pd[r] = s_local[r];
    }
    __threadfence_system();
    for (int ph = 0; ph < 3; ++ph) {
      int p = peer_index(rank, rank ^ (ph + 1));
      uint32_t* pf = reinterpret_cast<uint32_t*>(peers_flags.p[p]) + slot * kWorld + rank;
      st_rel_sys_u32(pf, seq);
    }
    for (int ph = 0; ph < 3; ++ph) {
      const uint32_t* fl = my_flags + slot * kWorld + (rank ^ (ph + 1));
      uint64_t spins = 0;
      while (ld_rlx_sys_u32(fl) != seq) {
        if (++spins == 400000000ULL) { atomicAdd(timeout_cnt, 1u); break; }
      }
    }
    fence_acq_sys();
    for (int r = 0; r < rows; ++r) {
      ExchPair ep0 = (0 == rank) ? s_local[r] : ldcg_exch(my_data + (slot * kWorld + 0) * kMaxRows + r);
      T bv = V::from_bits(ep0.key_bits); int64_t bt = ep0.tok;
#pragma unroll
      for (int src = 1; src < kWorld; ++src) {
        ExchPair ep = (src == rank) ? s_local[r] : ldcg_exch(my_data + (slot * kWorld + src) * kMaxRows + r);
        T cv = V::from_bits(ep.key_bits); int64_t ct = ep.tok;
        if (cv > bv || (cv == bv && ct < bt)) { bv = cv; bt = ct; }
      }
      prev_tok_out[r] = bt;
      if constexpr (TOK_I32) reinterpret_cast<int32_t*>(draft_tokens_void)[(size_t)r * tokens_stride + step] = (int32_t)bt;
      else reinterpret_cast<int64_t*>(draft_tokens_void)[(size_t)r * tokens_stride + step] = bt;
    }
    ctrl[0] = seq;
  }
}

__global__ void markov_push_logits_step_kernel(
    const uint4* __restrict__ local_staging, Peers3Ptr peers_logits, Peers3Ptr peers_flags,
    uint32_t* __restrict__ logits_ctrl, uint32_t* __restrict__ push_done,
    int rank, int step, int rows, int shard_u4
) {
  const uint32_t lseq = logits_ctrl[0] + 1u;
  const int lslot = (int)(lseq & (kLogitsSlots - 1));
  const size_t total_u4 = (size_t)rows * shard_u4;
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  const uint4* src_base = local_staging + (size_t)step * kMaxRows * (kMaxShard / 8);

  for (int phase = 0; phase < 3; ++phase) {
    const int p = peer_index(rank, rank ^ (phase + 1));
    uint4* dst_base = reinterpret_cast<uint4*>(peers_logits.p[p]) +
                      ((((size_t)lslot * kWorld + rank) * kMaxK + step) * kMaxRows) * (kMaxShard / 8);
    for (size_t i = tid; i < total_u4; i += stride) {
      const int r = (int)(i / shard_u4);
      const int c = (int)(i - (size_t)r * shard_u4);
      const size_t off = (size_t)r * (kMaxShard / 8) + c;
      dst_base[off] = src_base[off];
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    uint32_t arrived = atomicAdd(push_done + lslot * kMaxK + step, 1u);
    if (arrived == (uint32_t)(gridDim.x - 1)) {
      push_done[lslot * kMaxK + step] = 0u;
      for (int p = 0; p < 3; ++p) {
        uint32_t* pf = reinterpret_cast<uint32_t*>(peers_flags.p[p]) +
                       ((lslot * kMaxK + step) * kWorld + rank);
        st_rel_sys_u32(pf, lseq);
      }
    }
  }
}

uint64_t alloc_shared(int64_t nbytes) {
  void* ptr = nullptr;
  TORCH_CHECK(cudaMalloc(&ptr, (size_t)nbytes) == cudaSuccess, "cudaMalloc failed");
  TORCH_CHECK(cudaMemset(ptr, 0, (size_t)nbytes) == cudaSuccess, "cudaMemset failed");
  return reinterpret_cast<uint64_t>(ptr);
}

py::bytes ipc_handle(uint64_t ptr) {
  cudaIpcMemHandle_t h;
  TORCH_CHECK(cudaIpcGetMemHandle(&h, reinterpret_cast<void*>(ptr)) == cudaSuccess, "cudaIpcGetMemHandle failed");
  return py::bytes(reinterpret_cast<const char*>(&h), sizeof(h));
}

uint64_t ipc_open(const std::string& raw) {
  TORCH_CHECK(raw.size() == sizeof(cudaIpcMemHandle_t), "bad IPC handle size");
  cudaIpcMemHandle_t h;
  memcpy(&h, raw.data(), sizeof(h));
  void* ptr = nullptr;
  TORCH_CHECK(cudaIpcOpenMemHandle(&ptr, h, cudaIpcMemLazyEnablePeerAccess) == cudaSuccess, "cudaIpcOpenMemHandle failed");
  return reinterpret_cast<uint64_t>(ptr);
}

void run_persistent_markov(
    torch::Tensor input_ids, torch::Tensor anchor_idx, torch::Tensor w1, torch::Tensor w2_t,
    torch::Tensor base_shard, torch::Tensor local_staging, torch::Tensor idx_map, torch::Tensor sample_pos,
    torch::Tensor temperature, torch::Tensor seeds, torch::Tensor local_max, torch::Tensor local_arg,
    torch::Tensor prev_tok, torch::Tensor draft_tokens, torch::Tensor block_done, torch::Tensor step_ready,
    torch::Tensor need_logits_push,
    uint64_t my_data, uint64_t my_flags, std::vector<uint64_t> pd_v, std::vector<uint64_t> pf_v,
    uint64_t my_logits, uint64_t my_lflags, std::vector<uint64_t> pl_v, std::vector<uint64_t> plf_v,
    torch::Tensor cache, torch::Tensor exch_ctrl, torch::Tensor logits_ctrl,
    torch::Tensor push_done, torch::Tensor scatter_done, torch::Tensor timeout_cnt,
    int rows, int n_spec, int voff, int vocab_local, int shard, int vocab, int rank,
    bool use_fp64, bool force_store_logits
) {
  Peers3Ptr pd{{pd_v[0], pd_v[1], pd_v[2]}};
  Peers3Ptr pf{{pf_v[0], pf_v[1], pf_v[2]}};
  Peers3Ptr pl{{pl_v[0], pl_v[1], pl_v[2]}};
  Peers3Ptr plf{{plf_v[0], plf_v[1], plf_v[2]}};
  auto stream = c10::cuda::getCurrentCUDAStream();
  int nb = (vocab_local + kBlock - 1) / kBlock;
  bool tok_i32 = (draft_tokens.scalar_type() == torch::kInt32);
  bool anchor_i64 = (anchor_idx.scalar_type() == torch::kInt64);
  bool pos_i64 = (sample_pos.scalar_type() == torch::kInt64);
  TORCH_CHECK(tok_i32 || draft_tokens.scalar_type() == torch::kInt64, "draft_tokens must be int32 or int64");
  TORCH_CHECK(anchor_i64 || anchor_idx.scalar_type() == torch::kInt32, "anchor_idx must be int32 or int64");
  TORCH_CHECK(pos_i64 || sample_pos.scalar_type() == torch::kInt32, "sample_pos must be int32 or int64");

#define LAUNCH_PERS(FP, I32) \
  markov_persistent_kernel<FP, I32><<<nb, kBlock, 0, stream>>>( \
      input_ids.data_ptr<int32_t>(), anchor_idx.data_ptr(), anchor_i64 ? 1 : 0, \
      (const __nv_bfloat16*)w1.data_ptr(), (const uint4*)w2_t.data_ptr(), \
      (const __nv_bfloat16*)base_shard.data_ptr(), (int64_t)base_shard.stride(0), (int64_t)base_shard.stride(1), \
      (__nv_bfloat16*)local_staging.data_ptr(), idx_map.data_ptr<int64_t>(), (int64_t)idx_map.stride(0), \
      sample_pos.data_ptr(), (int64_t)sample_pos.stride(0), pos_i64 ? 1 : 0, \
      temperature.data_ptr<float>(), seeds.data_ptr<int64_t>(), \
      local_max.data_ptr<typename ValType<FP>::T>(), local_arg.data_ptr<int64_t>(), \
      prev_tok.data_ptr<int64_t>(), draft_tokens.data_ptr(), (int)draft_tokens.stride(0), \
      (uint32_t*)block_done.data_ptr<int32_t>(), (uint32_t*)step_ready.data_ptr<int32_t>(), \
      (uint32_t*)need_logits_push.data_ptr<int32_t>(), \
      (ExchPair*)my_data, (uint32_t*)my_flags, pd, pf, \
      (uint32_t*)exch_ctrl.data_ptr<int32_t>(), (uint32_t*)timeout_cnt.data_ptr<int32_t>(), \
      rows, n_spec, voff, vocab_local, shard, nb, rank, force_store_logits ? 1 : 0)

  if (use_fp64) {
    if (tok_i32) LAUNCH_PERS(true, true); else LAUNCH_PERS(true, false);
  } else {
    if (tok_i32) LAUNCH_PERS(false, true); else LAUNCH_PERS(false, false);
  }
#undef LAUNCH_PERS

  // Conditional logits push + wait + scatter (instant no-op on GPU when all requests are greedy!)
  constexpr int kPushCtas = 16;
  markov_push_logits_all_cond_kernel<<<kPushCtas * 3, 256, 0, stream>>>(
      (const uint4*)local_staging.data_ptr(), (const uint32_t*)need_logits_push.data_ptr<int32_t>(),
      pl, plf, (uint32_t*)logits_ctrl.data_ptr<int32_t>(), (uint32_t*)push_done.data_ptr<int32_t>(),
      rank, n_spec, rows, shard >> 3, kPushCtas);
  markov_wait_logits_flags_cond_kernel<<<1, 32, 0, stream>>>(
      (const uint32_t*)need_logits_push.data_ptr<int32_t>(), (const uint32_t*)my_lflags,
      (const uint32_t*)logits_ctrl.data_ptr<int32_t>(), (uint32_t*)timeout_cnt.data_ptr<int32_t>(),
      rank, n_spec - 1);
  markov_scatter_logits_cond_kernel<<<rows * n_spec * kWorld, 256, 0, stream>>>(
      (const uint32_t*)need_logits_push.data_ptr<int32_t>(),
      (const uint4*)local_staging.data_ptr(), (const uint4*)my_logits,
      (__nv_bfloat16*)cache.data_ptr(), (int64_t)cache.stride(0), (int64_t)cache.stride(1),
      idx_map.data_ptr<int64_t>(), (int64_t)idx_map.stride(0),
      (uint32_t*)logits_ctrl.data_ptr<int32_t>(), (uint32_t*)scatter_done.data_ptr<int32_t>(),
      rank, rows, n_spec, shard, vocab);
}

void sharded_greedy_verify(
    torch::Tensor local_logits, torch::Tensor input_ids, torch::Tensor positions,
    torch::Tensor logits_indices, torch::Tensor cu_num_logits, torch::Tensor idx_mapping,
    torch::Tensor expanded_idx_mapping, torch::Tensor expanded_local_pos,
    torch::Tensor seq_lens, torch::Tensor prefill_len,
    torch::Tensor block_max, torch::Tensor block_arg, torch::Tensor verify_done,
    uint64_t my_vdata, uint64_t my_vflags, std::vector<uint64_t> pvd_v, std::vector<uint64_t> pvf_v,
    torch::Tensor vctrl, torch::Tensor timeout_cnt,
    torch::Tensor sampled, torch::Tensor num_sampled_out, torch::Tensor num_rejected_out,
    int num_reqs, int num_logits, int voff, int vocab_local, int rank
) {
  Peers3Ptr pvd{{pvd_v[0], pvd_v[1], pvd_v[2]}};
  Peers3Ptr pvf{{pvf_v[0], pvf_v[1], pvf_v[2]}};
  auto stream = c10::cuda::getCurrentCUDAStream();
  TORCH_CHECK(num_logits <= kMaxVerifyRows && num_reqs <= kMaxVerifyRows, "verify rows cap exceeded");
  bool pos_i64 = (positions.scalar_type() == torch::kInt64);
  bool idx_i64 = (idx_mapping.scalar_type() == torch::kInt64);
  bool exp_idx_i64 = (expanded_idx_mapping.scalar_type() == torch::kInt64);
  TORCH_CHECK(pos_i64 || positions.scalar_type() == torch::kInt32, "positions must be int32 or int64");
  TORCH_CHECK(idx_i64 || idx_mapping.scalar_type() == torch::kInt32, "idx_mapping must be int32 or int64");
  TORCH_CHECK(exp_idx_i64 || expanded_idx_mapping.scalar_type() == torch::kInt32, "expanded_idx_mapping must be int32 or int64");
  sharded_greedy_verify_kernel<<<dim3(num_logits, kVerBlocks), 256, 0, stream>>>(
      (const __nv_bfloat16*)local_logits.data_ptr(), (int64_t)local_logits.stride(0),
      input_ids.data_ptr<int32_t>(), positions.data_ptr(), pos_i64 ? 1 : 0, logits_indices.data_ptr<int64_t>(),
      cu_num_logits.data_ptr<int32_t>(), idx_mapping.data_ptr(), idx_i64 ? 1 : 0,
      expanded_idx_mapping.data_ptr(), exp_idx_i64 ? 1 : 0, expanded_local_pos.data_ptr<int32_t>(),
      seq_lens.data_ptr<int32_t>(), prefill_len.data_ptr<int32_t>(),
      block_max.data_ptr<float>(), block_arg.data_ptr<int64_t>(),
      (uint32_t*)verify_done.data_ptr<int32_t>(),
      (ExchPair*)my_vdata, (uint32_t*)my_vflags, pvd, pvf,
      (uint32_t*)vctrl.data_ptr<int32_t>(), (uint32_t*)timeout_cnt.data_ptr<int32_t>(),
      sampled.data_ptr<int32_t>(), (int64_t)sampled.stride(0),
      num_sampled_out.data_ptr<int32_t>(), num_rejected_out.data_ptr<int32_t>(),
      num_reqs, num_logits, voff, vocab_local, rank);
}

void reduce_exchange(
    torch::Tensor local_max, torch::Tensor local_arg, torch::Tensor prev_tok_out,
    torch::Tensor draft_tokens, int step, int rows, int nb, int rank, bool use_fp64,
    uint64_t my_data, uint64_t my_flags, std::vector<uint64_t> pd_v, std::vector<uint64_t> pf_v,
    torch::Tensor ctrl, torch::Tensor timeout_cnt
) {
  Peers3Ptr pd{{pd_v[0], pd_v[1], pd_v[2]}};
  Peers3Ptr pf{{pf_v[0], pf_v[1], pf_v[2]}};
  auto stream = c10::cuda::getCurrentCUDAStream();
  bool tok_i32 = (draft_tokens.scalar_type() == torch::kInt32);
  if (use_fp64) {
    if (tok_i32) markov_reduce_exchange_kernel<true, true><<<1, 128, 0, stream>>>(local_max.data_ptr<double>(), local_arg.data_ptr<int64_t>(), prev_tok_out.data_ptr<int64_t>(), draft_tokens.data_ptr(), (int)draft_tokens.stride(0), step, rows, nb, rank, (ExchPair*)my_data, (uint32_t*)my_flags, pd, pf, (uint32_t*)ctrl.data_ptr<int32_t>(), (uint32_t*)timeout_cnt.data_ptr<int32_t>());
    else markov_reduce_exchange_kernel<true, false><<<1, 128, 0, stream>>>(local_max.data_ptr<double>(), local_arg.data_ptr<int64_t>(), prev_tok_out.data_ptr<int64_t>(), draft_tokens.data_ptr(), (int)draft_tokens.stride(0), step, rows, nb, rank, (ExchPair*)my_data, (uint32_t*)my_flags, pd, pf, (uint32_t*)ctrl.data_ptr<int32_t>(), (uint32_t*)timeout_cnt.data_ptr<int32_t>());
  } else {
    if (tok_i32) markov_reduce_exchange_kernel<false, true><<<1, 128, 0, stream>>>(local_max.data_ptr<float>(), local_arg.data_ptr<int64_t>(), prev_tok_out.data_ptr<int64_t>(), draft_tokens.data_ptr(), (int)draft_tokens.stride(0), step, rows, nb, rank, (ExchPair*)my_data, (uint32_t*)my_flags, pd, pf, (uint32_t*)ctrl.data_ptr<int32_t>(), (uint32_t*)timeout_cnt.data_ptr<int32_t>());
    else markov_reduce_exchange_kernel<false, false><<<1, 128, 0, stream>>>(local_max.data_ptr<float>(), local_arg.data_ptr<int64_t>(), prev_tok_out.data_ptr<int64_t>(), draft_tokens.data_ptr(), (int)draft_tokens.stride(0), step, rows, nb, rank, (ExchPair*)my_data, (uint32_t*)my_flags, pd, pf, (uint32_t*)ctrl.data_ptr<int32_t>(), (uint32_t*)timeout_cnt.data_ptr<int32_t>());
  }
}

void push_logits_step(
    torch::Tensor local_staging, std::vector<uint64_t> pl_v, std::vector<uint64_t> pf_v,
    torch::Tensor logits_ctrl, torch::Tensor push_done, int rank, int step, int rows, int shard
) {
  Peers3Ptr pl{{pl_v[0], pl_v[1], pl_v[2]}};
  Peers3Ptr pf{{pf_v[0], pf_v[1], pf_v[2]}};
  markov_push_logits_step_kernel<<<16, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
      (const uint4*)local_staging.data_ptr(), pl, pf,
      (uint32_t*)logits_ctrl.data_ptr<int32_t>(), (uint32_t*)push_done.data_ptr<int32_t>(),
      rank, step, rows, shard >> 3);
}

void scatter_logits(
    torch::Tensor local_staging, uint64_t my_logits, uint64_t my_flags,
    torch::Tensor cache, torch::Tensor idx_map, torch::Tensor logits_ctrl,
    torch::Tensor scatter_done, torch::Tensor timeout_cnt,
    int rank, int rows, int n_spec, int shard, int vocab
) {
  auto stream = c10::cuda::getCurrentCUDAStream();
  markov_wait_logits_flags_cond_kernel<<<1, 32, 0, stream>>>(
      nullptr, (const uint32_t*)my_flags, (const uint32_t*)logits_ctrl.data_ptr<int32_t>(),
      (uint32_t*)timeout_cnt.data_ptr<int32_t>(), rank, n_spec - 1);
  markov_scatter_logits_cond_kernel<<<rows * n_spec * kWorld, 256, 0, stream>>>(
      nullptr, (const uint4*)local_staging.data_ptr(), (const uint4*)my_logits,
      (__nv_bfloat16*)cache.data_ptr(), (int64_t)cache.stride(0), (int64_t)cache.stride(1),
      idx_map.data_ptr<int64_t>(), (int64_t)idx_map.stride(0),
      (uint32_t*)logits_ctrl.data_ptr<int32_t>(), (uint32_t*)scatter_done.data_ptr<int32_t>(),
      rank, rows, n_spec, shard, vocab);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("alloc_shared", &alloc_shared);
  m.def("ipc_handle", &ipc_handle);
  m.def("ipc_open", &ipc_open);
  m.def("run_persistent_markov", &run_persistent_markov);
  m.def("sharded_greedy_verify", &sharded_greedy_verify);
  m.def("reduce_exchange", &reduce_exchange);
  m.def("push_logits_step", &push_logits_step);
  m.def("scatter_logits", &scatter_logits);
}
