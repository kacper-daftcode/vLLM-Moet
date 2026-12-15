// vllm-moet sm_120: Skew-Tolerant Chunked Ring Copy-Engine Collectives (ce_comm_v2) for PREFILL_PIPE=2!
//
// Modes (live-switchable via /dev/shm/vllm_moet_ab.json "PREFILL_PIPE_CE_COMM_V2"):
//   0 = NCCL baseline
//   1 = V2_ring_K4  (True chunked ring K=4, r -> ring_next ONLY, 16 CTA high-prio add2, RS + 0-SM AG)
//   2 = V2_ring_K8  (True chunked ring K=8, r -> ring_next ONLY, 16 CTA high-prio add2, RS + 0-SM AG)
//   3 = V2_synced   (CE entry-barrier synced direct 1-to-3, 64 CTA high-prio reduce, RS + 0-SM AG)
//   4 = HYBRID      (NCCL RS + V2_ring_K4 0-SM Ring AG ONLY)
//   5 = V2_ring_K2  (True chunked ring K=2, r -> ring_next ONLY, 16 CTA high-prio add2, RS + 0-SM AG)
//
// Cross-mode safety: ALL modes signal peer_rs_done and peer_ag_consumed to ALL 3 peers (4-B CE DMA, <0.2 us)
// so live mode switches between requests NEVER mismatch reuse counters!
//
// One-PCIe-Aperture-Egress Law (SM120 guardrail):
//   Copy Engine (CE) is NOT immune to multi-aperture PCIe egress collapse: concurrent CE(peerA) +
//   SM/TMA(peerB) collapses BOTH CE (56.5 -> 3.92 GB/s, 14.4x) and SM to 7.84-10.69 GB/s, and
//   concurrent BAR1 + Host-Pinned SysMem collapses 12x-18x (2.83-4.47 GB/s; whereas same-peer
//   CE+SM reaches 53.59 GB/s). Never overlap HYBRID=4 (V2_ring_K4 CE AG) or V2_ring_K* CE streams
//   with SM P2P writes to a different peer or GPU-direct stores to Host-DDR5. For asymmetric 3-GPU
//   {x8, x16, x16} Gen5 topologies use AsymAltCycle (30.95 CE / 30.11 STG / 28.85 TMA GB/s BusBW);
//   when co-executing SM/TMA P2P with Cold-GDDR7 decode, isolate via CUDA 13.2 Green Contexts
//   (180+8 SMs: 1,898.4 + 100.04 GB/s, Pareto-dominating CE P2P in both compute and P2P).
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

namespace {

constexpr int kWorld = 4;
constexpr int kGroups = 2;
constexpr int kPar = 2;
constexpr int kPhases = kWorld - 1;
constexpr int kSlots = 6;       // 0 = RS, 1..4 = AG, 5 = idx
constexpr int kMaxChunks = 32;
constexpr int kLineBytes = 128;

#define CK(x) do { cudaError_t e_ = (x); TORCH_CHECK(e_ == cudaSuccess, "[ce_comm_v2] CUDA error ", #x, ": ", cudaGetErrorString(e_)); } while (0)

using CuWaitVal32V2Fn = CUresult (*)(CUstream, CUdeviceptr, cuuint32_t, unsigned int);
using CuWriteVal32V2Fn = CUresult (*)(CUstream, CUdeviceptr, cuuint32_t, unsigned int);

static void* cuda_driver() {
  static void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
  return h;
}
static CuWaitVal32V2Fn fn_wait32() {
  static CuWaitVal32V2Fn f = []() {
    void* h = cuda_driver();
    return h ? reinterpret_cast<CuWaitVal32V2Fn>(dlsym(h, "cuStreamWaitValue32_v2")) : nullptr;
  }();
  return f;
}
static CuWriteVal32V2Fn fn_write32() {
  static CuWriteVal32V2Fn f = []() {
    void* h = cuda_driver();
    return h ? reinterpret_cast<CuWriteVal32V2Fn>(dlsym(h, "cuStreamWriteValue32_v2")) : nullptr;
  }();
  return f;
}

#ifndef CU_STREAM_WAIT_VALUE_FLUSH
#define CU_STREAM_WAIT_VALUE_FLUSH 0x40000000u
#endif

struct Layout {
  size_t rx_flag;          // [g][par][slot][src] x 128B
  size_t rx_ring_flag;     // [g][par][slot][step 0..2][chunk 0..kMaxChunks-1] x 128B
  size_t ready_flag;       // [g][par][slot][src] x 128B
  size_t tx_word;          // [g][par][slot] x 128B
  size_t peer_rs_done;     // [g][peer] x 128B
  size_t peer_ag_consumed; // [g][peer] x 128B
  size_t tx_done_word;     // [g][par] x 128B
  size_t tx_rs_done_word;  // [g][par] x 128B
  size_t cnt;              // [g][par] x 128B
  size_t slots;            // [g][par][src 0..3] x slot_bytes (0 in ag_only mode)
  size_t arena;            // [g][n_par] x arena_bytes
  size_t slot_bytes, arena_bytes, total;
  int n_par;               // 1 in ag_only (HYBRID) mode, kPar (2) when RS slots are allocated
};

inline size_t off_rx_flag(const Layout& L, int g, int par, int slot, int src) {
  return L.rx_flag + ((((size_t)g * kPar + par) * kSlots + slot) * kWorld + src) * kLineBytes;
}
inline size_t off_rx_ring_flag(const Layout& L, int g, int par, int slot, int step, int chunk) {
  return L.rx_ring_flag + (((((size_t)g * kPar + par) * kSlots + slot) * kPhases + step) * kMaxChunks + chunk) * kLineBytes;
}
inline size_t off_ready_flag(const Layout& L, int g, int par, int slot, int src) {
  return L.ready_flag + ((((size_t)g * kPar + par) * kSlots + slot) * kWorld + src) * kLineBytes;
}
inline size_t off_tx_word(const Layout& L, int g, int par, int slot) {
  return L.tx_word + (((size_t)g * kPar + par) * kSlots + slot) * kLineBytes;
}
inline size_t off_peer_rs_done(const Layout& L, int g, int peer) {
  return L.peer_rs_done + ((size_t)g * kWorld + peer) * kLineBytes;
}
inline size_t off_peer_ag_consumed(const Layout& L, int g, int peer) {
  return L.peer_ag_consumed + ((size_t)g * kWorld + peer) * kLineBytes;
}
inline size_t off_tx_done_word(const Layout& L, int g, int par) {
  return L.tx_done_word + ((size_t)g * kPar + par) * kLineBytes;
}
inline size_t off_tx_rs_done_word(const Layout& L, int g, int par) {
  return L.tx_rs_done_word + ((size_t)g * kPar + par) * kLineBytes;
}
inline size_t off_cnt(const Layout& L, int g, int par) {
  return L.cnt + ((size_t)g * kPar + par) * kLineBytes;
}
inline size_t off_slot(const Layout& L, int g, int par, int idx) {
  return L.slots + (((size_t)g * kPar + par) * kWorld + idx) * L.slot_bytes;
}
inline size_t off_ring_tx_local(const Layout& L, int g, int par, int idx) {
  return (((size_t)g * kPar + par) * 2 + idx) * L.slot_bytes;
}
inline size_t off_arena(const Layout& L, int g, int par) {
  return L.arena + ((size_t)g * (size_t)L.n_par + (size_t)(par % L.n_par)) * L.arena_bytes;
}

Layout make_layout(size_t slot_bytes, size_t arena_bytes, int n_par) {
  Layout L{};
  const int np = (n_par == 1) ? 1 : kPar;
  size_t o = 0;
  L.rx_flag = o;          o += (size_t)kGroups * kPar * kSlots * kWorld * kLineBytes;
  L.rx_ring_flag = o;     o += (size_t)kGroups * kPar * kSlots * kPhases * kMaxChunks * kLineBytes;
  L.ready_flag = o;       o += (size_t)kGroups * kPar * kSlots * kWorld * kLineBytes;
  L.tx_word = o;          o += (size_t)kGroups * kPar * kSlots * kLineBytes;
  L.peer_rs_done = o;     o += (size_t)kGroups * kWorld * kLineBytes;
  L.peer_ag_consumed = o; o += (size_t)kGroups * kWorld * kLineBytes;
  L.tx_done_word = o;     o += (size_t)kGroups * kPar * kLineBytes;
  L.tx_rs_done_word = o;  o += (size_t)kGroups * kPar * kLineBytes;
  L.cnt = o;              o += (size_t)kGroups * kPar * kLineBytes;
  o = (o + 4095) & ~(size_t)4095;
  L.slots = o;            o += (size_t)kGroups * kPar * kWorld * slot_bytes;
  L.arena = o;            o += (size_t)kGroups * (size_t)np * arena_bytes;
  L.slot_bytes = slot_bytes;
  L.arena_bytes = arena_bytes;
  L.n_par = np;
  L.total = o;
  return L;
}

__device__ __forceinline__ void st_release_sys(uint32_t* p, uint32_t v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint2 hadd4(uint2 a, uint2 b) {
  __nv_bfloat162 a0 = *reinterpret_cast<__nv_bfloat162*>(&a.x);
  __nv_bfloat162 a1 = *reinterpret_cast<__nv_bfloat162*>(&a.y);
  __nv_bfloat162 b0 = *reinterpret_cast<__nv_bfloat162*>(&b.x);
  __nv_bfloat162 b1 = *reinterpret_cast<__nv_bfloat162*>(&b.y);
  __nv_bfloat162 r0 = __hadd2(a0, b0);
  __nv_bfloat162 r1 = __hadd2(a1, b1);
  uint2 r;
  r.x = *reinterpret_cast<uint32_t*>(&r0);
  r.y = *reinterpret_cast<uint32_t*>(&r1);
  return r;
}

__device__ __forceinline__ uint4 ld_v4_cv(const void* p) {
  uint4 v;
  asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ uint4 ld_v4_cs(const void* p) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__global__ void __launch_bounds__(256) bf16_add2_kernel(
    const uint8_t* __restrict__ in_rx,
    const uint8_t* __restrict__ in_loc,
    uint8_t* __restrict__ out,
    size_t n_u4) {
  for (size_t u = (size_t)blockIdx.x * 256 + threadIdx.x; u < n_u4; u += (size_t)gridDim.x * 256) {
    const uint4 a = ld_v4_cv(in_rx + u * 16);
    const uint4 b = ld_v4_cs(in_loc + u * 16);
    const uint2 lo = hadd4(make_uint2(a.x, a.y), make_uint2(b.x, b.y));
    const uint2 hi = hadd4(make_uint2(a.z, a.w), make_uint2(b.z, b.w));
    uint4 o{lo.x, lo.y, hi.x, hi.y};
    *reinterpret_cast<uint4*>(out + u * 16) = o;
  }
}

struct ReduceArgs {
  int rank, g, par;
  uint32_t pseq_done;
  uint32_t arrive_target;
  size_t total_u;
  const uint8_t* op[kWorld];
  const uint8_t* table;
  uint8_t* out;
  uint32_t* cnt;
  uint32_t* peer_rs_done_ptr[kWorld];
};

constexpr int kRedThreads = 256;
__global__ void __launch_bounds__(kRedThreads) ce_reduce_kernel(ReduceArgs a) {
  const uint8_t* op0 = a.op[0];
  const uint8_t* op1 = a.op[1];
  const uint8_t* op2 = a.op[2];
  const uint8_t* op3 = a.op[3];
  const bool cv0 = (a.rank != 0);
  const bool cv1 = (a.rank != 1);
  const bool cv2 = (a.rank != 2);
  const bool cv3 = (a.rank != 3);
  for (size_t u = (size_t)blockIdx.x * kRedThreads + threadIdx.x; u < a.total_u; u += (size_t)gridDim.x * kRedThreads) {
    const uint4 v0 = cv0 ? ld_v4_cv(op0 + u * 16) : ld_v4_cs(op0 + u * 16);
    const uint4 v1 = cv1 ? ld_v4_cv(op1 + u * 16) : ld_v4_cs(op1 + u * 16);
    const uint4 v2 = cv2 ? ld_v4_cv(op2 + u * 16) : ld_v4_cs(op2 + u * 16);
    const uint4 v3 = cv3 ? ld_v4_cv(op3 + u * 16) : ld_v4_cs(op3 + u * 16);
    const uint16_t codes = *reinterpret_cast<const uint16_t*>(a.table + u * 2);
    uint2 o2[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t code = (codes >> (8 * h)) & 0xFFu;
      const uint2 h0 = h ? make_uint2(v0.z, v0.w) : make_uint2(v0.x, v0.y);
      const uint2 h1 = h ? make_uint2(v1.z, v1.w) : make_uint2(v1.x, v1.y);
      const uint2 h2 = h ? make_uint2(v2.z, v2.w) : make_uint2(v2.x, v2.y);
      const uint2 h3 = h ? make_uint2(v3.z, v3.w) : make_uint2(v3.x, v3.y);
      auto pick = [&](uint32_t r) -> uint2 { return r == 0 ? h0 : (r == 1 ? h1 : (r == 2 ? h2 : h3)); };
      uint2 acc = pick(code & 3u);
      acc = hadd4(acc, pick((code >> 2) & 3u));
      acc = hadd4(acc, pick((code >> 4) & 3u));
      acc = hadd4(acc, pick((code >> 6) & 3u));
      o2[h] = acc;
    }
    uint4 o{o2[0].x, o2[0].y, o2[1].x, o2[1].y};
    *reinterpret_cast<uint4*>(a.out + u * 16) = o;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    const uint32_t old = atomicAdd(a.cnt, 1u);
    if (old + 1 == a.arrive_target) {
      __threadfence_system();
      for (int r = 0; r < kWorld; ++r) {
        if (r != a.rank) {
          st_release_sys(a.peer_rs_done_ptr[r], a.pseq_done);
        }
      }
    }
  }
}

struct State {
  Layout L;
  uint8_t* my = nullptr;
  uint8_t* my_ring_tx = nullptr;  // local-only RS ring TX scratch (NOT IPC-exported -> saves 80 MiB BAR1!)
  uint8_t* peer[kWorld] = {};
  int rank = -1;
  int device = 0;
  int ring_next = 0;
  int ring_prev = 0;
  int ring_order[kWorld] = {0, 1, 2, 3};
  int ring_pos = 0;
  bool flush_ok = false;
  cudaStream_t ce_st[kGroups] = {};
  cudaStream_t red_st[kGroups] = {};
  cudaEvent_t ev_in[kGroups] = {};
  cudaEvent_t ev_out[kGroups] = {};
  cudaEvent_t ev_red_out[kGroups] = {};
  cudaEvent_t ev_chunk[kGroups][kPhases][kMaxChunks] = {};
  uint32_t cum_cnt[kGroups][kPar] = {};
};
State g_st;

void reset_region() {
  for (int r = 0; r < kWorld; ++r) {
    if (r != g_st.rank && g_st.peer[r] != nullptr) {
      cudaIpcCloseMemHandle(g_st.peer[r]);
      g_st.peer[r] = nullptr;
    }
  }
  if (g_st.my_ring_tx != nullptr) {
    cudaFree(g_st.my_ring_tx);
    g_st.my_ring_tx = nullptr;
  }
  if (g_st.my != nullptr) {
    cudaFree(g_st.my);
    g_st.my = nullptr;
  }
  for (int g = 0; g < kGroups; ++g) {
    if (g_st.ce_st[g]) { cudaStreamDestroy(g_st.ce_st[g]); g_st.ce_st[g] = nullptr; }
    if (g_st.red_st[g]) { cudaStreamDestroy(g_st.red_st[g]); g_st.red_st[g] = nullptr; }
    if (g_st.ev_in[g]) { cudaEventDestroy(g_st.ev_in[g]); g_st.ev_in[g] = nullptr; }
    if (g_st.ev_out[g]) { cudaEventDestroy(g_st.ev_out[g]); g_st.ev_out[g] = nullptr; }
    if (g_st.ev_red_out[g]) { cudaEventDestroy(g_st.ev_red_out[g]); g_st.ev_red_out[g] = nullptr; }
    for (int ph = 0; ph < kPhases; ++ph)
      for (int c = 0; c < kMaxChunks; ++c)
        if (g_st.ev_chunk[g][ph][c]) { cudaEventDestroy(g_st.ev_chunk[g][ph][c]); g_st.ev_chunk[g][ph][c] = nullptr; }
  }
  g_st = State{};
  cudaGetLastError();  // clear any sticky error from failed IPC open / alloc
}

void wait_u32(cudaStream_t st, uint8_t* addr, uint32_t val, bool flush) {
  auto f = fn_wait32();
  TORCH_CHECK(f != nullptr, "cuStreamWaitValue32_v2 unavailable");
  unsigned flags = CU_STREAM_WAIT_VALUE_GEQ | (flush && g_st.flush_ok ? CU_STREAM_WAIT_VALUE_FLUSH : 0u);
  CUresult rc = f(reinterpret_cast<CUstream>(st), reinterpret_cast<CUdeviceptr>(addr), val, flags);
  if (rc != CUDA_SUCCESS && (flags & CU_STREAM_WAIT_VALUE_FLUSH)) {
    g_st.flush_ok = false;
    rc = f(reinterpret_cast<CUstream>(st), reinterpret_cast<CUdeviceptr>(addr), val, CU_STREAM_WAIT_VALUE_GEQ);
  }
  TORCH_CHECK(rc == CUDA_SUCCESS, "cuStreamWaitValue32_v2 failed: rc=", (int)rc);
}

void write_u32(cudaStream_t st, uint8_t* addr, uint32_t val) {
  auto f = fn_write32();
  TORCH_CHECK(f != nullptr, "cuStreamWriteValue32_v2 unavailable");
  CUresult rc = f(reinterpret_cast<CUstream>(st), reinterpret_cast<CUdeviceptr>(addr), val, CU_STREAM_WRITE_VALUE_DEFAULT);
  TORCH_CHECK(rc == CUDA_SUCCESS, "cuStreamWriteValue32_v2 failed: rc=", (int)rc);
}

std::vector<int64_t> init_region(int64_t rank, int64_t slot_bytes, int64_t arena_bytes,
                                 std::vector<int64_t> ring, int64_t n_par) {
  TORCH_CHECK(g_st.my == nullptr, "already initialized");
  TORCH_CHECK(ring.size() == kWorld, "ring must have 4 ranks");
  const int np = (n_par == 1 || (n_par < 0 && slot_bytes == 0)) ? 1 : kPar;
  g_st.L = make_layout((size_t)slot_bytes, (size_t)arena_bytes, np);
  g_st.rank = (int)rank;
  for (int i = 0; i < kWorld; ++i) {
    g_st.ring_order[i] = (int)ring[i];
    if (g_st.ring_order[i] == g_st.rank) g_st.ring_pos = i;
  }
  g_st.ring_next = g_st.ring_order[(g_st.ring_pos + 1) & 3];
  g_st.ring_prev = g_st.ring_order[(g_st.ring_pos + 3) & 3];

  CK(cudaGetDevice(&g_st.device));
  CK(cudaMalloc(&g_st.my, g_st.L.total));
  CK(cudaMemset(g_st.my, 0, g_st.L.total));
  if (slot_bytes > 0) {
    const size_t ring_tx_bytes = (size_t)kGroups * kPar * 2 * (size_t)slot_bytes;
    CK(cudaMalloc(&g_st.my_ring_tx, ring_tx_bytes));
    CK(cudaMemset(g_st.my_ring_tx, 0, ring_tx_bytes));
  }
  for (int r = 0; r < kWorld; ++r) g_st.peer[r] = nullptr;
  g_st.peer[rank] = g_st.my;

  int least_prio = 0, greatest_prio = 0;
  CK(cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio));

  for (int g = 0; g < kGroups; ++g) {
    CK(cudaStreamCreateWithPriority(&g_st.ce_st[g], cudaStreamNonBlocking, greatest_prio));
    CK(cudaStreamCreateWithPriority(&g_st.red_st[g], cudaStreamNonBlocking, greatest_prio));
    CK(cudaEventCreateWithFlags(&g_st.ev_in[g], cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&g_st.ev_out[g], cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&g_st.ev_red_out[g], cudaEventDisableTiming));
    for (int ph = 0; ph < kPhases; ++ph)
      for (int c = 0; c < kMaxChunks; ++c)
        CK(cudaEventCreateWithFlags(&g_st.ev_chunk[g][ph][c], cudaEventDisableTiming));
    for (int p = 0; p < kPar; ++p) g_st.cum_cnt[g][p] = 0;
  }

  g_st.flush_ok = true;
  if (auto f = fn_wait32()) {
    CUresult rc = f(reinterpret_cast<CUstream>(g_st.ce_st[0]),
                    reinterpret_cast<CUdeviceptr>(g_st.my + off_tx_word(g_st.L, 0, 0, 0)),
                    0u, CU_STREAM_WAIT_VALUE_GEQ | CU_STREAM_WAIT_VALUE_FLUSH);
    if (rc != CUDA_SUCCESS) g_st.flush_ok = false;
    CK(cudaStreamSynchronize(g_st.ce_st[0]));
  }
  CK(cudaDeviceSynchronize());
  return {(int64_t)g_st.L.total, (int64_t)g_st.flush_ok, (int64_t)g_st.ring_next, (int64_t)g_st.ring_prev};
}

py::bytes ipc_handle() {
  cudaIpcMemHandle_t h;
  CK(cudaIpcGetMemHandle(&h, g_st.my));
  return py::bytes(reinterpret_cast<const char*>(&h), sizeof(h));
}

void open_peer(int64_t r, py::bytes handle) {
  if (r == g_st.rank) return;
  std::string s = handle;
  cudaIpcMemHandle_t h;
  memcpy(&h, s.data(), sizeof(h));
  void* p = nullptr;
  CK(cudaIpcOpenMemHandle(&p, h, cudaIpcMemLazyEnablePeerAccess));
  g_st.peer[r] = reinterpret_cast<uint8_t*>(p);
}

torch::Tensor arena_view(int64_t g, int64_t par, int64_t off, int64_t rows, int64_t cols, torch::Tensor like) {
  return torch::from_blob(g_st.my + off_arena(g_st.L, (int)g, (int)par) + off, {rows, cols}, like.options());
}

// mode: 2 = direct synced (CE entry barrier), 3 = TRUE RING chunked pipelined
void rs_run(int64_t comm_stream_i64, torch::Tensor x, torch::Tensor out, torch::Tensor table,
            int64_t g_i64, int64_t pseq_i64, int64_t use_i64,
            int64_t mode, int64_t n_chunks_i64, int64_t reduce_grid, int64_t signal_ag_consumed) {
  TORCH_CHECK(g_st.L.slot_bytes > 0 && g_st.my_ring_tx != nullptr, "[ce_comm_v2] rs_run unavailable in ag_only mode");
  const int g = (int)g_i64;
  const uint32_t pseq = (uint32_t)pseq_i64;
  const int par = (int)(pseq & 1u);
  const uint32_t use = (uint32_t)use_i64;
  const uint32_t reuse_min = pseq >= 2 ? (pseq - 1u) : 0u;
  const int K = std::max(1, std::min(kMaxChunks, (int)n_chunks_i64));
  const int64_t c_rows = out.size(0);
  const size_t row_bytes = (size_t)out.size(1) * 2;
  const size_t shard_bytes = (size_t)c_rows * row_bytes;
  cudaStream_t comm = reinterpret_cast<cudaStream_t>(comm_stream_i64);
  cudaStream_t ce = g_st.ce_st[g];
  cudaStream_t red = g_st.red_st[g];
  const uint8_t* xp = reinterpret_cast<const uint8_t*>(x.data_ptr());
  uint8_t* outp = reinterpret_cast<uint8_t*>(out.data_ptr());

  uint8_t* tx_w = g_st.my + off_tx_word(g_st.L, g, par, 0);
  uint8_t* tx_done_w = g_st.my + off_tx_done_word(g_st.L, g, par);
  uint8_t* tx_rs_done_w = g_st.my + off_tx_rs_done_word(g_st.L, g, par);

  CK(cudaEventRecord(g_st.ev_in[g], comm));
  CK(cudaStreamWaitEvent(ce, g_st.ev_in[g], 0));
  write_u32(ce, tx_w, use);

  // Always signal AG consumed to ALL 3 peers so live mode switches never mismatch!
  if (signal_ag_consumed && pseq > 0) {
    write_u32(ce, tx_done_w, pseq);
    for (int ph = 0; ph < kPhases; ++ph) {
      int p = (g_st.rank + 1 + ph) & 3;
      CK(cudaMemcpyAsync(g_st.peer[p] + off_peer_ag_consumed(g_st.L, g, g_st.rank),
                         tx_done_w, 4, cudaMemcpyDeviceToDevice, ce));
    }
  }

  if (mode == 3) {
    CK(cudaStreamWaitEvent(red, g_st.ev_in[g], 0));
    const int nxt = g_st.ring_next;
    if (reuse_min > 0) {
      wait_u32(ce, g_st.my + off_peer_rs_done(g_st.L, g, nxt), reuse_min, false);
    }

    const size_t total_u4 = shard_bytes / 16;
    const size_t base_u4 = total_u4 / K;
    const size_t rem_u4 = total_u4 % K;
    auto chunk_span = [&](int c, size_t& off_b, size_t& len_b) {
      size_t u_off = (size_t)c * base_u4 + std::min((size_t)c, rem_u4);
      size_t u_len = base_u4 + ((size_t)c < rem_u4 ? 1 : 0);
      off_b = u_off * 16;
      len_b = u_len * 16;
    };

    const int s0_owner = g_st.ring_order[(g_st.ring_pos + 3) & 3];
    const int s1_owner = g_st.ring_order[(g_st.ring_pos + 2) & 3];
    const int s2_owner = g_st.ring_order[(g_st.ring_pos + 1) & 3];
    const int cta_k = std::max(1, (int)reduce_grid);

    const uint8_t* x_s0 = xp + (size_t)s0_owner * shard_bytes;
    uint8_t* dst_s0 = g_st.peer[nxt] + off_slot(g_st.L, g, par, 0);
    for (int c = 0; c < K; ++c) {
      size_t off_b, len_b;
      chunk_span(c, off_b, len_b);
      CK(cudaMemcpyAsync(dst_s0 + off_b, x_s0 + off_b, len_b, cudaMemcpyDeviceToDevice, ce));
      CK(cudaMemcpyAsync(g_st.peer[nxt] + off_rx_ring_flag(g_st.L, g, par, 0, 0, c),
                         tx_w, 4, cudaMemcpyDeviceToDevice, ce));
    }

    const uint8_t* my_rx0 = g_st.my + off_slot(g_st.L, g, par, 0);
    const uint8_t* x_s1 = xp + (size_t)s1_owner * shard_bytes;
    uint8_t* my_tx1 = g_st.my_ring_tx + off_ring_tx_local(g_st.L, g, par, 0);
    uint8_t* dst_s1 = g_st.peer[nxt] + off_slot(g_st.L, g, par, 1);
    for (int c = 0; c < K; ++c) {
      size_t off_b, len_b;
      chunk_span(c, off_b, len_b);
      wait_u32(red, g_st.my + off_rx_ring_flag(g_st.L, g, par, 0, 0, c), use, true);
      bf16_add2_kernel<<<(unsigned)cta_k, 256, 0, red>>>(my_rx0 + off_b, x_s1 + off_b, my_tx1 + off_b, len_b / 16);
      CK(cudaEventRecord(g_st.ev_chunk[g][1][c], red));
      CK(cudaStreamWaitEvent(ce, g_st.ev_chunk[g][1][c], 0));
      CK(cudaMemcpyAsync(dst_s1 + off_b, my_tx1 + off_b, len_b, cudaMemcpyDeviceToDevice, ce));
      CK(cudaMemcpyAsync(g_st.peer[nxt] + off_rx_ring_flag(g_st.L, g, par, 0, 1, c),
                         tx_w, 4, cudaMemcpyDeviceToDevice, ce));
    }

    const uint8_t* my_rx1 = g_st.my + off_slot(g_st.L, g, par, 1);
    const uint8_t* x_s2 = xp + (size_t)s2_owner * shard_bytes;
    uint8_t* my_tx2 = g_st.my_ring_tx + off_ring_tx_local(g_st.L, g, par, 1);
    uint8_t* dst_s2 = g_st.peer[nxt] + off_slot(g_st.L, g, par, 2);
    for (int c = 0; c < K; ++c) {
      size_t off_b, len_b;
      chunk_span(c, off_b, len_b);
      wait_u32(red, g_st.my + off_rx_ring_flag(g_st.L, g, par, 0, 1, c), use, true);
      bf16_add2_kernel<<<(unsigned)cta_k, 256, 0, red>>>(my_rx1 + off_b, x_s2 + off_b, my_tx2 + off_b, len_b / 16);
      CK(cudaEventRecord(g_st.ev_chunk[g][2][c], red));
      CK(cudaStreamWaitEvent(ce, g_st.ev_chunk[g][2][c], 0));
      CK(cudaMemcpyAsync(dst_s2 + off_b, my_tx2 + off_b, len_b, cudaMemcpyDeviceToDevice, ce));
      CK(cudaMemcpyAsync(g_st.peer[nxt] + off_rx_ring_flag(g_st.L, g, par, 0, 2, c),
                         tx_w, 4, cudaMemcpyDeviceToDevice, ce));
    }

    const uint8_t* my_rx2 = g_st.my + off_slot(g_st.L, g, par, 2);
    const uint8_t* x_self = xp + (size_t)g_st.rank * shard_bytes;
    for (int c = 0; c < K; ++c) {
      size_t off_b, len_b;
      chunk_span(c, off_b, len_b);
      wait_u32(red, g_st.my + off_rx_ring_flag(g_st.L, g, par, 0, 2, c), use, true);
      bf16_add2_kernel<<<(unsigned)cta_k, 256, 0, red>>>(my_rx2 + off_b, x_self + off_b, outp + off_b, len_b / 16);
    }

    // Signal ALL 3 peers that our slots for this parity are free (safe for live mode switches!)
    CK(cudaEventRecord(g_st.ev_red_out[g], red));
    CK(cudaStreamWaitEvent(ce, g_st.ev_red_out[g], 0));
    write_u32(ce, tx_rs_done_w, pseq + 1u);
    for (int ph = 0; ph < kPhases; ++ph) {
      int p = (g_st.rank + 1 + ph) & 3;
      CK(cudaMemcpyAsync(g_st.peer[p] + off_peer_rs_done(g_st.L, g, g_st.rank),
                         tx_rs_done_w, 4, cudaMemcpyDeviceToDevice, ce));
    }

    CK(cudaStreamWaitEvent(comm, g_st.ev_red_out[g], 0));
    CK(cudaEventRecord(g_st.ev_out[g], ce));
    CK(cudaStreamWaitEvent(comm, g_st.ev_out[g], 0));
    return;
  }

  // mode == 2: Direct synced (CE entry barrier) + high-priority 64-CTA reduce
  if (reuse_min > 0) {
    for (int ph = 0; ph < kPhases; ++ph) {
      int p = (g_st.rank + 1 + ph) & 3;
      wait_u32(ce, g_st.my + off_peer_rs_done(g_st.L, g, p), reuse_min, false);
    }
  }
  for (int ph = 0; ph < kPhases; ++ph) {
    int p = (g_st.rank + 1 + ph) & 3;
    CK(cudaMemcpyAsync(g_st.peer[p] + off_ready_flag(g_st.L, g, par, 0, g_st.rank),
                       tx_w, 4, cudaMemcpyDeviceToDevice, ce));
  }
  for (int ph = 0; ph < kPhases; ++ph) {
    int p = (g_st.rank + 1 + ph) & 3;
    wait_u32(ce, g_st.my + off_ready_flag(g_st.L, g, par, 0, p), use, false);
  }
  for (int ph = 0; ph < kPhases; ++ph) {
    int p = (g_st.rank + 1 + ph) & 3;
    const uint8_t* src = xp + (size_t)p * shard_bytes;
    uint8_t* dst = g_st.peer[p] + off_slot(g_st.L, g, par, g_st.rank);
    CK(cudaMemcpyAsync(dst, src, shard_bytes, cudaMemcpyDeviceToDevice, ce));
    CK(cudaMemcpyAsync(g_st.peer[p] + off_rx_flag(g_st.L, g, par, 0, g_st.rank),
                       tx_w, 4, cudaMemcpyDeviceToDevice, ce));
  }

  CK(cudaStreamWaitEvent(red, g_st.ev_in[g], 0));
  for (int r = 0; r < kWorld; ++r) {
    if (r == g_st.rank) continue;
    wait_u32(red, g_st.my + off_rx_flag(g_st.L, g, par, 0, r), use, true);
  }
  g_st.cum_cnt[g][par] += (uint32_t)reduce_grid;
  ReduceArgs ra{};
  ra.rank = g_st.rank; ra.g = g; ra.par = par;
  ra.pseq_done = pseq + 1u; ra.arrive_target = g_st.cum_cnt[g][par];
  ra.total_u = shard_bytes / 16;
  for (int r = 0; r < kWorld; ++r) {
    ra.op[r] = (r == g_st.rank) ? (xp + (size_t)g_st.rank * shard_bytes)
                                : (g_st.my + off_slot(g_st.L, g, par, r));
    ra.peer_rs_done_ptr[r] = reinterpret_cast<uint32_t*>(g_st.peer[r] + off_peer_rs_done(g_st.L, g, g_st.rank));
  }
  ra.table = table.data_ptr<uint8_t>();
  ra.out = outp;
  ra.cnt = reinterpret_cast<uint32_t*>(g_st.my + off_cnt(g_st.L, g, par));
  ce_reduce_kernel<<<(unsigned)reduce_grid, kRedThreads, 0, red>>>(ra);
  CK(cudaGetLastError());

  CK(cudaEventRecord(g_st.ev_red_out[g], red));
  CK(cudaStreamWaitEvent(comm, g_st.ev_red_out[g], 0));
  CK(cudaEventRecord(g_st.ev_out[g], ce));
  CK(cudaStreamWaitEvent(comm, g_st.ev_out[g], 0));
}

void ag_run(int64_t comm_stream_i64, std::vector<torch::Tensor> srcs, std::vector<int64_t> offs,
            int64_t g_i64, int64_t pseq_i64, int64_t slot_i64, int64_t use_i64,
            int64_t mode, int64_t n_chunks_i64, int64_t check_reuse) {
  const int g = (int)g_i64;
  const uint32_t pseq = (uint32_t)pseq_i64;
  const int par = (int)(pseq & 1u);
  const int slot = (int)slot_i64;
  const uint32_t use = (uint32_t)use_i64;
  const uint32_t reuse_min = (check_reuse && pseq >= 2) ? (pseq - 1u) : 0u;
  const int K = std::max(1, std::min(kMaxChunks, (int)n_chunks_i64));
  cudaStream_t comm = reinterpret_cast<cudaStream_t>(comm_stream_i64);
  cudaStream_t ce = g_st.ce_st[g];

  uint8_t* tx_w = g_st.my + off_tx_word(g_st.L, g, par, slot);
  CK(cudaEventRecord(g_st.ev_in[g], comm));
  CK(cudaStreamWaitEvent(ce, g_st.ev_in[g], 0));
  write_u32(ce, tx_w, use);

  for (size_t t = 0; t < srcs.size(); ++t) {
    const size_t nbytes = (size_t)srcs[t].numel() * srcs[t].element_size();
    uint8_t* my_dst = g_st.my + off_arena(g_st.L, g, par) + offs[t] + (size_t)g_st.rank * nbytes;
    CK(cudaMemcpyAsync(my_dst, srcs[t].data_ptr(), nbytes, cudaMemcpyDeviceToDevice, comm));
  }

  if (mode == 3) {
    const int nxt = g_st.ring_next;
    if (reuse_min > 0) {
      wait_u32(ce, g_st.my + off_peer_ag_consumed(g_st.L, g, nxt), reuse_min, false);
    }
    for (int step = 0; step < kPhases; ++step) {
      const int owner = g_st.ring_order[(g_st.ring_pos - step + kWorld) & 3];
      for (int c = 0; c < K; ++c) {
        if (step > 0) {
          wait_u32(ce, g_st.my + off_rx_ring_flag(g_st.L, g, par, slot, step - 1, c), use, true);
        }
        for (size_t t = 0; t < srcs.size(); ++t) {
          const size_t nbytes = (size_t)srcs[t].numel() * srcs[t].element_size();
          const size_t c_base = nbytes / K;
          const size_t c_rem = nbytes % K;
          const size_t off_b = (size_t)c * c_base + std::min((size_t)c, c_rem);
          const size_t len_b = c_base + ((size_t)c < c_rem ? 1 : 0);
          if (len_b == 0) continue;
          const uint8_t* src_p = (step == 0)
              ? (reinterpret_cast<const uint8_t*>(srcs[t].data_ptr()) + off_b)
              : (g_st.my + off_arena(g_st.L, g, par) + offs[t] + (size_t)owner * nbytes + off_b);
          uint8_t* dst_p = g_st.peer[nxt] + off_arena(g_st.L, g, par) + offs[t] + (size_t)owner * nbytes + off_b;
          CK(cudaMemcpyAsync(dst_p, src_p, len_b, cudaMemcpyDeviceToDevice, ce));
        }
        CK(cudaMemcpyAsync(g_st.peer[nxt] + off_rx_ring_flag(g_st.L, g, par, slot, step, c),
                           tx_w, 4, cudaMemcpyDeviceToDevice, ce));
      }
    }
    wait_u32(comm, g_st.my + off_rx_ring_flag(g_st.L, g, par, slot, kPhases - 1, K - 1), use, true);
    CK(cudaEventRecord(g_st.ev_out[g], ce));
    CK(cudaStreamWaitEvent(comm, g_st.ev_out[g], 0));
    return;
  }

  // mode == 2: Direct synced (CE entry barrier)
  if (reuse_min > 0) {
    for (int ph = 0; ph < kPhases; ++ph) {
      int p = (g_st.rank + 1 + ph) & 3;
      wait_u32(ce, g_st.my + off_peer_ag_consumed(g_st.L, g, p), reuse_min, false);
    }
  }
  for (int ph = 0; ph < kPhases; ++ph) {
    int p = (g_st.rank + 1 + ph) & 3;
    CK(cudaMemcpyAsync(g_st.peer[p] + off_ready_flag(g_st.L, g, par, slot, g_st.rank),
                       tx_w, 4, cudaMemcpyDeviceToDevice, ce));
  }
  for (int ph = 0; ph < kPhases; ++ph) {
    int p = (g_st.rank + 1 + ph) & 3;
    wait_u32(ce, g_st.my + off_ready_flag(g_st.L, g, par, slot, p), use, false);
  }
  for (int ph = 0; ph < kPhases; ++ph) {
    int p = (g_st.rank + 1 + ph) & 3;
    for (size_t t = 0; t < srcs.size(); ++t) {
      const size_t nbytes = (size_t)srcs[t].numel() * srcs[t].element_size();
      uint8_t* dst = g_st.peer[p] + off_arena(g_st.L, g, par) + offs[t] + (size_t)g_st.rank * nbytes;
      CK(cudaMemcpyAsync(dst, srcs[t].data_ptr(), nbytes, cudaMemcpyDeviceToDevice, ce));
    }
    CK(cudaMemcpyAsync(g_st.peer[p] + off_rx_flag(g_st.L, g, par, slot, g_st.rank),
                       tx_w, 4, cudaMemcpyDeviceToDevice, ce));
  }
  for (int r = 0; r < kWorld; ++r) {
    if (r == g_st.rank) continue;
    wait_u32(comm, g_st.my + off_rx_flag(g_st.L, g, par, slot, r), use, true);
  }
  CK(cudaEventRecord(g_st.ev_out[g], ce));
  CK(cudaStreamWaitEvent(comm, g_st.ev_out[g], 0));
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("init_region", &init_region,
        py::arg("rank"), py::arg("slot_bytes"), py::arg("arena_bytes"),
        py::arg("ring"), py::arg("n_par") = -1);
  m.def("reset_region", &reset_region);
  m.def("ipc_handle", &ipc_handle);
  m.def("open_peer", &open_peer);
  m.def("arena_view", &arena_view);
  m.def("rs_run", &rs_run);
  m.def("ag_run", &ag_run);
}
