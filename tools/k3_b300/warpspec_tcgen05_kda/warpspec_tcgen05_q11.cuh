// C ABI and architecture constants for B300 (sm_103a) OPT Q11 multi-split warp-specialized
// tcgen05 (UTCHMMA f16/bf16) + realistic B1 (KDA/MUFU) & B2 (FP4/INT4 dequant) kernels.
//
// Silicon-verified B300 (NVIDIA B300 SXM6 AC, sm_103a, 148 SMs) winning regimes:
//   - K=7168, N=4096, B1 (KDA/MUFU):      4+4 (CTA256, 256 TMEM cols, 65616 B SMEM,  95 regs) -> R2-normal (-15.6%)
//   - K=7168, N=4096, B2 (FP4/INT4 deq):  4+4 (CTA256, 256 TMEM cols, 65616 B SMEM, 107 regs) -> R2-normal (-20.4%)
//   - K=3584, N=3584, B1 (KDA/MUFU):      4+4 (CTA256, 256 TMEM cols, 65616 B SMEM,  95 regs) -> R2-normal (-40.1%)
//   - K=3584, N=3584, B2 (FP4/INT4 deq):  4+8 (CTA384, 256 TMEM cols, 65616 B SMEM, 107 regs) -> R2-normal (-30.5%, beats 4+4 by ~11%)
//
// Hardware notes:
//   - TMEM allocation is AW * 64 columns (128 cols for 2+2, 256 cols for 4+4 and 4+8).
//   - Default fused regime is R2 (normal LDG.E.128); R3 (LDG.E.EF.128 + capture-baked 64 MiB L2)
//     is opt-in. CCTL.E.PF2 is strictly omitted on sm_103a.
//   - B1 executes real MUFU.EX2 + MUFU.RCP sigmoid gating + 64 MiB resident RMW.
//   - B2 executes 64 MiB resident RMW + packed 8-nibble FP4/E2M1 & signed INT4 -> FP16 dequant
//     via PRMT, LOP3, and F2F.F16.F32 with separate packed scale bytes.

#pragma once

#include <cuda_runtime_api.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum WsQ11Constants {
    WS_Q11_TILE_M = 128,
    WS_Q11_TILE_N = 64,
    WS_Q11_TILE_K = 16,
    WS_Q11_DEFAULT_GRID_SMS = 148,
    WS_Q11_MAX_TIMING_TASKS = 3,
    WS_Q11_B300_PERSIST_BYTES = 64 * 1024 * 1024,
    WS_Q11_STATE_WORDS = (64 * 1024 * 1024) / 4,
    WS_Q11_STATE_VECTORS = WS_Q11_STATE_WORDS / 4,
    WS_Q11_PACKED_WORDS = (8 * 1024 * 1024) / 4,
    WS_Q11_PACKED_SCALE_WORDS = WS_Q11_PACKED_WORDS / 4,
    WS_Q11_DEQUANT_HALVES_ONE = 8 * WS_Q11_PACKED_WORDS,
    WS_Q11_DEQUANT_HALVES = 2 * WS_Q11_DEQUANT_HALVES_ONE,
};

enum WsQ11Split {
    WS_Q11_SPLIT_2_2 = 0,  // 2 tensor + 2 consumer warps (CTA128, 128 TMEM cols, 49200 B SMEM)
    WS_Q11_SPLIT_4_4 = 1,  // 4 tensor + 4 consumer warps (CTA256, 256 TMEM cols, 65616 B SMEM)
    WS_Q11_SPLIT_4_8 = 2,  // 4 tensor + 8 consumer warps (CTA384, 256 TMEM cols, 65616 B SMEM)
};

enum WsQ11ConsumerKind {
    WS_Q11_KIND_B1_KDA_MUFU = 0,  // 64 MiB resident RMW + 64 MiB gate + explicit MUFU ex2/rcp
    WS_Q11_KIND_B2_DEQUANT = 1,   // 64 MiB resident RMW + packed 8-nibble FP4/INT4 -> FP16 dequant
};

enum WsQ11Regime {
    WS_Q11_REGIME_R0_SEP_NORMAL = 0,    // Sequential tcgen05 (normal LDG.E.128) + standalone consumer
    WS_Q11_REGIME_R2_FUSED_NORMAL = 2,  // Warp-specialized fused (normal LDG.E.128; Q11 primary)
    WS_Q11_REGIME_R3_FUSED_EF = 3,      // Warp-specialized fused (LDG.E.EF streaming + 64 MiB L2 persist)
};

enum WsQ11DType {
    WS_Q11_DTYPE_FP16 = 0,
    WS_Q11_DTYPE_BF16 = 1,
};

typedef struct WsQ11TimingRecord {
    uint64_t start;
    uint64_t end;
    uint64_t cycles;
    uint32_t smid;
    uint32_t warp;
    uint32_t block;
    uint32_t reserved;
} WsQ11TimingRecord;

typedef struct WsQ11Params {
    const uint16_t* a_input;        // Packed A: [num_k_panels (or 1 if stride==0), 2, 128, 8]
    const uint16_t* weights;        // Packed B: [num_weight_panels, num_tiles, num_k_panels, 2, 64, 8]
    float* state;                   // Resident FP32 state: [state_vectors * 4]
    const float* gate;              // B1 gate stream: [state_vectors * 4] (nullable for B2)
    const uint32_t* packed_fp4;     // B2 packed 8-nibble FP4/E2M1: [packed_words] (nullable for B1)
    const uint32_t* packed_int4;    // B2 packed 8-nibble signed INT4: [packed_words] (nullable for B1)
    const uint32_t* packed_scales;  // B2 packed 4xuint8 scale bytes: [packed_words / 4] (nullable for B1)
    uint16_t* dequant_out;          // B2 FP16 output: [2 * 8 * packed_words] (nullable for B1)
    float* a_out;                   // GEMM FP32 output: [num_tiles, 128, 64]
    WsQ11TimingRecord* timings;     // Optional [grid_blocks * (AW * 3 + BW)] records (nullable)
    int32_t num_tiles;              // Output N64 tiles (e.g. 640 for K=7168, 448 for K=3584)
    int32_t num_k_panels;           // K / 16 panels (448 for K=7168, 224 for K=3584)
    int32_t num_weight_panels;      // 1 for contiguous weights, 2 for Q11 K=3584 alternating panels
    int32_t a_panel_stride_v4;      // 0 for K16-periodic A; 256 for general [num_k_panels,2,128,8]
    int32_t state_vectors;          // float4 vectors in resident state (4,194,304 for 64 MiB)
    int32_t packed_words;           // uint32 packed words per format for B2 (2,097,152 for 8 MiB)
    int32_t grid_blocks;            // Launch grid size (148 on B300)
    int32_t split;                  // WsQ11Split (0=2+2, 1=4+4, 2=4+8)
    int32_t consumer_kind;          // WsQ11ConsumerKind (0=B1 KDA/MUFU, 1=B2 FP4/INT4 dequant)
    int32_t regime;                 // WsQ11Regime (0=R0, 2=R2, 3=R3)
    int32_t dtype;                  // WsQ11DType (0=FP16, 1=BF16)
    uint32_t kda_seed;              // Optional XOR seed for key/value hash (0 = Q11 default)
} WsQ11Params;

typedef struct WsQ11KernelStats {
    int32_t registers;
    int32_t local_bytes;
    int32_t shared_bytes;
    int32_t active_blocks_per_sm;
    int32_t tmem_columns;
    int32_t cta_threads;
    int32_t tensor_warps;
    int32_t consumer_warps;
} WsQ11KernelStats;

// Launch the Q11 tcgen05 GEMM kernel (and fused B1/B2 consumer warps for R2/R3; GEMM only for R0).
int ws_q11_launch_gemm(const WsQ11Params* params, cudaStream_t stream);

// Launch standalone B1 (KDA/MUFU) or B2 (FP4/INT4 dequant) consumer kernel (for R0 sequential baseline).
int ws_q11_launch_consumer_only(const WsQ11Params* params, cudaStream_t stream);

// Populate the 256-cell Q8.8 hardware MUFU sigmoid oracle (ex2.approx.f32 + rcp.approx.f32).
int ws_q11_mufu_probe(uint32_t* out_256, cudaStream_t stream);

// Launch FNV-1a streaming readback over the resident state buffer (for warmup & post-work re-read).
int ws_q11_launch_state_read(
    const void* state,
    int32_t state_vectors,
    uint32_t* warp_hashes,
    int32_t read_blocks,
    cudaStream_t stream);

// Query runtime CUDA attributes & occupancy for a (split, consumer_kind, regime, dtype) GEMM kernel.
int ws_q11_query_kernel_stats(
    int32_t split,
    int32_t consumer_kind,
    int32_t regime,
    int32_t dtype,
    WsQ11KernelStats* out);

// Query runtime CUDA attributes & occupancy for a standalone (split, consumer_kind) consumer kernel.
int ws_q11_query_consumer_stats(
    int32_t split,
    int32_t consumer_kind,
    WsQ11KernelStats* out);

// Record a CUDA event with cudaEventRecordExternal (for timing nodes inside CUDA Graph capture).
int ws_q11_event_record_external(cudaEvent_t event, cudaStream_t stream);

#ifdef __cplusplus
}  // extern "C"
#endif
