// Production C ABI and architecture constants for B300 (sm_103a) 4+4 warp-specialized
// tcgen05 (UTCHMMA f16/bf16) + KDA-state RMW/gated-epilog fused kernel.
//
// Proven silicon geometry (OPT Q8B + Q9 on NVIDIA B300 SXM6 AC, sm_103a):
//   - Grid:         148 CTAs (1 active CTA/SM across all 148 SMs)
//   - Block:        256 threads = 4 tcgen05 tensor warps (0..3) + 4 KDA RMW warps (4..7)
//   - TMEM:         256 columns allocated per CTA (64 columns per tensor warp slot)
//   - Registers:    80 regs/thread, 0 bytes stack/local/spill
//   - SMEM:         65,616 B (double-buffered sA + sB + 8 mbarriers + TMEM alloc handle)
//   - Cache policy: R2 (normal LDG.E.128), R3 (LDG.E.EF.128 weights + capture-baked 64 MiB L2)
//   - Prefetch:     CCTL.E.PF2 strictly OFF on sm_103a (Q5 negative on HBM3e)

#pragma once

#include <cuda_runtime_api.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum WsConstants {
    WS_CTA_THREADS = 256,
    WS_TOTAL_WARPS = 8,
    WS_TENSOR_WARPS = 4,
    WS_KDA_WARPS = 4,
    WS_TMEM_COLUMNS = 256,
    WS_TILE_M = 128,
    WS_TILE_N = 64,
    WS_TILE_K = 16,
    WS_DEFAULT_GRID_SMS = 148,
    WS_B300_PERSIST_BYTES = 64 * 1024 * 1024,
    WS_TIMERS_PER_BLOCK = 12,
};

enum WsRegime {
    WS_REGIME_R0_SEP_NORMAL = 0,   // Separate tcgen05 (normal LDG.E.128) + standalone KDA
    WS_REGIME_R1_SEP_EF = 1,       // Separate tcgen05 (LDG.E.EF.128) + standalone KDA
    WS_REGIME_R2_FUSED_NORMAL = 2, // 4+4 warp-specialized fused (normal LDG.E.128)
    WS_REGIME_R3_FUSED_EF = 3,     // 4+4 warp-specialized fused (LDG.E.EF.128 + capture-baked L2)
};

enum WsDType {
    WS_DTYPE_FP16 = 0,
    WS_DTYPE_BF16 = 1,
};

typedef struct WsTimingRecord {
    uint64_t start;
    uint64_t end;
    uint64_t cycles;
    uint32_t smid;
    uint32_t warp;
    uint32_t block;
    uint32_t reserved;
} WsTimingRecord;

typedef struct WsGemmKdaParams {
    const uint16_t* a_input;       // Packed A: [num_k_panels (or 1 if stride==0), 2, 128, 8]
    const uint16_t* weights;       // Packed B: [num_tiles, num_k_panels, 2, 64, 8]
    float* state;                  // Resident KDA FP32 state: [state_vectors * 4]
    float* a_out;                  // Output FP32: [num_tiles, 128, 64]
    WsTimingRecord* timings;       // Optional [grid_blocks * 12] timing records (nullable)
    int32_t num_tiles;             // Output N64 tiles (e.g. 640 = 10 panels x 64 tiles/panel)
    int32_t num_k_panels;          // K / 16 panels (e.g. 448 for K=7168)
    int32_t a_panel_stride_v4;     // 0 for K16-periodic A; 256 for general [num_k_panels,2,128,8]
    int32_t state_vectors;         // uint4/float4 vectors in KDA state (64 MiB = 4,194,304)
    int32_t grid_blocks;           // Launch grid size (148 on B300)
    int32_t regime;                // WsRegime (0..3)
    int32_t dtype;                 // WsDType (0=FP16, 1=BF16)
    float kda_decay;               // KDA recurrence decay (default 0.5f)
    float kda_neg_gate_scale;      // Gated linear epilog scale for negative key (default 0.5f)
    uint32_t kda_seed;             // Optional XOR seed for KDA key/value hash (default 0)
} WsGemmKdaParams;

typedef struct WsKernelStats {
    int32_t registers;
    int32_t local_bytes;
    int32_t shared_bytes;
    int32_t active_blocks_per_sm;
    int32_t tmem_columns;
} WsKernelStats;

typedef struct WsDeviceCaps {
    int32_t sm_count;
    int32_t cc_major;
    int32_t cc_minor;
    int32_t l2_cache_bytes;
    int32_t max_persisting_l2_bytes;
    int32_t max_window_bytes;
} WsDeviceCaps;

// Launch the tcgen05 GEMM kernel (and fused KDA warps 4..7 for R2/R3; GEMM only for R0/R1).
int ws_launch_gemm_kda(const WsGemmKdaParams* params, cudaStream_t stream);

// Launch standalone KDA RMW + gated epilog kernel (warps 4..7 active, matching R0/R1 baseline).
int ws_launch_kda_only(
    float* state,
    int32_t state_vectors,
    float kda_decay,
    float kda_neg_gate_scale,
    uint32_t kda_seed,
    int32_t grid_blocks,
    WsTimingRecord* timings,
    cudaStream_t stream);

// Launch FNV-1a streaming readback over the KDA state buffer (for warmup & post-work re-read).
int ws_launch_state_read(
    const void* state,
    int32_t state_vectors,
    uint32_t* warp_hashes,
    int32_t read_blocks,
    cudaStream_t stream);

// Query runtime CUDA kernel attributes & occupancy for (regime, dtype).
int ws_query_kernel_stats(int32_t regime, int32_t dtype, WsKernelStats* out);

// Query active CUDA device capabilities (SM count, CC, L2 & persisting limits).
int ws_query_device_caps(int32_t device, WsDeviceCaps* out);

// Record a CUDA event with cudaEventRecordExternal (for timing nodes inside CUDA Graph capture).
int ws_event_record_external(cudaEvent_t event, cudaStream_t stream);

#ifdef __cplusplus
}  // extern "C"
#endif
