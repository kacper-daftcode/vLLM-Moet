// C ABI and geometry constants for B300 (sm_103a) OPT Q12 MoE HBM3e Compression Kernels:
//   1. Real UE8M0 block-scale streaming & vectorized BF16x2 scale-apply (LDG.E.EF.EFL2.256)
//   2. Zero-padded MoE routed scratch scatter/pad write (>= 128 B contiguous .cs vs .wb)
//   3. Zero-padded MoE routed scratch gather + weighted BF16 combine (LDG.E.EF.EFL2.256)
//
// B300 (NVIDIA B300 SXM6 AC, sm_103a, 148 SMs, 126.5 MiB L2, 7.67 TB/s HBM3e) laws:
//   - CU_MEM_ALLOCATION_COMP_GENERIC = 1 grants 2 MiB compressible pages (GRANTED_COMP == 1).
//   - B300 PCIe Gen6 cuMemcpyHtoD compresses UE8M0 scale tables natively (zero D2D rewrite).
//   - B300 L2-ROP requires >= 128 B contiguous warp stores; at >= 128 B, .cs (STG.E.EF.128/256)
//     matches .wb compression while eliminating L2 write-allocate RFO traffic.
//   - LDG.E.EF.EFL2.256 unlocks the full 10.1-13.1 TB/s HBM3e hardware decompression ceiling.
//   - CCTL.E.PF2 is strictly omitted on sm_103a.

#pragma once

#include <cuda_runtime_api.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum Q12MoEConstants {
    Q12_B300_L2_LINE_BYTES = 128,
    Q12_B300_VMM_GRAN_BYTES = 2 * 1024 * 1024,
    Q12_B300_SM_COUNT = 148,
    Q12_K3_HIDDEN_BF16 = 7168,
    Q12_K3_ROW_BYTES = 7168 * 2,         // 14,336 B = 112 x 128 B lines = 14 x 1024 B warp slabs
    Q12_K3_ROW_V4 = Q12_K3_ROW_BYTES / 16,  // 896 uint4 vectors per row
    Q12_K3_ROW_SLABS_1K = Q12_K3_ROW_BYTES / 1024,  // 14 warp slabs of 1024 B (32 x 32 B)
};

enum Q12StorePolicy {
    Q12_STORE_CS_256 = 0,  // >= 128 B contiguous STG.E.EF.256 (default B300 winner: full comp + no RFO)
    Q12_STORE_WB_256 = 1,  // >= 128 B contiguous STG.E.256 (.wb: full comp, pays L2 write-allocate RFO)
    Q12_STORE_CS_128 = 2,  // >= 128 B contiguous STG.E.EF.128 (.cs)
    Q12_STORE_WB_128 = 3,  // >= 128 B contiguous STG.E.128 (.wb)
    Q12_STORE_TRAP_32B_CS = 4,  // Negative control: 32 B partial-line store (< 128 B B300 cliff -> 1.00x)
    Q12_STORE_TRAP_32B_WB = 5,  // Negative control: 32 B partial-line .wb store (< 128 B B300 cliff -> 1.00x)
};

enum Q12ReadPolicy {
    Q12_READ_EF_256 = 0,   // LDG.E.EF.EFL2.256 ILP=2 (default B300 winner: uncapped 10-13 TB/s)
    Q12_READ_EF_128 = 1,   // LDG.E.EF.128 ILP=4 (baseline comparison, caps ~8.5 TB/s)
};

typedef struct Q12KernelStats {
    int32_t registers;
    int32_t local_bytes;
    int32_t shared_bytes;
    int32_t max_active_blocks_per_sm;
} Q12KernelStats;

// Cold-L2 flush: read an uncompressed buffer > 4x 126.5 MiB L2 (e.g. 512 MiB).
int q12_launch_flush_l2(
    const void* flush_buf,
    uint64_t n_bytes,
    uint64_t* sink,
    cudaStream_t stream);

// Deterministic position-dependent 64-bit GPU checksum over any 16-B-aligned buffer.
int q12_launch_checksum(
    const void* buf,
    uint64_t n_bytes,
    uint64_t* out_hash,
    cudaStream_t stream);

// Kernel 1: Stream real UE8M0 scale tables (e.g. 112-224 MiB/L) via LDG.E.EF.EFL2.256,
// decode every UE8M0 byte to exact IEEE BF16 (2^(e-127)) via bit-exact shift+mask,
// apply BF16x2 activation modulation for M decode tokens, and write deterministic per-warp FP32 outputs.
int q12_launch_ue8m0_scale_apply(
    const void* scales_ue8m0,
    uint64_t n_scale_bytes,
    const uint32_t* token_act_bf16x2,  // [m_tokens * 4] BF16x2 activation factors (4 pairs/token)
    int32_t m_tokens,
    float* out_warp_sums,              // [grid_blocks * 8] deterministic FP32 outputs
    int32_t read_policy,               // Q12ReadPolicy
    int32_t grid_blocks,
    cudaStream_t stream);

// Kernel 2: Write zero-padded MoE routed scratch [n_padded_rows, row_bytes] BF16 from
// compact active token rows [n_src_rows, row_bytes] using slot_to_token[row] (-1 => zero pad).
// Enforces row_bytes % 128 == 0 (for 256-bit stores, row_bytes % 1024 == 0).
int q12_launch_moe_scratch_scatter(
    void* dst_scratch,
    const void* src_tokens,
    const int32_t* slot_to_token,
    int32_t n_padded_rows,
    int32_t row_bytes,
    int32_t store_policy,              // Q12StorePolicy
    int32_t grid_blocks,
    cudaStream_t stream);

// Kernel 3: Gather zero-padded MoE routed scratch [n_out_rows * group_k, row_bytes] BF16
// via LDG.E.EF.EFL2.256 (ILP=2), weight each slot by row_weights_bf16[row] (0 for padded slots),
// accumulate in BF16x2, and write combined output [n_out_rows, row_bytes] via STG.E.EF.256.
int q12_launch_moe_scratch_gather_combine(
    void* dst_combined,
    const void* src_scratch,
    const uint16_t* row_weights_bf16,
    int32_t n_out_rows,
    int32_t group_k,
    int32_t row_bytes,
    int32_t read_policy,               // Q12ReadPolicy
    int32_t grid_blocks,
    cudaStream_t stream);

// Query runtime ptxas/driver kernel resource stats (registers, local_bytes, occupancy).
int q12_query_kernel_stats(int32_t kernel_id, Q12KernelStats* out);

#ifdef __cplusplus
}  // extern "C"
#endif
