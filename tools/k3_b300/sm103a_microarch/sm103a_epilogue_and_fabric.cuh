// B300 (`sm_103a`) Official PTX 9.1 Epilogue & Cluster-Fabric Helpers (Zero SASS Patching).
//
// Silicon-verified on NVIDIA B300 SXM6 AC (`sm_103a`, 148 SMs, CUDA 13.3):
//   1. `tcgen05.ld.red.sync.aligned.32x32b.{x32,x16}.max.abs.f32`:
//      - Compiles natively via official PTX 9.1 to `LDTM.STAT.{x32,x16}.MAXABS.F32` (0x06).
//      - Full 148-SM TMA-store quantizing epilogue (memcheck 0 errors, 0 bit diffs):
//          * Block-32 FP8 E4M3 (.x32.max.abs + TMA): 1.1368x (-12.03%, 15/15 AB/BA)
//          * Block-16 NVFP4 E2M1 (.x16.max.abs + TMA): 1.1843x (-15.56%, 15/15 AB/BA)
//   2. `cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.bf16` (`UBLKRED`):
//      - Split-K=4..32 BF16 reduction on B300: 5,465-5,703 GB/s vs 4,371-4,522 GB/s for
//        `atomicAdd` (+25-26% faster at zero SM ALU cost).
//   3. Cluster & TMA GATHER4 fabric laws:
//      - `kB300OptimalClusterDim = 2`: intra-TPC Cluster=2 peaks at 12,197 GB/s effective
//        TMA multicast & 35.5 GB/s/SM DSMEM ring; Cluster>=4 hits a hard 9,532 GB/s
//        (66.2 GB/s/SM) GPC NoC wall (-22% multicast, -47% DSMEM).
//      - `kB300TmaGather4MinRowBytes = 512`: below 512B (128B/256B), LDG+STS beats TMA GATHER4
//        by 1.30-1.59x; at >=512B (DeepSeek MLA), tuned 4-stage L2_256B TMA GATHER4 ties
//        LDG+STS (1.000x, 5,699-5,962 GB/s) at 0% consumer-warp cost.
#pragma once

#include <cstdint>

namespace moet_b300 {

constexpr int   kB300OptimalClusterDim       = 2;      // Intra-TPC sweet spot (12,197 GB/s multicast)
constexpr float kB300GpcNoCMulticastWallGBs  = 66.2f;  // Per-SM hard ceiling for Cluster >= 4
constexpr int   kB300TmaGather4MinRowBytes   = 512;    // Minimum row width for TMA GATHER4 parity

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1030)

// Official PTX 9.1 fused TMEM load + row absmax for Block-32 FP8 / MX-E3M4 epilogues.
__device__ __forceinline__ void ldtm_32x32b_x32_maxabs(
    uint32_t tmem_addr,
    float (&r)[32],
    float& out_absmax)
{
    asm volatile(
        "tcgen05.ld.red.sync.aligned.32x32b.x32.max.abs.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, [%33];"
        : "=f"(r[0]),"=f"(r[1]),"=f"(r[2]),"=f"(r[3]),"=f"(r[4]),"=f"(r[5]),"=f"(r[6]),"=f"(r[7]),
          "=f"(r[8]),"=f"(r[9]),"=f"(r[10]),"=f"(r[11]),"=f"(r[12]),"=f"(r[13]),"=f"(r[14]),"=f"(r[15]),
          "=f"(r[16]),"=f"(r[17]),"=f"(r[18]),"=f"(r[19]),"=f"(r[20]),"=f"(r[21]),"=f"(r[22]),"=f"(r[23]),
          "=f"(r[24]),"=f"(r[25]),"=f"(r[26]),"=f"(r[27]),"=f"(r[28]),"=f"(r[29]),"=f"(r[30]),"=f"(r[31]),
          "=f"(out_absmax)
        : "r"(tmem_addr));
    asm volatile("tcgen05.wait::ld.sync.aligned;");
}

// Official PTX 9.1 fused TMEM load + row absmax for Block-16 NVFP4 / NVINT4 epilogues.
__device__ __forceinline__ void ldtm_32x32b_x16_maxabs(
    uint32_t tmem_addr,
    float (&r)[16],
    float& out_absmax)
{
    asm volatile(
        "tcgen05.ld.red.sync.aligned.32x32b.x16.max.abs.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, [%17];"
        : "=f"(r[0]),"=f"(r[1]),"=f"(r[2]),"=f"(r[3]),"=f"(r[4]),"=f"(r[5]),"=f"(r[6]),"=f"(r[7]),
          "=f"(r[8]),"=f"(r[9]),"=f"(r[10]),"=f"(r[11]),"=f"(r[12]),"=f"(r[13]),"=f"(r[14]),"=f"(r[15]),
          "=f"(out_absmax)
        : "r"(tmem_addr));
    asm volatile("tcgen05.wait::ld.sync.aligned;");
}

// Hardware TMA async BF16 global reduction (+25-26% over REDG atomicAdd at Split-K >= 4 on B300).
// Caller must execute `fence.proxy.async.shared::cta;` + `__syncthreads()` before invoking from 1 thread.
__device__ __forceinline__ void ublkred_add_bf16(void* g_dst, uint32_t smem_src_addr, uint32_t n_bytes) {
    asm volatile(
        "cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.bf16 [%0], [%1], %2;"
        :: "l"(g_dst), "r"(smem_src_addr), "r"(n_bytes));
    asm volatile("cp.async.bulk.commit_group;");
}

#endif

}  // namespace moet_b300
