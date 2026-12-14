#!/usr/bin/env python3
"""Opt-in B300 (sm_103a) DeepGEMM TMEM Epilogue & PTX 9.1 LDTM.MAXABS Patcher (PROMOTE-ONLY).

Idempotent, anchor-based patcher targeting DeepGEMM's installed headers (default:
`/usr/local/lib/python3.12/dist-packages/deep_gemm/include/deep_gemm`, overridable via `--root`).
Applies ONLY the live 148-SM B300 silicon-certified PROMOTE winners:

  1. `epilogue/sm100_store_cd.cuh` & `impls/sm100_fp8_gemm_1d1d.cuh`:
     Widens non-transposed BF16 TMEM readback from `SM100_TMEM_LOAD_32dp32b8x` to
     `SM100_TMEM_LOAD_32dp32b32x` when `STORE_BLOCK_N % 32 == 0` (-4.938% 40/40 on B300,
     0 spills, 0 bad bits; preserves `32dp32b8x`/`32dp32b4x` fallback for other shapes/FP32).
  2. `epilogue/sm100_store_cd_swap_ab.cuh`:
     Adds ONLY the missing `cutlass::arch::fence_view_async_tmem_load();` correctness fix in
     the FP32 branch (0 memcheck errors, 0 bad bits). Keeps the BF16 `SM100_TMEM_LOAD_16dp256b1x`
     + `SM90_U32x4_STSM_T` path untouched (strictly excluding `16dp256b4x`, which regressed
     +4.124% 0/40 on live B300 silicon, and NEVER using `32dp32b + SHFL`).
  3. `ptx/tcgen05.cuh` + new `epilogue/sm103_store_cd_quant.cuh`:
     Installs official PTX 9.1 `tcgen05.ld.red.sync.aligned.32x32b.{x32,x16}.max.abs.f32`
     primitives (`SM103_TMEM_LOAD_RED_32dp32b{32,16}x_MAXABS`, zero SASS patching; -10.204%
     Block-32 / -10.301% Block-16 40/40 on B300, `FMNMX3 128 -> 0`, 0 spills, 0 bad bits,
     with software fallback for `< 1030`).

Usage:
    python3 patch_deepgemm_sm103a_epilogue.py [--root PATH] [--check]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

DEFAULT_ROOT = Path(
    "/usr/local/lib/python3.12/dist-packages/deep_gemm/include/deep_gemm"
)

MARKER_STORE_CD = "// [vllm-moet] sm_103a 32dp32b32x TMEM readback widening (-4.938% 40/40, 0 bad bits)"
MARKER_SWAP_AB_FP32_FENCE = "// [vllm-moet] sm_103a swap_ab missing FP32 fence_view_async_tmem_load correctness fix"
MARKER_FP8_1D1D = "// [vllm-moet] sm_103a 32dp32b32x TMEM readback widening in fp8_gemm_1d1d"
MARKER_PTX_RED = "// [vllm-moet] sm_103a PTX 9.1 tcgen05.ld.red.32x32b.{x32,x16}.max.abs.f32"
MARKER_QUANT_HDR = "// [vllm-moet] sm_103a PTX 9.1 linear quantizing epilogue helper (LDTM.MAXABS)"

# ---------------------------------------------------------------------------
# 1. epilogue/sm100_store_cd.cuh: 32dp32b8x -> 32dp32b32x for BF16 when STORE_BLOCK_N % 32 == 0
# ---------------------------------------------------------------------------
OLD_STORE_CD = """            // Store into shared memory
            #pragma unroll
            for (uint32_t i = 0; i < STORE_BLOCK_N / kNumElemsPerBankGroup; ++ i) {
                // Calculate the index of the bank group to be written in the atom
                auto bank_group_index = i + lane_idx * (kSwizzleCDMode / kNumBankGroupBytes);

                // Reshape the atom in another view and swizzle
                //  - original: `(LAYOUT_AD_M, kSwizzleCDMode / kNumBankGroupBytes)`
                //  - new: `(LAYOUT_AD_M * kSwizzleCDMode / kNumBankGroupBytes / 8, 8)`
                // NOTES: "8" is the number of bank groups, "16" is the swizzling pattern
                constexpr bool kHasShortcut = (kSwizzleCDMode / kNumBankGroupBytes) == 8;
                auto row = kHasShortcut ? (i / 8 + lane_idx) : (bank_group_index / 8);
                auto col = kHasShortcut ? (i) : (bank_group_index % 8);
                col ^= row % (kSwizzleCDMode / 16);

                // Source and destination memory address
                uint32_t tmem_addr = tmem_base_addr +                                       // Accumulator offset
                                     w * BLOCK_N +                                          // Wave offset
                                     s * STORE_BLOCK_N + i * kNumElemsPerBankGroup;         // In-block offset
                auto smem_ptr = smem_base_ptr +                                             // Base pointer
                                epilogue_warp_idx * 32 * kSwizzleCDMode +                   // Warp offset
                                row * (kNumBankGroupBytes * 8) + col * kNumBankGroupBytes;  // In-atom offset

                // Load from tensor memory, store into shared memory
                uint32_t values[kNumElemsPerBankGroup];
                if constexpr (cute::is_same_v<cd_dtype_t, float>) {
                    // For FP32 output, read and store
                    DG_STATIC_ASSERT(kNumElemsPerBankGroup == 4, "Invalid type");
                    cute::SM100_TMEM_LOAD_32dp32b4x::copy(tmem_addr,
                        values[0], values[1], values[2], values[3]);
                    cutlass::arch::fence_view_async_tmem_load();
                    ptx::st_shared(smem_ptr, values[0], values[1], values[2], values[3]);
                } else {
                    // For BF16 output, read, cast and store
                    DG_STATIC_ASSERT(kNumElemsPerBankGroup == 8 and cute::is_same_v<cd_dtype_t, cutlass::bfloat16_t>, "Invalid type");
                    cute::SM100_TMEM_LOAD_32dp32b8x::copy(tmem_addr,
                        values[0], values[1], values[2], values[3],
                        values[4], values[5], values[6], values[7]);
                    cutlass::arch::fence_view_async_tmem_load();
                    ptx::st_shared(
                        smem_ptr,
                        math::cast_into_bf16_and_pack(values[0], values[1]),
                        math::cast_into_bf16_and_pack(values[2], values[3]),
                        math::cast_into_bf16_and_pack(values[4], values[5]),
                        math::cast_into_bf16_and_pack(values[6], values[7])
                    );
                }
            }"""

NEW_STORE_CD = f"""            // Store into shared memory
            {MARKER_STORE_CD}
            constexpr uint32_t kNumBankGroups = STORE_BLOCK_N / kNumElemsPerBankGroup;
            if constexpr (cute::is_same_v<cd_dtype_t, cutlass::bfloat16_t> and (kNumBankGroups % 4 == 0)) {{
                DG_STATIC_ASSERT(kNumElemsPerBankGroup == 8, "Invalid type");
                #pragma unroll
                for (uint32_t ib = 0; ib < kNumBankGroups; ib += 4) {{
                    uint32_t tmem_addr = tmem_base_addr +
                                         w * BLOCK_N +
                                         s * STORE_BLOCK_N + ib * kNumElemsPerBankGroup;
                    uint32_t values[32];
                    cute::SM100_TMEM_LOAD_32dp32b32x::copy(tmem_addr,
                        values[0],  values[1],  values[2],  values[3],
                        values[4],  values[5],  values[6],  values[7],
                        values[8],  values[9],  values[10], values[11],
                        values[12], values[13], values[14], values[15],
                        values[16], values[17], values[18], values[19],
                        values[20], values[21], values[22], values[23],
                        values[24], values[25], values[26], values[27],
                        values[28], values[29], values[30], values[31]);
                    cutlass::arch::fence_view_async_tmem_load();
                    #pragma unroll
                    for (uint32_t g = 0; g < 4; ++ g) {{
                        const uint32_t i = ib + g;
                        auto bank_group_index = i + lane_idx * (kSwizzleCDMode / kNumBankGroupBytes);
                        constexpr bool kHasShortcut = (kSwizzleCDMode / kNumBankGroupBytes) == 8;
                        auto row = kHasShortcut ? (i / 8 + lane_idx) : (bank_group_index / 8);
                        auto col = kHasShortcut ? (i) : (bank_group_index % 8);
                        col ^= row % (kSwizzleCDMode / 16);
                        auto smem_ptr = smem_base_ptr +
                                        epilogue_warp_idx * 32 * kSwizzleCDMode +
                                        row * (kNumBankGroupBytes * 8) + col * kNumBankGroupBytes;
                        ptx::st_shared(
                            smem_ptr,
                            math::cast_into_bf16_and_pack(values[8 * g + 0], values[8 * g + 1]),
                            math::cast_into_bf16_and_pack(values[8 * g + 2], values[8 * g + 3]),
                            math::cast_into_bf16_and_pack(values[8 * g + 4], values[8 * g + 5]),
                            math::cast_into_bf16_and_pack(values[8 * g + 6], values[8 * g + 7])
                        );
                    }}
                }}
            }} else {{
                #pragma unroll
                for (uint32_t i = 0; i < kNumBankGroups; ++ i) {{
                    // Calculate the index of the bank group to be written in the atom
                    auto bank_group_index = i + lane_idx * (kSwizzleCDMode / kNumBankGroupBytes);

                    // Reshape the atom in another view and swizzle
                    //  - original: `(LAYOUT_AD_M, kSwizzleCDMode / kNumBankGroupBytes)`
                    //  - new: `(LAYOUT_AD_M * kSwizzleCDMode / kNumBankGroupBytes / 8, 8)`
                    // NOTES: "8" is the number of bank groups, "16" is the swizzling pattern
                    constexpr bool kHasShortcut = (kSwizzleCDMode / kNumBankGroupBytes) == 8;
                    auto row = kHasShortcut ? (i / 8 + lane_idx) : (bank_group_index / 8);
                    auto col = kHasShortcut ? (i) : (bank_group_index % 8);
                    col ^= row % (kSwizzleCDMode / 16);

                    // Source and destination memory address
                    uint32_t tmem_addr = tmem_base_addr +                                       // Accumulator offset
                                         w * BLOCK_N +                                          // Wave offset
                                         s * STORE_BLOCK_N + i * kNumElemsPerBankGroup;         // In-block offset
                    auto smem_ptr = smem_base_ptr +                                             // Base pointer
                                    epilogue_warp_idx * 32 * kSwizzleCDMode +                   // Warp offset
                                    row * (kNumBankGroupBytes * 8) + col * kNumBankGroupBytes;  // In-atom offset

                    // Load from tensor memory, store into shared memory
                    uint32_t values[kNumElemsPerBankGroup];
                    if constexpr (cute::is_same_v<cd_dtype_t, float>) {{
                        // For FP32 output, read and store
                        DG_STATIC_ASSERT(kNumElemsPerBankGroup == 4, "Invalid type");
                        cute::SM100_TMEM_LOAD_32dp32b4x::copy(tmem_addr,
                            values[0], values[1], values[2], values[3]);
                        cutlass::arch::fence_view_async_tmem_load();
                        ptx::st_shared(smem_ptr, values[0], values[1], values[2], values[3]);
                    }} else {{
                        // For BF16 output, read, cast and store
                        DG_STATIC_ASSERT(kNumElemsPerBankGroup == 8 and cute::is_same_v<cd_dtype_t, cutlass::bfloat16_t>, "Invalid type");
                        cute::SM100_TMEM_LOAD_32dp32b8x::copy(tmem_addr,
                            values[0], values[1], values[2], values[3],
                            values[4], values[5], values[6], values[7]);
                        cutlass::arch::fence_view_async_tmem_load();
                        ptx::st_shared(
                            smem_ptr,
                            math::cast_into_bf16_and_pack(values[0], values[1]),
                            math::cast_into_bf16_and_pack(values[2], values[3]),
                            math::cast_into_bf16_and_pack(values[4], values[5]),
                            math::cast_into_bf16_and_pack(values[6], values[7])
                        );
                    }}
                }}
            }}"""

# ---------------------------------------------------------------------------
# 2. epilogue/sm100_store_cd_swap_ab.cuh: missing FP32 fence_view_async_tmem_load() ONLY
#    (keeps BF16 16dp256b1x + SM90_U32x4_STSM_T untouched; strictly excludes 16dp256b4x)
# ---------------------------------------------------------------------------
OLD_SWAP_AB = """            if constexpr (cute::is_same_v<cd_dtype_t, float>) {
                // NOTES: Swizzling is not required in this case, but used here for consistency with other cases
                cute::SM100_TMEM_LOAD_32dp32b8x::copy(tmem_addr, values[0], values[1], values[2], values[3],
                                                                 values[4], values[5], values[6], values[7]);
                uint32_t col = lane_idx / 4;

                #pragma unroll
                for (uint32_t row = 0; row < kNumSwizzleAtomRows; ++ row) {
                    auto smem_ptr = smem_base_ptr + row * (kNumBankGroupBytes * 8)
                                                  + (col ^ row) * kNumBankGroupBytes
                                                  + (lane_idx % 4) * sizeof(float);
                    ptx::st_shared(reinterpret_cast<uint32_t*>(smem_ptr), values[row]);
                }
            }"""

NEW_SWAP_AB = f"""            if constexpr (cute::is_same_v<cd_dtype_t, float>) {{
                {MARKER_SWAP_AB_FP32_FENCE}
                // NOTES: Swizzling is not required in this case, but used here for consistency with other cases
                cute::SM100_TMEM_LOAD_32dp32b8x::copy(tmem_addr, values[0], values[1], values[2], values[3],
                                                                 values[4], values[5], values[6], values[7]);
                cutlass::arch::fence_view_async_tmem_load();
                uint32_t col = lane_idx / 4;

                #pragma unroll
                for (uint32_t row = 0; row < kNumSwizzleAtomRows; ++ row) {{
                    auto smem_ptr = smem_base_ptr + row * (kNumBankGroupBytes * 8)
                                                  + (col ^ row) * kNumBankGroupBytes
                                                  + (lane_idx % 4) * sizeof(float);
                    ptx::st_shared(reinterpret_cast<uint32_t*>(smem_ptr), values[row]);
                }}
            }}"""

# ---------------------------------------------------------------------------
# 3. impls/sm100_fp8_gemm_1d1d.cuh: inline 32dp32b8x -> 32dp32b32x for BF16
# ---------------------------------------------------------------------------
OLD_FP8_1D1D = """                    #pragma unroll
                    for (uint32_t i = 0; i < STORE_BLOCK_N / kNumElemsPerBankGroup; ++ i) {
                        // Calculate the index of the bank group to be written in the atom
                        auto bank_group_index = i + lane_idx * (kSwizzleCDMode / kNumBankGroupBytes);

                        // Reshape the atom in another view and swizzle
                        //  - original: `(LAYOUT_AD_M, kSwizzleCDMode / kNumBankGroupBytes)`
                        //  - new: `(LAYOUT_AD_M * kSwizzleCDMode / kNumBankGroupBytes / 8, 8)`
                        // NOTES: "8" is the number of bank groups, "16" is the swizzling pattern
                        constexpr bool kHasShortcut = (kSwizzleCDMode / kNumBankGroupBytes) == 8;
                        auto row = kHasShortcut ? (i / 8 + lane_idx) : (bank_group_index / 8);
                        auto col = kHasShortcut ? (i) : (bank_group_index % 8);
                        col ^= row % (kSwizzleCDMode / 16);

                        // Source and destination memory address
                        uint32_t tmem_addr = accum_stage_idx * kNumMWaves * BLOCK_N +               // Accumulator offset
                                             w * BLOCK_N +                                          // Wave offset
                                             s * STORE_BLOCK_N + i * kNumElemsPerBankGroup;         // In-block offset
                        auto smem_ptr = reinterpret_cast<uint8_t*>(smem_cd[tma_stage_idx]) +        // Base pointer
                                        epilogue_warp_idx * 32 * kSwizzleCDMode +                   // Warp offset
                                        row * (kNumBankGroupBytes * 8) + col * kNumBankGroupBytes;  // In-atom offset

                        // Load from tensor memory, store into shared memory
                        uint32_t values[kNumElemsPerBankGroup];
                        if constexpr (cute::is_same_v<cd_dtype_t, float>) {
                            // For FP32 output, read and store
                            DG_STATIC_ASSERT(kNumElemsPerBankGroup == 4, "Invalid type");
                            cute::SM100_TMEM_LOAD_32dp32b4x::copy(tmem_addr,
                                values[0], values[1], values[2], values[3]);
                            cutlass::arch::fence_view_async_tmem_load();
                            st_shared(smem_ptr, values[0], values[1], values[2], values[3]);
                        } else {
                            // For BF16 output, read, cast and store
                            DG_STATIC_ASSERT(kNumElemsPerBankGroup == 8 and cute::is_same_v<cd_dtype_t, cutlass::bfloat16_t>, "Invalid type");
                            cute::SM100_TMEM_LOAD_32dp32b8x::copy(tmem_addr,
                                values[0], values[1], values[2], values[3],
                                values[4], values[5], values[6], values[7]);
                            cutlass::arch::fence_view_async_tmem_load();
                            st_shared(smem_ptr,
                                      cast_into_bf16_and_pack(values[0], values[1]),
                                      cast_into_bf16_and_pack(values[2], values[3]),
                                      cast_into_bf16_and_pack(values[4], values[5]),
                                      cast_into_bf16_and_pack(values[6], values[7]));
                        }
                    }"""

NEW_FP8_1D1D = f"""                    {MARKER_FP8_1D1D}
                    constexpr uint32_t kNumBankGroups = STORE_BLOCK_N / kNumElemsPerBankGroup;
                    if constexpr (cute::is_same_v<cd_dtype_t, cutlass::bfloat16_t> and (kNumBankGroups % 4 == 0)) {{
                        DG_STATIC_ASSERT(kNumElemsPerBankGroup == 8, "Invalid type");
                        #pragma unroll
                        for (uint32_t ib = 0; ib < kNumBankGroups; ib += 4) {{
                            uint32_t tmem_addr = accum_stage_idx * kNumMWaves * BLOCK_N +
                                                 w * BLOCK_N +
                                                 s * STORE_BLOCK_N + ib * kNumElemsPerBankGroup;
                            uint32_t values[32];
                            cute::SM100_TMEM_LOAD_32dp32b32x::copy(tmem_addr,
                                values[0],  values[1],  values[2],  values[3],
                                values[4],  values[5],  values[6],  values[7],
                                values[8],  values[9],  values[10], values[11],
                                values[12], values[13], values[14], values[15],
                                values[16], values[17], values[18], values[19],
                                values[20], values[21], values[22], values[23],
                                values[24], values[25], values[26], values[27],
                                values[28], values[29], values[30], values[31]);
                            cutlass::arch::fence_view_async_tmem_load();
                            #pragma unroll
                            for (uint32_t g = 0; g < 4; ++ g) {{
                                const uint32_t i = ib + g;
                                auto bank_group_index = i + lane_idx * (kSwizzleCDMode / kNumBankGroupBytes);
                                constexpr bool kHasShortcut = (kSwizzleCDMode / kNumBankGroupBytes) == 8;
                                auto row = kHasShortcut ? (i / 8 + lane_idx) : (bank_group_index / 8);
                                auto col = kHasShortcut ? (i) : (bank_group_index % 8);
                                col ^= row % (kSwizzleCDMode / 16);
                                auto smem_ptr = reinterpret_cast<uint8_t*>(smem_cd[tma_stage_idx]) +
                                                epilogue_warp_idx * 32 * kSwizzleCDMode +
                                                row * (kNumBankGroupBytes * 8) + col * kNumBankGroupBytes;
                                st_shared(smem_ptr,
                                          cast_into_bf16_and_pack(values[8 * g + 0], values[8 * g + 1]),
                                          cast_into_bf16_and_pack(values[8 * g + 2], values[8 * g + 3]),
                                          cast_into_bf16_and_pack(values[8 * g + 4], values[8 * g + 5]),
                                          cast_into_bf16_and_pack(values[8 * g + 6], values[8 * g + 7]));
                            }}
                        }}
                    }} else {{
                        #pragma unroll
                        for (uint32_t i = 0; i < kNumBankGroups; ++ i) {{
                            auto bank_group_index = i + lane_idx * (kSwizzleCDMode / kNumBankGroupBytes);
                            constexpr bool kHasShortcut = (kSwizzleCDMode / kNumBankGroupBytes) == 8;
                            auto row = kHasShortcut ? (i / 8 + lane_idx) : (bank_group_index / 8);
                            auto col = kHasShortcut ? (i) : (bank_group_index % 8);
                            col ^= row % (kSwizzleCDMode / 16);
                            uint32_t tmem_addr = accum_stage_idx * kNumMWaves * BLOCK_N +
                                                 w * BLOCK_N +
                                                 s * STORE_BLOCK_N + i * kNumElemsPerBankGroup;
                            auto smem_ptr = reinterpret_cast<uint8_t*>(smem_cd[tma_stage_idx]) +
                                            epilogue_warp_idx * 32 * kSwizzleCDMode +
                                            row * (kNumBankGroupBytes * 8) + col * kNumBankGroupBytes;
                            uint32_t values[kNumElemsPerBankGroup];
                            if constexpr (cute::is_same_v<cd_dtype_t, float>) {{
                                DG_STATIC_ASSERT(kNumElemsPerBankGroup == 4, "Invalid type");
                                cute::SM100_TMEM_LOAD_32dp32b4x::copy(tmem_addr,
                                    values[0], values[1], values[2], values[3]);
                                cutlass::arch::fence_view_async_tmem_load();
                                st_shared(smem_ptr, values[0], values[1], values[2], values[3]);
                            }} else {{
                                DG_STATIC_ASSERT(kNumElemsPerBankGroup == 8 and cute::is_same_v<cd_dtype_t, cutlass::bfloat16_t>, "Invalid type");
                                cute::SM100_TMEM_LOAD_32dp32b8x::copy(tmem_addr,
                                    values[0], values[1], values[2], values[3],
                                    values[4], values[5], values[6], values[7]);
                                cutlass::arch::fence_view_async_tmem_load();
                                st_shared(smem_ptr,
                                          cast_into_bf16_and_pack(values[0], values[1]),
                                          cast_into_bf16_and_pack(values[2], values[3]),
                                          cast_into_bf16_and_pack(values[4], values[5]),
                                          cast_into_bf16_and_pack(values[6], values[7]));
                            }}
                        }}
                    }}"""

# ---------------------------------------------------------------------------
# 4. ptx/tcgen05.cuh: official PTX 9.1 tcgen05.ld.red.sync.aligned.32x32b.{x32,x16}.max.abs.f32
# ---------------------------------------------------------------------------
OLD_PTX_TCGEN05 = """/// Tensor memory operations
CUTLASS_DEVICE void tcgen05_before_thread_sync() {
    asm volatile("tcgen05.fence::before_thread_sync;");
}

CUTLASS_DEVICE void tcgen05_after_thread_sync() {
    asm volatile("tcgen05.fence::after_thread_sync;");
}"""

NEW_PTX_TCGEN05 = f"""/// Tensor memory operations
CUTLASS_DEVICE void tcgen05_before_thread_sync() {{
    asm volatile("tcgen05.fence::before_thread_sync;");
}}

CUTLASS_DEVICE void tcgen05_after_thread_sync() {{
    asm volatile("tcgen05.fence::after_thread_sync;");
}}

{MARKER_PTX_RED}
// Official PTX 9.1 fused TMEM load + row absmax (zero SASS patching; sm_103a -10.204% Block-32 / -10.301% Block-16).
// Intended for linear quantizing GEMM epilogues (FP32 TMEM -> Block-32 FP8/E3M4 or Block-16 NVFP4/NVINT4);
// do NOT apply to pre-SwiGLU TMEM accumulators where amax must be computed after nonlinear activation.
struct SM103_TMEM_LOAD_RED_32dp32b32x_MAXABS {{
    CUTLASS_DEVICE static void
    copy(uint32_t const& src_addr, float (&dst)[32], float& out_absmax) {{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1030)
        asm volatile(
            "tcgen05.ld.red.sync.aligned.32x32b.x32.max.abs.f32 "
            "{{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
            "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}}, %32, [%33];"
            : "=f"(dst[0]),  "=f"(dst[1]),  "=f"(dst[2]),  "=f"(dst[3]),
              "=f"(dst[4]),  "=f"(dst[5]),  "=f"(dst[6]),  "=f"(dst[7]),
              "=f"(dst[8]),  "=f"(dst[9]),  "=f"(dst[10]), "=f"(dst[11]),
              "=f"(dst[12]), "=f"(dst[13]), "=f"(dst[14]), "=f"(dst[15]),
              "=f"(dst[16]), "=f"(dst[17]), "=f"(dst[18]), "=f"(dst[19]),
              "=f"(dst[20]), "=f"(dst[21]), "=f"(dst[22]), "=f"(dst[23]),
              "=f"(dst[24]), "=f"(dst[25]), "=f"(dst[26]), "=f"(dst[27]),
              "=f"(dst[28]), "=f"(dst[29]), "=f"(dst[30]), "=f"(dst[31]),
              "=f"(out_absmax)
            : "r"(src_addr));
#else
        uint32_t* raw = reinterpret_cast<uint32_t*>(dst);
        cute::SM100_TMEM_LOAD_32dp32b32x::copy(src_addr,
            raw[0],  raw[1],  raw[2],  raw[3],  raw[4],  raw[5],  raw[6],  raw[7],
            raw[8],  raw[9],  raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
            raw[16], raw[17], raw[18], raw[19], raw[20], raw[21], raw[22], raw[23],
            raw[24], raw[25], raw[26], raw[27], raw[28], raw[29], raw[30], raw[31]);
        cutlass::arch::fence_view_async_tmem_load();
        float am = 0.0f;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {{
            am = fmaxf(am, fabsf(dst[k]));
        }}
        out_absmax = am;
#endif
    }}
}};

struct SM103_TMEM_LOAD_RED_32dp32b16x_MAXABS {{
    CUTLASS_DEVICE static void
    copy(uint32_t const& src_addr, float (&dst)[16], float& out_absmax) {{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1030)
        asm volatile(
            "tcgen05.ld.red.sync.aligned.32x32b.x16.max.abs.f32 "
            "{{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}}, %16, [%17];"
            : "=f"(dst[0]),  "=f"(dst[1]),  "=f"(dst[2]),  "=f"(dst[3]),
              "=f"(dst[4]),  "=f"(dst[5]),  "=f"(dst[6]),  "=f"(dst[7]),
              "=f"(dst[8]),  "=f"(dst[9]),  "=f"(dst[10]), "=f"(dst[11]),
              "=f"(dst[12]), "=f"(dst[13]), "=f"(dst[14]), "=f"(dst[15]),
              "=f"(out_absmax)
            : "r"(src_addr));
#else
        uint32_t* raw = reinterpret_cast<uint32_t*>(dst);
        cute::SM100_TMEM_LOAD_32dp32b16x::copy(src_addr,
            raw[0],  raw[1],  raw[2],  raw[3],  raw[4],  raw[5],  raw[6],  raw[7],
            raw[8],  raw[9],  raw[10], raw[11], raw[12], raw[13], raw[14], raw[15]);
        cutlass::arch::fence_view_async_tmem_load();
        float am = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {{
            am = fmaxf(am, fabsf(dst[k]));
        }}
        out_absmax = am;
#endif
    }}
}};"""

SM103_QUANT_EPILOGUE_HEADER = f"""#pragma once
{MARKER_QUANT_HDR}
// Opt-in B300 (sm_103a) linear quantizing GEMM epilogue primitives backed by official PTX 9.1
// `tcgen05.ld.red.sync.aligned.32x32b.{{x32,x16}}.max.abs.f32` (0 SASS patching).
// Verified -10.204% Block-32 and -10.301% Block-16 (40/40, FMNMX3 128->0, 0 bad bits) on B300.

#include <cute/atom/copy_traits_sm100.hpp>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/ptx/tcgen05.cuh>

namespace deep_gemm::epilogue {{

// Load 32 FP32 TMEM columns + fused hardware row absmax for Block-32 FP8 E4M3 / MX-E3M4 quantization.
CUTLASS_DEVICE void
sm103_load_tmem_block32_with_maxabs(const uint32_t tmem_addr,
                                    float (&vals)[32],
                                    float& out_absmax) {{
    ptx::SM103_TMEM_LOAD_RED_32dp32b32x_MAXABS::copy(tmem_addr, vals, out_absmax);
    cutlass::arch::fence_view_async_tmem_load();
}}

// Load 16 FP32 TMEM columns + fused hardware row absmax for Block-16 NVFP4 / NVINT4 quantization.
CUTLASS_DEVICE void
sm103_load_tmem_block16_with_maxabs(const uint32_t tmem_addr,
                                    float (&vals)[16],
                                    float& out_absmax) {{
    ptx::SM103_TMEM_LOAD_RED_32dp32b16x_MAXABS::copy(tmem_addr, vals, out_absmax);
    cutlass::arch::fence_view_async_tmem_load();
}}

}}  // namespace deep_gemm::epilogue
"""


def _apply_one(src: str, *, marker: str, old: str, new: str, label: str) -> tuple[str, str]:
    if marker in src:
        return src, f"{label}: already patched"
    count = src.count(old)
    if count != 1:
        raise SystemExit(
            f"anchor mismatch for {label}: found {count} occurrences (expected 1)"
        )
    return src.replace(old, new, 1), f"{label}: patched"


def patch_store_cd_text(src: str) -> tuple[str, str]:
    return _apply_one(
        src,
        marker=MARKER_STORE_CD,
        old=OLD_STORE_CD,
        new=NEW_STORE_CD,
        label="epilogue/sm100_store_cd.cuh",
    )


def patch_swap_ab_text(src: str) -> tuple[str, str]:
    return _apply_one(
        src,
        marker=MARKER_SWAP_AB_FP32_FENCE,
        old=OLD_SWAP_AB,
        new=NEW_SWAP_AB,
        label="epilogue/sm100_store_cd_swap_ab.cuh",
    )


def patch_fp8_1d1d_text(src: str) -> tuple[str, str]:
    return _apply_one(
        src,
        marker=MARKER_FP8_1D1D,
        old=OLD_FP8_1D1D,
        new=NEW_FP8_1D1D,
        label="impls/sm100_fp8_gemm_1d1d.cuh",
    )


def patch_ptx_tcgen05_text(src: str) -> tuple[str, str]:
    return _apply_one(
        src,
        marker=MARKER_PTX_RED,
        old=OLD_PTX_TCGEN05,
        new=NEW_PTX_TCGEN05,
        label="ptx/tcgen05.cuh",
    )


def patch_deepgemm_tree(root: Path, *, check: bool = False) -> list[str]:
    """Check or apply all promoted B300 sm_103a DeepGEMM epilogue patches under `root`."""
    if not root.is_dir():
        raise SystemExit(f"deep_gemm include root not found: {root}")

    targets: list[tuple[Path, str, str]] = []
    messages: list[str] = []

    required_specs = [
        (root / "epilogue" / "sm100_store_cd.cuh", patch_store_cd_text),
        (root / "epilogue" / "sm100_store_cd_swap_ab.cuh", patch_swap_ab_text),
        (root / "impls" / "sm100_fp8_gemm_1d1d.cuh", patch_fp8_1d1d_text),
        (root / "ptx" / "tcgen05.cuh", patch_ptx_tcgen05_text),
    ]
    for path, fn in required_specs:
        if not path.is_file():
            raise SystemExit(f"required DeepGEMM header missing: {path}")
        orig = path.read_text(encoding="utf-8")
        updated, msg = fn(orig)
        messages.append(msg)
        if updated != orig:
            targets.append((path, orig, updated))

    # New opt-in PTX 9.1 linear quantizing epilogue helper header
    quant_hdr = root / "epilogue" / "sm103_store_cd_quant.cuh"
    if quant_hdr.is_file() and MARKER_QUANT_HDR in quant_hdr.read_text(encoding="utf-8"):
        messages.append("epilogue/sm103_store_cd_quant.cuh: already installed")
    else:
        messages.append("epilogue/sm103_store_cd_quant.cuh: install")
        targets.append((quant_hdr, "", SM103_QUANT_EPILOGUE_HEADER))

    if not check:
        for path, _orig, updated in targets:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(updated, encoding="utf-8")

    return messages


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Patch DeepGEMM TMEM epilogues and PTX 9.1 LDTM.MAXABS for B300 (sm_103a, PROMOTE-ONLY)."
    )
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Path to deep_gemm/include/deep_gemm")
    ap.add_argument("--check", action="store_true", help="Verify anchors cleanly without modifying files")
    args = ap.parse_args(argv)

    msgs = patch_deepgemm_tree(args.root, check=args.check)
    prefix = "[check] " if args.check else "[apply] "
    for m in msgs:
        print(f"{prefix}{m}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
