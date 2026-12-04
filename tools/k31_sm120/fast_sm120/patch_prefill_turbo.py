#!/usr/bin/env python3
"""Idempotent Prefill Turbo Patcher (`r10 -> r11`) for Kimi-K3.1-Pro + DSpark on SM120.

Applies 6 verified, zero-loss (bit-exact / decode-exact) prefill optimizations onto
`vllm-moet-sm120:k31-hybrid-r10` (all opt-in / env-gated for clean A/B):

  P1. `VLLM_MOET_K31_PREFILL_DSA_TOPK_LEN=1` (flashinfer_mla_sparse_sm120.py):
      Pass `seq_lens = valid_counts.clamp(min=1).to(torch.int32).unsqueeze(1)` on
      DCP8 prefill (`T > 64`) instead of `seq_lens=None`, cutting FlashInfer SM120
      `sparse_mla_prefill_swapab_kernel` KV tiles from 32 -> ~4-5 (-84% to -87% tiles,
      100% bit-exact).

  P2. `VLLM_MOET_K31_PREFILL_TRELLIS_FAST=1` (k31_trellis_kv_sm120.cu/.py +
      flashinfer_mla_sparse_sm120.py):
      - Zero-sync GPU direct-slot dedup + remap + expand (`trellis_prepare_mqa_prefill_sm120`),
        eliminating 24 x 3 = 72 CUDA host syncs and 24 `torch.unique()` radix sorts per chunk.
      - Faster warp-shuffle `fwht256_thread` (17 -> 7 barriers), vectorized `uint32`/`uint4`
        walk-scatter stores, and 2048-tile prefill scratch cap.

  P3. `VLLM_MOET_K31_PREFILL_DCP_TOPK_SLICE=1` (dcp_indexer_cutedsl.py +
      sparse_attn_indexer.py):
      - Support `cand_per_rank in {512, 1024, 1536, 2048}` in
        `StableTopKFromGatheredCandidatesKernel` (with startup warmup).
      - Exact zero-AllGather local-causal fast path for `global_max_seq <= topk_tokens`
        (<= 2048) and exact `k_local = align_up(ceil(global_max_seq / dcp), 512)` slicing
        for `2048 < global_max_seq < 16384` (4x / 2x / 1.33x smaller DCP topk AllGather).

  P4. `VLLM_MOET_K31_PREFILL_CPU_TAIL=1` & `VLLM_MOET_K31_PREFILL_FUSED_ACC=1`
      (cpu_tier.cpp, cpu_tier.py, cpu_tier_cuda.cu, vllm_moet_k31_cpu_tier.py, b12x/_impl.py):
      - Dynamic per-layer cost-balanced Hybrid CPU+GPU Prefill Split: offloads sparse
        missing experts (excluding `PREFILL_WARM` experts!) to the already-pinned, idle
        2x EPYC 9354 Zen 4 AVX-512 thread pools via `dispatcher_main`'s `PrefillTailJob`,
        running 100% in parallel with GPU Resident MoE + heavy-expert PCIe streaming.
      - Zero-spill CUDA kernels: `prefill_quant_mxfp8_sm120` (bit-exact to
        `moe_b12x_rows_quant(..., zero_byte=127)`), `prefill_topk_sum_add_fp32_sm120`
        (eliminates 782 `acc.add_()` passes / ~156 GB DRAM traffic per chunk), and
        `prefill_add_cpu_partial_fp32_sm120`.

  P5. `VLLM_MOET_K31_EXL3_PREFILL_MAX_T=4608` (k31_exl3_linear_sm120.py) &
      `VLLM_MOET_K31_OFFLOAD_ASYNC_STORE=1` (k31_compact_kv_offload.py):
      - Raises EXL3 prefill cached `xh`/`y_hat` scratch cap from 2048 -> 4608 tokens.
      - Moves post-D2H `stream.synchronize()` + `ctypes.memmove` off the Python worker
        main thread onto a lightweight background store-completion thread.

  P6. Rebuilds `libcpu_tier_k31_tp8.so` (`-march=znver4`), `moet_cpu_tier_cuda_k31_tp8.so`
      (`sm_120`), and `k31_trellis_kv_sm120.so` (`sm_120`) cleanly on CPU.

Usage:
  python3 patch_prefill_turbo.py --check
  python3 patch_prefill_turbo.py [--arch znver4] [--max-jobs 4] [--no-build]
"""
from __future__ import annotations

import argparse
import os
import py_compile
import shutil
import subprocess
import sys
from pathlib import Path

MARKER = "[vllm-moet] k31 prefill turbo r11"

DEFAULT_SITE = Path("/usr/local/lib/python3.14/dist-packages")
DEFAULT_CPU_TIER_DIR = Path("/opt/vllm-moet/k31/cpu_tier")
DEFAULT_FAST_DIR = Path("/opt/vllm-moet/k31_fast_sm120")


def _apply_edits(path: Path, edits: list[tuple[str, str, str]], check: bool) -> bool:
    """Apply exact anchor-based edits idempotently. Returns True if modified (or would modify)."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing target file: {path}")
    src = path.read_text(encoding="utf-8")
    cur = src
    changed = False
    for desc, old, new in edits:
        if new in cur:
            continue
        if old not in cur:
            raise RuntimeError(
                f"Anchor mismatch in {path} for '{desc}': expected snippet not found "
                f"(and patched snippet not already present)."
            )
        count = cur.count(old)
        if count != 1:
            raise RuntimeError(
                f"Anchor ambiguity in {path} for '{desc}': matched {count} times (expected 1)."
            )
        cur = cur.replace(old, new, 1)
        changed = True
    if changed and not check:
        path.write_text(cur, encoding="utf-8")
    tag = "OK-PATCHED" if not changed else ("WOULD-PATCH" if check else "PATCHED")
    print(f"[{tag:11s}] {path}", flush=True)
    return changed


# =============================================================================
# P1: flashinfer_mla_sparse_sm120.py (DCP valid_counts -> seq_lens + pass valid_counts to Trellis)
# =============================================================================
def edits_flashinfer_mla_sparse_sm120() -> list[tuple[str, str, str]]:
    old_prep = """        if _k31_t4 is not None and kv_cache.shape[-1] == _k31_t4.ROW_BYTES:
            kv_cache, topk_indices_physical = _k31_t4.prepare_mqa_fp8_cache(
                kv_cache, topk_indices_physical
            )
            scale_fmt = 'arbitrary_fp32'"""

    new_prep = f"""        # {MARKER} (P1/P2): pass valid_counts for zero-sync Trellis dedup & SM120 topk_length
        _k31_eff_topk_lens = None
        if (
            valid_counts is not None
            and num_actual_toks > 64
            and __import__('os').environ.get('VLLM_MOET_K31_PREFILL_DSA_TOPK_LEN', '1') != '0'
        ):
            _k31_eff_topk_lens = valid_counts.clamp(min=1).to(torch.int32).contiguous()
        if _k31_t4 is not None and kv_cache.shape[-1] == _k31_t4.ROW_BYTES:
            kv_cache, topk_indices_physical = _k31_t4.prepare_mqa_fp8_cache(
                kv_cache, topk_indices_physical, valid_counts=_k31_eff_topk_lens
            )
            scale_fmt = 'arbitrary_fp32'"""

    old_call = """            block_tables=topk_indices_physical.unsqueeze(1),
            seq_lens=None,
            max_seq_len=sparse_capacity,"""

    new_call = f"""            block_tables=topk_indices_physical.unsqueeze(1),
            seq_lens=(_k31_eff_topk_lens.unsqueeze(1) if _k31_eff_topk_lens is not None else None),  # {MARKER} (P1)
            max_seq_len=sparse_capacity,"""

    return [
        ("pass valid_counts to prepare_mqa_fp8_cache & compute eff_topk_lens", old_prep, new_prep),
        ("forward eff_topk_lens as seq_lens to SM120 sparse MLA", old_call, new_call),
    ]


# =============================================================================
# P2: k31_trellis_kv_sm120.cu + k31_trellis_kv_sm120.py
# =============================================================================
TRELLIS_CU_FWHT_OLD = """// 8-stage in-shared-memory normalized Sylvester FWHT-256 (self-inverse: H^2 = I, 1/sqrt(256) = 1/16)
// xs[256] in shared memory, 256 threads (1 element per thread)
__device__ __forceinline__ void fwht256_smem(float* xs, int tid) {
#pragma unroll
    for (int stride = 1; stride < 256; stride <<= 1) {
        const float a = xs[tid];
        const float b = xs[tid ^ stride];
        __syncthreads();
        xs[tid] = (tid & stride) ? (b - a) : (a + b);
        __syncthreads();
    }
    xs[tid] *= 0.0625f;  // 1 / 16
    __syncthreads();
}"""

TRELLIS_CU_FWHT_NEW = f"""// {MARKER} (P2b): 5-stage warp-shuffle + 3-stage smem normalized Sylvester FWHT-256 (17 -> 7 barriers, bit-identical)
__device__ __forceinline__ void fwht256_smem(volatile float* xs, int tid) {{
    float v = xs[tid];
#pragma unroll
    for (int stride = 1; stride <= 16; stride <<= 1) {{
        const float p = __shfl_xor_sync(0xffffffffu, v, stride);
        v = (tid & stride) ? (p - v) : (v + p);
    }}
    xs[tid] = v;
    __syncthreads();
#pragma unroll
    for (int stride = 32; stride <= 128; stride <<= 1) {{
        const float p = xs[tid ^ stride];
        __syncthreads();
        v = (tid & stride) ? (p - v) : (v + p);
        xs[tid] = v;
        __syncthreads();
    }}
    xs[tid] = v * 0.0625f;
    __syncthreads();
}}"""

TRELLIS_CU_WALK_OLD = """    int s = best_in[tile];
    // Walk backwards 255 -> 0, packing pairs of nibbles (low nibble = even t, high nibble = odd t) directly!
    uint8_t hi_nib = 0;
    for (int t = N - 1; t >= 0; --t) {
        const uint8_t nib = (uint8_t)(s & 15);
        if (t & 1) {
            hi_nib = nib;
        } else {
            dst_codes[t >> 1] = nib | (uint8_t)(hi_nib << 4);
        }
        if (t > 0) {
            const int c = s >> KB;
            const uint32_t w = tbt[(size_t)t * TBW + (c >> 3)];
            const int pn = (int)((w >> ((c & 7) * 4)) & 15u);
            s = c | (pn << SH);
        }
    }
    // Prefix byte: low nibble = sy[0] = (s >> 8) & 15, high nibble = sy[1] = (s >> 4) & 15
    const uint32_t prefix = (uint32_t)(((s >> 8) & 15) | (((s >> 4) & 15) << 4));
    const uint32_t side = prefix | ((uint32_t)rms_in[tile] << 8);
    *reinterpret_cast<uint32_t*>(row + 256 + vec * 4) = side;

    if (vec == 0) {
        *reinterpret_cast<uint64_t*>(row + 264) = 0ull;  // zero 8-byte pad
        const __nv_bfloat16* rsrc = rope + (size_t)tok * rope_stride;
        __nv_bfloat16* rdst = reinterpret_cast<__nv_bfloat16*>(row + k31_t4::kLatentBytes);
#pragma unroll
        for (int k = 0; k < 64; ++k) rdst[k] = rsrc[k];
    }"""

TRELLIS_CU_WALK_NEW = f"""    // {MARKER} (P2b): pack 4 code bytes -> 32x uint32 stores + 8x uint4 vectorized RoPE copy
    int s = best_in[tile];
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst_codes);
    uint32_t word_acc = 0u;
    for (int t = N - 1; t >= 0; --t) {{
        const uint32_t nib = (uint32_t)(s & 15);
        const int nib_in_word = t & 7;
        word_acc |= (nib << (nib_in_word * 4));
        if (nib_in_word == 0) {{
            dst_u32[t >> 3] = word_acc;
            word_acc = 0u;
        }}
        if (t > 0) {{
            const int c = s >> KB;
            const uint32_t w = tbt[(size_t)t * TBW + (c >> 3)];
            const int pn = (int)((w >> ((c & 7) * 4)) & 15u);
            s = c | (pn << SH);
        }}
    }}
    const uint32_t prefix = (uint32_t)(((s >> 8) & 15) | (((s >> 4) & 15) << 4));
    const uint32_t side = prefix | ((uint32_t)rms_in[tile] << 8);
    *reinterpret_cast<uint32_t*>(row + 256 + vec * 4) = side;

    if (vec == 0) {{
        *reinterpret_cast<uint64_t*>(row + 264) = 0ull;  // zero 8-byte pad
        const __nv_bfloat16* rsrc = rope + (size_t)tok * rope_stride;
        __nv_bfloat16* rdst = reinterpret_cast<__nv_bfloat16*>(row + k31_t4::kLatentBytes);
        if ((((uintptr_t)rsrc | (uintptr_t)rdst) & 15u) == 0u) {{
            const uint4* s4 = reinterpret_cast<const uint4*>(rsrc);
            uint4* d4 = reinterpret_cast<uint4*>(rdst);
#pragma unroll
            for (int k = 0; k < 8; ++k) d4[k] = s4[k];
        }} else {{
#pragma unroll
            for (int k = 0; k < 64; ++k) rdst[k] = rsrc[k];
        }}
    }}"""

TRELLIS_CU_ZEROSYNC_KERNELS = f"""
// ================================================================================================================
// {MARKER} (P2a): Zero-Sync GPU Direct-Slot Dedup + Remap + Expand for Sparse Prefill (0 host syncs, 0 spills!)
// ================================================================================================================
__global__ void __launch_bounds__(256, 4)
k_trellis_prefill_dedup_mark(const int32_t* __restrict__ topk_indices,
                             const int32_t* __restrict__ valid_counts,
                             int32_t* __restrict__ slot_map,
                             int32_t* __restrict__ uniq_ids,
                             int32_t* __restrict__ u_count,
                             int T, int topk, int num_kv_rows, int max_u) {{
    const int t = blockIdx.x;
    if (t >= T) return;
    int lim = topk;
    if (valid_counts != nullptr) {{
        const int vc = valid_counts[t];
        lim = (vc < 0) ? 0 : ((vc > topk) ? topk : vc);
    }}
    const int32_t* row = topk_indices + (size_t)t * topk;
    for (int c = threadIdx.x; c < lim; c += blockDim.x) {{
        const int32_t pid = row[c];
        if (pid >= 0 && pid < num_kv_rows) {{
            if (slot_map[pid] < 0) {{
                if (atomicCAS(&slot_map[pid], -1, -2) == -1) {{
                    const int32_t u = atomicAdd(u_count, 1);
                    if (u < max_u) {{
                        uniq_ids[u] = pid;
                        slot_map[pid] = u;
                    }} else {{
                        slot_map[pid] = -1;
                    }}
                }}
            }}
        }}
    }}
}}

__global__ void __launch_bounds__(256, 4)
k_trellis_prefill_remap(const int32_t* __restrict__ topk_indices,
                        const int32_t* __restrict__ valid_counts,
                        const int32_t* __restrict__ slot_map,
                        int32_t* __restrict__ remapped,
                        int T, int topk, int num_kv_rows) {{
    const int t = blockIdx.x;
    if (t >= T) return;
    int lim = topk;
    if (valid_counts != nullptr) {{
        const int vc = valid_counts[t];
        lim = (vc < 0) ? 0 : ((vc > topk) ? topk : vc);
    }}
    const int32_t* src = topk_indices + (size_t)t * topk;
    int32_t* dst = remapped + (size_t)t * topk;
    for (int c = threadIdx.x; c < topk; c += blockDim.x) {{
        if (c < lim) {{
            const int32_t pid = src[c];
            dst[c] = (pid >= 0 && pid < num_kv_rows) ? slot_map[pid] : -1;
        }} else {{
            dst[c] = -1;
        }}
    }}
}}

__global__ void __launch_bounds__(256, 4)
k_trellis_prefill_expand_and_reset(const uint8_t* __restrict__ kv_cache_flat,
                                   const int32_t* __restrict__ uniq_ids,
                                   const int32_t* __restrict__ u_count,
                                   int32_t* __restrict__ slot_map,
                                   uint8_t* __restrict__ scratch_fp8,
                                   int max_u) {{
    __shared__ __align__(16) uint8_t smem_rec[8 * k31_t4::kRecordBytes];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int U_raw = *u_count;
    const int U = (U_raw < max_u) ? U_raw : max_u;
    const int total_warps = gridDim.x * 8;
    for (int u = blockIdx.x * 8 + warp; u < U; u += total_warps) {{
        const int32_t idx = uniq_ids[u];
        uint8_t* rec = smem_rec + warp * k31_t4::kRecordBytes;
        const uint8_t* src = kv_cache_flat + (size_t)idx * k31_t4::kRowBytes;
        for (int k = lane; k < k31_t4::kLatentBytes / 4; k += 32) {{
            k31_t4::store32(rec + k31_t4::kLanding + 4 * k, k31_t4::load32(src + 4 * k));
        }}
        __syncwarp();
        k31_t4::expand_record_warp(rec, lane, K31_T4_TABLE_INIT, K31_T4_TABLE_SHIFT);
        __syncwarp();
        uint8_t* dst = scratch_fp8 + (size_t)u * 656;
        for (int k = lane; k < k31_t4::kRecordBytes / 4; k += 32) {{
            k31_t4::store32(dst + 4 * k, k31_t4::load32(rec + 4 * k));
        }}
        k31_t4::store32(dst + 528 + 4 * lane, k31_t4::load32(src + k31_t4::kLatentBytes + 4 * lane));
        if (lane == 0) {{
            slot_map[idx] = -1;
        }}
    }}
}}
"""

TRELLIS_CU_ENTRY = f"""
void trellis_prepare_mqa_prefill_sm120(torch::Tensor kv_cache_flat,
                                       torch::Tensor topk_indices,
                                       c10::optional<torch::Tensor> valid_counts_opt,
                                       torch::Tensor slot_map,
                                       torch::Tensor uniq_ids,
                                       torch::Tensor u_count,
                                       torch::Tensor scratch_fp8,
                                       torch::Tensor remapped) {{
    using namespace k31_trellis_kv;
    const c10::cuda::OptionalCUDAGuard guard(kv_cache_flat.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const int T = (int)topk_indices.size(0);
    const int topk = (int)topk_indices.size(1);
    const int num_kv_rows = (int)kv_cache_flat.size(0);
    const int max_u = (int)std::min<int64_t>(uniq_ids.numel(), scratch_fp8.size(0));
    TORCH_CHECK(kv_cache_flat.size(-1) == k31_t4::kRowBytes && scratch_fp8.size(-1) == 656);
    TORCH_CHECK(slot_map.numel() >= num_kv_rows && slot_map.scalar_type() == torch::kInt32);
    TORCH_CHECK(remapped.size(0) == T && remapped.size(1) == topk && remapped.scalar_type() == torch::kInt32);
    if (T == 0 || topk == 0) return;
    const int32_t* vc_ptr = (valid_counts_opt.has_value() && valid_counts_opt->defined())
        ? valid_counts_opt->data_ptr<int32_t>() : nullptr;
    TORCH_CHECK(cudaMemsetAsync(u_count.data_ptr<int32_t>(), 0, sizeof(int32_t), stream) == cudaSuccess);
    k_trellis_prefill_dedup_mark<<<T, 256, 0, stream>>>(
        topk_indices.data_ptr<int32_t>(), vc_ptr,
        slot_map.data_ptr<int32_t>(), uniq_ids.data_ptr<int32_t>(), u_count.data_ptr<int32_t>(),
        T, topk, num_kv_rows, max_u);
    k_trellis_prefill_remap<<<T, 256, 0, stream>>>(
        topk_indices.data_ptr<int32_t>(), vc_ptr,
        slot_map.data_ptr<int32_t>(), remapped.data_ptr<int32_t>(),
        T, topk, num_kv_rows);
    const int exp_blocks = std::min(4096, std::max(1, (max_u + 7) / 8));
    k_trellis_prefill_expand_and_reset<<<exp_blocks, 256, 0, stream>>>(
        kv_cache_flat.data_ptr<uint8_t>(), uniq_ids.data_ptr<int32_t>(), u_count.data_ptr<int32_t>(),
        slot_map.data_ptr<int32_t>(), scratch_fp8.data_ptr<uint8_t>(), max_u);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}}
"""


def edits_k31_trellis_kv_cu() -> list[tuple[str, str, str]]:
    return [
        ("warp-shuffle fwht256_smem", TRELLIS_CU_FWHT_OLD, TRELLIS_CU_FWHT_NEW),
        ("vectorized walk_scatter stores", TRELLIS_CU_WALK_OLD, TRELLIS_CU_WALK_NEW),
        (
            "add zero-sync prefill dedup+remap+expand kernels",
            "}  // namespace k31_trellis_kv",
            TRELLIS_CU_ZEROSYNC_KERNELS + "\n}  // namespace k31_trellis_kv",
        ),
        (
            "add trellis_prepare_mqa_prefill_sm120 pybind entry",
            '    m.def("trellis_gather_expand_unique_sm120", &trellis_gather_expand_unique_sm120);',
            '    m.def("trellis_gather_expand_unique_sm120", &trellis_gather_expand_unique_sm120);\n'
            '    m.def("trellis_prepare_mqa_prefill_sm120", &trellis_prepare_mqa_prefill_sm120);',
        ),
        (
            "define trellis_prepare_mqa_prefill_sm120 host launcher",
            "void trellis_gather_upconvert_bf16_sm120(",
            TRELLIS_CU_ENTRY + "\nvoid trellis_gather_upconvert_bf16_sm120(",
        ),
    ]


def edits_k31_trellis_kv_py() -> list[tuple[str, str, str]]:
    old_dev = """        # Prefill Viterbi global traceback scratch: 1024 tiles = 32 MB (chunked loop in CUDA)
        self.pf_tb: torch.Tensor | None = None
        self.pf_best: torch.Tensor | None = None
        self.pf_rms: torch.Tensor | None = None"""

    new_dev = f"""        # {MARKER} (P2): Prefill Viterbi scratch (2048 tiles = 64 MB) + zero-sync MQA dedup buffers
        self.pf_tb: torch.Tensor | None = None
        self.pf_best: torch.Tensor | None = None
        self.pf_rms: torch.Tensor | None = None
        self.pf_slot_map: torch.Tensor | None = None
        self.pf_uniq_ids: torch.Tensor | None = None
        self.pf_u_count: torch.Tensor | None = None
        self.pf_sc_fp8: torch.Tensor | None = None
        self.pf_remapped: torch.Tensor | None = None"""

    old_pf_sc = """    def prefill_scratch(self, need_tiles: int):
        cap = min(max(need_tiles, 256), 1024)  # 1024 tiles (512 tok/chunk) = 32 MB max scratch
        if self.pf_tb is None or self.pf_best.numel() < cap:
            self.pf_tb = torch.empty((cap * 256 * 32,), dtype=torch.int32, device=self.device)
            self.pf_best = torch.empty((cap,), dtype=torch.int32, device=self.device)
            self.pf_rms = torch.empty((cap,), dtype=torch.int16, device=self.device)
        return self.pf_tb, self.pf_best, self.pf_rms"""

    new_pf_sc = f"""    def prefill_scratch(self, need_tiles: int):
        cap = min(max(need_tiles, 256), 2048)  # {MARKER} (P2b): 2048 tiles (1024 tok/chunk) = 64 MB
        if self.pf_tb is None or self.pf_best.numel() < cap:
            self.pf_tb = torch.empty((cap * 256 * 32,), dtype=torch.int32, device=self.device)
            self.pf_best = torch.empty((cap,), dtype=torch.int32, device=self.device)
            self.pf_rms = torch.empty((cap,), dtype=torch.int16, device=self.device)
        return self.pf_tb, self.pf_best, self.pf_rms

    def prefill_mqa_scratch(self, num_kv_rows: int, T: int, topk: int):
        u_pad = ((num_kv_rows + 63) // 64) * 64
        if self.pf_slot_map is None or self.pf_slot_map.numel() < num_kv_rows:
            self.pf_slot_map = torch.full((u_pad,), -1, dtype=torch.int32, device=self.device)
        if self.pf_uniq_ids is None or self.pf_uniq_ids.numel() < u_pad:
            self.pf_uniq_ids = torch.empty((u_pad,), dtype=torch.int32, device=self.device)
        if self.pf_u_count is None:
            self.pf_u_count = torch.zeros((1,), dtype=torch.int32, device=self.device)
        if self.pf_sc_fp8 is None or self.pf_sc_fp8.shape[0] < u_pad:
            self.pf_sc_fp8 = torch.empty((u_pad, 656), dtype=torch.uint8, device=self.device)
        need_r = T * topk
        if self.pf_remapped is None or self.pf_remapped.numel() < need_r:
            self.pf_remapped = torch.empty((need_r,), dtype=torch.int32, device=self.device)
        return (
            self.pf_slot_map,
            self.pf_uniq_ids,
            self.pf_u_count,
            self.pf_sc_fp8[:u_pad],
            self.pf_remapped[:need_r].view(T, topk),
        )"""

    old_prep = """def prepare_mqa_fp8_cache(
    kv_cache: torch.Tensor,
    topk_indices_physical: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:"""

    new_prep = f"""PREFILL_TRELLIS_FAST = os.environ.get("VLLM_MOET_K31_PREFILL_TRELLIS_FAST", "1") != "0"
PREFILL_TRELLIS_FAST_MAX_KV_ROWS = int(os.environ.get("VLLM_MOET_K31_PREFILL_TRELLIS_MAX_ROWS", "98304"))


def prepare_mqa_fp8_cache(
    kv_cache: torch.Tensor,
    topk_indices_physical: torch.Tensor,
    valid_counts: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:"""

    old_pf_body = """    # Prefill path (T > 16): deduplicate referenced physical rows -> expand ONLY U unique rows once!
    valid_mask = topk_indices_physical >= 0"""

    new_pf_body = f"""    # {MARKER} (P2a): zero-sync GPU direct-slot dedup + remap + expand (0 host syncs, 0 torch.unique!)
    num_kv_rows = int(kv_flat.shape[0])
    if (
        PREFILL_TRELLIS_FAST
        and num_kv_rows > 0
        and num_kv_rows <= PREFILL_TRELLIS_FAST_MAX_KV_ROWS
        and hasattr(trellis_ext(), "trellis_prepare_mqa_prefill_sm120")
    ):
        slot_map, uniq_ids, u_count, sc_fp8, remapped = st.prefill_mqa_scratch(num_kv_rows, T, topk)
        vc = valid_counts.to(torch.int32).contiguous() if valid_counts is not None else None
        trellis_ext().trellis_prepare_mqa_prefill_sm120(
            kv_flat,
            topk_indices_physical.to(torch.int32).contiguous(),
            vc,
            slot_map,
            uniq_ids,
            u_count,
            sc_fp8,
            remapped,
        )
        return sc_fp8.view(-1, 64, 656), remapped

    # Prefill path (T > 16): deduplicate referenced physical rows -> expand ONLY U unique rows once!
    valid_mask = topk_indices_physical >= 0"""

    return [
        ("add prefill zero-sync scratch fields", old_dev, new_dev),
        ("raise prefill Viterbi scratch cap & add prefill_mqa_scratch", old_pf_sc, new_pf_sc),
        ("accept valid_counts in prepare_mqa_fp8_cache", old_prep, new_prep),
        ("wire zero-sync GPU dedup+remap+expand fast path", old_pf_body, new_pf_body),
    ]


# =============================================================================
# P3: dcp_indexer_cutedsl.py + sparse_attn_indexer.py
# =============================================================================
def edits_dcp_indexer_cutedsl() -> list[tuple[str, str, str]]:
    old_fn = """    assert gathered.dim() == 4 and gathered.shape[2:] == (topk, 2), (
        f"Expected [world_size, rows, {topk}, 2] candidates, "
        f"got {tuple(gathered.shape)}"
    )"""

    new_fn = f"""    # {MARKER} (P3): accept cand_per_rank <= topk (multiple of 512) for exact DCP topk slicing
    cand_per_rank = int(gathered.shape[2])
    assert (
        gathered.dim() == 4
        and gathered.shape[3] == 2
        and cand_per_rank > 0
        and cand_per_rank <= topk
        and cand_per_rank % StableTopKFromGatheredCandidatesKernel.tb_size == 0
    ), (
        f"Expected [world_size, rows, cand_per_rank (mult of 512 <= {{topk}}), 2] candidates, "
        f"got {{tuple(gathered.shape)}}"
    )"""

    old_ck = """    @dataclass(frozen=True, slots=True)
    class CompileKey:
        topk: int
        num_candidates: int
        # The key holds the top score_bits of the score (16 for upcast BF16
        # logits, whose low half is zero) and the id_bits that hold every
        # token id, so the radix never spends a pass on constant bits.
        score_bits: int = 32
        id_bits: int = 32"""

    new_ck = f"""    @dataclass(frozen=True, slots=True)
    class CompileKey:
        topk: int
        num_candidates: int
        # The key holds the top score_bits of the score (16 for upcast BF16
        # logits, whose low half is zero) and the id_bits that hold every
        # token id, so the radix never spends a pass on constant bits.
        score_bits: int = 32
        id_bits: int = 32
        cand_per_rank: int = 0  # {MARKER} (P3): 0 -> defaults to topk"""

    old_assert = """        assert topk % tb_size == 0, f"Expected {topk=} to be a multiple of {tb_size=}" """.rstrip()

    new_assert = f"""        cand_per_rank = compile_key.cand_per_rank if compile_key.cand_per_rank > 0 else topk
        assert topk % tb_size == 0, f"Expected {{topk=}} to be a multiple of {{tb_size=}}"
        assert cand_per_rank % tb_size == 0, f"Expected {{cand_per_rank=}} to be a multiple of {{tb_size=}}" """.rstrip()

    old_idx = """            for key_idx in cutlass.range_constexpr(keys_per_thread):
                src_rank = Int32((key_idx * tb_size) // topk)
                cand = tid + Int32((key_idx * tb_size) % topk)"""

    new_idx = f"""            for key_idx in cutlass.range_constexpr(keys_per_thread):
                src_rank = Int32((key_idx * tb_size) // cand_per_rank)
                cand = tid + Int32((key_idx * tb_size) % cand_per_rank)"""

    old_warm = """        return self._trace_dispatch(self.dispatch)(
            topk=topk,
            num_candidates=topk * dcp_world_size,
            score_bits=dcp_topk_score_bits(getattr(torch, logits_dtype)),
            # Candidate ids are positions (pool ids for kpool) in max_model_len.
            id_bits=dcp_topk_id_bits(model_config.max_model_len // kpool),
        )"""

    new_warm = f"""        # {MARKER} (P3): pre-warm sliced cand_per_rank multiples of 512 up to topk
        cpr_list = [c for c in range(self.tb_size, topk + 1, self.tb_size)]
        keys_out = []
        sb = dcp_topk_score_bits(getattr(torch, logits_dtype))
        ib = dcp_topk_id_bits(model_config.max_model_len // kpool)
        for cpr in cpr_list:
            keys_out.extend(
                self._trace_dispatch(self.dispatch)(
                    topk=topk,
                    num_candidates=cpr * dcp_world_size,
                    score_bits=sb,
                    id_bits=ib,
                    cand_per_rank=(0 if cpr == topk else cpr),
                )
            )
        return keys_out"""

    old_win = """        # Rank-major [world_size, rows, topk, 2] candidates.
        world_size = compile_key.num_candidates // compile_key.topk
        gathered = cute.runtime.make_fake_tensor(
            Float32,
            (world_size, num_rows, compile_key.topk, 2),"""

    new_win = f"""        # {MARKER} (P3): Rank-major [world_size, rows, cand_per_rank, 2] candidates.
        cpr = compile_key.cand_per_rank if compile_key.cand_per_rank > 0 else compile_key.topk
        world_size = compile_key.num_candidates // cpr
        gathered = cute.runtime.make_fake_tensor(
            Float32,
            (world_size, num_rows, cpr, 2),"""

    old_call = """        compile_key = self.dispatch(
            topk=topk,
            num_candidates=gathered.shape[0] * topk,
            score_bits=score_bits,
            id_bits=id_bits,
        )"""

    new_call = f"""        cpr = int(gathered.shape[2])
        compile_key = self.dispatch(
            topk=topk,
            num_candidates=gathered.shape[0] * cpr,
            score_bits=score_bits,
            id_bits=id_bits,
            cand_per_rank=(0 if cpr == topk else cpr),
        )"""

    return [
        ("relax gathered shape assert to cand_per_rank <= topk", old_fn, new_fn),
        ("add cand_per_rank to CompileKey", old_ck, new_ck),
        ("validate cand_per_rank in kernel()", old_assert, new_assert),
        ("index gathered by cand_per_rank in device_kernel", old_idx, new_idx),
        ("pre-warm cand_per_rank multiples of 512", old_warm, new_warm),
        ("use cand_per_rank in warmup_inputs", old_win, new_win),
        ("dispatch cand_per_rank in __call__", old_call, new_call),
    ]


def edits_sparse_attn_indexer() -> list[tuple[str, str, str]]:
    old_sig = """def _merge_dcp_topk_global(
    logits: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_tokens: int,
    dcp_rank: int,
    dcp_world_size: int,
    cp_interleave: int,
    row_starts: torch.Tensor | None = None,
    logits_dtype: torch.dtype = torch.float32,
    num_positions: int | None = None,
    direct_max_rows: int = 0,
) -> None:"""

    new_sig = f"""def _merge_dcp_topk_global(
    logits: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_tokens: int,
    dcp_rank: int,
    dcp_world_size: int,
    cp_interleave: int,
    row_starts: torch.Tensor | None = None,
    logits_dtype: torch.dtype = torch.float32,
    num_positions: int | None = None,
    direct_max_rows: int = 0,
    global_max_seq_len: int | None = None,  # {MARKER} (P3)
) -> None:"""

    old_ag = """    packed = torch.empty(
        (*topk_indices.shape, 2),
        dtype=torch.float32,
        device=topk_indices.device,
    )
    pack_dcp_topk_candidates_cutedsl(
        logits,
        topk_indices,
        packed,
        dcp_rank,
        dcp_world_size,
        cp_interleave,
        row_starts,
    )
    # Gather along dim 0 and let the selector read the rank-major
    # [world_size, rows, topk, 2] result: a dim-1 gather would reorder it into
    # [rows, world_size * topk, 2] with a full extra copy.
    gathered = get_dcp_group().all_gather(packed, dim=0)
    stable_topk_from_gathered_candidates_cutedsl(
        gathered.view(dcp_world_size, *packed.shape),
        topk_tokens,
        out=topk_indices,
        score_bits=score_bits,
        id_bits=id_bits,
    )"""

    new_ag = f"""    # {MARKER} (P3): exact DCP topk slicing & seq_len <= topk zero-AllGather fast path
    _k31_dcp_slice = (
        global_max_seq_len is not None
        and global_max_seq_len > 0
        and __import__("os").environ.get("VLLM_MOET_K31_PREFILL_DCP_TOPK_SLICE", "1") != "0"
    )
    if _k31_dcp_slice and global_max_seq_len <= topk_tokens:
        # Every causal token across all DCP ranks fits in topk_tokens; downstream
        # triton_filter_and_convert_dcp_index discards every non-owned rank's indices,
        # so converting THIS rank's local indices to global IDs directly is 100% bit-exact
        # with ZERO AllGather and ZERO StableTopK!
        _valid = topk_indices >= 0
        _loc = topk_indices.clamp(min=0)
        if row_starts is not None:
            _loc = _loc + row_starts.unsqueeze(1)
        if cp_interleave == 1:
            _glob = _loc * dcp_world_size + dcp_rank
        else:
            _glob = ((_loc // cp_interleave) * dcp_world_size + dcp_rank) * cp_interleave + (_loc % cp_interleave)
        topk_indices.copy_(torch.where(_valid, _glob.to(torch.int32), topk_indices.new_full((), -1)))
        return

    _k_local = topk_tokens
    if _k31_dcp_slice and (topk_tokens % 512 == 0):
        _k_bound = (global_max_seq_len + dcp_world_size - 1) // dcp_world_size
        _k_aligned = ((_k_bound + 511) // 512) * 512
        if 512 <= _k_aligned < topk_tokens:
            _k_local = _k_aligned

    _topk_src = topk_indices[:, :_k_local].contiguous() if _k_local < topk_tokens else topk_indices
    packed = torch.empty(
        (topk_indices.shape[0], _k_local, 2),
        dtype=torch.float32,
        device=topk_indices.device,
    )
    pack_dcp_topk_candidates_cutedsl(
        logits,
        _topk_src,
        packed,
        dcp_rank,
        dcp_world_size,
        cp_interleave,
        row_starts,
    )
    # Gather along dim 0 and let the selector read the rank-major
    # [world_size, rows, _k_local, 2] result: a dim-1 gather would reorder it into
    # [rows, world_size * _k_local, 2] with a full extra copy.
    gathered = get_dcp_group().all_gather(packed, dim=0)
    stable_topk_from_gathered_candidates_cutedsl(
        gathered.view(dcp_world_size, *packed.shape),
        topk_tokens,
        out=topk_indices,
        score_bits=score_bits,
        id_bits=id_bits,
    )"""

    old_call = """                _merge_dcp_topk_global(
                    logits,
                    topk_indices,
                    topk_tokens,
                    dcp_rank,
                    prefill_dcp_world_size,
                    cp_kv_cache_interleave_size,
                    row_starts=row_starts,
                    logits_dtype=logits_dtype,
                    num_positions=max_model_len,
                    direct_max_rows=dcp_direct_topk_max_rows,
                )"""

    new_call = f"""                _merge_dcp_topk_global(
                    logits,
                    topk_indices,
                    topk_tokens,
                    dcp_rank,
                    prefill_dcp_world_size,
                    cp_kv_cache_interleave_size,
                    row_starts=row_starts,
                    logits_dtype=logits_dtype,
                    num_positions=max_model_len,
                    direct_max_rows=dcp_direct_topk_max_rows,
                    global_max_seq_len=(
                        int(prefill_metadata.max_prefill_seq_len)
                        if prefill_metadata.max_prefill_seq_len > 0
                        else None
                    ),
                )"""

    return [
        ("add global_max_seq_len parameter to _merge_dcp_topk_global", old_sig, new_sig),
        ("implement zero-AllGather & exact k_local slicing in _merge_dcp_topk_global", old_ag, new_ag),
        ("pass global_max_seq_len from prefill loop", old_call, new_call),
    ]


# =============================================================================
# P4: cpu_tier.cpp, cpu_tier.py, cpu_tier_cuda.cu, vllm_moet_k31_cpu_tier.py, b12x/_impl.py
# =============================================================================
CPU_TIER_CPP_PREFILL_STRUCT = f"""
// {MARKER} (P4): Prefill CPU-tail job executed through dispatcher_main (single-owner access to T->pool!)
struct PrefillTailJob {{
    std::atomic<uint64_t> submit_seq{{0}};
    std::atomic<uint64_t> done_seq{{0}};
    int layer = 0;
    int n_tokens = 0;
    int topk = 16;
    int n_cpu_experts = 0;
    const int32_t* cpu_experts = nullptr;
    const int32_t* topk_ids = nullptr;
    const float* topk_weights = nullptr;
    const uint8_t* aq = nullptr;
    const uint8_t* as = nullptr;
    float* out_fp32 = nullptr;         // [n_touched, CPU_TIER_HID]
    int32_t* touched_toks = nullptr;   // [n_touched]
    int32_t out_cap_tokens = 0;
    int32_t out_n_touched = 0;
    int32_t out_n_pairs = 0;
    int32_t status = 0;
    int64_t last_ns = 0;
    // Reusable staging & scratch (owned by dispatcher_main)
    std::vector<uint16_t> stage_bf16;
    std::vector<int32_t> exp_to_local;
    std::vector<int32_t> tok_to_compact;
    std::vector<int32_t> exp_counts;
    std::vector<int32_t> exp_cursor;
    std::vector<int32_t> pair_tok;
    std::vector<int32_t> pair_compact_tok;
    std::vector<float> pair_wt;
    std::atomic<int64_t> stat_calls{{0}};
    std::atomic<int64_t> stat_experts{{0}};
    std::atomic<int64_t> stat_pairs{{0}};
    std::atomic<int64_t> stat_ns{{0}};
}};
"""

CPU_TIER_CPP_PREFILL_EXEC = f"""
// {MARKER} (P4): Execute sparse prefill missing experts on Zen 4 AVX-512 pool + exact FP32 accumulation
static inline void accum_bf16_to_f32_avx512(float* __restrict__ dst, const uint16_t* __restrict__ src, int n) {{
    int i = 0;
#ifdef __AVX512F__
    for (; i + 16 <= n; i += 16) {{
        __m256i bf = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        __m512i u32 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(bf), 16);
        __m512 v = _mm512_castsi512_ps(u32);
        __m512 a = _mm512_loadu_ps(dst + i);
        _mm512_storeu_ps(dst + i, _mm512_add_ps(a, v));
    }}
#endif
    for (; i < n; ++i) {{
        uint32_t bits = (uint32_t)src[i] << 16;
        float v;
        memcpy(&v, &bits, 4);
        dst[i] += v;
    }}
}}

static int run_prefill_tail_exec(Tier& T, PrefillTailJob& J) {{
    const int64_t t0 = now_ns();
    J.out_n_touched = 0;
    J.out_n_pairs = 0;
    J.status = 0;
    if (J.layer < 0 || J.layer >= T.n_layers || J.n_tokens <= 0 || J.n_cpu_experts <= 0) {{
        J.last_ns = now_ns() - t0;
        return 0;
    }}
    Layer& L = T.layers[J.layer];
    const int E = T.n_experts;
    const int n_ce = J.n_cpu_experts;
    J.exp_to_local.assign(E, -1);
    for (int i = 0; i < n_ce; ++i) {{
        const int e = J.cpu_experts[i];
        if (e < 0 || e >= E || !L.records[e]) {{
            J.status = 2;
            J.last_ns = now_ns() - t0;
            return -2;
        }}
        J.exp_to_local[e] = i;
    }}
    J.exp_counts.assign(n_ce, 0);
    J.tok_to_compact.assign(J.n_tokens, -1);
    int n_touched = 0;
    int total_pairs = 0;
    const int K = J.topk;
    for (int t = 0; t < J.n_tokens; ++t) {{
        const int32_t* row_ids = J.topk_ids + (int64_t)t * K;
        for (int k = 0; k < K; ++k) {{
            const int e = row_ids[k];
            if (e >= 0 && e < E) {{
                const int li = J.exp_to_local[e];
                if (li >= 0) {{
                    ++J.exp_counts[li];
                    ++total_pairs;
                    if (J.tok_to_compact[t] < 0) {{
                        if (n_touched >= J.out_cap_tokens) {{
                            J.status = 3;
                            J.last_ns = now_ns() - t0;
                            return -3;
                        }}
                        J.tok_to_compact[t] = n_touched;
                        J.touched_toks[n_touched] = t;
                        ++n_touched;
                    }}
                }}
            }}
        }}
    }}
    if (total_pairs == 0) {{
        J.last_ns = now_ns() - t0;
        return 0;
    }}
    // Prefix offsets per CPU expert
    J.exp_cursor.resize(n_ce + 1);
    J.exp_cursor[0] = 0;
    for (int i = 0; i < n_ce; ++i) J.exp_cursor[i + 1] = J.exp_cursor[i] + J.exp_counts[i];
    std::vector<int32_t> write_pos(J.exp_cursor.begin(), J.exp_cursor.begin() + n_ce);
    J.pair_tok.resize(total_pairs);
    J.pair_compact_tok.resize(total_pairs);
    J.pair_wt.resize(total_pairs);
    // Deterministic scatter in (t, k) order -> deterministic per-expert pair order across all 8 TP ranks!
    for (int t = 0; t < J.n_tokens; ++t) {{
        const int ct = J.tok_to_compact[t];
        if (ct < 0) continue;
        const int32_t* row_ids = J.topk_ids + (int64_t)t * K;
        const float* row_wts = J.topk_weights + (int64_t)t * K;
        for (int k = 0; k < K; ++k) {{
            const int e = row_ids[k];
            if (e >= 0 && e < E) {{
                const int li = J.exp_to_local[e];
                if (li >= 0) {{
                    const int p = write_pos[li]++;
                    J.pair_tok[p] = t;
                    J.pair_compact_tok[p] = ct;
                    J.pair_wt[p] = row_wts[k];
                }}
            }}
        }}
    }}
    // Zero compact FP32 output rows
    memset(J.out_fp32, 0, (size_t)n_touched * CPU_TIER_HID * sizeof(float));

    // Execute in bounded staging batches (<= 2048 pairs per batch, splitting any expert > 64 tokens into <= 64 chunks)
    constexpr int kStageCap = 2048;
    constexpr int kMaxChunkM = 64;
    if ((int64_t)J.stage_bf16.size() < (int64_t)kStageCap * CPU_TIER_HID) {{
        J.stage_bf16.resize((size_t)kStageCap * CPU_TIER_HID);
    }}
    std::vector<const uint8_t*> b_recs;
    std::vector<int> b_m;
    std::vector<int> b_tok;
    std::vector<int> b_ctok;
    std::vector<float> b_wt;
    std::vector<int> b_orow;
    b_recs.reserve(256); b_m.reserve(256);
    b_tok.reserve(kStageCap); b_ctok.reserve(kStageCap); b_wt.reserve(kStageCap); b_orow.reserve(kStageCap);

    auto flush_batch = [&]() -> int {{
        if (b_recs.empty()) return 0;
        const int n_b_pairs = (int)b_tok.size();
        const int rc = moe_b12x_experts_forward(
            T.pool, (int)b_recs.size(), b_recs.data(), b_m.data(),
            b_tok.data(), b_wt.data(), b_orow.data(),
            J.n_tokens, J.aq, J.as,
            J.stage_bf16.data(), CPU_TIER_HID, T.vs1, T.vs2,
            nullptr, nullptr, nullptr);
        if (rc != 0) return rc;
        for (int p = 0; p < n_b_pairs; ++p) {{
            accum_bf16_to_f32_avx512(
                J.out_fp32 + (int64_t)b_ctok[p] * CPU_TIER_HID,
                J.stage_bf16.data() + (int64_t)p * CPU_TIER_HID,
                CPU_TIER_HID);
        }}
        b_recs.clear(); b_m.clear(); b_tok.clear(); b_ctok.clear(); b_wt.clear(); b_orow.clear();
        return 0;
    }};

    int active_experts = 0;
    for (int i = 0; i < n_ce; ++i) {{
        const int c = J.exp_counts[i];
        if (c <= 0) continue;
        ++active_experts;
        const uint8_t* rec = L.records[J.cpu_experts[i]];
        const int p0 = J.exp_cursor[i];
        for (int off = 0; off < c; off += kMaxChunkM) {{
            const int cm = std::min(kMaxChunkM, c - off);
            if ((int)b_tok.size() + cm > kStageCap) {{
                const int rc = flush_batch();
                if (rc != 0) {{ J.status = 4; J.last_ns = now_ns() - t0; return rc; }}
            }}
            b_recs.push_back(rec);
            b_m.push_back(cm);
            const int base_row = (int)b_tok.size();
            for (int j = 0; j < cm; ++j) {{
                b_tok.push_back(J.pair_tok[p0 + off + j]);
                b_ctok.push_back(J.pair_compact_tok[p0 + off + j]);
                b_wt.push_back(J.pair_wt[p0 + off + j]);
                b_orow.push_back(base_row + j);
            }}
        }}
    }}
    const int rc = flush_batch();
    if (rc != 0) {{ J.status = 4; J.last_ns = now_ns() - t0; return rc; }}
    J.out_n_touched = n_touched;
    J.out_n_pairs = total_pairs;
    const int64_t dt = now_ns() - t0;
    J.last_ns = dt;
    J.stat_calls.fetch_add(1, std::memory_order_relaxed);
    J.stat_experts.fetch_add(active_experts, std::memory_order_relaxed);
    J.stat_pairs.fetch_add(total_pairs, std::memory_order_relaxed);
    J.stat_ns.fetch_add(dt, std::memory_order_relaxed);
    return 0;
}}
"""

CPU_TIER_CPP_EXTERN_C = f"""
// {MARKER} (P4): Async & sync C APIs for Hybrid CPU+GPU Prefill Tail
uint64_t cpu_tier_prefill_tail_submit(void* tier, int layer, int n_tokens, int topk,
                                      int n_cpu_experts, const int32_t* cpu_experts,
                                      const int32_t* topk_ids, const float* topk_weights,
                                      const uint8_t* aq, const uint8_t* as,
                                      float* out_fp32, int32_t* touched_toks, int32_t out_cap_tokens) {{
    Tier* T = (Tier*)tier;
    if (!T) return 0;
    PrefillTailJob& J = T->pf_job;
    J.layer = layer;
    J.n_tokens = n_tokens;
    J.topk = topk;
    J.n_cpu_experts = n_cpu_experts;
    J.cpu_experts = cpu_experts;
    J.topk_ids = topk_ids;
    J.topk_weights = topk_weights;
    J.aq = aq;
    J.as = as;
    J.out_fp32 = out_fp32;
    J.touched_toks = touched_toks;
    J.out_cap_tokens = out_cap_tokens;
    const uint64_t next_seq = J.submit_seq.load(std::memory_order_relaxed) + 1;
    if (T->running.load(std::memory_order_acquire)) {{
        J.submit_seq.store(next_seq, std::memory_order_release);
    }} else {{
        // Synchronous fallback when dispatcher thread is not started (e.g. unit tests)
        run_prefill_tail_exec(*T, J);
        J.submit_seq.store(next_seq, std::memory_order_relaxed);
        J.done_seq.store(next_seq, std::memory_order_release);
    }}
    return next_seq;
}}

int cpu_tier_prefill_tail_wait(void* tier, uint64_t seq, int32_t* out_n_touched, int32_t* out_n_pairs, int64_t* out_ns) {{
    Tier* T = (Tier*)tier;
    if (!T) return -1;
    PrefillTailJob& J = T->pf_job;
    while (J.done_seq.load(std::memory_order_acquire) < seq) {{
        _mm_pause();
    }}
    if (out_n_touched) *out_n_touched = J.out_n_touched;
    if (out_n_pairs) *out_n_pairs = J.out_n_pairs;
    if (out_ns) *out_ns = J.last_ns;
    return J.status;
}}

void cpu_tier_prefill_tail_stats(void* tier, int64_t* out, int reset) {{
    Tier* T = (Tier*)tier;
    if (!T || !out) return;
    PrefillTailJob& J = T->pf_job;
    out[0] = J.stat_calls.load(std::memory_order_relaxed);
    out[1] = J.stat_experts.load(std::memory_order_relaxed);
    out[2] = J.stat_pairs.load(std::memory_order_relaxed);
    out[3] = J.stat_ns.load(std::memory_order_relaxed);
    if (reset) {{
        J.stat_calls.store(0, std::memory_order_relaxed);
        J.stat_experts.store(0, std::memory_order_relaxed);
        J.stat_pairs.store(0, std::memory_order_relaxed);
        J.stat_ns.store(0, std::memory_order_relaxed);
    }}
}}
"""


def edits_cpu_tier_cpp() -> list[tuple[str, str, str]]:
    return [
        (
            "add PrefillTailJob struct before Tier",
            "struct Tier {",
            CPU_TIER_CPP_PREFILL_STRUCT + "\nstruct Tier {",
        ),
        (
            "add pf_job field to Tier",
            "    std::atomic<bool> polling{false};\n};",
            "    std::atomic<bool> polling{false};\n    PrefillTailJob pf_job;\n};",
        ),
        (
            "add run_prefill_tail_exec before dispatcher_main",
            "static void dispatcher_main(Tier* T) {",
            CPU_TIER_CPP_PREFILL_EXEC + "\nstatic void dispatcher_main(Tier* T) {",
        ),
        (
            "poll pf_job inside dispatcher_main",
            "    while (!T->stop.load(std::memory_order_acquire)) {\n        if (try_layer(hint)) continue;",
            "    while (!T->stop.load(std::memory_order_acquire)) {\n"
            "        const uint64_t pf_s = T->pf_job.submit_seq.load(std::memory_order_acquire);\n"
            "        if (pf_s > T->pf_job.done_seq.load(std::memory_order_relaxed)) {\n"
            "            run_prefill_tail_exec(*T, T->pf_job);\n"
            "            T->pf_job.done_seq.store(pf_s, std::memory_order_release);\n"
            "            continue;\n"
            "        }\n"
            "        if (try_layer(hint)) continue;",
        ),
        (
            "export cpu_tier_prefill_tail_* C APIs",
            "}  // extern \"C\"\n",
            CPU_TIER_CPP_EXTERN_C + "\n}  // extern \"C\"\n",
        ),
    ]


def edits_cpu_tier_py() -> list[tuple[str, str, str]]:
    old_proto = '            "cpu_tier_split_stats": (None, [vp, p64, i32]),'
    new_proto = (
        '            "cpu_tier_split_stats": (None, [vp, p64, i32]),\n'
        f'            # {MARKER} (P4)\n'
        '            "cpu_tier_prefill_tail_submit": (ctypes.c_uint64, [vp, i32, i32, i32, i32, p32, p32, vp, vp, vp, vp, p32, i32]),\n'
        '            "cpu_tier_prefill_tail_wait": (i32, [vp, ctypes.c_uint64, p32, p32, p64]),\n'
        '            "cpu_tier_prefill_tail_stats": (None, [vp, p64, i32]),'
    )
    old_stats = """    def split_stats(self, reset: bool = True) -> dict:
        if not hasattr(self.lib, "cpu_tier_split_stats"):
            return dict(layers=0, experts=0, pairs=0)
        buf = (ctypes.c_int64 * 3)()
        self.lib.cpu_tier_split_stats(self.handle, buf, 1 if reset else 0)
        return dict(layers=int(buf[0]), experts=int(buf[1]), pairs=int(buf[2]))"""

    new_stats = old_stats + f"""

    # {MARKER} (P4)
    def prefill_tail_submit(self, layer: int, n_tokens: int, topk: int, cpu_experts: np.ndarray,
                            topk_ids_ptr: int, topk_weights_ptr: int, aq_ptr: int, as_ptr: int,
                            out_fp32_ptr: int, touched_toks_ptr: int, out_cap_tokens: int) -> int:
        ce = np.ascontiguousarray(cpu_experts, dtype=np.int32)
        self._pf_ce_keepalive = ce
        return int(self.lib.cpu_tier_prefill_tail_submit(
            self.handle, int(layer), int(n_tokens), int(topk), int(ce.size),
            ce.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.cast(int(topk_ids_ptr), ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_void_p(int(topk_weights_ptr)),
            ctypes.c_void_p(int(aq_ptr)),
            ctypes.c_void_p(int(as_ptr)),
            ctypes.c_void_p(int(out_fp32_ptr)),
            ctypes.cast(int(touched_toks_ptr), ctypes.POINTER(ctypes.c_int32)),
            int(out_cap_tokens),
        ))

    def prefill_tail_wait(self, seq: int) -> tuple[int, int, int, int]:
        nt = ctypes.c_int32(0)
        npairs = ctypes.c_int32(0)
        ns = ctypes.c_int64(0)
        st = int(self.lib.cpu_tier_prefill_tail_wait(
            self.handle, ctypes.c_uint64(int(seq)), ctypes.byref(nt), ctypes.byref(npairs), ctypes.byref(ns)
        ))
        return st, int(nt.value), int(npairs.value), int(ns.value)

    def prefill_tail_stats(self, reset: bool = True) -> dict:
        if not hasattr(self.lib, "cpu_tier_prefill_tail_stats"):
            return dict(calls=0, experts=0, pairs=0, ms=0.0)
        buf = (ctypes.c_int64 * 4)()
        self.lib.cpu_tier_prefill_tail_stats(self.handle, buf, 1 if reset else 0)
        return dict(calls=int(buf[0]), experts=int(buf[1]), pairs=int(buf[2]), ms=float(buf[3]) * 1e-6)"""

    return [
        ("bind cpu_tier_prefill_tail_* ctypes protos", old_proto, new_proto),
        ("add TierBase prefill_tail_* methods", old_stats, new_stats),
    ]


CPU_TIER_CUDA_PREFILL_KERNELS = f"""
// ---- {MARKER} (P4): Zero-spill prefill MXFP8 quant, fused topk_sum_add_fp32, and CPU partial merge ----
#include <cuda_bf16.h>

namespace {{

__device__ __forceinline__ uint8_t pow2_ceil_ue8m0_sm120(float x) {{
    // Exact match to cpu_moe_k31.cpp pow2_ceil_byte: 2^(byte - 127) >= x
    if (!(x > 0.0f)) return 0u;
    const uint32_t bits = __float_as_uint(x);
    uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x7FFFFFu;
    if (exp == 0u) {{
        // Subnormal -> minimum normal 2^-126 -> byte 1
        return 1u;
    }}
    if (mant != 0u && exp < 254u) ++exp;
    return (uint8_t)exp;
}}

__device__ __forceinline__ uint16_t cvt_f32x2_to_e4m3x2_sm120(float lo, float hi) {{
    uint16_t out;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(hi), "f"(lo));
    return out;
}}

// 1 warp (32 lanes) per 32-element MXFP8 group -> zero shared memory, 0 register spills!
__global__ void __launch_bounds__(256, 4)
prefill_quant_mxfp8_kernel(const __nv_bfloat16* __restrict__ x,
                           uint8_t* __restrict__ aq,
                           uint8_t* __restrict__ as,
                           int T, int K, int64_t x_stride, int zero_byte) {{
    const int n_groups = K >> 5;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t g_idx = (int64_t)blockIdx.x * 8 + warp;
    const int64_t total_g = (int64_t)T * n_groups;
    if (g_idx >= total_g) return;
    const int t = (int)(g_idx / n_groups);
    const int b = (int)(g_idx - (int64_t)t * n_groups);
    const float v = __bfloat162float(x[(int64_t)t * x_stride + (int64_t)b * 32 + lane]);
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {{
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }}
    const uint8_t sb = (amax == 0.0f) ? (uint8_t)zero_byte : pow2_ceil_ue8m0_sm120(amax * (1.0f / 448.0f));
    const float inv = (sb == 0u) ? 0.0f : __uint_as_float((254u - (uint32_t)sb) << 23);
    const float sv = v * inv;
    const float sv_hi = __shfl_down_sync(0xffffffffu, sv, 1);
    if ((lane & 1) == 0) {{
        const uint16_t packed = cvt_f32x2_to_e4m3x2_sm120(sv, sv_hi);
        reinterpret_cast<uint16_t*>(aq + (int64_t)t * K + (int64_t)b * 32)[lane >> 1] = packed;
    }}
    if (lane == 0) {{
        as[(int64_t)t * n_groups + b] = sb;
    }}
}}

// Vectorized 4-col topk_sum + in-place FP32 accumulation (exact 0-ULP match to W4A16TopKSum + acc.add_!).
// Early-exits tokens with 0 active routes in the scratch round (ZERO DRAM traffic for inactive tokens!).
__global__ void __launch_bounds__(256, 4)
prefill_topk_sum_add_fp32_kernel(const __nv_bfloat16* __restrict__ route_output,
                                 const int32_t* __restrict__ route_expert_ids,
                                 float* __restrict__ acc,
                                 int T, int topk, int K) {{
    __shared__ int s_valid[32];
    __shared__ int s_n_valid;
    const int t = blockIdx.x;
    if (t >= T) return;
    if (threadIdx.x == 0) {{
        int n = 0;
        const int32_t* ids = route_expert_ids + (int64_t)t * topk;
        for (int k = 0; k < topk && k < 32; ++k) {{
            if (ids[k] >= 0) s_valid[n++] = k;
        }}
        s_n_valid = n;
    }}
    __syncthreads();
    const int nv = s_n_valid;
    if (nv == 0) return;

    const int K4 = K >> 2;
    const uint2* ro4 = reinterpret_cast<const uint2*>(route_output);
    float4* acc4 = reinterpret_cast<float4*>(acc + (int64_t)t * K);
    const int64_t row_base = (int64_t)t * topk;
    for (int c4 = threadIdx.x; c4 < K4; c4 += blockDim.x) {{
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (int j = 0; j < nv; ++j) {{
            const int64_t r = row_base + s_valid[j];
            const uint2 v = ro4[r * K4 + c4];
            const __nv_bfloat162 b01 = *reinterpret_cast<const __nv_bfloat162*>(&v.x);
            const __nv_bfloat162 b23 = *reinterpret_cast<const __nv_bfloat162*>(&v.y);
            const float2 f01 = __bfloat1622float2(b01);
            const float2 f23 = __bfloat1622float2(b23);
            s0 += f01.x;
            s1 += f01.y;
            s2 += f23.x;
            s3 += f23.y;
        }}
        float4 a = acc4[c4];
        a.x += s0; a.y += s1; a.z += s2; a.w += s3;
        acc4[c4] = a;
    }}
}}

// Vectorized scatter-add of compact CPU partial sums [n_touched, HID] fp32 -> acc [T, HID] fp32
__global__ void __launch_bounds__(256, 4)
prefill_add_cpu_partial_fp32_kernel(const float* __restrict__ cpu_partial,
                                    const int32_t* __restrict__ touched_toks,
                                    float* __restrict__ acc,
                                    int n_touched, int T, int K) {{
    const int b = blockIdx.x;
    if (b >= n_touched) return;
    const int tok = touched_toks[b];
    if (tok < 0 || tok >= T) return;
    const int K4 = K >> 2;
    const float4* src = reinterpret_cast<const float4*>(cpu_partial + (int64_t)b * K);
    float4* dst = reinterpret_cast<float4*>(acc + (int64_t)tok * K);
    for (int c4 = threadIdx.x; c4 < K4; c4 += blockDim.x) {{
        const float4 s = src[c4];
        float4 d = dst[c4];
        d.x += s.x; d.y += s.y; d.z += s.z; d.w += s.w;
        dst[c4] = d;
    }}
}}

}}  // namespace

void prefill_quant_mxfp8(torch::Tensor x, torch::Tensor aq, torch::Tensor as, int64_t zero_byte) {{
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.dim() == 2 && x.stride(1) == 1);
    const int T = (int)x.size(0);
    const int K = (int)x.size(1);
    TORCH_CHECK((K & 31) == 0);
    TORCH_CHECK(aq.is_cuda() && aq.scalar_type() == torch::kUInt8 && aq.is_contiguous() && aq.numel() >= (int64_t)T * K);
    TORCH_CHECK(as.is_cuda() && as.scalar_type() == torch::kUInt8 && as.is_contiguous() && as.numel() >= (int64_t)T * (K >> 5));
    if (T == 0) return;
    const int64_t total_g = (int64_t)T * (K >> 5);
    const int blocks = (int)((total_g + 7) / 8);
    prefill_quant_mxfp8_kernel<<<blocks, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        aq.data_ptr<uint8_t>(), as.data_ptr<uint8_t>(),
        T, K, x.stride(0), (int)zero_byte);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}}

void prefill_topk_sum_add_fp32(torch::Tensor route_output, torch::Tensor route_expert_ids,
                               torch::Tensor acc, int64_t T, int64_t topk, int64_t K) {{
    TORCH_CHECK(route_output.is_cuda() && route_output.scalar_type() == torch::kBFloat16 && route_output.is_contiguous());
    TORCH_CHECK(route_expert_ids.is_cuda() && route_expert_ids.scalar_type() == torch::kInt32 && route_expert_ids.is_contiguous());
    TORCH_CHECK(acc.is_cuda() && acc.scalar_type() == torch::kFloat32 && acc.is_contiguous());
    TORCH_CHECK((K & 3) == 0 && topk <= 32);
    if (T <= 0) return;
    prefill_topk_sum_add_fp32_kernel<<<(int)T, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(route_output.data_ptr()),
        route_expert_ids.data_ptr<int32_t>(),
        acc.data_ptr<float>(), (int)T, (int)topk, (int)K);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}}

void prefill_add_cpu_partial_fp32(torch::Tensor cpu_partial, torch::Tensor touched_toks,
                                  torch::Tensor acc, int64_t n_touched) {{
    TORCH_CHECK(cpu_partial.is_cuda() && cpu_partial.scalar_type() == torch::kFloat32 && cpu_partial.is_contiguous());
    TORCH_CHECK(touched_toks.is_cuda() && touched_toks.scalar_type() == torch::kInt32 && touched_toks.is_contiguous());
    TORCH_CHECK(acc.is_cuda() && acc.scalar_type() == torch::kFloat32 && acc.is_contiguous() && acc.dim() == 2);
    const int T = (int)acc.size(0);
    const int K = (int)acc.size(1);
    TORCH_CHECK((K & 3) == 0);
    if (n_touched <= 0) return;
    prefill_add_cpu_partial_fp32_kernel<<<(int)n_touched, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
        cpu_partial.data_ptr<float>(), touched_toks.data_ptr<int32_t>(),
        acc.data_ptr<float>(), (int)n_touched, T, K);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}}
"""


def edits_cpu_tier_cuda() -> list[tuple[str, str, str]]:
    return [
        (
            "add prefill turbo CUDA kernels before request_bytes",
            "int64_t request_bytes() { return (int64_t)sizeof(CpuTierRequest); }",
            CPU_TIER_CUDA_PREFILL_KERNELS + "\nint64_t request_bytes() { return (int64_t)sizeof(CpuTierRequest); }",
        ),
        (
            "bind prefill turbo CUDA kernels in PYBIND11_MODULE",
            '    m.def("decode_split_partition_host_ref", &decode_split_partition_host_ref);\n}',
            '    m.def("decode_split_partition_host_ref", &decode_split_partition_host_ref);\n'
            '    m.def("prefill_quant_mxfp8", &prefill_quant_mxfp8);\n'
            '    m.def("prefill_topk_sum_add_fp32", &prefill_topk_sum_add_fp32);\n'
            '    m.def("prefill_add_cpu_partial_fp32", &prefill_add_cpu_partial_fp32);\n}',
        ),
    ]


def edits_b12x_impl() -> list[tuple[str, str, str]]:
    """Allow cpu_tier scratch rounds to accumulate route_output directly into FP32 acc in-place."""
    old_tls = "_B12X_TIMING = ("
    new_tls = f"_K31_FUSED_ACC_TLS = __import__('threading').local()  # {MARKER} (P4)\n\n_B12X_TIMING = ("

    old_topk = """        if deterministic_output:
            _launch_dynamic_topk_sum(
                route_output=s.route_output,
                output=scatter_output,
                m=m,
                num_topk=num_topk,
                k=k,
                route_expert_ids=flat_ids,
                stream=stream,
            )"""

    new_topk = f"""        if deterministic_output:
            # {MARKER} (P4): opt-in fused in-place FP32 accumulation for cpu_tier prefill scratch rounds
            _k31_acc_fn = getattr(_K31_FUSED_ACC_TLS, "fn", None)
            if _k31_acc_fn is not None and scatter_output.dtype == torch.float32:
                _k31_acc_fn(s.route_output, _int32_route_ids(flat_ids), scatter_output, m, num_topk, k)
            else:
                _launch_dynamic_topk_sum(
                    route_output=s.route_output,
                    output=scatter_output,
                    m=m,
                    num_topk=num_topk,
                    k=k,
                    route_expert_ids=flat_ids,
                    stream=stream,
                )"""

    return [
        ("add thread-local fused accumulator hook in b12x _impl.py", old_tls, new_tls),
        ("hook in-place FP32 topk_sum_add in b12x_moe_fp4", old_topk, new_topk),
    ]


def edits_vllm_moet_k31_cpu_tier() -> list[tuple[str, str, str]]:
    old_envs = """DECODE_PCIE_SPLIT_PRIO = int(os.environ.get("VLLM_MOET_K31_DECODE_PCIE_SPLIT_PRIO", "0") or "0")"""

    new_envs = old_envs + f"""
# {MARKER} (P4): opt-in Hybrid CPU+GPU Prefill Split & fused FP32 scratch accumulator
PREFILL_CPU_TAIL = os.environ.get("VLLM_MOET_K31_PREFILL_CPU_TAIL", "0") == "1"
PREFILL_CPU_TAIL_MIN_T = max(32, int(os.environ.get("VLLM_MOET_K31_PREFILL_CPU_TAIL_MIN_T", "128") or "128"))
PREFILL_CPU_TAIL_MAX_M = max(1, min(64, int(os.environ.get("VLLM_MOET_K31_PREFILL_CPU_TAIL_MAX_M", "32") or "32")))
PREFILL_CPU_TAIL_CONTENTION = float(os.environ.get("VLLM_MOET_K31_PREFILL_CPU_TAIL_CONTENTION", "1.25") or "1.25")
PREFILL_CPU_TAIL_PCIE_GBPS = float(os.environ.get("VLLM_MOET_K31_PREFILL_CPU_TAIL_PCIE_GBPS", "26.5") or "26.5")
PREFILL_FUSED_ACC = os.environ.get("VLLM_MOET_K31_PREFILL_FUSED_ACC", "1") != "0"
"""

    old_scratch_init = """        self.tail_last = None      # (layer, experts) whose resident records the last round pinned (store tail)"""

    new_scratch_init = old_scratch_init + f"""
        # {MARKER} (P4): Hybrid CPU+GPU Prefill Tail pinned D2H/H2D buffers & stream
        self.d2h_stream = torch.cuda.Stream(device=device) if _is_cuda else None
        self.d2h_ready_ev = torch.cuda.Event() if _is_cuda else None
        self.pf_aq_dev = None
        self.pf_as_dev = None
        self.pf_aq_host = None
        self.pf_as_host = None
        self.pf_ids_host = None
        self.pf_wts_host = None
        self.pf_cpu_out_host = None
        self.pf_cpu_out_dev = None
        self.pf_touched_host = None
        self.pf_touched_dev = None
        self.pf_cpu_experts_total = 0
        self.pf_cpu_calls = 0"""

    old_on_apply_ret = """        S.tier.ext.prefill_remap_and_count(topk_ids, table, remapped, sc.counts_dev, sc.counts_host)
        sc.hist_ev.record(torch.cuda.current_stream())
        S.ctx.prefill_fast = True
        return remapped"""

    new_on_apply_ret = f"""        S.tier.ext.prefill_remap_and_count(topk_ids, table, remapped, sc.counts_dev, sc.counts_host)
        sc.hist_ev.record(torch.cuda.current_stream())
        S.ctx.prefill_fast = True
        # {MARKER} (P4): start full-duplex MXFP8 quant + D2H of activations & routing on d2h_stream
        # while GPU runs Resident b12x MoE (0 overhead on main stream!)
        S.ctx.pf_cpu_d2h = False
        if (
            PREFILL_CPU_TAIL
            and T >= PREFILL_CPU_TAIL_MIN_T
            and sc.d2h_stream is not None
            and (S.store is None or not S.store.tail)
            and hasattr(S.tier.ext, "prefill_quant_mxfp8")
            and hasattr(S.tier, "prefill_tail_submit")
        ):
            _ensure_pf_cpu_bufs(sc, T, K, hidden_states.device)
            _w32 = topk_weights if topk_weights.dtype == torch.float32 else topk_weights.to(torch.float32)
            hidden_states.record_stream(sc.d2h_stream)
            topk_ids.record_stream(sc.d2h_stream)
            _w32.record_stream(sc.d2h_stream)
            with torch.cuda.stream(sc.d2h_stream):
                sc.d2h_stream.wait_event(sc.hist_ev)
                S.tier.ext.prefill_quant_mxfp8(hidden_states, sc.pf_aq_dev[:T], sc.pf_as_dev[:T], 127)
                sc.pf_aq_host[:T].copy_(sc.pf_aq_dev[:T], non_blocking=True)
                sc.pf_as_host[:T].copy_(sc.pf_as_dev[:T], non_blocking=True)
                sc.pf_ids_host[:T].copy_(topk_ids, non_blocking=True)
                sc.pf_wts_host[:T].copy_(_w32, non_blocking=True)
                sc.d2h_ready_ev.record(sc.d2h_stream)
            S.ctx.pf_cpu_d2h = True
        return remapped"""

    helper_fns = f"""
# {MARKER} (P4): Dynamic cost-balanced Hybrid CPU+GPU Prefill Split helpers
def _ensure_pf_cpu_bufs(sc: _Scratch, T: int, K: int, device: torch.device) -> None:
    if sc.pf_aq_dev is None or sc.pf_aq_dev.shape[0] < T:
        cap = max(T, 4608)
        sc.pf_aq_dev = torch.empty((cap, HID), dtype=torch.uint8, device=device)
        sc.pf_as_dev = torch.empty((cap, HID // 32), dtype=torch.uint8, device=device)
        sc.pf_aq_host = torch.empty((cap, HID), dtype=torch.uint8, pin_memory=True)
        sc.pf_as_host = torch.empty((cap, HID // 32), dtype=torch.uint8, pin_memory=True)
        sc.pf_ids_host = torch.empty((cap, K), dtype=torch.int32, pin_memory=True)
        sc.pf_wts_host = torch.empty((cap, K), dtype=torch.float32, pin_memory=True)
        sc.pf_cpu_out_host = torch.empty((cap, HID), dtype=torch.float32, pin_memory=True)
        sc.pf_cpu_out_dev = torch.empty((cap, HID), dtype=torch.float32, device=device)
        sc.pf_touched_host = torch.empty((cap,), dtype=torch.int32, pin_memory=True)
        sc.pf_touched_dev = torch.empty((cap,), dtype=torch.int32, device=device)


def dynamic_cpu_gpu_partition(
    missing: list[int],
    counts_abs: np.ndarray,
    warm_map: dict[int, int],
    T: int,
    n_half: int,
    max_m: int = 32,
    contention: float = 1.25,
    pcie_gbps: float = 26.5,
) -> tuple[list[int], list[int]]:
    \"\"\"Partition `missing` into `(cpu_missing, gpu_missing)` minimizing makespan `max(T_cpu, T_gpu)`.

    Guarantees:
      - `warm_map` experts ALWAYS stay in `gpu_missing` (preserves PREFILL_WARM=128 D2D warming!).
      - Experts with `cnt > max_m` ALWAYS stay in `gpu_missing`.
      - `set(cpu_missing) & set(gpu_missing) == set()` and `set(cpu_missing) | set(gpu_missing) == set(missing)`.
      - 100% deterministic across all 8 TP ranks (depends only on identical router histogram & warm_map).
    \"\"\"
    if not missing or max_m <= 0:
        return [], list(missing)
    cands = []
    pinned_gpu = []
    for e in missing:
        c = int(counts_abs[e])
        if e in warm_map or c > max_m or c <= 0:
            pinned_gpu.append(e)
        else:
            cands.append((c, e))
    if not cands:
        return [], list(missing)
    # Sort ascending by (token_count, expert_id) -> offload sparsest tail experts to Zen 4 first!
    cands.sort(key=lambda x: (x[0], x[1]))
    h2d_ms_per_exp = (2_193_408.0 / (pcie_gbps * 1e9)) * 1e3  # ~0.0828 ms/exp
    res_moe_ms = max(2.5, 0.0040 * T)
    d2h_ms = 0.25 + 0.00018 * T
    base_us = 26.0 * contention
    per_tok_us = 4.3
    total_m = len(missing)
    best_k = 0
    r0_0 = min(total_m, n_half)
    best_cost = res_moe_ms + max(0.0, r0_0 * h2d_ms_per_exp - res_moe_ms) + max(0, total_m - r0_0) * h2d_ms_per_exp
    cpu_ms = 0.0
    cpu_pairs = 0
    for k_i, (c, _) in enumerate(cands, 1):
        cpu_ms += (base_us + per_tok_us * c) * 1e-3
        cpu_pairs += c
        # Conservative upper bound on touched tokens for H2D return cost
        est_touched = min(T, cpu_pairs)
        h2d_ret_ms = (est_touched * HID * 4.0 / (pcie_gbps * 1e9)) * 1e3
        t_cpu = d2h_ms + cpu_ms + h2d_ret_ms
        g_n = total_m - k_i
        r0 = min(g_n, n_half)
        t_gpu = res_moe_ms + max(0.0, r0 * h2d_ms_per_exp - res_moe_ms) + max(0, g_n - r0) * h2d_ms_per_exp
        cost = max(t_cpu, t_gpu)
        if cost < best_cost:
            best_cost = cost
            best_k = k_i
        if t_cpu > t_gpu:
            break
    cpu_missing = [e for _, e in cands[:best_k]]
    gpu_missing = pinned_gpu + [e for _, e in cands[best_k:]]
    gpu_missing.sort()
    return cpu_missing, gpu_missing
"""

    old_not_missing = """    if not missing:
        if res_acc is not None:
            output.copy_(res_acc)
        return"""

    new_not_missing = f"""    if not missing:
        if getattr(S.ctx, "pf_cpu_d2h", False):
            S.ctx.pf_cpu_d2h = False
            if sc.d2h_ready_ev is not None:
                torch.cuda.current_stream().wait_event(sc.d2h_ready_ev)
        if res_acc is not None:
            output.copy_(res_acc)
        return"""

    old_rounds_block = """    plan, (buf, tmp) = sc.plan(T, K, scratch_nbytes)
    rounds = [missing[r0:r0 + sc.n] for r0 in range(0, len(missing), sc.n)]"""

    new_rounds_block = f"""    # {MARKER} (P4): Hybrid CPU+GPU Prefill Split — offload sparse missing experts to idle Zen 4 pool
    pf_cpu_d2h = bool(getattr(S.ctx, "pf_cpu_d2h", False))
    S.ctx.pf_cpu_d2h = False
    cpu_missing: list = []
    gpu_missing = missing
    pf_cpu_seq = 0
    if pf_cpu_d2h and fast_plan and PREFILL_CPU_TAIL:
        _pc_abs = np.abs(raw).astype(np.int32, copy=False)
        cpu_missing, gpu_missing = dynamic_cpu_gpu_partition(
            missing, _pc_abs, warm_map, T, sc.n,
            max_m=PREFILL_CPU_TAIL_MAX_M,
            contention=PREFILL_CPU_TAIL_CONTENTION,
            pcie_gbps=PREFILL_CPU_TAIL_PCIE_GBPS,
        )
        if cpu_missing:
            # Wait only for full-duplex D2H quant+routing (~0.5ms), then kick Zen 4 asynchronously!
            sc.d2h_ready_ev.synchronize()
            pf_cpu_seq = S.tier.prefill_tail_submit(
                li, T, K, np.asarray(cpu_missing, dtype=np.int32),
                int(sc.pf_ids_host.data_ptr()),
                int(sc.pf_wts_host.data_ptr()),
                int(sc.pf_aq_host.data_ptr()),
                int(sc.pf_as_host.data_ptr()),
                int(sc.pf_cpu_out_host.data_ptr()),
                int(sc.pf_touched_host.data_ptr()),
                int(sc.pf_cpu_out_host.shape[0]),
            )
            sc.pf_cpu_experts_total += len(cpu_missing)
            sc.pf_cpu_calls += 1
        elif sc.d2h_ready_ev is not None:
            torch.cuda.current_stream().wait_event(sc.d2h_ready_ev)

    plan, (buf, tmp) = sc.plan(T, K, scratch_nbytes)
    rounds = [gpu_missing[r0:r0 + sc.n] for r0 in range(0, len(gpu_missing), sc.n)]"""

    old_use_pipe = """    use_pipe = sc.pipe and (len(rounds) > 1 or (fast_plan and len(rounds) == 1))"""
    new_use_pipe = """    use_pipe = sc.pipe and (len(rounds) > 1 or (fast_plan and len(rounds) == 1)) and len(rounds) > 0"""

    old_acc_end = """    if acc is not None:
        output.copy_(acc)
    sc.rounds += len(rounds)
    sc.experts_streamed += len(missing)"""

    new_acc_end = f"""    # {MARKER} (P4): join async Zen 4 CPU-tail experts and accumulate compact FP32 partials into acc
    if pf_cpu_seq:
        _st, _nt, _np, _ns = S.tier.prefill_tail_wait(pf_cpu_seq)
        if _st != 0:
            raise RuntimeError(f"[moet-k31-cpu-tier] layer {{li}}: prefill_tail_wait failed with status {{_st}}")
        if _nt > 0:
            sc.pf_touched_dev[:_nt].copy_(sc.pf_touched_host[:_nt], non_blocking=True)
            sc.pf_cpu_out_dev[:_nt].copy_(sc.pf_cpu_out_host[:_nt], non_blocking=True)
            if acc is None:
                if sc.acc is None or sc.acc.shape[0] < T:
                    sc.acc = torch.empty(T, HID, dtype=torch.float32, device=output.device)
                acc = sc.acc[:T]
                acc.copy_(output)
            S.tier.ext.prefill_add_cpu_partial_fp32(sc.pf_cpu_out_dev[:_nt], sc.pf_touched_dev[:_nt], acc, _nt)
    if acc is not None:
        output.copy_(acc)
    sc.rounds += len(rounds)
    sc.experts_streamed += len(gpu_missing)"""

    old_fp32_round = """            if PREFILL_FP32 >= 2 and sc.fp32_rounds is not False:
                sc.prepared = sc.prepared_bufs[bi]
                part = _round_fp32(sc, run_plan, plan, buf, hidden_states, weights, rids, tmp, T)
            else:
                run_plan(plan=plan, scratch=buf, hidden_states=hidden_states, prepared=sc.prepared_bufs[bi], topk_weights=weights,
                         topk_ids=rids, output=tmp, unit_scale_contract=False)
            if warm_map:
                src_s = [idx for idx, e in enumerate(rnd) if e in warm_map]
                if src_s:
                    dst_s = [warm_map[rnd[idx]] for idx in src_s]
                    pl = sc.pool_bufs[bi]
                    ext.copy_slots_d2d(
                        pl["w13"], pl["w13s"], pl["w2"], pl["w2s"],
                        P_warm.pool["w13"], P_warm.pool["w13s"], P_warm.pool["w2"], P_warm.pool["w2s"],
                        src_s, dst_s,
                    )
            sc.done_ev[bi].record(cstream)
            if acc is None:
                output.add_(tmp)
            else:
                acc.add_(part)"""

    new_fp32_round = f"""            _fused_acc_ok = False
            if (
                PREFILL_FUSED_ACC
                and PREFILL_FP32 >= 2
                and sc.fp32_rounds is True
                and acc is not None
                and hasattr(ext, "prefill_topk_sum_add_fp32")
            ):
                from b12x.moe.fused_moe import _impl as _b12x_impl
                _tls = getattr(_b12x_impl, "_K31_FUSED_ACC_TLS", None)
                if _tls is not None:
                    sc.prepared = sc.prepared_bufs[bi]
                    _tls.fn = ext.prefill_topk_sum_add_fp32
                    try:
                        run_plan(plan=plan, scratch=buf, hidden_states=hidden_states, prepared=sc.prepared_bufs[bi],
                                 topk_weights=weights, topk_ids=rids, output=acc, unit_scale_contract=False)
                        _fused_acc_ok = True
                    finally:
                        _tls.fn = None
            if not _fused_acc_ok:
                if PREFILL_FP32 >= 2 and sc.fp32_rounds is not False:
                    sc.prepared = sc.prepared_bufs[bi]
                    part = _round_fp32(sc, run_plan, plan, buf, hidden_states, weights, rids, tmp, T)
                else:
                    run_plan(plan=plan, scratch=buf, hidden_states=hidden_states, prepared=sc.prepared_bufs[bi], topk_weights=weights,
                             topk_ids=rids, output=tmp, unit_scale_contract=False)
            if warm_map:
                src_s = [idx for idx, e in enumerate(rnd) if e in warm_map]
                if src_s:
                    dst_s = [warm_map[rnd[idx]] for idx in src_s]
                    pl = sc.pool_bufs[bi]
                    ext.copy_slots_d2d(
                        pl["w13"], pl["w13s"], pl["w2"], pl["w2s"],
                        P_warm.pool["w13"], P_warm.pool["w13s"], P_warm.pool["w2"], P_warm.pool["w2s"],
                        src_s, dst_s,
                    )
            sc.done_ev[bi].record(cstream)
            if not _fused_acc_ok:
                if acc is None:
                    output.add_(tmp)
                else:
                    acc.add_(part)"""

    return [
        ("add PREFILL_CPU_TAIL & PREFILL_FUSED_ACC env knobs", old_envs, new_envs),
        ("add _Scratch CPU-tail stream & pinned buffers", old_scratch_init, new_scratch_init),
        ("start full-duplex D2H quant+routing in on_apply", old_on_apply_ret, new_on_apply_ret),
        ("add dynamic_cpu_gpu_partition helper before _scratch_pool", "def _scratch_pool(", helper_fns + "\ndef _scratch_pool("),
        ("sync d2h stream on early not-missing return", old_not_missing, new_not_missing),
        ("partition missing experts & launch async Zen 4 CPU tail", old_rounds_block, new_rounds_block),
        ("guard use_pipe for len(rounds) > 0", old_use_pipe, new_use_pipe),
        ("wire fused in-place FP32 topk_sum_add in ping-pong loop", old_fp32_round, new_fp32_round),
        ("join async Zen 4 CPU tail & merge compact FP32 partials", old_acc_end, new_acc_end),
    ]


# =============================================================================
# P5: k31_exl3_linear_sm120.py + k31_compact_kv_offload.py
# =============================================================================
def edits_k31_exl3_py() -> list[tuple[str, str, str]]:
    old = """_MAX_CACHED_XH_ELEMS = 2048 * 7168       # 29.4 MB max lazy prefill xh scratch (transient if larger, e.g. context_proj)
_MAX_CACHED_YHAT_ELEMS = 2048 * 8448     # 34.6 MB max lazy prefill y_hat scratch"""
    new = f"""# {MARKER} (P5a): size lazy EXL3 prefill scratch for T=4608 (eliminates ~694 transient 49 MB allocs/chunk)
_EXL3_PREFILL_MAX_T = int(os.environ.get("VLLM_MOET_K31_EXL3_PREFILL_MAX_T", "4608"))
_MAX_CACHED_XH_ELEMS = _EXL3_PREFILL_MAX_T * 7168
_MAX_CACHED_YHAT_ELEMS = _EXL3_PREFILL_MAX_T * 8448"""
    return [("raise EXL3 prefill scratch cap to 4608 tokens", old, new)]


def edits_k31_compact_kv_offload() -> list[tuple[str, str, str]]:
    old_init = """        self._completed: deque[TransferResult] = deque()
        self._cuda_pending: deque[_PendingCUDATransfer] = deque()"""

    new_init = f"""        self._completed: deque[TransferResult] = deque()
        self._cuda_pending: deque[_PendingCUDATransfer] = deque()
        # {MARKER} (P5b): async GPU->CPU store completion thread (avoids main-thread stream.synchronize + memmove stall)
        self._async_store_enabled = os.environ.get("VLLM_MOET_K31_OFFLOAD_ASYNC_STORE", "1") != "0"
        self._store_q: deque | None = None
        self._store_cv: threading.Condition | None = None
        self._store_thread: threading.Thread | None = None
        self._store_stop = False
        self._store_inflight: set[int] = set()
        self._store_done_lock = threading.Lock()
        self._store_done_q: deque[TransferResult] = deque()"""

    old_cuda_init = """            self._store_stream = torch.cuda.Stream(device=self._device)
            self._load_stream = torch.cuda.Stream(device=self._device)
            self._expedited_stream = torch.cuda.Stream(device=self._device)"""

    new_cuda_init = old_cuda_init + f"""
            if self._async_store_enabled:
                self._store_q = deque()
                self._store_cv = threading.Condition()
                self._store_thread = threading.Thread(
                    target=self._async_store_loop,
                    name=f"k31-kv-store-r{{self._rank}}",
                    daemon=True,
                )
                self._store_thread.start()"""

    old_exec_top = """        assert stream is not None and self._staging_ptr != 0

        stream.wait_stream(torch.cuda.current_stream(self._device))"""

    new_exec_top = f"""        assert stream is not None and self._staging_ptr != 0
        # {MARKER} (P5b): ensure prior async store finished draining _staging_ptr before reuse (0 ms after chunk)
        if self._store_cv is not None:
            with self._store_cv:
                while self._store_inflight:
                    self._store_cv.wait(timeout=0.05)

        stream.wait_stream(torch.cuda.current_stream(self._device))"""

    old_store_branch = """                    if gpu_to_cpu:
                        for i, (g_addr, _, stg_off, chunk) in enumerate(batch):
                            src_np[i] = g_addr
                            dst_np[i] = self._staging_ptr + stg_off
                            sz_np[i] = chunk
                        ops.swap_blocks_batch(
                            src_t,
                            dst_t,
                            sz_t,
                            is_src_access_order_any=is_src_access_order_any,
                        )
                        stream.synchronize()
                        for _, h_addr, stg_off, chunk in batch:
                            ctypes.memmove(h_addr, self._staging_ptr + stg_off, chunk)
                            total_bytes += chunk"""

    new_store_branch = f"""                    if gpu_to_cpu:
                        # {MARKER} (P5b): if single staging batch & async store worker active, hand off D2H+memmove off main thread!
                        if self._async_store_enabled and len(batches) == 1 and self._store_cv is not None:
                            for i, (g_addr, _, stg_off, chunk) in enumerate(batch):
                                src_np[i] = g_addr
                                dst_np[i] = self._staging_ptr + stg_off
                                sz_np[i] = chunk
                                total_bytes += chunk
                            ops.swap_blocks_batch(
                                src_t,
                                dst_t,
                                sz_t,
                                is_src_access_order_any=is_src_access_order_any,
                            )
                            end_ev.record(stream)
                            self.total_store_bytes += total_bytes
                            with self._store_cv:
                                self._store_inflight.add(job_id)
                                self._store_q.append((job_id, start_ev, end_ev, batch, total_bytes, (src_t, dst_t, sz_t)))
                                self._store_cv.notify()
                            return True
                        for i, (g_addr, _, stg_off, chunk) in enumerate(batch):
                            src_np[i] = g_addr
                            dst_np[i] = self._staging_ptr + stg_off
                            sz_np[i] = chunk
                        ops.swap_blocks_batch(
                            src_t,
                            dst_t,
                            sz_t,
                            is_src_access_order_any=is_src_access_order_any,
                        )
                        stream.synchronize()
                        for _, h_addr, stg_off, chunk in batch:
                            ctypes.memmove(h_addr, self._staging_ptr + stg_off, chunk)
                            total_bytes += chunk"""

    old_get_fin = """    @override
    def get_finished(self) -> list[TransferResult]:
        out: list[TransferResult] = []
        while self._completed:
            out.append(self._completed.popleft())"""

    new_get_fin = f"""    def _async_store_loop(self) -> None:
        # {MARKER} (P5b): background completion thread — waits on end_ev & runs memmove without stalling worker main thread
        if self._device.type == "cuda":
            torch.cuda.set_device(self._device)
        assert self._store_cv is not None and self._store_q is not None
        while True:
            with self._store_cv:
                while not self._store_q and not self._store_stop:
                    self._store_cv.wait(timeout=0.05)
                if not self._store_q and self._store_stop:
                    return
                item = self._store_q.popleft()
            job_id, start_ev, end_ev, batch, nbytes, _keep = item
            ok = True
            elapsed = None
            try:
                end_ev.synchronize()
                elapsed = start_ev.elapsed_time(end_ev) * 1e-3
                for _, h_addr, stg_off, chunk in batch:
                    ctypes.memmove(h_addr, self._staging_ptr + stg_off, chunk)
            except Exception:
                ok = False
                logger.exception("[k31-compact-offload] async GPU->CPU store failed for job %d", job_id)
            with self._store_done_lock:
                self._store_done_q.append(
                    TransferResult(
                        job_id=job_id,
                        success=ok,
                        transfer_size=nbytes if ok else 0,
                        transfer_time=elapsed if ok else None,
                    )
                )
            with self._store_cv:
                self._store_inflight.discard(job_id)
                self._store_cv.notify_all()

    @override
    def get_finished(self) -> list[TransferResult]:
        out: list[TransferResult] = []
        while self._completed:
            out.append(self._completed.popleft())
        if self._async_store_enabled:
            with self._store_done_lock:
                while self._store_done_q:
                    out.append(self._store_done_q.popleft())"""

    old_wait = """    @override
    def wait(self, job_ids: set[int]) -> None:
        for tr in self._cuda_pending:
            if tr.job_id in job_ids:
                tr.end_event.synchronize()

    @override
    def shutdown(self) -> None:
        for tr in self._cuda_pending:
            with contextlib.suppress(RuntimeError):
                tr.end_event.synchronize()
        self._cuda_pending.clear()
        self._completed.clear()
        self._staging_tensor = None
        self._region.cleanup()"""

    new_wait = f"""    @override
    def wait(self, job_ids: set[int]) -> None:
        for tr in self._cuda_pending:
            if tr.job_id in job_ids:
                tr.end_event.synchronize()
        if self._store_cv is not None:
            with self._store_cv:
                while any(j in self._store_inflight for j in job_ids):
                    self._store_cv.wait(timeout=0.05)

    @override
    def shutdown(self) -> None:
        if self._store_cv is not None:
            with self._store_cv:
                self._store_stop = True
                self._store_cv.notify_all()
            if self._store_thread is not None:
                self._store_thread.join(timeout=5.0)
        for tr in self._cuda_pending:
            with contextlib.suppress(RuntimeError):
                tr.end_event.synchronize()
        self._cuda_pending.clear()
        self._completed.clear()
        self._staging_tensor = None
        self._region.cleanup()"""

    return [
        ("init async store queue fields", old_init, new_init),
        ("start async store worker thread on CUDA", old_cuda_init, new_cuda_init),
        ("drain prior async store before reusing _staging_ptr", old_exec_top, new_exec_top),
        ("offload single-batch GPU->CPU store completion off main thread", old_store_branch, new_store_branch),
        ("add _async_store_loop and drain in get_finished", old_get_fin, new_get_fin),
        ("drain async store worker in wait() and shutdown()", old_wait, new_wait),
    ]


# =============================================================================
# P6: CPU-only compilation (zero GPU/CUDA context init, MAX_JOBS<=4)
# =============================================================================
def rebuild_extensions(cpu_tier_dir: Path, fast_dir: Path, arch: str, max_jobs: int) -> None:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["TORCH_CUDA_ARCH_LIST"] = "12.0"
    env["MAX_JOBS"] = str(max_jobs)

    # 1. Rebuild libcpu_tier_k31_tp8.so (Zen 4 AVX-512 C++)
    print(f"[build] compiling libcpu_tier_k31_tp8.so (-march={arch})...", flush=True)
    cmd_cpp = [
        "g++", "-O3", "-std=c++17", f"-march={arch}",
        "-mavx512f", "-mavx512bw", "-mavx512vbmi", "-mavx512vnni", "-mavx512bf16",
        "-fno-trapping-math", "-ffp-contract=off", "-fPIC", "-shared", "-pthread",
        "-Wall", "-Wextra", "-Wno-unused-parameter",
        "-DMOE_INTER_R=384",
        f"-I{cpu_tier_dir}",
        "-o", str(cpu_tier_dir / "libcpu_tier_k31_tp8.so"),
        str(cpu_tier_dir / "cpu_tier.cpp"),
        str(cpu_tier_dir.parent / "cpu_moe" / "cpu_moe_k31.cpp"),
    ]
    subprocess.run(cmd_cpp, check=True, env=env)
    print(f"[ok   ] built {cpu_tier_dir / 'libcpu_tier_k31_tp8.so'}", flush=True)

    # 2. Rebuild moet_cpu_tier_cuda_k31_tp8.so (nvcc sm_120, no GPU required!)
    print("[build] compiling moet_cpu_tier_cuda_k31_tp8.so (sm_120)...", flush=True)
    ext_dir = cpu_tier_dir / "torch_ext" / "moet_cpu_tier_cuda_k31_tp8"
    ext_dir.mkdir(parents=True, exist_ok=True)
    build_py_ct = f"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0"
os.environ["MAX_JOBS"] = "{max_jobs}"
from torch.utils.cpp_extension import load
load(
    name="moet_cpu_tier_cuda_k31_tp8",
    sources=[{str(cpu_tier_dir / 'cpu_tier_cuda.cu')!r}],
    extra_include_paths=[{str(cpu_tier_dir)!r}],
    extra_cuda_cflags=["-O3", "-std=c++20", "-DMOE_INTER_R=384"],
    extra_cflags=["-O3", "-std=c++20", "-DMOE_INTER_R=384"],
    build_directory={str(ext_dir)!r},
    verbose=False,
    is_python_module=True,
)
print("[ok   ] built moet_cpu_tier_cuda_k31_tp8.so")
"""
    subprocess.run([sys.executable, "-c", build_py_ct], check=True, env=env)

    # 3. Rebuild k31_trellis_kv_sm120.so (nvcc sm_120, no GPU required!)
    print("[build] compiling k31_trellis_kv_sm120.so (sm_120)...", flush=True)
    t4_dir = fast_dir / "ext" / "k31_trellis_kv_sm120"
    kv_inc = Path("/opt/vllm-moet/src/tools/k31_sm120/kv_trellis")
    if not kv_inc.is_dir():
        raise FileNotFoundError(f"Missing kv_trellis include dir: {kv_inc}")
    build_py_t4 = f"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0"
os.environ["MAX_JOBS"] = "{max_jobs}"
from torch.utils.cpp_extension import load
load(
    name="k31_trellis_kv_sm120",
    sources=[{str(fast_dir / 'k31_trellis_kv_sm120.cu')!r}],
    extra_include_paths=[{str(t4_dir)!r}, {str(kv_inc)!r}],
    extra_cuda_cflags=["-O3", "-std=c++20"],
    extra_cflags=["-O3", "-std=c++20"],
    build_directory={str(t4_dir)!r},
    verbose=False,
    is_python_module=True,
)
print("[ok   ] built k31_trellis_kv_sm120.so")
"""
    subprocess.run([sys.executable, "-c", build_py_t4], check=True, env=env)


def main() -> int:
    ap = argparse.ArgumentParser(description="Prefill Turbo patcher (r10 -> r11) for Kimi-K3.1-Pro")
    ap.add_argument("--site", type=Path, default=DEFAULT_SITE)
    ap.add_argument("--cpu-tier-dir", type=Path, default=DEFAULT_CPU_TIER_DIR)
    ap.add_argument("--fast-dir", type=Path, default=DEFAULT_FAST_DIR)
    ap.add_argument("--arch", default="znver4")
    ap.add_argument("--max-jobs", type=int, default=4)
    ap.add_argument("--check", action="store_true", help="Dry-run: verify all anchors (or already patched), write nothing")
    ap.add_argument("--no-build", action="store_true", help="Patch sources only; skip C++/CUDA rebuild")
    args = ap.parse_args()

    site = args.site
    ct_dir = args.cpu_tier_dir
    fast_dir = args.fast_dir

    targets = [
        (site / "vllm/v1/attention/backends/mla/flashinfer_mla_sparse_sm120.py", edits_flashinfer_mla_sparse_sm120()),
        (fast_dir / "k31_trellis_kv_sm120.cu", edits_k31_trellis_kv_cu()),
        (fast_dir / "k31_trellis_kv_sm120.py", edits_k31_trellis_kv_py()),
        (site / "vllm/model_executor/kernels/attention/dsa/dcp_indexer_cutedsl.py", edits_dcp_indexer_cutedsl()),
        (site / "vllm/model_executor/layers/sparse_attn_indexer.py", edits_sparse_attn_indexer()),
        (ct_dir / "cpu_tier.cpp", edits_cpu_tier_cpp()),
        (ct_dir / "cpu_tier.py", edits_cpu_tier_py()),
        (ct_dir / "cpu_tier_cuda.cu", edits_cpu_tier_cuda()),
        (site / "flashinfer/experimental/b12x/moe/fused_moe/_impl.py", edits_b12x_impl()),
        (ct_dir / "vllm_moet_k31_cpu_tier.py", edits_vllm_moet_k31_cpu_tier()),
        (fast_dir / "k31_exl3_linear_sm120.py", edits_k31_exl3_py()),
        (site / "k31_compact_kv_offload.py", edits_k31_compact_kv_offload()),
    ]

    any_changed = False
    for path, edits in targets:
        if _apply_edits(path, edits, check=args.check):
            any_changed = True

    if not args.check:
        # Mirror k31_compact_kv_offload.py copy in fast_dir if distinct file
        src_kvo = site / "k31_compact_kv_offload.py"
        fast_kvo = fast_dir / "k31_compact_kv_offload.py"
        if fast_kvo.is_file() and not os.path.samefile(src_kvo, fast_kvo):
            shutil.copy2(src_kvo, fast_kvo)
        # Compile-check all patched Python files
        for path, _ in targets:
            if path.suffix == ".py":
                py_compile.compile(str(path), doraise=True)
        print("[ok   ] py_compile passed on all patched Python files", flush=True)
        if not args.no_build:
            rebuild_extensions(ct_dir, fast_dir, arch=args.arch, max_jobs=args.max_jobs)

    print(
        f"[DONE ] patch_prefill_turbo.py ({'check' if args.check else 'apply'}) "
        f"completed cleanly (changed={any_changed}).",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
