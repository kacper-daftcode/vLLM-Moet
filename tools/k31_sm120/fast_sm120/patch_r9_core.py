#!/usr/bin/env python3
"""Idempotent r9 core speed & runtime patcher for Kimi-K3.1-Pro + DSpark on SM120
(layered FROM vllm-moet-sm120:k31-hybrid-r8).

Applies 5 clean, idempotent, env-gated patches:
  Patch A — Re-enable FUSED_MOE=1 for bucketed slots (kMaxExpertIds 352 -> 1024):
    - /opt/vllm-moet/k31_fast_sm120/b12x_moe_fused_k31_sm120.cu:
        Alias Phase-0 init scratch (first/cnt/slot_of) into unused dynamic smem[],
        expanding kMaxExpertIds 352 -> 1024 while SHRINKING static smem by 3.5 KiB
        (preserves 3 CTAs/SM occupancy on SM120 with 0 register spills).
    - /opt/vllm-moet/k31_fast_sm120/k31_fast_sm120.py:
        Record ext.max_expert_ids() on FusedMoeK31Runner.
    - Rebuilds b12x_moe_fused_k31_sm120.so (sm_120a).

  Patch B — Startup Pre-Warm of ALL (E, tile_m) b12x Dynamic MoE Buckets:
    - /opt/vllm-moet/k31/cpu_tier/vllm_moet_k31_cpu_tier.py:
        Gated by VLLM_MOET_K31_CPU_TIER_WARM_ALL_TILES (default 1).
        Warms tile_m in {16, 32, 64} for every unique resident bucket E AND for the
        scratch pool E (64 or 128), passing exact runtime deterministic_output & FP32
        output dtype when PREFILL_FP32 >= 2 and B12X_DYNAMIC_DETERMINISTIC_OUTPUT=1.

  Patch C — Best-effort nice -n -15 on cpu_tier Worker & Dispatcher Threads:
    - /opt/vllm-moet/k31/cpu_tier/cpu_tier.cpp (dispatcher_main)
    - /opt/vllm-moet/k31/cpu_moe/cpu_moe_k31.cpp (worker_main)
        Gated by VLLM_MOET_K31_CPU_TIER_NICE (default -15, 0 disables).
        Uses setpriority(PRIO_PROCESS, 0, target) on Linux (per-thread TID nice),
        never crashes on EACCES/EPERM, logs cleanly once per dispatcher / pool.
    - Rebuilds libcpu_tier_k31_tp{8,4}.so (ARCH=znver4).

  Patch D — Async Prefill H2D Optimization (Eliminate 92x bincount().cpu() stall,
            Zero Pageable torch.tensor(rnd) H2D, Round 0+1 Overlap Behind Resident MoE):
    - /opt/vllm-moet/k31/cpu_tier/cpu_tier_cuda.cu:
        Adds prefill_remap_and_count (fused resident remap + smem histogram + signed
        missing bit + 3.5 KB async D2H) and scratch_remap (fused per-round smem table
        build + remap with round experts passed in constant-memory struct, zero H2D).
        Rebuilds moet_cpu_tier_cuda_k31_tp{8,4}.
    - /opt/vllm-moet/k31/cpu_tier/vllm_moet_k31_cpu_tier.py:
        Gated by VLLM_MOET_K31_PREFILL_FAST_PLAN (default 1).
        Launches prefill_remap_and_count + hist_ev in on_apply BEFORE resident MoE;
        synchronizes only hist_ev in on_apply_end so Round 0 (and Round 1) H2D + repack
        overlap behind the 10-15 ms resident MoE on stage_stream, and eliminates all
        per-round pageable torch.tensor(rnd, device=cuda) allocations.

  Patch E — b12x tile_m = 32 Deterministic Plain Store + Zero-Clear Cleanup:
    - flashinfer/experimental/b12x/moe/_shared/kernels/dynamic.py:
        In _run_w4a8_materialized_fc2, use store_bf16x2 (plain st.global.b32) instead of
        atomic scatter_add_bf16x2 when self.deterministic_output is True (provably unique
        1-to-1 pair_idx in token_map), and skip redundant Phase-0 route_output zero-clear
        whenever self.deterministic_output and self.materialize_intermediate (safe because
        W4A16TopKSumKernel explicitly skips raw_expert < 0).

Usage (in Dockerfile.r9):
    python3 -B /opt/vllm-moet/r9_core/patch_r9_core.py --arch znver4
    python3 -B /opt/vllm-moet/r9_core/patch_r9_core.py --check
"""
from __future__ import annotations

import argparse
import os
import py_compile
import shutil
import subprocess
import sys
from pathlib import Path

MARK = "[vllm-moet] k31 r9 core"


def patch_file(
    path: Path,
    replacements: list[tuple[str, str]],
    label: str,
    *,
    is_python: bool = True,
    check: bool = False,
) -> bool:
    """Apply exact 1-to-1 replacements idempotently. Returns True if modified (or would modify)."""
    text = path.read_text(encoding="utf-8")
    if MARK in text:
        print(f"[skip] {label}: already patched ({path})")
        return False
    new_text = text
    for idx, (old, new) in enumerate(replacements):
        n = new_text.count(old)
        if n != 1:
            raise RuntimeError(
                f"Anchor #{idx} found {n} times (expected 1) in {path} ({label}):\n{old[:260]!r}"
            )
        new_text = new_text.replace(old, new, 1)
    if MARK not in new_text:
        raise RuntimeError(f"Internal error: MARK missing from replacement for {label}")
    if is_python:
        compile(new_text, str(path), "exec")
    if check:
        print(f"[ok  ] {label}: patch applies cleanly (dry-run)")
        return True
    path.write_text(new_text, encoding="utf-8")
    print(f"[ok  ] {label}: patched {path}")
    return True


def patch_a_fused_moe(fast_dir: Path, check: bool) -> bool:
    """Patch A: expand kMaxExpertIds 352 -> 1024 via Phase-0 smem aliasing + runner guard."""
    cu_path = fast_dir / "b12x_moe_fused_k31_sm120.cu"
    changed_cu = patch_file(
        cu_path,
        [
            (
                "constexpr int kMaxExpertIds = 352; // resident + spare slots per layer (<= 352)\n",
                f"// {MARK} (Patch A): alias Phase-0 init scratch into dynamic smem[] so kMaxExpertIds=1024 preserves 3 CTAs/SM\n"
                "constexpr int kMaxExpertIds = 1024; // resident + spare slots per layer (<= 1024; covers 512/560 buckets & full E=896)\n",
            ),
            (
                "constexpr int kSmem = kF1Smem > kF2Smem ? kF1Smem : kF2Smem;  // 26,112 B -> 3 CTAs/SM!\n",
                "constexpr int kSmem = kF1Smem > kF2Smem ? kF1Smem : kF2Smem;  // 26,112 B -> 3 CTAs/SM!\n"
                "static_assert(kMaxExpertIds * (sizeof(int) + sizeof(int) + sizeof(int16_t)) <= kSmem,\n"
                '              "Phase-0 init scratch (first + cnt + slot_of) must fit inside dynamic smem");\n',
            ),
            (
                "  uint8_t pad[kMaxPairs];\n"
                "  int16_t slot_of[kMaxExpertIds];\n"
                "  int first[kMaxExpertIds];\n"
                "  int cnt[kMaxExpertIds];\n"
                "  int16_t ids[kMaxPairs];\n",
                "  uint8_t pad[kMaxPairs];\n"
                "  int16_t ids[kMaxPairs];\n",
            ),
            (
                "  T.ids[tid] = (int16_t)(tid < a.num_pairs ? __ldg(a.ids + tid) : -1);\n"
                "  for (int i = tid; i < kMaxExpertIds; i += kThreads) {\n"
                "    T.first[i] = 0x7fff;\n"
                "    T.cnt[i] = 0;\n"
                "  }\n"
                "  __syncthreads();\n"
                "  const int my_id = T.ids[tid];\n"
                "  const bool valid = my_id >= 0 && my_id < a.num_experts;\n"
                "  int rank = 0;\n"
                "  if (valid) {\n"
                "    atomicMin(&T.first[my_id], tid);\n"
                "    rank = atomicAdd(&T.cnt[my_id], 1);\n"
                "  }\n"
                "  __syncthreads();\n"
                "  const bool leader = valid && T.first[my_id] == tid;\n"
                "  const int cnt = valid ? T.cnt[my_id] : 0;\n",
                "  // Phase 0 init scratch aliased into dynamic smem[] (strictly dead after the __syncthreads() before FC1/FC2).\n"
                "  int* first = reinterpret_cast<int*>(smem);\n"
                "  int* cnt = first + kMaxExpertIds;\n"
                "  int16_t* slot_of = reinterpret_cast<int16_t*>(cnt + kMaxExpertIds);\n"
                "\n"
                "  T.ids[tid] = (int16_t)(tid < a.num_pairs ? __ldg(a.ids + tid) : -1);\n"
                "  for (int i = tid; i < a.num_experts; i += kThreads) {\n"
                "    first[i] = 0x7fff;\n"
                "    cnt[i] = 0;\n"
                "  }\n"
                "  __syncthreads();\n"
                "  const int my_id = T.ids[tid];\n"
                "  const bool valid = my_id >= 0 && my_id < a.num_experts;\n"
                "  int rank = 0;\n"
                "  if (valid) {\n"
                "    atomicMin(&first[my_id], tid);\n"
                "    rank = atomicAdd(&cnt[my_id], 1);\n"
                "  }\n"
                "  __syncthreads();\n"
                "  const bool leader = valid && first[my_id] == tid;\n"
                "  const int my_cnt = valid ? cnt[my_id] : 0;\n",
            ),
            (
                "  if (leader) {\n"
                "    T.expert[my_slot] = (int16_t)my_id;\n"
                "    T.nrows[my_slot] = (uint8_t)min(cnt, kMaxRows);\n"
                "    T.slot_of[my_id] = (int16_t)my_slot;\n"
                "  }\n",
                "  if (leader) {\n"
                "    T.expert[my_slot] = (int16_t)my_id;\n"
                "    T.nrows[my_slot] = (uint8_t)min(my_cnt, kMaxRows);\n"
                "    slot_of[my_id] = (int16_t)my_slot;\n"
                "  }\n",
            ),
            (
                "  if (valid && rank < kMaxRows) {\n"
                "    T.rows[T.slot_of[my_id]][rank] = (uint8_t)tid;\n"
                "    T.tok[T.slot_of[my_id]][rank] = (uint8_t)(tid / a.topk);\n"
                "  }\n",
                "  if (valid && rank < kMaxRows) {\n"
                "    T.rows[slot_of[my_id]][rank] = (uint8_t)tid;\n"
                "    T.tok[slot_of[my_id]][rank] = (uint8_t)(tid / a.topk);\n"
                "  }\n",
            ),
            (
                "int64_t ctrl_ints() { return b12x_moe_fused_k31::kCtrlInts; }\n",
                "int64_t ctrl_ints() { return b12x_moe_fused_k31::kCtrlInts; }\n"
                "int64_t max_expert_ids() { return b12x_moe_fused_k31::kMaxExpertIds; }\n",
            ),
            (
                '  m.def("ctrl_ints", &ctrl_ints);\n',
                '  m.def("ctrl_ints", &ctrl_ints);\n'
                '  m.def("max_expert_ids", &max_expert_ids);\n',
            ),
        ],
        "Patch A: b12x_moe_fused_k31_sm120.cu",
        is_python=False,
        check=check,
    )

    py_path = fast_dir / "k31_fast_sm120.py"
    changed_py = patch_file(
        py_path,
        [
            (
                '        self.ctas_per_sm = int(os.environ.get("VLLM_MOET_K31_FUSED_MOE_CTAS", "2"))\n'
                '        self.pf_depth = int(os.environ.get("VLLM_MOET_K31_FUSED_MOE_PF", "0"))\n',
                f"        # {MARK} (Patch A)\n"
                '        self.max_experts = int(self.ext.max_expert_ids()) if hasattr(self.ext, "max_expert_ids") else 352\n'
                '        self.ctas_per_sm = int(os.environ.get("VLLM_MOET_K31_FUSED_MOE_CTAS", "2"))\n'
                '        self.pf_depth = int(os.environ.get("VLLM_MOET_K31_FUSED_MOE_PF", "0"))\n',
            )
        ],
        "Patch A: k31_fast_sm120.py",
        is_python=True,
        check=check,
    )
    return changed_cu or changed_py


def patch_c_nice(cpu_tier_dir: Path, cpu_moe_dir: Path, check: bool) -> bool:
    """Patch C: best-effort setpriority(PRIO_PROCESS, 0, target_nice) on dispatcher + worker threads."""
    ct_cpp = cpu_tier_dir / "cpu_tier.cpp"
    changed_ct = patch_file(
        ct_cpp,
        [
            (
                "#include <sys/syscall.h>\n",
                "#include <sys/resource.h>\n"
                "#include <sys/syscall.h>\n"
                "#include <cerrno>\n",
            ),
            (
                "static void pin_to_cpu(int cpu) {\n"
                "    if (cpu < 0) return;\n"
                "    cpu_set_t set;\n"
                "    CPU_ZERO(&set);\n"
                "    CPU_SET(cpu, &set);\n"
                "    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);\n"
                "}\n",
                "static void pin_to_cpu(int cpu) {\n"
                "    if (cpu < 0) return;\n"
                "    cpu_set_t set;\n"
                "    CPU_ZERO(&set);\n"
                "    CPU_SET(cpu, &set);\n"
                "    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);\n"
                "}\n"
                "\n"
                f"// {MARK} (Patch C): best-effort nice priority on cpu_tier dispatcher thread (Linux PRIO_PROCESS,0 = calling TID)\n"
                "static int parse_target_nice() {\n"
                '    const char* s = getenv("VLLM_MOET_K31_CPU_TIER_NICE");\n'
                "    if (!s || !s[0]) return -15;\n"
                "    char* end = nullptr;\n"
                "    long v = strtol(s, &end, 10);\n"
                "    if (end == s) return -15;\n"
                "    if (v == 0) return 0;\n"
                "    if (v < -20) v = -20;\n"
                "    if (v > 19) v = 19;\n"
                "    return (int)v;\n"
                "}\n"
                "\n"
                "static void apply_dispatcher_nice(int cpu) {\n"
                "    const int target = parse_target_nice();\n"
                "    if (target == 0) return;\n"
                "    const long tid = (long)syscall(SYS_gettid);\n"
                "    errno = 0;\n"
                "    if (setpriority(PRIO_PROCESS, 0, target) == 0) {\n"
                '        fprintf(stderr, "[cpu_tier] dispatcher tid=%ld (cpu %d): setpriority nice=%d OK\\n", tid, cpu, target);\n'
                "    } else {\n"
                "        const int err = errno;\n"
                '        fprintf(stderr, "[cpu_tier] dispatcher tid=%ld (cpu %d): setpriority nice=%d fell back (%s; need CAP_SYS_NICE)\\n",\n'
                "                tid, cpu, target, strerror(err));\n"
                "    }\n"
                "}\n",
            ),
            (
                "static void dispatcher_main(Tier* T) {\n"
                "    pin_to_cpu(T->dispatcher_cpu);\n",
                "static void dispatcher_main(Tier* T) {\n"
                "    pin_to_cpu(T->dispatcher_cpu);\n"
                "    apply_dispatcher_nice(T->dispatcher_cpu);\n",
            ),
        ],
        "Patch C: cpu_tier.cpp",
        is_python=False,
        check=check,
    )

    moe_cpp = cpu_moe_dir / "cpu_moe_k31.cpp"
    changed_moe = patch_file(
        moe_cpp,
        [
            (
                "#include <sys/syscall.h>\n",
                "#include <sys/resource.h>\n"
                "#include <sys/syscall.h>\n"
                "#include <cerrno>\n",
            ),
            (
                "static void pin_to_cpu(int cpu) {\n"
                "    cpu_set_t set;\n"
                "    CPU_ZERO(&set);\n"
                "    CPU_SET(cpu, &set);\n"
                "    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);\n"
                "}\n",
                "static void pin_to_cpu(int cpu) {\n"
                "    cpu_set_t set;\n"
                "    CPU_ZERO(&set);\n"
                "    CPU_SET(cpu, &set);\n"
                "    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);\n"
                "}\n"
                "\n"
                f"// {MARK} (Patch C): best-effort nice priority on every cpu_tier worker thread (Linux PRIO_PROCESS,0 = calling TID)\n"
                "static int parse_worker_target_nice() {\n"
                '    const char* s = getenv("VLLM_MOET_K31_CPU_TIER_NICE");\n'
                "    if (!s || !s[0]) return -15;\n"
                "    char* end = nullptr;\n"
                "    long v = strtol(s, &end, 10);\n"
                "    if (end == s) return -15;\n"
                "    if (v == 0) return 0;\n"
                "    if (v < -20) v = -20;\n"
                "    if (v > 19) v = 19;\n"
                "    return (int)v;\n"
                "}\n"
                "\n"
                "static void apply_worker_nice(int worker_idx, int cpu, int nthreads) {\n"
                "    const int target = parse_worker_target_nice();\n"
                "    if (target == 0) return;\n"
                "    const long tid = (long)syscall(SYS_gettid);\n"
                "    errno = 0;\n"
                "    if (setpriority(PRIO_PROCESS, 0, target) == 0) {\n"
                "        if (worker_idx == 0) {\n"
                '            fprintf(stderr, "[cpu_tier] worker pool (%d threads): setpriority nice=%d OK (tid0=%ld cpu=%d)\\n",\n'
                "                    nthreads, target, tid, cpu);\n"
                "        }\n"
                "    } else {\n"
                "        const int err = errno;\n"
                "        static std::atomic<bool> logged_fail{false};\n"
                "        if (!logged_fail.exchange(true, std::memory_order_relaxed)) {\n"
                '            fprintf(stderr, "[cpu_tier] worker[%d] tid=%ld (cpu %d): setpriority nice=%d fell back (%s; need CAP_SYS_NICE)\\n",\n'
                "                    worker_idx, tid, cpu, target, strerror(err));\n"
                "        }\n"
                "    }\n"
                "}\n",
            ),
            (
                "static void worker_main(Pool* P, int tid) {\n"
                "    pin_to_cpu(P->cpus[tid]);\n",
                "static void worker_main(Pool* P, int tid) {\n"
                "    pin_to_cpu(P->cpus[tid]);\n"
                "    apply_worker_nice(tid, P->cpus[tid], P->nthreads);\n",
            ),
        ],
        "Patch C: cpu_moe_k31.cpp",
        is_python=False,
        check=check,
    )
    return changed_ct or changed_moe


def patch_d_cuda(cpu_tier_dir: Path, check: bool) -> bool:
    """Patch D (CUDA side): add prefill_remap_and_count & scratch_remap kernels to cpu_tier_cuda.cu."""
    cu_path = cpu_tier_dir / "cpu_tier_cuda.cu"
    new_kernels = f"""
// ---- {MARK} (Patch D): Fused prefill resident remap + histogram + async D2H, and zero-H2D scratch remap ----
__global__ void prefill_remap_and_count_kernel(const int32_t* __restrict__ topk_ids,
                                               const int32_t* __restrict__ slot_table,
                                               int32_t* __restrict__ remapped,
                                               int32_t* __restrict__ signed_counts,
                                               int n_pairs, int E) {{
    extern __shared__ int32_t s_cnt[];
    const int tid = threadIdx.x;
    for (int e = tid; e < E; e += blockDim.x) s_cnt[e] = 0;
    __syncthreads();
    for (int p = tid; p < n_pairs; p += blockDim.x) {{
        const int e = topk_ids[p];
        if (e >= 0 && e < E) {{
            remapped[p] = slot_table[e];
            atomicAdd(&s_cnt[e], 1);
        }} else {{
            remapped[p] = -1;
        }}
    }}
    __syncthreads();
    for (int e = tid; e < E; e += blockDim.x) {{
        const int c = s_cnt[e];
        signed_counts[e] = (c > 0 && slot_table[e] < 0) ? -c : c;
    }}
}}

void prefill_remap_and_count(torch::Tensor topk_ids, torch::Tensor slot_table, torch::Tensor remapped,
                             torch::Tensor signed_counts, torch::Tensor counts_host) {{
    TORCH_CHECK(topk_ids.scalar_type() == torch::kInt32 && topk_ids.is_cuda() && topk_ids.is_contiguous());
    TORCH_CHECK(slot_table.scalar_type() == torch::kInt32 && slot_table.is_cuda() && slot_table.is_contiguous());
    TORCH_CHECK(remapped.scalar_type() == torch::kInt32 && remapped.is_cuda() && remapped.is_contiguous());
    TORCH_CHECK(signed_counts.scalar_type() == torch::kInt32 && signed_counts.is_cuda() && signed_counts.is_contiguous());
    TORCH_CHECK(counts_host.scalar_type() == torch::kInt32 && counts_host.is_cpu() && counts_host.is_contiguous());
    const int E = (int)slot_table.numel();
    TORCH_CHECK(E > 0 && E <= 8192 && signed_counts.numel() >= E && counts_host.numel() >= E);
    const int n_pairs = (int)topk_ids.numel();
    TORCH_CHECK(remapped.numel() >= n_pairs);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const int threads = 512;
    const size_t smem = (size_t)E * sizeof(int32_t);
    prefill_remap_and_count_kernel<<<1, threads, smem, stream>>>(
        topk_ids.data_ptr<int32_t>(), slot_table.data_ptr<int32_t>(),
        remapped.data_ptr<int32_t>(), signed_counts.data_ptr<int32_t>(), n_pairs, E);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
    TORCH_CHECK(cudaMemcpyAsync(counts_host.data_ptr<int32_t>(), signed_counts.data_ptr<int32_t>(),
                                (size_t)E * sizeof(int32_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess,
                "prefill_remap_and_count D2H failed");
}}

struct ScratchRoundArgs {{
    int n;
    int experts[256];
}};

__global__ void scratch_remap_kernel(const int32_t* __restrict__ topk_ids, int32_t* __restrict__ rids_out,
                                     int n_pairs, int E, ScratchRoundArgs args) {{
    extern __shared__ int32_t s_tbl[];
    const int tid = threadIdx.x;
    for (int e = tid; e < E; e += blockDim.x) s_tbl[e] = -1;
    __syncthreads();
    if (tid < args.n) {{
        const int e = args.experts[tid];
        if (e >= 0 && e < E) s_tbl[e] = tid;
    }}
    __syncthreads();
    const int stride = gridDim.x * blockDim.x;
    for (int p = blockIdx.x * blockDim.x + tid; p < n_pairs; p += stride) {{
        const int e = topk_ids[p];
        rids_out[p] = (e >= 0 && e < E) ? s_tbl[e] : -1;
    }}
}}

void scratch_remap(torch::Tensor topk_ids, torch::Tensor rids_out, int64_t E, std::vector<int64_t> round_experts) {{
    TORCH_CHECK(topk_ids.scalar_type() == torch::kInt32 && topk_ids.is_cuda() && topk_ids.is_contiguous());
    TORCH_CHECK(rids_out.scalar_type() == torch::kInt32 && rids_out.is_cuda() && rids_out.is_contiguous());
    TORCH_CHECK(E > 0 && E <= 8192 && round_experts.size() <= 256);
    const int n_pairs = (int)topk_ids.numel();
    TORCH_CHECK(rids_out.numel() >= n_pairs);
    if (n_pairs == 0) return;
    ScratchRoundArgs args;
    args.n = (int)round_experts.size();
    for (int i = 0; i < args.n; ++i) args.experts[i] = (int)round_experts[i];
    const int threads = 256;
    const int blocks = std::min(64, std::max(1, (n_pairs + threads - 1) / threads));
    const size_t smem = (size_t)E * sizeof(int32_t);
    scratch_remap_kernel<<<blocks, threads, smem, c10::cuda::getCurrentCUDAStream()>>>(
        topk_ids.data_ptr<int32_t>(), rids_out.data_ptr<int32_t>(), n_pairs, (int)E, args);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}}

"""
    return patch_file(
        cu_path,
        [
            (
                "int64_t request_bytes() { return (int64_t)sizeof(CpuTierRequest); }\n",
                new_kernels + "int64_t request_bytes() { return (int64_t)sizeof(CpuTierRequest); }\n",
            ),
            (
                '    m.def("staging_bytes", &staging_bytes);\n',
                '    m.def("staging_bytes", &staging_bytes);\n'
                '    m.def("prefill_remap_and_count", &prefill_remap_and_count);\n'
                '    m.def("scratch_remap", &scratch_remap);\n',
            ),
        ],
        "Patch D: cpu_tier_cuda.cu",
        is_python=False,
        check=check,
    )


def patch_b_and_d_python(cpu_tier_dir: Path, check: bool) -> bool:
    """Patches A (guard), B (startup pre-warm of all (E, tile_m)), and D (async prefill H2D overlap) in vllm_moet_k31_cpu_tier.py."""
    ct_py = cpu_tier_dir / "vllm_moet_k31_cpu_tier.py"
    return patch_file(
        ct_py,
        [
            # 1. Env flags
            (
                'PREFILL_WARM = int(_env("PREFILL_WARM", "128"))\n',
                'PREFILL_WARM = int(_env("PREFILL_WARM", "128"))\n'
                f"# {MARK} (Patches B & D)\n"
                'WARM_ALL_TILES = _env("WARM_ALL_TILES", "1") not in ("", "0", "false", "False")\n'
                'PREFILL_FAST_PLAN = os.environ.get("VLLM_MOET_K31_PREFILL_FAST_PLAN", "1") not in ("", "0", "false", "False")\n',
            ),
            # 2. _State fields for Patch B
            (
                "        self.noncompact_reported: set = set()\n",
                "        self.noncompact_reported: set = set()\n"
                "        self.warmed_dynamic: set = set()\n"
                "        self.warmed_scratch_dynamic: bool = False\n",
            ),
            # 3. Patch A defensive guard in _Compact.launch
            (
                "        if self._fused_moe is not None:\n"
                "            return self._fused_moe.launch(\n"
                "                self.CM, self.scratch[T], T, x, ids, weights, W, ones, self.one, FAST_MATH, quantize)\n",
                "        if self._fused_moe is not None and S.I == 384 and W.rows <= getattr(self._fused_moe, 'max_experts', 1024):\n"
                "            return self._fused_moe.launch(\n"
                "                self.CM, self.scratch[T], T, x, ids, weights, W, ones, self.one, FAST_MATH, quantize)\n",
            ),
            # 4. Patch B: dynamic tile warmup helpers + on_warmup integration
            (
                "def on_warmup(experts_impl, layer, token_counts) -> None:\n"
                '    """From B12xExperts.warmup_launches: compile the compact SiTU kernels for the decode token counts b12x warms up,\n'
                '    on this layer\'s prepared weights, before any capture."""\n'
                "    _patch_pcie_ipc_rebind()\n"
                "    _patch_tail_tier2()\n"
                '    li = getattr(experts_impl, "_moet_k31_layer", None)\n'
                "    if li is None:\n"
                "        return\n"
                "    if li not in S.weights:\n"
                "        with S.lock:\n"
                "            _attach(experts_impl, li)\n"
                "    if S.compact is None:\n"
                "        S.compact = _Compact(S.weights[li].w13.device)\n"
                "    done = []\n"
                "    for T in sorted({int(c) for c in token_counts if 0 < int(c) <= COMPACT_MAX_TOKENS}):\n"
                "        S.compact.prepare(T, S.weights[li])\n"
                "        done.append(T)\n"
                '    _log(f"compact SiTU kernels warmed up for token counts {done} (layer {li}, {S.weights[li].rows} slots)")\n',
                "def _dynamic_tile_warmup_tokens(E: int, topk: int = TOPK, max_tokens: int = 0) -> list[int]:\n"
                '    """Representative token counts hitting every b12x W4A8 dynamic tile_m in {16, 32, 64}\n'
                '    for `E` expert slots (matching _select_dynamic_tile_mn: <=16*E -> 16, <36*E -> 32, >=36*E -> 64),\n'
                '    ensuring T*topk > 64 for tile_m=16 so decode_w4a8_candidate is False (exact prefill cache key)."""\n'
                "    if E <= 0 or topk <= 0:\n"
                "        return []\n"
                "    lo_prefill = max(COMPACT_MAX_TOKENS + 1, (64 // topk) + 1)\n"
                "    hi16 = (16 * E) // topk\n"
                "    lo32 = hi16 + 1\n"
                "    hi32 = (36 * E - 1) // topk\n"
                "    lo64 = (36 * E + topk - 1) // topk\n"
                "    ts: list[int] = []\n"
                "    t16 = min(max(16, lo_prefill), max(1, hi16))\n"
                "    if t16 > 0 and (max_tokens <= 0 or t16 <= max_tokens):\n"
                "        ts.append(t16)\n"
                "    if lo32 <= hi32 and (max_tokens <= 0 or lo32 <= max_tokens):\n"
                "        ts.append(lo32)\n"
                "    if lo64 > 0 and (max_tokens <= 0 or lo64 <= max_tokens):\n"
                "        ts.append(lo64)\n"
                "    return sorted(set(ts))\n"
                "\n"
                "\n"
                "def _warm_dynamic_all_tiles(experts_impl, layer, li: int, token_counts) -> None:\n"
                '    """Warm all b12x dynamic (E, tile_m in {16, 32, 64}) regimes for resident bucket E and scratch pool."""\n'
                "    from vllm.model_executor.layers.fused_moe.b12x import _b12x_scratch_nbytes, _run_b12x_moe_plan\n"
                "\n"
                "    W = S.weights[li]\n"
                "    device = W.w13.device\n"
                "    in_dtype = experts_impl.moe_config.in_dtype\n"
                "    max_T = max((int(c) for c in token_counts if int(c) > 0), default=0)\n"
                "    use_fp32 = _det_fp32_enabled()\n"
                "    apply_rw = bool(getattr(layer, 'apply_router_weight_on_input', False))\n"
                "\n"
                "    # 1. Resident bucket E = W.rows\n"
                "    E_res = int(W.rows)\n"
                "    if E_res not in S.warmed_dynamic:\n"
                "        prepared = experts_impl._prepared()\n"
                "        warmed_ts = []\n"
                "        for T in _dynamic_tile_warmup_tokens(E_res, TOPK, max_T):\n"
                "            plan = experts_impl._plan(\n"
                "                tokens=T, topk=TOPK, activation=layer.activation,\n"
                "                apply_router_weight_on_input=apply_rw,\n"
                "            )\n"
                '            if plan.launch_plan.implementation != "dynamic":\n'
                "                continue\n"
                "            out_dtype = torch.float32 if (use_fp32 and plan.launch_plan.deterministic_output) else in_dtype\n"
                "            x = torch.zeros((T, HID), dtype=in_dtype, device=device)\n"
                "            out = torch.empty((T, HID), dtype=out_dtype, device=device)\n"
                "            ids = torch.arange(TOPK, device=device, dtype=torch.int32).unsqueeze(0).expand(T, -1).contiguous()\n"
                "            ids.remainder_(E_res)\n"
                "            wts = torch.full((T, TOPK), 1.0 / TOPK, dtype=torch.float32, device=device)\n"
                "            scratch = torch.empty((_b12x_scratch_nbytes(plan),), dtype=torch.uint8, device=device)\n"
                "            _run_b12x_moe_plan(\n"
                "                plan=plan, scratch=scratch, hidden_states=x, prepared=prepared,\n"
                "                topk_weights=wts, topk_ids=ids, output=out,\n"
                '                unit_scale_contract=experts_impl._quant_mode == "w4a16",\n'
                "            )\n"
                "            warmed_ts.append((T, plan.launch_plan.execution.tile_m, str(out_dtype).split('.')[-1]))\n"
                "            del x, out, ids, wts, scratch\n"
                "        S.warmed_dynamic.add(E_res)\n"
                '        _log(f"dynamic b12x resident E={E_res} warmed all tiles: {warmed_ts}")\n'
                "\n"
                "    # 2. Scratch pool E = sc.n (once per rank)\n"
                "    if not S.warmed_scratch_dynamic and SCRATCH_SLOTS > 0 and S.I > 0 and S.rec > 0:\n"
                "        sc = _scratch_pool(experts_impl, li, device)\n"
                "        E_sc = int(sc.n)\n"
                "        warmed_sc = []\n"
                "        for T in _dynamic_tile_warmup_tokens(E_sc, TOPK, max_T):\n"
                "            plan, (buf, tmp) = sc.plan(T, TOPK, _b12x_scratch_nbytes)\n"
                '            if plan.launch_plan.implementation != "dynamic":\n'
                "                continue\n"
                "            det_fp32 = bool(use_fp32 and plan.launch_plan.deterministic_output)\n"
                "            out = torch.empty((T, HID), dtype=torch.float32, device=device) if det_fp32 else tmp\n"
                "            x = torch.zeros((T, HID), dtype=in_dtype, device=device)\n"
                "            ids = torch.arange(TOPK, device=device, dtype=torch.int32).unsqueeze(0).expand(T, -1).contiguous()\n"
                "            ids.remainder_(E_sc)\n"
                "            wts = torch.full((T, TOPK), 1.0 / TOPK, dtype=torch.float32, device=device)\n"
                "            _run_b12x_moe_plan(\n"
                "                plan=plan, scratch=buf, hidden_states=x, prepared=sc.prepared,\n"
                "                topk_weights=wts, topk_ids=ids, output=out,\n"
                "                unit_scale_contract=False,\n"
                "            )\n"
                "            warmed_sc.append((T, plan.launch_plan.execution.tile_m, str(out.dtype).split('.')[-1]))\n"
                "            del x, ids, wts\n"
                "            if det_fp32:\n"
                "                del out\n"
                "        S.warmed_scratch_dynamic = True\n"
                '        _log(f"dynamic b12x scratch E={E_sc} warmed all tiles: {warmed_sc}")\n'
                "\n"
                "\n"
                "def on_warmup(experts_impl, layer, token_counts) -> None:\n"
                '    """From B12xExperts.warmup_launches: compile the compact SiTU kernels for the decode token counts b12x warms up,\n'
                '    on this layer\'s prepared weights, before any capture."""\n'
                "    _patch_pcie_ipc_rebind()\n"
                "    _patch_tail_tier2()\n"
                '    li = getattr(experts_impl, "_moet_k31_layer", None)\n'
                "    if li is None:\n"
                "        return\n"
                "    if li not in S.weights:\n"
                "        with S.lock:\n"
                "            _attach(experts_impl, li)\n"
                "    if S.compact is None:\n"
                "        S.compact = _Compact(S.weights[li].w13.device)\n"
                "    done = []\n"
                "    for T in sorted({int(c) for c in token_counts if 0 < int(c) <= COMPACT_MAX_TOKENS}):\n"
                "        S.compact.prepare(T, S.weights[li])\n"
                "        done.append(T)\n"
                '    _log(f"compact SiTU kernels warmed up for token counts {done} (layer {li}, {S.weights[li].rows} slots)")\n'
                "    if WARM_ALL_TILES:\n"
                "        _warm_dynamic_all_tiles(experts_impl, layer, li, token_counts)\n",
            ),
            # 5. Patch D: on_apply launches fused prefill_remap_and_count + async D2H BEFORE resident MoE!
            (
                "    S.ctx.prefill = (li, topk_ids)\n"
                "    if S.prof is not None:\n"
                "        S.prof.note_tokens(T)\n"
                '        S.prof.enter("k31: planned run on the resident experts")\n'
                "    table = S.pools[li].slot_table\n"
                "    return torch.where(topk_ids >= 0, table[topk_ids.clamp(min=0).long()], topk_ids.new_full((), -1)).contiguous()\n",
                "    S.ctx.prefill = (li, topk_ids)\n"
                "    S.ctx.prefill_fast = False\n"
                "    if S.prof is not None:\n"
                "        S.prof.note_tokens(T)\n"
                '        S.prof.enter("k31: planned run on the resident experts")\n'
                "    table = S.pools[li].slot_table\n"
                "    if (PREFILL_FAST_PLAN and SCRATCH_SLOTS and S.layout is not None\n"
                "            and topk_ids.is_cuda and topk_ids.dtype == torch.int32 and topk_ids.is_contiguous()\n"
                '            and hasattr(S.tier.ext, "prefill_remap_and_count")):\n'
                "        sc = _scratch_pool(experts_impl, li, hidden_states.device)\n"
                "        K = int(topk_ids.shape[1])\n"
                "        if sc.res_rids is None or sc.res_rids.shape[0] < T or sc.res_rids.shape[1] != K:\n"
                "            sc.res_rids = torch.empty((T, K), dtype=torch.int32, device=topk_ids.device)\n"
                "        remapped = sc.res_rids[:T]\n"
                "        S.tier.ext.prefill_remap_and_count(topk_ids, table, remapped, sc.counts_dev, sc.counts_host)\n"
                "        sc.hist_ev.record(torch.cuda.current_stream())\n"
                "        S.ctx.prefill_fast = True\n"
                "        return remapped\n"
                "    return torch.where(topk_ids >= 0, table[topk_ids.clamp(min=0).long()], topk_ids.new_full((), -1)).contiguous()\n",
            ),
            # 6. Patch D: _Scratch pre-allocated pinned/device buffers + initial done_ev recording
            (
                "        self.stage_stream = torch.cuda.Stream(device=device) if self.pipe else None\n"
                "        self.ready_ev = [torch.cuda.Event() for _ in range(2)] if self.pipe else None\n"
                "        self.done_ev = [torch.cuda.Event() for _ in range(2)] if self.pipe else None\n",
                "        self.stage_stream = torch.cuda.Stream(device=device) if self.pipe else None\n"
                "        self.ready_ev = [torch.cuda.Event() for _ in range(2)] if self.pipe else None\n"
                "        self.done_ev = [torch.cuda.Event() for _ in range(2)] if self.pipe else None\n"
                "        if self.pipe:\n"
                "            _cur_s = torch.cuda.current_stream(device=device)\n"
                "            self.done_ev[0].record(_cur_s)\n"
                "            self.done_ev[1].record(_cur_s)\n"
                "        _is_cuda = (device.type == 'cuda')\n"
                "        self.counts_dev = torch.empty(S.E, dtype=torch.int32, device=device)\n"
                "        self.counts_host = torch.empty(S.E, dtype=torch.int32, pin_memory=_is_cuda)\n"
                "        self.hist_ev = torch.cuda.Event() if _is_cuda else None\n"
                "        self.res_rids = None\n"
                "        self.round_rids = None\n"
                "        self.rnd_host = torch.empty(n_half, dtype=torch.int64, pin_memory=_is_cuda)\n"
                "        self.arange_dev = torch.arange(n_half, dtype=torch.int32, device=device)\n"
                "        self.slots_prefix = [list(range(k)) for k in range(n_half + 1)]\n",
            ),
            # 7. Patch D: on_apply_end fast planning + Round 0/1 overlap + zero pageable torch.tensor(rnd)
            (
                "    w_victims: list = []\n"
                "    w_experts: list = []\n"
                "    w_slots: list = []\n"
                "    warm_map: dict = {}\n"
                "    if do_warm:\n"
                "        valid = ids >= 0\n"
                "        pc = torch.bincount(ids[valid].long(), minlength=S.E).cpu().numpy().astype(np.int32)\n"
                "        snap = S.manager.policy_snapshot(li)\n"
                "        missing = np.nonzero((pc > 0) & (snap < 0))[0].tolist()\n"
                "        plan_w = S.manager.prefill_warm_plan(S.tier, li, pc, PREFILL_WARM)\n"
                "        if plan_w is not None and plan_w[1]:\n"
                "            w_victims, w_experts, w_slots = plan_w\n"
                "            warm_map = {int(e): int(s) for e, s in zip(w_experts, w_slots)}\n"
                "    else:\n"
                "        valid, missing = _missing_experts(li, ids)\n"
                "    sc.calls += 1\n"
                '    res_acc = getattr(S.ctx, "resident_acc", None)\n'
                "    S.ctx.resident_acc = None\n"
                "    if not missing:\n"
                "        if res_acc is not None:\n"
                "            output.copy_(res_acc)\n"
                "        return\n"
                "    lost = [e for e in missing if not _has_record(li, e)]\n"
                "    if lost:   # neither in a slot nor in the store: the output would silently miss these experts\n"
                '        raise RuntimeError(f"[moet-k31-cpu-tier] layer {li}: experts {lost[:8]} are not resident and have no record")\n'
                "    plan, (buf, tmp) = sc.plan(T, K, scratch_nbytes)\n"
                "    weights = (topk_weights if topk_weights.dtype == torch.float32 else topk_weights.to(torch.float32)).contiguous()\n"
                "    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)\n"
                "    ev0.record()\n"
                "    rounds = [missing[r0:r0 + sc.n] for r0 in range(0, len(missing), sc.n)]\n"
                "    prof = S.prof\n"
                "    acc = None\n"
                "    if PREFILL_FP32:\n"
                "        if res_acc is not None:\n"
                "            acc = res_acc\n"
                "        else:\n"
                "            if sc.acc is None or sc.acc.shape[0] < T:\n"
                "                sc.acc = None\n"
                "                sc.acc = torch.empty(T, HID, dtype=torch.float32, device=output.device)\n"
                "            acc = sc.acc[:T]\n"
                "            acc.copy_(output)\n"
                "    P_warm = S.pools[li] if warm_map else None\n"
                "    if warm_map:\n"
                "        vic_list = [int(v) for v in w_victims if v >= 0]\n"
                "        if vic_list:\n"
                "            S.tier.ext.table_write_many(P_warm.slot_table, vic_list, [-1] * len(vic_list))\n"
                "    if sc.pipe and len(rounds) > 1:\n"
                "        cstream = torch.cuda.current_stream()\n"
                "        sstream = sc.stage_stream\n"
                "        ext, lay = S.tier.ext, S.layout\n"
                "        def _stage_into(bi, rnd_e):\n"
                "            ptrs = [_record_ptr(li, e) for e in rnd_e]\n"
                "            stg = sc.staging_bufs[bi]\n"
                "            pl = sc.pool_bufs[bi]\n"
                "            ext.stage_records(stg, ptrs)\n"
                "            slots = list(range(len(ptrs)))\n"
                "            ext.repack_batch(stg[:len(ptrs)], lay['w13'], lay['w13s'], lay['w2'], lay['w2s'],\n"
                "                             pl['w13'], pl['w13s'], pl['w2'], pl['w2s'], slots)\n"
                "        sc.done_ev[0].record(cstream)\n"
                "        sc.done_ev[1].record(cstream)\n"
                "        with torch.cuda.stream(sstream):\n"
                "            sstream.wait_event(sc.done_ev[0])\n"
                "            _stage_into(0, rounds[0])\n"
                "            sc.ready_ev[0].record(sstream)\n"
                "        for r_i, rnd in enumerate(rounds):\n"
                "            bi = r_i & 1\n"
                "            if r_i + 1 < len(rounds):\n"
                "                nbi = (r_i + 1) & 1\n"
                "                with torch.cuda.stream(sstream):\n"
                "                    sstream.wait_event(sc.done_ev[nbi])\n"
                "                    _stage_into(nbi, rounds[r_i + 1])\n"
                "                    sc.ready_ev[nbi].record(sstream)\n"
                "            cstream.wait_event(sc.ready_ev[bi])\n"
                "            tbl = sc.table_bufs[bi]\n"
                "            tbl.fill_(-1)\n"
                "            tbl[torch.tensor(rnd, dtype=torch.long, device=ids.device)] = torch.arange(len(rnd), dtype=torch.int32, device=ids.device)\n"
                "            rids = torch.where(valid, tbl[ids.clamp(min=0).long()], ids.new_full((), -1)).contiguous()\n"
                "            part = tmp\n"
                "            if PREFILL_FP32 >= 2 and sc.fp32_rounds is not False:\n"
                "                sc.prepared = sc.prepared_bufs[bi]\n"
                "                part = _round_fp32(sc, run_plan, plan, buf, hidden_states, weights, rids, tmp, T)\n"
                "            else:\n"
                "                run_plan(plan=plan, scratch=buf, hidden_states=hidden_states, prepared=sc.prepared_bufs[bi], topk_weights=weights,\n"
                "                         topk_ids=rids, output=tmp, unit_scale_contract=False)\n"
                "            if warm_map:\n"
                "                src_s = [idx for idx, e in enumerate(rnd) if e in warm_map]\n"
                "                if src_s:\n"
                "                    dst_s = [warm_map[rnd[idx]] for idx in src_s]\n"
                "                    pl = sc.pool_bufs[bi]\n"
                "                    ext.copy_slots_d2d(\n"
                '                        pl["w13"], pl["w13s"], pl["w2"], pl["w2s"],\n'
                '                        P_warm.pool["w13"], P_warm.pool["w13s"], P_warm.pool["w2"], P_warm.pool["w2s"],\n'
                "                        src_s, dst_s,\n"
                "                    )\n"
                "            sc.done_ev[bi].record(cstream)\n"
                "            if acc is None:\n"
                "                output.add_(tmp)\n"
                "            else:\n"
                "                acc.add_(part)\n"
                "    else:\n"
                "        for rnd in rounds:\n"
                "            if prof is not None:\n"
                '                prof.enter("k31: stage + repack of streamed experts")\n'
                "            _stage_and_repack(sc, _round_ptrs(sc, li, rnd))\n"
                "            if prof is not None:\n"
                "                prof.exit()\n"
                '                prof.enter("k31: extra run on streamed experts")\n'
                "            sc.table.fill_(-1)\n"
                "            sc.table[torch.tensor(rnd, dtype=torch.long, device=ids.device)] = torch.arange(len(rnd), dtype=torch.int32, device=ids.device)\n"
                "            rids = _scratch_ids(sc, ids, valid)\n"
                "            part = tmp\n"
                "            if PREFILL_FP32 >= 2 and sc.fp32_rounds is not False:\n"
                "                part = _round_fp32(sc, run_plan, plan, buf, hidden_states, weights, rids, tmp, T)\n"
                "            else:\n"
                "                run_plan(plan=plan, scratch=buf, hidden_states=hidden_states, prepared=sc.prepared, topk_weights=weights,\n"
                "                         topk_ids=rids, output=tmp, unit_scale_contract=False)\n"
                "            if warm_map:\n"
                "                src_s = [idx for idx, e in enumerate(rnd) if e in warm_map]\n"
                "                if src_s:\n"
                "                    dst_s = [warm_map[rnd[idx]] for idx in src_s]\n"
                "                    S.tier.ext.copy_slots_d2d(\n"
                '                        sc.pool["w13"], sc.pool["w13s"], sc.pool["w2"], sc.pool["w2s"],\n'
                '                        P_warm.pool["w13"], P_warm.pool["w13s"], P_warm.pool["w2"], P_warm.pool["w2s"],\n'
                "                        src_s, dst_s,\n"
                "                    )\n"
                "            if acc is None:\n"
                "                output.add_(tmp)\n"
                "            else:\n"
                "                acc.add_(part)\n"
                "            if prof is not None:\n"
                "                prof.exit()\n",
                '    fast_plan = bool(getattr(S.ctx, "prefill_fast", False))\n'
                "    S.ctx.prefill_fast = False\n"
                "    w_victims: list = []\n"
                "    w_experts: list = []\n"
                "    w_slots: list = []\n"
                "    warm_map: dict = {}\n"
                "    valid = None\n"
                "    if fast_plan:\n"
                "        # Wait ONLY on hist_ev recorded BEFORE resident MoE -> CPU plans & starts Round 0+1 H2D\n"
                "        # while the GPU is still executing the 10-15 ms resident b12x MoE on cstream!\n"
                "        sc.hist_ev.synchronize()\n"
                "        raw = sc.counts_host.numpy()\n"
                "        missing = np.nonzero(raw < 0)[0].tolist()\n"
                "        if do_warm:\n"
                "            pc = np.abs(raw).astype(np.int32, copy=False)\n"
                "            plan_w = S.manager.prefill_warm_plan(S.tier, li, pc, PREFILL_WARM)\n"
                "            if plan_w is not None and plan_w[1]:\n"
                "                w_victims, w_experts, w_slots = plan_w\n"
                "                warm_map = {int(e): int(s) for e, s in zip(w_experts, w_slots)}\n"
                "    elif do_warm:\n"
                "        valid = ids >= 0\n"
                "        pc = torch.bincount(ids[valid].long(), minlength=S.E).cpu().numpy().astype(np.int32)\n"
                "        snap = S.manager.policy_snapshot(li)\n"
                "        missing = np.nonzero((pc > 0) & (snap < 0))[0].tolist()\n"
                "        plan_w = S.manager.prefill_warm_plan(S.tier, li, pc, PREFILL_WARM)\n"
                "        if plan_w is not None and plan_w[1]:\n"
                "            w_victims, w_experts, w_slots = plan_w\n"
                "            warm_map = {int(e): int(s) for e, s in zip(w_experts, w_slots)}\n"
                "    else:\n"
                "        valid, missing = _missing_experts(li, ids)\n"
                "    sc.calls += 1\n"
                '    res_acc = getattr(S.ctx, "resident_acc", None)\n'
                "    S.ctx.resident_acc = None\n"
                "    if not missing:\n"
                "        if res_acc is not None:\n"
                "            output.copy_(res_acc)\n"
                "        return\n"
                "    lost = [e for e in missing if not _has_record(li, e)]\n"
                "    if lost:   # neither in a slot nor in the store: the output would silently miss these experts\n"
                '        raise RuntimeError(f"[moet-k31-cpu-tier] layer {li}: experts {lost[:8]} are not resident and have no record")\n'
                "    plan, (buf, tmp) = sc.plan(T, K, scratch_nbytes)\n"
                "    rounds = [missing[r0:r0 + sc.n] for r0 in range(0, len(missing), sc.n)]\n"
                "    use_pipe = sc.pipe and (len(rounds) > 1 or (fast_plan and len(rounds) == 1))\n"
                "    cstream = torch.cuda.current_stream()\n"
                "    ext, lay = S.tier.ext, S.layout\n"
                "    def _stage_into(bi, rnd_e):\n"
                "        ptrs = [_record_ptr(li, e) for e in rnd_e]\n"
                "        stg = sc.staging_bufs[bi]\n"
                "        pl = sc.pool_bufs[bi]\n"
                "        ext.stage_records(stg, ptrs)\n"
                "        slots = sc.slots_prefix[len(ptrs)]\n"
                "        ext.repack_batch(stg[:len(ptrs)], lay['w13'], lay['w13s'], lay['w2'], lay['w2s'],\n"
                "                         pl['w13'], pl['w13s'], pl['w2'], pl['w2s'], slots)\n"
                "    if use_pipe:\n"
                "        sstream = sc.stage_stream\n"
                "        if not fast_plan:\n"
                "            sc.done_ev[0].record(cstream)\n"
                "            sc.done_ev[1].record(cstream)\n"
                "        # Kick off Round 0 H2D immediately on stage_stream (waits only on prior layer's done_ev[0],\n"
                "        # NOT on this layer's resident MoE -> overlaps Round 0 + Round 1 H2D with resident MoE!)\n"
                "        with torch.cuda.stream(sstream):\n"
                "            sstream.wait_event(sc.done_ev[0])\n"
                "            _stage_into(0, rounds[0])\n"
                "            sc.ready_ev[0].record(sstream)\n"
                "    weights = (topk_weights if topk_weights.dtype == torch.float32 else topk_weights.to(torch.float32)).contiguous()\n"
                "    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)\n"
                "    ev0.record()\n"
                "    prof = S.prof\n"
                "    acc = None\n"
                "    if PREFILL_FP32:\n"
                "        if res_acc is not None:\n"
                "            acc = res_acc\n"
                "        else:\n"
                "            if sc.acc is None or sc.acc.shape[0] < T:\n"
                "                sc.acc = None\n"
                "                sc.acc = torch.empty(T, HID, dtype=torch.float32, device=output.device)\n"
                "            acc = sc.acc[:T]\n"
                "            acc.copy_(output)\n"
                "    P_warm = S.pools[li] if warm_map else None\n"
                "    if warm_map:\n"
                "        vic_list = [int(v) for v in w_victims if v >= 0]\n"
                "        if vic_list:\n"
                "            ext.table_write_many(P_warm.slot_table, vic_list, [-1] * len(vic_list))\n"
                "    use_scratch_remap = bool(\n"
                "        PREFILL_FAST_PLAN and ids.is_cuda and ids.dtype == torch.int32\n"
                '        and ids.is_contiguous() and hasattr(ext, "scratch_remap")\n'
                "    )\n"
                "    if use_scratch_remap:\n"
                "        if sc.round_rids is None or sc.round_rids.shape[0] < T or sc.round_rids.shape[1] != K:\n"
                "            sc.round_rids = torch.empty((T, K), dtype=torch.int32, device=ids.device)\n"
                "    def _round_rids(bi, rnd_e):\n"
                "        nonlocal valid\n"
                "        if use_scratch_remap and len(rnd_e) <= 256:\n"
                "            r = sc.round_rids[:T]\n"
                "            ext.scratch_remap(ids, r, S.E, rnd_e)\n"
                "            return r\n"
                "        tbl = sc.table_bufs[bi] if bi is not None else sc.table\n"
                "        tbl.fill_(-1)\n"
                "        k_r = len(rnd_e)\n"
                "        if PREFILL_FAST_PLAN:\n"
                "            if sc.rnd_host.numel() < k_r:\n"
                "                sc.rnd_host = torch.empty(k_r, dtype=torch.int64, pin_memory=(ids.device.type == 'cuda'))\n"
                "                sc.arange_dev = torch.arange(k_r, dtype=torch.int32, device=ids.device)\n"
                "            sc.rnd_host[:k_r].copy_(torch.as_tensor(rnd_e, dtype=torch.int64))\n"
                "            tbl[sc.rnd_host[:k_r].to(ids.device, non_blocking=True)] = sc.arange_dev[:k_r]\n"
                "        else:\n"
                "            tbl[torch.tensor(rnd_e, dtype=torch.long, device=ids.device)] = torch.arange(k_r, dtype=torch.int32, device=ids.device)\n"
                "        if valid is None:\n"
                "            valid = ids >= 0\n"
                "        return torch.where(valid, tbl[ids.clamp(min=0).long()], ids.new_full((), -1)).contiguous()\n"
                "    if use_pipe:\n"
                "        for r_i, rnd in enumerate(rounds):\n"
                "            bi = r_i & 1\n"
                "            if r_i + 1 < len(rounds):\n"
                "                nbi = (r_i + 1) & 1\n"
                "                with torch.cuda.stream(sstream):\n"
                "                    sstream.wait_event(sc.done_ev[nbi])\n"
                "                    _stage_into(nbi, rounds[r_i + 1])\n"
                "                    sc.ready_ev[nbi].record(sstream)\n"
                "            cstream.wait_event(sc.ready_ev[bi])\n"
                "            rids = _round_rids(bi, rnd)\n"
                "            part = tmp\n"
                "            if PREFILL_FP32 >= 2 and sc.fp32_rounds is not False:\n"
                "                sc.prepared = sc.prepared_bufs[bi]\n"
                "                part = _round_fp32(sc, run_plan, plan, buf, hidden_states, weights, rids, tmp, T)\n"
                "            else:\n"
                "                run_plan(plan=plan, scratch=buf, hidden_states=hidden_states, prepared=sc.prepared_bufs[bi], topk_weights=weights,\n"
                "                         topk_ids=rids, output=tmp, unit_scale_contract=False)\n"
                "            if warm_map:\n"
                "                src_s = [idx for idx, e in enumerate(rnd) if e in warm_map]\n"
                "                if src_s:\n"
                "                    dst_s = [warm_map[rnd[idx]] for idx in src_s]\n"
                "                    pl = sc.pool_bufs[bi]\n"
                "                    ext.copy_slots_d2d(\n"
                '                        pl["w13"], pl["w13s"], pl["w2"], pl["w2s"],\n'
                '                        P_warm.pool["w13"], P_warm.pool["w13s"], P_warm.pool["w2"], P_warm.pool["w2s"],\n'
                "                        src_s, dst_s,\n"
                "                    )\n"
                "            sc.done_ev[bi].record(cstream)\n"
                "            if acc is None:\n"
                "                output.add_(tmp)\n"
                "            else:\n"
                "                acc.add_(part)\n"
                "    else:\n"
                "        for rnd in rounds:\n"
                "            if prof is not None:\n"
                '                prof.enter("k31: stage + repack of streamed experts")\n'
                "            _stage_and_repack(sc, _round_ptrs(sc, li, rnd))\n"
                "            if prof is not None:\n"
                "                prof.exit()\n"
                '                prof.enter("k31: extra run on streamed experts")\n'
                "            rids = _round_rids(None, rnd)\n"
                "            part = tmp\n"
                "            if PREFILL_FP32 >= 2 and sc.fp32_rounds is not False:\n"
                "                part = _round_fp32(sc, run_plan, plan, buf, hidden_states, weights, rids, tmp, T)\n"
                "            else:\n"
                "                run_plan(plan=plan, scratch=buf, hidden_states=hidden_states, prepared=sc.prepared, topk_weights=weights,\n"
                "                         topk_ids=rids, output=tmp, unit_scale_contract=False)\n"
                "            if warm_map:\n"
                "                src_s = [idx for idx, e in enumerate(rnd) if e in warm_map]\n"
                "                if src_s:\n"
                "                    dst_s = [warm_map[rnd[idx]] for idx in src_s]\n"
                "                    ext.copy_slots_d2d(\n"
                '                        sc.pool["w13"], sc.pool["w13s"], sc.pool["w2"], sc.pool["w2s"],\n'
                '                        P_warm.pool["w13"], P_warm.pool["w13s"], P_warm.pool["w2"], P_warm.pool["w2s"],\n'
                "                        src_s, dst_s,\n"
                "                    )\n"
                "            if acc is None:\n"
                "                output.add_(tmp)\n"
                "            else:\n"
                "                acc.add_(part)\n"
                "            if prof is not None:\n"
                "                prof.exit()\n"
                "        if sc.done_ev is not None:\n"
                "            sc.done_ev[0].record(cstream)\n"
                "            sc.done_ev[1].record(cstream)\n",
            ),
            # 8. Patch D: ensure valid is materialized if DEBUG_PREFILL runs after fast_plan
            (
                "    if DEBUG_PREFILL:\n"
                "        _debug_prefill_reference(sc, li, ids, valid, weights, hidden_states, output, run_plan, plan, buf, T)\n",
                "    if DEBUG_PREFILL:\n"
                "        _debug_prefill_reference(sc, li, ids, (ids >= 0) if valid is None else valid, weights, hidden_states, output, run_plan, plan, buf, T)\n",
            ),
            # 9. Patch D: keep done_ev consistent if _stage_routed touches sc.pool on cstream
            (
                "    sc.table[torch.tensor(order, dtype=torch.long, device=sc.table.device)] = torch.arange(len(order), dtype=torch.int32, device=sc.table.device)\n"
                "    return order, release\n",
                "    sc.table[torch.tensor(order, dtype=torch.long, device=sc.table.device)] = torch.arange(len(order), dtype=torch.int32, device=sc.table.device)\n"
                "    if sc.done_ev is not None and sc.table.is_cuda:\n"
                "        _cs = torch.cuda.current_stream()\n"
                "        sc.done_ev[0].record(_cs)\n"
                "        sc.done_ev[1].record(_cs)\n"
                "    return order, release\n",
            ),
        ],
        "Patches A+B+D: vllm_moet_k31_cpu_tier.py",
        is_python=True,
        check=check,
    )


def patch_e_b12x_dynamic(site: Path, check: bool) -> bool:
    """Patch E: use plain store_bf16x2 + skip redundant Phase-0 zero-clear for deterministic tile_m=32."""
    dyn_py = site / "flashinfer/experimental/b12x/moe/_shared/kernels/dynamic.py"
    return patch_file(
        dyn_py,
        [
            (
                "from b12x._lib.intrinsics import (\n"
                "    scatter_add_bf16x2,\n"
                "    scatter_add_v4_bf16x2,\n"
                ")\n",
                f"# {MARK} (Patch E)\n"
                "from b12x._lib.intrinsics import (\n"
                "    scatter_add_bf16x2,\n"
                "    scatter_add_v4_bf16x2,\n"
                "    store_bf16x2,\n"
                ")\n",
            ),
            (
                "                    if row_lo < valid_rows:\n"
                "                        physical_row = physical_row_base + row_lo\n"
                "                        tok = token_map[physical_row].to(Int32)\n"
                "                        scale = down_scale * token_weights[physical_row].to(\n"
                "                            cutlass.Float32\n"
                "                        )\n"
                "                        scatter_add_bf16x2(\n"
                "                            get_ptr_as_int64(scatter_output, tok * scatter_n + col),\n"
                "                            scale * facc[blk, nt, 0],\n"
                "                            scale * facc[blk, nt, 1],\n"
                "                        )\n"
                "                    if row_hi < valid_rows:\n"
                "                        physical_row = physical_row_base + row_hi\n"
                "                        tok = token_map[physical_row].to(Int32)\n"
                "                        scale = down_scale * token_weights[physical_row].to(\n"
                "                            cutlass.Float32\n"
                "                        )\n"
                "                        scatter_add_bf16x2(\n"
                "                            get_ptr_as_int64(scatter_output, tok * scatter_n + col),\n"
                "                            scale * facc[blk, nt, 2],\n"
                "                            scale * facc[blk, nt, 3],\n"
                "                        )\n",
                "                    if row_lo < valid_rows:\n"
                "                        physical_row = physical_row_base + row_lo\n"
                "                        tok = token_map[physical_row].to(Int32)\n"
                "                        scale = down_scale * token_weights[physical_row].to(\n"
                "                            cutlass.Float32\n"
                "                        )\n"
                "                        out_addr_lo = get_ptr_as_int64(\n"
                "                            scatter_output,\n"
                "                            Int64(tok) * Int64(scatter_n) + Int64(col),\n"
                "                        )\n"
                "                        if cutlass.const_expr(self.deterministic_output):\n"
                "                            # Deterministic token_map holds unique pair_idx -> single producer per (pair_idx, col).\n"
                "                            store_bf16x2(\n"
                "                                out_addr_lo,\n"
                "                                scale * facc[blk, nt, 0],\n"
                "                                scale * facc[blk, nt, 1],\n"
                "                            )\n"
                "                        else:\n"
                "                            scatter_add_bf16x2(\n"
                "                                out_addr_lo,\n"
                "                                scale * facc[blk, nt, 0],\n"
                "                                scale * facc[blk, nt, 1],\n"
                "                            )\n"
                "                    if row_hi < valid_rows:\n"
                "                        physical_row = physical_row_base + row_hi\n"
                "                        tok = token_map[physical_row].to(Int32)\n"
                "                        scale = down_scale * token_weights[physical_row].to(\n"
                "                            cutlass.Float32\n"
                "                        )\n"
                "                        out_addr_hi = get_ptr_as_int64(\n"
                "                            scatter_output,\n"
                "                            Int64(tok) * Int64(scatter_n) + Int64(col),\n"
                "                        )\n"
                "                        if cutlass.const_expr(self.deterministic_output):\n"
                "                            store_bf16x2(\n"
                "                                out_addr_hi,\n"
                "                                scale * facc[blk, nt, 2],\n"
                "                                scale * facc[blk, nt, 3],\n"
                "                            )\n"
                "                        else:\n"
                "                            scatter_add_bf16x2(\n"
                "                                out_addr_hi,\n"
                "                                scale * facc[blk, nt, 2],\n"
                "                                scale * facc[blk, nt, 3],\n"
                "                            )\n",
            ),
            (
                "        if cutlass.const_expr(\n"
                "            not (self.deterministic_output and self.external_materialized_fc2)\n"
                "        ):\n",
                "        # Both split (external_materialized_fc2) and inline (_run_w4a8_materialized_fc2) materialized FC2\n"
                "        # overwrite every valid (pair_idx, col) once under deterministic_output, and W4A16TopKSumKernel\n"
                "        # skips raw_expert < 0, so the full route_output zero-clear is redundant for materialize_intermediate.\n"
                "        if cutlass.const_expr(\n"
                "            not (self.deterministic_output and self.materialize_intermediate)\n"
                "        ):\n",
            ),
        ],
        "Patch E: b12x/moe/_shared/kernels/dynamic.py",
        is_python=True,
        check=check,
    )


def build_artifacts(
    fast_dir: Path,
    cpu_tier_dir: Path,
    cpu_moe_dir: Path,
    arch: str,
    max_jobs: int,
) -> None:
    """Compile all updated CUDA/C++ extensions cleanly (CPU-only safe, no GPU required)."""
    env_base = dict(os.environ)
    env_base["MAX_JOBS"] = str(max_jobs)

    # 1. Patch A: rebuild b12x_moe_fused_k31_sm120.so (sm_120a)
    fused_ext_dir = fast_dir / "ext" / "b12x_moe_fused_k31_sm120"
    if fused_ext_dir.exists():
        shutil.rmtree(fused_ext_dir)
    env_a = dict(
        env_base,
        K31_FAST_SM120_EXT_DIR=str(fast_dir / "ext"),
        TORCH_CUDA_ARCH_LIST="12.0a",
    )
    print("[build] compiling b12x_moe_fused_k31_sm120 (sm_120a)...", flush=True)
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            (
                f"import sys; sys.path.insert(0, {str(fast_dir)!r}); "
                "import k31_fast_sm120 as kf; ext = kf.fused_moe_ext(); "
                "print('built b12x_moe_fused_k31_sm120: max_expert_ids =', ext.max_expert_ids(), 'ctrl_ints =', ext.ctrl_ints())"
            ),
        ],
        check=True,
        env=env_a,
    )

    # 2. Patch C: rebuild libcpu_tier_k31_tp{8,4}.so
    for tp in ("8", "4"):
        print(f"[build] compiling libcpu_tier_k31_tp{tp}.so (ARCH={arch})...", flush=True)
        env_c = dict(
            env_base,
            ARCH=arch,
            TP=tp,
            URING_DIR=str(cpu_tier_dir),
            KERNEL_SRC=str(cpu_moe_dir / "cpu_moe_k31.cpp"),
            OUT=str(cpu_tier_dir / f"libcpu_tier_k31_tp{tp}.so"),
        )
        subprocess.run(["bash", str(cpu_tier_dir / "build.sh")], check=True, env=env_c)

    # 3. Patch D: rebuild moet_cpu_tier_cuda_k31_tp{8,4}
    torch_ext_dir = cpu_tier_dir / "torch_ext"
    if torch_ext_dir.exists():
        shutil.rmtree(torch_ext_dir)
    torch_ext_dir.mkdir(parents=True, exist_ok=True)
    env_d = dict(
        env_base,
        K31_CPU_TIER_EXT_DIR=str(torch_ext_dir),
        TORCH_CUDA_ARCH_LIST="12.0",
        MOET_CPU_TIER_ARCH="12.0",
    )
    print("[build] compiling moet_cpu_tier_cuda_k31_tp{8,4} (sm_120)...", flush=True)
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            (
                f"import sys; sys.path.insert(0, {str(cpu_tier_dir)!r}); "
                "from cpu_tier_gpu import cuda_ext; "
                "[print(f'built TP{tp}: prefill_remap_and_count={hasattr(cuda_ext(tp), \"prefill_remap_and_count\")} scratch_remap={hasattr(cuda_ext(tp), \"scratch_remap\")}') for tp in (8, 4)]"
            ),
        ],
        check=True,
        env=env_d,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Apply & build Kimi-K3.1-Pro r9 core speed/runtime patches.")
    ap.add_argument("--site", type=Path, default=None, help="Python site-packages directory containing vllm & flashinfer")
    ap.add_argument("--fast-dir", type=Path, default=Path("/opt/vllm-moet/k31_fast_sm120"))
    ap.add_argument("--cpu-tier-dir", type=Path, default=Path("/opt/vllm-moet/k31/cpu_tier"))
    ap.add_argument("--cpu-moe-dir", type=Path, default=Path("/opt/vllm-moet/k31/cpu_moe"))
    ap.add_argument("--arch", default="znver4", help="-march target for libcpu_tier_k31_tp{8,4}.so")
    ap.add_argument("--max-jobs", type=int, default=4, help="Parallel build jobs (default 4)")
    ap.add_argument("--no-build", action="store_true", help="Patch source files only; skip C++/CUDA rebuilds")
    ap.add_argument("--check", action="store_true", help="Dry-run verification only (write nothing)")
    args = ap.parse_args()

    if args.site is None:
        import vllm
        site = Path(vllm.__file__).resolve().parent.parent
    else:
        site = args.site

    a_mod = patch_a_fused_moe(args.fast_dir, args.check)
    c_mod = patch_c_nice(args.cpu_tier_dir, args.cpu_moe_dir, args.check)
    d_cu_mod = patch_d_cuda(args.cpu_tier_dir, args.check)
    bd_py_mod = patch_b_and_d_python(args.cpu_tier_dir, args.check)
    e_mod = patch_e_b12x_dynamic(site, args.check)

    if args.check:
        print("[ok  ] all 5 r9 core patches verified (--check)")
        return 0

    for pyf in (
        args.fast_dir / "k31_fast_sm120.py",
        args.cpu_tier_dir / "vllm_moet_k31_cpu_tier.py",
        site / "flashinfer/experimental/b12x/moe/_shared/kernels/dynamic.py",
    ):
        py_compile.compile(str(pyf), doraise=True)
    print("[ok  ] py_compile passed on all modified Python files")

    if not args.no_build:
        if any((a_mod, c_mod, d_cu_mod)) or not (
            (args.fast_dir / "ext" / "b12x_moe_fused_k31_sm120" / "b12x_moe_fused_k31_sm120.so").is_file()
            and (args.cpu_tier_dir / "torch_ext" / "moet_cpu_tier_cuda_k31_tp8" / "moet_cpu_tier_cuda_k31_tp8.so").is_file()
        ):
            build_artifacts(args.fast_dir, args.cpu_tier_dir, args.cpu_moe_dir, args.arch, args.max_jobs)
        else:
            print("[skip] C++/CUDA sources already patched and built")
    elif bd_py_mod or e_mod:
        print("[skip] --no-build set; skipped C++/CUDA compilation")

    print("[ok  ] r9 core patches complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
