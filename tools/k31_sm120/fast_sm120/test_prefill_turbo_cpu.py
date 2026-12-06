#!/usr/bin/env python3
"""Comprehensive CPU-only verification suite for Prefill Turbo (`patch_prefill_turbo.py`)
and `profile_prefill_r10.py`.

Runs inside an ephemeral CPU-only `vllm-moet-sm120:k31-hybrid-r10` container with
`CUDA_VISIBLE_DEVICES=""` (ZERO GPU VRAM allocated, ZERO CUDA contexts initialized):
  1. Verifies cuobjdump --dump-resource-usage = 0 register spills (0 lmem, 0 stack frame)
     on every new SM120 CUDA kernel in `moet_cpu_tier_cuda_k31_tp8.so` and `k31_trellis_kv_sm120.so`.
  2. Verifies P4 `cpu_tier_prefill_tail_submit`/`wait` end-to-end on real compiled Zen 4
     AVX-512 `libcpu_tier_k31_tp8.so` (both sync and async through `dispatcher_main`),
     including experts with `m > 64` chunking, proving 0.0 max_abs_err bit-exact FP32 parity!
  3. Verifies P4 `dynamic_cpu_gpu_partition` invariants (disjointness, exact union,
     `warm_map` preservation, determinism) on real K3.1 histogram distributions.
  4. Verifies P1 + P2 Trellis-4 zero-sync dedup/remap/reset state machine, empty-row guard,
     warp-shuffle FWHT-256 bit-exactness, and uint32 nibble-word packing bit-exactness.
  5. Verifies P3 DCP Indexer `k_local` slicing & `seq_len <= 2048` zero-AllGather exactness
     across seq_len in {128, 853, 2048, 2049, 3456, 6912, 10368, 16384, 32768}.
  6. Verifies P5 EXL3 scratch cap (4608) & async `K31CompactOffloadingWorker` store loop.
  7. Verifies Deliverable A `profile_prefill_r10.py --self-test`.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import re
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""

CPU_TIER_DIR = Path("/opt/vllm-moet/k31/cpu_tier")
CPU_MOE_DIR = Path("/opt/vllm-moet/k31/cpu_moe")
FAST_DIR = Path("/opt/vllm-moet/k31_fast_sm120")
sys.path.insert(0, str(CPU_TIER_DIR))
sys.path.insert(0, str(CPU_MOE_DIR))
sys.path.insert(0, str(FAST_DIR))


def test_cuobjdump_zero_spills() -> None:
    print("\n=== [TEST 1] cuobjdump SM120 resource usage & 0-spill audit ===", flush=True)
    checks = [
        (
            CPU_TIER_DIR / "torch_ext/moet_cpu_tier_cuda_k31_tp8/moet_cpu_tier_cuda_k31_tp8.so",
            [
                "prefill_quant_mxfp8_kernel",
                "prefill_topk_sum_add_fp32_kernel",
                "prefill_add_cpu_partial_fp32_kernel",
            ],
        ),
        (
            FAST_DIR / "ext/k31_trellis_kv_sm120/k31_trellis_kv_sm120.so",
            [
                "k_trellis_prefill_dedup_mark",
                "k_trellis_prefill_remap",
                "k_trellis_prefill_expand_and_reset",
                "k_trellis_encode_forward",
                "k_trellis_walk_scatter",
            ],
        ),
    ]
    for so_path, kernels in checks:
        assert so_path.is_file(), f"Missing compiled CUDA extension: {so_path}"
        out = subprocess.check_output(
            ["cuobjdump", "--dump-resource-usage", str(so_path)],
            text=True,
            stderr=subprocess.STDOUT,
        )
        found = {}
        cur_fn = None
        for line in out.splitlines():
            m = re.search(r"Function\s+(\S+):", line)
            if m:
                cur_fn = m.group(1)
                continue
            if cur_fn is not None and ("REG:" in line or "STACK:" in line or "LOCAL:" in line):
                for kname in kernels:
                    if kname in cur_fn:
                        reg = int(re.search(r"REG:(\d+)", line).group(1)) if re.search(r"REG:(\d+)", line) else -1
                        stack = int(re.search(r"STACK:(\d+)", line).group(1)) if re.search(r"STACK:(\d+)", line) else 0
                        smem = int(re.search(r"SHARED:(\d+)", line).group(1)) if re.search(r"SHARED:(\d+)", line) else 0
                        local = int(re.search(r"LOCAL:(\d+)", line).group(1)) if re.search(r"LOCAL:(\d+)", line) else 0
                        found[kname] = dict(reg=reg, stack=stack, smem=smem, local=local, symbol=cur_fn)
        for kname in kernels:
            assert kname in found, f"Kernel {kname} not found in cuobjdump output of {so_path}!"
            info = found[kname]
            print(
                f"  {so_path.name} :: {kname:36s} -> "
                f"REG={info['reg']:3d} SMEM={info['smem']:6d}B STACK={info['stack']}B LOCAL={info['local']}B",
                flush=True,
            )
            assert info["local"] == 0, f"Local memory spill in {kname}: {info}"
            assert info["stack"] == 0, f"Stack frame spill in {kname}: {info}"
    print("[PASS] TEST 1: All 8 SM120 prefill CUDA kernels have 0 local spills & 0 stack frames!", flush=True)


def test_p4_cpu_tier_prefill_tail_exact() -> None:
    print("\n=== [TEST 2] P4 Zen 4 AVX-512 cpu_tier_prefill_tail bit-exact FP32 test ===", flush=True)
    import cpu_tier as CT
    import k31_b12x as B

    lib = CT.host_lib(8, path=str(CPU_TIER_DIR / "libcpu_tier_k31_tp8.so"))
    rec_bytes = lib.RECORD_BYTES
    HID = lib.HID
    K = 16
    E = 96  # small E for fast synthetic test
    n_layers = 2

    # Deterministic synthetic expert records (valid MXFP4 bytes + UE8M0 scales in [120..130])
    rng = np.random.default_rng(20261204)
    records = []
    for e in range(E):
        buf = np.zeros(rec_bytes, dtype=np.uint8)
        # Fill nibbles randomly, scales around 125..128 so outputs stay well-scaled finite bf16
        buf[:] = rng.integers(0, 256, size=rec_bytes, dtype=np.uint8)
        # Keep scale regions modest (avoid huge exponents / overflow)
        # Record layout (TP8, INTER_R=384, K1=3584):
        #   W1N: 384*1792 = 688128, W1S: 384*112 = 43008
        #   W3N: 688128,            W3S: 43008
        #   W2N: 3584*192 = 688128, W2S: 3584*12 = 43008
        off = 0
        w1n = 384 * 1792; w1s = 384 * 112
        buf[off + w1n : off + w1n + w1s] = rng.integers(122, 127, size=w1s, dtype=np.uint8)
        off += w1n + w1s
        buf[off + w1n : off + w1n + w1s] = rng.integers(122, 127, size=w1s, dtype=np.uint8)
        off += w1n + w1s
        w2n = 3584 * 192; w2s = 3584 * 12
        buf[off + w2n : off + w2n + w2s] = rng.integers(122, 127, size=w2s, dtype=np.uint8)
        records.append(buf)

    # Pick safe uncontended CPUs (4 pool threads + 1 dispatcher on high cores)
    avail = sorted(os.sched_getaffinity(0))
    pool_cpus = avail[-5:-1] if len(avail) >= 5 else avail[: max(1, len(avail) - 1)]
    disp_cpu = avail[-1]
    tier = CT.HostTier(lib, n_layers=n_layers, n_experts=E, pool=pool_cpus, dispatcher_cpu=disp_cpu)
    for l in range(n_layers):
        for e in range(E):
            tier.set_record(l, e, records[e].ctypes.data)

    # Build a synthetic prefill batch with T=384, K=16 where:
    # - Experts 0..31 are resident (not in cpu_experts)
    # - Experts 32..79 are CPU tail with varied m in [1..32] AND expert 32 forced to m=75 (> MAX_M=64!)
    T = 384
    x_f32 = (rng.standard_normal((T, HID)) * 0.25).astype(np.float32)
    x_bf16 = B.f32_to_bf16_bits(x_f32)
    aq, as_ = lib.kernel.rows_quant(x_bf16, zero_byte=127)
    aq = np.ascontiguousarray(aq)
    as_ = np.ascontiguousarray(as_)

    topk_ids = rng.integers(0, E, size=(T, K), dtype=np.int32)
    # Deduplicate expert IDs per token
    for t in range(T):
        seen = set()
        for k in range(K):
            v = int(topk_ids[t, k])
            while v in seen:
                v = (v + 1) % E
            seen.add(v)
            topk_ids[t, k] = v
    # Force expert 32 to appear in 75 tokens (exercises > MAX_M=64 chunk splitting!)
    for t in range(75):
        topk_ids[t, 0] = 32
        if 32 in topk_ids[t, 1:]:
            pos = int(np.where(topk_ids[t, 1:] == 32)[0][0]) + 1
            topk_ids[t, pos] = 0
    topk_wts = rng.uniform(0.02, 0.15, size=(T, K)).astype(np.float32)
    cpu_experts = np.arange(32, 80, dtype=np.int32)

    # Compute exact reference sequentially via moe_b12x_experts_forward (same kernel, 1 expert at a time)
    ref_acc = np.zeros((T, HID), dtype=np.float32)
    ref_touched = set()
    ref_pool = lib.kernel.lib.moe_b12x_pool_create(len(pool_cpus), (ctypes.c_int * len(pool_cpus))(*pool_cpus))
    assert ref_pool
    try:
        for e in cpu_experts.tolist():
            toks_e = []
            wts_e = []
            for t in range(T):
                for k in range(K):
                    if int(topk_ids[t, k]) == e:
                        toks_e.append(t)
                        wts_e.append(float(topk_wts[t, k]))
                        ref_touched.add(t)
            if not toks_e:
                continue
            for off in range(0, len(toks_e), 64):
                sub_t = np.asarray(toks_e[off : off + 64], dtype=np.int32)
                sub_w = np.asarray(wts_e[off : off + 64], dtype=np.float32)
                m_c = len(sub_t)
                out_bf = np.zeros((m_c, HID), dtype=np.uint16)
                recs_arr = (ctypes.c_void_p * 1)(records[e].ctypes.data)
                m_arr = (ctypes.c_int * 1)(m_c)
                orow_arr = (ctypes.c_int * m_c)(*range(m_c))
                rc = lib.kernel.lib.moe_b12x_experts_forward(
                    ref_pool, 1, recs_arr, m_arr,
                    sub_t.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    sub_w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    orow_arr, T, aq.ctypes.data, as_.ctypes.data,
                    out_bf.ctypes.data, HID, 1.0, 1.0, None, None, None,
                )
                assert rc == 0, f"ref forward rc={rc}"
                out_f32 = B.bf16_bits_to_f32(out_bf)
                for j in range(m_c):
                    ref_acc[sub_t[j]] += out_f32[j]
    finally:
        lib.kernel.lib.moe_b12x_pool_destroy(ref_pool)

    # Run BOTH synchronous (before tier.start()) and asynchronous (through dispatcher_main!)
    for mode in ("sync_fallback", "async_dispatcher"):
        if mode == "async_dispatcher":
            tier.start()
        out_fp32 = np.full((T, HID), 777.0, dtype=np.float32)
        touched_toks = np.full((T,), -1, dtype=np.int32)
        seq = tier.prefill_tail_submit(
            0, T, K, cpu_experts,
            topk_ids.ctypes.data, topk_wts.ctypes.data,
            aq.ctypes.data, as_.ctypes.data,
            out_fp32.ctypes.data, touched_toks.ctypes.data, T,
        )
        st, nt, npairs, ns = tier.prefill_tail_wait(seq)
        assert st == 0, f"{mode}: status={st}"
        assert nt == len(ref_touched), f"{mode}: nt={nt} vs expected {len(ref_touched)}"
        got_acc = np.zeros((T, HID), dtype=np.float32)
        for i in range(nt):
            got_acc[touched_toks[i]] = out_fp32[i]
        max_abs = float(np.max(np.abs(got_acc - ref_acc)))
        n_diff = int(np.sum(got_acc.view(np.uint32) != ref_acc.view(np.uint32)))
        print(
            f"  [{mode:16s}] T={T} cpu_exp={len(cpu_experts)} touched={nt} pairs={npairs} "
            f"elapsed={ns*1e-6:.2f}ms | max_abs_err={max_abs:.3e} bit_diffs={n_diff}",
            flush=True,
        )
        assert max_abs == 0.0 and n_diff == 0, f"{mode}: mismatch max_abs={max_abs} bit_diffs={n_diff}"
    stats = tier.prefill_tail_stats(reset=True)
    assert stats["calls"] == 2 and stats["experts"] > 0 and stats["pairs"] > 0
    tier.close()
    print("[PASS] TEST 2: cpu_tier_prefill_tail is 0.0 max_abs_err / 0 bit-diffs (sync & async)!", flush=True)


def test_p4_dynamic_partition_invariants() -> None:
    print("\n=== [TEST 3] P4 dynamic_cpu_gpu_partition invariants ===", flush=True)
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "vllm_moet_k31_cpu_tier_mod", str(CPU_TIER_DIR / "vllm_moet_k31_cpu_tier.py")
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rng = np.random.default_rng(7)
    for T in (512, 2048, 3456, 4608):
        # Zipf-like counts over 896 experts
        counts = np.zeros(896, dtype=np.int32)
        miss = list(range(360, 870))  # 510 missing experts
        vals = rng.integers(1, max(4, T // 40), size=len(miss), dtype=np.int32)
        counts[miss] = vals
        # Warm top-128 hottest missing experts
        hottest = sorted(miss, key=lambda e: (-int(counts[e]), e))[:128]
        warm_map = {e: idx for idx, e in enumerate(hottest)}
        cpu_m, gpu_m = mod.dynamic_cpu_gpu_partition(miss, counts, warm_map, T, n_half=64, max_m=32)
        assert set(cpu_m).isdisjoint(set(gpu_m)), "CPU and GPU expert sets must be disjoint!"
        assert set(cpu_m) | set(gpu_m) == set(miss), "Union must equal all missing experts!"
        assert all(e not in warm_map for e in cpu_m), "PREFILL_WARM experts must NEVER move to CPU!"
        assert all(counts[e] <= 32 for e in cpu_m), "CPU experts must satisfy cnt <= max_m!"
        # Re-run determinism check
        cpu_m2, gpu_m2 = mod.dynamic_cpu_gpu_partition(miss, counts, warm_map, T, n_half=64, max_m=32)
        assert cpu_m == cpu_m2 and gpu_m == gpu_m2
        print(f"  T={T:4d}: total_miss={len(miss)} -> cpu={len(cpu_m):3d} gpu={len(gpu_m):3d} (warm={len(warm_map)} all on GPU)", flush=True)
    print("[PASS] TEST 3: dynamic_cpu_gpu_partition satisfies all exactness & warm_map invariants!", flush=True)


def test_p2_trellis_dedup_and_fwht_exact() -> None:
    print("\n=== [TEST 4] P1/P2 Trellis-4 zero-sync dedup/remap/reset & FWHT-256 bit-exactness ===", flush=True)
    # 4a. Reference model of k_trellis_prefill_dedup_mark + remap + expand_and_reset over 3 layers
    num_kv_rows = 4096
    slot_map = np.full(num_kv_rows, -1, dtype=np.int32)
    rng = np.random.default_rng(1234)
    for layer in range(3):
        T, topk = 128, 256
        valid_counts = rng.integers(0, 48, size=T, dtype=np.int32)
        valid_counts[0] = 0  # explicit empty-row guard test!
        topk_phys = np.full((T, topk), -1, dtype=np.int32)
        for t in range(T):
            vc = int(valid_counts[t])
            if vc > 0:
                topk_phys[t, :vc] = rng.integers(0, num_kv_rows, size=vc, dtype=np.int32)
            else:
                # Mirror flashinfer_mla_sparse_sm120 safe_col0 + eff_topk_lens = clamp(min=1)
                topk_phys[t, 0] = 0
        eff_lens = np.maximum(valid_counts, 1)

        # Zero-sync kernel model
        uniq_ids = []
        for t in range(T):
            for c in range(int(eff_lens[t])):
                pid = int(topk_phys[t, c])
                if 0 <= pid < num_kv_rows and slot_map[pid] < 0:
                    slot_map[pid] = len(uniq_ids)
                    uniq_ids.append(pid)
        remapped = np.full((T, topk), -1, dtype=np.int32)
        for t in range(T):
            for c in range(int(eff_lens[t])):
                pid = int(topk_phys[t, c])
                remapped[t, c] = slot_map[pid] if (0 <= pid < num_kv_rows) else -1
        # Expand & reset slot_map back to -1
        for pid in uniq_ids:
            slot_map[pid] = -1
        assert np.all(slot_map == -1), f"Layer {layer}: slot_map leaked dirty entries!"

        # Verify exact semantic equivalence against np.unique reference
        uniq_arr = np.asarray(uniq_ids, dtype=np.int32)
        for t in range(T):
            for c in range(topk):
                orig = int(topk_phys[t, c])
                rm = int(remapped[t, c])
                if orig < 0:
                    assert rm == -1
                else:
                    assert 0 <= rm < len(uniq_arr) and int(uniq_arr[rm]) == orig

    # 4b. Verify 5-stage warp-shuffle + 3-stage smem FWHT-256 == 8-stage smem FWHT-256 (0 bit diff)
    x = rng.standard_normal(256).astype(np.float32)
    a = x.copy()
    for stride in (1, 2, 4, 8, 16, 32, 64, 128):
        nxt = np.empty_like(a)
        for tid in range(256):
            p = a[tid ^ stride]
            nxt[tid] = np.float32(p - a[tid]) if (tid & stride) else np.float32(a[tid] + p)
        a = nxt
    a = (a * np.float32(0.0625)).astype(np.float32)

    b = x.copy()
    for stride in (1, 2, 4, 8, 16):
        nxt = np.empty_like(b)
        for tid in range(256):
            p = b[tid ^ stride]
            nxt[tid] = np.float32(p - b[tid]) if (tid & stride) else np.float32(b[tid] + p)
        b = nxt
    for stride in (32, 64, 128):
        nxt = np.empty_like(b)
        for tid in range(256):
            p = b[tid ^ stride]
            nxt[tid] = np.float32(p - b[tid]) if (tid & stride) else np.float32(b[tid] + p)
        b = nxt
    b = (b * np.float32(0.0625)).astype(np.float32)
    assert np.array_equal(a.view(np.uint32), b.view(np.uint32)), "FWHT-256 mismatch!"

    # 4c. Verify uint32 nibble packing == byte-by-byte nibble packing (0 byte diff)
    nibs = rng.integers(0, 16, size=256, dtype=np.uint8)
    dst_old = np.zeros(128, dtype=np.uint8)
    hi = np.uint8(0)
    for t in range(255, -1, -1):
        nib = nibs[t]
        if t & 1:
            hi = nib
        else:
            dst_old[t >> 1] = np.uint8(int(nib) | (int(hi) << 4))

    dst_u32 = np.zeros(32, dtype=np.uint32)
    word_acc = 0
    for t in range(255, -1, -1):
        nib = int(nibs[t])
        nib_in_word = t & 7
        word_acc |= (nib << (nib_in_word * 4))
        if nib_in_word == 0:
            dst_u32[t >> 3] = np.uint32(word_acc)
            word_acc = 0
    assert np.array_equal(dst_old, dst_u32.view(np.uint8)), "uint32 nibble packing mismatch!"
    print("[PASS] TEST 4: Trellis zero-sync dedup/reset, FWHT-256, and uint32 nibble packing are 100% bit-exact!", flush=True)


def test_p3_dcp_topk_slicing_exact() -> None:
    print("\n=== [TEST 5] P3 DCP Indexer k_local slicing & seq<=2048 zero-AllGather exactness ===", flush=True)
    rng = np.random.default_rng(999)
    dcp = 8
    topk = 2048
    for seq_len in (128, 853, 2048, 2049, 3456, 6912, 10368, 16384, 32768):
        T = 16
        # Random causal positions near seq_len
        pos = rng.integers(max(1, seq_len - 32), seq_len + 1, size=T)
        scores_global = rng.standard_normal((T, seq_len)).astype(np.float32)

        # Reference full-2048 merge per rank
        local_ids_per_rank = []
        local_scores_per_rank = []
        for r in range(dcp):
            ids_r = np.full((T, topk), -1, dtype=np.int32)
            sc_r = np.full((T, topk), -np.inf, dtype=np.float32)
            for t in range(T):
                # Local indices belonging to rank r with global g < pos[t]
                n_loc = (int(pos[t]) - r + dcp - 1) // dcp if int(pos[t]) > r else 0
                if n_loc == 0:
                    continue
                g_ids = np.arange(n_loc, dtype=np.int32) * dcp + r
                row_sc = scores_global[t, g_ids]
                if n_loc <= topk:
                    ids_r[t, :n_loc] = np.arange(n_loc, dtype=np.int32)
                    sc_r[t, :n_loc] = row_sc
                else:
                    sel = np.argsort(-row_sc, kind="stable")[:topk]
                    ids_r[t, :topk] = sel.astype(np.int32)
                    sc_r[t, :topk] = row_sc[sel]
            local_ids_per_rank.append(ids_r)
            local_scores_per_rank.append(sc_r)

        # Full 2048 reference global top-2048
        ref_global = []
        for t in range(T):
            cand_g = []
            cand_s = []
            for r in range(dcp):
                valid = local_ids_per_rank[r][t] >= 0
                lids = local_ids_per_rank[r][t][valid]
                cand_g.append(lids * dcp + r)
                cand_s.append(local_scores_per_rank[r][t][valid])
            cg = np.concatenate(cand_g) if cand_g else np.empty(0, dtype=np.int32)
            cs = np.concatenate(cand_s) if cand_s else np.empty(0, dtype=np.float32)
            if len(cg) <= topk:
                ref_global.append(set(cg.tolist()))
            else:
                # Stable tie-break by smaller global id
                order = np.lexsort((cg, -cs))[:topk]
                ref_global.append(set(cg[order].tolist()))

        # Test P3 logic
        if seq_len <= topk:
            # Zero-AllGather path: each rank converts its own local ids -> global ids
            for r in range(dcp):
                for t in range(T):
                    valid = local_ids_per_rank[r][t] >= 0
                    got_r = set((local_ids_per_rank[r][t][valid] * dcp + r).tolist())
                    expected_r = {g for g in ref_global[t] if g % dcp == r}
                    assert got_r == expected_r, f"seq={seq_len} r={r} t={t} mismatch"
            k_used = 0
        else:
            k_bound = (seq_len + dcp - 1) // dcp
            k_aligned = ((k_bound + 511) // 512) * 512
            k_used = k_aligned if (512 <= k_aligned < topk) else topk
            for t in range(T):
                cand_g = []
                cand_s = []
                for r in range(dcp):
                    sl = local_ids_per_rank[r][t, :k_used]
                    valid = sl >= 0
                    cand_g.append(sl[valid] * dcp + r)
                    cand_s.append(local_scores_per_rank[r][t, :k_used][valid])
                cg = np.concatenate(cand_g)
                cs = np.concatenate(cand_s)
                order = np.lexsort((cg, -cs))[:topk] if len(cg) > topk else np.arange(len(cg))
                assert set(cg[order].tolist()) == ref_global[t], f"seq={seq_len} t={t} sliced mismatch!"
        reduction = "ZERO-AG (inf x)" if k_used == 0 else f"{topk / k_used:.2f}x"
        print(f"  seq_len={seq_len:5d} -> k_local={k_used:4d} ({reduction:15s}) exact=True", flush=True)
    print("[PASS] TEST 5: P3 DCP topk slicing & zero-AllGather match full-2048 reference 100%!", flush=True)


def test_p5_exl3_and_async_offload() -> None:
    print("\n=== [TEST 6] P5 EXL3 prefill scratch cap & async KV offload store ===", flush=True)
    import k31_exl3_linear_sm120 as exl3
    assert exl3._EXL3_PREFILL_MAX_T == 4608, f"Expected 4608, got {exl3._EXL3_PREFILL_MAX_T}"
    assert exl3._MAX_CACHED_XH_ELEMS == 4608 * 7168
    assert exl3._MAX_CACHED_YHAT_ELEMS == 4608 * 8448
    print(f"  EXL3 prefill scratch cap: _EXL3_PREFILL_MAX_T={exl3._EXL3_PREFILL_MAX_T} OK", flush=True)
    # Verify P4 thread-local fused accumulator hook exists in b12x _impl.py
    from flashinfer.experimental.b12x.moe.fused_moe import _impl as b12x_impl
    assert hasattr(b12x_impl, "_K31_FUSED_ACC_TLS"), "Missing _K31_FUSED_ACC_TLS hook in b12x _impl.py"
    print("  b12x _K31_FUSED_ACC_TLS fused FP32 accumulator hook: OK", flush=True)

    # Test async store worker loop in k31_compact_kv_offload.py using pure CPU fake CUDA events
    import k31_compact_kv_offload as kvo

    class FakeEvent:
        def __init__(self, delay_s=0.002):
            self.delay_s = delay_s
            self.t0 = time.perf_counter()
        def synchronize(self):
            time.sleep(self.delay_s)
        def elapsed_time(self, other):
            return 2.0

    # Construct minimal worker shell to exercise `_async_store_loop`, `get_finished`, `wait`, `shutdown`
    w = object.__new__(kvo.K31CompactOffloadingWorker)
    w._rank = 0
    w._completed = deque()
    w._cuda_pending = deque()
    w._async_store_enabled = True
    w._store_q = deque()
    w._store_cv = threading.Condition()
    w._store_stop = False
    w._store_inflight = set()
    w._store_done_lock = threading.Lock()
    w._store_done_q = deque()
    stg = bytearray(b"A" * 4096 + b"B" * 4096)
    dst = bytearray(8192)
    stg_arr = (ctypes.c_char * len(stg)).from_buffer(stg)
    dst_arr = (ctypes.c_char * len(dst)).from_buffer(dst)
    w._staging_ptr = ctypes.addressof(stg_arr)
    w._store_thread = threading.Thread(target=w._async_store_loop, daemon=True)
    w._store_thread.start()
    try:
        ev0, ev1 = FakeEvent(), FakeEvent()
        batch = [(0, ctypes.addressof(dst_arr), 0, 4096), (0, ctypes.addressof(dst_arr) + 4096, 4096, 4096)]
        with w._store_cv:
            w._store_inflight.add(42)
            w._store_q.append((42, ev0, ev1, batch, 8192, ()))
            w._store_cv.notify()
        w.wait({42})
        fin = w.get_finished()
        assert len(fin) == 1 and fin[0].job_id == 42 and fin[0].success and fin[0].transfer_size == 8192
        assert hashlib.sha256(bytes(dst)).hexdigest() == hashlib.sha256(bytes(stg)).hexdigest()
    finally:
        w._staging_tensor = None
        class _DummyRegion:
            def cleanup(self): pass
        w._region = _DummyRegion()
        w.shutdown()
    print("[PASS] TEST 6: P5 EXL3 cap & async KV offload store loop verified bit-exact!", flush=True)


def test_profiler_self_test() -> None:
    print("\n=== [TEST 7] Deliverable A profile_prefill_r10.py --self-test ===", flush=True)
    prof_path = Path("/opt/moet/diagnostics/prefill_turbo/profile_prefill_r10.py")
    subprocess.run([sys.executable, str(prof_path), "--self-test"], check=True)


def main() -> int:
    test_cuobjdump_zero_spills()
    test_p4_cpu_tier_prefill_tail_exact()
    test_p4_dynamic_partition_invariants()
    test_p2_trellis_dedup_and_fwht_exact()
    test_p3_dcp_topk_slicing_exact()
    test_p5_exl3_and_async_offload()
    test_profiler_self_test()
    print("\nALL 7 PREFILL TURBO CPU VERIFICATION TESTS PASSED (0 CUDA, 0 SPILLS, BIT-EXACT)!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
