#!/usr/bin/env python3
"""Comprehensive verification suite for k31-hybrid-r6 slot management optimizations:
  1. C++ 8-rank deterministic lockstep under random async ring draining (LRU + EWMA + non-uniform buckets)
  2. Fix for multi-step double-miss collapse bug
  3. Batched GPU promoter (repack_multi_kernel + map_all_kernel + unmap_all_kernel) bit-exactness + launch latency
  4. Prefill-guided D2D warming (cpu_tier_policy_prefill_warm + copy_slots_d2d + table_write_many) bit-exactness + speed
"""
from __future__ import annotations

import ctypes
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "..", "cpu_moe"))


def test_lockstep_and_multistep_cpu() -> None:
    from cpu_tier import HostTier, host_lib

    H = host_lib(8)
    lib = H.lib
    L, E = 16, 896
    R_arr = np.array([192, 240, 288, 336, 384, 432, 480, 312] * 2, dtype=np.int32)
    pinned = 64
    rng = np.random.default_rng(42)

    # Initial residents + evictable mask (first 64 pinned per layer)
    init_res = [rng.permutation(E)[: int(R_arr[l]) - 8].astype(np.int32) for l in range(L)]
    ev_arr = np.ones((L, E), dtype=np.uint8)
    for l in range(L):
        ev_arr[l, init_res[l][:pinned]] = 0

    # Dummy non-zero record pointers for every evictable expert
    dummy_buf = np.zeros(64, dtype=np.uint8)
    base_ptr = int(dummy_buf.ctypes.data)

    # --- Subtest A: Multi-step collapse fix (two consecutive misses in ONE drain call must admit!) ---
    tier0 = HostTier(H, 1, E, pool=[2], dispatcher_cpu=1)
    for e in range(E):
        tier0.set_record(0, e, base_ptr)
    tier0.start()
    pol0 = lib.cpu_tier_policy_create(
        1, E, np.array([32], dtype=np.int32).ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        12, 2, np.ones((1, E), dtype=np.uint8).ctypes.data,
    )
    lib.cpu_tier_policy_set_mode(pol0, 0, ctypes.c_float(0.97), ctypes.c_float(1.8), 2)
    aq = np.zeros((1, H.HID), dtype=np.uint8)
    as_ = np.full((1, H.SCALES), 127, dtype=np.uint8)
    # Post TWO consecutive steps with expert 500 missing BEFORE draining policy_step once!
    ids_step = [500] + list(range(15))
    tier0.request(0, [], aq, as_, all_ids=ids_step)
    tier0.request(0, [], aq, as_, all_ids=ids_step)
    cap = 64
    b_l, b_v, b_e, b_s = [np.empty(cap, dtype=np.int32) for _ in range(4)]
    b_p = np.empty(cap, dtype=np.int64)
    b_st = np.empty(8, dtype=np.int64)
    n = int(lib.cpu_tier_policy_step(
        tier0.handle, pol0, ctypes.byref(tier0._use_cursor), ctypes.byref(tier0._miss_cursor),
        b_l.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        b_v.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        b_e.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        b_s.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        b_p.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        cap, b_st.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
    ))
    assert n == 2 and 500 in b_e[:n].tolist(), f"Multi-step double-miss collapse bug still present: n={n}, exp={b_e[:n]}"
    lib.cpu_tier_policy_destroy(pol0)
    tier0.close()
    print("[PASS] 1a. Multi-step double-miss admission works even when 2 steps land in 1 drain call")

    # --- Subtest B: 8-rank lockstep determinism under random async draining (both LRU & EWMA) ---
    for mode_name, mode_id in (("lru", 0), ("ewma", 1)):
        N_RANKS = 8
        tiers = []
        pols = []
        for r in range(N_RANKS):
            t = HostTier(H, L, E, pool=[10 + r], dispatcher_cpu=2 + r)
            for l in range(L):
                for e in range(E):
                    if ev_arr[l, e]:
                        t.set_record(l, e, base_ptr)
            t.start()
            pol = lib.cpu_tier_policy_create(
                L, E, R_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                12, 3, ev_arr.ctypes.data,
            )
            lib.cpu_tier_policy_set_mode(pol, mode_id, ctypes.c_float(0.97), ctypes.c_float(1.8), 2)
            for l in range(L):
                lib.cpu_tier_policy_fill(pol, l, len(init_res[l]), init_res[l].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)))
            tiers.append(t)
            pols.append(pol)

        # Generate synthetic routing stream with locality + topic shift (80 steps, T=3 tokens x 16 = 48 pairs)
        n_steps = 80
        trace = np.empty((n_steps, L, 48), dtype=np.int32)
        for l in range(L):
            hot = rng.permutation(E)[:260]
            for st in range(n_steps):
                if st == 40:
                    hot = rng.permutation(E)[:260]
                pick = np.concatenate([rng.choice(hot, size=40, replace=True), rng.integers(0, E, size=8)])
                trace[st, l] = pick

        cap = 4096
        b_l, b_v, b_e, b_s = [np.empty(cap, dtype=np.int32) for _ in range(4)]
        b_p = np.empty(cap, dtype=np.int64)
        b_st = np.empty(8, dtype=np.int64)
        tot_promos = [0] * N_RANKS
        # Also simulate GPU slot_table updates (Phase 1 unmap -> Phase 2 map) to verify coalescing exactness!
        gpu_tables = [[np.full(E, -1, dtype=np.int32) for _ in range(L)] for _ in range(N_RANKS)]
        for r in range(N_RANKS):
            for l in range(L):
                for s_i, e_i in enumerate(init_res[l]):
                    gpu_tables[r][l][int(e_i)] = s_i

        def drain_rank(r_idx: int) -> None:
            n_p = int(lib.cpu_tier_policy_step(
                tiers[r_idx].handle, pols[r_idx],
                ctypes.byref(tiers[r_idx]._use_cursor), ctypes.byref(tiers[r_idx]._miss_cursor),
                b_l.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                b_v.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                b_e.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                b_s.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                b_p.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                cap, b_st.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ))
            tot_promos[r_idx] = int(b_st[2])
            if n_p > 0:
                # Verify invariants: no duplicate (layer, slot), no duplicate (layer, expert), no pinned victim
                ls_pairs = set()
                le_pairs = set()
                for i in range(n_p):
                    li, vi, ei, si = int(b_l[i]), int(b_v[i]), int(b_e[i]), int(b_s[i])
                    assert (li, si) not in ls_pairs, f"duplicate (layer, slot) ({li}, {si}) in one batch!"
                    assert (li, ei) not in le_pairs, f"duplicate (layer, expert) ({li}, {ei}) in one batch!"
                    ls_pairs.add((li, si))
                    le_pairs.add((li, ei))
                    if vi >= 0:
                        assert ev_arr[li, vi] == 1, f"pinned expert {vi} evicted in layer {li}!"
                # Verify sorted by layer ascending
                assert np.all(b_l[:n_p - 1] <= b_l[1:n_p]), "promotions not sorted by layer!"
                # Apply Phase 1 (unmap all victims) then Phase 2 (map all experts) to simulated GPU table
                for i in range(n_p):
                    li, vi = int(b_l[i]), int(b_v[i])
                    if vi >= 0:
                        gpu_tables[r_idx][li][vi] = -1
                for i in range(n_p):
                    li, ei, si = int(b_l[i]), int(b_e[i]), int(b_s[i])
                    gpu_tables[r_idx][li][ei] = si

        # Simulate each rank draining at completely different asynchronous layer cutoffs!
        for st in range(n_steps):
            # Also inject a prefill_warm event identically across all 8 ranks at step 40!
            if st == 40:
                for r in range(N_RANKS):
                    drain_rank(r)
                w_v = np.empty(E, dtype=np.int32)
                w_e = np.empty(E, dtype=np.int32)
                w_s = np.empty(E, dtype=np.int32)
                for l in range(L):
                    pc = np.bincount(trace[40, l], minlength=E).astype(np.int32)
                    for r in range(N_RANKS):
                        nw = int(lib.cpu_tier_policy_prefill_warm(
                            pols[r], l, pc.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), 64,
                            w_v.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                            w_e.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                            w_s.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), E,
                        ))
                        for k in range(nw):
                            if w_v[k] >= 0:
                                gpu_tables[r][l][int(w_v[k])] = -1
                        for k in range(nw):
                            gpu_tables[r][l][int(w_e[k])] = int(w_s[k])
            for l in range(L):
                ids_l = trace[st, l].tolist()
                for r in range(N_RANKS):
                    tiers[r].request(l, [], aq, as_, all_ids=ids_l)
                    # Randomly drain on different ranks at different layers (and skip some steps completely!)
                    if r == 0 and l == L - 1:
                        drain_rank(r)
                    elif r > 0 and rng.random() < 0.04:
                        drain_rank(r)
        # Final drain of all ranks
        for r in range(N_RANKS):
            drain_rank(r)

        # Assert 100.00% bit-exact mirror AND simulated GPU slot_table identity across ALL 8 ranks on ALL 16 layers!
        snap0 = [np.empty(E, dtype=np.int32) for _ in range(L)]
        for l in range(L):
            lib.cpu_tier_policy_snapshot(pols[0], l, snap0[l].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)))
            assert np.array_equal(gpu_tables[0][l], snap0[l]), f"mode={mode_name} rank 0 gpu_table != mirror at layer {l}!"
            # Verify pinned experts never moved and slot mapping is bijective
            for p_idx, pe in enumerate(init_res[l][:pinned]):
                assert snap0[l][pe] == p_idx, f"pinned expert {pe} moved from {p_idx} to {snap0[l][pe]}"
            mapped = snap0[l][snap0[l] >= 0]
            assert len(mapped) == len(set(mapped.tolist())), f"duplicate slots in layer {l}!"

        for r in range(1, N_RANKS):
            assert tot_promos[r] == tot_promos[0], f"mode={mode_name} rank {r} promos {tot_promos[r]} != rank 0 {tot_promos[0]}"
            for l in range(L):
                sr = np.empty(E, dtype=np.int32)
                lib.cpu_tier_policy_snapshot(pols[r], l, sr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)))
                assert np.array_equal(sr, snap0[l]), f"mode={mode_name} rank {r} layer {l} diverged from rank 0!"
                assert np.array_equal(gpu_tables[r][l], snap0[l]), f"mode={mode_name} rank {r} gpu_table != mirror at layer {l}!"

        for r in range(N_RANKS):
            lib.cpu_tier_policy_destroy(pols[r])
            tiers[r].close()
        print(f"[PASS] 1b. 8-rank lockstep ({mode_name}): {tot_promos[0]} promos/rank, 0 divergences across 8 async ranks x {L} bucketed layers")


def test_gpu_kernels() -> None:
    import torch
    from cpu_tier import host_lib
    from cpu_tier_gpu import cuda_ext
    import k31_mxfp4 as K

    if not torch.cuda.is_available():
        print("[SKIP] GPU tests (no CUDA device visible)")
        return

    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    H = host_lib(8)
    ext = cuda_ext(8)
    REC = H.RECORD_BYTES
    IR = 384
    HID = 3584

    # Synthetic permutation layout matching TP8 dimensions
    rng = np.random.default_rng(7)
    idx_w13 = torch.from_numpy(rng.permutation(2 * IR * HID).astype(np.int32)).to(dev)
    idx_w13s = torch.from_numpy(rng.permutation(2 * IR * (HID // 32)).astype(np.int32)).to(dev)
    idx_w2 = torch.from_numpy(rng.permutation(HID * IR).astype(np.int32)).to(dev)
    idx_w2s = torch.from_numpy(rng.permutation(HID * (IR // 32)).astype(np.int32)).to(dev)

    # Create 92 layers with non-uniform bucketed slot counts (small for fast test: 16..48)
    L = 92
    E = 896
    R_list = [16 + 8 * (l % 4) for l in range(L)]
    w13_b = 2 * IR * (HID // 2)
    w13s_b = 2 * IR * (HID // 32)
    w2_b = HID * (IR // 2)
    w2s_b = HID * (IR // 32)

    pools_w13 = [torch.zeros((R_list[l], w13_b), dtype=torch.uint8, device=dev) for l in range(L)]
    pools_w13s = [torch.zeros((R_list[l], w13s_b), dtype=torch.uint8, device=dev) for l in range(L)]
    pools_w2 = [torch.zeros((R_list[l], w2_b), dtype=torch.uint8, device=dev) for l in range(L)]
    pools_w2s = [torch.zeros((R_list[l], w2s_b), dtype=torch.uint8, device=dev) for l in range(L)]
    slot_tables = [torch.full((E,), -1, dtype=torch.int32, device=dev) for _ in range(L)]

    # Allocate 16 pinned host records
    n_recs = 16
    host_base = int(ext.alloc_pinned(n_recs * REC))
    host_view = ext.host_view(host_base, n_recs * REC).view(n_recs, REC)
    for i in range(n_recs):
        rec_np = K.random_record(rng, 8)
        host_view[i].copy_(torch.from_numpy(rec_np))

    # Build reference repacked slots for those 16 records using original repack_record
    ref_w13 = torch.zeros((n_recs, w13_b), dtype=torch.uint8, device=dev)
    ref_w13s = torch.zeros((n_recs, w13s_b), dtype=torch.uint8, device=dev)
    ref_w2 = torch.zeros((n_recs, w2_b), dtype=torch.uint8, device=dev)
    ref_w2s = torch.zeros((n_recs, w2s_b), dtype=torch.uint8, device=dev)
    one_stg = torch.empty(REC, dtype=torch.uint8, device=dev)
    for i in range(n_recs):
        one_stg.copy_(host_view[i].to(dev))
        ext.repack_record(one_stg, idx_w13, idx_w13s, idx_w2, idx_w2s, ref_w13, ref_w13s, ref_w2, ref_w2s, i)
    torch.cuda.synchronize()

    # --- Test 2a: fast_promoter_after_launch (190 multi-layer promotions: cudaMemcpyAsync vs GPU H2D kernel!) ---
    shared_stage = torch.empty((32, REC), dtype=torch.uint8, device=dev)
    uva_ok = int(ext.try_device_ptr(host_base)) == host_base
    assert uva_ok, f"try_device_ptr({host_base:#x}) returned {int(ext.try_device_ptr(host_base)):#x}"
    copy_stream = torch.cuda.Stream(device=dev)

    # Pre-populate victims in slot_tables so Phase 1 unmap is exercised too
    n_promos = 190
    layers_np = np.empty(n_promos, dtype=np.int32)
    victims_np = np.empty(n_promos, dtype=np.int32)
    experts_np = np.empty(n_promos, dtype=np.int32)
    slots_np = np.empty(n_promos, dtype=np.int32)
    ptrs_np = np.empty(n_promos, dtype=np.int64)
    rec_idx = np.empty(n_promos, dtype=np.int32)
    idx_k = 0
    for l in range(L):
        cnt = 3 if l < 6 else 2  # 6*3 + 86*2 = 190
        for c in range(cnt):
            s = c * 3 + 1
            vic = 100 + c
            exp = 300 + c
            ri = idx_k % n_recs
            layers_np[idx_k] = l
            victims_np[idx_k] = vic
            experts_np[idx_k] = exp
            slots_np[idx_k] = s
            ptrs_np[idx_k] = host_base + ri * REC
            rec_idx[idx_k] = ri
            idx_k += 1
    assert idx_k == n_promos

    for mode_label, use_gpu_copy in (("cudaMemcpyAsync", False), ("stage_h2d_multi_kernel", True)):
        for l in range(L):
            pools_w13[l].zero_(); pools_w13s[l].zero_(); pools_w2[l].zero_(); pools_w2s[l].zero_()
            slot_tables[l].fill_(-1)
        for i in range(n_promos):
            slot_tables[int(layers_np[i])][int(victims_np[i])] = int(slots_np[i])
        torch.cuda.synchronize()
        gpu_h = int(ext.fast_promoter_create(
            idx_w13, idx_w13s, idx_w2, idx_w2s, shared_stage,
            pools_w13, pools_w13s, pools_w2, pools_w2s, slot_tables, False, use_gpu_copy, 24,
        ))
        ext.fast_promoter_after_launch(
            gpu_h, int(copy_stream.cuda_stream), n_promos,
            layers_np.ctypes.data, victims_np.ctypes.data, experts_np.ctypes.data, slots_np.ctypes.data, ptrs_np.ctypes.data,
        )
        copy_stream.synchronize()

        # Verify EVERY ONE of the 190 promoted slots bit-for-bit against ref!
        for i in range(n_promos):
            l, vic, exp, s, ri = int(layers_np[i]), int(victims_np[i]), int(experts_np[i]), int(slots_np[i]), int(rec_idx[i])
            assert int(slot_tables[l][vic].item()) == -1, f"{mode_label}: victim {vic} not unmapped in layer {l}"
            assert int(slot_tables[l][exp].item()) == s, f"{mode_label}: expert {exp} not mapped to {s} in layer {l}"
            assert torch.equal(pools_w13[l][s], ref_w13[ri]), f"{mode_label}: w13 mismatch at promo {i}"
            assert torch.equal(pools_w13s[l][s], ref_w13s[ri]), f"{mode_label}: w13s mismatch at promo {i}"
            assert torch.equal(pools_w2[l][s], ref_w2[ri]), f"{mode_label}: w2 mismatch at promo {i}"
            assert torch.equal(pools_w2s[l][s], ref_w2s[ri]), f"{mode_label}: w2s mismatch at promo {i}"

        # Benchmark host launch latency & end-to-end GPU copy+repack time over 20 runs
        t_hosts, t_gpus = [], []
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for _ in range(20):
            ev0.record(copy_stream)
            t0 = time.perf_counter()
            ext.fast_promoter_after_launch(
                gpu_h, int(copy_stream.cuda_stream), n_promos,
                layers_np.ctypes.data, victims_np.ctypes.data, experts_np.ctypes.data, slots_np.ctypes.data, ptrs_np.ctypes.data,
            )
            t_hosts.append((time.perf_counter() - t0) * 1e3)
            ev1.record(copy_stream)
            copy_stream.synchronize()
            t_gpus.append(ev0.elapsed_time(ev1))
        eff_gbs = (n_promos * REC) / (np.median(t_gpus) * 1e6)
        print(f"[PASS] 2a. fast_promoter ({mode_label}, {n_promos} promos): bit-exact, "
              f"host_launch={np.median(t_hosts):.3f} ms, gpu_copy+repack={np.median(t_gpus):.2f} ms ({eff_gbs:.1f} GB/s)")
        ext.fast_promoter_destroy(gpu_h)

    # --- Test 2b: copy_slots_d2d + table_write_many (128 slots!) ---
    src_n = 64
    dst_n = 160
    s_w13 = torch.randint(0, 256, (src_n, w13_b), dtype=torch.uint8, device=dev)
    s_w13s = torch.randint(0, 256, (src_n, w13s_b), dtype=torch.uint8, device=dev)
    s_w2 = torch.randint(0, 256, (src_n, w2_b), dtype=torch.uint8, device=dev)
    s_w2s = torch.randint(0, 256, (src_n, w2s_b), dtype=torch.uint8, device=dev)
    d_w13 = torch.zeros((dst_n, w13_b), dtype=torch.uint8, device=dev)
    d_w13s = torch.zeros((dst_n, w13s_b), dtype=torch.uint8, device=dev)
    d_w2 = torch.zeros((dst_n, w2_b), dtype=torch.uint8, device=dev)
    d_w2s = torch.zeros((dst_n, w2s_b), dtype=torch.uint8, device=dev)

    src_slots = list(range(src_n))
    dst_slots = [2 * i + 5 for i in range(src_n)]
    ext.copy_slots_d2d(s_w13, s_w13s, s_w2, s_w2s, d_w13, d_w13s, d_w2, d_w2s, src_slots, dst_slots)
    torch.cuda.synchronize()
    for si, di in zip(src_slots, dst_slots):
        assert torch.equal(d_w13[di], s_w13[si]) and torch.equal(d_w13s[di], s_w13s[si])
        assert torch.equal(d_w2[di], s_w2[si]) and torch.equal(d_w2s[di], s_w2s[si])

    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(10):
        ext.copy_slots_d2d(s_w13, s_w13s, s_w2, s_w2s, d_w13, d_w13s, d_w2, d_w2s, src_slots, dst_slots)
    ev1.record()
    torch.cuda.synchronize()
    d2d_ms = ev0.elapsed_time(ev1) / 10.0
    bw_gbs = (src_n * REC * 2) / (d2d_ms * 1e6)  # read + write GB/s

    # Test table_write_many with 150 entries (> 64 chunk boundary!)
    tbl = torch.full((E,), -1, dtype=torch.int32, device=dev)
    exps = list(range(10, 160))
    vals = list(range(150))
    ext.table_write_many(tbl, exps, vals)
    torch.cuda.synchronize()
    got = tbl.cpu().numpy()
    assert all(got[e] == v for e, v in zip(exps, vals)) and got[9] == -1 and got[160] == -1
    print(f"[PASS] 2b. copy_slots_d2d (64 slots): 100% bit-exact, {d2d_ms:.3f} ms ({bw_gbs:.0f} GB/s effective), table_write_many(150) OK")

    ext.free_mapped(host_base)


if __name__ == "__main__":
    test_lockstep_and_multistep_cpu()
    test_gpu_kernels()
    print("ALL R6 SLOT OPTIMIZATION TESTS PASSED")
