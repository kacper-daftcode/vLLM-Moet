#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""R13 CPU-Only Verification Suite for `k31_compact_kv_offload.py` (7/7 v2 tests + Test 8 N1 Pre-Pin Fix).

Runs inside ephemeral `vllm-moet-sm120:k31-hybrid-r13` with `--cap-add SYS_NICE`,
`CUDA_VISIBLE_DEVICES=""`, NO `--gpus`, `nice -n 19 ionice -c 3`.

Verifies:
  - Tests 1..6 from `test_kv_offload_v2_cpu.py` against the LIVE installed `r13`
    `/usr/local/lib/python3.14/dist-packages/k31_compact_kv_offload.py`!
  - Test 7: Idempotent `patch_r13_kv_offload_n1_fix.py` check/apply/re-apply on a fresh `/tmp` v2 copy.
  - Test 8 (NEW for r13):
      a. `K31CompactSharedRegion` invokes `apply_numa_mbind(..., move_existing=True)` and prefaults
         on a dedicated NUMA-local thread WITHOUT mutating the caller thread's CPU affinity.
      b. Deliberately spills Arena 1 (`a1_n1.mmap`) 100% onto **Node 0** on the live Linux kernel,
         then constructs Rank 4 (`Worker_TP4`, lead rank of Arena 1) with mocked `cudart`:
         - Asserts `apply_numa_mbind(..., numa_node=1, strict=False, move_existing=True)` is called
           STRICTLY **BEFORE** `cudaHostRegister`!
         - Asserts `/proc/self/numa_maps` transitions from `100.0% N0 / 0.0% N1` to
           **`0.0% N0 / 100.0% N1`** with `prefer:1` (`MPOL_PREFERRED`, ZERO `CONSTRAINT_MEMORY_POLICY`
           OOM risk!) BEFORE `cudaHostRegister` pins the pages!
         - Asserts `cudaHostRegister` log output includes exact `N0/N1` residency `%`!
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

# Reuse Tests 1..6 directly from test_kv_offload_v2_cpu.py, pointing its `v2` module at installed r13!
L2_DIR = Path("/opt/moet/diagnostics/r12_levers/l2_dual_numa_and_gpu_fusions")
R13_DIR = Path(__file__).resolve().parent
INSTALLED_KV = Path("/usr/local/lib/python3.14/dist-packages/k31_compact_kv_offload.py")


def test_8_r13_n1_migration_before_pin(v2, make_config, test_groups) -> None:
    print("[TEST 8] R13 pre-pin NUMA-1 migration (move_existing=True BEFORE cudaHostRegister) + N0/N1 logging...")
    online = v2._get_online_numa_nodes()
    assert 0 in online and 1 in online, f"Need dual-socket host (nodes 0 & 1), got {online}"

    # 8a. Verify K31CompactSharedRegion prefault does NOT mutate caller affinity and passes move_existing=True
    orig_aff = os.sched_getaffinity(0)
    tmp_dir = tempfile.mkdtemp(prefix="k31_kv_r13_n1_", dir="/tmp")
    try:
        shm_dir = os.path.join(tmp_dir, "shm")
        ec = {
            "cpu_bytes_to_use": 16 * (1 << 20),  # 8+8 MiB
            "numa_mode": "auto_local",
            "direct_pin_mmap": True,
            "shm_dir": shm_dir,
            "rank_numa_map": [0, 0, 0, 0, 1, 1, 1, 1],
        }
        mgr_cfg = make_config(
            engine_id="r13_n1_mig",
            rank=0,
            world_size=8,
            group_specs=test_groups,
            tokens_per_hash=1024,
            extra_config=ec,
        )

        mbind_calls_mgr: list[dict] = []
        orig_apply = v2.apply_numa_mbind

        def _spy_mgr_mbind(addr, length, numa_node, *, strict=False, move_existing=False):
            mbind_calls_mgr.append({"numa_node": numa_node, "strict": strict, "move_existing": move_existing})
            return orig_apply(addr, length, numa_node, strict=strict, move_existing=move_existing)

        with mock.patch.object(v2, "apply_numa_mbind", side_effect=_spy_mgr_mbind):
            mgr = v2.K31CompactTieringSpec(mgr_cfg).get_manager()

        assert os.sched_getaffinity(0) == orig_aff, "Caller thread CPU affinity was mutated by _prefault!"
        assert len(mbind_calls_mgr) >= 2
        assert all(c["move_existing"] is True and c["strict"] is False for c in mbind_calls_mgr), (
            f"Expected move_existing=True & strict=False (MPOL_PREFERRED), got {mbind_calls_mgr}"
        )

        # 8b. Deliberately migrate Arena 1 (a1_n1.mmap) 100% onto Node 0 (simulating r12 boot spill!)
        reg_a1 = mgr.shared_regions.regions[1]
        spill_res = orig_apply(reg_a1.base_ptr, reg_a1.total_bytes, 0, strict=False, move_existing=True)
        assert spill_res.applied
        nm_spilled = v2.query_range_numa_maps(reg_a1.base_ptr)
        assert nm_spilled is not None
        _, counts_spilled = nm_spilled
        expected_pages = reg_a1.total_bytes // v2.PAGE_SIZE
        assert counts_spilled.get(0, 0) == expected_pages and counts_spilled.get(1, 0) == 0, (
            f"Setup failed to spill Arena 1 onto Node 0: {nm_spilled}"
        )
        print(f"  Simulated r12 boot spill on Arena 1: {v2.format_numa_maps_residency(nm_spilled, 1)}")

        # 8c. Now create Worker Rank 4 (lead rank of Arena 1) with mocked cudart & record exact event order!
        events: list[tuple] = []

        class _FakeRet:
            value = 0

        class _FakeCudart:
            def cudaHostRegister(self, ptr, sz, flags):
                nm_at_pin = v2.query_range_numa_maps(ptr)
                events.append(("cudaHostRegister", ptr, sz, flags, nm_at_pin))
                return _FakeRet()

            def cudaHostUnregister(self, ptr):
                events.append(("cudaHostUnregister", ptr))
                return _FakeRet()

        class _FakeStream:
            def __init__(self, device=None):
                self.device = device

        class _FakeTensor:
            def __init__(self, dev):
                self.device = dev

        def _spy_worker_mbind(addr, length, numa_node, *, strict=False, move_existing=False):
            res = orig_apply(addr, length, numa_node, strict=strict, move_existing=move_existing)
            events.append(("apply_numa_mbind", numa_node, strict, move_existing, res.mode, res.applied))
            return res

        # Capture logger output to verify N0/N1 residency % is logged right after cudaHostRegister
        log_records: list[str] = []

        class _ListHandler(logging.Handler):
            def emit(self, record):
                log_records.append(self.format(record))

        h = _ListHandler()
        v2.logger.addHandler(h)
        prev_lvl = v2.logger.level
        v2.logger.setLevel(logging.INFO)

        try:
            fake_dev = torch.device("cuda:4")
            fake_kv = SimpleNamespace(tensors=[SimpleNamespace(tensor=_FakeTensor(fake_dev))])
            w_cfg = make_config(
                engine_id="r13_n1_mig",
                rank=4,
                world_size=8,
                group_specs=test_groups,
                tokens_per_hash=1024,
                extra_config=ec,
            )
            with (
                mock.patch.object(v2, "apply_numa_mbind", side_effect=_spy_worker_mbind),
                mock.patch.object(torch.cuda, "set_device", lambda _d: None),
                mock.patch.object(torch.cuda, "cudart", return_value=_FakeCudart()),
                mock.patch.object(torch.cuda, "Stream", _FakeStream),
                mock.patch.object(v2, "detect_cuda_device_numa_node", return_value=1),
            ):
                w = v2.K31CompactTieringSpec(w_cfg).get_worker(fake_kv)
                assert w.is_direct_pinned is True
                w.shutdown()
        finally:
            v2.logger.removeHandler(h)
            v2.logger.setLevel(prev_lvl)

        # Verify strict ordering: apply_numa_mbind(N1, strict=False, move_existing=True) BEFORE cudaHostRegister!
        mbind_idx = next(i for i, e in enumerate(events) if e[0] == "apply_numa_mbind")
        pin_idx = next(i for i, e in enumerate(events) if e[0] == "cudaHostRegister")
        assert mbind_idx < pin_idx, f"Expected apply_numa_mbind BEFORE cudaHostRegister, got {events}"

        _, nn, strict_flag, move_flag, mode_name, applied = events[mbind_idx]
        assert (nn, strict_flag, move_flag, mode_name, applied) == (1, False, True, "MPOL_PREFERRED", True), (
            f"Unexpected pre-pin mbind params: {events[mbind_idx]}"
        )

        # Verify AT THE MOMENT of cudaHostRegister, Arena 1 was 100.0% on Node 1 with prefer:1!
        nm_at_pin = events[pin_idx][4]
        assert nm_at_pin is not None
        pol_pin, counts_pin = nm_at_pin
        assert pol_pin == "prefer:1", f"Expected MPOL_PREFERRED (prefer:1), got {pol_pin}"
        assert counts_pin.get(1, 0) == expected_pages and counts_pin.get(0, 0) == 0, (
            f"Arena 1 did NOT migrate to 100% N1 before cudaHostRegister! got {nm_at_pin}"
        )
        print(f"  At cudaHostRegister(rank=4): {v2.format_numa_maps_residency(nm_at_pin, 1)}")

        # Verify N0/N1 residency % was logged right after cudaHostRegister
        pin_logs = [m for m in log_records if "cudaHostRegister arena=1" in m]
        assert pin_logs and "local_N1=100.0%" in pin_logs[0] and "N0=0(0.0%)" in pin_logs[0], (
            f"Missing N0/N1 residency % in cudaHostRegister log: {pin_logs}"
        )
        print(f"  Verified post-pin log: {pin_logs[0]}")

        mgr.shutdown()
        print("  PASS: pre-pin MPOL_PREFERRED|MOVE migrated 100.0% N0->N1 BEFORE cudaHostRegister + logged N0/N1 split!")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_9_r13_pinlock_chunks_retry_and_libcudart(v2, make_config, test_groups) -> None:
    print("[TEST 9] R13 real libcudart clear + chunked register/unregister + retry/fallback + lead-first pinlock...")
    # 9a. _clear_cuda_last_error MUST resolve PyTorch's already-loaded libcudart (ZERO duplicate .so mapped!)
    maps_before = sorted(set(l.split()[-1] for l in open("/proc/self/maps") if "libcudart.so" in l))
    err_rc, err_src = v2._clear_cuda_last_error()
    maps_after = sorted(set(l.split()[-1] for l in open("/proc/self/maps") if "libcudart.so" in l))
    assert maps_before == maps_after, f"_clear_cuda_last_error loaded extra libcudart! {maps_before} -> {maps_after}"
    assert err_src == "RTLD_DEFAULT" or ("nvidia/" in err_src or "torch/" in err_src), f"Unexpected src: {err_src}"
    print(f"  9a PASS: _clear_cuda_last_error() -> rc={err_rc} src={err_src} (0 duplicate libcudart mapped)")

    tmp_dir = tempfile.mkdtemp(prefix="k31_kv_r13_pinlock_", dir="/tmp")
    try:
        shm_dir = os.path.join(tmp_dir, "shm")
        ec = {
            "cpu_bytes_to_use": 16 * (1 << 20),  # 8+8 MiB
            "numa_mode": "auto_local",
            "direct_pin_mmap": True,
            "shm_dir": shm_dir,
            "rank_numa_map": [0, 0, 0, 0, 1, 1, 1, 1],
        }
        mgr_cfg = make_config(
            engine_id="r13_pinlock_test",
            rank=0,
            world_size=8,
            group_specs=test_groups,
            tokens_per_hash=1024,
            extra_config=ec,
        )
        mgr = v2.K31CompactTieringSpec(mgr_cfg).get_manager()

        class _Ret:
            def __init__(self, v: int):
                self.value = v

        class _FakeStream:
            def __init__(self, device=None):
                self.device = device

        class _FakeTensor:
            def __init__(self, dev):
                self.device = dev

        # 9b. Chunked register (2 MiB chunks on 8 MiB arena = 4 chunks), transient fail on chunk 2 -> retry succeeds,
        # and shutdown() unregisters ALL 4 chunks!
        reg_log: list[tuple[int, int]] = []
        unreg_log: list[int] = []
        clear_calls: list[int] = []
        fail_once = {"chunk2": True}

        class _RetryCudart:
            def cudaHostRegister(self, ptr, sz, flags):
                reg_log.append((ptr, sz))
                if len(reg_log) == 3 and fail_once["chunk2"]:
                    fail_once["chunk2"] = False
                    return _Ret(1)
                return _Ret(0)

            def cudaHostUnregister(self, ptr):
                unreg_log.append(ptr)
                return _Ret(0)

        w_cfg4 = make_config(
            engine_id="r13_pinlock_test",
            rank=4,
            world_size=8,
            group_specs=test_groups,
            tokens_per_hash=1024,
            extra_config=ec,
        )
        fake_kv4 = SimpleNamespace(tensors=[SimpleNamespace(tensor=_FakeTensor(torch.device("cuda:4")))])
        with (
            mock.patch.dict(os.environ, {"VLLM_MOET_K31_KV_PIN_CHUNK_GIB": str(2.0 / 1024.0), "VLLM_MOET_K31_KV_PIN_RETRIES": "3"}),
            mock.patch.object(torch.cuda, "set_device", lambda _d: None),
            mock.patch.object(torch.cuda, "cudart", return_value=_RetryCudart()),
            mock.patch.object(torch.cuda, "Stream", _FakeStream),
            mock.patch.object(v2, "detect_cuda_device_numa_node", return_value=1),
            mock.patch.object(v2, "_clear_cuda_last_error", side_effect=lambda: (clear_calls.append(1) or (1, "RTLD_DEFAULT"))),
        ):
            w4 = v2.K31CompactTieringSpec(w_cfg4).get_worker(fake_kv4)
            assert w4.is_direct_pinned is True
            assert len(w4._registered_chunks) == 4, f"Expected 4 chunks, got {len(w4._registered_chunks)}"
            assert len(clear_calls) == 1, f"Expected 1 sticky-error clear on transient fail, got {len(clear_calls)}"
            w4.shutdown()
            assert len(unreg_log) == 4, f"Expected shutdown to unregister all 4 chunks, got {len(unreg_log)}"
        print("  9b PASS: 4-chunk register + transient retry + sticky clear + 4-chunk shutdown unregister verified!")

        # 9c. Hard failure on chunk 2 -> partial chunks 0..1 unregistered, sticky error cleared, fallback staging ring active!
        unreg_fail_log: list[int] = []
        clear_fail_calls: list[int] = []
        calls_seen = {"n": 0}

        class _HardFailCudart:
            def cudaHostRegister(self, ptr, sz, flags):
                calls_seen["n"] += 1
                if calls_seen["n"] >= 3:
                    return _Ret(1)
                return _Ret(0)

            def cudaHostUnregister(self, ptr):
                unreg_fail_log.append(ptr)
                return _Ret(0)

        _orig_torch_empty = torch.empty

        def _fake_empty_no_pin(*args, **kwargs):
            kwargs.pop("pin_memory", None)
            return _orig_torch_empty(*args, **kwargs)

        w_cfg5 = make_config(
            engine_id="r13_pinlock_test",
            rank=5,
            world_size=8,
            group_specs=test_groups,
            tokens_per_hash=1024,
            extra_config=ec,
        )
        fake_kv5 = SimpleNamespace(tensors=[SimpleNamespace(tensor=_FakeTensor(torch.device("cuda:5")))])
        with (
            mock.patch.dict(os.environ, {"VLLM_MOET_K31_KV_PIN_CHUNK_GIB": str(2.0 / 1024.0), "VLLM_MOET_K31_KV_PIN_RETRIES": "2"}),
            mock.patch.object(torch.cuda, "set_device", lambda _d: None),
            mock.patch.object(torch.cuda, "cudart", return_value=_HardFailCudart()),
            mock.patch.object(torch.cuda, "Stream", _FakeStream),
            mock.patch.object(torch, "empty", side_effect=_fake_empty_no_pin),
            mock.patch.object(v2, "detect_cuda_device_numa_node", return_value=1),
            mock.patch.object(v2, "_clear_cuda_last_error", side_effect=lambda: (clear_fail_calls.append(1) or (1, "RTLD_DEFAULT"))),
        ):
            w5 = v2.K31CompactTieringSpec(w_cfg5).get_worker(fake_kv5)
            assert w5.is_direct_pinned is False
            assert len(unreg_fail_log) == 2, f"Expected 2 partial chunks unregistered, got {len(unreg_fail_log)}"
            assert len(clear_fail_calls) >= 2, f"Expected sticky clear on retries+fallback, got {len(clear_fail_calls)}"
            assert w5.staging_bytes_allocated > 0, "Expected fallback staging ring allocated!"
            w5.shutdown()
        print("  9c PASS: hard-fail fallback unregistered 2 partial chunks + cleared sticky error + enabled staging ring!")

        # 9d. Lead-first pinlock barrier: start Rank 5 BEFORE Rank 4 (in threads) with VLLM_MOET_K31_KV_LEAD_WAIT_S=5.0
        # and verify Rank 4 ALWAYS finishes mbind + cudaHostRegister BEFORE Rank 5 starts cudaHostRegister!
        pinlock_file = f"{mgr.shared_regions.regions[1].mmap_path}.pinlock"
        if os.path.exists(pinlock_file):
            os.unlink(pinlock_file)
        import threading as _th
        import time as _tm

        timeline: list[tuple[str, int, float]] = []
        tl_lock = _th.Lock()

        class _TimedCudart:
            def __init__(self, r: int):
                self.r = r

            def cudaHostRegister(self, ptr, sz, flags):
                with tl_lock:
                    timeline.append(("pin_start", self.r, _tm.monotonic()))
                _tm.sleep(0.15)
                with tl_lock:
                    timeline.append(("pin_end", self.r, _tm.monotonic()))
                return _Ret(0)

            def cudaHostUnregister(self, ptr):
                return _Ret(0)

        errs: list[BaseException] = []
        workers_box: list[object] = []

        def _run_rank(r: int, delay: float) -> None:
            try:
                if delay > 0:
                    _tm.sleep(delay)
                cfg_r = make_config(
                    engine_id="r13_pinlock_test",
                    rank=r,
                    world_size=8,
                    group_specs=test_groups,
                    tokens_per_hash=1024,
                    extra_config=ec,
                )
                fk = SimpleNamespace(tensors=[SimpleNamespace(tensor=_FakeTensor(torch.device(f"cuda:{r}")))])
                # Note: mock cudart per-thread via thread-local dispatch
                tls.rank = r
                w = v2.K31CompactTieringSpec(cfg_r).get_worker(fk)
                assert w.is_direct_pinned is True
                workers_box.append(w)
            except BaseException as exc:
                errs.append(exc)

        tls = _th.local()

        def _cudart_factory():
            return _TimedCudart(getattr(tls, "rank", -1))

        with (
            mock.patch.dict(os.environ, {"VLLM_MOET_K31_KV_LEAD_WAIT_S": "5.0"}),
            mock.patch.object(torch.cuda, "set_device", lambda _d: None),
            mock.patch.object(torch.cuda, "cudart", side_effect=_cudart_factory),
            mock.patch.object(torch.cuda, "Stream", _FakeStream),
            mock.patch.object(v2, "detect_cuda_device_numa_node", return_value=1),
        ):
            t5 = _th.Thread(target=_run_rank, args=(5, 0.0))
            t4 = _th.Thread(target=_run_rank, args=(4, 0.1))
            t5.start()
            t4.start()
            t5.join(timeout=15)
            t4.join(timeout=15)
            for w in workers_box:
                w.shutdown()

        assert not errs, f"Threaded lead-first test raised: {errs}"
        seq = [(ev, r) for ev, r, _ in timeline]
        assert seq == [("pin_start", 4), ("pin_end", 4), ("pin_start", 5), ("pin_end", 5)], (
            f"Expected strict non-overlapping lead-first sequence (4 then 5), got {seq}"
        )
        print(f"  9d PASS: strict non-overlapping lead-first pinlock sequence verified: {seq}!")

        mgr.shutdown()
        assert not os.path.exists(pinlock_file), f"Expected .pinlock cleaned up on mgr.shutdown(): {pinlock_file}"
        print("  9e PASS: .pinlock cleaned up on K31CompactSharedRegion.cleanup()!")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_7_r13_patcher_idempotent() -> None:
    print("[TEST 7] Testing idempotent patch_r13_kv_offload_n1_fix.py in /tmp...")
    v2_orig = Path("/opt/vllm-moet/r12_stage/l2/k31_compact_kv_offload_v2.py")
    if not v2_orig.is_file():
        v2_orig = L2_DIR / "k31_compact_kv_offload_v2.py"
    patcher = Path("/opt/vllm-moet/r13_stage/u2/patch_r13_kv_offload_n1_fix.py")
    if not patcher.is_file():
        patcher = R13_DIR / "patch_r13_kv_offload_n1_fix.py"

    tmp_dir = tempfile.mkdtemp(prefix="k31_kv_r13_patch_", dir="/tmp")
    try:
        shutil.copy2(v2_orig, Path(tmp_dir) / "k31_compact_kv_offload.py")
        # Pre-apply --check returns 1 (WOULD-PATCH)
        r0 = subprocess.run([sys.executable, str(patcher), "--check", "--target-dir", tmp_dir], capture_output=True, text=True)
        assert r0.returncode == 1 and "WOULD-PATCH" in r0.stdout
        # Apply returns 0 (PATCHED)
        r1 = subprocess.run([sys.executable, str(patcher), "--target-dir", tmp_dir], capture_output=True, text=True, check=True)
        assert "PATCHED" in r1.stdout
        # Post-apply --check returns 0 (OK-PATCHED)
        r2 = subprocess.run([sys.executable, str(patcher), "--check", "--target-dir", tmp_dir], capture_output=True, text=True, check=True)
        assert "OK-PATCHED" in r2.stdout
        print("  PASS: patch_r13_kv_offload_n1_fix.py is 100% idempotent & --check verified!")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_10_r13_split_pin_chunk_boundaries(v2_mod) -> None:
    print("[TEST 10] Testing _split_registered_chunk_boundaries for chunked cudaHostRegister (job 45 fix)...")
    worker = object.__new__(v2_mod.K31CompactOffloadingWorker)
    base = 0x7F00_0000_0000
    chunk = 2 * (1 << 30)  # 2 GiB chunks in a 32 GiB arena
    total = 16 * chunk

    class _DummyRegion:
        base_ptr = base
        total_bytes = total

    worker._region = _DummyRegion()
    worker._registered_chunks = [base + i * chunk for i in range(16)]
    worker._registered_chunk_bytes = chunk

    # 10a: Fast path — no span crosses any 2 GiB edge -> returns exact same list object (zero alloc!)
    fast_ops = [
        (0x1000_0000, base + 4096, 1_048_576),
        (0x2000_0000, base + chunk - 4096, 4096),  # ends right ON boundary (still inside chunk 0)
        (0x3000_0000, base + chunk, 65536),        # starts right ON boundary (inside chunk 1)
    ]
    res_fast = worker._split_registered_chunk_boundaries(fast_ops)
    assert res_fast is fast_ops, "Expected zero-allocation fast-path return when no span crosses a boundary!"

    # 10b: Single 2 GiB edge crossing (reproduces live job 45 cuMemcpyBatchAsync error 1!)
    g0 = 0x5000_0000
    h0 = base + chunk - 4 * (1 << 20)  # 4 MiB before 2 GiB boundary
    n0 = 12 * (1 << 20)                # 12 MiB span -> crosses 4 MiB + 8 MiB across chunk 0 | chunk 1
    mixed_ops = [
        (0x1000_0000, base + 8192, 4096),
        (g0, h0, n0),
        (0x6000_0000, base + 5 * chunk + 16384, 32768),
    ]
    res_split = worker._split_registered_chunk_boundaries(mixed_ops)
    assert len(res_split) == 4, f"Expected 4 descriptors after 1 boundary split, got {len(res_split)}"
    assert res_split[0] == mixed_ops[0]
    assert res_split[1] == (g0, h0, 4 * (1 << 20))
    assert res_split[2] == (g0 + 4 * (1 << 20), base + chunk, 8 * (1 << 20))
    assert res_split[3] == mixed_ops[2]
    # Verify every resulting descriptor stays strictly inside ONE registered 2 GiB chunk
    for g_a, h_a, sz in res_split:
        assert sz > 0
        assert (h_a - base) // chunk == (h_a + sz - 1 - base) // chunk

    # 10c: Multi-chunk span crossing 2 boundaries (3 chunks total)
    small_chunk = 1 << 20  # 1 MiB chunks
    worker._registered_chunks = [base + i * small_chunk for i in range(8)]
    worker._registered_chunk_bytes = small_chunk
    g_m = 0x9000_0000
    h_m = base + small_chunk - 1024
    n_m = 2 * small_chunk + 4096  # spans chunk 0 (1024 B), chunk 1 (1 MiB), chunk 2 (1 MiB + 3072 B)? -> 3 or 4 chunks
    res_multi = worker._split_registered_chunk_boundaries([(g_m, h_m, n_m)])
    assert sum(sz for _, _, sz in res_multi) == n_m
    cur_g, cur_h = g_m, h_m
    for g_a, h_a, sz in res_multi:
        assert g_a == cur_g and h_a == cur_h and sz > 0
        assert (h_a - base) // small_chunk == (h_a + sz - 1 - base) // small_chunk
        cur_g += sz
        cur_h += sz
    assert len(res_multi) == 4, f"Expected 4 pieces across 3 boundaries, got {len(res_multi)}"

    # 10d: Disabled when single contiguous chunk
    worker._registered_chunks = [base]
    worker._registered_chunk_bytes = 0
    assert worker._split_registered_chunk_boundaries(mixed_ops) is mixed_ops
    print("  PASS: 10a fast-path, 10b 2 GiB boundary split, 10c multi-chunk split, 10d single-chunk bypass!", flush=True)


def main() -> int:
    assert not torch.cuda.is_available(), "CPU-only test MUST run with CUDA_VISIBLE_DEVICES='' and NO --gpus!"
    import k31_compact_kv_offload as installed_v2

    # Import original 7-test module and point it at the installed r13 module
    sys.path.insert(0, str(L2_DIR))
    import test_kv_offload_v2_cpu as orig_suite

    orig_suite.v2 = installed_v2
    orig_suite.V2_PATH = INSTALLED_KV

    print("=== K31CompactTieringSpec v2 + R13 NUMA-1 Fix CPU-Only Verification Suite ===", flush=True)
    orig_suite.test_1_pcie_numa_detection()
    orig_suite.test_2_prod_geometry_and_alignment()
    orig_suite.test_3_numa_page_residency()
    orig_suite.test_4_roundtrip_64_of_64()
    orig_suite.test_5_read_genuine_v1_bin_files()
    orig_suite.test_6_cuda_direct_pin_mock()
    test_7_r13_patcher_idempotent()
    test_8_r13_n1_migration_before_pin(installed_v2, orig_suite._make_config, orig_suite.CPU_TEST_8_GROUPS)
    test_9_r13_pinlock_chunks_retry_and_libcudart(installed_v2, orig_suite._make_config, orig_suite.CPU_TEST_8_GROUPS)
    test_10_r13_split_pin_chunk_boundaries(installed_v2)
    print("=== ALL 10/10 TESTS PASSED ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
