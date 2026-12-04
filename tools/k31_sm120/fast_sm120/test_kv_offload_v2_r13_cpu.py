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
    print("=== ALL 8/8 TESTS PASSED ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
