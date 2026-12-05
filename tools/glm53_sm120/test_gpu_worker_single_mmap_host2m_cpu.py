#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for opt-in VLLM_MOET_HOST_2M_PTE (strictly mode=vmm only)
wiring in tools/glm53_sm120/gpu_worker_single_mmap.py.

Verifies:
  - default=off is 100% inert (never loads host_2m_pte_sm120; standard anonymous mmap path),
  - mode=uvm (and any non-vmm value) is fail-closed refused with explicit DMA warning,
  - mode=vmm passes allow_fallback=False (preventing vmm->uvm downgrade), produces 2 MiB-aligned
    int8 block views via the real host_2m_pte_sm120 C/DLPack path, skips cudaHostUnregister on
    VMM cleanup, preserves dangling-view refcount safety, and leaks zero active blocks,
  - defense-in-depth refuses unexpected non-VMM handles returned by a misbehaving allocator and
    cleanly falls back to standard pinned anonymous mmap on VMM allocation errors.
"""
from __future__ import annotations

import gc
import importlib
import importlib.util
import logging
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
ENGRAM_2M_DIR = REPO_ROOT / "tools" / "dsv41_sm120" / "engram_2m_pte"

_STUB_KEYS = (
    "vllm",
    "vllm._custom_ops",
    "vllm.logger",
    "vllm.platforms",
    "vllm.triton_utils",
    "vllm.utils",
    "vllm.utils.math_utils",
    "vllm.utils.torch_utils",
    "vllm.v1",
    "vllm.v1.kv_offload",
    "vllm.v1.kv_offload.base",
    "vllm.v1.kv_offload.cpu",
    "vllm.v1.kv_offload.cpu.shared_offload_region",
    "vllm.v1.kv_offload.cpu.swap_blocks_triton",
)


def _load_gpu_worker_module():
    """Import tools/glm53_sm120/gpu_worker_single_mmap.py with minimal vllm stubs when vllm is absent."""
    saved = {k: sys.modules.get(k) for k in _STUB_KEYS}
    need_stubs = importlib.util.find_spec("vllm") is None
    if need_stubs:
        for name in _STUB_KEYS:
            mod = types.ModuleType(name)
            sys.modules[name] = mod

        sys.modules["vllm"]._custom_ops = sys.modules["vllm._custom_ops"]
        sys.modules["vllm._custom_ops"].swap_blocks_batch = lambda *a, **kw: None
        sys.modules["vllm.logger"].init_logger = lambda name: logging.getLogger(name)

        class _FakePlatform:
            device_name = "cuda"

            def __init__(self):
                self._cuda_alike = True

            def is_cuda_alike(self) -> bool:
                return self._cuda_alike

            def is_xpu(self) -> bool:
                return False

        sys.modules["vllm.platforms"].current_platform = _FakePlatform()
        sys.modules["vllm.triton_utils"].HAS_TRITON = False
        sys.modules["vllm.triton_utils"].triton = None
        sys.modules["vllm.utils.math_utils"].cdiv = lambda a, b: (a + b - 1) // b
        sys.modules["vllm.utils.torch_utils"].PIN_MEMORY = True

        base = sys.modules["vllm.v1.kv_offload.base"]
        for cls_name in (
            "BlockIDsLoadStoreSpec",
            "CanonicalKVCacheRef",
            "CanonicalKVCaches",
            "GPULoadStoreSpec",
            "LoadStoreSpec",
            "OffloadingWorker",
            "TransferResult",
        ):
            setattr(base, cls_name, type(cls_name, (), {}))

        sys.modules["vllm.v1.kv_offload.cpu.shared_offload_region"].SharedOffloadRegion = type(
            "SharedOffloadRegion", (), {}
        )
        triton_mod = sys.modules["vllm.v1.kv_offload.cpu.swap_blocks_triton"]
        triton_mod.THRESHOLD_BYTES = 16384
        triton_mod.swap_blocks_batch = lambda *a, **kw: None

    try:
        spec = importlib.util.spec_from_file_location(
            "gpu_worker_single_mmap_host2m_test",
            str(HERE / "gpu_worker_single_mmap.py"),
        )
        assert spec and spec.loader
        gw = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gw)
        return gw
    finally:
        if need_stubs:
            for k, old in saved.items():
                if old is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = old


class _FakeCudart:
    def __init__(self):
        self.register_calls: list[tuple[int, int, int]] = []
        self.unregister_calls: list[int] = []

    def cudaHostRegister(self, ptr: int, nbytes: int, flags: int):
        self.register_calls.append((int(ptr), int(nbytes), int(flags)))
        return types.SimpleNamespace(value=0)

    def cudaHostUnregister(self, ptr: int):
        self.unregister_calls.append(int(ptr))
        return types.SimpleNamespace(value=0)


class TestGpuWorkerSingleMmapHost2MCpu(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.gw = _load_gpu_worker_module()

    def setUp(self) -> None:
        self.gw._TQ_HOST_2M_MOD = None
        if hasattr(self.gw.current_platform, "_cuda_alike"):
            self.gw.current_platform._cuda_alike = True

    def test_resolve_host_2m_mode_strictly_vmm_only(self):
        fn = self.gw._tq_resolve_host_2m_mode
        for val in ("", "off", "OFF", "0", "false", "no", "none"):
            mode, reason = fn(val)
            self.assertEqual(mode, "off", val)
            self.assertIsNone(reason, val)

        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(fn(), ("off", None))

        for val in ("vmm", "VMM", " vmm "):
            mode, reason = fn(val)
            self.assertEqual(mode, "vmm", val)
            self.assertIsNone(reason, val)

        for val in ("uvm", "UVM", " uvm "):
            mode, reason = fn(val)
            self.assertEqual(mode, "off", val)
            self.assertIsNotNone(reason, val)
            assert reason is not None
            self.assertIn("uvm", reason.lower())
            self.assertIn("35.6", reason)
            self.assertIn("mode=vmm", reason)

        for val in ("auto", "managed", "cpu_test", "1", "true"):
            mode, reason = fn(val)
            self.assertEqual(mode, "off", val)
            self.assertIsNotNone(reason, val)

    def test_default_off_inert_uses_standard_mmap(self):
        cudart = _FakeCudart()
        for env in ({}, {"VLLM_MOET_HOST_2M_PTE": "off"}):
            with mock.patch.dict(os.environ, env, clear=True), \
                 mock.patch.object(self.gw, "_tq_load_host_2m_pte_mod") as load_mock, \
                 mock.patch.object(self.gw, "_tq_gpu_numa_node", return_value=None), \
                 mock.patch.object(torch.cuda, "cudart", return_value=cudart):
                reg = self.gw._TqSingleMmapOffloadRegion([4096, 8192], num_cpu_blocks=4, pin_memory=True)
                try:
                    load_mock.assert_not_called()
                    self.assertEqual(reg.host_2m_mode, "off")
                    self.assertIsNone(reg.host_2m_refused_reason)
                    self.assertIsNone(reg._h2m_buf)
                    self.assertIsNotNone(reg._mm)
                    self.assertTrue(reg.is_pinned)
                    self.assertEqual(len(reg.views), 2)
                    self.assertEqual(tuple(reg.views[0].shape), (4, 4096))
                    self.assertEqual(tuple(reg.views[1].shape), (4, 8192))
                    self.assertEqual(reg.views[0].dtype, torch.int8)
                    reg.views[0].fill_(17)
                    reg.views[1].fill_(-23)
                    self.assertTrue(bool((reg.views[0] == 17).all().item()))
                    self.assertTrue(bool((reg.views[1] == -23).all().item()))
                finally:
                    reg.cleanup()
        self.assertEqual(len(cudart.register_calls), 2)
        self.assertEqual(len(cudart.unregister_calls), 2)

    def test_uvm_refused_fail_closed_never_loads_h2m_and_falls_back_to_mmap(self):
        cudart = _FakeCudart()
        with mock.patch.dict(os.environ, {"VLLM_MOET_HOST_2M_PTE": "uvm"}, clear=True), \
             mock.patch.object(self.gw, "_tq_load_host_2m_pte_mod") as load_mock, \
             mock.patch.object(self.gw, "_tq_gpu_numa_node", return_value=None), \
             mock.patch.object(torch.cuda, "cudart", return_value=cudart), \
             self.assertLogs(self.gw.logger.name, level="WARNING") as cm:
            reg = self.gw._TqSingleMmapOffloadRegion([4096], num_cpu_blocks=4, pin_memory=True)
            try:
                load_mock.assert_not_called()
                self.assertEqual(reg.host_2m_mode, "off")
                self.assertIsNotNone(reg.host_2m_refused_reason)
                self.assertIsNone(reg._h2m_buf)
                self.assertIsNotNone(reg._mm)
                self.assertTrue(reg.is_pinned)
                self.assertTrue(any("uvm" in m.lower() and "35.6" in m for m in cm.output), cm.output)
            finally:
                reg.cleanup()

    def test_vmm_mode_allow_fallback_false_and_real_dlpack_zero_leak(self):
        """Exercise the real host_2m_pte_sm120 C library + DLPack views + cleanup zero-leak proof."""
        with tempfile.TemporaryDirectory() as td:
            so_path = Path(td) / "libhost_2m_pte_sm120_test.so"
            subprocess.run(
                [
                    "gcc", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
                    str(ENGRAM_2M_DIR / "host_2m_pte_sm120.c"), "-ldl", "-pthread",
                    "-o", str(so_path),
                ],
                check=True,
            )
            env = {
                "VLLM_MOET_HOST_2M_PTE": "vmm",
                "VLLM_MOET_HOST_2M_PTE_FALLBACK": "1",  # Must be overridden by allow_fallback=False!
                "VLLM_MOET_HOST_2M_PTE_LIB": str(so_path),
                "VLLM_MOET_HOST_2M_PTE_DIR": str(ENGRAM_2M_DIR),
            }
            with mock.patch.dict(os.environ, env, clear=True):
                if str(ENGRAM_2M_DIR) not in sys.path:
                    sys.path.insert(0, str(ENGRAM_2M_DIR))
                if "host_2m_pte_sm120" in sys.modules:
                    del sys.modules["host_2m_pte_sm120"]
                real_h2m = importlib.import_module("host_2m_pte_sm120")
                st0 = real_h2m.get_stats()

                recorded_calls: list[dict] = []

                def _cpu_vmm_shim(nbytes, *, mode=None, devices=None, numa_node=None, prefault=None, allow_fallback=None):
                    recorded_calls.append(
                        {
                            "nbytes": nbytes,
                            "mode": mode,
                            "devices": list(devices) if devices is not None else None,
                            "numa_node": numa_node,
                            "prefault": prefault,
                            "allow_fallback": allow_fallback,
                        }
                    )
                    # Assert strict mode=vmm + allow_fallback=False contract
                    self.assertEqual(mode, "vmm")
                    self.assertIs(allow_fallback, False)
                    buf = real_h2m.Host2MBuffer(
                        nbytes,
                        mode="cpu_test",
                        devices=devices,
                        numa_node=numa_node,
                        prefault=1,
                        allow_fallback=False,
                    )
                    buf.mode = "vmm"
                    return buf

                h2m_proxy = types.SimpleNamespace(Host2MBuffer=_cpu_vmm_shim)
                cudart = _FakeCudart()
                with mock.patch.object(self.gw, "_tq_load_host_2m_pte_mod", return_value=h2m_proxy), \
                     mock.patch.object(torch.cuda, "cudart", return_value=cudart):
                    reg = self.gw._TqSingleMmapOffloadRegion(
                        [4096, 8192, 6144], num_cpu_blocks=8, pin_memory=True, device=2
                    )
                    self.assertEqual(len(recorded_calls), 1)
                    self.assertEqual(recorded_calls[0]["devices"], [2])
                    self.assertEqual(recorded_calls[0]["mode"], "vmm")
                    self.assertIs(recorded_calls[0]["allow_fallback"], False)
                    self.assertEqual(reg.host_2m_mode, "vmm")
                    self.assertTrue(reg.is_pinned)
                    self.assertIsNone(reg._mm)
                    self.assertIsNotNone(reg._base)
                    self.assertEqual(reg._base.data_ptr() % (2 << 20), 0)
                    self.assertEqual(reg.host_2m_alloc_bytes % (2 << 20), 0)
                    self.assertEqual(len(reg.views), 3)
                    for idx, (v, pbytes) in enumerate(zip(reg.views, (4096, 8192, 6144))):
                        self.assertEqual(v.dtype, torch.int8)
                        self.assertEqual(tuple(v.shape), (8, pbytes))
                        v.fill_(idx + 11)
                    for idx, v in enumerate(reg.views):
                        self.assertTrue(bool((v == (idx + 11)).all().item()))
                    del v

                    # Retain one view across cleanup() -> DLPack refcount keeps memory valid
                    kept_view = reg.views[2]
                    reg.cleanup()
                    # VMM cleanup must NEVER invoke cudaHostRegister / cudaHostUnregister
                    self.assertEqual(cudart.register_calls, [])
                    self.assertEqual(cudart.unregister_calls, [])
                    self.assertEqual(reg.host_2m_mode, "off")
                    self.assertFalse(reg.is_pinned)
                    del reg
                    gc.collect()
                    self.assertEqual(real_h2m.get_stats()["active_blocks"], st0["active_blocks"] + 1)
                    self.assertTrue(bool((kept_view == 13).all().item()))

                    del kept_view
                    gc.collect()
                    st1 = real_h2m.get_stats()
                    self.assertEqual(st1["active_blocks"], st0["active_blocks"])
                    self.assertEqual(st1["active_bytes"], st0["active_bytes"])
                    self.assertEqual(
                        st1["total_dlpack_exports"] - st0["total_dlpack_exports"],
                        st1["total_dlpack_deletes"] - st0["total_dlpack_deletes"],
                    )

                    # Verify VLLM_TQ_OFFLOAD_NUMA_BIND=0 forwards numa_node="none"
                    with mock.patch.dict(os.environ, {"VLLM_TQ_OFFLOAD_NUMA_BIND": "0"}, clear=False):
                        reg_no_numa = self.gw._TqSingleMmapOffloadRegion(
                            [4096], num_cpu_blocks=4, pin_memory=True, device=0
                        )
                        try:
                            self.assertEqual(recorded_calls[-1]["numa_node"], "none")
                            self.assertEqual(reg_no_numa.host_2m_mode, "vmm")
                        finally:
                            reg_no_numa.cleanup()
                    del reg_no_numa
                    gc.collect()
                    self.assertEqual(real_h2m.get_stats()["active_blocks"], st0["active_blocks"])

    def test_cpu_offloading_worker_refuses_uvm_in_legacy_path(self):
        """Even with VLLM_TQ_OFFLOAD_SINGLE_BUF=0, VLLM_MOET_HOST_2M_PTE=uvm emits refusal warning."""
        fake_kv_tensor = types.SimpleNamespace(
            page_size_bytes=4096,
            tensor=torch.zeros((2, 4096), dtype=torch.int8),
        )
        fake_kv_caches = types.SimpleNamespace(tensors=[fake_kv_tensor], group_data_refs=[[]])

        with mock.patch.dict(
            os.environ,
            {"VLLM_TQ_OFFLOAD_SINGLE_BUF": "0", "VLLM_MOET_HOST_2M_PTE": "uvm"},
            clear=True,
        ), mock.patch.object(self.gw, "PIN_MEMORY", False), \
             mock.patch.object(self.gw, "SingleDirectionOffloadingHandler") as handler_cls, \
             self.assertLogs(self.gw.logger.name, level="WARNING") as cm:
            worker = self.gw.CPUOffloadingWorker(
                kv_caches=fake_kv_caches,
                block_size_factor=1,
                num_cpu_blocks=2,
                mmap_region=None,
            )
            self.assertIsNone(worker._tq_single_mmap)
            self.assertEqual(handler_cls.call_count, 2)
            self.assertTrue(any("uvm" in m.lower() and "35.6" in m for m in cm.output), cm.output)
            worker.shutdown()

    def test_vmm_defense_in_depth_refuses_unexpected_uvm_handle(self):
        closed = {"n": 0}

        class _BadUvmBuf:
            mode = "uvm"
            alloc_bytes = 2 << 20
            numa_node = 0

            def close(self):
                closed["n"] += 1

        h2m_bad = types.SimpleNamespace(Host2MBuffer=lambda *a, **kw: _BadUvmBuf())
        cudart = _FakeCudart()
        with mock.patch.dict(os.environ, {"VLLM_MOET_HOST_2M_PTE": "vmm"}, clear=True), \
             mock.patch.object(self.gw, "_tq_load_host_2m_pte_mod", return_value=h2m_bad), \
             mock.patch.object(self.gw, "_tq_gpu_numa_node", return_value=None), \
             mock.patch.object(torch.cuda, "cudart", return_value=cudart), \
             self.assertLogs(self.gw.logger.name, level="WARNING") as cm:
            reg = self.gw._TqSingleMmapOffloadRegion([4096], num_cpu_blocks=4, pin_memory=True)
            try:
                self.assertEqual(closed["n"], 1)
                self.assertEqual(reg.host_2m_mode, "off")
                self.assertIsNone(reg._h2m_buf)
                self.assertIsNotNone(reg._mm)
                self.assertTrue(any("instead of 'vmm'" in m for m in cm.output), cm.output)
            finally:
                reg.cleanup()

    def test_vmm_error_and_non_cuda_fallback_cleanly_to_mmap(self):
        cudart = _FakeCudart()

        def _boom(*a, **kw):
            raise RuntimeError("cuMemCreate unsupported")

        h2m_err = types.SimpleNamespace(Host2MBuffer=_boom)
        with mock.patch.dict(os.environ, {"VLLM_MOET_HOST_2M_PTE": "vmm"}, clear=True), \
             mock.patch.object(self.gw, "_tq_load_host_2m_pte_mod", return_value=h2m_err), \
             mock.patch.object(self.gw, "_tq_gpu_numa_node", return_value=None), \
             mock.patch.object(torch.cuda, "cudart", return_value=cudart), \
             self.assertLogs(self.gw.logger.name, level="WARNING"):
            reg = self.gw._TqSingleMmapOffloadRegion([4096], num_cpu_blocks=4, pin_memory=True)
            try:
                self.assertEqual(reg.host_2m_mode, "off")
                self.assertIsNotNone(reg._mm)
                self.assertEqual(len(reg.views), 1)
            finally:
                reg.cleanup()

        # pin_memory=False must not invoke host_2m VMM
        with mock.patch.dict(os.environ, {"VLLM_MOET_HOST_2M_PTE": "vmm"}, clear=True), \
             mock.patch.object(self.gw, "_tq_load_host_2m_pte_mod") as load_mock, \
             mock.patch.object(self.gw, "_tq_gpu_numa_node", return_value=None):
            reg = self.gw._TqSingleMmapOffloadRegion([4096], num_cpu_blocks=4, pin_memory=False)
            try:
                load_mock.assert_not_called()
                self.assertEqual(reg.host_2m_mode, "off")
                self.assertFalse(reg.is_pinned)
            finally:
                reg.cleanup()

        # Non-CUDA platform must not invoke host_2m VMM
        with mock.patch.dict(os.environ, {"VLLM_MOET_HOST_2M_PTE": "vmm"}, clear=True), \
             mock.patch.object(self.gw.current_platform, "is_cuda_alike", return_value=False), \
             mock.patch.object(self.gw, "_tq_load_host_2m_pte_mod") as load_mock:
            reg = self.gw._TqSingleMmapOffloadRegion([4096], num_cpu_blocks=4, pin_memory=True)
            try:
                load_mock.assert_not_called()
                self.assertEqual(reg.host_2m_mode, "off")
                self.assertFalse(reg.is_pinned)
            finally:
                reg.cleanup()


if __name__ == "__main__":
    unittest.main()
