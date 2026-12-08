"""CPU unit tests for SM120 VMM `COMP_GENERIC=1` single-GPU / anti-P2P guardrails.

Verifies the fail-closed guards preventing SM120 PCIe P2P exposure of `COMP_GENERIC=1`
allocations (which silently pass `cuMemSetAccess(rc=0)` on RTX PRO 6000 and then fault
with `CUDA_ERROR_ILLEGAL_ADDRESS (700)` on the first remote peer load).
"""
from __future__ import annotations

import importlib.util
import inspect
import os
from pathlib import Path
import sys
import types
import unittest
from unittest import mock

_MOE_L2 = Path(__file__).resolve().parent
_VMM_PATH = _MOE_L2 / "vmm_compress_sm120.py"
_P2P_PATH = _MOE_L2.parent / "p2p_ar" / "p2p_allreduce_sm120.py"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestVmmP2PGuardCPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.vmm = _load("vmm_compress_sm120", _VMM_PATH)

    def test_alloc_compressible_rejects_remote_peers(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "CUDA 700"):
            self.vmm.alloc_compressible(
                2 * 1024 * 1024,
                device=0,
                compress=True,
                peer_devices=[1],
            )

    def test_set_peer_access_rejects_compressed_handle(self) -> None:
        alloc = self.vmm.CompressibleAllocation(
            ptr=0x7F0000000000,
            handle=123,
            requested_bytes=2 * 1024 * 1024,
            allocated_bytes=2 * 1024 * 1024,
            granularity_bytes=2 * 1024 * 1024,
            requested_compression=self.vmm.CU_MEM_ALLOCATION_COMP_GENERIC,
            granted_compression=self.vmm.CU_MEM_ALLOCATION_COMP_GENERIC,
            device=0,
            _freed=True,  # avoid real driver calls in __del__
        )
        with self.assertRaisesRegex(RuntimeError, "REFUSING P2P peer mapping"):
            alloc.set_peer_access([1, 2])
        # Same-device list is a no-op
        alloc.set_peer_access([0])

    def test_assert_not_vmm_compressed_for_p2p(self) -> None:
        fake_tensor = types.SimpleNamespace(data_ptr=lambda: 0xDEAD0000)
        with mock.patch.object(self.vmm, "is_vmm_compressed_ptr", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "CUDA_ERROR_ILLEGAL_ADDRESS"):
                self.vmm.assert_not_vmm_compressed_for_p2p(fake_tensor, context="unit_test")
        with mock.patch.object(self.vmm, "is_vmm_compressed_ptr", return_value=False):
            self.vmm.assert_not_vmm_compressed_for_p2p(fake_tensor, context="unit_test")

    def test_p2p_ar_guard_hooks_loaded_vmm_module(self) -> None:
        if "torch" not in sys.modules:
            try:
                import torch  # noqa: F401
            except ImportError:
                self.skipTest("torch not installed in this Python env")
        p2p = _load("p2p_allreduce_sm120_test", _P2P_PATH)
        fake_tensor = types.SimpleNamespace(data_ptr=lambda: 0xBEEF0000)
        with mock.patch.object(self.vmm, "is_vmm_compressed_ptr", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "p2p_ar.test"):
                p2p._guard_not_vmm_compressed(fake_tensor, "p2p_ar.test")
        with mock.patch.object(self.vmm, "is_vmm_compressed_ptr", return_value=False):
            p2p._guard_not_vmm_compressed(fake_tensor, "p2p_ar.test")

    def test_p2p_ar_run_out_signature_guard_and_twoshot_w2_dispatch(self) -> None:
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch not installed in this Python env")
        p2p = _load("p2p_allreduce_sm120_test", _P2P_PATH)
        sig = inspect.signature(p2p._run)
        self.assertIn("out", sig.parameters)
        self.assertIsNone(sig.parameters["out"].default)

        calls: list[tuple] = []
        fake_ext = types.SimpleNamespace(
            all_reduce_twoshot=lambda *args: calls.append(("twoshot", args)),
            push=lambda *args: calls.append(("push", args)),
            wait_reduce=lambda *args: calls.append(("wait_reduce", args)),
        )
        fake_st = {
            "ext": fake_ext,
            "rank": 0,
            "data": None,
            "flags": None,
            "peers_data": None,
            "peers_flags": None,
            "ctrl": None,
            "data2": None,
            "flags2": None,
            "peers_data2": None,
            "peers_flags2": None,
            "ctrl2": None,
            "timeout": None,
        }
        fake_x = types.SimpleNamespace(data_ptr=lambda: 0x1000)
        fake_out = types.SimpleNamespace(data_ptr=lambda: 0x2000)

        with mock.patch.object(self.vmm, "is_vmm_compressed_ptr", side_effect=lambda p: p == 0x1000):
            with self.assertRaisesRegex(RuntimeError, r"p2p_ar\._run\(x\)"):
                p2p._run(fake_st, fake_x, None, "twoshot", out=fake_out)
        with mock.patch.object(self.vmm, "is_vmm_compressed_ptr", side_effect=lambda p: p == 0x2000):
            with self.assertRaisesRegex(RuntimeError, r"p2p_ar\._run\(out\)"):
                p2p._run(fake_st, fake_x, None, "twoshot", out=fake_out)

        with mock.patch.object(self.vmm, "is_vmm_compressed_ptr", return_value=False):
            with mock.patch.dict(
                os.environ,
                {"VLLM_MOET_P2P_AR_PDL": "1", "VLLM_MOET_P2P_XOR": "1"},
                clear=False,
            ):
                os.environ.pop("VLLM_MOET_P2P_AR_TWOSHOT_W2", None)
                self.assertTrue(p2p.twoshot_w2_enabled())
                calls.clear()
                ret = p2p._run(fake_st, fake_x, None, "twoshot", out=fake_out)
                self.assertIs(ret, fake_out)
                self.assertEqual(calls[-1][0], "twoshot")
                self.assertEqual(calls[-1][1][-3:], (0, 1, True))

            with mock.patch.dict(
                os.environ,
                {
                    "VLLM_MOET_P2P_AR_PDL": "1",
                    "VLLM_MOET_P2P_XOR": "1",
                    "VLLM_MOET_P2P_AR_TWOSHOT_W2": "0",
                },
                clear=False,
            ):
                self.assertFalse(p2p.twoshot_w2_enabled())
                calls.clear()
                p2p._run(fake_st, fake_x, None, "twoshot", out=fake_out)
                self.assertEqual(calls[-1][1][-3:], (64, 0, False))

    def test_p2p_ar_init_guards_all_ipc_buffers(self) -> None:
        src = _P2P_PATH.read_text(encoding="utf-8")
        for buf in ("data", "flags", "gdata", "gflags", "data2", "flags2"):
            self.assertIn(f'_guard_not_vmm_compressed({buf}, "p2p_ar._init({buf})")', src)
        self.assertIn('_guard_not_vmm_compressed(x, "p2p_ar.push_for_fused(x)")', src)
        self.assertIn('_guard_not_vmm_compressed(output, "p2p_ar.topksum_push(output)")', src)


if __name__ == "__main__":
    unittest.main()
