#!/usr/bin/env python3
"""CPU-only unit tests for tools/k3_b300/q12_moe_comp/ (no GPU required).

Validates:
  1. Default-OFF safety (`VLLM_MOET_B300_VMM_COMPRESS` unset -> all arenas bypassed).
  2. Fail-closed behavior on non-B300 compute capabilities (`sm_90`, `sm_120`, no CUDA),
     unsupported VMM/compression, and `GRANTED_COMP == 0` (both strict raise & graceful trip).
  3. B300 L2-ROP `>= 128 B` contiguous warp-store guardrail (rejects `< 128 B` and unaligned
     strides that collapse compression to `1.000x`, accepts `H=7168 BF16 = 14,336 B`).
  4. Tensor role classifier (`ue8m0_scales`, `moe_routed_scratch`, `topk_indices` vs bypass
     for `dense_weights`, `kda_state`, `gaussian_bf16_act`).
  5. Q12-safe persisting L2 cap (`48 MiB` on sm_103a when Q12 is active vs standalone `64 MiB`).
  6. Full 93-layer Kimi K3.1 hybrid dispatch table (`69` KDA + `24` MLA, verifying Q11 `4+4`/`4+8`,
     Q12 compressed arenas, `CCTL.E.PF2=OFF`, and `48 MiB` persisting L2).
  7. Mocked PyTorch/VMM arena wiring (`maybe_compress_moe_scale_tensor`, `B300MoECompressionArena`).
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import warnings

_THIS_DIR = Path(__file__).resolve().parent
_K3_B300_DIR = _THIS_DIR.parent
if str(_K3_B300_DIR) not in sys.path:
    sys.path.insert(0, str(_K3_B300_DIR))

from hw_levers import vmm_compress_b300 as vcomp  # noqa: E402
from q12_moe_comp import (  # noqa: E402
    B300MoECompressionArena,
    ENV_Q12_L2_PERSIST_MB,
    ENV_Q12_SCRATCH_STORE,
    Q12_B300_L2_LINE_BYTES,
    Q12_B300_SAFE_L2_PERSIST_MB,
    Q12_B300_VMM_GRAN_BYTES,
    Q12_K31_BF16_ROW_BYTES,
    Q12_K31_KDA_LAYERS,
    Q12_K31_MLA_LAYERS,
    Q12_K31_TOTAL_LAYERS,
    Q12_READ_EF_256,
    Q12_STORE_CS_128,
    build_k31_model_dispatch_plan,
    configured_q12_l2_persist_mb,
    configured_q12_scratch_store,
    decide_q12_arena,
    maybe_compress_moe_scale_tensor,
    moe_scratch_arena_context,
    select_k3_b300_layer_plan,
)

B300_CAPS = vcomp.B300CompressionCaps(
    cuda_available=True,
    cc_major=10,
    cc_minor=3,
    vmm_supported=True,
    generic_comp_supported=True,
    htod_compresses_natively=True,
    gran_min_bytes=Q12_B300_VMM_GRAN_BYTES,
)
SM120_CAPS = vcomp.B300CompressionCaps(
    cuda_available=True,
    cc_major=12,
    cc_minor=0,
    vmm_supported=True,
    generic_comp_supported=True,
    htod_compresses_natively=False,
    gran_min_bytes=Q12_B300_VMM_GRAN_BYTES,
)
H100_CAPS = vcomp.B300CompressionCaps(
    cuda_available=True,
    cc_major=9,
    cc_minor=0,
    vmm_supported=True,
    generic_comp_supported=False,
    htod_compresses_natively=False,
    gran_min_bytes=Q12_B300_VMM_GRAN_BYTES,
)
NO_CUDA_CAPS = vcomp.B300CompressionCaps(False, 0, 0, False, False, False, 0)


class _FakeTensor:
    def __init__(self, numel: int, element_size: int = 1, ptr: int = 0x100000) -> None:
        self._numel = numel
        self._elem_size = element_size
        self._ptr = ptr

    def numel(self) -> int:
        return self._numel

    def element_size(self) -> int:
        return self._elem_size

    def data_ptr(self) -> int:
        return self._ptr


class TestQ12PolicyAndGuardrails(unittest.TestCase):
    def test_default_off_fail_closed(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(vcomp.ENV_VMM_COMPRESS, None)
            dec = decide_q12_arena("ue8m0_scales", 112 << 20, caps=B300_CAPS)
            self.assertFalse(dec.use_vmm_compress)
            self.assertIn("disabled by default", dec.reason)

            t = _FakeTensor(112 << 20, 1)
            out, dec2 = maybe_compress_moe_scale_tensor(t, caps=B300_CAPS)
            self.assertIs(out, t)
            self.assertFalse(dec2.use_vmm_compress)

    def test_fail_closed_on_non_b300_devices(self) -> None:
        for caps in (None, NO_CUDA_CAPS, H100_CAPS, SM120_CAPS):
            dec = decide_q12_arena(
                "ue8m0_scales", 112 << 20, caps=caps, enabled_override=True
            )
            self.assertFalse(dec.use_vmm_compress, f"should fail closed for {caps}")

    def test_b300_l2_rop_128b_store_guardrail(self) -> None:
        # < 128 B partial-line store rejected (B300 1.000x cliff)
        for bad_row in (16, 32, 64, 96, 192, 384):
            dec = decide_q12_arena(
                "moe_routed_scratch",
                224 << 20,
                row_bytes=bad_row,
                pad_fraction=0.75,
                caps=B300_CAPS,
                enabled_override=True,
            )
            self.assertFalse(dec.use_vmm_compress, f"row_bytes={bad_row} must be rejected")

        # Exact Kimi K3.1 H=7168 BF16 (14,336 B = 112 x 128 B = 14 x 1024 B) accepted
        dec_ok = decide_q12_arena(
            "moe_routed_scratch",
            224 << 20,
            row_bytes=Q12_K31_BF16_ROW_BYTES,
            pad_fraction=0.75,
            caps=B300_CAPS,
            enabled_override=True,
        )
        self.assertTrue(dec_ok.use_vmm_compress)
        self.assertEqual(dec_ok.store_policy, "cs128")
        self.assertEqual(dec_ok.store_policy_id, Q12_STORE_CS_128)
        self.assertEqual(dec_ok.read_policy_id, Q12_READ_EF_256)
        self.assertTrue(dec_ok.htod_native_compress)

        # Insufficient zero padding rejected
        dec_dense = decide_q12_arena(
            "moe_routed_scratch",
            224 << 20,
            row_bytes=Q12_K31_BF16_ROW_BYTES,
            pad_fraction=0.10,
            caps=B300_CAPS,
            enabled_override=True,
        )
        self.assertFalse(dec_dense.use_vmm_compress)

    def test_role_classifier_and_2mib_granularity(self) -> None:
        for role in ("ue8m0_scales", "topk_indices"):
            dec = decide_q12_arena(role, 112 << 20, caps=B300_CAPS, enabled_override=True)
            self.assertTrue(dec.use_vmm_compress)
        for role in ("dense_weights", "kda_state", "gaussian_bf16_act", "kv_cache_fp8"):
            dec = decide_q12_arena(role, 256 << 20, caps=B300_CAPS, enabled_override=True)
            self.assertFalse(dec.use_vmm_compress)
        # Sub-2 MiB allocations rejected
        dec_small = decide_q12_arena(
            "ue8m0_scales", Q12_B300_VMM_GRAN_BYTES - 1, caps=B300_CAPS, enabled_override=True
        )
        self.assertFalse(dec_small.use_vmm_compress)

    def test_store_policy_env_and_48mib_l2_persist_cap(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(ENV_Q12_SCRATCH_STORE, None)
            os.environ.pop(ENV_Q12_L2_PERSIST_MB, None)
            os.environ.pop("VLLM_MOET_K3_L2_PERSIST_MB", None)

            name, sid = configured_q12_scratch_store()
            self.assertEqual((name, sid), ("cs128", Q12_STORE_CS_128))
            self.assertEqual(
                configured_q12_l2_persist_mb(q12_compress_active=True, compute_capability=(10, 3)),
                Q12_B300_SAFE_L2_PERSIST_MB,
            )
            self.assertEqual(
                configured_q12_l2_persist_mb(q12_compress_active=False, compute_capability=(10, 3)),
                64,
            )
            self.assertEqual(
                configured_q12_l2_persist_mb(q12_compress_active=True, compute_capability=(12, 0)),
                0,
            )

        with mock.patch.dict(os.environ, {ENV_Q12_SCRATCH_STORE: "invalid"}):
            with self.assertRaises(ValueError):
                configured_q12_scratch_store()

    def test_full_93_layer_k31_dispatch_plan(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VLLM_MOET_K3_L2_PERSIST_MB", None)
            os.environ.pop(ENV_Q12_L2_PERSIST_MB, None)
            plans = build_k31_model_dispatch_plan(caps=B300_CAPS, compress_enabled_override=True)
            self.assertEqual(len(plans), Q12_K31_TOTAL_LAYERS)
            self.assertEqual(sum(1 for p in plans if p.layer_kind == "kda"), Q12_K31_KDA_LAYERS)
            self.assertEqual(sum(1 for p in plans if p.layer_kind == "mla"), Q12_K31_MLA_LAYERS)
            splits_mla_3584 = {p.q11.split for p in plans if p.layer_kind == "mla" and p.k_dim == 3584}
            self.assertEqual(splits_mla_3584, {"4+8"})
            splits_kda = {p.q11.split for p in plans if p.layer_kind == "kda"}
            self.assertEqual(splits_kda, {"4+4"})
            for p in plans:
                self.assertTrue(p.scales_arena.use_vmm_compress)
                self.assertTrue(p.scratch_arena.use_vmm_compress)
                self.assertEqual(p.l2_persist_mb, Q12_B300_SAFE_L2_PERSIST_MB)
                self.assertFalse(p.use_cctl_pf2)

            # Single-layer validation
            p0 = select_k3_b300_layer_plan(0, "kda", 7168, caps=B300_CAPS, compress_enabled_override=False)
            self.assertFalse(p0.scales_arena.use_vmm_compress)
            self.assertEqual(p0.l2_persist_mb, 64)

    def test_granted_comp_zero_fails_closed(self) -> None:
        t = _FakeTensor(112 << 20, 1)
        # Strict mode raises RuntimeError on GRANTED_COMP == 0
        with mock.patch.object(
            vcomp,
            "to_b300_compressible",
            side_effect=RuntimeError("Expected GRANTED_COMP==1 on B300 VMM tensor, got granted=0"),
        ):
            with self.assertRaises(RuntimeError):
                maybe_compress_moe_scale_tensor(
                    t, caps=B300_CAPS, enabled_override=True, strict_grant=True
                )

            # Non-strict mode trips arena fail-closed and returns original tensor cleanly
            arena = B300MoECompressionArena(caps=B300_CAPS, enabled_override=True, strict_grant=False)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                out, dec = arena.wrap_moe_scales(t)
                self.assertIs(out, t)
                self.assertFalse(dec.use_vmm_compress)
                self.assertTrue(arena.tripped_fail_closed)
                self.assertTrue(any("fail-closed" in str(w.message) for w in caught))

            # Subsequent calls stay fail-closed without retrying VMM
            out2, dec2 = arena.wrap_moe_scales(t)
            self.assertIs(out2, t)
            self.assertFalse(dec2.use_vmm_compress)

    def test_scratch_context_noop_when_disabled_and_vmm_c_compiles(self) -> None:
        with moe_scratch_arena_context(
            224 << 20,
            row_bytes=Q12_K31_BF16_ROW_BYTES,
            pad_fraction=0.75,
            caps=B300_CAPS,
            enabled_override=False,
        ) as dec:
            self.assertFalse(dec.use_vmm_compress)

        with tempfile.TemporaryDirectory(prefix="q12_vmm_cpu_") as td:
            lib, so = vcomp.ensure_b300_vmm_lib(cache_dir=Path(td))
            self.assertTrue(so.is_file() and lib is not None)


if __name__ == "__main__":
    unittest.main(verbosity=2)
