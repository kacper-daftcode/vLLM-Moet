#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Opt-in port-aware GEMM orientation policy and PyTorch wrapper for Blackwell GPUs.

Implements the silicon-verified Bit-Transition Entropy and Shape-Dependent Port Orientation Law
for power-capped Blackwell Tensor Cores (`sm_103a` B300 at 1100 W and `sm_120a` at 400 W):

  - B300 (`sm_103a`) `tcgen05` holds Operand A M-stationary while streaming Operand B across all
    128 M-rows every cycle (64x-128x switching leverage). Assigning the operand with lower
    expected sequential bit-transition activity along the N-stream to Port B raises sustained SM
    clocks and wall-clock TFLOPS with zero mathematical approximation.
  - BF16 forward (`sm_103a`):
      * `w_bf12` / `w_bf13` (mantissa-rounded weights): `swap` (`+3.4%..+4.8%`).
      * `swiglu_pruned` (~35% unstructured zeros) / `bernoulli_50z` (50% unstructured zeros):
        `swap` (`+4.2%..+4.7%`, eliminating `0x7Bxx <-> 0x0000` Port-B exponent-bus toggling).
      * `relu2_90z` / `relu2_75z` / `structured_2_4` / `structured_even_odd` / `positive`:
        `standard` (`F.linear`, `+3.8%..+10.2%`).
      * `dense` / `swiglu` / `relu_50z`: `standard` (neutral).
  - BF16 backward (`sm_103a`):
      * `bwd_dw` (`dW = dY^T @ X`, sparse `X` x dense `dY`): `swap` (`NT` swap -> `dW^T`,
        `+8.2%..+9.5%`, zero transpose overhead when consumed element-wise by AdamW/SGD).
      * `bwd_dx` (`dX = dY @ W`): `w_bf12`/`w_bf13` -> `swap` (`TT`, `+3.0%`); sparse `dY` ->
        `standard` (`NN`, `+10.2%`).
  - FP8 E4M3 (`sm_103a`):
      * `relu2_75z` / `relu2_90z` -> `standard` (`+16.9%..+18.6%`).
      * Warns on tall-K down-projection geometries (`M <= 4096, N <= 8192, K >= 24576`) where
        stock `cuBLASLt` heuristics place activations on the cold port in both orientations and a
        custom `tcgen05` kernel is required.
  - NVFP4 `VEC16_UE4M3` (`sm_103a`):
      * Shape-dependent `cuBLASLt` polarity flip for sparse activations: `M <= N` -> `swap`
        (`+9.7%..+16.4%`, up to 7,357 TF on 4096x8192x28672); `M > N` -> `standard` (`+12.9%`).
  - SM120 (`sm_120a`, 400 W):
      * `B_lt` is the hot port across BF16, FP8, and NVFP4 (`standard` wins `+11.0%` FP8,
        `+5.8%` NVFP4, `+1.1%` BF16 for `relu2_90z`).

Default is OFF (`VLLM_MOET_PORT_AWARE_GEMM=0`, 100% inert). Opt in explicitly via:
  VLLM_MOET_PORT_AWARE_GEMM=1

CLI usage:
  python3 tools/sm103a_port_aware_gemm.py --self-test
  CUDA_VISIBLE_DEVICES=5 python3 tools/sm103a_port_aware_gemm.py --bench-cuda
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
import sys
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

ENV_PORT_AWARE_GEMM = "VLLM_MOET_PORT_AWARE_GEMM"

VALID_DTYPES: frozenset[str] = frozenset({"bf16", "fp8", "nvfp4"})
VALID_PASS_KINDS: frozenset[str] = frozenset({"fwd", "bwd_dw", "bwd_dx"})
VALID_X_PROFILES: frozenset[str] = frozenset({
    "dense",
    "positive",
    "swiglu",
    "swiglu_pruned",
    "bernoulli_50z",
    "relu_50z",
    "structured_2_4",
    "structured_even_odd",
    "relu2_75z",
    "relu2_90z",
})
VALID_W_PROFILES: frozenset[str] = frozenset({"dense", "w_bf12", "w_bf13", "w_e4m2"})

# Silicon-measured steady-state TFLOPS and HBM/GDDR transpose bandwidths for net-gain accounting.
_STEADY_TFLOPS: dict[tuple[str, str], float] = {
    ("sm_103a", "bf16"): 1420.0,
    ("sm_103a", "fp8"): 3200.0,
    ("sm_103a", "nvfp4"): 6350.0,
    ("sm_120a", "bf16"): 270.0,
    ("sm_120a", "fp8"): 550.0,
    ("sm_120a", "nvfp4"): 1100.0,
}
_TRANSPOSE_BW_GBS: dict[str, float] = {
    "sm_103a": 5600.0,  # Measured 5,461-6,240 GB/s HBM3e vectorized 64x64 SMEM transpose
    "sm_120a": 1700.0,
}

# Small NVFP4 GEMMs below this FLOP threshold run near boost ceiling (< 1,045 W) on sm_103a.
_SM103A_NVFP4_UNTHROTTLED_FLOPS = 3.5e10


@dataclass(frozen=True)
class PortOrientationDecision:
    """Decision record produced by the Blackwell port-aware GEMM orientation policy."""

    enabled: bool
    arch: str
    dtype: str
    pass_kind: str
    orientation: str  # "standard" | "swap"
    use_swap: bool
    hot_port_operand: str  # "x" | "w" | "dy" | "neutral" | "double_cold"
    expected_gemm_gain_pct: float
    estimated_transpose_cost_pct: float
    expected_net_gain_pct: float
    transpose_needed: bool
    warning: str
    reason: str


def _parse_bool_env(raw: str) -> bool:
    norm = raw.strip().lower()
    if norm in ("", "0", "false", "no", "off"):
        return False
    if norm in ("1", "true", "yes", "on"):
        return True
    raise ValueError(
        f"sm103a_port_aware_gemm: invalid {ENV_PORT_AWARE_GEMM}={raw!r}; expected 0 or 1"
    )


def resolve_port_aware_gemm_enabled(
    enabled: bool | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Resolve runtime enablement from an explicit bool or `VLLM_MOET_PORT_AWARE_GEMM` (default OFF)."""
    if enabled is not None:
        if not isinstance(enabled, bool):
            raise ValueError(f"sm103a_port_aware_gemm: enabled must be bool or None, got {enabled!r}")
        return enabled
    source = os.environ if env is None else env
    return _parse_bool_env(str(source.get(ENV_PORT_AWARE_GEMM, "")))


def _normalize_dtype(dtype: str | torch.dtype) -> str:
    if isinstance(dtype, torch.dtype):
        if dtype == torch.bfloat16:
            return "bf16"
        if hasattr(torch, "float8_e4m3fn") and dtype == torch.float8_e4m3fn:
            return "fp8"
        raise ValueError(f"sm103a_port_aware_gemm: unsupported torch.dtype={dtype}")
    norm = str(dtype).strip().lower()
    aliases = {
        "bf16": "bf16",
        "bfloat16": "bf16",
        "fp8": "fp8",
        "fp8_e4m3": "fp8",
        "e4m3": "fp8",
        "mxfp8": "fp8",
        "nvfp4": "nvfp4",
        "nvfp4_vec16": "nvfp4",
        "vec16_ue4m3": "nvfp4",
        "fp4": "nvfp4",
    }
    if norm not in aliases:
        raise ValueError(
            f"sm103a_port_aware_gemm: unsupported dtype={dtype!r}; expected one of bf16, fp8, nvfp4"
        )
    return aliases[norm]


def _normalize_arch(arch: str | tuple[int, int] | None) -> str:
    if arch is None:
        if torch.cuda.is_available():
            cc = torch.cuda.get_device_capability(0)
            return _normalize_arch(cc)
        return "sm_103a"
    if isinstance(arch, tuple):
        if arch == (10, 3):
            return "sm_103a"
        if arch[0] == 12:
            return "sm_120a"
        return f"sm_{arch[0]}{arch[1]}"
    norm = str(arch).strip().lower()
    if norm in ("sm_103a", "sm103a", "sm_103", "sm103", "b300"):
        return "sm_103a"
    if norm in ("sm_120a", "sm120a", "sm_120", "sm120"):
        return "sm_120a"
    return norm


def _normalize_profile(name: str, valid: frozenset[str], kind: str) -> str:
    norm = str(name).strip().lower()
    if norm not in valid:
        raise ValueError(
            f"sm103a_port_aware_gemm: unknown {kind}={name!r}; expected one of {sorted(valid)}"
        )
    return norm


def estimate_transpose_net_gain_pct(
    dtype: str | torch.dtype,
    m: int,
    n: int,
    k: int,
    gemm_gain_pct: float,
    *,
    arch: str | tuple[int, int] = "sm_103a",
    out_elem_bytes: int = 2,
) -> tuple[float, float]:
    """Compute `(transpose_cost_pct, net_e2e_gain_pct)` for a standalone output transpose `Y^T -> Y`.

    Models steady-state power-capped GEMM duration vs vectorized shared-memory HBM/GDDR transpose
    (`2 * M * N * out_elem_bytes` read+write traffic).
    """
    if m <= 0 or n <= 0 or k <= 0:
        raise ValueError(f"sm103a_port_aware_gemm: m, n, k must be positive, got ({m}, {n}, {k})")
    if out_elem_bytes <= 0:
        raise ValueError(f"sm103a_port_aware_gemm: out_elem_bytes must be positive, got {out_elem_bytes}")
    dt = _normalize_dtype(dtype)
    ar = _normalize_arch(arch)
    steady_tf = _STEADY_TFLOPS.get((ar, dt), 1420.0)
    tr_bw_gbs = _TRANSPOSE_BW_GBS.get(ar, 5600.0)

    t_gemm_std_ms = (2.0 * float(m) * float(n) * float(k)) / (steady_tf * 1e9)
    t_tr_ms = (2.0 * float(m) * float(n) * float(out_elem_bytes)) / (tr_bw_gbs * 1e6)
    t_gemm_swap_ms = t_gemm_std_ms / (1.0 + float(gemm_gain_pct) / 100.0)

    transpose_cost_pct = 100.0 * (t_tr_ms / t_gemm_std_ms)
    net_gain_pct = 100.0 * (t_gemm_std_ms / (t_gemm_swap_ms + t_tr_ms) - 1.0)
    return round(transpose_cost_pct, 3), round(net_gain_pct, 3)


def _apply_transpose_guard(
    *,
    arch: str,
    dtype: str,
    pass_kind: str,
    m: int,
    n: int,
    k: int,
    raw_orientation: str,
    hot_port_operand: str,
    gemm_gain_pct: float,
    transpose_needed: bool,
    transpose_fused: bool,
    min_net_gain_pct: float,
    out_elem_bytes: int,
    warning: str,
    reason: str,
) -> PortOrientationDecision:
    if raw_orientation != "swap":
        return PortOrientationDecision(
            enabled=True,
            arch=arch,
            dtype=dtype,
            pass_kind=pass_kind,
            orientation="standard",
            use_swap=False,
            hot_port_operand=hot_port_operand,
            expected_gemm_gain_pct=round(gemm_gain_pct, 3),
            estimated_transpose_cost_pct=0.0,
            expected_net_gain_pct=round(gemm_gain_pct, 3),
            transpose_needed=False,
            warning=warning,
            reason=reason,
        )

    if not transpose_needed or transpose_fused:
        return PortOrientationDecision(
            enabled=True,
            arch=arch,
            dtype=dtype,
            pass_kind=pass_kind,
            orientation="swap",
            use_swap=True,
            hot_port_operand=hot_port_operand,
            expected_gemm_gain_pct=round(gemm_gain_pct, 3),
            estimated_transpose_cost_pct=0.0,
            expected_net_gain_pct=round(gemm_gain_pct, 3),
            transpose_needed=transpose_needed,
            warning=warning,
            reason=reason,
        )

    tr_cost_pct, net_gain_pct = estimate_transpose_net_gain_pct(
        dtype, m, n, k, gemm_gain_pct, arch=arch, out_elem_bytes=out_elem_bytes
    )
    if net_gain_pct < min_net_gain_pct:
        return PortOrientationDecision(
            enabled=True,
            arch=arch,
            dtype=dtype,
            pass_kind=pass_kind,
            orientation="standard",
            use_swap=False,
            hot_port_operand=hot_port_operand,
            expected_gemm_gain_pct=round(gemm_gain_pct, 3),
            estimated_transpose_cost_pct=tr_cost_pct,
            expected_net_gain_pct=net_gain_pct,
            transpose_needed=True,
            warning=(
                f"{warning + '; ' if warning else ''}"
                f"standalone Y^T->Y transpose ({tr_cost_pct:.1f}% of GEMM) erases +{gemm_gain_pct:.1f}% "
                f"swap gain (net {net_gain_pct:+.1f}%); fuse transpose into epilogue to unlock swap"
            ),
            reason="transpose_overhead_exceeds_gemm_gain",
        )

    return PortOrientationDecision(
        enabled=True,
        arch=arch,
        dtype=dtype,
        pass_kind=pass_kind,
        orientation="swap",
        use_swap=True,
        hot_port_operand=hot_port_operand,
        expected_gemm_gain_pct=round(gemm_gain_pct, 3),
        estimated_transpose_cost_pct=tr_cost_pct,
        expected_net_gain_pct=net_gain_pct,
        transpose_needed=True,
        warning=warning,
        reason=f"{reason}_net_positive_with_standalone_transpose",
    )


def choose_port_orientation(
    dtype: str | torch.dtype,
    m: int,
    n: int,
    k: int,
    x_profile: str = "dense",
    w_profile: str = "dense",
    arch: str | tuple[int, int] = "sm_103a",
    transpose_fused: bool = False,
    pass_kind: str = "fwd",
    *,
    dy_profile: str = "dense",
    min_net_gain_pct: float = 0.5,
    out_elem_bytes: int = 2,
    enabled: bool | None = None,
    env: Mapping[str, str] | None = None,
) -> PortOrientationDecision:
    """Select optimal GEMM port orientation under the Blackwell Bit-Transition Entropy Law.

    When `enabled=False`, or when `env` is explicitly supplied with `VLLM_MOET_PORT_AWARE_GEMM`
    unset/0, returns a 100%-inert `"standard"` decision.
    """
    if m <= 0 or n <= 0 or k <= 0:
        raise ValueError(f"sm103a_port_aware_gemm: m, n, k must be positive, got ({m}, {n}, {k})")
    dt = _normalize_dtype(dtype)
    ar = _normalize_arch(arch)
    pk = str(pass_kind).strip().lower()
    if pk not in VALID_PASS_KINDS:
        raise ValueError(
            f"sm103a_port_aware_gemm: invalid pass_kind={pass_kind!r}; expected one of {sorted(VALID_PASS_KINDS)}"
        )
    xp = _normalize_profile(x_profile, VALID_X_PROFILES, "x_profile")
    wp = _normalize_profile(w_profile, VALID_W_PROFILES, "w_profile")
    dyp = _normalize_profile(dy_profile, VALID_X_PROFILES, "dy_profile")

    if enabled is False or (enabled is None and env is not None and not resolve_port_aware_gemm_enabled(env=env)):
        return PortOrientationDecision(
            enabled=False,
            arch=ar,
            dtype=dt,
            pass_kind=pk,
            orientation="standard",
            use_swap=False,
            hot_port_operand="neutral",
            expected_gemm_gain_pct=0.0,
            estimated_transpose_cost_pct=0.0,
            expected_net_gain_pct=0.0,
            transpose_needed=False,
            warning="",
            reason="disabled_default_off",
        )

    # Unsupported architecture: fail closed to standard orientation.
    if ar not in ("sm_103a", "sm_120a"):
        return PortOrientationDecision(
            enabled=True,
            arch=ar,
            dtype=dt,
            pass_kind=pk,
            orientation="standard",
            use_swap=False,
            hot_port_operand="neutral",
            expected_gemm_gain_pct=0.0,
            estimated_transpose_cost_pct=0.0,
            expected_net_gain_pct=0.0,
            transpose_needed=False,
            warning=f"arch {ar} outside calibrated Blackwell set (sm_103a, sm_120a)",
            reason="unsupported_arch_standard",
        )

    # ------------------------------------------------------------------
    # SM120 (sm_120a, 400 W): B_lt is the hot port across all formats.
    # ------------------------------------------------------------------
    if ar == "sm_120a":
        sm120_gains = {
            ("fp8", "relu2_90z"): 11.0,
            ("fp8", "relu2_75z"): 7.0,
            ("nvfp4", "relu2_90z"): 5.8,
            ("nvfp4", "relu2_75z"): 3.8,
            ("bf16", "relu2_90z"): 1.1,
            ("bf16", "relu2_75z"): 0.7,
        }
        gain = sm120_gains.get((dt, xp), 0.0)
        return _apply_transpose_guard(
            arch=ar,
            dtype=dt,
            pass_kind=pk,
            m=m,
            n=n,
            k=k,
            raw_orientation="standard",
            hot_port_operand="x" if gain > 0.0 else "neutral",
            gemm_gain_pct=gain,
            transpose_needed=False,
            transpose_fused=transpose_fused,
            min_net_gain_pct=min_net_gain_pct,
            out_elem_bytes=out_elem_bytes,
            warning="",
            reason="sm120a_b_lt_hot_port_standard",
        )

    # ------------------------------------------------------------------
    # B300 (sm_103a, 1100 W): BF16 Forward & Backward
    # ------------------------------------------------------------------
    if dt == "bf16":
        if pk == "bwd_dw":
            # dW = dY^T @ X: PyTorch NT places A_lt=X (cold), B_lt=dY (hot).
            # Swapping NT computes dW^T with X on Port B (+8.2%..+9.5%), zero transpose cost in AdamW.
            if xp in ("relu2_90z", "relu2_75z", "structured_2_4", "structured_even_odd", "positive") and dyp == "dense":
                gain = 9.45 if xp == "relu2_90z" else (5.5 if xp in ("structured_2_4", "structured_even_odd") else 4.5)
                if m <= 4096 or n <= 4096:
                    gain = min(gain, 8.2) if xp == "relu2_90z" else gain
                return _apply_transpose_guard(
                    arch=ar,
                    dtype=dt,
                    pass_kind=pk,
                    m=m,
                    n=n,
                    k=k,
                    raw_orientation="swap",
                    hot_port_operand="x",
                    gemm_gain_pct=gain,
                    transpose_needed=False,  # Consumed element-wise as dW^T in optimizer
                    transpose_fused=True,
                    min_net_gain_pct=min_net_gain_pct,
                    out_elem_bytes=out_elem_bytes,
                    warning="",
                    reason="sm103a_bf16_bwd_dw_swap_zero_transpose_adamw",
                )
            if dyp in ("relu2_90z", "relu2_75z", "structured_2_4", "structured_even_odd", "positive"):
                gain = 9.07 if dyp == "relu2_90z" else 4.5
                return _apply_transpose_guard(
                    arch=ar,
                    dtype=dt,
                    pass_kind=pk,
                    m=m,
                    n=n,
                    k=k,
                    raw_orientation="standard",
                    hot_port_operand="dy",
                    gemm_gain_pct=gain,
                    transpose_needed=False,
                    transpose_fused=transpose_fused,
                    min_net_gain_pct=min_net_gain_pct,
                    out_elem_bytes=out_elem_bytes,
                    warning="",
                    reason="sm103a_bf16_bwd_dw_standard_sparse_dy",
                )
            return _apply_transpose_guard(
                arch=ar,
                dtype=dt,
                pass_kind=pk,
                m=m,
                n=n,
                k=k,
                raw_orientation="standard",
                hot_port_operand="neutral",
                gemm_gain_pct=0.0,
                transpose_needed=False,
                transpose_fused=transpose_fused,
                min_net_gain_pct=min_net_gain_pct,
                out_elem_bytes=out_elem_bytes,
                warning="",
                reason="sm103a_bf16_bwd_dw_dense_neutral",
            )

        if pk == "bwd_dx":
            # dX = dY @ W: PyTorch NN puts B_lt=dY (hot); TT swap puts W on Port B (+3.0% for w_bf12).
            if dyp in ("relu2_90z", "relu2_75z", "structured_2_4", "structured_even_odd", "positive"):
                gain = 10.19 if dyp == "relu2_90z" else 5.0
                return _apply_transpose_guard(
                    arch=ar,
                    dtype=dt,
                    pass_kind=pk,
                    m=m,
                    n=n,
                    k=k,
                    raw_orientation="standard",
                    hot_port_operand="dy",
                    gemm_gain_pct=gain,
                    transpose_needed=False,
                    transpose_fused=transpose_fused,
                    min_net_gain_pct=min_net_gain_pct,
                    out_elem_bytes=out_elem_bytes,
                    warning="",
                    reason="sm103a_bf16_bwd_dx_standard_nn_sparse_dy",
                )
            if wp in ("w_bf12", "w_bf13"):
                gain = 3.0 if wp == "w_bf12" else 2.2
                return _apply_transpose_guard(
                    arch=ar,
                    dtype=dt,
                    pass_kind=pk,
                    m=m,
                    n=n,
                    k=k,
                    raw_orientation="swap",
                    hot_port_operand="w",
                    gemm_gain_pct=gain,
                    transpose_needed=True,
                    transpose_fused=transpose_fused,
                    min_net_gain_pct=min_net_gain_pct,
                    out_elem_bytes=out_elem_bytes,
                    warning="",
                    reason="sm103a_bf16_bwd_dx_tt_swap_mantissa_rounded_w",
                )
            return _apply_transpose_guard(
                arch=ar,
                dtype=dt,
                pass_kind=pk,
                m=m,
                n=n,
                k=k,
                raw_orientation="standard",
                hot_port_operand="neutral",
                gemm_gain_pct=0.0,
                transpose_needed=False,
                transpose_fused=transpose_fused,
                min_net_gain_pct=min_net_gain_pct,
                out_elem_bytes=out_elem_bytes,
                warning="",
                reason="sm103a_bf16_bwd_dx_dense_neutral",
            )

        # BF16 Forward (pass_kind == "fwd")
        strong_x_port_b_gains = {
            "relu2_90z": 10.18,
            "structured_2_4": 5.66,
            "structured_even_odd": 5.39,
            "positive": 4.97,
            "relu2_75z": 3.80,
        }
        if xp in strong_x_port_b_gains:
            return _apply_transpose_guard(
                arch=ar,
                dtype=dt,
                pass_kind=pk,
                m=m,
                n=n,
                k=k,
                raw_orientation="standard",
                hot_port_operand="x",
                gemm_gain_pct=strong_x_port_b_gains[xp],
                transpose_needed=False,
                transpose_fused=transpose_fused,
                min_net_gain_pct=min_net_gain_pct,
                out_elem_bytes=out_elem_bytes,
                warning="",
                reason=f"sm103a_bf16_fwd_standard_low_entropy_{xp}",
            )

        if xp in ("swiglu_pruned", "bernoulli_50z"):
            gain = 4.71 if xp == "swiglu_pruned" else 4.24
            return _apply_transpose_guard(
                arch=ar,
                dtype=dt,
                pass_kind=pk,
                m=m,
                n=n,
                k=k,
                raw_orientation="swap",
                hot_port_operand="w",
                gemm_gain_pct=gain,
                transpose_needed=True,
                transpose_fused=transpose_fused,
                min_net_gain_pct=min_net_gain_pct,
                out_elem_bytes=out_elem_bytes,
                warning="",
                reason=f"sm103a_bf16_fwd_swap_exponent_toggle_anomaly_{xp}",
            )

        if wp in ("w_bf12", "w_bf13"):
            gain = 4.6 if wp == "w_bf12" else 3.4
            return _apply_transpose_guard(
                arch=ar,
                dtype=dt,
                pass_kind=pk,
                m=m,
                n=n,
                k=k,
                raw_orientation="swap",
                hot_port_operand="w",
                gemm_gain_pct=gain,
                transpose_needed=True,
                transpose_fused=transpose_fused,
                min_net_gain_pct=min_net_gain_pct,
                out_elem_bytes=out_elem_bytes,
                warning="",
                reason=f"sm103a_bf16_fwd_swap_mantissa_rounded_{wp}",
            )

        return _apply_transpose_guard(
            arch=ar,
            dtype=dt,
            pass_kind=pk,
            m=m,
            n=n,
            k=k,
            raw_orientation="standard",
            hot_port_operand="neutral",
            gemm_gain_pct=0.0,
            transpose_needed=False,
            transpose_fused=transpose_fused,
            min_net_gain_pct=min_net_gain_pct,
            out_elem_bytes=out_elem_bytes,
            warning="",
            reason=f"sm103a_bf16_fwd_standard_{xp}",
        )

    # ------------------------------------------------------------------
    # B300 (sm_103a, 1100 W): FP8 E4M3
    # ------------------------------------------------------------------
    if dt == "fp8":
        if pk == "bwd_dw":
            gain = 18.32 if xp in ("relu2_90z", "relu2_75z") else 0.0
            return _apply_transpose_guard(
                arch=ar,
                dtype=dt,
                pass_kind=pk,
                m=m,
                n=n,
                k=k,
                raw_orientation="standard",
                hot_port_operand="x" if gain > 0.0 else "neutral",
                gemm_gain_pct=gain,
                transpose_needed=False,
                transpose_fused=transpose_fused,
                min_net_gain_pct=min_net_gain_pct,
                out_elem_bytes=out_elem_bytes,
                warning="",
                reason="sm103a_fp8_bwd_dw_standard",
            )

        # Tall-K down-projection double-cold cuBLASLt heuristic (e.g. 4096 x 8192 x 28672).
        is_double_cold_shape = (m <= 4096) and (n <= 8192) and (k >= 24576) and (k >= 3 * n)
        if is_double_cold_shape and xp in ("relu2_90z", "relu2_75z", "structured_2_4", "structured_even_odd"):
            return _apply_transpose_guard(
                arch=ar,
                dtype=dt,
                pass_kind=pk,
                m=m,
                n=n,
                k=k,
                raw_orientation="standard",
                hot_port_operand="double_cold",
                gemm_gain_pct=0.0,
                transpose_needed=False,
                transpose_fused=transpose_fused,
                min_net_gain_pct=min_net_gain_pct,
                out_elem_bytes=out_elem_bytes,
                warning=(
                    "stock cuBLASLt FP8 selects complementary kernels that trap sparse X on the "
                    "cold port in both orientations for tall-K down projections (~23% gap); "
                    "use a custom port-aware tcgen05 kernel"
                ),
                reason="sm103a_fp8_double_cold_cublaslt_trap",
            )

        if xp in ("relu2_90z", "relu2_75z", "structured_2_4", "structured_even_odd", "positive"):
            gain = 18.5 if xp == "relu2_90z" else (16.9 if xp == "relu2_75z" else 10.0)
            return _apply_transpose_guard(
                arch=ar,
                dtype=dt,
                pass_kind=pk,
                m=m,
                n=n,
                k=k,
                raw_orientation="standard",
                hot_port_operand="x",
                gemm_gain_pct=gain,
                transpose_needed=False,
                transpose_fused=transpose_fused,
                min_net_gain_pct=min_net_gain_pct,
                out_elem_bytes=out_elem_bytes,
                warning="",
                reason=f"sm103a_fp8_fwd_standard_{xp}",
            )

        if wp == "w_e4m2":
            return _apply_transpose_guard(
                arch=ar,
                dtype=dt,
                pass_kind=pk,
                m=m,
                n=n,
                k=k,
                raw_orientation="swap",
                hot_port_operand="w",
                gemm_gain_pct=2.1,
                transpose_needed=True,
                transpose_fused=transpose_fused,
                min_net_gain_pct=min_net_gain_pct,
                out_elem_bytes=out_elem_bytes,
                warning="",
                reason="sm103a_fp8_fwd_swap_w_e4m2",
            )

        return _apply_transpose_guard(
            arch=ar,
            dtype=dt,
            pass_kind=pk,
            m=m,
            n=n,
            k=k,
            raw_orientation="standard",
            hot_port_operand="neutral",
            gemm_gain_pct=0.0,
            transpose_needed=False,
            transpose_fused=transpose_fused,
            min_net_gain_pct=min_net_gain_pct,
            out_elem_bytes=out_elem_bytes,
            warning="",
            reason=f"sm103a_fp8_fwd_standard_{xp}",
        )

    # ------------------------------------------------------------------
    # B300 (sm_103a, 1100 W): NVFP4 VEC16_UE4M3 (shape-dependent polarity!)
    # ------------------------------------------------------------------
    if pk == "bwd_dw":
        gain = 11.6 if xp in ("relu2_90z", "relu2_75z") else 0.0
        return _apply_transpose_guard(
            arch=ar,
            dtype=dt,
            pass_kind=pk,
            m=m,
            n=n,
            k=k,
            raw_orientation="standard",
            hot_port_operand="x" if gain > 0.0 else "neutral",
            gemm_gain_pct=gain,
            transpose_needed=False,
            transpose_fused=transpose_fused,
            min_net_gain_pct=min_net_gain_pct,
            out_elem_bytes=out_elem_bytes,
            warning="",
            reason="sm103a_nvfp4_bwd_dw_standard",
        )

    flops = 2.0 * float(m) * float(n) * float(k)
    if flops < _SM103A_NVFP4_UNTHROTTLED_FLOPS:
        return _apply_transpose_guard(
            arch=ar,
            dtype=dt,
            pass_kind=pk,
            m=m,
            n=n,
            k=k,
            raw_orientation="standard",
            hot_port_operand="neutral",
            gemm_gain_pct=0.0,
            transpose_needed=False,
            transpose_fused=transpose_fused,
            min_net_gain_pct=min_net_gain_pct,
            out_elem_bytes=out_elem_bytes,
            warning="small NVFP4 GEMM runs near boost ceiling (<1045 W); orientation delta < 2%",
            reason="sm103a_nvfp4_unthrottled_small_shape",
        )

    sparse_nvfp4_x = xp in ("relu2_90z", "relu2_75z", "relu_50z", "structured_2_4", "structured_even_odd")
    if sparse_nvfp4_x:
        if m <= n:
            # cuBLASLt internal A/B swap puts A_lt on Port B -> Swap(X, W) unlocks +9.7%..+16.4%.
            if xp == "relu2_90z":
                if k >= 20480:
                    gain = 16.4
                elif n >= 16384:
                    gain = 15.1
                elif m == n:
                    gain = 12.8
                else:
                    gain = 9.9
            elif xp == "relu2_75z":
                gain = 11.8 if k >= 20480 else 9.7
            else:
                gain = 9.7 if k >= 20480 else 8.4
            return _apply_transpose_guard(
                arch=ar,
                dtype=dt,
                pass_kind=pk,
                m=m,
                n=n,
                k=k,
                raw_orientation="swap",
                hot_port_operand="x",
                gemm_gain_pct=gain,
                transpose_needed=True,
                transpose_fused=transpose_fused,
                min_net_gain_pct=min_net_gain_pct,
                out_elem_bytes=out_elem_bytes,
                warning="",
                reason="sm103a_nvfp4_m_le_n_swap_a_lt_hot_port",
            )
        # m > n: cuBLASLt flips polarity back to B_lt hot port -> standard wins (+12.9%).
        gain = 12.9 if xp == "relu2_90z" else (9.0 if xp == "relu2_75z" else 7.25)
        return _apply_transpose_guard(
            arch=ar,
            dtype=dt,
            pass_kind=pk,
            m=m,
            n=n,
            k=k,
            raw_orientation="standard",
            hot_port_operand="x",
            gemm_gain_pct=gain,
            transpose_needed=False,
            transpose_fused=transpose_fused,
            min_net_gain_pct=min_net_gain_pct,
            out_elem_bytes=out_elem_bytes,
            warning="",
            reason="sm103a_nvfp4_m_gt_n_polarity_flip_standard",
        )

    return _apply_transpose_guard(
        arch=ar,
        dtype=dt,
        pass_kind=pk,
        m=m,
        n=n,
        k=k,
        raw_orientation="standard",
        hot_port_operand="neutral",
        gemm_gain_pct=0.0,
        transpose_needed=False,
        transpose_fused=transpose_fused,
        min_net_gain_pct=min_net_gain_pct,
        out_elem_bytes=out_elem_bytes,
        warning="",
        reason=f"sm103a_nvfp4_fwd_standard_{xp}",
    )


def resolve_port_orientation(
    dtype: str | torch.dtype,
    m: int,
    n: int,
    k: int,
    x_profile: str = "dense",
    w_profile: str = "dense",
    arch: str | tuple[int, int] | None = None,
    transpose_fused: bool = False,
    pass_kind: str = "fwd",
    *,
    dy_profile: str = "dense",
    min_net_gain_pct: float = 0.5,
    out_elem_bytes: int = 2,
    enabled: bool | None = None,
    env: Mapping[str, str] | None = None,
) -> PortOrientationDecision:
    """Resolve port orientation honoring `VLLM_MOET_PORT_AWARE_GEMM` (default OFF)."""
    is_on = resolve_port_aware_gemm_enabled(enabled, env=env)
    ar = _normalize_arch(arch)
    return choose_port_orientation(
        dtype,
        m,
        n,
        k,
        x_profile=x_profile,
        w_profile=w_profile,
        arch=ar,
        transpose_fused=transpose_fused,
        pass_kind=pass_kind,
        dy_profile=dy_profile,
        min_net_gain_pct=min_net_gain_pct,
        out_elem_bytes=out_elem_bytes,
        enabled=is_on,
    )


def port_aware_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    x_profile: str = "dense",
    w_profile: str = "dense",
    arch: str | tuple[int, int] | None = None,
    transpose_fused: bool = False,
    return_transposed: bool = False,
    min_net_gain_pct: float = 0.5,
    enabled: bool | None = None,
    env: Mapping[str, str] | None = None,
) -> torch.Tensor:
    """Execute `x @ weight.T (+ bias)` using the Blackwell port-aware orientation policy.

    Default is OFF (`VLLM_MOET_PORT_AWARE_GEMM=0`, 100% inert pass-through to `F.linear`).
    When enabled and `use_swap` is selected, computes `Y^T = weight @ x_2d.T` (`A_lt = X, B_lt = W`)
    and returns either `Y^T` (`return_transposed=True`, zero transpose overhead for fused epilogues)
    or contiguous `Y` (`return_transposed=False`).
    """
    if weight.ndim != 2:
        raise ValueError(f"port_aware_linear: weight must be 2D [N, K], got {tuple(weight.shape)}")
    if x.ndim < 2 or x.shape[-1] != weight.shape[1]:
        raise ValueError(
            f"port_aware_linear: incompatible shapes x={tuple(x.shape)} weight={tuple(weight.shape)}"
        )

    is_on = resolve_port_aware_gemm_enabled(enabled, env=env)
    if not is_on or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        y = F.linear(x, weight, bias)
        if return_transposed:
            return y.reshape(-1, weight.shape[0]).transpose(0, 1).contiguous()
        return y

    n, k = int(weight.shape[0]), int(weight.shape[1])
    x_2d = x.reshape(-1, k)
    m = int(x_2d.shape[0])
    resolved_arch = arch
    if resolved_arch is None and x.is_cuda:
        resolved_arch = torch.cuda.get_device_capability(x.device)

    decision = choose_port_orientation(
        "bf16",
        m,
        n,
        k,
        x_profile=x_profile,
        w_profile=w_profile,
        arch=_normalize_arch(resolved_arch),
        transpose_fused=transpose_fused or return_transposed,
        pass_kind="fwd",
        min_net_gain_pct=min_net_gain_pct,
        out_elem_bytes=x.element_size(),
        enabled=True,
    )

    if not decision.use_swap:
        y = F.linear(x, weight, bias)
        if return_transposed:
            return y.reshape(m, n).transpose(0, 1).contiguous()
        return y

    # Swapped orientation: compute Y^T [N, M] = weight [N, K] @ x_2d.T [K, M].
    y_t = F.linear(weight, x_2d)
    if bias is not None:
        y_t = y_t + bias.unsqueeze(1)
    if return_transposed:
        return y_t
    return y_t.transpose(0, 1).contiguous().reshape(*x.shape[:-1], n)


def port_aware_bwd_dw(
    dy: torch.Tensor,
    x: torch.Tensor,
    *,
    x_profile: str = "dense",
    dy_profile: str = "dense",
    arch: str | tuple[int, int] | None = None,
    return_transposed: bool = True,
    enabled: bool | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[torch.Tensor, PortOrientationDecision]:
    """Compute weight gradient `dW = dy.T @ x` (or `dW^T = x.T @ dy` when swapped).

    For FFN down-projections with sparse `x` on `sm_103a`, swapping `NT` to compute `dW^T` places
    sparse `x` on Port B (`+8.2%..+9.5%`) with zero transpose overhead when consumed element-wise
    by fused optimizers. Default OFF (`VLLM_MOET_PORT_AWARE_GEMM=0`).
    """
    if dy.ndim != 2 or x.ndim != 2 or dy.shape[0] != x.shape[0]:
        raise ValueError(f"port_aware_bwd_dw: expected 2D [M, N] and [M, K], got {tuple(dy.shape)}, {tuple(x.shape)}")
    m, n = int(dy.shape[0]), int(dy.shape[1])
    k = int(x.shape[1])
    is_on = resolve_port_aware_gemm_enabled(enabled, env=env)
    resolved_arch = arch
    if resolved_arch is None and x.is_cuda:
        resolved_arch = torch.cuda.get_device_capability(x.device)

    decision = choose_port_orientation(
        "bf16",
        m,
        n,
        k,
        x_profile=x_profile,
        w_profile="dense",
        arch=_normalize_arch(resolved_arch),
        transpose_fused=return_transposed,
        pass_kind="bwd_dw",
        dy_profile=dy_profile,
        enabled=is_on,
    )
    if not decision.use_swap:
        dw = torch.matmul(dy.transpose(0, 1), x)
        return (dw.transpose(0, 1).contiguous() if return_transposed else dw), decision

    dw_t = torch.matmul(x.transpose(0, 1), dy)
    if return_transposed:
        return dw_t, decision
    return dw_t.transpose(0, 1).contiguous(), decision


def run_self_test() -> None:
    """CPU smoke verification covering policy decisions, transpose guard, and numerical parity."""
    # Default OFF is 100% inert.
    d_off = resolve_port_orientation("nvfp4", 4096, 8192, 28672, "relu2_90z", "dense", "sm_103a", env={})
    assert not d_off.enabled and not d_off.use_swap and d_off.orientation == "standard"

    # B300 NVFP4 polarity flip: M <= N swaps; M > N stays standard.
    d_swap = choose_port_orientation("nvfp4", 4096, 8192, 28672, "relu2_90z", "dense", "sm_103a", False, "fwd")
    assert d_swap.use_swap and d_swap.expected_net_gain_pct > 4.0
    d_flip = choose_port_orientation("nvfp4", 8192, 4096, 12288, "relu2_90z", "dense", "sm_103a", False, "fwd")
    assert not d_flip.use_swap and d_flip.orientation == "standard"

    # Standalone transpose guard rejects short-K NVFP4 square swap unless transpose_fused=True.
    d_guard = choose_port_orientation("nvfp4", 8192, 8192, 8192, "relu2_90z", "dense", "sm_103a", False, "fwd")
    assert not d_guard.use_swap and d_guard.reason == "transpose_overhead_exceeds_gemm_gain"
    d_fused = choose_port_orientation("nvfp4", 8192, 8192, 8192, "relu2_90z", "dense", "sm_103a", True, "fwd")
    assert d_fused.use_swap and d_fused.expected_net_gain_pct >= 12.0

    # BF16 exponent-toggle anomaly and backward dW swap.
    d_anom = choose_port_orientation("bf16", 4096, 8192, 28672, "bernoulli_50z", "dense", "sm_103a", False, "fwd")
    assert d_anom.use_swap
    d_dw = choose_port_orientation("bf16", 8192, 8192, 8192, "relu2_90z", "dense", "sm_103a", False, "bwd_dw")
    assert d_dw.use_swap and not d_dw.transpose_needed

    # Numerical parity on CPU BF16.
    g = torch.Generator().manual_seed(17)
    x = torch.randn((32, 128), generator=g, dtype=torch.bfloat16)
    w = torch.randn((64, 128), generator=g, dtype=torch.bfloat16)
    b = torch.randn((64,), generator=g, dtype=torch.bfloat16)
    ref = F.linear(x, w, b)
    out = port_aware_linear(
        x, w, b, x_profile="dense", w_profile="w_bf12", arch="sm_103a", transpose_fused=True, enabled=True
    )
    assert torch.allclose(out, ref, atol=1e-2, rtol=1e-2)
    print("sm103a_port_aware_gemm self-test PASS")


def run_bench_cuda(m: int = 4096, n: int = 8192, k: int = 4096, reps: int = 40, warmup: int = 10) -> None:
    """Verify bit-exact/allclose parity and measure standard vs swapped BF16 linear on CUDA."""
    if not torch.cuda.is_available():
        raise RuntimeError("sm103a_port_aware_gemm --bench-cuda requires a CUDA GPU")
    dev = torch.device("cuda:0")
    name = torch.cuda.get_device_name(dev)
    cap = torch.cuda.get_device_capability(dev)
    torch.backends.cuda.matmul.allow_tf32 = False
    g = torch.Generator(device=dev).manual_seed(2026)
    x = (torch.randn((m, k), device=dev, generator=g, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    w = (torch.randn((n, k), device=dev, generator=g, dtype=torch.float32) * 0.02).to(torch.bfloat16)

    with torch.no_grad():
        y_std = F.linear(x, w)
        y_swap = port_aware_linear(
            x,
            w,
            x_profile="dense",
            w_profile="w_bf12",
            arch="sm_103a",
            transpose_fused=True,
            return_transposed=False,
            enabled=True,
        )
        y_swap_t = port_aware_linear(
            x,
            w,
            x_profile="dense",
            w_profile="w_bf12",
            arch="sm_103a",
            transpose_fused=True,
            return_transposed=True,
            enabled=True,
        )
        torch.cuda.synchronize(dev)

        bit_diffs = int((y_std.view(torch.uint16) != y_swap.view(torch.uint16)).sum().item())
        max_abs = float((y_std.float() - y_swap.float()).abs().max().item())
        t_diffs = int((y_swap.transpose(0, 1).contiguous().view(torch.uint16) != y_swap_t.view(torch.uint16)).sum().item())
        assert t_diffs == 0, f"return_transposed mismatch: {t_diffs}"
        assert torch.allclose(y_std.float(), y_swap.float(), atol=1e-2, rtol=1e-2), (
            f"numerical mismatch: max_abs={max_abs}"
        )

        def _time(fn: Any) -> float:
            for _ in range(warmup):
                fn()
            torch.cuda.synchronize(dev)
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(reps):
                fn()
            ev1.record()
            torch.cuda.synchronize(dev)
            return ev0.elapsed_time(ev1) / float(reps)

        ms_std = _time(lambda: F.linear(x, w))
        ms_swp_fused = _time(lambda: F.linear(w, x))
        ms_swp_tr = _time(lambda: F.linear(w, x).transpose(0, 1).contiguous())
        tf_std = (2.0 * m * n * k) / (ms_std * 1e9)
        tf_swp = (2.0 * m * n * k) / (ms_swp_fused * 1e9)
        print(
            f"Port-Aware BF16 Bench ({name}, SM {cap[0]}.{cap[1]}, {m}x{n}x{k}):\n"
            f"  F.linear standard : {ms_std:.3f} ms ({tf_std:7.2f} TF)\n"
            f"  Swap fused (Y^T)  : {ms_swp_fused:.3f} ms ({tf_swp:7.2f} TF)\n"
            f"  Swap + transpose  : {ms_swp_tr:.3f} ms\n"
            f"  Parity            : bit_diffs={bit_diffs}/{y_std.numel()}, max_abs={max_abs:.3e}, t_diffs={t_diffs}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Opt-in Blackwell port-aware GEMM orientation policy and wrapper."
    )
    parser.add_argument("--self-test", action="store_true", help="Run CPU policy and parity self-test")
    parser.add_argument("--bench-cuda", action="store_true", help="Verify parity and time BF16 standard vs swap on CUDA")
    parser.add_argument("--m", type=int, default=4096)
    parser.add_argument("--n", type=int, default=8192)
    parser.add_argument("--k", type=int, default=4096)
    parser.add_argument("--reps", type=int, default=40)
    args = parser.parse_args(argv)

    if not args.self_test and not args.bench_cuda:
        parser.print_help()
        return 0
    if args.self_test:
        run_self_test()
    if args.bench_cuda:
        run_bench_cuda(m=args.m, n=args.n, k=args.k, reps=args.reps)
    return 0


if __name__ == "__main__":
    sys.exit(main())
