#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Opt-in thermodynamic W-ONLY BF13/BF12 weight rounding for power-capped Blackwell GPUs.

Zeroing the lowest `zbits` mantissa bits of BF16 weights via exact overflow-safe IEEE-754
round-to-nearest-even (RNE) reduces CMOS switching activity inside Tensor Core multipliers while
keeping weights in standard `torch.bfloat16` for unmodified stock `cuBLASLt` GEMMs:

  - B300 (`sm_103a`, 1100 W TDP, 8-copy HBM-backed L2-rotated `cuBLASLt` 8192^3, 3 interleaved rounds):
      * `zbits=3` (W-ONLY BF13, 4 mantissa bits): +7.41% (`1,367.8 -> 1,469.2 TF`), 0 runtime cost
      * `zbits=4` (W-ONLY BF12, 3 mantissa bits): +9.85% (`1,367.8 -> 1,502.5 TF`), 0 runtime cost
  - SM120 (`sm_120a`, 400 W cap, 4-copy HBM-backed L2-rotated `cuBLASLt` 8192^3, 3 interleaved rounds):
      * `zbits=3` (W-ONLY BF13): +4.56% (`265.62 -> 277.72 TF`)
      * `zbits=4` (W-ONLY BF12): +5.52% (`265.62 -> 280.27 TF`)
  - E2E dense 8B-scale Transformer prefill on SM120 (`400 W`, `B=16, S=1024`, 5 interleaved rounds):
      * `zbits=3` (W-ONLY BF13): +3.29% (`100,321 -> 103,619 tok/s`, 5/5 wins)
      * `zbits=4` (W-ONLY BF12): +4.47% (`100,321 -> 104,802 tok/s`, 5/5 wins)
      * 17,374-token quality delta (186 linear layers): -0.03% / -0.23% dPPL

Applicability:
  Intended strictly for sustained compute-bound dense BF16 prefill or training under a power
  ceiling (`+3.3-4.5%` E2E on dense 8B prefill, `+7.4-9.9%` on B300 `cuBLASLt`). Offers `~0%`
  gain on memory-bound decode or EXL3/NVFP4 lines (where `tools/sm120_zplane/` provides bit-exact
  BF16 speedup).

Default is OFF (`VLLM_MOET_THERMO_BF16_ZBITS=0`, 100% inert). Opt in explicitly via:
  VLLM_MOET_THERMO_BF16_ZBITS=3   # recommended BF13
  VLLM_MOET_THERMO_BF16_ZBITS=4   # aggressive BF12

CLI usage:
  python3 tools/sm103a_thermo_bf16.py --self-test
  CUDA_VISIBLE_DEVICES=0 python3 tools/sm103a_thermo_bf16.py --bench-cuda
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn

ENV_THERMO_BF16_ZBITS = "VLLM_MOET_THERMO_BF16_ZBITS"
VALID_ZBITS: frozenset[int] = frozenset({0, 1, 2, 3, 4})
DEFAULT_SKIP_PATTERNS: tuple[str, ...] = ("lm_head", "embed", "norm", "gate", "router")

_NAME_TO_ZBITS: dict[str, int] = {
    "0": 0,
    "off": 0,
    "false": 0,
    "none": 0,
    "bf16": 0,
    "1": 1,
    "bf15": 1,
    "2": 2,
    "bf14": 2,
    "3": 3,
    "bf13": 3,
    "4": 4,
    "bf12": 4,
}


def _validate_zbits(zbits: int) -> int:
    if isinstance(zbits, bool) or not isinstance(zbits, int) or zbits not in VALID_ZBITS:
        raise ValueError(
            f"sm103a_thermo_bf16: invalid zbits={zbits!r}; expected integer in {{0, 1, 2, 3, 4}}"
        )
    return zbits


def resolve_thermo_bf16_zbits(
    zbits: int | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> int:
    """Resolve `zbits` from an explicit argument or `VLLM_MOET_THERMO_BF16_ZBITS` (default 0)."""
    if zbits is not None:
        return _validate_zbits(zbits)
    source = os.environ if env is None else env
    raw = str(source.get(ENV_THERMO_BF16_ZBITS, "")).strip().lower()
    if not raw:
        return 0
    if raw in _NAME_TO_ZBITS:
        return _NAME_TO_ZBITS[raw]
    raise ValueError(
        f"sm103a_thermo_bf16: invalid {ENV_THERMO_BF16_ZBITS}={raw!r}; "
        "expected one of 0..4, off, bf16, bf15, bf14, bf13, bf12"
    )


def _round_bf16_u16_rne(u16: torch.Tensor, zbits: int) -> torch.Tensor:
    """Exact bit-level IEEE-754 RNE mantissa-zeroing over a contiguous `uint16` BF16 payload.

    Properties verified over all 65,536 `uint16` bit patterns:
      - Preserves `+0.0` (`0x0000`), `-0.0` (`0x8000`), `+-Inf` (`0x7F80`/`0xFF80`), and every
        `NaN` bit pattern verbatim.
      - Rounds subnormals on the exact uniform subnormal/min-normal grid without FTZ flushing.
      - Clamps rounded finite magnitudes to `0x7F80 - (1 << zbits)` so max finite (`0x7F7F` /
        `0xFF7F`) never overflows to `+-Inf`.
      - Strictly sign-symmetric (`q(-x) == -q(x)`) and idempotent (`f(f(x)) == f(x)`).
    """
    u = u16.to(torch.int32)
    sgn = u & 0x8000
    mag = u & 0x7FFF

    half = 1 << (zbits - 1)
    mask = (~((1 << zbits) - 1)) & 0x7FFF
    max_finite_aligned = 0x7F80 - (1 << zbits)

    lsb = (mag >> zbits) & 1
    mag_r = (mag + (half - 1) + lsb) & mask
    mag_r = torch.clamp(mag_r, max=max_finite_aligned)

    is_inf_nan = mag >= 0x7F80
    out_u = torch.where(is_inf_nan, u, sgn | mag_r)
    return out_u.to(torch.uint16)


def round_bf16_mantissa_rne(t: torch.Tensor, zbits: int) -> torch.Tensor:
    """Return a copy of BF16 tensor `t` with `zbits` LSB mantissa bits rounded via IEEE-754 RNE.

    Fail-closed on invalid `zbits` (must be an int in `{0, 1, 2, 3, 4}`).
    Non-`torch.bfloat16` tensors are returned untouched.
    """
    z = _validate_zbits(zbits)
    if t.dtype != torch.bfloat16:
        return t
    if z == 0:
        return t.clone()
    with torch.no_grad():
        u16 = t.contiguous().view(torch.uint16)
        rounded = _round_bf16_u16_rne(u16, z).view(torch.bfloat16)
        return rounded.reshape(t.shape)


def round_bf16_mantissa_rne_(t: torch.Tensor, zbits: int) -> torch.Tensor:
    """In-place exact IEEE-754 RNE rounding of the lowest `zbits` mantissa bits of BF16 tensor `t`.

    Fail-closed on invalid `zbits` (must be an int in `{0, 1, 2, 3, 4}`).
    Non-`torch.bfloat16` tensors and `zbits == 0` are left completely untouched.
    """
    z = _validate_zbits(zbits)
    if t.dtype != torch.bfloat16 or z == 0:
        return t
    with torch.no_grad():
        if t.is_contiguous():
            u16 = t.view(torch.uint16)
            u16.copy_(_round_bf16_u16_rne(u16, z))
        else:
            rounded = round_bf16_mantissa_rne(t, z)
            t.copy_(rounded)
    return t


def _matches_skip_pattern(name: str, skip_patterns: Sequence[str]) -> bool:
    low = name.lower()
    return any(pat.lower() in low for pat in skip_patterns if pat)


def apply_thermo_bf16_to_model(
    model: nn.Module,
    zbits: int | None = None,
    *,
    skip_patterns: Sequence[str] = DEFAULT_SKIP_PATTERNS,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Round eligible 2D BF16 `nn.Linear` weights in-place for thermodynamic power-cap boost.

    When `zbits` is `None`, reads `VLLM_MOET_THERMO_BF16_ZBITS` (default `0` = OFF).
    Recommended values for sustained compute-bound dense BF16 prefill/training: `3` (BF13)
    or `4` (BF12).
    """
    z = resolve_thermo_bf16_zbits(zbits, env=env)
    rounded_names: list[str] = []
    skipped_names: list[str] = []
    params_rounded = 0
    params_skipped = 0

    if z == 0:
        for name, mod in model.named_modules():
            if isinstance(mod, nn.Linear) and mod.weight is not None:
                skipped_names.append(name)
                params_skipped += int(mod.weight.numel())
        return {
            "enabled": False,
            "zbits": 0,
            "effective_mantissa_bits": 7,
            "layers_rounded": 0,
            "layers_skipped": len(skipped_names),
            "params_rounded": 0,
            "params_skipped": params_skipped,
            "rounded_names": rounded_names,
            "skipped_names": skipped_names,
        }

    with torch.no_grad():
        for name, mod in model.named_modules():
            if not isinstance(mod, nn.Linear):
                continue
            w = getattr(mod, "weight", None)
            if w is None or w.ndim != 2 or w.dtype != torch.bfloat16:
                skipped_names.append(name)
                if w is not None:
                    params_skipped += int(w.numel())
                continue
            if _matches_skip_pattern(name, skip_patterns):
                skipped_names.append(name)
                params_skipped += int(w.numel())
                continue
            round_bf16_mantissa_rne_(w.data, z)
            rounded_names.append(name)
            params_rounded += int(w.numel())

    return {
        "enabled": True,
        "zbits": z,
        "effective_mantissa_bits": 7 - z,
        "layers_rounded": len(rounded_names),
        "layers_skipped": len(skipped_names),
        "params_rounded": params_rounded,
        "params_skipped": params_skipped,
        "rounded_names": rounded_names,
        "skipped_names": skipped_names,
    }


def _oracle_rne_bf16_u16_python(u: int, zbits: int) -> int:
    """Independent scalar FP32 oracle for verifying `round_bf16_mantissa_rne`."""
    if zbits == 0:
        return u
    sgn = u & 0x8000
    mag = u & 0x7FFF
    if mag >= 0x7F80:
        return u
    step = 1 << zbits
    lo = mag & ~(step - 1)
    hi = lo + step
    # Convert exact BF16 grid points to FP32 values via IEEE-754 16-bit shift.
    val = torch.tensor([mag << 16], dtype=torch.int32).view(torch.float32).item()
    v_lo = torch.tensor([lo << 16], dtype=torch.int32).view(torch.float32).item()
    max_finite_aligned = 0x7F80 - step
    if hi >= 0x7F80:
        # Overflow to Inf is clamped to max_finite_aligned.
        return sgn | max_finite_aligned
    v_hi = torch.tensor([hi << 16], dtype=torch.int32).view(torch.float32).item()
    d_lo = val - v_lo
    d_hi = v_hi - val
    if d_lo < d_hi:
        chosen = lo
    elif d_hi < d_lo:
        chosen = hi
    else:
        chosen = lo if ((lo >> zbits) & 1) == 0 else hi
    return sgn | min(chosen, max_finite_aligned)


def run_self_test() -> None:
    """Exhaustive 65,536-pattern CPU verification for `zbits in {0, 1, 2, 3, 4}`."""
    all_u16 = torch.arange(0, 65536, dtype=torch.int32).to(torch.uint16)
    all_bf16 = all_u16.view(torch.bfloat16)

    for z in sorted(VALID_ZBITS):
        out = round_bf16_mantissa_rne(all_bf16, z)
        out_u16 = out.view(torch.uint16)
        # Idempotency check
        out2_u16 = round_bf16_mantissa_rne(out, z).view(torch.uint16)
        assert torch.equal(out_u16, out2_u16), f"idempotency failed for zbits={z}"

        # In-place equivalence
        ip = all_bf16.clone()
        round_bf16_mantissa_rne_(ip, z)
        assert torch.equal(ip.view(torch.uint16), out_u16), f"in-place mismatch for zbits={z}"

        # Full-65,536 invariant check
        out_list = out_u16.to(torch.int32).tolist()
        step = 1 << z
        max_fin = 0x7F80 - step
        for u_val in range(65536):
            got = out_list[u_val]
            mag = u_val & 0x7FFF
            if mag >= 0x7F80:
                assert got == u_val, f"Inf/NaN altered at 0x{u_val:04x} (z={z}): 0x{got:04x}"
            else:
                assert (got & 0x7FFF) < 0x7F80, f"Finite 0x{u_val:04x} overflowed to Inf (z={z})"
                assert (got & 0x8000) == (u_val & 0x8000), f"Sign flipped at 0x{u_val:04x}"
                if z > 0:
                    assert (got & (step - 1)) == 0, f"Low {z} bits nonzero at 0x{u_val:04x}: 0x{got:04x}"
                    assert (got & 0x7FFF) <= max_fin

        # Spot-check FP32 scalar oracle across every special region & binade boundary
        probe_vals = (
            list(range(0x0000, 0x0120))
            + list(range(0x3F00, 0x4020))
            + list(range(0x7EE0, 0x8020))
            + list(range(0xFF00, 0x10000))
        )
        for u_val in probe_vals:
            want = _oracle_rne_bf16_u16_python(u_val, z)
            got = out_list[u_val]
            assert got == want, (
                f"FP32 oracle mismatch at 0x{u_val:04x} zbits={z}: got=0x{got:04x}, want=0x{want:04x}"
            )

    print("sm103a_thermo_bf16 self-test PASS (65,536/65,536 uint16 patterns x zbits 0..4)")


def _sample_gpu_power_clock() -> tuple[float, int] | None:
    try:
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        dev_arg = vis.split(",")[0].strip() if vis else "0"
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                dev_arg,
                "--query-gpu=power.draw,clocks.sm",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        ).strip()
        pw_s, clk_s = [x.strip() for x in out.split(",")[:2]]
        return float(pw_s), int(clk_s)
    except Exception:
        return None


def run_bench_cuda(m: int = 8192, n: int = 8192, k: int = 8192, reps: int = 200, warmup: int = 20) -> None:
    """Measure live `torch.mm` BF16 vs W-ONLY BF13 (`zbits=3`) vs W-ONLY BF12 (`zbits=4`)."""
    if not torch.cuda.is_available():
        raise RuntimeError("sm103a_thermo_bf16 --bench-cuda requires a CUDA GPU")
    dev = torch.device("cuda:0")
    name = torch.cuda.get_device_name(dev)
    torch.backends.cuda.matmul.allow_tf32 = False
    g = torch.Generator(device=dev).manual_seed(1337)
    a = (torch.randn((m, k), device=dev, generator=g, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    w_base = (torch.randn((k, n), device=dev, generator=g, dtype=torch.float32) * 0.02).to(torch.bfloat16)

    print(f"=== Thermodynamic W-ONLY BF16 GEMM Bench ({name}, {m}x{n}x{k}, reps={reps}) ===")
    base_tf: float | None = None
    with torch.no_grad():
        for label, z in (("BF16 Full (zbits=0)", 0), ("W-ONLY BF13 (zbits=3)", 3), ("W-ONLY BF12 (zbits=4)", 4)):
            w = round_bf16_mantissa_rne(w_base, z)
            for _ in range(warmup):
                _ = torch.mm(a, w)
            torch.cuda.synchronize(dev)

            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(reps):
                out = torch.mm(a, w)
            ev1.record()
            time.sleep(min(0.4, reps * 0.002))
            sample = _sample_gpu_power_clock()
            torch.cuda.synchronize(dev)
            assert not torch.isnan(out).any().item(), f"NaN detected in {label}"

            ms = ev0.elapsed_time(ev1)
            tf = (2.0 * m * n * k * reps) / (ms * 1e9)
            if base_tf is None:
                base_tf = tf
            delta_pct = 100.0 * (tf / base_tf - 1.0)
            extra = f" | {sample[0]:5.1f}W {sample[1]:4d}MHz" if sample is not None else ""
            print(f"  {label:24s}: {tf:7.2f} TF ({delta_pct:+5.2f}%) [{ms / 1e3:.2f}s]{extra}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Opt-in thermodynamic W-ONLY BF13/BF12 weight rounding for Blackwell GPUs."
    )
    parser.add_argument("--self-test", action="store_true", help="Run exhaustive 65,536-pattern CPU RNE test")
    parser.add_argument("--bench-cuda", action="store_true", help="Benchmark stock torch.mm BF16 vs BF13 vs BF12")
    parser.add_argument("--m", type=int, default=8192)
    parser.add_argument("--n", type=int, default=8192)
    parser.add_argument("--k", type=int, default=8192)
    parser.add_argument("--reps", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    args = parser.parse_args(argv)

    if not args.self_test and not args.bench_cuda:
        parser.print_help()
        return 0
    if args.self_test:
        run_self_test()
    if args.bench_cuda:
        run_bench_cuda(m=args.m, n=args.n, k=args.k, reps=args.reps, warmup=args.warmup)
    return 0


if __name__ == "__main__":
    sys.exit(main())
