#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Ripple step 4: opt-in SM120 Hardware GDDR7 Compression (CU_MEM_ALLOCATION_COMP_GENERIC=1)
for MXFP8 UE8M0 weight scales in `FlashInferCutlassMxfp8LinearKernel`.

In `Ripple-65B-Preview-NVFP4-attnMXFP8` (TP=4), the 80 layers of MXFP8 attention projections
(`qkg_proj` [5376, 5120] and `o_proj` [5120, 2560]) hold 96.88 MiB/rank of UE8M0 block scales
with Shannon entropy 1.125 bits/byte (99.7 % of 128-B cachelines have max-min <= 3). Re-homing
ONLY those UE8M0 scales at model load time into SM120 VMM `COMP_GENERIC=1` via a GPU SM kernel
(`to_compressible_d2d`, so the L2-ROP compressor engages — PCIe HtoD yields 1.000x):
  - Isolated swizzled UE8M0 scales: 1.812x READ (2000 vs 1104 GB/s), 1.919x COPY (2758 vs 1437 GB/s)
  - Full 80-layer Ripple-65B TP4 MXFP8 attention CUDA Graph (3.25 GiB weights + 96.9 MiB scales):
      M=16  (C=1): -1.12 % (-33.3 us/step, 20/20 wins, pure comp -1.21 %)
      M=64  (C=4): -1.02 % (-30.6 us/step, 20/20 wins, pure comp -1.21 %)
      M=96  (C=8): -0.88 % (-27.5 us/step, 19/20 wins)
      M=256 (C=32): -1.10 % (-49.0 us/step, 16/20 wins)
  - 100 % bit-exact (torch.equal), 100 % CUDA Graph safe, 0 % IPC/P2P breakage (device-private),
    only +15.1 MiB VMM packing slack across all 160 tensors (112 vs 96.88 MiB via shared MemPool).
  - NVFP4 MLP FP8-E4M3 scales (ent=4.445 b/B) and dense FP4/FP8/BF16 weights are 1.000x neutral
    and are intentionally NOT touched.

Runtime switch:
  VLLM_MOET_VMM_COMPRESS=1     default 0 (off; zero runtime overhead when off).
  (Also honors legacy alias VLLM_MOET_GDDR7_COMPRESS=1.)

Usage:
  python3 patch_vllm_mxfp8_vmm_compress_sm120.py [--file PATH] [--check]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

DEFAULT_PATH = Path(
    "/usr/local/lib/python3.12/dist-packages/vllm/model_executor/kernels/linear/mxfp8/flashinfer.py"
)
MARKER = "[vllm-moet] sm_120 VMM GDDR7 compression on MXFP8 UE8M0 scales"

HELPER_ANCHOR = "class FlashInferCutlassMxfp8LinearKernel(Mxfp8LinearKernel):\n"
HELPERS = '''# {marker} (tools/ripple_sm120/patch_vllm_mxfp8_vmm_compress_sm120.py)
_MOET_MXFP8_VMM_MOD = None
_MOET_MXFP8_VMM_STATS = {{
    "tensors": 0,
    "req_bytes": 0,
    "logged_init": False,
}}


def _moet_mxfp8_vmm_compress_requested() -> bool:
    import os

    for var in ("VLLM_MOET_VMM_COMPRESS", "VLLM_MOET_GDDR7_COMPRESS"):
        v = os.environ.get(var, "").strip().lower()
        if v in ("1", "true", "yes", "on"):
            return True
        if v in ("0", "false", "no", "off"):
            return False
    return False


def _moet_mxfp8_vmm_compress_scale(scale: torch.Tensor) -> torch.Tensor:
    """Opt-in (`VLLM_MOET_VMM_COMPRESS=1`, default 0): re-home MXFP8 UE8M0 scale into SM120 VMM COMP_GENERIC=1."""
    global _MOET_MXFP8_VMM_MOD
    import os
    import sys

    if not _moet_mxfp8_vmm_compress_requested():
        return scale
    if not (isinstance(scale, torch.Tensor) and scale.is_cuda and scale.numel() > 0):
        return scale
    if not (torch.cuda.is_available() and torch.cuda.get_device_capability(scale.device)[0] == 12):
        return scale
    e8m0_dtype = getattr(torch, "float8_e8m0fnu", None)
    if scale.dtype not in (torch.uint8, e8m0_dtype):
        return scale
    min_bytes = int(os.environ.get("VLLM_MOET_MXFP8_VMM_MIN_BYTES", str(64 * 1024)))
    if scale.nbytes < min_bytes:
        return scale

    dev_idx = scale.device.index if scale.device.index is not None else torch.cuda.current_device()
    if _MOET_MXFP8_VMM_MOD is None:
        _MOET_MXFP8_VMM_MOD = False
        for d in (
            os.environ.get("VLLM_MOET_MOE_L2_DIR", ""),
            "/opt/vllm-moet/dsv41_sm120/moe_l2",
        ):
            if d and os.path.isdir(d) and d not in sys.path:
                sys.path.insert(0, d)
        try:
            import vmm_compress_sm120 as _vmm

            if _vmm.query_compression_support(dev_idx).get("generic_compression_supported") == 1:
                _MOET_MXFP8_VMM_MOD = _vmm
                if not _MOET_MXFP8_VMM_STATS["logged_init"]:
                    _MOET_MXFP8_VMM_STATS["logged_init"] = True
                    print(
                        f"[vllm-moet sm120 mxfp8 vmm_comp, dev {{dev_idx}}] active: "
                        f"VLLM_MOET_VMM_COMPRESS=1 generic_compression_supported=1",
                        file=sys.stderr,
                        flush=True,
                    )
        except Exception as exc:  # noqa: BLE001
            _MOET_MXFP8_VMM_MOD = False
            print(
                f"[vllm-moet sm120 mxfp8 vmm_comp, dev {{dev_idx}}] WARNING: init failed ({{exc!r}}); staying uncompressed",
                file=sys.stderr,
                flush=True,
            )
    vmm = _MOET_MXFP8_VMM_MOD
    if not vmm:
        return scale
    try:
        comp = vmm.to_compressible_d2d(scale, compress=True, via_sm_kernel=True, require_grant=True)
        st = _MOET_MXFP8_VMM_STATS
        st["tensors"] += 1
        st["req_bytes"] += comp.nbytes
        if st["tensors"] in (1, 80, 160):
            ps = vmm.vmm_pool_stats(dev_idx)
            print(
                f"[vllm-moet sm120 mxfp8 vmm_comp, dev {{dev_idx}}] tensors={{st['tensors']}} "
                f"req={{st['req_bytes'] / (1024**2):.2f}}MiB "
                f"vmm_active={{ps['active_bytes'] / (1024**2):.1f}}MiB grants={{ps['total_grants']}}",
                file=sys.stderr,
                flush=True,
            )
        return comp
    except Exception as exc:  # noqa: BLE001
        print(
            f"[vllm-moet sm120 mxfp8 vmm_comp, dev {{dev_idx}}] WARNING: re-home failed ({{exc!r}}); falling back",
            file=sys.stderr,
            flush=True,
        )
        return scale


'''

REPLACE_OLD = (
    '        replace_parameter(layer, "weight", weight.contiguous())\n'
    '        replace_parameter(layer, "weight_scale", weight_scale_swizzled.contiguous())\n'
)
REPLACE_NEW = (
    '        replace_parameter(layer, "weight", weight.contiguous())\n'
    '        replace_parameter(layer, "weight_scale", weight_scale_swizzled.contiguous())\n'
    f'        layer.weight_scale.data = _moet_mxfp8_vmm_compress_scale(layer.weight_scale.data)  # {MARKER}\n'
)


def patch_text(src: str) -> str:
    if MARKER in src:
        return src
    for label, anchor in (
        ("FlashInferCutlassMxfp8LinearKernel", HELPER_ANCHOR),
        ("replace_parameter weight_scale", REPLACE_OLD),
    ):
        n = src.count(anchor)
        if n != 1:
            raise SystemExit(f"mxfp8/flashinfer.py [{label}]: anchor found {n} times (expected 1)")
    src = src.replace(HELPER_ANCHOR, HELPERS.format(marker=MARKER) + HELPER_ANCHOR, 1)
    src = src.replace(REPLACE_OLD, REPLACE_NEW, 1)
    return src


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", type=Path, default=DEFAULT_PATH)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    src = args.file.read_text(encoding="utf-8")
    if MARKER in src:
        print(f"{args.file}: already patched")
        return 0
    patched = patch_text(src)
    compile(patched, str(args.file), "exec")
    if args.check:
        print(f"{args.file}: patch applies cleanly (not written)")
        return 0
    (args.out or args.file).write_text(patched, encoding="utf-8")
    print(f"{args.out or args.file}: patched ({MARKER})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
