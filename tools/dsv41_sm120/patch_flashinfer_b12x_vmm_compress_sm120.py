#!/usr/bin/env python3
"""Opt-in Blackwell sm_120 Hardware GDDR7 Compression (`CU_MEM_ALLOCATION_COMP_GENERIC = 1`)
for b12x W4A8 MoE UE8M0 expert weight scales (`w13_sfb`, `w2_sfb`).

In DeepSeek-V4.1-Flash (TP=4), `w13_sfb` (70.78 MB/layer) and `w2_sfb` (35.39 MB/layer) total
4.05 GiB/rank of UE8M0 block scales with entropy 0.87-1.00 bits/byte (94-97 % of 128-byte
cachelines have max-min <= 1; 100 % <= 3). Re-homing ONLY `w13_sfb` and `w2_sfb` once at
model load time into VMM `COMP_GENERIC = 1` via a GPU SM kernel (`to_compressible_d2d`, so
the L2-ROP compressor engages — PCIe HtoD yields 1.000x):
  - Dense FP4 weights (`w13_rp`, `w2_rp`) stay on default PyTorch (1.000x neutral, zero VMM churn)
  - 100 % bit-exact, 100 % CUDA Graph safe (fixed VAs), 0 % IPC/P2P breakage (device-private),
    ~0 MiB net extra VRAM (original scale tensors freed immediately by b12x `_release_source_parameters`).

Hook point: `flashinfer/experimental/b12x/moe/fused_moe/_impl.py`, right before
`return _PreparedW4A8Weights(...)`.

Runtime switch:
  VLLM_MOET_VMM_COMPRESS=1     default 0 (off; zero runtime overhead when off).

Usage: python3 patch_flashinfer_b12x_vmm_compress_sm120.py [--root FLASHINFER_DIR] [--check]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

DEFAULT_ROOT = Path("/usr/local/lib/python3.12/dist-packages/flashinfer")
REL = "experimental/b12x/moe/fused_moe/_impl.py"
MARKER = "[vllm-moet] sm_120 VMM GDDR7 compression on b12x UE8M0 scales"

HELPER_ANCHOR = "@dataclass(frozen=True, kw_only=True)\nclass _PreparedW4A8Weights:\n"
HELPERS = '''# {marker} (tools/dsv41_sm120/patch_flashinfer_b12x_vmm_compress_sm120.py)
_MOET_VMM_COMP_MOD = None
_MOET_VMM_COMP_STATS = {{
    "layers": 0,
    "tensors": 0,
    "req_bytes": 0,
    "elapsed_ms": 0.0,
    "logged_init": False,
}}


def _moet_vmm_compress_sfb_pair(w13_sfb: torch.Tensor, w2_sfb: torch.Tensor):
    """Opt-in (`VLLM_MOET_VMM_COMPRESS=1`, default 0): re-home W4A8 UE8M0 scales into SM120 VMM COMP_GENERIC=1."""
    global _MOET_VMM_COMP_MOD
    import os
    import sys
    import time

    if os.environ.get("VLLM_MOET_VMM_COMPRESS", "0").strip().lower() not in ("1", "true", "yes", "on"):
        return w13_sfb, w2_sfb
    if not (torch.cuda.is_available() and torch.cuda.get_device_capability(w13_sfb.device)[0] == 12):
        return w13_sfb, w2_sfb
    e8m0_dtype = getattr(torch, "float8_e8m0fnu", None)
    for _t in (w13_sfb, w2_sfb):
        if _t.dtype.is_floating_point and _t.dtype != e8m0_dtype:
            return w13_sfb, w2_sfb
    dev_idx = w13_sfb.device.index if w13_sfb.device.index is not None else torch.cuda.current_device()
    if _MOET_VMM_COMP_MOD is None:
        _MOET_VMM_COMP_MOD = False
        l2_dir = os.environ.get("VLLM_MOET_MOE_L2_DIR", "/opt/vllm-moet/dsv41_sm120/moe_l2")
        if l2_dir not in sys.path:
            sys.path.insert(0, l2_dir)
        try:
            import vmm_compress_sm120 as _vmm

            caps = _vmm.query_compression_support(dev_idx)
            if caps.get("generic_compression_supported") == 1:
                _MOET_VMM_COMP_MOD = _vmm
                so_path = _vmm._ensure_alloc_so()
                print(
                    f"[vllm-moet sm120 vmm_comp, dev {{dev_idx}}] active: "
                    f"VLLM_MOET_VMM_COMPRESS=1 generic_compression_supported=1 so={{so_path}}",
                    file=sys.stderr,
                    flush=True,
                )
            else:
                print(
                    f"[vllm-moet sm120 vmm_comp, dev {{dev_idx}}] WARNING: "
                    f"generic_compression_supported={{caps.get('generic_compression_supported')}}, staying uncompressed",
                    file=sys.stderr,
                    flush=True,
                )
        except Exception as exc:  # noqa: BLE001
            _MOET_VMM_COMP_MOD = False
            print(
                f"[vllm-moet sm120 vmm_comp, dev {{dev_idx}}] WARNING: init failed ({{exc!r}}), staying uncompressed",
                file=sys.stderr,
                flush=True,
            )
    vmm = _MOET_VMM_COMP_MOD
    if not vmm:
        return w13_sfb, w2_sfb
    try:
        # Only re-home tensors >= 2 MiB (one SM120 VMM granule) via GPU SM write so L2-ROP engages
        min_bytes = 2 * 1024 * 1024
        st = _MOET_VMM_COMP_STATS
        t0 = time.perf_counter()
        converted = 0
        req_b = 0
        if w13_sfb.is_cuda and w13_sfb.nbytes >= min_bytes:
            w13_sfb = vmm.to_compressible_d2d(w13_sfb, compress=True, via_sm_kernel=True, require_grant=True)
            converted += 1
            req_b += w13_sfb.nbytes
        if w2_sfb.is_cuda and w2_sfb.nbytes >= min_bytes:
            w2_sfb = vmm.to_compressible_d2d(w2_sfb, compress=True, via_sm_kernel=True, require_grant=True)
            converted += 1
            req_b += w2_sfb.nbytes
        if converted > 0:
            torch.cuda.synchronize(dev_idx)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            st["layers"] += 1
            st["tensors"] += converted
            st["req_bytes"] += req_b
            st["elapsed_ms"] += dt_ms
            if st["layers"] % 8 == 0:
                torch.cuda.empty_cache()
            if st["layers"] in (1, 10, 20, 30, 40, 43) or st["layers"] >= 40:
                ps = vmm.vmm_pool_stats(dev_idx)
                print(
                    f"[vllm-moet sm120 vmm_comp, dev {{dev_idx}}] layer={{st['layers']}} "
                    f"tensors={{st['tensors']}} req={{st['req_bytes'] / (1024**2):.1f}}MiB "
                    f"vmm_active={{ps['active_bytes'] / (1024**2):.1f}}MiB "
                    f"grants={{ps['total_grants']}} non_grants={{ps['total_non_grants']}} "
                    f"cum_ms={{st['elapsed_ms']:.1f}}",
                    file=sys.stderr,
                    flush=True,
                )
    except Exception as exc:  # noqa: BLE001
        print(
            f"[vllm-moet sm120 vmm_comp, dev {{dev_idx}}] WARNING: layer re-home failed ({{exc!r}}), falling back",
            file=sys.stderr,
            flush=True,
        )
    return w13_sfb, w2_sfb


'''

RET_OLD = (
    "    return _PreparedW4A8Weights(\n"
    "        w13_rp=w13_rp,\n"
    "        w13_sfb=w13_sfb,\n"
    "        w2_rp=w2_rp,\n"
    "        w2_sfb=w2_sfb,\n"
)
RET_NEW = (
    f"    w13_sfb, w2_sfb = _moet_vmm_compress_sfb_pair(w13_sfb, w2_sfb)  # {MARKER}\n"
    + RET_OLD
)


def patch(src: str) -> str:
    if MARKER in src:
        return src
    for what, anchor in (("class _PreparedW4A8Weights", HELPER_ANCHOR), ("return _PreparedW4A8Weights", RET_OLD)):
        n = src.count(anchor)
        if n != 1:
            raise SystemExit(f"_impl.py: {what} anchor found {n} times (expected 1)")
    src = src.replace(HELPER_ANCHOR, HELPERS.format(marker=MARKER) + HELPER_ANCHOR, 1)
    return src.replace(RET_OLD, RET_NEW, 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="flashinfer package dir")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    path = a.root / REL
    src = path.read_text()
    if MARKER in src:
        print(f"{path}: already patched")
        return 0
    out = patch(src)
    compile(out, str(path), "exec")
    if a.check:
        print(f"{path}: patch applies cleanly (not written)")
        return 0
    path.write_text(out)
    print(f"{path}: patched ({MARKER})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
