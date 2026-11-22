#!/usr/bin/env python3
"""The trellis KV row for Kimi-K3.1-Pro, everything that can be checked without a GPU:

  1. k31_kv_t4.py's own checks (E4M3 codec, row layout, windows and scales against trellis-kv's engine decode);
  2. the kernel's expansion code (k31_t4_expand.cuh), built by the host compiler (k31_t4_host.cpp), against the numpy
     reference: rows encoded from Gaussian latents and rows of random bytes with every kind of fp16 scale, byte for byte;
  3. with torch and a CUDA toolchain at hand: pack_rows against the reference, and the GPU extension compiled and linked
     for sm_120 (nothing is launched).

    python3 test_k31_t4_host.py --trellis-kv DIR --build DIR [--rows 512] [--no-ext]

Exit code 0 = every step passed. What this cannot show: the GPU's execution of the same source (k31_kv_t4_torch.py
--gpu-check does, on a card).
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import k31_kv_t4 as T4  # noqa: E402


def host_expand(build: str, rows: np.ndarray) -> np.ndarray:
    src, dst = os.path.join(build, "rows.bin"), os.path.join(build, "records.bin")
    rows.tofile(src)
    out = subprocess.run([os.path.join(build, "k31_t4_host"), src, dst], capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f"k31_t4_host failed: {out.stdout} {out.stderr}")
    return np.fromfile(dst, dtype=np.uint8).reshape(rows.shape[0], T4.FP8_SMEM_BYTES)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trellis-kv", default=os.environ.get("TRELLIS_KV_DIR"))
    ap.add_argument("--build", required=True, help="a directory for the generated header and the binaries")
    ap.add_argument("--rows", type=int, default=512)
    ap.add_argument("--no-ext", action="store_true", help="skip the torch / nvcc step")
    args = ap.parse_args()
    R = T4.trellis_kv(args.trellis_kv)
    os.makedirs(args.build, exist_ok=True)
    ok = True

    print("1. the reference's own checks", flush=True)
    ok &= T4.selftest(R, args.rows)

    print("2. the kernel's expansion code built for the host", flush=True)
    cb = R.load_codebook(T4.CODEBOOK, T4.L_BITS)
    table, shift = T4.e4m3_table(cb)
    T4.emit_header(os.path.join(args.build, "k31_t4_table.h"), table, shift, T4.CODEBOOK)
    cxx = shutil.which("g++") or shutil.which("c++")
    if cxx is None:
        print("  FAIL no host C++ compiler")
        return 1
    cmd = [cxx, "-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror", f"-I{args.build}", f"-I{_HERE}",
           os.path.join(_HERE, "k31_t4_host.cpp"), "-o", os.path.join(args.build, "k31_t4_host")]
    built = subprocess.run(cmd, capture_output=True, text=True)
    if built.returncode != 0:
        print(f"  FAIL the host build: {built.stderr[-2000:]}")
        return 1
    rng = np.random.default_rng(20261122)
    latent = (rng.normal(size=(args.rows, T4.D_LATENT)) * rng.uniform(0.05, 4.0, size=(args.rows, 1))).astype(np.float32)
    rope = rng.integers(0, 1 << 16, size=(args.rows, T4.D_ROPE), dtype=np.uint16)
    encoded = T4.encode_rows(R, latent, rope, T4.table_codebook(cb))
    n_rand = 8192
    random_rows = rng.integers(0, 256, size=(n_rand, T4.ROW_BYTES), dtype=np.uint8)
    # scales: every class of finite fp16 (zero, subnormal, normal, the largest), random otherwise; and infinity
    scales = rng.integers(0, 0x7C00, size=(n_rand, T4.N_VEC), dtype=np.uint16)
    scales[:8, 0] = [0x0000, 0x0001, 0x03FF, 0x0400, 0x3C00, 0x7BFF, 0x7C00, 0x8000]
    scales[:8, 1] = [0x7C00, 0x7BFF, 0x3C00, 0x0400, 0x03FF, 0x0001, 0x0000, 0xBC00]
    random_rows[:, 257:259] = np.ascontiguousarray(scales[:, 0]).view(np.uint8).reshape(n_rand, 2)
    random_rows[:, 261:263] = np.ascontiguousarray(scales[:, 1]).view(np.uint8).reshape(n_rand, 2)
    edge = np.zeros((4, T4.ROW_BYTES), dtype=np.uint8)
    edge[1, :264] = 0xFF
    edge[2, 0:256:2] = 0xF0
    edge[3, 256] = 0xFF
    for name, rows in (("rows encoded from Gaussian latents", encoded), ("rows of random bytes", random_rows),
                       ("all-zero / all-one / alternating / prefix-only rows", edge)):
        got, want = host_expand(args.build, rows), T4.expand_rows(rows, table, shift)
        same = bool((got == want).all())
        ok &= same
        print(f"  {'ok ' if same else 'FAIL'} {name}: {rows.shape[0]} records equal the numpy reference byte for byte"
              + ("" if same else f" - {int((got != want).any(axis=1).sum())} differ"), flush=True)
    err = T4.rel_rms(T4.decode_latent(R, encoded, table, shift), latent)
    good = 0.05 < err < 0.08
    ok &= good
    print(f"  {'ok ' if good else 'FAIL'} latents encoded against the table's values decode with relative RMS error {err:.4f}", flush=True)

    if not args.no_ext:
        print("3. torch: pack_rows, and the GPU extension compiled and linked (not launched)", flush=True)
        try:
            import torch  # noqa: F401

            import k31_kv_t4_torch as TT

            ok &= TT.pack_check(args.trellis_kv)
            if shutil.which("nvcc") is None:
                print("  skipped the extension build: no nvcc on PATH")
            else:
                ext = TT.load_ext(os.path.join(args.build, "ext"), args.trellis_kv)
                fine = (ext.ROW_BYTES, ext.RECORD_BYTES, ext.TABLE_SHIFT) == (T4.ROW_BYTES, T4.FP8_SMEM_BYTES, shift)
                ok &= fine and not torch.cuda.is_initialized()
                print(f"  {'ok ' if fine else 'FAIL'} k31_t4_ext built for the GPU and loaded: row {ext.ROW_BYTES} B, record "
                      f"{ext.RECORD_BYTES} B, table shift {ext.TABLE_SHIFT}; CUDA initialized: {torch.cuda.is_initialized()}", flush=True)
        except Exception as ex:  # noqa: BLE001
            ok = False
            print(f"  FAIL {type(ex).__name__}: {str(ex)[-1500:]}", flush=True)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
