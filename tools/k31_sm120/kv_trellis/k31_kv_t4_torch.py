#!/usr/bin/env python3
"""The trellis KV row of k31_kv_t4.py on torch tensors: the writer (rotation, RMS scale, trellis-kv's CUDA Viterbi
encoder, row packing), the builder of the expansion extension (k31_t4_ext.cu), and the GPU check of both.

The writer is torch operations around trellis-kv's encoder; only the Viterbi search is a kernel. Its rotation and
RMS are computed by torch and agree with the numpy reference to fp32 rounding (as trellis-kv's own implementations
do among themselves), so its codes can differ from the reference's in a few vectors; the row LAYOUT and the
EXPANSION are exact and are what the checks compare bit for bit.

    python3 k31_kv_t4_torch.py --trellis-kv DIR --build DIR [--pack-check]     no GPU: build the extension (compile and
                                                                               link for sm_120), pack_rows vs numpy
    python3 k31_kv_t4_torch.py --trellis-kv DIR --build DIR --gpu-check        one GPU: see gpu_check()
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import k31_kv_t4 as T4  # noqa: E402


def hadamard256(device, dtype=torch.float32) -> torch.Tensor:
    h = torch.ones(1, 1, dtype=torch.float64)
    while h.shape[0] < T4.VEC:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
    return (h / 16.0).to(device=device, dtype=dtype)


def rotate_latent(x: torch.Tensor) -> torch.Tensor:
    """[..., 512] -> each 256-half times the normalized Hadamard matrix, fp32 (self-inverse)."""
    y = x.float().reshape(-1, T4.VEC) @ hadamard256(x.device)
    return y.reshape(x.shape)


def pack_rows(packed: torch.Tensor, scale_f16: torch.Tensor, rope_bf16: torch.Tensor) -> torch.Tensor:
    """packed [2T, 129] uint8 (trellis-kv's byte-packed code of every vector), scale_f16 [2T] float16, rope_bf16
    [T, 64] bfloat16 -> rows uint8 [T, 400] (the layout of k31_kv_t4.py). Any device."""
    T = rope_bf16.shape[0]
    assert packed.shape == (T * T4.N_VEC, 129) and packed.dtype == torch.uint8 and scale_f16.shape == (T * T4.N_VEC,)
    assert scale_f16.dtype == torch.float16 and rope_bf16.shape == (T, T4.D_ROPE) and rope_bf16.dtype == torch.bfloat16
    rows = torch.zeros((T, T4.ROW_BYTES), dtype=torch.uint8, device=packed.device)
    rows[:, 0:256] = packed[:, 1:].reshape(T, T4.N_VEC * T4.CODE_BYTES)
    side = torch.zeros((T * T4.N_VEC, T4.SIDE_BYTES), dtype=torch.uint8, device=packed.device)
    side[:, 0] = packed[:, 0]
    side[:, 1:3] = scale_f16.contiguous().view(torch.uint8).reshape(-1, 2)
    rows[:, 256:264] = side.reshape(T, T4.N_VEC * T4.SIDE_BYTES)
    rows[:, T4.LATENT_BYTES:] = rope_bf16.contiguous().view(torch.uint8).reshape(T, T4.ROPE_BYTES)
    return rows


def encode_rows(ktc, latent: torch.Tensor, rope_bf16: torch.Tensor, cb: torch.Tensor) -> torch.Tensor:
    """The writer on a GPU: latent [T, 512] (any float dtype), rope_bf16 [T, 64] bfloat16 -> rows uint8 [T, 400].
    `ktc` is trellis-kv's kv_trellis_cuda module, `cb` the codebook the encoder searches (fp32 [4096], on the GPU)."""
    T = latent.shape[0]
    y = rotate_latent(latent).reshape(T * T4.N_VEC, T4.VEC)
    rms16 = y.square().mean(dim=1).sqrt().to(torch.float16)
    z = y / rms16.float().clamp_min(1e-12)[:, None]
    syms, _ = ktc.encode(z, cb, T4.L_BITS)
    return pack_rows(ktc.pack(syms), rms16, rope_bf16)


def load_ext(build_dir: str, trellis_kv_dir: str, verbose: bool = False):
    """Build (first call) and load k31_t4_ext: the table header is generated into build_dir from the codebook."""
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0")
    import torch.utils.cpp_extension as cpp

    os.makedirs(build_dir, exist_ok=True)
    R = T4.trellis_kv(trellis_kv_dir)
    table, shift = T4.e4m3_table(R.load_codebook(T4.CODEBOOK, T4.L_BITS))
    T4.emit_header(os.path.join(build_dir, "k31_t4_table.h"), table, shift, T4.CODEBOOK)
    return cpp.load(name="k31_t4_ext", sources=[os.path.join(_HERE, "k31_t4_ext.cu")], build_directory=build_dir,
                    extra_include_paths=[_HERE, build_dir], extra_cflags=["-O3"], extra_cuda_cflags=["-O3", "-Xptxas", "-v"],
                    verbose=verbose)


def pack_check(trellis_kv_dir: str, rows_n: int = 96) -> bool:
    """pack_rows on CPU tensors against the numpy reference's rows, from the reference's own codes and scales."""
    R = T4.trellis_kv(trellis_kv_dir)
    cb = R.load_codebook(T4.CODEBOOK, T4.L_BITS)
    rng = np.random.default_rng(5)
    latent = (rng.normal(size=(rows_n, T4.D_LATENT)) * rng.uniform(0.05, 4.0, size=(rows_n, 1))).astype(np.float32)
    rope = rng.integers(0, 1 << 16, size=(rows_n, T4.D_ROPE), dtype=np.uint16)
    want = T4.encode_rows(R, latent, rope, cb)
    codes, side = R.encode(latent.reshape(-1, T4.VEC), cb, T4.L_BITS, rotate_input=True)
    got = pack_rows(torch.from_numpy(codes), torch.from_numpy(np.asarray(side["scale"], dtype=np.float16)),
                    torch.from_numpy(rope.view(np.int16)).view(torch.bfloat16))
    same = bool((got.numpy() == want).all())
    rot = rotate_latent(torch.from_numpy(latent)).numpy()
    close = T4.rel_rms(rot, T4.rotate_latent(R, latent)) < 1e-5
    print(f"  pack_rows on {rows_n} rows equals the numpy reference's rows: {same}; torch rotation equals numpy's to rounding: {close}")
    return same and close


def gpu_check(trellis_kv_dir: str, build_dir: str, rows_n: int = 65536, bench_rows: int = 1 << 20) -> bool:
    """On one GPU:
      1. expansion: random rows (every byte pattern of codes, prefix and finite scales) through the extension equal the
         numpy reference's expand_rows, byte for byte;
      2. writer: rows of Gaussian latents from the GPU writer; their expansion (GPU) equals the reference's expansion of
         the same rows; the decoded latents are within the format's error; the share of vectors whose codes equal the
         numpy encoder's;
      3. timing: rows per second of the expansion kernel with and without the expansion step, and of the encoder."""
    R = T4.trellis_kv(trellis_kv_dir)
    sys.path.insert(0, os.path.join(trellis_kv_dir, "cuda"))
    import kv_trellis_cuda as ktc

    dev = torch.device("cuda")
    ext = load_ext(build_dir, trellis_kv_dir)
    cb = R.load_codebook(T4.CODEBOOK, T4.L_BITS)
    table, shift = T4.e4m3_table(cb)
    cbq = T4.table_codebook(cb)
    ok = True

    rng = np.random.default_rng(11)
    rows = rng.integers(0, 256, size=(rows_n, T4.ROW_BYTES), dtype=np.uint8)
    scales = rng.integers(0, 0x7C00, size=(rows_n, T4.N_VEC), dtype=np.uint16)       # every finite non-negative fp16
    rows[:, 257:259] = np.ascontiguousarray(scales[:, 0]).view(np.uint8).reshape(rows_n, 2)
    rows[:, 261:263] = np.ascontiguousarray(scales[:, 1]).view(np.uint8).reshape(rows_n, 2)
    got = ext.expand(torch.from_numpy(rows).to(dev), True).cpu().numpy()
    want = T4.expand_rows(rows, table, shift)
    same = bool((got == want).all())
    ok &= same
    print(f"  1. expansion of {rows_n} random rows on the GPU equals the numpy reference byte for byte: {same}"
          + ("" if same else f" ({int((got != want).any(axis=1).sum())} rows differ)"), flush=True)

    n = min(rows_n, 16384)
    latent = (rng.normal(size=(n, T4.D_LATENT)) * rng.uniform(0.05, 4.0, size=(n, 1))).astype(np.float32)
    rope = rng.integers(0, 1 << 16, size=(n, T4.D_ROPE), dtype=np.uint16)
    g_rows = encode_rows(ktc, torch.from_numpy(latent).to(dev), torch.from_numpy(rope.view(np.int16)).to(dev).view(torch.bfloat16),
                         torch.from_numpy(cbq).to(dev))
    g_np = g_rows.cpu().numpy()
    exp_same = bool((ext.expand(g_rows, True).cpu().numpy() == T4.expand_rows(g_np, table, shift)).all())
    err = T4.rel_rms(T4.decode_latent(R, g_np, table, shift), latent)
    sub = 512
    ref_rows = T4.encode_rows(R, latent[:sub], rope[:sub], cbq)
    vec_same = float((g_np[:sub, :256].reshape(sub * 2, 128) == ref_rows[:, :256].reshape(sub * 2, 128)).all(axis=1).mean())
    good = exp_same and 0.05 < err < 0.09 and vec_same > 0.9
    ok &= good
    print(f"  2. writer on the GPU, {n} rows: expansion equals the reference's: {exp_same}; decoded latent relative RMS error "
          f"{err:.4f}; vectors with the numpy encoder's codes (first {sub} rows): {100 * vec_same:.1f} %: {'ok' if good else 'NOT ok'}",
          flush=True)

    big = torch.randint(0, 256, (bench_rows, T4.ROW_BYTES), dtype=torch.uint8, device=dev)

    def timed(fn, reps=5):
        fn()
        torch.cuda.synchronize()
        best = float("inf")
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            best = min(best, time.perf_counter() - t0)
        return best

    t_full, t_copy = timed(lambda: ext.expand(big, True)), timed(lambda: ext.expand(big, False))
    z = torch.randn(1 << 16, T4.VEC, device=dev)
    cbq_gpu = torch.from_numpy(cbq).to(dev)
    t_enc = timed(lambda: ktc.encode(z, cbq_gpu, T4.L_BITS), reps=3)
    print(f"  3. {bench_rows} rows: copy in + expand + copy out {t_full * 1e3:.2f} ms, copies alone {t_copy * 1e3:.2f} ms -> "
          f"expansion {max(t_full - t_copy, 0) / bench_rows * 1e9:.1f} ns per row ({bench_rows / max(t_full - t_copy, 1e-9) / 1e6:.1f} M rows/s); "
          f"encoder {z.shape[0] / t_enc / 1e6:.2f} M vectors/s", flush=True)
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trellis-kv", default=os.environ.get("TRELLIS_KV_DIR"))
    ap.add_argument("--build", required=True)
    ap.add_argument("--pack-check", action="store_true")
    ap.add_argument("--gpu-check", action="store_true")
    ap.add_argument("--rows", type=int, default=65536)
    args = ap.parse_args()
    ok = True
    if args.pack_check:
        ok &= pack_check(args.trellis_kv)
    if args.gpu_check:
        ok &= gpu_check(args.trellis_kv, args.build, args.rows)
    else:
        ext = load_ext(args.build, args.trellis_kv, verbose=False)
        print(f"  k31_t4_ext built and loaded: row {ext.ROW_BYTES} B, record {ext.RECORD_BYTES} B, table shift {ext.TABLE_SHIFT}; "
              f"CUDA initialized: {torch.cuda.is_initialized()}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
