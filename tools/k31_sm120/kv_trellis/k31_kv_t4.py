#!/usr/bin/env python3
"""Numpy reference of a trellis-coded KV row for Kimi-K3.1-Pro's sparse-MLA layers, and of what an attention kernel
expands it to.

The code is trellis-kv's (github.com/kacper-daftcode/trellis-kv): per 256-element vector an FWHT-256 rotation, one
fp16 RMS scale and a 4-bit bitshift trellis with 12 state bits and a trained codebook of 4096 values. This module
adds only what K3.1 needs on top of it; the encoder, the codebook file and the format's own reference are taken from
a checkout of that repository (`--trellis-kv DIR`, or the environment variable TRELLIS_KV_DIR).

K3.1's sparse-MLA cache holds, per token and layer, a 512-wide latent and a 64-wide rotary key part. The FP8 row the
SM120 kernels read today (FlashInfer's DSV3_2 / GLM_NSA record) is 656 bytes:

    [0:512) latent as E4M3 | [512:528) four fp32 scales, one per 128 elements | [528:656) rotary part, 64 x bf16

The trellis row keeps the rotary part as it is and stores the latent as two trellis vectors (elements 0..255 and
256..511, each rotated on its own), 400 bytes:

    [0:128)    code bytes of vector 0 (two 4-bit symbols per byte, low nibble first)
    [128:256)  code bytes of vector 1
    [256:260)  side word of vector 0: prefix byte (the two nibbles of s_0 >> 4), fp16 RMS scale, one pad byte
    [260:264)  side word of vector 1
    [264:272)  zero pad (the latent part is 272 bytes: a multiple of 16, as a bulk copy to shared memory needs)
    [272:400)  rotary part, 64 x bf16, the bytes of the FP8 row

The kernels of these cards multiply FP8 operands: the key / value operand of a 128-element group is E4M3 bytes times
one fp32 scale. `expand_rows` is therefore the contract of the kernel's prologue - from a trellis row to exactly the
528 bytes the FP8 pipeline consumes:

    element t of vector v  ->  TABLE[e_t], e_t = the little-endian 12-bit window (stream >> 4t) & 0xFFF of the
                               stream [prefix byte | 128 code bytes]; TABLE[e] = E4M3(codebook[state(e)] * 2^SHIFT)
    scale of both 128-groups of vector v  ->  fp32(RMS_v) * 2^-SHIFT

so a decoded element is TABLE[e] * RMS * 2^-SHIFT: the codebook value rounded to E4M3 (three mantissa bits) times
the vector's scale. The latent stays rotated in the cache; the caller rotates the query's 512 latent dimensions the
same way before the kernel and un-rotates the 512-wide output after it (`rotate_latent`), which leaves scores and
outputs unchanged because the rotation is orthonormal.

    python3 k31_kv_t4.py --trellis-kv DIR --selftest [--rows 2048]      window / layout / expansion checks, on a CPU
    python3 k31_kv_t4.py --trellis-kv DIR --table-study [--rows 8192]   what the E4M3 table costs in reconstruction error
    python3 k31_kv_t4.py --trellis-kv DIR --emit-header FILE            the E4M3 table as a C header for the kernel
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

D_LATENT, D_ROPE, VEC = 512, 64, 256
N_VEC = D_LATENT // VEC                      # 2 trellis vectors per token and layer
CODE_BYTES, SIDE_BYTES = 128, 4
LATENT_BYTES = 272                           # 2 x 128 code bytes + 2 x 4 side bytes + 8 pad
ROPE_BYTES = D_ROPE * 2                      # bf16
ROW_BYTES = LATENT_BYTES + ROPE_BYTES        # 400
FP8_ROW_BYTES, FP8_SMEM_BYTES = 656, 528     # the row and the shared-memory record of the FP8 kernels
CODEBOOK = "lloyd_kv12a"
L_BITS = 12


def trellis_kv(path: str | None = None):
    """trellis-kv's reference module from a checkout of the repository."""
    path = path or os.environ.get("TRELLIS_KV_DIR")
    if not path or not os.path.isfile(os.path.join(path, "trellis_kv", "reference.py")):
        raise SystemExit("a checkout of trellis-kv is needed: --trellis-kv DIR or TRELLIS_KV_DIR")
    if path not in sys.path:
        sys.path.insert(0, path)
    from trellis_kv import reference
    return reference


# ---------------------------------------------------------------------------------------------------------------------
# E4M3: sign, 4 exponent bits (bias 7), 3 mantissa bits; exponent 0 is subnormal; 0x7F / 0xFF are NaN; no infinity
# ---------------------------------------------------------------------------------------------------------------------
def e4m3_values() -> np.ndarray:
    """fp32 value of every E4M3 byte [256]; the two NaN codes decode to NaN."""
    code = np.arange(256)
    exp, man = (code >> 3) & 15, code & 7
    mag = np.where(exp == 0, man / 8.0 * 2.0 ** -6, (1.0 + man / 8.0) * 2.0 ** (exp.astype(np.float64) - 7))
    mag[(exp == 15) & (man == 7)] = np.nan
    return np.where(code >> 7 == 1, -mag, mag).astype(np.float32)


def e4m3_round(x: np.ndarray) -> np.ndarray:
    """fp32 -> E4M3 bytes: round to nearest, ties to the even code, saturating at +-448 (never a NaN code)."""
    x = np.asarray(x, dtype=np.float32)
    grid = e4m3_values()[:0x7F].astype(np.float64)               # the 127 non-negative finite values, ascending
    mag = np.minimum(np.abs(x).astype(np.float64), grid[-1])
    hi = np.clip(np.searchsorted(grid, mag, side="left"), 1, grid.size - 1)
    lo = hi - 1
    d_lo, d_hi = mag - grid[lo], grid[hi] - mag
    pick = np.where(d_hi < d_lo, hi, np.where(d_lo < d_hi, lo, np.where(lo % 2 == 0, lo, hi)))
    return (pick | (np.signbit(x).astype(np.int64) << 7)).astype(np.uint8)


# ---------------------------------------------------------------------------------------------------------------------
# the table of the kernel
# ---------------------------------------------------------------------------------------------------------------------
def table_shift(cb: np.ndarray) -> int:
    """The largest power-of-two gain that keeps every codebook value inside E4M3's range."""
    return int(np.floor(np.log2(448.0 / float(np.abs(cb).max()))))


def engine_states(L: int = L_BITS) -> np.ndarray:
    """state(e): the analysis state whose little-endian window is e (nibbles 0 and 2 swapped), as trellis-kv's
    engine_table permutes its fp16 table."""
    e = np.arange(1 << L)
    return ((e & 15) << 8) | (e & 0xF0) | (e >> 8)


def e4m3_table(cb: np.ndarray, shift: int | None = None) -> tuple[np.ndarray, int]:
    """(TABLE uint8 [4096] indexed by the little-endian window, SHIFT)."""
    shift = table_shift(cb) if shift is None else shift
    return e4m3_round(cb[engine_states()] * np.float32(2.0 ** shift)), shift


def table_codebook(cb: np.ndarray, shift: int | None = None) -> np.ndarray:
    """The codebook the table realizes: every value rounded to E4M3 at the table's gain (fp32 [4096], analysis
    state order). Encoding against it makes the encoder search for the best string of the values the kernel decodes."""
    table, shift = e4m3_table(cb, shift)
    out = np.empty(1 << L_BITS, dtype=np.float32)
    out[engine_states()] = e4m3_values()[table] * np.float32(2.0 ** -shift)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# rows
# ---------------------------------------------------------------------------------------------------------------------
def rotate_latent(R, x: np.ndarray) -> np.ndarray:
    """[..., 512] -> each 256-half times the normalized Hadamard matrix (self-inverse), fp32."""
    x = np.asarray(x, dtype=np.float32)
    return R.rotate(x.reshape(-1, VEC)).reshape(x.shape)


def encode_rows(R, latent: np.ndarray, rope_bf16: np.ndarray, cb: np.ndarray, chunk: int = 512) -> np.ndarray:
    """latent [T, 512] (any float dtype), rope_bf16 [T, 64] uint16 (bf16 bit patterns) -> rows uint8 [T, 400].

    `cb` is the codebook the encoder searches (table_codebook(cb) for the values the kernel decodes)."""
    latent = np.asarray(latent, dtype=np.float32)
    T = latent.shape[0]
    assert latent.shape == (T, D_LATENT) and rope_bf16.shape == (T, D_ROPE) and rope_bf16.dtype == np.uint16
    codes, side = R.encode(latent.reshape(T * N_VEC, VEC), cb, L_BITS, rotate_input=True, chunk=chunk)
    code_bytes, side_word = R.to_engine_layout(codes, side)
    rows = np.zeros((T, ROW_BYTES), dtype=np.uint8)
    rows[:, 0:N_VEC * CODE_BYTES] = code_bytes.reshape(T, N_VEC * CODE_BYTES)
    rows[:, 256:264] = side_word.reshape(T, N_VEC * SIDE_BYTES)
    rows[:, LATENT_BYTES:] = np.ascontiguousarray(rope_bf16).view(np.uint8).reshape(T, ROPE_BYTES)
    return rows


def row_windows(rows: np.ndarray) -> np.ndarray:
    """rows [T, 400] -> the little-endian 12-bit window of every latent element, int32 [T, 512]."""
    T = rows.shape[0]
    code = rows[:, 0:256].reshape(T, N_VEC, CODE_BYTES)
    prefix = rows[:, 256:264].reshape(T, N_VEC, SIDE_BYTES)[:, :, 0:1]
    stream = np.concatenate([prefix, code], axis=2).astype(np.int64)             # [T, 2, 129]
    nib = np.stack([stream & 15, stream >> 4], axis=3).reshape(T, N_VEC, 258)
    e = nib[:, :, 0:VEC] | (nib[:, :, 1:VEC + 1] << 4) | (nib[:, :, 2:VEC + 2] << 8)
    return e.reshape(T, D_LATENT).astype(np.int32)


def row_scales(rows: np.ndarray) -> np.ndarray:
    """rows [T, 400] -> the fp16 RMS scale of each vector as fp32 [T, 2]."""
    side = np.ascontiguousarray(rows[:, 256:264]).reshape(rows.shape[0], N_VEC, SIDE_BYTES)
    return np.ascontiguousarray(side[:, :, 1:3]).view(np.float16).reshape(rows.shape[0], N_VEC).astype(np.float32)


def expand_rows(rows: np.ndarray, table: np.ndarray, shift: int) -> np.ndarray:
    """rows [T, 400] -> the FP8 kernels' shared-memory records uint8 [T, 528]: 512 E4M3 bytes of the (rotated)
    latent and four fp32 scales, one per 128 elements. This is what the kernel's prologue must write, byte for byte."""
    T = rows.shape[0]
    out = np.empty((T, FP8_SMEM_BYTES), dtype=np.uint8)
    out[:, 0:D_LATENT] = table[row_windows(rows)]
    scale = (row_scales(rows) * np.float32(2.0 ** -shift)).astype(np.float32)    # exact: a power-of-two factor
    out[:, D_LATENT:] = np.repeat(scale, 2, axis=1).view(np.uint8).reshape(T, 16)
    return out


def fp8_rows(rows: np.ndarray, table: np.ndarray, shift: int) -> np.ndarray:
    """The same content as ordinary 656-byte FP8 rows (arbitrary fp32 scales): what the unchanged kernels read. An
    attention call on these rows and one on the trellis rows through the expanding kernel see identical operands."""
    out = np.empty((rows.shape[0], FP8_ROW_BYTES), dtype=np.uint8)
    out[:, 0:FP8_SMEM_BYTES] = expand_rows(rows, table, shift)
    out[:, FP8_SMEM_BYTES:] = rows[:, LATENT_BYTES:]
    return out


def decode_latent(R, rows: np.ndarray, table: np.ndarray, shift: int, unrotate: bool = True) -> np.ndarray:
    """rows -> the latent the kernel's operands represent, fp32 [T, 512] (un-rotated by default)."""
    rec = expand_rows(rows, table, shift)
    scale = np.ascontiguousarray(rec[:, D_LATENT:]).view(np.float32).reshape(-1, 4)
    y = e4m3_values()[rec[:, 0:D_LATENT]] * np.repeat(scale, 128, axis=1)
    return rotate_latent(R, y) if unrotate else y


def emit_header(path: str, table: np.ndarray, shift: int, cb_name: str) -> None:
    lines = ["// Generated by k31_kv_t4.py --emit-header: the E4M3 dequantization table of the trellis KV row.",
             f"// codebook {cb_name}, entries E4M3(codebook[state(e)] * 2^{shift}), indexed by the little-endian",
             "// 12-bit window e of the code stream. A decoded element is K31_T4_TABLE[e] * RMS * 2^-SHIFT.",
             "#pragma once", "#include <cstdint>", f"#define K31_T4_TABLE_SHIFT {shift}",
             "#if defined(__CUDACC__)", "#define K31_T4_TABLE_STORAGE __device__ static const", "#else",
             "#define K31_T4_TABLE_STORAGE static const", "#endif",
             "K31_T4_TABLE_STORAGE uint8_t K31_T4_TABLE_INIT[4096] = {"]
    for i in range(0, 4096, 16):
        lines.append("  " + ", ".join(f"0x{int(v):02X}" for v in table[i:i + 16]) + ",")
    lines.append("};")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------------------------------------------------
# checks and the table study (CPU)
# ---------------------------------------------------------------------------------------------------------------------
def rel_rms(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a.astype(np.float64) - b.astype(np.float64)) / np.linalg.norm(b.astype(np.float64)))


def selftest(R, rows_n: int) -> bool:
    ok = True

    def check(name: str, cond: bool, note: str = "") -> None:
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'ok ' if cond else 'FAIL'} {name}{': ' + note if note else ''}", flush=True)

    # E4M3 codec
    vals = e4m3_values()
    finite = np.isfinite(vals)
    check("E4M3: every finite code round-trips", bool((e4m3_round(vals[finite]) == np.arange(256)[finite]).all()))
    check("E4M3: 448 is the largest value and saturates", vals[0x7E] == 448.0 and e4m3_round(np.float32([1e9, -1e9])).tolist() == [0x7E, 0xFE])
    mid = np.float32([(1.0 + 0 / 8) * 0.5 + (1.0 + 1 / 8) * 0.5, 1.0625 * 2])   # ties between codes 0x38|0x39 and 0x40|0x41
    check("E4M3: ties go to the even code", e4m3_round(mid).tolist() == [0x38, 0x40], str(e4m3_round(mid).tolist()))
    x = np.random.default_rng(1).normal(size=20000).astype(np.float32) * 3
    q = vals[e4m3_round(x)]
    brute = vals[:0x7F][np.abs(np.abs(x)[:, None].astype(np.float64) - vals[None, :0x7F]).argmin(axis=1)]
    check("E4M3: rounding is to the nearest value", bool((np.abs(np.abs(q) - np.abs(x)) <= np.abs(brute - np.abs(x)) + 1e-12).all()))

    cb = R.load_codebook(CODEBOOK, L_BITS)
    rng = np.random.default_rng(20261122)
    latent = (rng.normal(size=(rows_n, D_LATENT)) * rng.uniform(0.05, 4.0, size=(rows_n, 1))).astype(np.float32)
    rope = rng.integers(0, 1 << 16, size=(rows_n, D_ROPE), dtype=np.uint16)
    rows = encode_rows(R, latent, rope, cb)
    check("row: 400 bytes, the pad is zero, the rotary bytes are the input's",
          rows.shape == (rows_n, ROW_BYTES) and not rows[:, 264:272].any() and not rows[:, 259].any() and not rows[:, 263].any()
          and (np.ascontiguousarray(rows[:, LATENT_BYTES:]).view(np.uint16) == rope).all())

    # the window and the table's permutation against trellis-kv's own engine decode (fp16 table)
    code = np.ascontiguousarray(rows[:, 0:256]).reshape(rows_n * N_VEC, CODE_BYTES)
    side = np.ascontiguousarray(rows[:, 256:264]).reshape(rows_n * N_VEC, SIDE_BYTES)
    want = R.engine_decode(code, side, cb, L_BITS, rotate_output=False).reshape(rows_n, D_LATENT)
    got = R.engine_table(cb, L_BITS)[row_windows(rows)].astype(np.float32) * np.repeat(row_scales(rows), VEC, axis=1)
    check("windows + scales reproduce trellis-kv's engine decode bit for bit", bool((got == want).all()))
    check("the table's state order is the engine table's", bool((cb[engine_states()].astype(np.float16) == R.engine_table(cb, L_BITS)).all()))

    table, shift = e4m3_table(cb)
    scaled = cb.astype(np.float64) * 2.0 ** shift
    # entries below 2^-6 after the gain are E4M3 subnormals (ordinary values of the format; FP8 rows hold them too)
    check("table: no entry saturates, none is a NaN code",
          float(np.abs(scaled).max()) <= 448.0 and not np.isnan(vals[table]).any() and 2.0 * float(np.abs(scaled).max()) > 448.0,
          f"shift {shift}, largest scaled value {float(np.abs(scaled).max()):.1f}, {len(np.unique(table))} distinct bytes, "
          f"{int(((table & 0x78) == 0).sum())} subnormal or zero entries")
    rec = expand_rows(rows, table, shift)
    sc = np.ascontiguousarray(rec[:, D_LATENT:]).view(np.float32).reshape(rows_n, 4)
    check("expansion: 528 bytes, scales pairwise equal and equal to RMS * 2^-shift",
          rec.shape == (rows_n, FP8_SMEM_BYTES) and (sc[:, 0] == sc[:, 1]).all() and (sc[:, 2] == sc[:, 3]).all()
          and (sc[:, ::2] == row_scales(rows) * np.float32(2.0 ** -shift)).all())
    f8 = fp8_rows(rows, table, shift)
    check("the equivalent FP8 rows carry the expansion and the rotary bytes",
          f8.shape == (rows_n, FP8_ROW_BYTES) and (f8[:, :FP8_SMEM_BYTES] == rec).all() and (f8[:, FP8_SMEM_BYTES:] == rows[:, LATENT_BYTES:]).all())
    back = decode_latent(R, rows, table, shift)
    err = rel_rms(back, latent)
    check("decode of the expansion is the latent within the format's error", 0.05 < err < 0.09, f"relative RMS error {err:.4f}")
    rot = rotate_latent(R, latent)
    check("the rotation is self-inverse and keeps inner products",
          rel_rms(rotate_latent(R, rot), latent) < 1e-5 and abs(float((rot[0] * rot[1]).sum() - (latent[0] * latent[1]).sum())) < 1e-2 * float(np.abs(latent[0] * latent[1]).sum()))
    return ok


def table_study(R, rows_n: int) -> None:
    """Relative RMS reconstruction error on unit-variance Gaussian vectors (the format's own yardstick: real rotated
    K / V rows measure the same within 0.0003) for the fp16 table of trellis-kv and for the E4M3 table of the FP8
    kernels, decoded from the same codes or from codes searched against the table's own values."""
    cb = R.load_codebook(CODEBOOK, L_BITS)
    table, shift = e4m3_table(cb)
    cbq = table_codebook(cb)
    rng = np.random.default_rng(7)
    z = rng.normal(size=(rows_n, VEC)).astype(np.float32)
    t0 = time.time()
    codes, side = R.encode(z, cb, L_BITS, rotate_input=False)
    base = R.decode(codes, side, cb, rotate_output=False)
    states = R.codes_to_states(R.unpack(codes, L_BITS), L_BITS)
    scale = np.asarray(side["scale"], dtype=np.float32)[:, None]
    mismatched = cbq[states] * scale
    codes_q, side_q = R.encode(z, cbq, L_BITS, rotate_input=False)
    matched = R.decode(codes_q, side_q, cbq, rotate_output=False)
    print(f"  {rows_n} Gaussian vectors of 256, codebook {CODEBOOK}, table shift {shift}, {len(np.unique(table))} distinct E4M3 "
          f"bytes for 4096 states ({time.time() - t0:.0f} s)")
    print(f"  fp32 codebook (trellis-kv as published):                 relative RMS error {rel_rms(base, z):.4f}")
    print(f"  E4M3 table, codes searched against the fp32 codebook:    {rel_rms(mismatched, z):.4f}")
    print(f"  E4M3 table, codes searched against the table's values:   {rel_rms(matched, z):.4f}")
    print(f"  the codebook itself rounded to E4M3:                     {rel_rms(cbq, cb):.4f} of its RMS")
    zz = z.reshape(-1, 128)
    s = 2.0 ** np.ceil(np.log2(np.abs(zz).max(axis=1, keepdims=True) / 448.0))
    fp8 = e4m3_values()[e4m3_round((zz / s).astype(np.float32))] * s
    print(f"  for scale, plain FP8 (E4M3, one power-of-two scale per 128): {rel_rms(fp8.reshape(z.shape), z):.4f}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trellis-kv", default=None)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--table-study", action="store_true")
    ap.add_argument("--emit-header", default=None)
    ap.add_argument("--rows", type=int, default=None)
    args = ap.parse_args()
    R = trellis_kv(args.trellis_kv)
    rc = 0
    if args.selftest:
        print("k31_kv_t4 selftest", flush=True)
        good = selftest(R, args.rows or 2048)
        print("PASS" if good else "FAIL")
        rc |= 0 if good else 1
    if args.table_study:
        print("k31_kv_t4 table study", flush=True)
        table_study(R, args.rows or 8192)
    if args.emit_header:
        cb = R.load_codebook(CODEBOOK, L_BITS)
        table, shift = e4m3_table(cb)
        emit_header(args.emit_header, table, shift, CODEBOOK)
        print(f"wrote {args.emit_header}: shift {shift}, {len(np.unique(table))} distinct bytes")
    return rc


if __name__ == "__main__":
    sys.exit(main())
