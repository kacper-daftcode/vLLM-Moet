"""b12x's prepared W4A8 weight layout in the Kimi-K3.1-Pro slice geometry as explicit permutations (numpy only): for
every nibble (w13, w2) and scale byte (w13s, w2s) of an expert slot's prepared storage, where it comes from in the
logical weights b12x was given. The hybrid's repack kernels (cpu_tier_cuda.cu) gather a checkpoint-layout record into
a slot through these tables - promotions and the streamed prefill.

    python b12x_layout.py --out <tables dir> [--tp 8]     # b12x_layout_{w13,w13s,w2,w2s}.npy + b12x_layout.json

The tables are computed from the layout's definition, read from FlashInfer's sources (b12x/moe/fused_moe/_impl.py:
the repack kernels _qweight_to_w4a8_rp_kernel and _grid_to_w4a8_sfb_kernel and their CPU twins, which agree):

  - weights ("RP"): a logical weight of N rows x K columns is 32-bit words of 8 columns. The prepared storage is
    tiles of 256 rows x 128 columns, row tiles major, 4096 words each. The word at tile index
    (((k32 * 8 + n32) * 8 + r8) * 4 + c) * 4 + n8 is the logical word at the tile's row n32 * 32 + n8 * 8 + r8 and
    the tile's word column k32 * 4 + c; the nibbles inside a word keep their places.
  - scales ("SFB"): a logical grid of N rows x K / 32 bytes; per tile 32 x 8 x 4 bytes, the byte at index
    (g8 * 8 + r8) * 4 + kb is the logical byte at the tile's row g8 * 8 + r8 and the tile's column kb.
  - the gated FC1 weight (w13 = [gate; up] rows as vLLM loads them, b12x's gate-first "w31" source) is stored up
    first: prepared row r is logical row (r + I) mod 2 I, I = the intermediate rows per rank.

This holds for row counts that are multiples of 256 and column counts that are multiples of 128 - 384 and 768
intermediate rows per rank (TP8, TP4); other shards get zero-padded tail tiles, which these formulas do not cover.

Checked against FlashInfer 0.7.3's own CPU repack functions on random weights (TP8 and TP4: every byte equal).
b12x_layout_probe.py checks the tables on a GPU against b12x's preparation as the server runs it; a serving host
should use tables that passed there.

Index conventions (the repack kernels'): a weight table holds, per output nibble (nibble 2 j = the low nibble of
output byte j), the source nibble within the slot's logical input - w13: [w1 (gate); w3 (up)] rows of K / 2 bytes,
w2: K rows of I / 2 bytes; a scale table holds, per output byte, the source byte within [w1s; w3s] / w2s.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HID, INTER = 3584, 3072
NAMES = ("w13", "w13s", "w2", "w2s")


def weight_table(rows: int, cols: int, rotation: int = 0) -> np.ndarray:
    """Source nibble of every nibble of a prepared weight of `rows` x `cols` (prepared row r = logical row
    (r + rotation) mod rows)."""
    assert rows % 256 == 0 and cols % 128 == 0, (rows, cols)
    words_per_row = cols // 8
    tile_n, tile_k, k32, n32, r8, c, n8 = np.ix_(*(np.arange(n, dtype=np.int64) for n in (rows // 256, cols // 128, 4, 8, 8, 4, 4)))
    row = (tile_n * 256 + n32 * 32 + n8 * 8 + r8 + rotation) % rows
    word = row * words_per_row + tile_k * 16 + k32 * 4 + c      # [row tile, column tile, k32, n32, r8, c, n8]: the prepared order
    return (word.reshape(-1, 1) * 8 + np.arange(8)).reshape(-1).astype(np.int32)


def scale_table(rows: int, cols: int, rotation: int = 0) -> np.ndarray:
    """Source byte of every byte of a prepared scale grid of `rows` x `cols / 32`."""
    assert rows % 256 == 0 and cols % 128 == 0, (rows, cols)
    bytes_per_row = cols // 32
    tile_n, tile_k, g8, r8, kb = np.ix_(*(np.arange(n, dtype=np.int64) for n in (rows // 256, cols // 128, 32, 8, 4)))
    row = (tile_n * 256 + g8 * 8 + r8 + rotation) % rows
    return (row * bytes_per_row + tile_k * 4 + kb).reshape(-1).astype(np.int32)


def tables(tp: int = 8) -> dict:
    """The four tables of one expert slot at TP8 (384 intermediate rows per rank) or TP4 (768)."""
    assert tp in (8, 4), tp
    ir = INTER // tp
    return dict(w13=weight_table(2 * ir, HID, ir), w13s=scale_table(2 * ir, HID, ir), w2=weight_table(HID, ir), w2s=scale_table(HID, ir))


def nibbles(b: np.ndarray) -> np.ndarray:
    return np.stack((b & 0xF, b >> 4), axis=-1).reshape(-1)


def pack(nib: np.ndarray) -> np.ndarray:
    return (nib[0::2] | (nib[1::2] << 4)).astype(np.uint8)


def gather(tab: dict, w13: np.ndarray, w13s: np.ndarray, w2: np.ndarray, w2s: np.ndarray) -> dict:
    """One slot's logical bytes (flat uint8: [w1; w3] nibble bytes, [w1s; w3s], w2, w2s) -> its prepared bytes: what
    the repack kernels compute."""
    return dict(w13=pack(nibbles(w13)[tab["w13"]]), w13s=w13s[tab["w13s"]], w2=pack(nibbles(w2)[tab["w2"]]), w2s=w2s[tab["w2s"]])


def save(tab: dict, out_dir: str, tp: int, **meta) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for name in NAMES:
        np.save(os.path.join(out_dir, f"b12x_layout_{name}.npy"), tab[name])
    with open(os.path.join(out_dir, "b12x_layout.json"), "w") as f:
        json.dump(dict(hidden=HID, inter=INTER // tp, tp=tp, source_format="fp4_e8m0_k32", w13_layout="w31",
                       elements={name: int(tab[name].size) for name in NAMES},
                       note="table[name][j] = the source nibble (w13, w2) / byte (w13s, w2s) within the slot's logical input "
                            "(w13 = [w1 (gate); w3 (up)] rows, nibble 2 i = the low nibble of byte i) of output element j",
                       **meta), f, indent=1)
        f.write("\n")


def load(tables_dir: str) -> dict:
    return {name: np.load(os.path.join(tables_dir, f"b12x_layout_{name}.npy")) for name in NAMES}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tp", type=int, default=8)
    args = ap.parse_args()
    tab = tables(args.tp)
    for name in NAMES:
        assert np.array_equal(np.sort(tab[name]), np.arange(tab[name].size)), f"{name}: not a permutation"
    save(tab, args.out, args.tp, origin="formulas (not checked on this host's GPU)")
    print(f"TP{args.tp}: " + ", ".join(f"{name} {tab[name].size:,}" for name in NAMES) + f" elements, each a permutation; written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
