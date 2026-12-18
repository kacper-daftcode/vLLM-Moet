#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build contiguous MXFP4 expert store for NemoChonk-Nano-95B-A7B (28 main + 1 MTP = 29 MoE layers).

Record layout per expert (3,342,336 B, exact checkpoint bytes, 64B-aligned):
  offset 0         : w1_weight       uint8 [4096, 384]   = 1,572,864 B
  offset 1,572,864 : w1_weight_scale uint8 [4096, 24]    =    98,304 B
  offset 1,671,168 : w2_weight       uint8 [768, 2048]   = 1,572,864 B
  offset 3,244,032 : w2_weight_scale uint8 [768, 128]    =    98,304 B
  total            :                                       3,342,336 B (3.1875 MiB)

Each layer file `layer{00..28}.bin` holds 512 records = 1,711,276,032 B (1.59375 GiB).
Total store size (29 layers): 49,627,004,928 B = 46.21875 GiB (builds in ~14 s on NVMe).
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from safetensors import safe_open

CKPT_MOE_LAYERS = [
    5, 7, 9, 12, 14, 16, 18, 21, 23, 25, 27, 30, 32, 34,
    36, 39, 41, 43, 45, 48, 50, 52, 54, 57, 59, 61, 64, 66,
]

W1_B = 4096 * 384
W1S_B = 4096 * 24
W2_B = 768 * 2048
W2S_B = 768 * 128
REC_B = W1_B + W1S_B + W2_B + W2S_B
assert REC_B == 3342336


def build_one_layer(args: tuple[int, str, dict[str, str], Path, Path]) -> tuple[int, float]:
    l_ord, prefix, wmap, model_dir, out_dir = args
    t0 = time.time()
    out_path = out_dir / f"layer{l_ord:02d}.bin"
    buf = bytearray(512 * REC_B)
    mv = memoryview(buf)

    by_file: dict[str, list[tuple[int, int, str]]] = {}
    for e in range(512):
        base = e * REC_B
        entries = [
            (base, W1_B, f"{prefix}.experts.{e}.w1.weight"),
            (base + W1_B, W1S_B, f"{prefix}.experts.{e}.w1.weight_scale"),
            (base + W1_B + W1S_B, W2_B, f"{prefix}.experts.{e}.w2.weight"),
            (base + W1_B + W1S_B + W2_B, W2S_B, f"{prefix}.experts.{e}.w2.weight_scale"),
        ]
        for off, sz, key in entries:
            by_file.setdefault(wmap[key], []).append((off, sz, key))

    for fn, items in by_file.items():
        with safe_open(str(model_dir / fn), framework="numpy") as f:
            for off, sz, key in items:
                raw = f.get_tensor(key).tobytes()
                assert len(raw) == sz, f"{key}: {len(raw)} != {sz}"
                mv[off : off + sz] = raw

    out_path.write_bytes(buf)
    return l_ord, time.time() - t0


def main() -> int:
    ap = argparse.ArgumentParser(description="Build 46.2 GiB contiguous MXFP4 expert store for NemoChonk-Nano 1x5090.")
    ap.add_argument("--model-dir", type=Path, required=True, help="Official NemoChonk-Nano-95B-A7B-Preview directory")
    ap.add_argument("--store-dir", type=Path, required=True, help="Output directory for layer00.bin..layer28.bin")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    args.store_dir.mkdir(parents=True, exist_ok=True)
    wmap = json.loads((args.model_dir / "consolidated.safetensors.index.json").read_text())["weight_map"]
    tasks = [(i, f"layers.{ckpt_l}", wmap, args.model_dir, args.store_dir) for i, ckpt_l in enumerate(CKPT_MOE_LAYERS)]
    tasks.append((28, "mtp_layers.0", wmap, args.model_dir, args.store_dir))

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for l_ord, dt in ex.map(build_one_layer, tasks):
            if l_ord % 7 == 0 or l_ord == 28:
                print(f"  layer{l_ord:02d}.bin written ({dt:.2f}s)", flush=True)

    meta = {
        "n_layers": 29,
        "main_layers": 28,
        "mtp_layer": 28,
        "ckpt_moe_layers": CKPT_MOE_LAYERS,
        "num_experts": 512,
        "hidden_size": 768,
        "intermediate_size": 4096,
        "record_bytes": REC_B,
        "offsets": {"w1": 0, "w1_scale": W1_B, "w2": W1_B + W1S_B, "w2_scale": W1_B + W1S_B + W2_B},
    }
    (args.store_dir / "store_meta.json").write_text(json.dumps(meta, indent=2))
    tot = sum((args.store_dir / f"layer{i:02d}.bin").stat().st_size for i in range(29))
    print(f"Built 29-layer MXFP4 store ({tot / 1024**3:.3f} GiB) in {time.time() - t0:.1f}s -> {args.store_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
