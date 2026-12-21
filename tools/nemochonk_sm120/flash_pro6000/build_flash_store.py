#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build contiguous MXFP4 expert store for NemoChonk-Flash-422B-A24B (36 main + 1 MTP = 37 MoE layers).

Record layout per expert (11,698,176 B = 11.15625 MiB, exact checkpoint bytes, 64B-aligned):
  offset 0          : w1_weight       uint8 [7168, 768]   = 5,505,024 B
  offset 5,505,024  : w1_weight_scale uint8 [7168, 48]    =   344,064 B
  offset 5,849,088  : w2_weight       uint8 [1536, 3584]  = 5,505,024 B
  offset 11,354,112 : w2_weight_scale uint8 [1536, 224]   =   344,064 B
  total             :                                      11,698,176 B (11.15625 MiB)

Each layer file `layer{00..36}.bin` holds 512 records = 5,989,466,112 B (5.578125 GiB).
Total store size (37 layers): 221,610,246,144 B = 206.390625 GiB.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from safetensors import safe_open

CKPT_MOE_LAYERS = [
    5, 7, 9, 12, 14, 16, 19, 21, 23, 26, 28, 30,
    33, 35, 37, 40, 42, 44, 47, 49, 51, 53, 56, 58,
    60, 63, 65, 67, 70, 72, 74, 77, 79, 81, 84, 86,
]
assert len(CKPT_MOE_LAYERS) == 36

H_LATENT = 1536
N_INTER = 7168
NUM_EXPERTS = 512

W1_B = N_INTER * (H_LATENT // 2)     # 5,505,024
W1S_B = N_INTER * (H_LATENT // 32)   #   344,064
W2_B = H_LATENT * (N_INTER // 2)     # 5,505,024
W2S_B = H_LATENT * (N_INTER // 32)   #   344,064
REC_B = W1_B + W1S_B + W2_B + W2S_B
assert REC_B == 11698176


def build_one_layer(args: tuple[int, str, dict[str, str], Path, Path]) -> tuple[int, float]:
    l_ord, prefix, wmap, model_dir, out_dir = args
    t0 = time.time()
    out_path = out_dir / f"layer{l_ord:02d}.bin"
    expected_sz = NUM_EXPERTS * REC_B
    if out_path.is_file() and out_path.stat().st_size == expected_sz:
        return l_ord, 0.0

    buf = bytearray(expected_sz)
    mv = memoryview(buf)

    by_file: dict[str, list[tuple[int, int, str]]] = {}
    for e in range(NUM_EXPERTS):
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

    tmp_path = out_dir / f".layer{l_ord:02d}.bin.tmp"
    tmp_path.write_bytes(buf)
    tmp_path.rename(out_path)
    return l_ord, time.time() - t0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Build 206.39 GiB contiguous MXFP4 expert store for NemoChonk-Flash 1x/2x PRO 6000."
    )
    ap.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="Official NemoChonk-Flash-422B-A24B-Preview directory",
    )
    ap.add_argument(
        "--store-dir",
        type=Path,
        required=True,
        help="Output directory for layer00.bin..layer36.bin",
    )
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    args.store_dir.mkdir(parents=True, exist_ok=True)
    wmap = json.loads((args.model_dir / "consolidated.safetensors.index.json").read_text())["weight_map"]
    tasks = [
        (i, f"layers.{ckpt_l}", wmap, args.model_dir, args.store_dir)
        for i, ckpt_l in enumerate(CKPT_MOE_LAYERS)
    ]
    tasks.append((36, "mtp_layers.0", wmap, args.model_dir, args.store_dir))

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for l_ord, dt in ex.map(build_one_layer, tasks):
            if l_ord % 6 == 0 or l_ord == 36:
                print(f"  layer{l_ord:02d}.bin ready ({dt:.2f}s)", flush=True)

    meta = {
        "n_layers": 37,
        "main_layers": 36,
        "mtp_layer": 36,
        "ckpt_moe_layers": CKPT_MOE_LAYERS,
        "num_experts": NUM_EXPERTS,
        "hidden_size": H_LATENT,
        "intermediate_size": N_INTER,
        "record_bytes": REC_B,
        "offsets": {
            "w1": 0,
            "w1_scale": W1_B,
            "w2": W1_B + W1S_B,
            "w2_scale": W1_B + W1S_B + W2_B,
        },
    }
    (args.store_dir / "store_meta.json").write_text(json.dumps(meta, indent=2))
    tot = sum((args.store_dir / f"layer{i:02d}.bin").stat().st_size for i in range(37))
    print(f"Built 37-layer MXFP4 store ({tot / 1024**3:.3f} GiB) in {time.time() - t0:.1f}s -> {args.store_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
