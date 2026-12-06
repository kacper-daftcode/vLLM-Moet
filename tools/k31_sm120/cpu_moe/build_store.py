"""The expert store's files for Kimi-K3.1-Pro: every routed expert of every MoE layer, sliced per TP rank, in the
checkpoint's own bytes (the kernel's record: w1 nibbles | w1 scales | w3 nibbles | w3 scales | w2 nibbles | w2 scales;
k31_mxfp4.py). The layout of the DeepSeek-V4.1 hybrid's store (tools/dsv41_5090/cpu_moe/build_store.py).

    K31_MODEL_DIR=<checkpoint dir> python build_store.py --out <dir> [--tp 8] [--layers 1-92] [--workers 4] [--check 8]

Writes <out>/rank<r>/layer<LL>.bin (896 records x 2,193,408 B = 1.83 GiB per file at TP8; 92 layers = 168 GiB per
rank, 1,347 GiB for the eight ranks - the size of the checkpoint's experts) and <out>/manifest.json (geometry, the
checkpoint path, the record layout, per file the sha1 of its first and last record). One pass over a layer's shard,
all ranks written; idempotent: a finished file (right size, manifest entry present) is skipped. --check re-reads N
random records per rank against the checkpoint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import k31_mxfp4 as K  # noqa: E402


def parse_range(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def fname(rank: int, layer: int) -> str:
    return f"rank{rank}/layer{layer:02d}.bin"


def sha1_of(a: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def _build_layer(job):
    layer, tp, out = job
    t0 = time.perf_counter()
    rb = K.record_bytes(tp)
    tmp = [os.path.join(out, fname(r, layer) + ".tmp") for r in range(tp)]
    maps = [np.memmap(p, dtype=np.uint8, mode="w+", shape=(K.E_PER_LAYER, rb)) for p in tmp]
    for e in range(K.E_PER_LAYER):
        t = K.expert_tensors(layer, e)
        for r in range(tp):
            maps[r][e] = K.build_record(K.slice_raw(t, r, tp))
    entries = {}
    for r in range(tp):
        entries[fname(r, layer)] = dict(layer=layer, rank=r, first_sha1=sha1_of(maps[r][0]), last_sha1=sha1_of(maps[r][-1]))
        maps[r].flush()
    del maps
    for r in range(tp):
        os.replace(tmp[r], os.path.join(out, fname(r, layer)))
    return layer, entries, time.perf_counter() - t0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--layers", default="1-92")
    ap.add_argument("--workers", type=int, default=4, help="layer-building processes (each maps one 17 GB shard and writes 17 GB)")
    ap.add_argument("--check", type=int, default=0, help="re-read N random records per rank against the checkpoint")
    args = ap.parse_args()
    layers = parse_range(args.layers)
    rb = K.record_bytes(args.tp)
    file_bytes = K.E_PER_LAYER * rb
    os.makedirs(args.out, exist_ok=True)
    for r in range(args.tp):
        os.makedirs(os.path.join(args.out, f"rank{r}"), exist_ok=True)
    mpath = os.path.join(args.out, "manifest.json")
    manifest = json.load(open(mpath)) if os.path.exists(mpath) else {}
    if manifest and (manifest.get("tp") != args.tp or manifest.get("record_bytes") != rb):
        raise SystemExit(f"{mpath}: a store of another geometry (tp {manifest.get('tp')}, record {manifest.get('record_bytes')})")
    ir = K.inter_r(args.tp)
    manifest.update(dict(model="Kimi-K3.1-Pro", checkpoint=K.model_dir(), tp=args.tp, experts=K.E_PER_LAYER, record_bytes=rb,
                         record_layout=f"w1n[{ir},{K.LATENT // 2}] w1s[{ir},{K.LATENT // 32}] w3n[{ir},{K.LATENT // 2}] "
                                       f"w3s[{ir},{K.LATENT // 32}] w2n[{K.LATENT},{ir // 2}] w2s[{K.LATENT},{ir // 32}]",
                         file_bytes=file_bytes))
    files = manifest.setdefault("files", {})

    def done(layer: int) -> bool:
        return all(fname(r, layer) in files and os.path.exists(os.path.join(args.out, fname(r, layer)))
                   and os.path.getsize(os.path.join(args.out, fname(r, layer))) == file_bytes for r in range(args.tp))

    todo = [layer for layer in layers if not done(layer)]
    print(f"store {args.out} (TP{args.tp}, record {rb:,} B): {len(layers) - len(todo)} layers present, {len(todo)} to build", flush=True)
    t_all = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(todo) or 1))) as ex:
        for layer, entries, secs in ex.map(_build_layer, [(layer, args.tp, args.out) for layer in todo]):
            files.update(entries)
            with open(mpath + ".tmp", "w") as f:
                json.dump(manifest, f, indent=1)
            os.replace(mpath + ".tmp", mpath)
            print(f"  layer {layer:2d}: {secs:5.1f} s ({args.tp * file_bytes / 2**30:.2f} GiB)", flush=True)
    print(f"built {len(todo)} layers in {time.perf_counter() - t_all:.0f} s", flush=True)

    bad = 0
    if args.check:
        rng = np.random.default_rng(0)
        for r in range(args.tp):
            for _ in range(args.check):
                layer = int(rng.choice(layers))
                e = int(rng.integers(K.E_PER_LAYER))
                with open(os.path.join(args.out, fname(r, layer)), "rb") as f:
                    f.seek(e * rb)
                    rec = np.frombuffer(f.read(rb), dtype=np.uint8)
                ok = np.array_equal(rec, K.record_from_checkpoint(layer, e, r, args.tp))
                bad += not ok
                print(f"  check rank {r} layer {layer} expert {e}: {'ok' if ok else 'MISMATCH'}", flush=True)
        print(f"check: {bad} mismatches")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
