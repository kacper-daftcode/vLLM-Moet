"""The Kimi-K3.1-Pro checkpoint and its expert store in the space of the checkpoint alone.

build_store.py's files hold every routed expert of a layer in the checkpoint's own bytes, sliced per TP rank; the
rank slices of an expert are a partition of its tensors. Once a layer's store files are complete, the shard that
holds the layer's experts is therefore rewritten without them: it keeps its other tensors and expert 0 (whose
parameter names vLLM's loader must see; the hybrid's store mode with ..._STORE_RESIDENTS=1 takes every routed
expert from the store). Nothing is lost: --restore rebuilds the original shard, byte for byte, from the shard's
saved header, the stripped shard and the store.

Per layer, in this order; a failed check stops the layer before anything is removed:
  1. the layer's store files exist with the right size (built with build_store.py's code if they do not);
  2. every expert's six tensors, reassembled from the rank files, equal the shard's bytes (all 896 experts);
  3. the store files are synced to the disk and their sha256 recorded (<store>/strip_state.json);
  4. the shard's header is saved (<headers>/<shard>.header: the length word and the JSON as they are in the file);
  5. the stripped shard is written beside the original, read back, and every kept tensor compared with the original;
  6. the stripped shard replaces the original (the checkpoint directory gets a STRIPPED.json that says so).

    K31_MODEL_DIR=<checkpoint dir> python strip_checkpoint.py --store <dir> --headers <dir> [--tp 8] [--layers 1-92]
        [--workers 4] [--floor-gib 200]
    ... --acceptance <layer> --manifest <file>   steps 1-5 and a restore from their outputs, nothing replaced: the
                                                 restored file's sha256 against the manifest's ("sha256  size  name")
    ... --restore <layer> --to <file> [--manifest <file>]

Running it again continues: a layer whose shard is already stripped and whose store files are complete is skipped.
A stripped checkpoint must not be fetched into again (a resumed download would append to the stripped shards).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import re
import shutil
import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_store as BS  # noqa: E402
import k31_mxfp4 as K  # noqa: E402

EXPERT = re.compile(r"^language_model\.model\.layers\.(\d+)\.block_sparse_moe\.experts\.(\d+)\.(w[123])\.weight_(packed|scale)$")
KEEP_EXPERT = 0
AXIS = dict(w1n=0, w1s=0, w3n=0, w3s=0, w2n=1, w2s=1)   # how the rank slices of a tensor join
EXPERT_TENSORS = 6 * K.E_PER_LAYER
MARKER = "STRIPPED.json"
CHUNK = 64 << 20


def read_header(path: str):
    """-> (the JSON's length, its bytes as they are in the file, the parsed tensors)."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        raw = f.read(n)
    header = json.loads(raw)
    header.pop("__metadata__", None)
    return n, raw, header


def by_offset(header: dict) -> list:
    return sorted(header.items(), key=lambda kv: kv[1]["data_offsets"][0])


def shard_path(layer: int) -> str:
    return os.path.join(K.model_dir(), K.layer_file(layer))


def header_path(headers: str, layer: int) -> str:
    return os.path.join(headers, K.layer_file(layer) + ".header")


def expert_entries(header: dict, layer: int) -> dict:
    """The header's expert tensors as {(expert, key)}: all of them must be this layer's."""
    out = {}
    for name in header:
        m = EXPERT.match(name)
        if m:
            assert int(m.group(1)) == layer, (name, layer)
            out[(int(m.group(2)), m.group(3) + ("n" if m.group(4) == "packed" else "s"))] = name
    return out


def store_maps(store: str, layer: int, tp: int) -> list:
    rb = K.record_bytes(tp)
    return [np.memmap(os.path.join(store, BS.fname(r, layer)), dtype=np.uint8, mode="r", shape=(K.E_PER_LAYER, rb)) for r in range(tp)]


def store_complete(store: str, layer: int, tp: int) -> bool:
    size = K.E_PER_LAYER * K.record_bytes(tp)
    return all(os.path.exists(p) and os.path.getsize(p) == size for p in (os.path.join(store, BS.fname(r, layer)) for r in range(tp)))


def expert_from_store(maps: list, expert: int, tp: int) -> dict:
    parts = [K.split_record(maps[r][expert], tp) for r in range(tp)]
    return {k: np.concatenate([p[k] for p in parts], axis=AXIS[k]) for k in AXIS}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def fsync_path(path: str) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def verify_store(store: str, layer: int, tp: int, path: str) -> int:
    """Experts whose tensors, reassembled from the store, differ from the (unstripped) shard at `path`."""
    n, _, header = read_header(path)
    names = expert_entries(header, layer)
    assert len(names) == EXPERT_TENSORS, f"{path}: {len(names)} expert tensors, expected {EXPERT_TENSORS}"
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    maps = store_maps(store, layer, tp)
    bad = 0
    for e in range(K.E_PER_LAYER):
        t = expert_from_store(maps, e, tp)
        for k, a in t.items():
            ent = header[names[(e, k)]]
            lo, hi = ent["data_offsets"]
            if list(a.shape) != ent["shape"] or not np.array_equal(a.reshape(-1), mm[8 + n + lo:8 + n + hi]):
                bad += 1
                break
    del mm, maps
    return bad


def write_stripped(path: str, out: str, layer: int) -> dict:
    """The shard at `path` without its routed experts but KEEP_EXPERT, written to `out` and compared with it."""
    n, _, header = read_header(path)
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    kept = [(k, v) for k, v in by_offset(header) if not EXPERT.match(k) or int(EXPERT.match(k).group(2)) == KEEP_EXPERT]
    new, off = {}, 0
    for k, v in kept:
        size = v["data_offsets"][1] - v["data_offsets"][0]
        new[k] = dict(dtype=v["dtype"], shape=v["shape"], data_offsets=[off, off + size])
        off += size
    raw = json.dumps(new, separators=(",", ":")).encode()
    raw += b" " * (-(8 + len(raw)) % 8)   # the data starts at a multiple of 8 bytes, as in the library's files
    with open(out, "wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        for k, v in kept:
            lo, hi = v["data_offsets"]
            for a in range(8 + n + lo, 8 + n + hi, CHUNK):
                f.write(mm[a:min(a + CHUNK, 8 + n + hi)])
        f.flush()
        os.fsync(f.fileno())
    # read back: the file's own header and every kept tensor against the original
    n2, _, h2 = read_header(out)
    assert os.path.getsize(out) == 8 + n2 + off and (8 + n2) % 8 == 0 and list(h2) == [k for k, _ in kept]
    m2 = np.memmap(out, dtype=np.uint8, mode="r")
    for k, v in kept:
        lo, hi = v["data_offsets"]
        l2, hi2 = h2[k]["data_offsets"]
        assert h2[k]["dtype"] == v["dtype"] and h2[k]["shape"] == v["shape"], k
        assert np.array_equal(m2[8 + n2 + l2:8 + n2 + hi2], mm[8 + n + lo:8 + n + hi]), f"{out}: {k} differs from the original"
    removed = len(header) - len(kept)
    assert removed == EXPERT_TENSORS - 6 and len(expert_entries(h2, layer)) == 6, (removed, len(kept))
    del mm, m2
    return dict(kept=len(kept), removed=removed, bytes=8 + n2 + off)


def library_check(path: str, layer: int) -> str:
    """The safetensors library reads the stripped file (when the library and torch are there)."""
    try:
        import torch
        from safetensors import safe_open
    except ImportError as ex:
        return f"skipped ({ex.name} not installed)"
    n, _, header = read_header(path)
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    with safe_open(path, framework="pt") as f:
        keys = list(f.keys())
        assert sorted(keys) == sorted(header), "the library lists other tensors than the header"
        order = by_offset(header)
        probe = [order[0][0], order[len(order) // 2][0], order[-1][0], K.expert_name(layer, KEEP_EXPERT, "w2", "packed")]
        for k in probe:
            t = f.get_tensor(k)
            lo, hi = header[k]["data_offsets"]
            got = t.contiguous().view(torch.uint8).reshape(-1).numpy() if t.dtype != torch.uint8 else t.reshape(-1).numpy()
            assert list(t.shape) == header[k]["shape"] and np.array_equal(got, mm[8 + n + lo:8 + n + hi]), k
    return f"{len(keys)} tensors listed, {len(probe)} read and equal"


def restore(store: str, headers: str, layer: int, tp: int, to: str, stripped: str | None = None) -> str:
    """The original shard of `layer` from its saved header, the stripped shard and the store -> sha256 of `to`."""
    with open(header_path(headers, layer), "rb") as f:
        head = f.read()
    (n,) = struct.unpack("<Q", head[:8])
    assert len(head) == 8 + n
    header = json.loads(head[8:])
    header.pop("__metadata__", None)
    names = expert_entries(header, layer)
    assert len(names) == EXPERT_TENSORS
    size = 8 + n + max(v["data_offsets"][1] for v in header.values())
    src = stripped or shard_path(layer)
    n2, _, h2 = read_header(src)
    m2 = np.memmap(src, dtype=np.uint8, mode="r")
    out = np.memmap(to, dtype=np.uint8, mode="w+", shape=(size,))
    out[:8 + n] = np.frombuffer(head, dtype=np.uint8)
    for k, v in header.items():
        if not EXPERT.match(k):
            lo, hi = v["data_offsets"]
            l2, hi2 = h2[k]["data_offsets"]
            out[8 + n + lo:8 + n + hi] = m2[8 + n2 + l2:8 + n2 + hi2]
    maps = store_maps(store, layer, tp)
    for e in range(K.E_PER_LAYER):
        for k, a in expert_from_store(maps, e, tp).items():
            lo, hi = header[names[(e, k)]]["data_offsets"]
            out[8 + n + lo:8 + n + hi] = a.reshape(-1)
    out.flush()
    del out, m2, maps
    return sha256_file(to)


def manifest_sha(manifest: str, name: str) -> str | None:
    with open(manifest) as f:
        for line in f:
            parts = line.split()
            if len(parts) == 3 and parts[2] == name:
                return parts[0]
    return None


def is_stripped(path: str, layer: int) -> bool:
    _, _, header = read_header(path)
    count = len(expert_entries(header, layer))
    if count not in (6, EXPERT_TENSORS):
        raise RuntimeError(f"{path}: {count} expert tensors - neither a full nor a stripped shard")
    return count == 6


def convert_layer(job):
    """Steps 1-6 for one layer (in a process of its own: its mappings of the replaced file go with it)."""
    layer, tp, store, headers, floor_gib, replace = job
    t0 = time.perf_counter()
    path = shard_path(layer)
    out = dict(layer=layer, shard=os.path.basename(path), entries=None)
    if is_stripped(path, layer):
        if not store_complete(store, layer, tp):
            raise RuntimeError(f"layer {layer}: the shard is stripped but the store files are not complete")
        return dict(out, status="already stripped")
    free = shutil.disk_usage(store).free / 2**30
    if free < floor_gib:
        raise RuntimeError(f"layer {layer}: {free:.0f} GiB free, the floor is {floor_gib} GiB")
    if not store_complete(store, layer, tp):
        _, out["entries"], _ = BS._build_layer((layer, tp, store))
    t1 = time.perf_counter()
    bad = verify_store(store, layer, tp, path)
    if bad:
        raise RuntimeError(f"layer {layer}: {bad} experts of the store differ from the shard - nothing removed")
    t2 = time.perf_counter()
    sums = {}
    for r in range(tp):
        p = os.path.join(store, BS.fname(r, layer))
        fsync_path(p)
        sums[BS.fname(r, layer)] = sha256_file(p)
        fsync_path(os.path.dirname(p))
    os.makedirs(headers, exist_ok=True)
    n, raw, _ = read_header(path)
    hp = header_path(headers, layer)
    with open(hp + ".tmp", "wb") as f:
        f.write(struct.pack("<Q", n))
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    os.replace(hp + ".tmp", hp)
    fsync_path(headers)
    t3 = time.perf_counter()
    original = os.path.getsize(path)
    tmp = path + ".stripped.tmp"
    facts = write_stripped(path, tmp, layer)
    lib = library_check(tmp, layer)
    out.update(status="stripped" if replace else "checked", original_bytes=original, stripped_bytes=facts["bytes"], kept=facts["kept"],
               removed=facts["removed"], library=lib, store_sha256=sums,
               seconds=dict(build=round(t1 - t0, 1), verify=round(t2 - t1, 1), sync_sha=round(t3 - t2, 1)))
    if replace:
        os.replace(tmp, path)
        fsync_path(os.path.dirname(path))
    else:
        out["stripped_tmp"] = tmp
    out["seconds"]["strip"] = round(time.perf_counter() - t3, 1)
    return out


def save_json(path: str, obj) -> None:
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(path + ".tmp", path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--headers", required=True, help="where the original shard headers are kept (needed to restore)")
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--layers", default="1-92")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--floor-gib", type=float, default=200.0, help="no layer is started with less free space than this")
    ap.add_argument("--acceptance", type=int, help="a layer: every step but the replacement, then a restore from the outputs")
    ap.add_argument("--restore", type=int, help="a layer: rebuild its original shard into --to")
    ap.add_argument("--to")
    ap.add_argument("--manifest", help='lines "sha256  size  name" of the original shards')
    args = ap.parse_args()
    rb = K.record_bytes(args.tp)
    mpath = os.path.join(args.store, "manifest.json")
    spath = os.path.join(args.store, "strip_state.json")

    if args.restore is not None:
        assert args.to, "--restore needs --to"
        name = K.layer_file(args.restore)
        got = restore(args.store, args.headers, args.restore, args.tp, args.to)
        want = manifest_sha(args.manifest, name) if args.manifest else None
        print(f"layer {args.restore}: {name} restored to {args.to}: sha256 {got}" + ("" if want is None else f" - {'the' if got == want else 'NOT the'} manifest's"))
        return 0 if want in (None, got) else 1

    if args.acceptance is not None:
        layer = args.acceptance
        name = K.layer_file(layer)
        want = manifest_sha(args.manifest, name) if args.manifest else None
        assert want, "--acceptance needs --manifest with the shard's sha256"
        res = convert_layer((layer, args.tp, args.store, args.headers, args.floor_gib, False))
        if res["status"] != "checked":
            print(f"layer {layer}: {res['status']} - nothing to accept")
            return 1
        tmp = res.pop("stripped_tmp")
        to = shard_path(layer) + ".restored.tmp"
        try:
            got = restore(args.store, args.headers, layer, args.tp, to, stripped=tmp)
            same_size = os.path.getsize(to) == res["original_bytes"]
        finally:
            for p in (tmp, to):
                if os.path.exists(p):
                    os.remove(p)
        ok = got == want and same_size
        print(f"layer {layer} ({name}): store verified against the shard (896 experts), stripped copy {res['stripped_bytes']:,} B of "
              f"{res['original_bytes']:,} B ({res['kept']} tensors kept, {res['removed']} removed), library: {res['library']}; "
              f"seconds {res['seconds']}")
        print(f"restored from the header, the stripped copy and the store: sha256 {got} - {'the' if got == want else 'NOT the'} manifest's; "
              f"size {'equal' if same_size else 'DIFFERENT'}")
        print("ACCEPTED: nothing was replaced" if ok else "FAILED")
        return 0 if ok else 1

    layers = BS.parse_range(args.layers)
    os.makedirs(args.store, exist_ok=True)
    for r in range(args.tp):
        os.makedirs(os.path.join(args.store, f"rank{r}"), exist_ok=True)
    manifest = json.load(open(mpath)) if os.path.exists(mpath) else {}
    if manifest and (manifest.get("tp") != args.tp or manifest.get("record_bytes") != rb):
        raise SystemExit(f"{mpath}: a store of another geometry")
    ir = K.inter_r(args.tp)
    manifest.update(dict(model="Kimi-K3.1-Pro", checkpoint=K.model_dir(), tp=args.tp, experts=K.E_PER_LAYER, record_bytes=rb,
                         record_layout=f"w1n[{ir},{K.LATENT // 2}] w1s[{ir},{K.LATENT // 32}] w3n[{ir},{K.LATENT // 2}] "
                                       f"w3s[{ir},{K.LATENT // 32}] w2n[{K.LATENT},{ir // 2}] w2s[{K.LATENT},{ir // 32}]",
                         file_bytes=K.E_PER_LAYER * rb))
    files = manifest.setdefault("files", {})
    state = json.load(open(spath)) if os.path.exists(spath) else {}
    marker = os.path.join(K.model_dir(), MARKER)
    note = json.load(open(marker)) if os.path.exists(marker) else dict(
        note="The routed experts of the layers listed here were moved to the expert store: the shards keep their other tensors and "
             "expert 0. strip_checkpoint.py --restore rebuilds an original shard from the saved header, the stripped shard and "
             "the store. Do not resume a download into this directory.",
        store=os.path.abspath(args.store), headers=os.path.abspath(args.headers), tp=args.tp, kept_expert=KEEP_EXPERT, layers=[])
    save_json(marker, note)   # before the first replacement: whoever fetches into the directory sees it
    print(f"{len(layers)} layers, {args.workers} at a time; store {args.store} (TP{args.tp}); free {shutil.disk_usage(args.store).free / 2**30:.0f} GiB, "
          f"floor {args.floor_gib:.0f} GiB", flush=True)
    t_all, done, failed = time.perf_counter(), 0, 0
    jobs = [(layer, args.tp, args.store, args.headers, args.floor_gib, True) for layer in layers]
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=max(1, args.workers), mp_context=ctx, max_tasks_per_child=1) as ex:
        futures = [(job[0], ex.submit(convert_layer, job)) for job in jobs]
        for layer, fut in futures:
            try:
                res = fut.result()
            except Exception as ex_:   # the layer is left as it was; the others go on
                failed += 1
                print(f"  layer {layer:2d}: FAILED - {type(ex_).__name__}: {ex_}", flush=True)
                continue
            if res.get("entries"):
                files.update(res.pop("entries"))
                save_json(mpath, manifest)
            res.pop("entries", None)
            if res["status"] == "stripped":
                state[str(layer)] = res
                save_json(spath, state)
                if layer not in note["layers"]:
                    note["layers"] = sorted(note["layers"] + [layer])
                    save_json(marker, note)
                done += 1
                print(f"  layer {layer:2d}: {res['shard']} {res['original_bytes'] / 2**30:.2f} -> {res['stripped_bytes'] / 2**30:.2f} GiB; "
                      f"seconds {res['seconds']}; library: {res['library']}; free {shutil.disk_usage(args.store).free / 2**30:.0f} GiB", flush=True)
            else:
                if layer not in note["layers"]:
                    note["layers"] = sorted(note["layers"] + [layer])
                    save_json(marker, note)
                print(f"  layer {layer:2d}: {res['status']}", flush=True)
    print(f"{done} layers stripped, {failed} failed, in {time.perf_counter() - t_all:.0f} s; free {shutil.disk_usage(args.store).free / 2**30:.0f} GiB", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
