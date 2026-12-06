"""Kimi-K3.1-Pro's MXFP4 routed experts: checkpoint access and the slice record (numpy only, no torch).

The checkpoint (compressed-tensors `mxfp4-pack-quantized`) stores every routed expert of the 92 MoE layers as

    language_model.model.layers.{L}.block_sparse_moe.experts.{E}.w{1,2,3}.weight_packed   uint8 [out, in / 2]
    language_model.model.layers.{L}.block_sparse_moe.experts.{E}.w{1,2,3}.weight_scale    uint8 [out, in / 32]

with w1 = gate [3072, 3584], w3 = up [3072, 3584], w2 = down [3584, 3072] (vLLM's kimi_k3 loader: gate w1, down w2,
up w3): e2m1 codes, two per byte (low nibble = the even input index), and one ue8m0 scale byte per 32 inputs
(value 2^(byte - 127)). L = 1..92 (layer 0 is dense), E = 0..895, top-16 routing.

Slice record = one TP rank's slice of one expert in the checkpoint's own bytes, in the order of the DeepSeek-V4.1
hybrid's record (tools/dsv41_5090/cpu_moe/dsv41_b12x.py), with I = 3072 / TP intermediate rows per rank:

    w1n [I, 1792] | w1s [I, 112] | w3n [I, 1792] | w3s [I, 112] | w2n [3584, I / 2] | w2s [3584, I / 32]

Rank r holds the intermediate rows (w1, w3) and columns (w2) [r I, (r + 1) I) - vLLM's TP sharding of the experts.
2,193,408 B at TP8, 4,386,816 B at TP4; the eight (four) slices of an expert are a partition of its 17,547,264 B.

    K31_MODEL_DIR=<checkpoint dir> python k31_mxfp4.py [--layer 1] [--expert 0]     # a self-check on one expert
"""
from __future__ import annotations

import json
import os
import struct

import numpy as np

MODEL_DIR = os.environ.get("K31_MODEL_DIR", "")
LATENT = 3584            # the routed experts' input / output size (the latent MoE dimension)
INTER = 3072             # intermediate size of one expert
E_PER_LAYER = 896
TOPK = 16
MOE_LAYERS = list(range(1, 93))
EXPERT_BYTES = 3 * (INTER * LATENT // 2 + INTER * LATENT // 32)   # 17,547,264

# e2m1: sign in bit 3, then {0, 0.5, 1, 1.5, 2, 3, 4, 6}
E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)

_INDEX: dict | None = None
_SHARDS: dict[str, "Shard"] = {}


class Shard:
    """One safetensors file, memory-mapped read-only."""

    def __init__(self, path: str):
        self.path = path
        with open(path, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            self.header = json.loads(f.read(n))
        self.header.pop("__metadata__", None)
        self.base = 8 + n
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")

    def tensor(self, name: str) -> np.ndarray:
        e = self.header[name]
        b, t = e["data_offsets"]
        assert e["dtype"] == "U8", (name, e["dtype"])
        return self.mm[self.base + b:self.base + t].reshape(e["shape"])


def model_dir() -> str:
    if not MODEL_DIR:
        raise RuntimeError("set K31_MODEL_DIR to the Kimi-K3.1-Pro checkpoint directory")
    return MODEL_DIR


def index() -> dict:
    global _INDEX
    if _INDEX is None:
        with open(os.path.join(model_dir(), "model.safetensors.index.json")) as f:
            _INDEX = json.load(f)["weight_map"]
    return _INDEX


def shard_of(name: str) -> Shard:
    fn = index()[name]
    if fn not in _SHARDS:
        _SHARDS[fn] = Shard(os.path.join(model_dir(), fn))
    return _SHARDS[fn]


def expert_name(layer: int, expert: int, w: str, kind: str) -> str:
    return f"language_model.model.layers.{layer}.block_sparse_moe.experts.{expert}.{w}.weight_{kind}"


def layer_file(layer: int) -> str:
    """The shard that holds the layer's experts (every expert of a layer sits in one file)."""
    return index()[expert_name(layer, 0, "w1", "packed")]


def expert_tensors(layer: int, expert: int) -> dict:
    """The six tensors of one expert as views into the mapped shard: w{1,3}n [3072, 1792], w{1,3}s [3072, 112],
    w2n [3584, 1536], w2s [3584, 96]."""
    out = {}
    for w in ("w1", "w2", "w3"):
        for kind, key in (("packed", "n"), ("scale", "s")):
            name = expert_name(layer, expert, w, kind)
            out[w + key] = shard_of(name).tensor(name)
    assert out["w1n"].shape == (INTER, LATENT // 2) and out["w1s"].shape == (INTER, LATENT // 32)
    assert out["w3n"].shape == (INTER, LATENT // 2) and out["w3s"].shape == (INTER, LATENT // 32)
    assert out["w2n"].shape == (LATENT, INTER // 2) and out["w2s"].shape == (LATENT, INTER // 32)
    return out


def inter_r(tp: int) -> int:
    assert INTER % tp == 0 and (INTER // tp) % 32 == 0, f"TP {tp}: the slice must be a multiple of 32 rows"
    return INTER // tp


def record_bytes(tp: int) -> int:
    return EXPERT_BYTES // tp


def slice_raw(t: dict, rank: int, tp: int) -> dict:
    """Rank `rank`'s slice of an expert's tensors (views)."""
    ir = inter_r(tp)
    r0, r1 = ir * rank, ir * (rank + 1)
    return dict(w1n=t["w1n"][r0:r1], w1s=t["w1s"][r0:r1], w3n=t["w3n"][r0:r1], w3s=t["w3s"][r0:r1],
                w2n=t["w2n"][:, r0 // 2:r1 // 2], w2s=t["w2s"][:, r0 // 32:r1 // 32])


def build_record(raw: dict) -> np.ndarray:
    rec = np.concatenate([np.ascontiguousarray(raw[k]).reshape(-1) for k in ("w1n", "w1s", "w3n", "w3s", "w2n", "w2s")])
    return rec


def split_record(rec: np.ndarray, tp: int) -> dict:
    ir = inter_r(tp)
    out, o = {}, 0
    for name, shape in (("w1n", (ir, LATENT // 2)), ("w1s", (ir, LATENT // 32)), ("w3n", (ir, LATENT // 2)),
                        ("w3s", (ir, LATENT // 32)), ("w2n", (LATENT, ir // 2)), ("w2s", (LATENT, ir // 32))):
        n = shape[0] * shape[1]
        out[name] = rec[o:o + n].reshape(shape)
        o += n
    assert o == rec.size == record_bytes(tp), (o, rec.size, record_bytes(tp))
    return out


def record_from_checkpoint(layer: int, expert: int, rank: int, tp: int) -> np.ndarray:
    rec = build_record(slice_raw(expert_tensors(layer, expert), rank, tp))
    assert rec.size == record_bytes(tp)
    return rec


def random_record(rng: np.random.Generator, tp: int, scale_lo: int = 118, scale_hi: int = 126) -> np.ndarray:
    """A synthetic slice: uniform nibbles with -0 canonicalized to +0 (as vLLM's b12x path does before the kernels
    see the weights) and ue8m0 scales in [lo, hi]."""
    n = record_bytes(tp)
    ir = inter_r(tp)
    rec = rng.integers(0, 256, n, dtype=np.uint8)
    rec[(rec & 0x0F) == 0x08] &= 0xF0
    rec[(rec & 0xF0) == 0x80] &= 0x0F
    r = split_record(rec, tp)
    for k, shape in (("w1s", (ir, LATENT // 32)), ("w3s", (ir, LATENT // 32)), ("w2s", (LATENT, ir // 32))):
        r[k][...] = rng.integers(scale_lo, scale_hi + 1, shape, dtype=np.uint8)
    return rec


def dequant(nib: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """nibbles [rows, K / 2] + scale bytes [rows, K / 32] -> fp32 [rows, K]."""
    rows, half = nib.shape
    codes = np.empty((rows, half * 2), dtype=np.uint8)
    codes[:, 0::2] = nib & 15
    codes[:, 1::2] = nib >> 4
    sc = np.ldexp(np.float32(1.0), scales.astype(np.int32) - 127).astype(np.float32)
    return E2M1[codes] * np.repeat(sc, 32, axis=1)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--expert", type=int, default=0)
    args = ap.parse_args()
    t = expert_tensors(args.layer, args.expert)
    print(f"layer {args.layer} expert {args.expert} in {layer_file(args.layer)}: " + ", ".join(f"{k} {v.shape}" for k, v in t.items()))
    total = sum(v.size for v in t.values())
    assert total == EXPERT_BYTES, (total, EXPERT_BYTES)
    for tp in (8, 4):
        recs = [record_from_checkpoint(args.layer, args.expert, r, tp) for r in range(tp)]
        assert all(r.size == record_bytes(tp) for r in recs)
        # the slices are a partition of the expert: reassembling them gives the checkpoint's tensors back
        parts = [split_record(r, tp) for r in recs]
        for k, axis in (("w1n", 0), ("w1s", 0), ("w3n", 0), ("w3s", 0), ("w2n", 1), ("w2s", 1)):
            assert np.array_equal(np.concatenate([p[k] for p in parts], axis=axis), t[k]), (tp, k)
        print(f"TP{tp}: record {record_bytes(tp):,} B, {tp} slices reassemble to the expert's {EXPERT_BYTES:,} B")
    for w in ("w1", "w3", "w2"):
        m = dequant(np.asarray(t[w + "n"]), np.asarray(t[w + "s"]))
        codes = np.concatenate([np.asarray(t[w + "n"]) & 15, np.asarray(t[w + "n"]) >> 4]).ravel()
        hist = np.bincount(codes, minlength=16)
        print(f"{w}: shape {m.shape}, rms {float(np.sqrt(np.mean(m.astype(np.float64) ** 2))):.5f}, max |w| {float(np.abs(m).max()):.4f}, "
              f"scale bytes {int(t[w + 's'].min())}..{int(t[w + 's'].max())}, zero codes {100 * (hist[0] + hist[8]) / codes.size:.1f} % "
              f"(-0: {hist[8]}), |code| = 6: {100 * (hist[7] + hist[15]) / codes.size:.2f} %")
