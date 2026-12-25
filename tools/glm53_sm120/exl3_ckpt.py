#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""exl3_ckpt — loader of the routed-expert tensors of an exllamav3 EXL3 checkpoint, straight from the
checkpoint's own shards: no repack, no second copy on disk.

Supports both uniform-K layers (all experts in a layer share one bit-width K) and per-expert mixed-K
layers (e.g. EXL3 3.08 where each expert independently uses K=3 or K=4 inside the same layer).
K per expert is read directly from each expert's `.trellis` tensor shape (`shape[2] // 16`); nothing
about K is configured externally.

Checkpoint layout (written by exllamav3 or `build_exl3_mixed_ckpt.py`):
    model.safetensors.index.json   weight_map: tensor name -> shard file
    *.safetensors
    model.{layers,language_model.layers}.{L}.mlp.experts.{E}.{gate_proj,up_proj,down_proj}.{trellis,suh,svh,mul1}
      trellis int16 [in/16][out/16][16*K]   suh fp16 [in]   svh fp16 [out]   mul1 int32 = 0x83DCD12D

What the decode-wave / x4c canons need: the trellis exactly as stored, viewed as uint32 words, at an
address aligned to 8 bytes (K <= 4) or 16 bytes (K = 5, 6). Every tensor is placed into a contiguous
per-(layer, K) device arena (expert-major within each K, stride a multiple of 16 bytes). That is a
load-time layout, not a repack: the bytes on the device are the bytes of the file.

TP rank slice (each card holds I/TP of every expert): rank r of `tp` takes
    gate / up  trellis[:, r*I/(16 tp) : (r+1)*I/(16 tp), :]   svh[r*I/tp : (r+1)*I/tp], suh whole
    down       trellis[r*I/(16 tp) : (r+1)*I/(16 tp)]         suh[r*I/tp : (r+1)*I/tp], svh whole
I/tp must be a multiple of 128 (the Hadamard block), so tp in {1, 2, 4, 8, 16} at I = 2048.

The pointer table of a layer, `ptab` int64 (9, E) on the device, rows
    0 g.trellis 1 u.trellis 2 g.suh 3 u.suh 4 g.svh 5 u.svh 6 d.trellis 7 d.suh 8 d.svh
is what `exl3_wave_wide_build_slots` / `exl3_decode_wave_wide_topk` / `exl3_wide_layer_mixed_c` take.

Depends on numpy only for the index and the CPU path; torch only in `Exl3LayerStore`.
"""
from __future__ import annotations

import json
import mmap
import os
import re
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

MUL1 = 0x83DCD12D
PROJ = ("gate_proj", "up_proj", "down_proj")
PTAB_ROWS = ("g.trellis", "u.trellis", "g.suh", "u.suh", "g.svh", "u.svh", "d.trellis", "d.suh", "d.svh")
_NAME = re.compile(
    r"^model\.(?:language_model\.)?layers\.(\d+)\.mlp\.experts\.(\d+)\."
    r"(gate_proj|up_proj|down_proj)\.(trellis|suh|svh|mul1)$"
)
_DT = {"I16": np.int16, "F16": np.float16, "I32": np.int32}


def encode_layer_bits_tag(bits_set: tuple[int, ...]) -> int:
    """Compact integer tag for logging/API compatibility: `3` or `4` when uniform, `34` when mixed (3, 4)."""
    if len(bits_set) == 1:
        return int(bits_set[0])
    tag = 0
    for b in bits_set:
        tag = tag * 10 + int(b)
    return tag


class Exl3Checkpoint:
    """Index of the routed-expert tensors of one checkpoint directory (headers only; no tensor data is
    read until asked). Thread-safe for reading."""

    def __init__(self, model_dir: str):
        self.dir = model_dir
        with open(os.path.join(model_dir, "model.safetensors.index.json")) as f:
            wm = json.load(f)["weight_map"]
        self._shard_of: dict[int, str | None] = {}
        self._shards_of: dict[int, set[str]] = {}
        self._prefix_of: dict[int, str] = {}
        prefix_counts: dict[str, int] = {}
        per: dict[int, set[int]] = {}
        for name, shard in wm.items():
            m = _NAME.match(name)
            if not m:
                continue
            L, e = int(m.group(1)), int(m.group(2))
            pfx = (
                "model.language_model.layers."
                if name.startswith("model.language_model.layers.")
                else "model.layers."
            )
            if L in self._prefix_of:
                assert self._prefix_of[L] == pfx, (
                    f"layer {L}: conflicting tensor prefixes {self._prefix_of[L]!r} vs {pfx!r}"
                )
            else:
                self._prefix_of[L] = pfx
            prefix_counts[pfx] = prefix_counts.get(pfx, 0) + 1
            per.setdefault(L, set()).add(e)
            self._shards_of.setdefault(L, set()).add(shard)
            if self._shard_of.setdefault(L, shard) != shard:
                self._shard_of[L] = None
        self._layer_prefix: str = (
            max(prefix_counts.items(), key=lambda kv: kv[1])[0]
            if prefix_counts
            else "model.layers."
        )
        self._wm = wm
        self.num_experts = {L: len(v) for L, v in per.items()}
        for L, v in per.items():
            assert v == set(range(len(v))), f"layer {L}: expert ids are not 0..{len(v) - 1}"
        self._hdr: dict[str, tuple[dict, int]] = {}
        self._lock = threading.Lock()
        self._meta: dict[int, dict] = {}
        self._maps: dict[str, tuple[object, mmap.mmap]] = {}

    # ---- index ----
    def layers(self):
        return sorted(self.num_experts)

    def layer_prefix(self, layer: int) -> str:
        """Return checkpoint tensor prefix for `layer` ('model.layers.' or 'model.language_model.layers.')."""
        pof = getattr(self, "_prefix_of", None)
        if pof and layer in pof:
            return pof[layer]
        return getattr(self, "_layer_prefix", "model.layers.")

    def _experts_prefix(self, layer: int) -> str:
        return f"{self.layer_prefix(layer)}{layer}.mlp.experts."

    def _header(self, shard: str):
        with self._lock:
            if shard not in self._hdr:
                with open(os.path.join(self.dir, shard), "rb") as f:
                    n = struct.unpack("<Q", f.read(8))[0]
                    self._hdr[shard] = (json.loads(f.read(n)), 8 + n)
            return self._hdr[shard]

    def tensor(self, name: str):
        """-> (shard, absolute byte offset, nbytes, dtype, shape)"""
        shard = self._wm[name]
        h, base = self._header(shard)
        m = h[name]
        o0, o1 = m["data_offsets"]
        return shard, base + o0, o1 - o0, _DT[m["dtype"]], tuple(m["shape"])

    def layer_meta(self, layer: int) -> dict:
        """Geometry and per-expert K widths of a layer from safetensors headers."""
        if layer not in self._meta:
            E = self.num_experts[layer]
            p = self._experts_prefix(layer)
            g0 = self.tensor(f"{p}0.gate_proj.trellis")[4]
            H, I = g0[0] * 16, g0[1] * 16
            expert_bits: list[int] = []
            for e in range(E):
                g = self.tensor(f"{p}{e}.gate_proj.trellis")[4]
                u = self.tensor(f"{p}{e}.up_proj.trellis")[4]
                d = self.tensor(f"{p}{e}.down_proj.trellis")[4]
                assert g == u and g[:2] == (H // 16, I // 16) and g[2] % 16 == 0 and d[2] == g[2], \
                    f"layer {layer} expert {e}: gate {g} up {u} down {d} mismatch"
                assert d[:2] == (I // 16, H // 16), \
                    f"layer {layer} expert {e}: down {d} is not transpose of ({H//16}, {I//16})"
                expert_bits.append(int(g[2] // 16))
            bits_set = tuple(sorted(set(expert_bits)))
            counts_by_k = {b: expert_bits.count(b) for b in bits_set}
            self._meta[layer] = dict(
                bits=encode_layer_bits_tag(bits_set),
                bits_set=bits_set,
                is_mixed=len(bits_set) > 1,
                expert_bits=tuple(expert_bits),
                counts_by_k=counts_by_k,
                H=H,
                I=I,
                E=E,
                shard=self._shard_of[layer],
                shards=tuple(sorted(self._shards_of.get(layer, ()))),
            )
        return self._meta[layer]

    def layer_bits(self, layer: int) -> int:
        return self.layer_meta(layer)["bits"]

    def layer_bits_set(self, layer: int) -> tuple[int, ...]:
        return self.layer_meta(layer)["bits_set"]

    def bits_table(self) -> dict[int, int]:
        return {L: self.layer_bits(L) for L in self.layers()}

    def layer_bytes(self, layer: int, tp: int = 1, n_experts: int | None = None):
        """Device bytes of one rank's share of a layer: (trellis, scales)."""
        m = self.layer_meta(layer)
        H, I = m["H"], m["I"] // tp
        per_bit_tr = 3 * (H // 16) * (I // 16) * 16 * 2
        sc_per_e = 2 * (H + I) * 2 + (I + H) * 2
        if n_experts is None:
            tr = sum(b * per_bit_tr for b in m["expert_bits"])
            sc = m["E"] * sc_per_e
        else:
            eb = m["expert_bits"][:n_experts]
            tr = sum(b * per_bit_tr for b in eb)
            sc = len(eb) * sc_per_e
        return tr, sc

    # ---- data ----
    def _map(self, shard: str):
        with self._lock:
            if shard not in self._maps:
                f = open(os.path.join(self.dir, shard), "rb")
                self._maps[shard] = (f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))
            return self._maps[shard][1]

    def view(self, name: str):
        """Read-only numpy view of a tensor inside the mapped shard (no copy)."""
        shard, off, nb, dt, shape = self.tensor(name)
        a = np.frombuffer(self._map(shard), dtype=dt, count=nb // np.dtype(dt).itemsize, offset=off)
        return a.reshape(shape) if shape else a

    def check_mul1(self, layer: int, e: int):
        p = f"{self._experts_prefix(layer)}{e}."
        for pr in PROJ:
            v = int(self.view(p + pr + ".mul1").astype(np.uint32).reshape(-1)[0])
            if v != MUL1:
                raise ValueError(f"{p}{pr}: mul1 = {v:#x}: not the MUL1 codebook ({MUL1:#x}); "
                                 "the decode-wave canons of this tier serve MUL1 only")

    def expert_numpy(self, layer: int, e: int, tp: int = 1, rank: int = 0):
        """Tensors of one expert as numpy copies in the canons' layout."""
        m = self.layer_meta(layer)
        self.check_mul1(layer, e)
        n = m["I"] // tp
        assert m["I"] % tp == 0 and n % 128 == 0, f"I/tp = {m['I']}/{tp} must be a multiple of 128"
        ts, sl = slice(rank * n // 16, (rank + 1) * n // 16), slice(rank * n, (rank + 1) * n)
        p = f"{self._experts_prefix(layer)}{e}."
        v = self.view
        return dict(
            bits=m["expert_bits"][e],
            g=np.ascontiguousarray(v(p + "gate_proj.trellis")[:, ts]),
            u=np.ascontiguousarray(v(p + "up_proj.trellis")[:, ts]),
            d=np.ascontiguousarray(v(p + "down_proj.trellis")[ts]),
            g_suh=np.array(v(p + "gate_proj.suh")), g_svh=np.array(v(p + "gate_proj.svh")[sl]),
            u_suh=np.array(v(p + "up_proj.suh")), u_svh=np.array(v(p + "up_proj.svh")[sl]),
            d_suh=np.array(v(p + "down_proj.suh")[sl]), d_svh=np.array(v(p + "down_proj.svh")),
        )

    def layer_spans(self, layer: int) -> list[tuple[str, int, int]]:
        """-> list of (shard, lo, hi) byte spans touched by this layer's routed-expert tensors."""
        m = self.layer_meta(layer)
        p = self._experts_prefix(layer)
        spans: dict[str, list[int]] = {}
        for e in range(m["E"]):
            for pr in PROJ:
                for part in ("suh", "svh", "mul1", "trellis"):
                    sh, off, nb, _, _ = self.tensor(f"{p}{e}.{pr}.{part}")
                    if sh not in spans:
                        spans[sh] = [off, off + nb]
                    else:
                        if off < spans[sh][0]:
                            spans[sh][0] = off
                        if off + nb > spans[sh][1]:
                            spans[sh][1] = off + nb
        return [(sh, lo, hi) for sh, (lo, hi) in spans.items()]

    def layer_span(self, layer: int):
        """-> (shard, lo, hi) for single-shard layers (backwards-compatible)."""
        m = self.layer_meta(layer)
        assert m["shard"] is not None, f"layer {layer} is split over shards"
        spans = self.layer_spans(layer)
        assert len(spans) == 1
        return spans[0]

    def drop_cache(self, layer: int):
        """Release page-cache pages of this layer's expert tensors across all referenced shards."""
        for shard, lo, hi in self.layer_spans(layer):
            ent = self._maps.get(shard)
            if ent is None:
                continue
            f, mm = ent
            a, b = (lo + 4095) & ~4095, hi & ~4095
            if b <= a:
                continue
            if hasattr(mm, "madvise") and hasattr(mmap, "MADV_DONTNEED"):
                mm.madvise(mmap.MADV_DONTNEED, a, b - a)
            if hasattr(os, "posix_fadvise"):
                os.posix_fadvise(f.fileno(), a, b - a, os.POSIX_FADV_DONTNEED)

    def close(self):
        with self._lock:
            for f, mm in self._maps.values():
                try:
                    mm.close()
                except BufferError:
                    pass
                f.close()
            self._maps.clear()


def _proc_read_bytes() -> int:
    """`read_bytes` of /proc/self/io: bytes this process caused to be fetched from storage (0 if unreadable)."""
    try:
        with open("/proc/self/io") as f:
            for line in f:
                if line.startswith("read_bytes:"):
                    return int(line.split()[1])
    except OSError:
        pass
    return 0


class Exl3Arena:
    """Best-fit exact-power-of-2 slab pool for EXL3 per-expert trellis and scale tensors.

    PyTorch's CUDACachingAllocator rounds odd-sized large allocations via `roundup_power2_divisions`
    and counts the rounded block size in `torch.cuda.memory_allocated()`. In mixed-K checkpoints
    (e.g. EXL3 3.08: 70 mixed layers x 6 odd-sized per-K trellis tensors), that adds ~1.18 GiB/card
    on 4x (~0.46/0.59 GiB on 8x PP0/PP1) over the logical tensor bytes.

    Packing per-expert trellis (1.125 / 1.5 MiB) and scale (12 / 1 KiB) slices into exact
    power-of-2 slabs (default 128 MiB = 2^27 B) eliminates caching-allocator rounding completely
    while per-expert scales backfill the sub-1.125 MiB tail of every slab (< 60 MiB slack across
    66.8 GiB = < 0.09 % overhead). Every returned view is contiguous and aligned to `align` bytes.
    """

    def __init__(self, device="cuda:0", slab_bytes: int = 128 * 1024 * 1024, align: int = 256):
        import torch
        if slab_bytes <= 0 or (slab_bytes & (slab_bytes - 1)) != 0:
            raise ValueError(f"slab_bytes must be a positive power of 2, got {slab_bytes}")
        if align < 16 or (align & (align - 1)) != 0:
            raise ValueError(f"align must be a power of 2 >= 16, got {align}")
        self.device = torch.device(device)
        self.slab_bytes = int(slab_bytes)
        self.align = int(align)
        self._slabs: list[torch.Tensor] = []
        self._used: list[int] = []
        self._logical_bytes = 0

    def alloc(self, shape: tuple[int, ...], dtype):
        import torch
        numel = 1
        for d in shape:
            numel *= int(d)
        elem_sz = torch.empty((), dtype=dtype).element_size()
        nbytes = numel * elem_sz
        asz = (nbytes + self.align - 1) & ~(self.align - 1)

        best_i = -1
        best_rem = 1 << 62
        for i, buf in enumerate(self._slabs):
            rem = buf.numel() - self._used[i]
            if rem >= asz and rem < best_rem:
                best_i = i
                best_rem = rem

        if best_i < 0:
            sz = self.slab_bytes
            while sz < asz:
                sz <<= 1
            buf = torch.empty((sz,), dtype=torch.uint8, device=self.device)
            assert buf.data_ptr() % 16 == 0, f"slab base ptr {buf.data_ptr():#x} not 16-byte aligned"
            best_i = len(self._slabs)
            self._slabs.append(buf)
            self._used.append(0)

        off = self._used[best_i]
        self._used[best_i] = off + asz
        self._logical_bytes += nbytes
        view = self._slabs[best_i][off : off + nbytes].view(dtype).reshape(shape)
        assert view.data_ptr() % 16 == 0, f"arena tensor ptr {view.data_ptr():#x} not 16-byte aligned"
        return view

    @property
    def reserved_bytes(self) -> int:
        return sum(s.numel() for s in self._slabs)

    @property
    def logical_bytes(self) -> int:
        return self._logical_bytes

    @property
    def slack_bytes(self) -> int:
        return self.reserved_bytes - self._logical_bytes

    @property
    def num_slabs(self) -> int:
        return len(self._slabs)


class Exl3LayerStore:
    """The routed experts of ONE layer on one device, in the layout the canons take, plus the layer's
    pointer table. Supports both uniform-K and per-expert mixed-K layers with zero padding waste.
    """

    def __init__(self, ckpt: Exl3Checkpoint, layer: int, device="cuda:0", tp: int = 1, rank: int = 0,
                 experts=None, workers: int = 4, pin: bool = True, drop_cache: bool = False,
                 verify_mul1: bool = True, arena: Exl3Arena | None = None):
        import torch
        m = ckpt.layer_meta(layer)
        self.layer, self.H, self.E = layer, m["H"], m["E"]
        self.tp, self.rank = tp, rank
        self.I = m["I"] // tp
        assert m["I"] % tp == 0 and self.I % 128 == 0 and 0 <= rank < tp, \
            f"TP{tp} rank {rank}: I/tp = {m['I']}/{tp} must be a multiple of 128"
        own = list(range(self.E)) if experts is None else sorted(int(e) for e in experts)
        assert own and own[0] >= 0 and own[-1] < self.E and len(set(own)) == len(own), "owned experts"
        self.owned, self.anchor = own, own[0]

        all_ebits: tuple[int, ...] = m["expert_bits"]
        self.expert_bits = all_ebits
        owned_bits_set = tuple(sorted({all_ebits[e] for e in own}))
        self.bits_set = owned_bits_set
        self.is_mixed = len(owned_bits_set) > 1
        self.bits = encode_layer_bits_tag(owned_bits_set)

        n, H, I = len(own), self.H, self.I
        dev = torch.device(device)
        t0 = time.time()
        io0 = _proc_read_bytes()
        i16, f16 = torch.int16, torch.float16

        # Group owned experts by K for counts/anchors (and legacy contiguous per-K arenas if arena=None).
        own_by_k: dict[int, list[int]] = {b: [] for b in owned_bits_set}
        k_slot_of: dict[int, tuple[int, int]] = {}  # expert_id -> (k, index inside k's arena)
        for e in own:
            b = all_ebits[e]
            k_slot_of[e] = (b, len(own_by_k[b]))
            own_by_k[b].append(e)

        self.counts_by_k: dict[int, int] = {b: len(es) for b, es in own_by_k.items()}
        self.anchors: dict[int, int] = {b: es[0] for b, es in own_by_k.items()}

        scale_names = ("g_suh", "u_suh", "g_svh", "u_svh", "d_suh", "d_svh")
        self._arena = arena
        self._expert_views = None

        if arena is not None:
            assert arena.device == dev, f"arena device {arena.device} != layer device {dev}"
            self.trellis_by_k = {}
            self.g = self.u = self.d = None
            # Allocate all trellis planes first, then per-expert scales so scales backfill slab tails.
            tr_views = []
            for e in own:
                b = all_ebits[e]
                tr_views.append((
                    arena.alloc((H // 16, I // 16, 16 * b), i16),
                    arena.alloc((H // 16, I // 16, 16 * b), i16),
                    arena.alloc((I // 16, H // 16, 16 * b), i16),
                ))
            sc_views = []
            for _ in own:
                sc_views.append((
                    arena.alloc((H,), f16),
                    arena.alloc((H,), f16),
                    arena.alloc((I,), f16),
                    arena.alloc((I,), f16),
                    arena.alloc((I,), f16),
                    arena.alloc((H,), f16),
                ))
            self._expert_views = [
                (tr_views[j][0], tr_views[j][1], tr_views[j][2], *sc_views[j])
                for j in range(n)
            ]
        else:
            self.trellis_by_k: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
            for b, es in own_by_k.items():
                nb = len(es)
                gb = torch.empty((nb, H // 16, I // 16, 16 * b), dtype=i16, device=dev)
                ub = torch.empty((nb, H // 16, I // 16, 16 * b), dtype=i16, device=dev)
                db = torch.empty((nb, I // 16, H // 16, 16 * b), dtype=i16, device=dev)
                self.trellis_by_k[b] = (gb, ub, db)

            if not self.is_mixed:
                self.g, self.u, self.d = self.trellis_by_k[owned_bits_set[0]]
            else:
                self.g = self.u = self.d = None

            self.g_suh = torch.empty((n, H), dtype=f16, device=dev)
            self.u_suh = torch.empty((n, H), dtype=f16, device=dev)
            self.g_svh = torch.empty((n, I), dtype=f16, device=dev)
            self.u_svh = torch.empty((n, I), dtype=f16, device=dev)
            self.d_suh = torch.empty((n, I), dtype=f16, device=dev)
            self.d_svh = torch.empty((n, H), dtype=f16, device=dev)

        cuda = dev.type == "cuda"
        ts, sl = slice(rank * I // 16, (rank + 1) * I // 16), slice(rank * I, (rank + 1) * I)
        layer_pfx = (
            ckpt.layer_prefix(layer)
            if hasattr(ckpt, "layer_prefix")
            else getattr(ckpt, "_layer_prefix", "model.layers.")
        )
        p = f"{layer_pfx}{layer}.mlp.experts."
        v = ckpt.view
        tl = threading.local()

        def stage(shape, dtype, key):
            st = getattr(tl, "st", None)
            if st is None:
                st = tl.st = {}
            if key not in st:
                t = torch.empty(shape, dtype=dtype)
                st[key] = t.pin_memory() if (cuda and pin) else t
            return st[key]

        def one(j: int):
            e = own[j]
            if verify_mul1:
                ckpt.check_mul1(layer, e)
            b, kj = k_slot_of[e]
            if self._expert_views is not None:
                gv, uv, dv, g_suh_v, u_suh_v, g_svh_v, u_svh_v, d_suh_v, d_svh_v = self._expert_views[j]
                items = (
                    (f"g_{b}", gv, v(p + f"{e}.gate_proj.trellis")[:, ts]),
                    (f"u_{b}", uv, v(p + f"{e}.up_proj.trellis")[:, ts]),
                    (f"d_{b}", dv, v(p + f"{e}.down_proj.trellis")[ts]),
                    ("g_suh", g_suh_v, v(p + f"{e}.gate_proj.suh")),
                    ("u_suh", u_suh_v, v(p + f"{e}.up_proj.suh")),
                    ("g_svh", g_svh_v, v(p + f"{e}.gate_proj.svh")[sl]),
                    ("u_svh", u_svh_v, v(p + f"{e}.up_proj.svh")[sl]),
                    ("d_suh", d_suh_v, v(p + f"{e}.down_proj.suh")[sl]),
                    ("d_svh", d_svh_v, v(p + f"{e}.down_proj.svh")),
                )
                for key, dst, a in items:
                    st = stage(tuple(a.shape), dst.dtype, key)
                    np.copyto(st.numpy(), a)
                    dst.copy_(st, non_blocking=False)
                return

            gb, ub, db = self.trellis_by_k[b]
            tr_src = (
                (f"g_{b}", gb, v(p + f"{e}.gate_proj.trellis")[:, ts]),
                (f"u_{b}", ub, v(p + f"{e}.up_proj.trellis")[:, ts]),
                (f"d_{b}", db, v(p + f"{e}.down_proj.trellis")[ts]),
            )
            for key, dst, a in tr_src:
                st = stage(tuple(a.shape), dst.dtype, key)
                np.copyto(st.numpy(), a)
                dst[kj].copy_(st, non_blocking=False)

            sc_src = (
                ("g_suh", v(p + f"{e}.gate_proj.suh")),
                ("u_suh", v(p + f"{e}.up_proj.suh")),
                ("g_svh", v(p + f"{e}.gate_proj.svh")[sl]),
                ("u_svh", v(p + f"{e}.up_proj.svh")[sl]),
                ("d_suh", v(p + f"{e}.down_proj.suh")[sl]),
                ("d_svh", v(p + f"{e}.down_proj.svh")),
            )
            for name, a in sc_src:
                dst = getattr(self, name)
                st = stage(tuple(a.shape), dst.dtype, name)
                np.copyto(st.numpy(), a)
                dst[j].copy_(st, non_blocking=False)

        if workers > 1 and n > 1:
            with ThreadPoolExecutor(workers) as ex:
                list(ex.map(one, range(n)))
        else:
            for j in range(n):
                one(j)
        if cuda:
            torch.cuda.synchronize(dev)
        self.io_read_bytes = max(_proc_read_bytes() - io0, 0)
        if drop_cache:
            ckpt.drop_cache(layer)

        # Pointer table over ALL E experts; non-owned experts alias an owned anchor of matching K
        # (falling back to self.anchor if no owned expert has that K).
        slot_of = {e: j for j, e in enumerate(own)}
        effective_ebits = []
        if self._expert_views is not None:
            # PTAB_ROWS order: g, u, g_suh, u_suh, g_svh, u_svh, d, d_suh, d_svh
            # _expert_views[j]: (g, u, d, g_suh, u_suh, g_svh, u_svh, d_suh, d_svh)
            ptab_idx = (0, 1, 3, 4, 5, 6, 2, 7, 8)
            rows = [[] for _ in range(9)]
            for e in range(self.E):
                if e in slot_of:
                    j = slot_of[e]
                    b = all_ebits[e]
                else:
                    b_want = all_ebits[e]
                    anc = self.anchors.get(b_want, self.anchor)
                    j = slot_of[anc]
                    b = all_ebits[anc]
                effective_ebits.append(b)
                vs = self._expert_views[j]
                for r, vi in enumerate(ptab_idx):
                    ptr = vs[vi].data_ptr()
                    if r in (0, 1, 6):
                        assert ptr % 16 == 0, f"expert {e} row {r} trellis ptr {ptr:#x} not 16-byte aligned"
                    rows[r].append(ptr)
            tr_bytes = sum(vs[i].numel() * vs[i].element_size() for vs in self._expert_views for i in (0, 1, 2))
            sc_bytes = sum(vs[i].numel() * vs[i].element_size() for vs in self._expert_views for i in (3, 4, 5, 6, 7, 8))
        else:
            scale_cols = []
            trellis_ptrs: dict[int, tuple[int, int, int, int, int, int]] = {}
            for b, (gb, ub, db) in self.trellis_by_k.items():
                g_per = gb[0].numel() * gb.element_size()
                u_per = ub[0].numel() * ub.element_size()
                d_per = db[0].numel() * db.element_size()
                g_base, u_base, d_base = gb.data_ptr(), ub.data_ptr(), db.data_ptr()
                assert g_base % 16 == 0 and g_per % 16 == 0, "g trellis plane must be 16-byte aligned"
                assert u_base % 16 == 0 and u_per % 16 == 0, "u trellis plane must be 16-byte aligned"
                assert d_base % 16 == 0 and d_per % 16 == 0, "d trellis plane must be 16-byte aligned"
                trellis_ptrs[b] = (g_base, g_per, u_base, u_per, d_base, d_per)

            row_g, row_u, row_d = [], [], []
            for e in range(self.E):
                if e in k_slot_of:
                    b, kj = k_slot_of[e]
                    scale_cols.append(slot_of[e])
                else:
                    b_want = all_ebits[e]
                    anc = self.anchors.get(b_want, self.anchor)
                    b, kj = k_slot_of[anc]
                    scale_cols.append(slot_of[anc])
                effective_ebits.append(b)
                g_base, g_per, u_base, u_per, d_base, d_per = trellis_ptrs[b]
                row_g.append(g_base + kj * g_per)
                row_u.append(u_base + kj * u_per)
                row_d.append(d_base + kj * d_per)

            scale_rows = {}
            for name in scale_names:
                t = getattr(self, name)
                per = t[0].numel() * t.element_size()
                base = t.data_ptr()
                scale_rows[name] = [base + c * per for c in scale_cols]

            rows = [
                row_g,
                row_u,
                scale_rows["g_suh"],
                scale_rows["u_suh"],
                scale_rows["g_svh"],
                scale_rows["u_svh"],
                row_d,
                scale_rows["d_suh"],
                scale_rows["d_svh"],
            ]
            tr_bytes = sum(t.numel() * t.element_size() for grp in self.trellis_by_k.values() for t in grp)
            sc_bytes = sum(getattr(self, k).numel() * getattr(self, k).element_size() for k in scale_names)

        self.ptab = torch.tensor(rows, dtype=torch.int64, device=dev)
        self.expert_bits_dev = torch.tensor(effective_ebits, dtype=torch.uint8, device=dev)

        # Precompute K-grouped expert permutation for mixed x4c prefill (bits_a -> 0..E_a-1, bits_b -> E_a..E-1)
        if self.is_mixed:
            assert len(self.bits_set) == 2, f"layer {layer}: mixed layers support 2 distinct K widths, got {self.bits_set}"
            ba, bb = self.bits_set
            ea_list = [e for e in range(self.E) if effective_ebits[e] == ba]
            eb_list = [e for e in range(self.E) if effective_ebits[e] == bb]
            inv_perm = ea_list + eb_list
            perm = [0] * self.E
            for new_i, old_e in enumerate(inv_perm):
                perm[old_e] = new_i
            self.x4c_e_a = len(ea_list)
            self.x4c_perm = torch.tensor(perm, dtype=torch.long, device=dev)
            self.x4c_inv_perm = torch.tensor(inv_perm, dtype=torch.long, device=dev)
        else:
            self.x4c_e_a = self.E
            self.x4c_perm = None
            self.x4c_inv_perm = None

        self.nbytes = tr_bytes + sc_bytes
        self.load_s = time.time() - t0

    def owned_mask(self):
        import torch
        mk = torch.zeros(self.E, dtype=torch.bool, device=self.ptab.device)
        mk[torch.tensor(self.owned, device=self.ptab.device)] = True
        return mk


def model_bytes(ckpt: Exl3Checkpoint, layers=None, tp: int = 1, n_experts: int | None = None):
    """-> (trellis bytes, scale bytes) of one rank for the given layers (default: all)."""
    tr = sc = 0
    for L in (layers or ckpt.layers()):
        a, b = ckpt.layer_bytes(L, tp, n_experts)
        tr, sc = tr + a, sc + b
    return tr, sc


if __name__ == "__main__":
    import sys
    for d in sys.argv[1:]:
        ck = Exl3Checkpoint(d)
        layers = ck.layers()
        tr, sc = model_bytes(ck)
        t4, s4 = model_bytes(ck, tp=4)
        mixed = sum(1 for L in layers if ck.layer_meta(L)["is_mixed"])
        print(
            f"{d}: layers {layers[0]}..{layers[-1]} ({len(layers)} total, {mixed} mixed); "
            f"routed experts whole {(tr + sc) / 2**30:.2f} GiB, per TP4 rank {(t4 + s4) / 2**30:.2f} GiB"
        )
