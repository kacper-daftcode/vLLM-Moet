# SPDX-License-Identifier: Apache-2.0
"""Zero-copy mmap loader for exllamav3-dev EXL3 (MUL1) checkpoints of Qwen4-35B-A3B.

Reads BOTH:
  1. Individual 6-bpw dense Linears (GDN, QSA, QSA indexer, shared_expert, lm_head, ViT, MTP dense):
       <key>.{trellis, suh, svh, mul1|mcg}
  2. Per-layer routed MoE experts (trunk `model.language_model.layers.{L}.mlp.experts.{E}.*` and
     MTP `mtp.layers.0.mlp.experts.{E}.*`):
       packed into 16-byte-aligned per-layer device arenas + pointer table ptab (9, E) int64
       ready for exllamav3_ext.{exl3_moe_coop, exl3_moe} and SM120 SASS wave kernels.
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
from dataclasses import dataclass

import numpy as np
import torch

MUL1_MAGIC = 0x83DCD12D
PROJ = ("gate_proj", "up_proj", "down_proj")
_DT_NP = {"I16": np.int16, "F16": np.float16, "I32": np.int32, "BF16": np.uint16}
_DT_TORCH = {"I16": torch.int16, "F16": torch.float16, "I32": torch.int32, "BF16": torch.bfloat16}

# Matches both trunk (`model.language_model.layers.L.mlp.experts.E.proj.sub`)
# and MTP (`mtp.layers.M.mlp.experts.E.proj.sub`) and legacy (`model.layers.L...`).
_EXPERT_RE = re.compile(
    r"^(model\.language_model\.layers|model\.layers|mtp\.layers)\.(\d+)\.mlp\.experts\.(\d+)\."
    r"(gate_proj|up_proj|down_proj)\.(trellis|suh|svh|mul1|mcg)$"
)


@dataclass
class Exl3LinearPayload:
    key: str
    trellis: torch.Tensor   # int16 [in/16, out/16, 16*K]
    suh: torch.Tensor       # fp16 [in]
    svh: torch.Tensor       # fp16 [out]
    K: float
    in_features: int
    out_features: int
    mul1: bool
    mcg: bool


_ACTIVE_CKPTS: list["Exl3Qwen4Checkpoint"] = []


def release_all_checkpoint_mmaps() -> int:
    """Close open safetensors mmaps and advise the kernel to drop dead page cache after GPU load."""
    n = 0
    for ckpt in list(_ACTIVE_CKPTS):
        n += ckpt.close_mmaps()
    return n


class Exl3Qwen4Checkpoint:
    """Thread-safe header index + mmap reader for a Qwen4-35B-A3B exllamav3 checkpoint."""

    def __init__(self, ckpt_dir: str, num_trunk_layers: int = 40):
        self.dir = os.path.abspath(ckpt_dir)
        self.num_trunk_layers = num_trunk_layers
        _ACTIVE_CKPTS.append(self)
        idx_path = os.path.join(self.dir, "model.safetensors.index.json")
        if os.path.isfile(idx_path):
            wm = json.load(open(idx_path, encoding="utf-8"))["weight_map"]
        else:
            # Single-shard checkpoint
            st_files = sorted(f for f in os.listdir(self.dir) if f.endswith(".safetensors"))
            assert len(st_files) == 1, f"{self.dir}: no index and {len(st_files)} safetensors"
            wm = {}
            with open(os.path.join(self.dir, st_files[0]), "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(n))
            for k in hdr:
                if k != "__metadata__":
                    wm[k] = st_files[0]
        self._wm: dict[str, str] = wm
        self._hdr: dict[str, tuple[dict, int]] = {}
        self._maps: dict[str, tuple[int, mmap.mmap]] = {}
        self._lock = threading.Lock()

        # Index all linear keys (anything that has a `.trellis` tensor)
        self.linear_keys: set[str] = {
            k[:-8] for k in wm if k.endswith(".trellis")
        }

        # Index MoE layers: map logical layer_id (0..39 trunk, 40.. MTP) -> (prefix_str, num_experts)
        self._moe_prefix: dict[int, str] = {}
        per_layer_experts: dict[int, set[int]] = {}
        for name in wm:
            m = _EXPERT_RE.match(name)
            if not m:
                continue
            scope, l_idx, e_idx = m.group(1), int(m.group(2)), int(m.group(3))
            lid = (num_trunk_layers + l_idx) if scope == "mtp.layers" else l_idx
            self._moe_prefix[lid] = f"{scope}.{l_idx}.mlp.experts"
            per_layer_experts.setdefault(lid, set()).add(e_idx)
        self.num_experts: dict[int, int] = {lid: len(es) for lid, es in per_layer_experts.items()}
        for lid, es in per_layer_experts.items():
            assert es == set(range(len(es))), f"MoE layer {lid}: non-contiguous experts ({len(es)})"
        self._moe_meta: dict[int, dict] = {}

    def has_linear(self, key: str) -> bool:
        return key in self.linear_keys

    def moe_layers(self) -> list[int]:
        return sorted(self.num_experts)

    def _header(self, shard: str) -> tuple[dict, int]:
        with self._lock:
            if shard not in self._hdr:
                with open(os.path.join(self.dir, shard), "rb") as f:
                    n = struct.unpack("<Q", f.read(8))[0]
                    self._hdr[shard] = (json.loads(f.read(n)), 8 + n)
            return self._hdr[shard]

    def _mmap(self, shard: str) -> mmap.mmap:
        with self._lock:
            if shard not in self._maps:
                fd = os.open(os.path.join(self.dir, shard), os.O_RDONLY)
                mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
                self._maps[shard] = (fd, mm)
            return self._maps[shard][1]

    def close_mmaps(self) -> int:
        with self._lock:
            n = len(self._maps)
            for fd, mm in self._maps.values():
                try:
                    mm.madvise(getattr(mmap, "MADV_DONTNEED", 4))
                except OSError:
                    pass
                try:
                    mm.close()
                except Exception:
                    pass
                try:
                    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
                try:
                    os.close(fd)
                except OSError:
                    pass
            self._maps.clear()
            return n

    def tensor_info(self, name: str) -> tuple[str, int, int, str, tuple[int, ...]]:
        shard = self._wm[name]
        h, base = self._header(shard)
        m = h[name]
        o0, o1 = m["data_offsets"]
        return shard, base + o0, o1 - o0, m["dtype"], tuple(m["shape"])

    def read_tensor_cpu(self, name: str) -> torch.Tensor:
        shard, off, nbytes, dt, shape = self.tensor_info(name)
        mm = self._mmap(shard)
        arr = np.frombuffer(mm, dtype=_DT_NP[dt], count=nbytes // np.dtype(_DT_NP[dt]).itemsize, offset=off)
        t = torch.from_numpy(arr.copy()).view(_DT_TORCH[dt]).reshape(shape)
        return t

    @staticmethod
    def _unpack_su_sv(packed_i16: torch.Tensor) -> torch.Tensor:
        u16 = packed_i16.view(torch.uint16).to(torch.int32)
        masks = 1 << torch.arange(16, dtype=torch.int32)
        bits = ((u16.unsqueeze(-1) & masks) > 0).flatten()
        return (1.0 - bits.to(torch.float16) * 2.0).contiguous()

    def load_linear(self, key: str, device: torch.device) -> Exl3LinearPayload:
        """Load one dense EXL3 linear `<key>` onto `device`."""
        trellis = self.read_tensor_cpu(f"{key}.trellis").to(device=device, non_blocking=False).contiguous()
        if f"{key}.suh" in self._wm:
            suh = self.read_tensor_cpu(f"{key}.suh").to(device=device, dtype=torch.float16).contiguous()
        else:
            suh = self._unpack_su_sv(self.read_tensor_cpu(f"{key}.su")).to(device=device).contiguous()
        if f"{key}.svh" in self._wm:
            svh = self.read_tensor_cpu(f"{key}.svh").to(device=device, dtype=torch.float16).contiguous()
        else:
            svh = self._unpack_su_sv(self.read_tensor_cpu(f"{key}.sv")).to(device=device).contiguous()
        mul1 = f"{key}.mul1" in self._wm
        mcg = f"{key}.mcg" in self._wm
        K_raw = trellis.shape[2] / 16.0
        K = int(K_raw) if K_raw.is_integer() else K_raw
        in_f = trellis.shape[0] * 16
        out_f = trellis.shape[1] * 16
        return Exl3LinearPayload(
            key=key, trellis=trellis, suh=suh, svh=svh,
            K=K, in_features=in_f, out_features=out_f, mul1=mul1, mcg=mcg,
        )

    def moe_layer_meta(self, layer_id: int) -> dict:
        if layer_id not in self._moe_meta:
            E = self.num_experts[layer_id]
            pfx = self._moe_prefix[layer_id]
            shapes = {pr: self.tensor_info(f"{pfx}.0.{pr}.trellis")[4] for pr in PROJ}
            g, u, d = shapes["gate_proj"], shapes["up_proj"], shapes["down_proj"]
            assert g == u and g[2] == d[2], f"MoE layer {layer_id}: mismatched K shapes {g} {u} {d}"
            H, I = g[0] * 16, g[1] * 16
            K_raw = g[2] / 16.0
            K = int(K_raw) if K_raw.is_integer() else K_raw
            assert d[:2] == (I // 16, H // 16), f"MoE layer {layer_id}: down shape {d} != ({I//16},{H//16})"
            mul1 = f"{pfx}.0.gate_proj.mul1" in self._wm
            mcg = f"{pfx}.0.gate_proj.mcg" in self._wm
            self._moe_meta[layer_id] = dict(
                prefix=pfx, E=E, H=H, I=I, bits=K, mul1=mul1, mcg=mcg,
                g_shape=g, d_shape=d,
            )
        return self._moe_meta[layer_id]


class Exl3Qwen4MoELayerStore:
    """16-byte-aligned device arenas + pointer table ptab (9, E) for one MoE layer (TP=1)."""

    def __init__(self, ckpt: Exl3Qwen4Checkpoint, layer_id: int, device: torch.device, workers: int = 8):
        t0 = time.perf_counter()
        meta = ckpt.moe_layer_meta(layer_id)
        self.layer_id = layer_id
        self.E: int = meta["E"]
        self.H: int = meta["H"]
        self.I: int = meta["I"]
        self.bits: float = meta["bits"]
        self.mul1: bool = meta["mul1"]
        self.mcg: bool = meta["mcg"]
        pfx = meta["prefix"]

        g_shape = meta["g_shape"]
        d_shape = meta["d_shape"]
        # Allocate contiguous 16-byte-aligned expert-major host staging buffers, copy via mmap,
        # then one bulk H2D transfer per arena (9 tensors total per layer).
        g_tr_h = torch.empty((self.E, *g_shape), dtype=torch.int16)
        u_tr_h = torch.empty((self.E, *g_shape), dtype=torch.int16)
        d_tr_h = torch.empty((self.E, *d_shape), dtype=torch.int16)
        g_su_h = torch.empty((self.E, self.H), dtype=torch.float16)
        u_su_h = torch.empty((self.E, self.H), dtype=torch.float16)
        g_sv_h = torch.empty((self.E, self.I), dtype=torch.float16)
        u_sv_h = torch.empty((self.E, self.I), dtype=torch.float16)
        d_su_h = torch.empty((self.E, self.I), dtype=torch.float16)
        d_sv_h = torch.empty((self.E, self.H), dtype=torch.float16)

        def _load_e(e: int):
            ep = f"{pfx}.{e}"
            g_tr_h[e].copy_(ckpt.read_tensor_cpu(f"{ep}.gate_proj.trellis"))
            u_tr_h[e].copy_(ckpt.read_tensor_cpu(f"{ep}.up_proj.trellis"))
            d_tr_h[e].copy_(ckpt.read_tensor_cpu(f"{ep}.down_proj.trellis"))
            for pr, dst_su, dst_sv in (
                ("gate_proj", g_su_h, g_sv_h),
                ("up_proj", u_su_h, u_sv_h),
                ("down_proj", d_su_h, d_sv_h),
            ):
                if f"{ep}.{pr}.suh" in ckpt._wm:
                    dst_su[e].copy_(ckpt.read_tensor_cpu(f"{ep}.{pr}.suh"))
                else:
                    dst_su[e].copy_(ckpt._unpack_su_sv(ckpt.read_tensor_cpu(f"{ep}.{pr}.su")))
                if f"{ep}.{pr}.svh" in ckpt._wm:
                    dst_sv[e].copy_(ckpt.read_tensor_cpu(f"{ep}.{pr}.svh"))
                else:
                    dst_sv[e].copy_(ckpt._unpack_su_sv(ckpt.read_tensor_cpu(f"{ep}.{pr}.sv")))

        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(_load_e, range(self.E)))

        self._arenas = [
            g_tr_h.to(device), u_tr_h.to(device),
            g_su_h.to(device), u_su_h.to(device),
            g_sv_h.to(device), u_sv_h.to(device),
            d_tr_h.to(device), d_su_h.to(device), d_sv_h.to(device),
        ]
        # Pointer table ptab (9, E) int64:
        #   0:g.trellis 1:u.trellis 2:g.suh 3:u.suh 4:g.svh 5:u.svh 6:d.trellis 7:d.suh 8:d.svh
        ptab_cpu = torch.empty((9, self.E), dtype=torch.int64)
        for row_i, arena in enumerate(self._arenas):
            base = arena.data_ptr()
            stride_b = arena.stride(0) * arena.element_size()
            assert base % 16 == 0 and stride_b % 16 == 0, f"unaligned arena {row_i}: base={base}, stride={stride_b}"
            ptab_cpu[row_i] = torch.arange(self.E, dtype=torch.int64) * stride_b + base
        self.ptab = ptab_cpu.to(device).contiguous()
        self.nbytes = sum(a.numel() * a.element_size() for a in self._arenas) + self.ptab.numel() * 8
        self.load_s = time.perf_counter() - t0
