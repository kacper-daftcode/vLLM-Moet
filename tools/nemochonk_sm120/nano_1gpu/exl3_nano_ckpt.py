# SPDX-License-Identifier: Apache-2.0
"""Zero-copy mmap loader for NemoChonk-Nano EXL3 MUL1 trunk + Vision + lm_head packs.

Supports BOTH TP=1 (full load) and TP=2/4 (exact 128-block-aligned slicing along in_features
or out_features, exact because EXL3 Hadamard rotation is block-diagonal in 128-element blocks!).
"""
from __future__ import annotations

import json
import mmap
import os
import struct
import threading
from dataclasses import dataclass

import numpy as np
import torch

_DT_NP = {"I16": np.int16, "F16": np.float16, "I32": np.int32, "BF16": np.uint16}
_DT_TORCH = {"I16": torch.int16, "F16": torch.float16, "I32": torch.int32, "BF16": torch.bfloat16}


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


class Exl3NanoCheckpoint:
    def __init__(self, ckpt_dir: str):
        self.dir = os.path.abspath(ckpt_dir)
        idx_path = os.path.join(self.dir, "model.safetensors.index.json")
        if os.path.isfile(idx_path):
            wm = json.load(open(idx_path, encoding="utf-8"))["weight_map"]
        else:
            st_files = sorted(f for f in os.listdir(self.dir) if f.endswith(".safetensors"))
            assert len(st_files) == 1, f"{self.dir}: expected index or single safetensors"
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
        self.linear_keys: set[str] = {k[:-8] for k in wm if k.endswith(".trellis")}

    def has_linear(self, key: str) -> bool:
        return key in self.linear_keys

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
                    os.close(fd)
                except OSError:
                    pass
            self._maps.clear()
            return n

    def _read_cpu(self, name: str) -> torch.Tensor:
        shard = self._wm[name]
        h, base = self._header(shard)
        m = h[name]
        o0, o1 = m["data_offsets"]
        dt = m["dtype"]
        shape = tuple(m["shape"])
        mm = self._mmap(shard)
        arr = np.frombuffer(mm, dtype=_DT_NP[dt], count=(o1 - o0) // np.dtype(_DT_NP[dt]).itemsize, offset=base + o0)
        return torch.from_numpy(arr.copy()).view(_DT_TORCH[dt]).reshape(shape)

    def load_linear(
        self,
        key: str,
        device: torch.device,
        *,
        in_slice: tuple[int, int] | None = None,
        out_slice: tuple[int, int] | None = None,
    ) -> Exl3LinearPayload:
        """Load EXL3 linear `<key>` onto `device`, optionally slicing along 128-aligned in/out ranges for TP."""
        trellis = self._read_cpu(f"{key}.trellis")  # [in/16, out/16, 16*K]
        suh = self._read_cpu(f"{key}.suh")          # [in]
        svh = self._read_cpu(f"{key}.svh")          # [out]
        mul1 = f"{key}.mul1" in self._wm
        mcg = f"{key}.mcg" in self._wm
        K = trellis.shape[2] / 16.0

        if in_slice is not None:
            i0, i1 = in_slice
            assert i0 % 128 == 0 and i1 % 128 == 0, f"EXL3 TP in_slice must be 128-aligned: {key} {in_slice}"
            trellis = trellis[i0 // 16 : i1 // 16, :, :].contiguous()
            suh = suh[i0:i1].contiguous()
        if out_slice is not None:
            o0, o1 = out_slice
            assert o0 % 128 == 0 and o1 % 128 == 0, f"EXL3 TP out_slice must be 128-aligned: {key} {out_slice}"
            trellis = trellis[:, o0 // 16 : o1 // 16, :].contiguous()
            svh = svh[o0:o1].contiguous()

        in_f = int(suh.numel())
        out_f = int(svh.numel())
        return Exl3LinearPayload(
            key=key,
            trellis=trellis.to(device=device, non_blocking=False).contiguous(),
            suh=suh.to(device=device, non_blocking=False).contiguous(),
            svh=svh.to(device=device, non_blocking=False).contiguous(),
            K=K,
            in_features=in_f,
            out_features=out_f,
            mul1=mul1,
            mcg=mcg,
        )
