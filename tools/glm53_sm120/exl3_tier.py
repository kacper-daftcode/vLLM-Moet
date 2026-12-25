#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""exl3_tier — the routed-expert tier of GLM-5.3 served from an EXL3 (MUL1) checkpoint.

Supports both per-layer K (e.g. EXL3 3.24: K=4 in L50-67 & L78, K=3 elsewhere) and per-expert
mixed-K layers (e.g. EXL3 3.08: K=3 and K=4 mixed inside the same MoE layer), reading K directly
from each expert's `.trellis` shape in the checkpoint.

Routes of `forward_topk` (rows T of one MoE layer call):
  T <= max_rows (256)   WIDE (CUDA-graph capture-safe):
                        - uniform-K layer: `exllamav3_ext.exl3_decode_wave_wide_topk` (6 launches)
                        - mixed-K layer: `libexl3_x4c_fast.so::exl3_wide_layer_mixed_c` (single
                          partitioned slot builder, shared stage_in/act/out, separate guarded
                          uk{K}_m8w + dk{K}_m8g launches per K; optional concurrent CUDA-graph
                          fork/join stream via `VLLM_TQ_EXL3_MIXED_WIDE_PAR=1`)
  T >  max_rows         eager only (never inside capture):
       "x4c"            column-split x4c canons (64 rows per expert slot) via
                        `libexl3_x4c_fast.so` (`exl3_x4c_layer_fast_c` for uniform-K layers,
                        `exl3_x4c_layer_mixed_fast_c` for mixed-K layers — single shared
                        stage_in/act/deterministic-gather, splitting only the up/dn cubins at
                        the K boundary chunk)
       "generic"        fused `exl3_moe` fallback (for mixed layers, dispatches once per K)
       "wide"           chunks of `max_rows` through the WIDE route
       "x4"             group-of-6 x4 driver (uniform-K whole experts)
       "auto"           x4 for whole experts when loaded, else generic
"""
from __future__ import annotations

import ctypes
import importlib
import os
import sys
import types

import torch

_X4C_FAST_LIB = None
_X4C_FAST_CHECKED = False
_VMM_COMP_MOD = None


def _vmm_compress_requested() -> bool:
    for var in ("VLLM_MOET_VMM_COMPRESS", "VLLM_MOET_GDDR7_COMPRESS"):
        v = os.environ.get(var, "").strip().lower()
        if v in ("1", "true", "yes", "on"):
            return True
        if v in ("0", "false", "no", "off"):
            return False
    return False


def _x4c_prealloc_requested() -> bool:
    """Opt-in (`VLLM_TQ_EXL3_X4C_PREALLOC=1`, default 0): eagerly pre-allocate self._x4c
    when VLLM_MOET_VMM_COMPRESS=1 is active (avoids late VMM fragmentation on tight VRAM runs)."""
    for var in ("VLLM_TQ_EXL3_X4C_PREALLOC", "VLLM_MOET_X4C_VMM_PREALLOC"):
        v = os.environ.get(var, "").strip().lower()
        if v in ("1", "true", "yes", "on"):
            return True
        if v in ("0", "false", "no", "off"):
            return False
    return False


def _load_vmm_comp_mod(device: torch.device):
    """Opt-in (`VLLM_MOET_VMM_COMPRESS=1`, default 0): load sm_120 VMM COMP_GENERIC=1 module."""
    global _VMM_COMP_MOD
    if not _vmm_compress_requested():
        return None
    if not (torch.cuda.is_available() and torch.cuda.get_device_capability(device)[0] == 12):
        return None
    if _VMM_COMP_MOD is None:
        _VMM_COMP_MOD = False
        here = os.path.dirname(os.path.abspath(__file__))
        candidates = [
            os.environ.get("VLLM_MOET_MOE_L2_DIR", ""),
            here,
            os.path.normpath(os.path.join(here, "..", "dsv41_sm120", "moe_l2")),
            "/opt/vllm-moet/dsv41_sm120/moe_l2",
        ]
        for d in candidates:
            if d and os.path.isdir(d) and d not in sys.path:
                sys.path.insert(0, d)
        try:
            import vmm_compress_sm120 as _vmm

            if _vmm.query_compression_support(device.index or 0).get("generic_compression_supported") == 1:
                _VMM_COMP_MOD = _vmm
        except Exception:  # noqa: BLE001
            _VMM_COMP_MOD = False
    return _VMM_COMP_MOD or None


def _get_x4c_fast_lib():
    global _X4C_FAST_LIB, _X4C_FAST_CHECKED
    if _X4C_FAST_CHECKED:
        return _X4C_FAST_LIB
    _X4C_FAST_CHECKED = True
    so = os.environ.get("VLLM_TQ_EXL3_X4C_FAST_SO", "")
    if so and os.path.exists(so):
        import ctypes
        lib = ctypes.CDLL(so)
        lib.exl3_x4c_layer_fast_c.argtypes = [
            ctypes.c_int, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
            ctypes.c_int, ctypes.c_int,
        ]
        lib.exl3_x4c_layer_fast_c.restype = ctypes.c_int

        if hasattr(lib, "exl3_x4c_layer_mixed_fast_c"):
            lib.exl3_x4c_layer_mixed_fast_c.argtypes = [
                ctypes.c_int, ctypes.c_uint64,
                ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
                ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
                ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
                ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int,
            ]
            lib.exl3_x4c_layer_mixed_fast_c.restype = ctypes.c_int

        if hasattr(lib, "exl3_wide_mixed_init_c"):
            lib.exl3_wide_mixed_init_c.argtypes = [
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ]
            lib.exl3_wide_mixed_init_c.restype = ctypes.c_int

        if hasattr(lib, "exl3_wide_layer_mixed_c"):
            lib.exl3_wide_layer_mixed_c.argtypes = [
                ctypes.c_int, ctypes.c_uint64,
                ctypes.c_uint64, ctypes.c_uint64,
                ctypes.c_uint64, ctypes.c_uint64,
                ctypes.c_uint64, ctypes.c_uint64,
                ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
                ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_float,
            ]
            lib.exl3_wide_layer_mixed_c.restype = ctypes.c_int

        if hasattr(lib, "exl3_x4c_set_vmm_wb_c"):
            lib.exl3_x4c_set_vmm_wb_c.argtypes = [ctypes.c_int]
            lib.exl3_x4c_set_vmm_wb_c.restype = None

        if hasattr(lib, "exl3_wide_available_c"):
            lib.exl3_wide_available_c.argtypes = [
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ]
            lib.exl3_wide_available_c.restype = ctypes.c_int

        if hasattr(lib, "exl3_x4c_available_c"):
            lib.exl3_x4c_available_c.argtypes = [
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ]
            lib.exl3_x4c_available_c.restype = ctypes.c_int

        _X4C_FAST_LIB = lib
    return _X4C_FAST_LIB


def _cubin_dir_has_manifest() -> bool:
    d = (
        os.environ.get("VLLM_MOE_W2_EXL3_WAVE_WIDE_CUBIN_DIR", "").strip()
        or os.environ.get("VLLM_MOE_W2_EXL3_WAVE_M8_CUBIN_DIR", "").strip()
    )
    return bool(d and os.path.isfile(os.path.join(d, "manifest.json")))


try:
    from .exl3_ckpt import Exl3Arena, Exl3Checkpoint, Exl3LayerStore
except ImportError:  # pragma: no cover
    from exl3_ckpt import Exl3Arena, Exl3Checkpoint, Exl3LayerStore

_EXT = None
WIDE_MAX_ROWS = 256
GENERIC_MAX_ROWS = 128


def load_ext(repo: str | None = None):
    """Load the patched fork's CUDA extension without the heavy package __init__."""
    global _EXT
    if _EXT is not None:
        return _EXT
    repo = repo or os.environ.get("VLLM_MOE_W2_EXL3_REPO") or os.environ.get("EXL3_REPO") or "/fd"
    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
    if "/usr/local/cuda/bin" not in os.environ.get("PATH", ""):
        os.environ["PATH"] = "/usr/local/cuda/bin:" + os.environ.get("PATH", "")
    if repo not in sys.path:
        sys.path.insert(0, repo)
    if "exllamav3" not in sys.modules:
        m = types.ModuleType("exllamav3")
        m.__path__ = [f"{repo}/exllamav3"]
        m.__package__ = "exllamav3"
        sys.modules["exllamav3"] = m
    _EXT = importlib.import_module("exllamav3.ext").exllamav3_ext
    if not hasattr(_EXT, "exl3_decode_wave_wide_topk"):
        raise RuntimeError(f"the extension of {repo} has no wide launcher: it is not the patched fork")
    return _EXT


def slot_cap(tokens: int, topk: int, reach: int) -> int:
    """Worst-case expert slots of a step (8 rows per slot): `exl3_wave_wide_slot_cap`."""
    pairs = tokens * topk
    u = min(pairs, reach)
    return u + (pairs - u) // 8


def slot_cap_tight(tokens: int, topk: int, reach: int) -> int:
    """Tight worst-case slots for a subset of `reach` experts (each expert has at most `tokens` distinct rows)."""
    if reach <= 0:
        return 0
    return min(slot_cap(tokens, topk, reach), reach * ((tokens + 7) // 8))


def stage_layers(num_hidden_layers: int = 78, partition=(41, 37), stage: int = 0, first_moe: int = 3,
                 draft: bool = True) -> list[int]:
    """Layers whose routed experts ONE pipeline stage serves."""
    assert sum(partition) == num_hidden_layers and 0 <= stage < len(partition), (partition, num_hidden_layers)
    lo = sum(partition[:stage])
    out = [li for li in range(lo, lo + partition[stage]) if li >= first_moe]
    if draft and stage == len(partition) - 1:
        out.append(num_hidden_layers)
    return out


def x4_slots(counts: torch.Tensor, tok_sorted: torch.Tensor, wts_sorted: torch.Tensor, group: int = 6):
    """Expert-major slots of <= 64 rows, in groups of `group`."""
    E, dev = counts.shape[0], counts.device
    seg = (counts + 63) // 64
    n = int(seg.sum().item())
    if n == 0:
        return None
    G = (n + group - 1) // group
    S = group * G
    slot_e = torch.repeat_interleave(torch.arange(E, device=dev), seg)
    first = torch.cumsum(seg, 0) - seg
    segix = torch.arange(n, device=dev) - torch.repeat_interleave(first, seg)
    starts = torch.cumsum(counts, 0) - counts
    idx = (starts[slot_e] + segix * 64).unsqueeze(1) + torch.arange(64, device=dev)
    valid = idx < (starts[slot_e] + counts[slot_e]).unsqueeze(1)
    idxc = idx.clamp(max=max(int(tok_sorted.numel()) - 1, 0))
    rm = torch.full((S, 64), -1, dtype=torch.int32, device=dev)
    rm[:n] = torch.where(valid, tok_sorted[idxc].to(torch.int32), torch.tensor(-1, dtype=torch.int32, device=dev))
    rw = torch.zeros(S, 64, dtype=torch.half, device=dev)
    rw[:n] = torch.where(valid, wts_sorted[idxc].float(), torch.zeros((), device=dev)).half()
    se = torch.zeros(S, dtype=torch.long, device=dev)
    se[:n] = slot_e
    return rm, rw, se, G


class Exl3Tier:
    """Routed experts of the layers ONE rank serves, on one device, with per-layer or per-expert K."""

    def __init__(self, ckpt, layers=(), device: str = "cuda:0", *, tp: int = 1, rank: int = 0, experts=None,
                 topk: int = 8, max_rows: int = WIDE_MAX_ROWS, act_limit: float = 0.0, prefill: str = "auto",
                 ext=None, repo: str | None = None, workers: int = 4, drop_cache: bool = False,
                 verify_mul1: bool = True, log=None, x4c_min_rows: int | None = None,
                 x4c_chunk: int | None = None, mixed_wide_par: int | None = None,
                 x4c_prealloc: bool | None = None):
        assert 1 <= max_rows <= WIDE_MAX_ROWS, f"max_rows {max_rows}: the slot builder takes at most {WIDE_MAX_ROWS}"
        assert prefill in ("auto", "generic", "wide", "x4", "x4c"), prefill
        self.x4c_min_rows = int(os.environ.get("VLLM_TQ_EXL3_X4C_MIN_ROWS", "512")) if x4c_min_rows is None \
            else int(x4c_min_rows)
        self.x4c_chunk = int(os.environ.get("VLLM_TQ_EXL3_X4C_CHUNK", "128")) if x4c_chunk is None else int(x4c_chunk)
        self.mixed_wide_par = int(os.environ.get("VLLM_TQ_EXL3_MIXED_WIDE_PAR", "0")) if mixed_wide_par is None \
            else int(mixed_wide_par)
        self.x4c_prealloc = _x4c_prealloc_requested() if x4c_prealloc is None else bool(x4c_prealloc)
        assert self.x4c_chunk >= 1
        self._x4c = None
        self._x4c_vmm_grants = (0, 0, 0, 0)
        self._x4c_preallocated = False
        self.ckpt = ckpt if isinstance(ckpt, Exl3Checkpoint) else Exl3Checkpoint(ckpt)
        self.dev, self.tp, self.rank, self.topk = torch.device(device), tp, rank, topk
        self.max_rows, self.act_limit, self.prefill = max_rows, float(act_limit), prefill
        self.ext = ext if ext is not None else load_ext(repo)
        self._load_kw = dict(workers=workers, drop_cache=drop_cache, verify_mul1=verify_mul1)
        default_slab_mb = "128" if self.dev.type == "cuda" else "0"
        slab_mb = int(os.environ.get("VLLM_TQ_EXL3_SLAB_MB", default_slab_mb))
        self.arena = Exl3Arena(self.dev, slab_bytes=slab_mb * 1024 * 1024) if slab_mb > 0 else None
        self._experts, self._log = experts, log
        self.layers: list[int] = []
        self.stores: dict[int, Exl3LayerStore] = {}
        self.own: dict[int, torch.Tensor | None] = {}
        self.reach: dict[int, int] = {}
        self._use_fast_wide: dict[int, bool] = {}
        self.H = self.I = self.E = 0
        self.n_cap = 0
        self._gen = None
        self._x4 = None
        self._work_dirty = True
        for li in layers:
            self.add_layer(int(li))
        if self.layers:
            self._ensure_work()

    def _fast_wide_available(self, bits: int, H: int, I: int) -> bool:
        fast_lib = _get_x4c_fast_lib()
        if fast_lib is None or not hasattr(fast_lib, "exl3_wide_available_c"):
            return False
        dev_idx = self.dev.index or 0
        return bool(fast_lib.exl3_wide_available_c(int(dev_idx), int(bits), int(H), int(I)))

    def _fast_x4c_available(self, bits: int, H: int, I: int) -> bool:
        fast_lib = _get_x4c_fast_lib()
        if fast_lib is None or not hasattr(fast_lib, "exl3_x4c_available_c"):
            return False
        dev_idx = self.dev.index or 0
        return bool(fast_lib.exl3_x4c_available_c(int(dev_idx), int(bits), int(H), int(I)))

    def _should_use_fast_wide(self, li: int, st) -> bool:
        if li in self._use_fast_wide:
            return self._use_fast_wide[li]
        if bool(getattr(st, "is_mixed", False)):
            return True
        fast_lib = _get_x4c_fast_lib()
        if fast_lib is None or not hasattr(fast_lib, "exl3_wide_layer_mixed_c"):
            return False
        bits_set = getattr(st, "bits_set", (st.bits,))
        if not all(self._fast_wide_available(int(b), int(st.H), int(st.I)) for b in bits_set):
            return False
        if _cubin_dir_has_manifest():
            return True
        ext_av = getattr(self.ext, "exl3_wave_wide_available", None)
        if ext_av is None:
            return True
        return not all(bool(ext_av(b, st.H, st.I, True)) for b in bits_set)

    def add_layer(self, li: int) -> None:
        if li in self.stores:
            return
        experts = self._experts
        own = experts.get(li) if isinstance(experts, dict) else experts
        st = Exl3LayerStore(
            self.ckpt, li, self.dev, tp=self.tp, rank=self.rank, experts=own,
            arena=self.arena, **self._load_kw,
        )
        bits_set = getattr(st, "bits_set", (st.bits,))
        is_mixed = bool(getattr(st, "is_mixed", False))
        fast_lib = _get_x4c_fast_lib()
        ext_av = getattr(self.ext, "exl3_wave_wide_available", None)

        all_fast_ok = True
        all_ext_ok = True
        for b in bits_set:
            f_ok = self._fast_wide_available(int(b), int(st.H), int(st.I))
            e_ok = bool(ext_av(b, st.H, st.I, True)) if (not f_ok and ext_av is not None) else (
                bool(ext_av(b, st.H, st.I, True)) if (ext_av is not None and not _cubin_dir_has_manifest()) else False
            )
            if not f_ok:
                all_fast_ok = False
            if not e_ok:
                all_ext_ok = False
            if not (f_ok or e_ok):
                desc = (
                    self.ext.exl3_wave_wide_describe().strip()
                    if (self.ext is not None and hasattr(self.ext, "exl3_wave_wide_describe"))
                    else ""
                )
                raise RuntimeError(
                    f"layer {li}: no guarded wide canon pair for K={b} H={st.H} I={st.I} "
                    f"(manifest.json or uk{b}_m8w_k6144{'_n' + str(st.I) if st.I != 2048 else ''} + "
                    f"dk{b}_m8g_{'k' + str(st.I) + '_' if st.I != 2048 else ''}n6144 in "
                    f"VLLM_MOE_W2_EXL3_WAVE_WIDE_CUBIN_DIR="
                    f"{os.environ.get('VLLM_MOE_W2_EXL3_WAVE_WIDE_CUBIN_DIR', '')}): " + desc
                )

        use_fast_wide = is_mixed or (
            fast_lib is not None
            and hasattr(fast_lib, "exl3_wide_layer_mixed_c")
            and all_fast_ok
            and (_cubin_dir_has_manifest() or not all_ext_ok)
        )
        if use_fast_wide:
            if fast_lib is None or not hasattr(fast_lib, "exl3_wide_layer_mixed_c"):
                raise RuntimeError(
                    f"layer {li}: K={bits_set} requires VLLM_TQ_EXL3_X4C_FAST_SO "
                    "built with exl3_wide_layer_mixed_c + exl3_x4c_layer_mixed_fast_c"
                )
            if hasattr(fast_lib, "exl3_wide_mixed_init_c") and (
                self.dev.type == "cuda" or not isinstance(fast_lib, ctypes.CDLL)
            ):
                dev_idx = self.dev.index or 0
                for b in bits_set:
                    rc = fast_lib.exl3_wide_mixed_init_c(dev_idx, int(b), int(st.H), int(st.I))
                    if rc != 0:
                        raise RuntimeError(
                            f"layer {li}: exl3_wide_mixed_init_c(dev={dev_idx}, K={b}, H={st.H}, I={st.I}) failed rc={rc}"
                        )
        self._use_fast_wide[li] = use_fast_wide

        if self.layers:
            assert (st.H, st.I, st.E) == (self.H, self.I, self.E), "one geometry per tier"
        else:
            self.H, self.I, self.E = st.H, st.I, st.E
        self.layers.append(li)
        self._work_dirty = True
        self.stores[li] = st
        self.reach[li] = len(st.owned)
        self.own[li] = None if len(st.owned) == st.E else st.owned_mask().to(torch.float32)
        if self._log:
            k_desc = (
                "+".join(f"{b}({st.counts_by_k[b]})" for b in bits_set)
                if is_mixed
                else str(st.bits)
            )
            arena_desc = (
                f", arena {self.arena.reserved_bytes / 2**30:.2f} GiB "
                f"({self.arena.num_slabs} slabs, +{self.arena.slack_bytes / 2**20:.1f} MiB slack)"
                if self.arena is not None else ""
            )
            self._log(f"exl3 tier: layer {li} K={k_desc} I={st.I} experts {len(st.owned)}/{st.E} "
                      f"{st.nbytes / 2**30:.2f} GiB in {st.load_s:.1f} s"
                      + (f", prefill {self.prefill_route(li, 1 << 30)} from {self.x4c_min_rows} rows"
                         if self.prefill == "x4c" else "")
                      + arena_desc)
        if self.x4c_prealloc and self.prefill == "x4c" and self._x4c is None and self.x4c_ok(li):
            self.preallocate_x4c()

    def _layer_wide_caps(self, li: int, T: int) -> tuple[int, int]:
        st = self.stores[li]
        if not getattr(st, "is_mixed", False):
            return slot_cap(T, self.topk, self.reach[li]), 0
        ba, bb = st.bits_set
        return (
            slot_cap_tight(T, self.topk, st.counts_by_k[ba]),
            slot_cap_tight(T, self.topk, st.counts_by_k[bb]),
        )

    def _ensure_work(self) -> None:
        self._work_dirty = False
        n = max(sum(self._layer_wide_caps(li, self.max_rows)) for li in self.layers)
        if n <= self.n_cap:
            return
        if self.dev.type == "cuda" and torch.cuda.is_available():
            assert not torch.cuda.is_current_stream_capturing(), "tier work buffers must exist before graph capture"
        self.n_cap = n
        dv, hv = self.dev, torch.half
        self.rm = torch.full((n, 8), -1, dtype=torch.int32, device=dv)
        self.rw = torch.zeros((n, 8), dtype=torch.float32, device=dv)
        self.st = torch.zeros((9 * n,), dtype=torch.int64, device=dv)
        self.nl = torch.zeros((4,), dtype=torch.int32, device=dv)
        self.a_had = torch.zeros((2 * n, 8, self.H), dtype=hv, device=dv)
        self.c_up = torch.zeros((2 * n, 8, self.I), dtype=hv, device=dv)
        self.d_in = torch.zeros((n, 8, self.I), dtype=hv, device=dv)
        self.c_down = torch.zeros((n, 8, self.H), dtype=hv, device=dv)
        self.xh = torch.zeros((self.max_rows, self.H), dtype=hv, device=dv)
        self.out = torch.zeros((self.max_rows, self.H), dtype=torch.float32, device=dv)
        self.idb = torch.zeros((self.max_rows, self.topk), dtype=torch.int64, device=dv)
        self.wz = torch.zeros((self.max_rows, self.topk), dtype=torch.float32, device=dv)

    # ---- facts ----
    def bits(self, li: int) -> int:
        return self.stores[li].bits

    def weight_bytes(self) -> int:
        return sum(s.nbytes for s in self.stores.values())

    def work_bytes(self) -> int:
        ts = (self.rm, self.rw, self.st, self.a_had, self.c_up, self.d_in, self.c_down, self.xh, self.out,
              self.idb, self.wz)
        return sum(t.numel() * t.element_size() for t in ts)

    def x4c_bytes(self) -> int:
        if self._x4c is None:
            return 0
        return sum(t.numel() * t.element_size() for t in self._x4c)

    def x4c_vmm_stats(self) -> dict[str, object]:
        return {
            "allocated": self._x4c is not None,
            "preallocated": self._x4c_preallocated,
            "x4c_bytes": self.x4c_bytes(),
            "vmm_grants": self._x4c_vmm_grants,
            "all4_compressed": self._x4c_vmm_grants == (1, 1, 1, 1),
        }

    def _alloc_x4c_bufs(self, *, vmm_mod=None, fast_lib=None, prealloc: bool = False) -> tuple[int, int, int, int]:
        """Allocate all 4 x4c scratch buffers (optionally inside SM120 VMM COMP_GENERIC=1 MemPool)
        and fail-closed synchronize exl3_x4c_set_vmm_wb_c against actual GRANTED_COMP == 1."""
        import contextlib

        assert self.H > 0 and self.I > 0, "x4c buffers require at least one loaded layer"
        if self.dev.type == "cuda" and torch.cuda.is_available():
            assert not torch.cuda.is_current_stream_capturing(), "x4c work buffers must exist before graph capture"
        if vmm_mod is None:
            vmm_mod = _load_vmm_comp_mod(self.dev)
        if fast_lib is None:
            fast_lib = _get_x4c_fast_lib()

        dev, hv, cc = self.dev, torch.half, self.x4c_chunk
        vmm_ctx = (
            vmm_mod.compressible_mem_pool(dev.index or 0, compress=True)
            if vmm_mod is not None
            else contextlib.nullcontext()
        )
        # Allocate ALL 4 zero-padded x4c scratch buffers (a16x4, c_up, di16x4, c_down) in
        # COMP_GENERIC=1 VMM memory (silicon-verified V2 beats a16x4-only V1 by -0.53..-1.70%).
        with vmm_ctx:
            self._x4c = (
                torch.empty((2 * cc, 4, self.H // 16, 256), dtype=hv, device=dev),
                torch.empty((2 * cc, 64, self.I), dtype=hv, device=dev),
                torch.empty((cc, 4, self.I // 16, 256), dtype=hv, device=dev),
                torch.empty((cc, 64, self.H), dtype=hv, device=dev),
            )
        if vmm_mod is not None:
            self._x4c_vmm_grants = tuple(
                int(vmm_mod.verify_tensor_compressed(t).get("granted_comp", 0)) for t in self._x4c
            )
        else:
            self._x4c_vmm_grants = (0, 0, 0, 0)
        self._x4c_preallocated = bool(prealloc)
        # Fail-closed: enable .wb coalescing in x4c_stage_in ONLY when a16x4 actually got GRANTED_COMP=1
        # (prevents +0.11..+0.28% .wb penalty on uncompressed fallback memory).
        if fast_lib is not None and hasattr(fast_lib, "exl3_x4c_set_vmm_wb_c"):
            fast_lib.exl3_x4c_set_vmm_wb_c(1 if self._x4c_vmm_grants[0] == 1 else 0)
        return self._x4c_vmm_grants

    def preallocate_x4c(self) -> bool:
        """Opt-in eager pre-allocation for self._x4c when VLLM_MOET_VMM_COMPRESS=1 is active.

        Allocates all 4 VMM-compressed x4c scratch buffers (312 MiB @ cc=128, 458.25 MiB @ cc=188)
        before vLLM KV-cache profiling so tight gpu_memory_utilization=0.97 runs account for the
        device-private VMM MemPool upfront instead of fragmenting post-KV headroom.
        Fail-closed: stays inert if VLLM_MOET_VMM_COMPRESS is inactive or vmm_compress_sm120 is
        unavailable on this device, and strictly preserves GRANTED_COMP == 1 gating.
        """
        if self._x4c is not None and self._x4c[3].shape[0] >= self.x4c_chunk:
            return True
        if self.H <= 0 or self.I <= 0 or not _vmm_compress_requested():
            return False
        vmm_mod = _load_vmm_comp_mod(self.dev)
        if vmm_mod is None:
            fast_lib = _get_x4c_fast_lib()
            if fast_lib is not None and hasattr(fast_lib, "exl3_x4c_set_vmm_wb_c"):
                fast_lib.exl3_x4c_set_vmm_wb_c(0)
            return False
        grants = self._alloc_x4c_bufs(vmm_mod=vmm_mod, prealloc=True)
        if self._log:
            self._log(
                f"exl3 tier: pre-allocated x4c VMM scratch {self.x4c_bytes() / 2**20:.2f} MiB "
                f"(cc={self.x4c_chunk}, vmm_grants={grants}, all4={grants == (1, 1, 1, 1)})"
            )
        return True

    def grid(self, li: int, T: int) -> int:
        return sum(self._layer_wide_caps(li, T))

    def x4c_ok(self, li: int) -> bool:
        st = self.stores[li]
        bits_set = getattr(st, "bits_set", (st.bits,))
        fl = _get_x4c_fast_lib()
        if getattr(st, "is_mixed", False):
            if fl is None or not hasattr(fl, "exl3_x4c_layer_mixed_fast_c"):
                return False
        if fl is not None and hasattr(fl, "exl3_x4c_available_c"):
            dev_idx = self.dev.index or 0
            if all(bool(fl.exl3_x4c_available_c(int(dev_idx), int(b), int(st.H), int(st.I))) for b in bits_set):
                return True
        av = getattr(self.ext, "exl3_wave_x4c_available", None)
        if av is None:
            return False
        return all(bool(av(b, st.H, st.I)) for b in bits_set)

    def prefill_route(self, li: int, rows: int | None = None) -> str:
        if self.prefill == "x4c":
            if (rows is None or rows >= self.x4c_min_rows) and self.x4c_ok(li):
                return "x4c"
            return "generic"
        if self.prefill != "auto":
            return self.prefill
        st = self.stores[li]
        if getattr(st, "is_mixed", False):
            return "generic"
        x4 = getattr(self.ext, "exl3_wave_x4_mul1_available", None)
        if self.tp == 1 and st.I == 2048 and x4 is not None and x4(st.bits, st.H):
            return "x4"
        return "generic"

    def describe(self) -> str:
        ks = {}
        for li in self.layers:
            ks.setdefault(self.bits(li), []).append(li)
        return (f"Exl3Tier {self.ckpt.dir}: {len(self.layers)} layers ("
                + ", ".join(f"K={k}: {v[0]}..{v[-1]}" if len(v) > 1 else f"K={k}: {v[0]}" for k, v in sorted(ks.items()))
                + f"), H={self.H} I={self.I} (TP{self.tp} rank {self.rank}), experts "
                f"{min(self.reach.values())}/{self.E}, weights {self.weight_bytes() / 2**30:.2f} GiB, work "
                f"{self.work_bytes() / 2**20:.0f} MiB ({self.n_cap} slots at {self.max_rows} rows), "
                f"act_limit {self.act_limit}, prefill {self.prefill}")

    # ---- weights of the pairs this rank serves ----
    def _weights(self, li: int, ids: torch.Tensor, w: torch.Tensor, mask, dst: torch.Tensor) -> torch.Tensor:
        dst.copy_(w)
        if mask is not None:
            dst.masked_fill_(mask, 0.0)
        own = self.own[li]
        if own is not None:
            dst.mul_(own[ids.to(torch.long).clamp(0, self.E - 1)])
        return dst

    # ---- WIDE: capture-safe ----
    def _wide(self, li: int, x: torch.Tensor, ids: torch.Tensor, wz: torch.Tensor) -> torch.Tensor:
        T = ids.shape[0]
        st = self.stores[li]
        out = self.out[:T]
        if x.dtype == torch.half and x.is_contiguous():
            xh = x
        else:
            xh = self.xh[:T]
            xh.copy_(x)
        if ids.dtype in (torch.int64, torch.int32) and ids.is_contiguous():
            idb = ids
        else:
            idb = self.idb[:T]
            idb.copy_(ids)

        is_mixed = bool(getattr(st, "is_mixed", False))
        if is_mixed or self._should_use_fast_wide(li, st):
            bits_set = getattr(st, "bits_set", (st.bits,))
            if is_mixed:
                ba, bb = bits_set
                na, nb = self._layer_wide_caps(li, T)
                anc_a, anc_b = int(st.anchors[ba]), int(st.anchors[bb])
            else:
                ba = int(bits_set[0])
                bb = 0
                na = slot_cap(T, self.topk, self.reach[li])
                nb = 0
                anchors = getattr(st, "anchors", None)
                anc_a = int(anchors[ba]) if (isinstance(anchors, dict) and ba in anchors) else int(st.anchor)
                anc_b = anc_a
            fast_lib = _get_x4c_fast_lib()
            ebits_ptr = st.expert_bits_dev.data_ptr() if getattr(st, "expert_bits_dev", None) is not None else 0
            rc = fast_lib.exl3_wide_layer_mixed_c(
                self.dev.index or 0,
                torch.cuda.current_stream(self.dev).cuda_stream,
                xh.data_ptr(), out.data_ptr(),
                idb.data_ptr(), wz.data_ptr(),
                st.ptab.data_ptr(), ebits_ptr,
                self.rm.data_ptr(), self.rw.data_ptr(), self.st.data_ptr(), self.nl.data_ptr(),
                self.a_had.data_ptr(), self.c_up.data_ptr(), self.d_in.data_ptr(), self.c_down.data_ptr(),
                int(T), int(self.topk), int(st.E), int(self.H), int(self.I),
                int(ba), int(bb), int(na), int(nb),
                anc_a, anc_b,
                1 if idb.dtype == torch.int32 else 0,
                1 if wz.dtype == torch.half else 0,
                1,
                int(self.mixed_wide_par) if is_mixed else 0,
                float(self.act_limit),
            )
            if rc != 0:
                raise RuntimeError(f"exl3_wide_layer_mixed_c failed rc={rc} at layer {li}")
            return out

        n = slot_cap(T, self.topk, self.reach[li])
        self.ext.exl3_decode_wave_wide_topk(
            xh, out, idb, wz, st.ptab, self.rm[:n], self.rw[:n], self.st[:9 * n], self.nl,
            self.a_had, self.c_up, self.d_in, self.c_down, st.bits, st.anchor, True, self.act_limit)
        return out

    @torch.inference_mode()
    def forward_topk(self, li: int, x: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor,
                     mask: torch.Tensor | None = None) -> torch.Tensor:
        T, k = topk_ids.shape
        assert k == self.topk and x.shape == (T, self.H), (tuple(x.shape), tuple(topk_ids.shape))
        if self._work_dirty:
            self._ensure_work()
        if T <= self.max_rows:
            if (mask is None and self.own[li] is None and topk_weights.is_contiguous()
                    and topk_weights.dtype in (torch.float32, torch.half)):
                wz = topk_weights
            else:
                wz = self._weights(li, topk_ids, topk_weights, mask, self.wz[:T])
            return self._wide(li, x, topk_ids, wz)
        if self.dev.type == "cuda" and torch.cuda.is_available():
            assert not torch.cuda.is_current_stream_capturing(), \
                f"{T} rows inside CUDA-graph capture: the capture envelope must end at max_rows = {self.max_rows}"
        route = self.prefill_route(li, T)
        _use_fast_x4c = (route == "x4c" and _get_x4c_fast_lib() is not None)
        y = torch.empty((T, self.H), dtype=torch.float32, device=self.dev) if _use_fast_x4c else torch.zeros((T, self.H), dtype=torch.float32, device=self.dev)
        if route == "wide":
            for r0 in range(0, T, self.max_rows):
                r1 = min(T, r0 + self.max_rows)
                wz = self._weights(li, topk_ids[r0:r1], topk_weights[r0:r1],
                                   None if mask is None else mask[r0:r1], self.wz[:r1 - r0])
                y[r0:r1].copy_(self._wide(li, x[r0:r1], topk_ids[r0:r1], wz))
            return y
        w = self._weights(li, topk_ids, topk_weights, mask,
                          torch.empty((T, k), dtype=torch.float32, device=self.dev))
        if route == "x4":
            self._x4_route(li, x, topk_ids, w, y)
        elif route == "x4c":
            self._x4c_route(li, x, topk_ids, w, y)
        else:
            self._generic_route(li, x, topk_ids, w, y)
        return y

    # ---- x4c: column-split prefill canons, wide launch sets (eager; uniform & mixed K) ----
    def _x4c_route(self, li, x, ids, w, y):
        fast_lib = _get_x4c_fast_lib()
        st = self.stores[li]
        E, k, p, dev = st.E, ids.shape[1], st.ptab, self.dev
        is_mixed = bool(getattr(st, "is_mixed", False))
        fw = w.reshape(-1)
        fe_all = ids.reshape(-1).to(torch.long)
        live = (fw != 0) & (fe_all >= 0) & (fe_all < E)
        fe = fe_all[live]
        if fe.numel() == 0:
            if fast_lib is not None:
                y.zero_()
            return
        tok = torch.arange(x.shape[0], device=dev).repeat_interleave(k)[live]
        if is_mixed:
            fe_key = st.x4c_perm[fe]
            order = torch.argsort(fe_key, stable=True)
            cnt = torch.bincount(fe_key, minlength=E)[:E]
            built = x4_slots(cnt, tok[order], fw[live][order], group=1)
            if built is None:
                y.zero_()
                return
            rm, rw, se_p, n = built
            n_a = int(((cnt[:st.x4c_e_a] + 63) // 64).sum().item())
            n_b = n - n_a
            se = st.x4c_inv_perm[se_p]
        else:
            order = torch.argsort(fe, stable=True)
            built = x4_slots(torch.bincount(fe, minlength=E)[:E], tok[order], fw[live][order], group=1)
            if built is None:
                if fast_lib is not None:
                    y.zero_()
                return
            rm, rw, se, n = built
            n_a, n_b = n, 0

        c = min(self.x4c_chunk, n)
        if self._x4c is None or self._x4c[3].shape[0] < c:
            self._alloc_x4c_bufs(fast_lib=fast_lib, prealloc=False)
        il = lambda a, b: torch.stack((p[a][se], p[b][se]), dim=1).reshape(2 * n).contiguous()  # noqa: E731
        xh = x.to(torch.half).contiguous()
        up_tr, up_suh, up_svh = il(0, 1), il(2, 3), il(4, 5)
        dn_tr, dn_suh, dn_svh = p[6][se].contiguous(), p[7][se].contiguous(), p[8][se].contiguous()
        if fast_lib is not None:
            a16x4, c_up, di16x4, c_down = self._x4c
            if is_mixed:
                ba, bb = st.bits_set
                rc = fast_lib.exl3_x4c_layer_mixed_fast_c(
                    dev.index or 0, torch.cuda.current_stream(dev).cuda_stream,
                    xh.data_ptr(), y.data_ptr(), rm.data_ptr(), rw.data_ptr(),
                    up_tr.data_ptr(), up_suh.data_ptr(), up_svh.data_ptr(),
                    dn_tr.data_ptr(), dn_suh.data_ptr(), dn_svh.data_ptr(),
                    a16x4.data_ptr(), c_up.data_ptr(), di16x4.data_ptr(), c_down.data_ptr(),
                    xh.shape[0], self.H, self.I, n_a, n_b, int(ba), int(bb),
                    self.x4c_chunk, float(self.act_limit), 1, int(k),
                )
            else:
                rc = fast_lib.exl3_x4c_layer_fast_c(
                    dev.index or 0, torch.cuda.current_stream(dev).cuda_stream,
                    xh.data_ptr(), y.data_ptr(), rm.data_ptr(), rw.data_ptr(),
                    up_tr.data_ptr(), up_suh.data_ptr(), up_svh.data_ptr(),
                    dn_tr.data_ptr(), dn_suh.data_ptr(), dn_svh.data_ptr(),
                    a16x4.data_ptr(), c_up.data_ptr(), di16x4.data_ptr(), c_down.data_ptr(),
                    xh.shape[0], self.H, self.I, n, st.bits, self.x4c_chunk, float(self.act_limit),
                    1, int(k),
                )
            if rc != 0:
                raise RuntimeError(f"exl3_x4c_layer_fast_c failed rc={rc}")
            return
        self.ext.exl3_decode_wave_x4c_layer(
            xh, y, rm, rw, up_tr, up_suh, up_svh,
            dn_tr, dn_suh, dn_svh,
            *self._x4c, st.bits, self.x4c_chunk, self.act_limit)

    # ---- generic fused kernel (eager): fallback for 256 < T < 512 or missing prefill canon ----
    def _generic_bufs(self):
        if self._gen is None:
            conc = int(self.ext.exl3_moe_max_concurrency(self.dev.index or 0))
            hv = torch.half
            self._gen = (torch.empty((conc, GENERIC_MAX_ROWS, self.H), dtype=hv, device=self.dev),
                         torch.empty((conc, GENERIC_MAX_ROWS, self.H), dtype=hv, device=self.dev),
                         torch.empty((conc, GENERIC_MAX_ROWS, self.I), dtype=hv, device=self.dev),
                         torch.empty((conc, GENERIC_MAX_ROWS, self.I), dtype=hv, device=self.dev))
        return self._gen

    def _generic_single_k(self, st, xh, ids, w, y, K: int):
        E, k, p = st.E, ids.shape[1], st.ptab
        bufs = self._generic_bufs()
        stack = [(0, xh.shape[0])]
        while stack:
            t0, t1 = stack.pop()
            n = t1 - t0
            fe = ids[t0:t1].reshape(-1).to(torch.long).clone()
            fw = w[t0:t1].reshape(-1)
            fe[(fw == 0) | (fe < 0) | (fe >= E)] = E
            cnt = torch.bincount(fe, minlength=E + 1)
            if n > 1 and int(cnt[:E].max()) > GENERIC_MAX_ROWS:
                mid = (t0 + t1) // 2
                stack.append((mid, t1))
                stack.append((t0, mid))
                continue
            na = int((cnt[:E] > 0).sum())
            if na == 0:
                continue
            order = torch.argsort(fe, stable=True)
            tok = torch.arange(n, device=self.dev).repeat_interleave(k)[order]
            ws = fw[order].to(torch.half)
            self.ext.exl3_moe(xh[t0:t1], y[t0:t1], cnt, tok, ws, *bufs, 0, K, K, K,
                              p[0], p[2], p[4], p[1], p[3], p[5], p[6], p[7], p[8],
                              False, True, False, True, False, True, self.act_limit, na)

    def _generic_route(self, li, x, ids, w, y):
        st = self.stores[li]
        xh = x.to(torch.half).contiguous()
        if not getattr(st, "is_mixed", False):
            self._generic_single_k(st, xh, ids, w, y, st.bits)
            return
        ids_clamped = ids.to(torch.long).clamp(0, st.E - 1)
        eb = st.expert_bits_dev[ids_clamped]
        for b in st.bits_set:
            wk = torch.where(eb == b, w, torch.zeros((), dtype=w.dtype, device=w.device))
            self._generic_single_k(st, xh, ids, wk, y, int(b))

    # ---- x4 MUL1 driver (eager, whole experts, uniform K) ----
    def _x4_route(self, li, x, ids, w, y):
        st = self.stores[li]
        assert st.I == 2048 and self.tp == 1 and not getattr(st, "is_mixed", False), \
            "the x4 canons exist for uniform-K whole experts only"
        E, k, p, dev = st.E, ids.shape[1], st.ptab, self.dev
        fw = w.reshape(-1)
        live = fw != 0
        fe = ids.reshape(-1).to(torch.long)[live]
        if fe.numel() == 0:
            return
        tok = torch.arange(x.shape[0], device=dev).repeat_interleave(k)[live]
        order = torch.argsort(fe, stable=True)
        built = x4_slots(torch.bincount(fe, minlength=E)[:E], tok[order], fw[live][order])
        if built is None:
            return
        rm, rw, se, G = built
        if self._x4 is None:
            hv = torch.half
            self._x4 = (torch.empty((12, 4, 384, 256), dtype=hv, device=dev),
                        torch.empty((12, 64, self.I), dtype=hv, device=dev),
                        torch.empty((6, 4, 128, 256), dtype=hv, device=dev),
                        torch.empty((6, 64, self.H), dtype=hv, device=dev))
        il = lambda a, b: torch.stack((p[a][se], p[b][se]), dim=1).reshape(G, 12).contiguous()  # noqa: E731
        self.ext.exl3_decode_wave_x4_layer_mul1(
            x.to(torch.half).contiguous(), y, rm, rw, il(0, 1), il(2, 3), il(4, 5),
            p[6][se].view(G, 6).contiguous(), p[7][se].view(G, 6).contiguous(), p[8][se].view(G, 6).contiguous(),
            *self._x4, self.act_limit, st.bits)
