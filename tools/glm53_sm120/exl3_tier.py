#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""exl3_tier — the routed-expert tier of GLM-5.3 served from an EXL3 (MUL1) checkpoint.

A generalisation of vLLM-MoeT's `moe_w2_exl3.py::Exl3BaseTier` to what the GLM-5.3 checkpoints need:

  * K per LAYER, read from the checkpoint (3.0: K=3 in layers 3-77, K=4 in the MTP draft layer 78; 5.75: K=6 in
    layers 3-28 and 49-78, K=5 in 29-48). Nothing about K is configured.
  * the MUL1 base (the codebook of our checkpoints; the MoeT tier's fast routes are 3INST (2,2,1) only).
  * the WIDE route of the patched fork (`exl3_decode_wave_wide_topk`: device-side slot builder + guarded M8 canons,
    six launches per MoE layer call, capture-safe) as the decode route, canons by name
    `uk{K}_m8w_k6144[_n512]` / `dk{K}_m8g[_k512]_n6144`.
  * two layouts: the TP rank slice I/TP of every expert (our production stack: `tp=4, rank=r`) and whole experts
    with per-rank ownership (the MoeT stack: `experts=<global ids this rank owns>`).
  * the HYBRID checkpoint (ADDENDUM item 8): this tier serves ONLY the routed experts of layers 3-77 and the experts
    of the MTP draft layer 78; attention, shared experts, dense MLPs, lm_head and embeddings stay with the serving
    stack as it loads them today. The draft layer lives on the last pipeline stage (`stage_layers`).

Like `moe_w2_exl3.py` this module imports nothing of vLLM, so it is parity-tested standalone on one card
(`tests/tier_layer.py`) and can be dropped into either stack (`STACKS.md`).

    tier = Exl3Tier("/models/GLM-5.3-exl3-3.0", layers=stage_layers(78, (41, 37), stage=1), device="cuda:0",
                    tp=4, rank=2)
    y = tier.forward_topk(li, x, topk_ids, topk_weights)        # (T, H) float32 = this rank's share

Routes of `forward_topk` (rows T of one MoE layer call):
  T <= max_rows (256)   WIDE: one fixed grid per T, sized `slot_cap(T, k, reach)`; no host sync, no host decision
                        from device data, every buffer at a stable address -> legal inside CUDA-graph capture and
                        identical in eager mode. Rows beyond 8 per expert take further slots of that expert.
  T >  max_rows         eager only (never inside capture; the caller's graph envelope must end at max_rows):
       "generic"        the fork's fused `exl3_moe` (any K 3..6, MUL1, any geometry; host-built expert lists).
                        The existing fallback for the TP slice, where no prefill canon exists.
       "wide"           the WIDE route over chunks of max_rows rows (only canons verified on silicon).
       "x4"             the fork's group-of-6 x4 driver with the MUL1 canon pair of this K
                        (`exl3_decode_wave_x4_layer_mul1`), whole experts only.
       "x4c"            the column-split x4c canons (64 rows per expert slot, TP slice AND whole experts) in wide
                        launch sets of `x4c_chunk` slots (`exl3_decode_wave_x4c_layer`), for calls of at least
                        `x4c_min_rows` rows; fewer rows, or no x4c canon / launcher for the layer -> generic.
                        The cost of x4c follows the SLOTS (about 8.7 us per slot of one TP4 rank; 250 .. 410
                        slots per call), the cost of generic the ROWS and the SKEW of the routing (it takes at
                        most 128 rows per expert and call and halves the token range until that holds: 3 .. 16
                        sub-calls for a 2048-row chunk of real routing). Measured on real routing (session
                        X4C-REAL): x4c is the cheaper route from 512 rows at every layer, 0.18 .. 0.37 x at 2048.
       "auto"           x4 for whole experts when its canons are loaded, else generic.

Contract (as in the MoeT tier): a (token, expert) pair with weight 0 contributes nothing and is never decoded;
`mask` (True = served elsewhere) and pairs of experts this rank does not own are zeroed on the weight side.
The returned tensor of the WIDE route is a view of a tier-owned buffer: consume it before the next call.
`act_limit` 0.0 = no clamp (every parity number of this project; the MoeT default is 10.0 — see STACKS.md).
"""
from __future__ import annotations

import importlib
import os
import sys
import types

import torch

_X4C_FAST_LIB = None
_X4C_FAST_CHECKED = False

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
        _X4C_FAST_LIB = lib
    return _X4C_FAST_LIB


try:                                    # as a package member or as a plain module next to exl3_ckpt.py
    from .exl3_ckpt import Exl3Checkpoint, Exl3LayerStore
except ImportError:                     # pragma: no cover
    from exl3_ckpt import Exl3Checkpoint, Exl3LayerStore

_EXT = None
WIDE_MAX_ROWS = 256                     # token rows of one device-side slot build (the builder's limit)
GENERIC_MAX_ROWS = 128                  # rows per expert the fused exl3_moe stages per call


def load_ext(repo: str | None = None):
    """the patched fork's CUDA extension without the heavy package __init__ (the MoeT tier's `_load_ext`).
    repo = a checkout of Flying Dutchman with the glm53-wide patches (env VLLM_MOE_W2_EXL3_REPO, default /fd).
    The canon directory (VLLM_MOE_W2_EXL3_WAVE_WIDE_CUBIN_DIR) must be set before the first probe."""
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
        raise RuntimeError(f"the extension of {repo} has no wide launcher: it is not the patched fork "
                           "(integration/patches/0001-*.patch)")
    return _EXT


def slot_cap(tokens: int, topk: int, reach: int) -> int:
    """worst-case expert slots of a step (8 rows per slot): `exl3_wave_wide_slot_cap` of the extension."""
    pairs = tokens * topk
    u = min(pairs, reach)
    return u + (pairs - u) // 8


def stage_layers(num_hidden_layers: int = 78, partition=(41, 37), stage: int = 0, first_moe: int = 3,
                 draft: bool = True) -> list[int]:
    """layers whose routed experts ONE pipeline stage serves: its share of the partition (production:
    VLLM_PP_LAYER_PARTITION=41,37) from the first MoE layer on, plus — on the LAST stage only — the MTP draft
    layer (index num_hidden_layers; the drafter exists only there: REPORT-k4-mtp section 3.1)."""
    assert sum(partition) == num_hidden_layers and 0 <= stage < len(partition), (partition, num_hidden_layers)
    lo = sum(partition[:stage])
    out = [li for li in range(lo, lo + partition[stage]) if li >= first_moe]
    if draft and stage == len(partition) - 1:
        out.append(num_hidden_layers)
    return out


def x4_slots(counts: torch.Tensor, tok_sorted: torch.Tensor, wts_sorted: torch.Tensor, group: int = 6):
    """expert-major slots of <= 64 rows, in groups of `group` (6 = the contract of the fork's x4 driver, the same
    construction as moe_w2_exl3.py::build_x4_slots; 1 = exactly the live slots, what the x4c canons want: a dead
    slot must not be launched). -> row_map (S, 64) int32, row_w (S, 64) half, slot_expert (S,), G; S = group * G"""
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
    """Routed experts of the layers ONE rank serves, on one device, with K per layer."""

    def __init__(self, ckpt, layers=(), device: str = "cuda:0", *, tp: int = 1, rank: int = 0, experts=None,
                 topk: int = 8, max_rows: int = WIDE_MAX_ROWS, act_limit: float = 0.0, prefill: str = "auto",
                 ext=None, repo: str | None = None, workers: int = 4, drop_cache: bool = False,
                 verify_mul1: bool = True, log=None, x4c_min_rows: int | None = None,
                 x4c_chunk: int | None = None):
        """ckpt: an Exl3Checkpoint or its directory. layers: the layer indices this rank serves (stage_layers).
        tp / rank: the TP rank slice (production layout); experts: None = all, a sequence of global ids, or
        {layer: sequence} = ownership (MoeT layout; non-owned pairs get weight 0 here).
        max_rows: the largest row count of the WIDE route = the largest CUDA-graph size the caller captures
        (<= 256). drop_cache: release the page cache of every layer after it is on the device (whole-model loads
        on a serving host)."""
        assert 1 <= max_rows <= WIDE_MAX_ROWS, f"max_rows {max_rows}: the slot builder takes at most {WIDE_MAX_ROWS}"
        assert prefill in ("auto", "generic", "wide", "x4", "x4c"), prefill
        # x4c route: its two knobs default from the environment so that a serving stack sets them without a patch
        self.x4c_min_rows = int(os.environ.get("VLLM_TQ_EXL3_X4C_MIN_ROWS", "512")) if x4c_min_rows is None \
            else int(x4c_min_rows)
        self.x4c_chunk = int(os.environ.get("VLLM_TQ_EXL3_X4C_CHUNK", "128")) if x4c_chunk is None else int(x4c_chunk)
        assert self.x4c_chunk >= 1
        self._x4c = None
        self.ckpt = ckpt if isinstance(ckpt, Exl3Checkpoint) else Exl3Checkpoint(ckpt)
        self.dev, self.tp, self.rank, self.topk = torch.device(device), tp, rank, topk
        self.max_rows, self.act_limit, self.prefill = max_rows, float(act_limit), prefill
        self.ext = ext if ext is not None else load_ext(repo)
        self._load_kw = dict(workers=workers, drop_cache=drop_cache, verify_mul1=verify_mul1)
        self._experts, self._log = experts, log
        self.layers: list[int] = []
        self.stores: dict[int, Exl3LayerStore] = {}
        self.own: dict[int, torch.Tensor | None] = {}
        self.reach: dict[int, int] = {}
        self.H = self.I = self.E = 0
        self.n_cap = 0
        self._gen = None
        self._x4 = None
        self._work_dirty = True
        for li in layers:
            self.add_layer(int(li))
        if self.layers:
            self._ensure_work()

    def add_layer(self, li: int) -> None:
        """place the routed experts of layer `li` on the device (a serving stack calls this once per MoE layer
        from its weight post-processing hook; the work buffers are sized at the first forward, i.e. in the
        stack's warm-up run, before any CUDA-graph capture)."""
        if li in self.stores:
            return
        experts = self._experts
        own = experts.get(li) if isinstance(experts, dict) else experts
        st = Exl3LayerStore(self.ckpt, li, self.dev, tp=self.tp, rank=self.rank, experts=own, **self._load_kw)
        if not self.ext.exl3_wave_wide_available(st.bits, st.H, st.I, True):
            raise RuntimeError(
                f"layer {li}: no guarded wide canon pair for K={st.bits} H={st.H} I={st.I} "
                f"(uk{st.bits}_m8w_k6144{'_n512' if st.I == 512 else ''} + dk{st.bits}_m8g_"
                f"{'k512_' if st.I == 512 else ''}n6144 in VLLM_MOE_W2_EXL3_WAVE_WIDE_CUBIN_DIR="
                f"{os.environ.get('VLLM_MOE_W2_EXL3_WAVE_WIDE_CUBIN_DIR', '')}): "
                + self.ext.exl3_wave_wide_describe().strip())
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
            self._log(f"exl3 tier: layer {li} K={st.bits} I={st.I} experts {len(st.owned)}/{st.E} "
                      f"{st.nbytes / 2**30:.2f} GiB in {st.load_s:.1f} s"
                      + (f", prefill {self.prefill_route(li, 1 << 30)} from {self.x4c_min_rows} rows"
                         if self.prefill == "x4c" else ""))

    def _ensure_work(self) -> None:
        """work tables + scratch of the WIDE route: ONE set for the largest grid, shared by all layers and all
        T (a smaller T launches a prefix of the same buffers; the slot-table view keeps its own stride), and
        the persistent i/o buffers (launch arguments are frozen into a captured graph by address)."""
        self._work_dirty = False
        n = max(slot_cap(self.max_rows, self.topk, r) for r in self.reach.values())
        if n <= self.n_cap:
            return
        assert not torch.cuda.is_current_stream_capturing(), "tier work buffers must exist before graph capture"
        self.n_cap = n
        dv, hv = self.dev, torch.half
        self.rm = torch.full((n, 8), -1, dtype=torch.int32, device=dv)
        self.rw = torch.zeros((n, 8), dtype=torch.float32, device=dv)
        self.st = torch.zeros((9 * n,), dtype=torch.int64, device=dv)
        self.nl = torch.zeros((2,), dtype=torch.int32, device=dv)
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

    def grid(self, li: int, T: int) -> int:
        return slot_cap(T, self.topk, self.reach[li])

    def x4c_ok(self, li: int) -> bool:
        """x4c canons of this layer's K and geometry are loaded, the launcher is in the extension, whole experts
        or a TP slice (not the ownership layout: its non-owned pairs carry weight 0 and are dropped anyway)."""
        st = self.stores[li]
        av = getattr(self.ext, "exl3_wave_x4c_available", None)
        return av is not None and bool(av(st.bits, st.H, st.I))

    def prefill_route(self, li: int, rows: int | None = None) -> str:
        """the eager route of a call of `rows` rows (None = the configured one, whatever the rows)"""
        if self.prefill == "x4c":
            if (rows is None or rows >= self.x4c_min_rows) and self.x4c_ok(li):
                return "x4c"
            return "generic"
        if self.prefill != "auto":
            return self.prefill
        st = self.stores[li]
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
        n = slot_cap(T, self.topk, self.reach[li])
        out = self.out[:T]
        # inputs that already have a type the launcher takes are passed by address (inside a captured graph the
        # caller's tensors live at stable addresses too); anything else goes through the tier's own buffers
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
        self.ext.exl3_decode_wave_wide_topk(
            xh, out, idb, wz, st.ptab, self.rm[:n], self.rw[:n], self.st[:9 * n], self.nl,
            self.a_had, self.c_up, self.d_in, self.c_down, st.bits, st.anchor, True, self.act_limit)
        return out

    @torch.inference_mode()
    def forward_topk(self, li: int, x: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor,
                     mask: torch.Tensor | None = None) -> torch.Tensor:
        """x (T, H) any float dtype; topk_ids (T, k) integer; topk_weights (T, k) float; mask (T, k) bool,
        True = not served here. -> y (T, H) float32: this rank's share of sum_j w[t, j] expert_j(x[t])."""
        T, k = topk_ids.shape
        assert k == self.topk and x.shape == (T, self.H), (tuple(x.shape), tuple(topk_ids.shape))
        if self._work_dirty:
            self._ensure_work()
        if T <= self.max_rows:
            if (mask is None and self.own[li] is None and topk_weights.is_contiguous()
                    and topk_weights.dtype in (torch.float32, torch.half)):
                wz = topk_weights                       # nothing to zero: the router's weights as they are
            else:
                wz = self._weights(li, topk_ids, topk_weights, mask, self.wz[:T])
            return self._wide(li, x, topk_ids, wz)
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

    # ---- x4c: column-split prefill canons, wide launch sets (eager; TP slice and whole experts) ----
    def _x4c_route(self, li, x, ids, w, y):
        fast_lib = _get_x4c_fast_lib()
        st = self.stores[li]
        E, k, p, dev = st.E, ids.shape[1], st.ptab, self.dev
        fw = w.reshape(-1)
        fe_all = ids.reshape(-1).to(torch.long)
        live = (fw != 0) & (fe_all >= 0) & (fe_all < E)
        fe = fe_all[live]
        if fe.numel() == 0:
            if fast_lib is not None:
                y.zero_()
            return
        tok = torch.arange(x.shape[0], device=dev).repeat_interleave(k)[live]
        order = torch.argsort(fe, stable=True)
        built = x4_slots(torch.bincount(fe, minlength=E)[:E], tok[order], fw[live][order], group=1)
        if built is None:
            if fast_lib is not None:
                y.zero_()
            return
        rm, rw, se, n = built
        c = min(self.x4c_chunk, n)
        if self._x4c is None or self._x4c[3].shape[0] < c:
            hv, cc = torch.half, self.x4c_chunk
            self._x4c = (torch.empty((2 * cc, 4, self.H // 16, 256), dtype=hv, device=dev),
                         torch.empty((2 * cc, 64, self.I), dtype=hv, device=dev),
                         torch.empty((cc, 4, self.I // 16, 256), dtype=hv, device=dev),
                         torch.empty((cc, 64, self.H), dtype=hv, device=dev))
        il = lambda a, b: torch.stack((p[a][se], p[b][se]), dim=1).reshape(2 * n).contiguous()  # noqa: E731
        xh = x.to(torch.half).contiguous()
        up_tr, up_suh, up_svh = il(0, 1), il(2, 3), il(4, 5)
        dn_tr, dn_suh, dn_svh = p[6][se].contiguous(), p[7][se].contiguous(), p[8][se].contiguous()
        if fast_lib is not None:
            a16x4, c_up, di16x4, c_down = self._x4c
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

    # ---- generic fused kernel (eager): the fallback for geometries without a prefill canon ----
    def _generic_bufs(self):
        if self._gen is None:
            conc = int(self.ext.exl3_moe_max_concurrency(self.dev.index or 0))
            hv = torch.half
            self._gen = (torch.empty((conc, GENERIC_MAX_ROWS, self.H), dtype=hv, device=self.dev),
                         torch.empty((conc, GENERIC_MAX_ROWS, self.H), dtype=hv, device=self.dev),
                         torch.empty((conc, GENERIC_MAX_ROWS, self.I), dtype=hv, device=self.dev),
                         torch.empty((conc, GENERIC_MAX_ROWS, self.I), dtype=hv, device=self.dev))
        return self._gen

    def _generic_route(self, li, x, ids, w, y):
        st = self.stores[li]
        E, k, K, p = st.E, ids.shape[1], st.bits, st.ptab
        xh = x.to(torch.half).contiguous()
        bufs = self._generic_bufs()
        # An explicit stack, NOT a nested function that calls itself: such a function sits in a reference cycle with
        # its own closure cell, and every tensor the closure holds (the fp32 output of this call, T x H x 4 B, and
        # the fp16 copy of the input) would stay allocated until Python's cyclic collector runs - 72 MiB per
        # 2048-row call (integration/tests/generic_cycle_cpu.py); vLLM's profile run counts such garbage as peak
        # activation and takes it from the KV cache. Same sub-calls, same order (lower half first), same arguments.
        stack = [(0, x.shape[0])]
        while stack:
            t0, t1 = stack.pop()
            n = t1 - t0
            fe = ids[t0:t1].reshape(-1).to(torch.long).clone()
            fw = w[t0:t1].reshape(-1)
            fe[(fw == 0) | (fe < 0) | (fe >= E)] = E               # dropped pairs ride the ignored last bin
            cnt = torch.bincount(fe, minlength=E + 1)
            if n > 1 and int(cnt[:E].max()) > GENERIC_MAX_ROWS:    # the kernel skips denser experts: split rows
                mid = (t0 + t1) // 2
                stack.append((mid, t1))                            # popped after the lower half and all its pieces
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

    # ---- x4 MUL1 driver of patch 0002 (eager, whole experts) ----
    def _x4_route(self, li, x, ids, w, y):
        st = self.stores[li]
        assert st.I == 2048 and self.tp == 1, "the x4 canons exist for whole experts only"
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
