"""Resident expert pools and promote-on-miss of the Kimi-K3.1-Pro hybrid, per TP rank: the GPU half over
slot_policy.py's host half (the DeepSeek-V4.1 hybrid's placement manager without virtual ranks).

NOT YET RUN ON A GPU: a port; the host half it drives is tested without one (test_slot_policy.py).

A layer's resident pool = b12x's prepared storages for R slots (w13, w13 scales, w2, w2 scales: one row per slot)
plus a device slot table int32 [E] (-1 = not resident) that the tier's publish kernel reads in-graph. A promotion
moves one expert's record from host memory into a slot on a copy stream, ordered against the captured steps without
a recapture:

    after step n is launched:   copy stream waits for step n -> slot[victims] = -1 (all layers)  -> event U_n
                                -> per layer: H2D of the records -> repack (the layout probe's permutations)
                                   -> slot[e] = s                                               -> event M_n
    before step n+1 launches:   main stream waits U_n            (step n+1 never reads a slot being rewritten)
    before step n+2 launches:   main stream waits M_n            (step n+2 sees the new experts)

The rules (admission window, cap, victim) are slot_policy.PromotionPolicy's.
"""
from __future__ import annotations

import ctypes
import os

import numpy as np
import torch

from slot_policy import PromotionPolicy, SlotMirror

NAMES = ("w13", "w13s", "w2", "w2s")


def load_layout(tables_dir: str, device: torch.device) -> dict:
    """The layout probe's permutations (b12x_layout_{w13,w13s,w2,w2s}.npy): source nibble / byte of every element of
    b12x's prepared storages."""
    return {name: torch.from_numpy(np.load(os.path.join(tables_dir, f"b12x_layout_{name}.npy"))).to(device) for name in NAMES}


class ResidentPool(SlotMirror):
    """One layer: the host mirror (SlotMirror) plus the device side - the slot table and, once the layer's prepared
    storages are known, their per-slot views."""

    def __init__(self, layer: int, n_experts: int, R: int, device: torch.device, record_bytes: int, record_ok=None,
                 key_uses: int | None = None):
        evictable = None if record_ok is None else np.array([bool(record_ok(e)) for e in range(n_experts)])
        super().__init__(n_experts, R, evictable=evictable, **({} if key_uses is None else dict(key_uses=key_uses)))
        self.layer, self.device, self.record_bytes = layer, device, int(record_bytes)
        self.slot_table = torch.full((n_experts,), -1, dtype=torch.int32, device=device)
        self.pool: dict = {}          # name -> [R, bytes per slot] view of the prepared storage (attach)
        self._staging = None          # allocated lazily only if fallback (non-fast) after_launch runs

    @property
    def staging(self) -> torch.Tensor:
        if self._staging is None:
            self._staging = torch.empty(self.record_bytes, dtype=torch.uint8, device=self.device)
        return self._staging

    def attach(self, w13: torch.Tensor, w13s: torch.Tensor, w2: torch.Tensor, w2s: torch.Tensor) -> None:
        self.pool = dict(w13=w13.view(self.R, -1), w13s=w13s.view(self.R, -1), w2=w2.view(self.R, -1), w2s=w2s.view(self.R, -1))

    def place(self, residents) -> None:
        """The static placement: residents[i] in slot i, mirror and device table (at load time, default stream)."""
        self.fill(residents)
        if len(residents):
            idx = torch.tensor([int(e) for e in residents], dtype=torch.long, device=self.device)
            self.slot_table[idx] = torch.arange(len(residents), dtype=torch.int32, device=self.device)


class PlacementManager:
    def __init__(self, ext, layout: dict, pools: list, copy_stream: torch.cuda.Stream, record_ptr,
                 max_promotions_per_layer: int = 4, window: int = 0, record_release=None,
                 gpu_copy_ok: bool = False):
        """record_ptr(layer, expert) -> the record's host address (pinned memory: the H2D is a DMA), 0 = not available
        now; with `record_release` the pointer is a pin that is released once the promotion's copy has completed on
        the GPU (the store tail: a cold record is read from NVMe first)."""
        self.ext, self.layout, self.pools = ext, layout, pools
        self.record_ptr, self.record_release = record_ptr, record_release
        self.copy = copy_stream
        self.acquired_last: list = []        # (layer, expert) pinned by the last after_launch
        self.acquired_prev: list = []        # by the one before (released when its M is done)
        self.unmap_events: list = []         # U of the last after_launch
        self.map_events_last: list = []      # M of the last after_launch
        self.map_events_prev: list = []      # M of the one before
        self.last_promoted: dict = {}        # layer -> experts promoted by the last after_launch
        self.policy = PromotionPolicy(pools, window=window, max_per_layer=max_promotions_per_layer, acquire=self._acquire)
        self.window = window
        self.sync_maps = os.environ.get("VLLM_MOET_K31_CPU_TIER_PROMOTE_SYNC", "0") == "1"
        self.policy_mode = os.environ.get("VLLM_MOET_K31_CPU_TIER_POLICY", "ewma").strip().lower()
        self.ewma_decay = float(os.environ.get("VLLM_MOET_K31_CPU_TIER_EWMA_DECAY", "0.97"))
        self.ewma_hyst = float(os.environ.get("VLLM_MOET_K31_CPU_TIER_EWMA_HYST", "1.8"))
        self.cooldown = int(os.environ.get("VLLM_MOET_K31_CPU_TIER_PROMOTE_COOLDOWN", "2"))
        self.use_gpu_copy = bool(gpu_copy_ok and os.environ.get("VLLM_MOET_K31_CPU_TIER_GPU_COPY", "1") == "1")
        self.gpu_copy_ctas = int(os.environ.get("VLLM_MOET_K31_CPU_TIER_GPU_COPY_CTAS", "24"))
        self.fast_enabled = (os.environ.get("VLLM_MOET_K31_CPU_TIER_FAST_HOOK", "1") == "1"
                             and record_release is None and layout is not None
                             and hasattr(ext, "fast_promoter_create"))
        self._fast_pol = None
        self._fast_gpu = 0
        self._fast_lib = None
        self._fast_stage = None
        self._fast_cap = 4096
        self._fast_stats = dict(promotions=0, skipped_no_victim=0, skipped_already=0, skipped_window=0,
                                skipped_no_record=0, prefill_warmed=0)
        self._fast_bufs = None
        self._warm_bufs = None

    def _ensure_fast(self, tier) -> bool:
        if not self.fast_enabled:
            return False
        if self._fast_pol is not None:
            return True
        if not self.pools or not all(p.pool for p in self.pools):
            return False
        lib = tier.lib
        if not hasattr(lib, "cpu_tier_policy_create"):
            self.fast_enabled = False
            return False
        L = len(self.pools)
        E = self.pools[0].E
        R_arr = np.array([p.R for p in self.pools], dtype=np.int32)
        ev_arr = np.ascontiguousarray(np.stack([p.evictable.astype(np.uint8) for p in self.pools], axis=0))
        pol = lib.cpu_tier_policy_create(
            L, E, R_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(self.window), int(self.policy.max_per_layer), ev_arr.ctypes.data,
        )
        if hasattr(lib, "cpu_tier_policy_set_mode"):
            mode_id = 1 if self.policy_mode == "ewma" else 0
            lib.cpu_tier_policy_set_mode(
                pol, mode_id, ctypes.c_float(self.ewma_decay), ctypes.c_float(self.ewma_hyst), int(self.cooldown)
            )
        for li, p in enumerate(self.pools):
            # Sync current mirror residents in slot order (0..R-1)
            res = p.expert_of_slot.astype(np.int32, copy=True)
            n_res = int(np.sum(res >= 0))
            if n_res == int(np.count_nonzero(res[:n_res] >= 0)):
                lib.cpu_tier_policy_fill(pol, li, n_res, res.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)))
            else:
                lib.cpu_tier_policy_fill(pol, li, p.R, res.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)))
        # Shared 32-record staging buffer (70 MiB vs 92 x 2.19 MiB = 201 MiB per-layer staging: saves ~131 MiB VRAM)
        stage_slots = 32
        self._fast_stage = torch.empty((stage_slots, self.pools[0].record_bytes), dtype=torch.uint8,
                                       device=self.pools[0].device)
        gpu_h = int(self.ext.fast_promoter_create(
            self.layout["w13"], self.layout["w13s"], self.layout["w2"], self.layout["w2s"],
            self._fast_stage,
            [p.pool["w13"] for p in self.pools],
            [p.pool["w13s"] for p in self.pools],
            [p.pool["w2"] for p in self.pools],
            [p.pool["w2s"] for p in self.pools],
            [p.slot_table for p in self.pools],
            bool(self.sync_maps),
            bool(self.use_gpu_copy),
            int(self.gpu_copy_ctas),
        ))
        cap = max(self._fast_cap, L * max(1, self.policy.max_per_layer) * 8)
        self._fast_cap = cap
        self._fast_bufs = (
            np.empty(cap, dtype=np.int32),
            np.empty(cap, dtype=np.int32),
            np.empty(cap, dtype=np.int32),
            np.empty(cap, dtype=np.int32),
            np.empty(cap, dtype=np.int64),
            np.empty(8, dtype=np.int64),
        )
        self._warm_bufs = (
            np.empty(E, dtype=np.int32),
            np.empty(E, dtype=np.int32),
            np.empty(E, dtype=np.int32),
        )
        self._fast_pol = pol
        self._fast_gpu = gpu_h
        self._fast_lib = lib
        return True

    def close(self) -> None:
        if self._fast_pol is not None and self._fast_lib is not None:
            self._fast_lib.cpu_tier_policy_destroy(self._fast_pol)
            self._fast_pol = None
        if self._fast_gpu:
            self.ext.fast_promoter_destroy(self._fast_gpu)
            self._fast_gpu = 0

    @property
    def stats(self) -> dict:
        return self._fast_stats if self._fast_pol is not None else self.policy.stats

    def _acquire(self, layer: int, e: int) -> list:
        p = int(self.record_ptr(layer, e))
        if not p:
            return []
        if self.record_release is not None:
            self.acquired_last.append((layer, e))
        return [p]

    def before_launch(self, main_stream: torch.cuda.Stream | None = None) -> None:
        """Order the next step after the last promotions' unmaps and the previous ones' maps."""
        if self._fast_gpu:
            self.ext.fast_promoter_before_launch(self._fast_gpu)
            return
        ms = main_stream or torch.cuda.current_stream()
        for ev in self.map_events_prev + self.unmap_events:
            ms.wait_event(ev)
        if self.record_release is not None and self.acquired_prev:
            # the records pinned two calls ago were copied by that call's M event: certain before the pins drop
            for ev in self.map_events_prev:
                ev.synchronize()
            for layer, e in self.acquired_prev:
                self.record_release(layer, e)
            self.acquired_prev = []
        self.map_events_prev = self.map_events_last
        self.map_events_last = []
        if self.record_release is not None:
            self.acquired_prev = self.acquired_last
            self.acquired_last = []
        self.unmap_events = []

    def fast_step(self, tier) -> tuple[int, int, int] | None:
        """C++ note_uses + plan + batched GPU promotion in 2 C++ calls. Returns (pairs_all, pairs_cpu, n_promos), or None to fall back."""
        if not self._ensure_fast(tier):
            return None
        b_lay, b_vic, b_exp, b_slt, b_ptr, b_st = self._fast_bufs
        n = int(self._fast_lib.cpu_tier_policy_step(
            tier.handle, self._fast_pol,
            ctypes.byref(tier._use_cursor), ctypes.byref(tier._miss_cursor),
            b_lay.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            b_vic.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            b_exp.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            b_slt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            b_ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            self._fast_cap,
            b_st.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ))
        if n > 0:
            self.ext.fast_promoter_after_launch(
                self._fast_gpu, int(self.copy.cuda_stream), n,
                b_lay.ctypes.data, b_vic.ctypes.data, b_exp.ctypes.data, b_slt.ctypes.data, b_ptr.ctypes.data,
            )
        self._fast_stats["promotions"] = int(b_st[2])
        self._fast_stats["skipped_no_victim"] = int(b_st[3])
        self._fast_stats["skipped_already"] = int(b_st[4])
        self._fast_stats["skipped_window"] = int(b_st[5])
        self._fast_stats["skipped_no_record"] = int(b_st[6])
        self._fast_stats["prefill_warmed"] = int(b_st[7])
        return int(b_st[0]), int(b_st[1]), n

    def prefill_warm_plan(self, tier, layer: int, counts: np.ndarray, max_warm: int):
        """Deterministically plan up to `max_warm` D2D prefill warm swaps for `layer`.
        Returns (victims, experts, slots) lists (or None if fast policy unavailable)."""
        if max_warm <= 0 or not self._ensure_fast(tier):
            return None
        if not hasattr(self._fast_lib, "cpu_tier_policy_prefill_warm"):
            return None
        cnt = np.ascontiguousarray(counts, dtype=np.int32)
        b_vic, b_exp, b_slt = self._warm_bufs
        n = int(self._fast_lib.cpu_tier_policy_prefill_warm(
            self._fast_pol, int(layer),
            cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(max_warm),
            b_vic.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            b_exp.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            b_slt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(b_exp),
        ))
        if n <= 0:
            return [], [], []
        self._fast_stats["prefill_warmed"] += n
        return b_vic[:n].tolist(), b_exp[:n].tolist(), b_slt[:n].tolist()

    def policy_snapshot(self, layer: int) -> np.ndarray | None:
        if self._fast_pol is None or self._fast_lib is None or not hasattr(self._fast_lib, "cpu_tier_policy_snapshot"):
            return None
        out = np.empty(self.pools[layer].E, dtype=np.int32)
        self._fast_lib.cpu_tier_policy_snapshot(
            self._fast_pol, int(layer), out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        )
        return out

    def note_uses(self, uses) -> None:
        self.policy.note_uses(uses)

    def after_launch(self, misses: np.ndarray, main_stream: torch.cuda.Stream | None = None) -> int:
        """misses: [n, 4] (step, layer, expert, pairs) of the step just launched; plans the promotions and schedules
        them on the copy stream behind that step. Returns the number scheduled."""
        self.last_promoted = {}
        plans = self.policy.plan(misses)
        if not plans:
            return 0
        ms = main_stream or torch.cuda.current_stream()
        done = torch.cuda.Event()
        done.record(ms)
        self.copy.wait_event(done)
        lay = tuple(self.layout[name] for name in NAMES)
        n_sched = 0
        with torch.cuda.stream(self.copy):
            # phase 1: every victim of every layer unmapped, then U
            for layer, promos in plans.items():
                victims = [p.victim for p in promos if p.victim >= 0]
                if victims:
                    self.ext.table_write(self.pools[layer].slot_table, victims, [-1] * len(victims))
            u = torch.cuda.Event()
            u.record(self.copy)
            self.unmap_events.append(u)
            # phase 2: the records into their slots, each table entry after its repack, then M
            for layer, promos in plans.items():
                P = self.pools[layer]
                self.ext.promote_batch(P.staging, *lay, *(P.pool[name] for name in NAMES), P.slot_table,
                                       [p.ptrs[0] for p in promos], [p.expert for p in promos], [p.slot for p in promos])
                self.last_promoted[layer] = set(p.expert for p in promos)
                n_sched += len(promos)
            m = torch.cuda.Event()
            m.record(self.copy)
            self.map_events_last.append(m)
            if self.sync_maps:   # diagnostics: the next step waits for the maps too
                self.unmap_events.append(m)
        return n_sched
