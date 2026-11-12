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
        self.layer, self.device = layer, device
        self.slot_table = torch.full((n_experts,), -1, dtype=torch.int32, device=device)
        self.pool: dict = {}          # name -> [R, bytes per slot] view of the prepared storage (attach)
        self.staging = torch.empty(record_bytes, dtype=torch.uint8, device=device)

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
                 max_promotions_per_layer: int = 4, window: int = 0, record_release=None):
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

    @property
    def stats(self) -> dict:
        return self.policy.stats

    def _acquire(self, layer: int, e: int) -> list:
        p = int(self.record_ptr(layer, e))
        if not p:
            return []
        if self.record_release is not None:
            self.acquired_last.append((layer, e))
        return [p]

    def before_launch(self, main_stream: torch.cuda.Stream | None = None) -> None:
        """Order the next step after the last promotions' unmaps and the previous ones' maps."""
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
