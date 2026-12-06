"""Resident slots and promote-on-miss of one TP rank, host side only (numpy, no torch): the bookkeeping and the
admission / victim rules of the DeepSeek-V4.1 hybrid's placement manager (tools/dsv41_5090/cpu_tier/
placement_manager.py), without its GPU half. A layer's GPU pool has R slots; the router's experts that sit in a slot
are computed on the GPU, the others on the CPU tier, and a missed expert may be promoted into a slot after the step.

    mirrors = [SlotMirror(n_experts=896, n_slots=R, evictable=has_record[layer]) for layer in ...]
    policy = PromotionPolicy(mirrors, window=12, max_per_layer=4)
    # after every decode step, from the tier's logs:
    policy.note_uses(tier.uses())                    # (step, layer, ids): hits and misses alike
    plans = policy.plan(tier.misses())               # {layer: [Promotion(expert, slot, victim, miss_step, ptrs), ...]}

The rules:
  - admission (window > 0): a missed expert is promoted only if its previous miss in this layer was at most `window`
    steps ago - the second miss within the window; window = 0 promotes on every miss;
  - at most `max_per_layer` promotions per layer per call, in miss order;
  - the victim is an empty slot, else the least recently routed slot (ties: the least routed since it was filled)
    whose expert has a record in the CPU tier's store (one without could never be computed after its eviction), is
    not one of this call's misses and was not routed in the miss's own step (a miss never evicts something as
    recent as itself);
  - `plan` updates the mirrors at once; what the GPU's slot table shows to the following steps is the caller's
    business (the serving path writes it on a copy stream: the victims before the next step, the new experts no
    later than the step after it). `replay` plays a routing trace through both views.
"""
from __future__ import annotations

from typing import Callable, NamedTuple

import numpy as np

KEY_USES = 1 << 20   # the LRU key = last_used * KEY_USES + min(use_count, KEY_USES - 1)
NEVER = -10 ** 9


class Promotion(NamedTuple):
    expert: int
    slot: int
    victim: int      # the expert the slot held (-1 = it was empty)
    miss_step: int
    ptrs: list       # what `acquire` returned for the expert (the record's host pointers on the serving path)


class SlotMirror:
    """One layer's slots as the host sees them: which expert each slot holds, the step of its last routing and the
    routings since it was filled."""

    def __init__(self, n_experts: int, n_slots: int, evictable=None, key_uses: int = KEY_USES):
        self.E, self.R, self.key_uses = int(n_experts), int(n_slots), int(key_uses)
        self.expert_of_slot = np.full(self.R, -1, dtype=np.int32)
        self.slot_of_expert = np.full(self.E, -1, dtype=np.int32)
        self.last_used = np.full(self.R, -1, dtype=np.int64)
        self.use_count = np.zeros(self.R, dtype=np.int64)
        # evictable[e]: the CPU tier can compute e (it holds e's record). None = every expert.
        self.evictable = (np.ones(self.E, dtype=bool) if evictable is None
                          else np.ascontiguousarray(evictable, dtype=bool).copy())
        assert self.evictable.shape == (self.E,)

    def mapped(self, e: int) -> int:
        return int(self.slot_of_expert[int(e)])

    def resident_experts(self) -> set:
        return set(int(e) for e in self.expert_of_slot[self.expert_of_slot >= 0])

    def set_slot(self, s: int, e: int, step: int) -> None:
        """Slot s holds e from now on (e < 0 = empty)."""
        old = int(self.expert_of_slot[s])
        if old >= 0:
            self.slot_of_expert[old] = -1
        self.expert_of_slot[s] = e
        if e >= 0:
            self.slot_of_expert[e] = s
            self.last_used[s] = step
            self.use_count[s] = 1 if step > 0 else 0

    def fill(self, residents, step: int = 0) -> None:
        """The static placement: residents[i] into slot i."""
        assert len(residents) <= self.R
        for s, e in enumerate(residents):
            self.set_slot(s, int(e), step)

    def note_use(self, experts, step: int) -> None:
        ids = np.asarray(experts, dtype=np.int64)
        ids = ids[(ids >= 0) & (ids < self.E)]
        s = self.slot_of_expert[ids]
        s = s[s >= 0]
        if len(s):
            self.last_used[s] = np.maximum(self.last_used[s], step)
            np.add.at(self.use_count, s, 1)

    def _key(self, last_used, use_count):
        return last_used * self.key_uses + np.minimum(use_count, self.key_uses - 1)

    def pick_victim(self, protect: set, candidate_key: tuple) -> int:
        """An empty slot, else the evictable, unprotected slot with the smallest key if that key is older than the
        candidate's (step of its miss, 1); -1 if there is none."""
        empty = np.nonzero(self.expert_of_slot < 0)[0]
        if len(empty):
            return int(empty[0])
        e = self.expert_of_slot
        ok = self.evictable[e]
        if protect:
            ok &= ~np.isin(e, np.fromiter(protect, dtype=np.int64, count=len(protect)))
        if not ok.any():
            return -1
        key = np.where(ok, self._key(self.last_used, self.use_count), np.iinfo(np.int64).max)
        s = int(np.argmin(key))
        cand = int(self._key(int(candidate_key[0]), int(candidate_key[1])))
        return s if key[s] < cand else -1


class PromotionPolicy:
    """The host side of promote-on-miss over a rank's layers. `acquire(layer, expert)` returns what the caller needs
    to move the expert (the serving path: its record's pinned host pointers) or an empty list when it cannot be
    moved now - the promotion is then skipped."""

    def __init__(self, mirrors: list, window: int = 0, max_per_layer: int = 4,
                 acquire: Callable[[int, int], list] | None = None):
        self.mirrors = mirrors
        self.window, self.max_per_layer = int(window), int(max_per_layer)
        self.acquire = acquire or (lambda layer, e: [0])
        self.last_miss = [np.full(m.E, NEVER, dtype=np.int64) for m in mirrors] if self.window > 0 else None
        self.stats = dict(promotions=0, skipped_no_victim=0, skipped_already=0, skipped_window=0, skipped_no_record=0)

    def note_uses(self, uses) -> None:
        """uses: (step, layer, ids) per layer request of the steps since the last call."""
        for step, layer, ids in uses:
            self.mirrors[int(layer)].note_use(ids, int(step))

    def plan(self, misses) -> dict:
        """misses: [n, 4] (step, layer, expert, pairs), one row per distinct expert the CPU served, in the order it
        served them. Returns the promotions per layer and applies them to the mirrors."""
        plans: dict = {}
        misses = np.asarray(misses).reshape(-1, 4)
        if len(misses) == 0 or self.max_per_layer <= 0:
            return plans
        layers = misses[:, 1]
        for layer in np.unique(layers):
            layer = int(layer)
            rows = misses[layers == layer]
            M = self.mirrors[layer]
            # distinct experts in miss order, each with its latest miss step
            experts, first = np.unique(rows[:, 2], return_index=True)
            experts = experts[np.argsort(first)]
            miss_step = {int(e): int(rows[rows[:, 2] == e, 0].max()) for e in experts}
            protect = set(int(e) for e in experts)
            if self.window > 0:
                lm = self.last_miss[layer]
                ex = experts.astype(np.int64)
                steps = np.array([miss_step[int(e)] for e in experts], dtype=np.int64)
                admitted = (steps - lm[ex]) <= self.window
                lm[ex] = steps
                self.stats["skipped_window"] += int((~admitted).sum())
                experts = experts[admitted]
            out = []
            for e in experts:
                e = int(e)
                if len(out) >= self.max_per_layer:
                    break
                if M.mapped(e) >= 0:
                    self.stats["skipped_already"] += 1
                    continue
                s = M.pick_victim(protect, (miss_step[e], 1))
                if s < 0:
                    self.stats["skipped_no_victim"] += 1
                    continue
                ptrs = self.acquire(layer, e)
                if not ptrs:
                    self.stats["skipped_no_record"] += 1
                    continue
                victim = int(M.expert_of_slot[s])
                M.set_slot(s, e, miss_step[e])
                out.append(Promotion(e, s, victim, miss_step[e], list(ptrs)))
                self.stats["promotions"] += 1
            if out:
                plans[layer] = out
        return plans


def step_requests(ids_step: np.ndarray, device_slot: np.ndarray):
    """One layer of one decode step against the slot table the GPU reads: ids_step = the step's routed experts in
    pair order (any shape, -1 = padding), device_slot = [E] slot per expert (-1 = not mapped). Returns (pairs, hit
    pairs, the distinct missing experts in pair order, their pair counts) - the missing experts are what the CPU
    tier serves and logs."""
    ids = np.asarray(ids_step).reshape(-1)
    ids = ids[(ids >= 0) & (ids < len(device_slot))]
    missing = ids[device_slot[ids] < 0]
    if len(missing) == 0:
        return len(ids), len(ids), missing[:0], missing[:0]
    experts, first, counts = np.unique(missing, return_index=True, return_counts=True)
    order = np.argsort(first)
    return len(ids), len(ids) - len(missing), experts[order], counts[order]


def replay(ids: np.ndarray, policy: PromotionPolicy, group: int = 1, lag: int = 0, on_step=None) -> np.ndarray:
    """Play a routing trace through the policy the way the serving path does: ids = [T, L, K] expert ids of T
    decode positions (-1 = padding); a step routes `group` consecutive positions. Per step and layer the pairs are
    split against the device's slot table, the tier's use and miss logs are formed, and after the step the policy
    plans the promotions. `lag` = how many steps a promoted expert stays invisible to the device after its plan: 0 =
    the next step sees it (the routing simulator's assumption), 1 = the step after the next (the latest the serving
    path's stream order allows; the victim is unmapped before the next step either way). `on_step(step, misses)` is
    called with every step's miss rows (step, layer, expert, pairs) before the plan - a hook for a caller that
    serves them. Returns int32 [L, S, 4]: pairs, hit pairs, distinct missing experts, promotions."""
    T, L, _ = ids.shape
    assert L == len(policy.mirrors) and lag in (0, 1)
    S = (T + group - 1) // group
    out = np.zeros((L, S, 4), dtype=np.int32)
    device = [m.slot_of_expert.copy() for m in policy.mirrors]
    pending: list = []   # (layer, expert, slot) planned by the previous step, not yet visible (lag = 1)
    for s in range(S):
        step = s + 1     # the tier numbers its steps from 1
        chunk = ids[s * group:(s + 1) * group]
        uses, rows = [], []
        for layer in range(L):
            step_ids = chunk[:, layer, :].reshape(-1)
            pairs, hits, experts, counts = step_requests(step_ids, device[layer])
            out[layer, s, 0], out[layer, s, 1], out[layer, s, 2] = pairs, hits, len(experts)
            uses.append((step, layer, step_ids))
            rows.extend((step, layer, int(e), int(c)) for e, c in zip(experts, counts))
        misses = np.array(rows, dtype=np.int32).reshape(-1, 4)
        if on_step is not None:
            on_step(step, misses)
        for layer, e, slot in pending:   # the previous plan's experts become visible now (after this step's reads,
            device[layer][e] = slot      # before this step's unmaps: the copy stream's order)
        pending = []
        policy.note_uses(uses)
        plans = policy.plan(misses)
        for layer, promos in plans.items():
            out[layer, s, 3] = len(promos)
            for p in promos:
                if p.victim >= 0:
                    device[layer][p.victim] = -1
                if lag == 0:
                    device[layer][p.expert] = p.slot
                else:
                    pending.append((layer, p.expert, p.slot))
    return out
