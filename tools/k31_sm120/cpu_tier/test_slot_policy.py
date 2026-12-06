"""slot_policy.py against the routing simulator's core, on the same traces. No GPU, no model.

    python test_slot_policy.py [--positions 3000] [--layers 3] [--seed 0]

The slot budget of the hybrid is chosen with the routing simulator (../routing/promo_sim.py, whose core is the
DeepSeek-V4.1 tools' promo_sim_core.c); the serving path runs slot_policy.py. This test plays made-up routing traces
(they exercise the rules, they say nothing about the model) through both:

  1. step by step, pairs / hit pairs / distinct missing experts / promotions of slot_policy.replay(lag=0) must equal
     the core's, for every admission policy the serving path has (every miss; the second miss within a window),
     several caps, static / spare splits, one and two positions per step;
  2. with lag = 1 (a promoted expert visible to the GPU one step later - the latest the serving path's stream order
     allows) the bookkeeping must stay consistent: the device view equals the mirror once the pending promotions
     have landed, no slot holds two experts, a static resident never leaves; the hit rates of both lags are printed;
  3. the rules on hand-made cases: the window, the cap, the protection of a slot routed in the miss's step, an
     expert without a record never evicted, a promotion skipped when its record cannot be acquired.
"""
from __future__ import annotations

import argparse
import ctypes
import os
import subprocess
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from slot_policy import PromotionPolicy, SlotMirror, replay  # noqa: E402

E, K = 896, 16
CORE_SRC = os.path.join(_HERE, "..", "..", "dsv41_5090", "routing", "promo_sim_core.c")
SIM_KEY_USES = 64   # the core's key: last routed step * 64 + min(uses, 63)


def load_core(build_dir: str):
    so = os.path.join(build_dir, "libpromo_sim_core.so")
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(CORE_SRC):
        os.makedirs(build_dir, exist_ok=True)
        subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-o", so, CORE_SRC])
    lib = ctypes.CDLL(so)
    lib.promo_sim.restype = ctypes.c_int
    lib.promo_sim.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                              ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    return lib


def made_up_trace(T: int, L: int, seed: int) -> np.ndarray:
    """[T, L, K] int16: a Zipf popularity per layer, a topic that boosts a random tenth of the experts and changes
    every few hundred positions, Gumbel noise per position - enough locality for promotions to matter."""
    rng = np.random.default_rng(seed)
    base = -0.7 * np.log(np.arange(1, E + 1))
    ids = np.empty((T, L, K), dtype=np.int16)
    for layer in range(L):
        score = base[rng.permutation(E)]
        t = 0
        while t < T:
            n = int(rng.integers(150, 500))
            topic = 2.5 * (rng.random(E) < 0.10)
            s = score[None, :] + topic[None, :] + 0.8 * rng.gumbel(size=(min(n, T - t), E))
            ids[t:t + n, layer] = np.argpartition(-s, K, axis=1)[:, :K]
            t += n
    return ids


def core_run(lib, ids: np.ndarray, init: np.ndarray, spare: int, cap: int, policy: int, window: int, group: int) -> np.ndarray:
    T, L, _ = ids.shape
    S = (T + group - 1) // group
    out = np.zeros((L, S, 4), dtype=np.int32)
    for layer in range(L):
        one = np.ascontiguousarray(ids[:, layer:layer + 1, :])
        ini = np.ascontiguousarray(init[layer:layer + 1])
        rc = lib.promo_sim(one.ctypes.data, T, 1, K, E, group, ini.ctypes.data, spare, cap, policy, window, out[layer].ctypes.data)
        assert rc == S, rc
    return out


def make_policy(static: list, spare: int, cap: int, window: int, key_uses: int) -> PromotionPolicy:
    """Static residents in the first slots (no record in the store: never evicted), `spare` empty slots behind them."""
    mirrors = []
    for residents in static:
        evictable = np.ones(E, dtype=bool)
        evictable[residents] = False
        m = SlotMirror(E, len(residents) + spare, evictable=evictable, key_uses=key_uses)
        m.fill(residents)
        mirrors.append(m)
    return PromotionPolicy(mirrors, window=window, max_per_layer=cap)


def check_rules() -> bool:
    ok = True
    # the window: the first miss is not admitted, a second one within 3 steps is, one after 4 steps is not
    P = PromotionPolicy([SlotMirror(8, 2)], window=3, max_per_layer=4)
    r = [len(P.plan(np.array([[step, 0, e, 1]]))) for step, e in ((1, 5), (4, 5), (5, 6), (10, 6), (12, 6))]
    ok &= r == [0, 1, 0, 0, 1]
    # the cap, and miss order: three admitted candidates, two promotions, the first two in miss order
    P = PromotionPolicy([SlotMirror(8, 4)], window=0, max_per_layer=2)
    plan = P.plan(np.array([[1, 0, 7, 1], [1, 0, 3, 2], [1, 0, 5, 1]]))
    ok &= [p.expert for p in plan[0]] == [7, 3] and [p.slot for p in plan[0]] == [0, 1]
    # a slot routed in the miss's step is not a victim; the older one is; ties go to the less used
    M = SlotMirror(8, 3)
    M.fill([0, 1, 2], step=1)
    P = PromotionPolicy([M], window=0, max_per_layer=4)
    P.note_uses([(2, 0, np.array([0, 0, 1])), (3, 0, np.array([2]))])   # slot 0: step 2 twice, slot 1: step 2 once, slot 2: step 3
    plan = P.plan(np.array([[3, 0, 6, 1]]))
    ok &= len(plan[0]) == 1 and plan[0][0].victim == 1 and M.mapped(6) == 1 and M.mapped(1) == -1
    plan = P.plan(np.array([[3, 0, 7, 1]]))          # left: slot 0 (step 2), slot 1 (just filled at 3), slot 2 (step 3)
    ok &= plan[0][0].victim == 0
    ok &= P.plan(np.array([[3, 0, 5, 1]])) == {} and P.stats["skipped_no_victim"] == 1   # every slot is as recent as the miss
    # an expert without a record is never evicted; an expert already mapped is skipped
    M = SlotMirror(8, 2, evictable=np.array([0, 1, 1, 1, 1, 1, 1, 1], dtype=bool))
    M.fill([0, 1])
    P = PromotionPolicy([M], window=0, max_per_layer=4)
    plan = P.plan(np.array([[5, 0, 4, 1]]))
    ok &= [(p.expert, p.victim) for p in plan[0]] == [(4, 1)] and M.mapped(0) == 0
    ok &= P.plan(np.array([[5, 0, 6, 1]])) == {} and P.stats["skipped_no_victim"] == 1 and M.mapped(0) == 0
    ok &= P.plan(np.array([[6, 0, 4, 1]])) == {} and P.stats["skipped_already"] == 1
    # a record that cannot be acquired: no promotion, the mirror untouched
    M = SlotMirror(8, 1)
    P = PromotionPolicy([M], window=0, max_per_layer=4, acquire=lambda layer, e: [] if e == 3 else [1000 + e])
    ok &= P.plan(np.array([[1, 0, 3, 1]])) == {} and M.mapped(3) == -1 and P.stats["skipped_no_record"] == 1
    plan = P.plan(np.array([[2, 0, 4, 1]]))
    ok &= plan[0][0].ptrs == [1004] and M.mapped(4) == 0
    return bool(ok)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--positions", type=int, default=3000)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--build-dir", default=os.path.join(_HERE, "..", "routing"))
    args = ap.parse_args()
    lib = load_core(args.build_dir)
    T, L = args.positions, args.layers
    ids = made_up_trace(T, L, args.seed)
    freq = np.stack([np.bincount(ids[: T // 3, layer].ravel(), minlength=E) for layer in range(L)])
    order = np.argsort(-freq, axis=1, kind="stable")
    print(f"made-up routing: {T} positions x {L} layers, top-{K} of {E} (a test of the rules, not of the model)")

    # 1. step-by-step identity with the simulator's core
    ok1, n_cfg = True, 0
    for n_static, spare in ((0, 64), (40, 60), (100, 230), (300, 0)):
        static = [order[layer, :n_static].tolist() for layer in range(L)]
        init = np.zeros((L, E), dtype=np.uint8)
        for layer in range(L):
            init[layer, static[layer]] = 1
        for policy, window in ((0, 0), (1, 12), (1, 3)):
            for cap in (1, 4, 64):
                for group in (1, 2):
                    ref = core_run(lib, ids, init, spare, cap, policy, window, group)
                    got = replay(ids, make_policy(static, spare, cap, window if policy else 0, SIM_KEY_USES), group=group, lag=0)
                    same = bool(np.array_equal(ref, got))
                    n_cfg += 1
                    if not same:
                        ok1 = False
                        bad = np.argwhere(ref != got)
                        print(f"  static {n_static} spare {spare} policy {policy}:{window} cap {cap} group {group}: differs first at "
                              f"layer {bad[0][0]} step {bad[0][1]} column {bad[0][2]} (core {ref[tuple(bad[0])]}, policy {got[tuple(bad[0])]})")
    print(f"1. {n_cfg} configurations (static / spare, admission, cap, positions per step): per-step pairs, hits, missing experts "
          f"and promotions equal to the simulator's core: {ok1}")

    # 2. the two lags: consistency of the bookkeeping, and what the lag costs on this trace
    ok2 = True
    for n_static, spare, window in ((100, 230, 12), (0, 300, 0)):
        static = [order[layer, :n_static].tolist() for layer in range(L)]
        res = {}
        for lag in (0, 1):
            P = make_policy(static, spare, 4, window, 1 << 20)
            out = replay(ids, P, lag=lag).astype(np.int64)
            res[lag] = out
            for layer, m in enumerate(P.mirrors):
                held = m.expert_of_slot[m.expert_of_slot >= 0]
                ok2 &= len(set(held.tolist())) == len(held)                          # no expert twice
                ok2 &= all(m.slot_of_expert[e] == s for s, e in enumerate(m.expert_of_slot) if e >= 0)
                ok2 &= all(m.mapped(e) == i for i, e in enumerate(static[layer]))    # static residents stay
                ok2 &= int(out[layer, :, 3].sum()) <= P.stats["promotions"]
            ok2 &= int(out[:, :, 3].sum()) == P.stats["promotions"]
        hr = {lag: res[lag][:, :, 1].sum() / res[lag][:, :, 0].sum() for lag in res}
        ok2 &= bool(np.array_equal(res[0][:, :, 0], res[1][:, :, 0]))
        print(f"2. static {n_static} + spare {spare}, window {window}: pair hit rate {hr[0]:.4f} when the next step sees a promotion, "
              f"{hr[1]:.4f} when the step after it does ({100 * (hr[0] - hr[1]):+.2f} points); promotions per step "
              f"{res[0][:, :, 3].sum() / res[0].shape[1]:.1f} / {res[1][:, :, 3].sum() / res[1].shape[1]:.1f}; bookkeeping consistent: {ok2}")

    ok3 = check_rules()
    print(f"3. the rules on hand-made cases (window, cap and order, protection, no record, acquire): {ok3}")
    passed = ok1 and ok2 and ok3
    print("PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
