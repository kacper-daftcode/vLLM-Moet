"""The CPU expert tier of the Kimi-K3.1-Pro hybrid end to end on one GPU, without vLLM: publish -> (a stand-in for
the GPU's resident experts) -> wait + inject, eagerly and from one CUDA graph per step, against the CPU kernel's
scalar reference; timings; fail-closed.

NOT YET RUN ON A GPU: the port of the DeepSeek-V4.1 hybrid's test for cpu_tier_gpu.CpuTier; first run = first
debugging.

In the serving image (nvcc for the extension, g++ for the host library), one sm_120 GPU:
    python3 test_cpu_tier.py [--layers 4] [--steps 200] [--experts 64] [--resident 24] [--tokens 1] [--tp 8]
        [--cpus 2-15] [--dispatcher-cpu 1] [--main-cpu 0] [--build-dir /tmp/k31-cpu-tier] [--arch znver4]
        [--device 0 | cpu]

`--device cpu`: no GPU - the same test on CPU tensors with the extension's kernels built for the host
(cuda_host_emu.py). The kernels' logic, the mailbox layout and the protocol with the dispatcher are exercised; a
"captured step" is then the plain call (nothing to capture) and no time printed is a GPU's.

What it checks:
  1. eager steps: every missing pair's route_output row == the scalar reference (bit for bit); the rows of resident
     pairs keep the stand-in's bits; the remapped ids are the slots (-1 for missing)
  2. a captured step (step counter + L x (publish, stand-in, wait + inject)) replayed with fresh routings and
     tokens: the same identity on sampled steps; per-step GPU time with and without the tier's operations; the
     host's KPIs
  3. fail-closed: the dispatcher stopped -> one replay arms the error word within the timeout and completes; the
     next replay completes at once; restart -> correct again
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "..", "cpu_moe"))
STAND_IN = 0x3C00   # the bf16 pattern the stand-in leaves in every route row (the tier overwrites the missing pairs')


def ensure_lib(args) -> None:
    """Build the host library with this machine's compiler (the host's build may not load in the image)."""
    env_name = f"K31_CPU_TIER_LIB_TP{args.tp}"
    if os.environ.get(env_name):
        return
    os.makedirs(args.build_dir, exist_ok=True)
    out = os.path.join(args.build_dir, f"libcpu_tier_k31_tp{args.tp}.so")
    if not os.path.exists(out) or args.rebuild:
        subprocess.run(["bash", os.path.join(_HERE, "build.sh")], check=True, env=dict(os.environ, ARCH=args.arch, TP=str(args.tp), OUT=out))
    os.environ[env_name] = out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--experts", type=int, default=64)
    ap.add_argument("--resident", type=int, default=24, help="experts per layer the stand-in holds (the rest go to the CPU)")
    ap.add_argument("--tokens", type=int, default=1)
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--cpus", default="2-15")
    ap.add_argument("--dispatcher-cpu", type=int, default=1)
    ap.add_argument("--main-cpu", type=int, default=0)
    ap.add_argument("--device", default="0", help="a CUDA device index, or cpu (the kernels built for the host)")
    ap.add_argument("--timeout-ms", type=float, default=500.0)
    ap.add_argument("--build-dir", default="/tmp/k31-cpu-tier")
    ap.add_argument("--arch", default="znver4")
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()
    ensure_lib(args)
    import k31_mxfp4 as K
    from cpu_tier import Arena, host_lib
    from cpu_tier_gpu import CpuTier
    from test_cpu_moe_k31 import hidden, parse_cpus

    os.sched_setaffinity(0, {args.main_cpu})
    on_gpu = args.device != "cpu"
    if on_gpu:
        dev = torch.device("cuda", int(args.device))
        torch.cuda.set_device(dev)
    else:
        dev = torch.device("cpu")
        torch.set_num_threads(1)   # this thread sits on one core: torch's own pool would only fight over it
    sync = torch.cuda.synchronize if on_gpu else (lambda: None)

    class Captured:
        """A step as a CUDA graph - or, without a GPU, as the call itself."""

        def __init__(self, fn):
            self.fn, self.graph = fn, None
            if on_gpu:
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    fn()

        def replay(self) -> None:
            if self.graph is not None:
                self.graph.replay()
            else:
                self.fn()

    H = host_lib(args.tp)
    REC, HID, TOPK = H.RECORD_BYTES, H.HID, K.TOPK
    L, E, T, R = args.layers, args.experts, args.tokens, args.resident
    P = T * TOPK
    assert TOPK <= E and R < E and P <= H.MAX_PAIRS and T <= H.MAX_TOKENS
    rng = np.random.default_rng(5)
    arena = Arena(E * REC)
    records = arena.view.reshape(E, REC)
    for e in range(E):
        records[e] = K.random_record(rng, args.tp)
    tier = CpuTier(H, L, E, pool=parse_cpus(args.cpus), dispatcher_cpu=args.dispatcher_cpu, device=dev, timeout_ms=args.timeout_ms)
    for layer in range(L):
        for e in range(E):
            tier.set_record(layer, e, arena.base + e * REC)
    # per layer: R resident experts with slots 0..R-1, the rest -1
    slot_np = []
    for layer in range(L):
        s = np.full(E, -1, dtype=np.int32)
        s[rng.permutation(E)[:R]] = np.arange(R, dtype=np.int32)
        slot_np.append(s)
    slot_tables = [torch.from_numpy(s).to(dev) for s in slot_np]
    ids = torch.zeros(T, TOPK, dtype=torch.int32, device=dev)
    wts = torch.zeros(T, TOPK, dtype=torch.float32, device=dev)
    a_values = torch.zeros(T, HID, dtype=torch.uint8, device=dev)
    a_scales = torch.zeros(T, HID // 32, dtype=torch.uint8, device=dev)
    remapped = [torch.zeros(T, TOPK, dtype=torch.int32, device=dev) for _ in range(L)]
    route = [torch.zeros(P, HID, dtype=torch.bfloat16, device=dev) for _ in range(L)]
    stand_in = torch.full((P, HID), STAND_IN, dtype=torch.int16, device=dev).view(torch.bfloat16)
    tier.start()

    def new_inputs():
        aq, as_ = H.kernel.rows_quant(hidden(T, rng, "realistic"), zero_byte=0)
        i_np = np.stack([rng.permutation(E)[:TOPK] for _ in range(T)]).astype(np.int32)
        w_np = rng.uniform(0.02, 0.5, (T, TOPK)).astype(np.float32)
        a_values.copy_(torch.from_numpy(aq))
        a_scales.copy_(torch.from_numpy(as_))
        ids.copy_(torch.from_numpy(i_np))
        wts.copy_(torch.from_numpy(w_np))
        return aq, as_, i_np, w_np

    def step(with_tier: bool = True) -> None:
        """One forward: the same routing and tokens for every layer (the layers differ in their slot tables)."""
        if with_tier:
            tier.step_begin()
        for layer in range(L):
            if with_tier:
                tier.publish(layer, ids, wts, slot_tables[layer], a_values, a_scales, T, remapped[layer])
            else:
                remapped[layer].copy_(torch.where(ids >= 0, slot_tables[layer][ids.long()], -1))
            route[layer].copy_(stand_in)   # the GPU's own MoE would write the resident pairs' rows here
            if with_tier:
                tier.wait_inject(layer, route[layer])

    def verify(aq, as_, i_np, w_np) -> tuple[int, int]:
        """(pairs that are wrong, missing pairs checked) over all layers of the last step."""
        sync()
        bad = n_missing = 0
        for layer in range(L):
            rows = route[layer].view(torch.int16).cpu().numpy().view(np.uint16)
            rm = remapped[layer].cpu().numpy()
            for p in range(P):
                t, k = p // TOPK, p % TOPK
                e = int(i_np[t, k])
                s = int(slot_np[layer][e])
                if rm[t, k] != s:
                    bad += 1
                elif s >= 0:
                    bad += int((rows[p] != STAND_IN).any())
                else:
                    n_missing += 1
                    ref = H.kernel.reference_pair(records[e], aq[t], as_[t], float(w_np[t, k]))["out"]
                    bad += int((rows[p] != ref).any())
        return bad, n_missing

    # ---- 1. eager -------------------------------------------------------------------------------------------------
    total_bad = total_missing = 0
    for it in range(8):
        inp = new_inputs()
        step()
        bad, nm = verify(*inp)
        total_bad += bad
        total_missing += nm
    err = tier.error()
    print(f"1. eager: 8 steps x {L} layers, {total_missing} missing pairs against the scalar reference, wrong pairs (missing, "
          f"resident or remapped id): {total_bad}; error word {err}", flush=True)
    ok1 = total_bad == 0 and err == 0 and total_missing > 0

    # ---- 2. captured ----------------------------------------------------------------------------------------------
    sync()
    graph = Captured(step)
    graph_plain = Captured(lambda: step(with_tier=False))
    sync()
    bad2 = nm2 = 0
    times, times_plain = [], []
    for it in range(args.steps):
        inp = new_inputs()
        sync()
        t0 = time.perf_counter()
        graph.replay()
        sync()
        times.append((time.perf_counter() - t0) * 1e3)
        if it % max(1, args.steps // 20) == 0:
            bad, nm = verify(*inp)
            bad2 += bad
            nm2 += nm
        if tier.error():
            print(f"    error word {tier.error()} after replay {it}", flush=True)
            break
    for it in range(min(50, args.steps)):
        new_inputs()
        sync()
        t0 = time.perf_counter()
        graph_plain.replay()
        sync()
        times_plain.append((time.perf_counter() - t0) * 1e3)
    kp = tier.kpis(4096)
    busy = (kp[:, 6] - kp[:, 5]) / 1e3
    with_pairs = kp[:, 2] > 0
    what = "captured step replayed" if on_gpu else "step on the host (NOT a GPU's times) repeated"
    print(f"2. {what} {len(times)} x: time per step median {np.median(times):.3f} ms (stand-in alone "
          f"{np.median(times_plain):.3f} ms) for {L} layers; sampled steps: {nm2} missing pairs, {bad2} wrong; host busy per "
          f"layer request with pairs: median {np.median(busy[with_pairs]) if with_pairs.any() else 0:.1f} us at "
          f"{np.median(kp[with_pairs, 3]) if with_pairs.any() else 0:.0f} experts", flush=True)
    ok2 = bad2 == 0 and nm2 > 0 and tier.error() == 0

    # ---- 3. fail-closed -------------------------------------------------------------------------------------------
    tier.stop()
    inp = new_inputs()
    t0 = time.perf_counter()
    graph.replay()
    sync()
    t_first = time.perf_counter() - t0
    err1 = tier.error()
    t0 = time.perf_counter()
    graph.replay()
    sync()
    t_second = time.perf_counter() - t0
    tier.clear_error()
    tier.restart_from_device()   # the device counters are past the two failed steps
    inp = new_inputs()
    graph.replay()
    bad3, nm3 = verify(*inp)
    print(f"3. fail-closed: dispatcher stopped -> replay took {t_first * 1e3:.0f} ms (timeout {args.timeout_ms:.0f} ms), error word "
          f"{err1}; second replay {t_second * 1e3:.1f} ms (short-circuit); restarted: {nm3} missing pairs, {bad3} wrong, error word "
          f"{tier.error()}", flush=True)
    # the short-circuit: at once on a GPU; on the host a step costs what its emulation costs, so there the second
    # replay must be faster than the first by at least half a timeout
    short = t_second < 0.05 if on_gpu else t_first - t_second > 0.5 * args.timeout_ms / 1e3
    ok3 = err1 != 0 and t_first < args.timeout_ms / 1e3 * L + 1.0 and short and bad3 == 0 and nm3 > 0 and tier.error() == 0
    tier.close()
    arena.close()
    passed = ok1 and ok2 and ok3
    print("PASS" if passed else f"FAIL (eager {ok1}, captured {ok2}, fail-closed {ok3})")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
