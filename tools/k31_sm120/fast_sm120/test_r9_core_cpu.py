#!/usr/bin/env python3
"""CPU-only verification & unit test suite for Kimi-K3.1-Pro r9 core patches (Patches A-E).

STRICT SAFETY: NEVER allocates GPU VRAM or initializes a CUDA context.
Runs inside an ephemeral CPU-only vllm-moet-sm120:k31-hybrid-r8 container (no --gpus)
under `nice -n 19 ionice -c 3`.
"""
from __future__ import annotations

import argparse
import ctypes
import importlib.util
import inspect
import os
import re
import subprocess
import sys
import types
from pathlib import Path
from unittest import mock

import numpy as np
import torch


def _parse_cuobjdump_resources(so_path: Path) -> dict[str, dict[str, int]]:
    out = subprocess.check_output(["cuobjdump", "--dump-resource-usage", str(so_path)], text=True)
    funcs: dict[str, dict[str, int]] = {}
    cur = None
    for line in out.splitlines():
        m = re.match(r"\s*Function\s+(\S+):", line)
        if m:
            cur = m.group(1)
            funcs[cur] = {}
            continue
        if cur is not None:
            for k, v in re.findall(r"([A-Z0-9_\[\]]+):(\d+)", line):
                funcs[cur][k] = int(v)
    return funcs


def test_patch_a(fast_dir: Path) -> dict:
    print("=== Test Patch A: FUSED_MOE kMaxExpertIds 352 -> 1024 (smem-aliased) ===", flush=True)
    so_path = fast_dir / "ext" / "b12x_moe_fused_k31_sm120" / "b12x_moe_fused_k31_sm120.so"
    assert so_path.is_file(), f"Missing compiled {so_path}"

    funcs = _parse_cuobjdump_resources(so_path)
    kern_name = [k for k in funcs if "moe_fused_k31_kernel" in k]
    assert len(kern_name) == 1, f"Expected 1 moe_fused_k31_kernel symbol, found {kern_name}"
    res = funcs[kern_name[0]]
    print(f"  ELF resource usage ({kern_name[0]}): {res}")

    assert res.get("STACK", -1) == 0, f"Register/stack spill detected: STACK={res.get('STACK')}"
    assert res.get("LOCAL", -1) == 0, f"Local memory spill detected: LOCAL={res.get('LOCAL')}"
    static_smem = res["SHARED"]
    dyn_smem = 26112  # kSmem = max(23552, 26112)
    total_smem_per_cta = static_smem + dyn_smem
    sm120_optin_smem = 101376  # 99 KiB
    max_ctas_smem = sm120_optin_smem // total_smem_per_cta
    regs = res["REG"]
    max_ctas_regs = 65536 // (regs * 128)
    print(
        f"  REG={regs}, static SHARED={static_smem} B, dyn kSmem={dyn_smem} B, "
        f"total={total_smem_per_cta} B/CTA -> {max_ctas_smem} CTAs/SM (smem), {max_ctas_regs} CTAs/SM (regs), "
        f"3-CTA total={3 * total_smem_per_cta} B / {sm120_optin_smem} B (headroom={sm120_optin_smem - 3 * total_smem_per_cta} B)"
    )
    assert static_smem < 4608, f"Expected static smem < 4608 B after aliasing, got {static_smem}"
    assert max_ctas_smem >= 3, f"SM120 3 CTAs/SM occupancy broken by smem ({total_smem_per_cta} B/CTA)"
    assert max_ctas_regs >= 3, f"SM120 3 CTAs/SM occupancy broken by regs ({regs} regs)"

    # Load extension module without calling any CUDA runtime API
    spec = importlib.util.spec_from_file_location("b12x_moe_fused_k31_sm120", str(so_path))
    assert spec and spec.loader
    ext = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ext)
    assert ext.max_expert_ids() == 1024, f"Expected max_expert_ids()==1024, got {ext.max_expert_ids()}"
    assert ext.ctrl_ints() == 772, f"Expected ctrl_ints()==772, got {ext.ctrl_ints()}"
    print(f"  [PASS] Patch A: 0 spills, static smem={static_smem} B (-{7424 - static_smem} B vs r8), max_expert_ids={ext.max_expert_ids()}")
    return {"reg": regs, "stack": res["STACK"], "local": res["LOCAL"], "static_smem": static_smem, "total_smem": total_smem_per_cta, "ctas_per_sm": min(max_ctas_smem, max_ctas_regs)}


def test_patch_b(cpu_tier_dir: Path) -> None:
    print("=== Test Patch B: Startup Pre-Warm of ALL (E, tile_m) b12x Buckets ===", flush=True)
    if str(cpu_tier_dir) not in sys.path:
        sys.path.insert(0, str(cpu_tier_dir))
    import vllm_moet_k31_cpu_tier as ct
    from flashinfer.experimental.b12x.moe.fused_moe import _impl as b12x_impl

    buckets = [64, 128, 224, 272, 320, 368, 416, 464, 512, 560, 640, 896]
    for max_T in (2048, 4096):
        for E in buckets:
            ts = ct._dynamic_tile_warmup_tokens(E, topk=16, max_tokens=max_T)
            tiles = set()
            for T in ts:
                tm = b12x_impl._select_dynamic_tile_mn(
                    T * 16, 384, "w4a8_mx", num_experts=E, activation="situ", compute_capability=(12, 0)
                )
                tiles.add(tm)
                for det in (False, True):
                    dec = b12x_impl._w4a8_dynamic_decode_candidate(
                        quant_mode="w4a8_mx", activation="situ", routed_rows=T * 16,
                        num_experts=E, n=384, deterministic_output=det,
                    )
                    assert not dec, f"T={T}, E={E}, det={det} unexpectedly matched decode_candidate!"
                    dense = b12x_impl._w4a8_dynamic_dense_candidate(
                        quant_mode="w4a8_mx", activation="situ", routed_rows=T * 16,
                        num_experts=E, k=3584, n=384, deterministic_output=det,
                    )
                    assert dense == (tm[0] in (32, 64, 128)), f"dense mismatch for T={T}, E={E}, tm={tm}"
            assert tiles == {(16, 128), (32, 128), (64, 128)}, f"E={E}, max_T={max_T}: ts={ts} only hit {tiles}"
    print(f"  Verified exact tile_m={{16,32,64}} coverage across all {len(buckets)} buckets (64..896) for max_T in {{2048,4096}}")

    # End-to-end mock test of _warm_dynamic_all_tiles with PREFILL_FP32=2 + B12X_DET=1
    calls = []

    class FakePlan:
        def __init__(self, E: int, T: int, det: bool):
            tm = b12x_impl._select_dynamic_tile_mn(T * 16, 384, "w4a8_mx", num_experts=E, activation="situ", compute_capability=(12, 0))[0]
            self.launch_plan = types.SimpleNamespace(
                implementation="dynamic",
                deterministic_output=det,
                execution=types.SimpleNamespace(tile_m=tm),
            )
            self._E = E
            self._T = T

    class FakeImpl:
        def __init__(self, E: int):
            self._E = E
            self._quant_mode = "w4a8_mx"
            self.moe_config = types.SimpleNamespace(in_dtype=torch.bfloat16)

        def _prepared(self):
            return types.SimpleNamespace(num_experts=self._E, tag=f"res_{self._E}")

        def _plan(self, *, tokens, topk, activation, apply_router_weight_on_input):
            return FakePlan(self._E, tokens, det=True)

    class FakeScratch:
        def __init__(self, n: int):
            self.n = n
            self.prepared = types.SimpleNamespace(num_experts=n, tag=f"sc_{n}")

        def plan(self, T, K, nbytes_fn):
            p = FakePlan(self.n, T, det=True)
            return p, (torch.empty(64, dtype=torch.uint8), torch.empty((T, ct.HID), dtype=torch.bfloat16))

    def fake_run_plan(*, plan, scratch, hidden_states, prepared, topk_weights, topk_ids, output, unit_scale_contract):
        calls.append((prepared.tag, int(hidden_states.shape[0]), plan.launch_plan.execution.tile_m, output.dtype))

    old_weights = dict(ct.S.weights)
    old_wd = set(ct.S.warmed_dynamic)
    old_wsd = ct.S.warmed_scratch_dynamic
    old_sc = ct.S.scratch
    old_i, old_rec, old_ss, old_fp32 = ct.S.I, ct.S.rec, ct.SCRATCH_SLOTS, ct.PREFILL_FP32
    old_det_env = os.environ.get("B12X_DYNAMIC_DETERMINISTIC_OUTPUT")
    try:
        ct.S.weights.clear()
        ct.S.warmed_dynamic.clear()
        ct.S.warmed_scratch_dynamic = False
        ct.S.scratch = FakeScratch(64)
        ct.S.I, ct.S.rec = 384, 2193408
        ct.SCRATCH_SLOTS = 128
        ct.PREFILL_FP32 = 2
        os.environ["B12X_DYNAMIC_DETERMINISTIC_OUTPUT"] = "1"

        import vllm.model_executor.layers.fused_moe.b12x as vllm_b12x
        with mock.patch.object(vllm_b12x, "_run_b12x_moe_plan", side_effect=fake_run_plan), \
             mock.patch.object(vllm_b12x, "_b12x_scratch_nbytes", return_value=64):
            res_buckets = [224, 272, 320, 368, 416, 464, 512]
            layer = types.SimpleNamespace(activation="situ", apply_router_weight_on_input=False)
            for li, E in enumerate(res_buckets + [512]):  # duplicate 512 must deduplicate!
                ct.S.weights[li] = types.SimpleNamespace(rows=E, w13=torch.empty(1))
                ct._warm_dynamic_all_tiles(FakeImpl(E), layer, li, (1, 2, 3, 4, 8, 2048))
        # Expected: 7 unique resident buckets * 3 tiles + 1 scratch (E=64) * 3 tiles = 24 calls, ALL float32!
        assert len(calls) == 24, f"Expected 24 warmup calls, got {len(calls)}: {calls}"
        assert all(dt == torch.float32 for _, _, _, dt in calls), f"Expected all float32 outputs: {calls}"
        by_tag: dict[str, set[int]] = {}
        for tag, _T, tm, _dt in calls:
            by_tag.setdefault(tag, set()).add(tm)
        assert by_tag["sc_64"] == {16, 32, 64}, f"Scratch tiles incomplete: {by_tag}"
        for E in [224, 272, 320, 368, 416, 464, 512]:
            assert by_tag[f"res_{E}"] == {16, 32, 64}, f"Resident E={E} tiles incomplete: {by_tag}"
    finally:
        ct.S.weights = old_weights
        ct.S.warmed_dynamic = old_wd
        ct.S.warmed_scratch_dynamic = old_wsd
        ct.S.scratch = old_sc
        ct.S.I, ct.S.rec, ct.SCRATCH_SLOTS, ct.PREFILL_FP32 = old_i, old_rec, old_ss, old_fp32
        if old_det_env is None:
            os.environ.pop("B12X_DYNAMIC_DETERMINISTIC_OUTPUT", None)
        else:
            os.environ["B12X_DYNAMIC_DETERMINISTIC_OUTPUT"] = old_det_env
    print("  [PASS] Patch B: all 7 resident buckets + scratch E=64 warmed across {16,32,64} with exact FP32 dtype & dedup")


def _probe_nice_child(cpu_tier_dir: Path, nice_env: str | None) -> tuple[int, str, list[tuple[int, int]]]:
    code = f"""
import os, sys, time
sys.path.insert(0, {str(cpu_tier_dir)!r})
from cpu_tier import HostTier, host_lib

def list_tids():
    me = os.getpid()
    return {{int(x) for x in os.listdir(f"/proc/{{me}}/task")}}

def read_nice(t):
    me = os.getpid()
    with open(f"/proc/{{me}}/task/{{t}}/stat") as f:
        s = f.read()
    after = s[s.rfind(")") + 2:].split()
    return int(after[16])  # field 19 (1-based) = nice

for tp in (8, 4):
    H = host_lib(tp)
    before = list_tids()
    tier = HostTier(H, 1, 16, pool=[0, 1], dispatcher_cpu=0)
    tier.start()
    time.sleep(0.05)
    new_tids = sorted(list_tids() - before)
    nices = [(t, read_nice(t)) for t in new_tids]
    tier.close()
    print(f"TP{{tp}}:" + ",".join(f"{{t}}={{n}}" for t, n in nices))
"""
    env = dict(os.environ)
    if nice_env is None:
        env.pop("VLLM_MOET_K31_CPU_TIER_NICE", None)
    else:
        env["VLLM_MOET_K31_CPU_TIER_NICE"] = nice_env
    p = subprocess.run([sys.executable, "-B", "-c", code], env=env, capture_output=True, text=True)
    parsed = []
    for line in p.stdout.splitlines():
        if line.startswith("TP8:") or line.startswith("TP4:"):
            for item in line.split(":", 1)[1].split(","):
                if "=" in item:
                    t, n = item.split("=")
                    parsed.append((int(t), int(n)))
    return p.returncode, p.stderr, parsed


def test_patch_c(cpu_tier_dir: Path, test_cap_nice: bool) -> None:
    print("=== Test Patch C: nice Priority on cpu_tier Worker & Dispatcher Threads ===", flush=True)
    parent_nice = os.nice(0)
    print(f"  Current parent process nice = {parent_nice}")

    # 1. Disabled via VLLM_MOET_K31_CPU_TIER_NICE=0
    rc, err, nices = _probe_nice_child(cpu_tier_dir, "0")
    assert rc == 0, f"NICE=0 failed: {err}"
    assert "setpriority" not in err, f"Expected silent disable for NICE=0, got: {err}"
    assert len(nices) == 6, f"Expected 3 threads x 2 TPs = 6, got {nices}"
    assert all(n == parent_nice for _, n in nices), f"Expected all threads at parent_nice={parent_nice}, got {nices}"
    print(f"  [ok] NICE=0 cleanly disables setpriority (all threads kept at nice={parent_nice})")

    if not test_cap_nice:
        # 2. Unprivileged default (-15): must fail gracefully with EACCES and log clearly without crashing
        rc, err, nices = _probe_nice_child(cpu_tier_dir, None)
        assert rc == 0, f"Unprivileged default NICE=-15 crashed: {err}"
        assert "nice=-15 fell back" in err, f"Expected graceful fallback log for default nice=-15, got:\n{err}"
        assert "dispatcher" in err and "worker" in err, f"Expected both dispatcher and worker logs:\n{err}"
        print(f"  [ok] Default NICE=-15 without CAP_SYS_NICE falls back cleanly (zero crash):\n    " + err.strip().replace("\n", "\n    "))
    else:
        # 3. With CAP_SYS_NICE: raise nice from +19 -> +18 (requires CAP_SYS_NICE, stays strictly BELOW live k31-hybrid nice=0!)
        assert parent_nice >= 19, f"Safety guard: parent nice must be 19 before CAP_SYS_NICE test, got {parent_nice}"
        rc, err, nices = _probe_nice_child(cpu_tier_dir, "18")
        assert rc == 0, f"CAP_SYS_NICE test failed: {err}"
        assert "setpriority nice=18 OK" in err, f"Expected CAP_SYS_NICE success log, got:\n{err}"
        assert "dispatcher" in err and "worker pool" in err, f"Expected both dispatcher and worker OK logs:\n{err}"
        assert len(nices) == 6 and all(n == 18 for _, n in nices), f"Expected all 6 threads (dispatcher+workers for TP8/TP4) at nice=18, got {nices}"
        print(f"  [ok] CAP_SYS_NICE verified on dispatcher + all worker threads (+19 -> +18, strictly below live nice=0):\n    " + err.strip().replace("\n", "\n    "))

    # 4. Run existing r6 8-rank lockstep determinism CPU test suite against rebuilt libcpu_tier_k31_tp8.so
    print("  Running existing test_r6_slot_opt.py CPU lockstep suite against rebuilt libcpu_tier_k31_tp8.so...", flush=True)
    r6_code = f"""
import os, sys
os.environ["VLLM_MOET_K31_CPU_TIER_NICE"] = "0"
sys.path.insert(0, {str(cpu_tier_dir)!r})
import test_r6_slot_opt as t
t.test_lockstep_and_multistep_cpu()
"""
    p = subprocess.run([sys.executable, "-B", "-c", r6_code], capture_output=True, text=True)
    assert p.returncode == 0, f"test_r6_slot_opt CPU failed:\n{p.stdout}\n{p.stderr}"
    for line in p.stdout.strip().splitlines():
        print(f"    {line}")
    print("  [PASS] Patch C verified")


def test_patch_d(cpu_tier_dir: Path) -> dict:
    print("=== Test Patch D: Async Prefill H2D (Fused Kernels, Zero Pageable H2D, Round 0+1 Overlap) ===", flush=True)
    stats = {}
    for tp in (8, 4):
        so_path = cpu_tier_dir / "torch_ext" / f"moet_cpu_tier_cuda_k31_tp{tp}" / f"moet_cpu_tier_cuda_k31_tp{tp}.so"
        assert so_path.is_file(), f"Missing rebuilt {so_path}"
        funcs = _parse_cuobjdump_resources(so_path)
        for kn in ("prefill_remap_and_count_kernel", "scratch_remap_kernel"):
            matches = [k for k in funcs if kn in k]
            assert len(matches) == 1, f"Missing {kn} in TP{tp} ELF: {list(funcs)}"
            r = funcs[matches[0]]
            assert r.get("STACK", -1) == 0 and r.get("LOCAL", -1) == 0, f"Spill in {kn} TP{tp}: {r}"
            stats[f"tp{tp}_{kn}"] = r
            print(f"  TP{tp} {kn}: REG={r['REG']} STACK={r['STACK']} LOCAL={r['LOCAL']} SHARED={r['SHARED']}")

    # Behavioral + overlap + zero-race + bit-exact unit test of on_apply -> resident MoE -> on_apply_end
    if str(cpu_tier_dir) not in sys.path:
        sys.path.insert(0, str(cpu_tier_dir))
    import vllm_moet_k31_cpu_tier as ct

    E, HID, TOPK = 896, ct.HID, ct.TOPK

    class FakeEvent:
        _next_id = 1

        def __init__(self, enable_timing=False):
            self.enable_timing = enable_timing
            self.id = FakeEvent._next_id
            FakeEvent._next_id += 1
            self.recorded_on = None
            self.recorded_seq = -1
            self.synced = False

        def record(self, stream=None):
            s = stream if stream is not None else fake_cur_stream[0]
            self.recorded_on = s.name
            s.seq += 1
            self.recorded_seq = s.seq
            timeline.append((s.name, "record", self.id, self.recorded_seq))

        def synchronize(self):
            self.synced = True
            timeline.append(("cpu", "sync_ev", self.id, self.recorded_on, self.recorded_seq))

        def query(self):
            return True

        def elapsed_time(self, other):
            return 1.0

    class FakeStream:
        def __init__(self, name="cstream", device=None):
            self.name = name
            self.seq = 0

        def wait_event(self, ev):
            timeline.append((self.name, "wait_ev", ev.id, ev.recorded_on, ev.recorded_seq))

        def __enter__(self):
            self._prev = fake_cur_stream[0]
            fake_cur_stream[0] = self
            return self

        def __exit__(self, *a):
            fake_cur_stream[0] = self._prev

    class FakeCudaCtx:
        def __init__(self, s):
            self.s = s

        def __enter__(self):
            self._prev = fake_cur_stream[0]
            fake_cur_stream[0] = self.s
            return self.s

        def __exit__(self, *a):
            fake_cur_stream[0] = self._prev

    def run_sim(fast_plan_flag: bool, do_warm_flag: bool, n_layers: int, T_seq: list[int], fp32_mode: int):
        nonlocal timeline, fake_cur_stream
        timeline = []
        cstream = FakeStream("cstream")
        sstream = FakeStream("sstream")
        fake_cur_stream = [cstream]
        rng = np.random.default_rng(2026)

        # Random expert outputs per (layer, expert): deterministic lookup table
        expert_vecs = rng.normal(0.0, 0.25, size=(n_layers, E, 8)).astype(np.float32)

        # Fake slot tables & resident pools per layer
        pools = []
        mirrors = []
        for li in range(n_layers):
            res = rng.permutation(E)[:344]
            tbl = torch.full((E,), -1, dtype=torch.int32)
            for s, e in enumerate(res):
                tbl[int(e)] = s
            pools.append(types.SimpleNamespace(
                slot_table=tbl,
                pool={"w13": torch.empty(352, 1), "w13s": torch.empty(352, 1), "w2": torch.empty(352, 1), "w2s": torch.empty(352, 1)},
                R=352, E=E,
            ))
            mirrors.append(tbl.numpy().copy())

        class FakeExt:
            def __init__(self):
                self.scratch_remap_calls = 0
                self.remap_count_calls = 0
                self.d2d_copies = []
                self.table_writes = []
                self.staged_rounds = []

            def prefill_remap_and_count(self, topk_ids, slot_table, remapped, signed_counts, counts_host):
                self.remap_count_calls += 1
                timeline.append((fake_cur_stream[0].name, "prefill_remap_and_count"))
                flat = topk_ids.reshape(-1)
                rem = remapped.reshape(-1)
                cnt = np.zeros(E, dtype=np.int32)
                st = slot_table.numpy()
                for i, e in enumerate(flat.tolist()):
                    if 0 <= e < E:
                        rem[i] = int(st[e])
                        cnt[e] += 1
                    else:
                        rem[i] = -1
                signed = np.where((cnt > 0) & (st < 0), -cnt, cnt).astype(np.int32)
                signed_counts.copy_(torch.from_numpy(signed))
                counts_host.copy_(torch.from_numpy(signed))

            def scratch_remap(self, topk_ids, rids_out, n_e, rnd_e):
                self.scratch_remap_calls += 1
                timeline.append((fake_cur_stream[0].name, "scratch_remap", len(rnd_e)))
                tbl = np.full(n_e, -1, dtype=np.int32)
                for idx, e in enumerate(rnd_e):
                    tbl[int(e)] = idx
                flat = topk_ids.numpy().reshape(-1)
                out = np.where((flat >= 0) & (flat < n_e), tbl[np.clip(flat, 0, n_e - 1)], -1).astype(np.int32)
                rids_out.reshape(-1).copy_(torch.from_numpy(out))

            def stage_records(self, stg, ptrs):
                timeline.append((fake_cur_stream[0].name, "stage_records", id(stg), len(ptrs)))
                self.staged_rounds.append((id(stg), list(ptrs)))

            def repack_batch(self, stg, *rest):
                timeline.append((fake_cur_stream[0].name, "repack_batch", id(stg)))

            def table_write_many(self, slot_table, experts, values):
                self.table_writes.append((list(experts), list(values)))
                for e, v in zip(experts, values):
                    slot_table[int(e)] = int(v)

            def copy_slots_d2d(self, *args):
                src_s, dst_s = args[-2], args[-1]
                self.d2d_copies.append((list(src_s), list(dst_s)))

        class FakeManager:
            def _ensure_fast(self, tier):
                return do_warm_flag

            def policy_snapshot(self, li):
                return mirrors[li].copy()

            def prefill_warm_plan(self, tier, li, pc, max_warm):
                # Deterministic simple mock warm plan: promote up to 4 hottest missing experts into slots 344..347
                snap = mirrors[li]
                miss = [int(e) for e in np.nonzero((pc > 0) & (snap < 0))[0]]
                miss.sort(key=lambda e: (-int(pc[e]), e))
                take = miss[:min(4, max_warm)]
                if not take:
                    return [], [], []
                vics, exps, slts = [], [], []
                for j, e in enumerate(take):
                    s = 344 + j
                    old = int(np.where(snap == s)[0][0]) if (snap == s).any() else -1
                    if old >= 0:
                        snap[old] = -1
                    snap[e] = s
                    vics.append(old)
                    exps.append(e)
                    slts.append(s)
                return vics, exps, slts

        ext = FakeExt()
        # FakeScratch matching _Scratch attributes
        sc = types.SimpleNamespace(
            pipe=True,
            n=64,
            prepared_bufs=[types.SimpleNamespace(bi=0, experts=None), types.SimpleNamespace(bi=1, experts=None)],
            pool_bufs=[{"w13": 0, "w13s": 0, "w2": 0, "w2s": 0}, {"w13": 1, "w13s": 1, "w2": 1, "w2s": 1}],
            staging_bufs=[torch.empty(64, 1), torch.empty(64, 1)],
            table_bufs=[torch.full((E,), -1, dtype=torch.int32), torch.full((E,), -1, dtype=torch.int32)],
            stage_stream=sstream,
            ready_ev=[FakeEvent(), FakeEvent()],
            done_ev=[FakeEvent(), FakeEvent()],
            counts_dev=torch.empty(E, dtype=torch.int32),
            counts_host=torch.empty(E, dtype=torch.int32),
            hist_ev=FakeEvent(),
            res_rids=None,
            round_rids=None,
            rnd_host=torch.empty(64, dtype=torch.int64),
            arange_dev=torch.arange(64, dtype=torch.int32),
            slots_prefix=[list(range(k)) for k in range(65)],
            acc=None,
            out32=None,
            fp32_rounds=True,
            calls=0,
            rounds=0,
            experts_streamed=0,
            pending=[],
            timed={},
            timing_summary=lambda: "",
        )
        sc.prepared = sc.prepared_bufs[0]
        sc.pool = sc.pool_bufs[0]
        sc.staging = sc.staging_bufs[0]
        sc.table = sc.table_bufs[0]
        sc.done_ev[0].record(cstream)
        sc.done_ev[1].record(cstream)

        def sc_plan(T, K, nbytes_fn):
            return types.SimpleNamespace(T=T), (torch.empty(1), torch.empty((T, 8), dtype=torch.bfloat16))

        sc.plan = sc_plan

        # Map staged buffer bi -> list of expert ids currently staged into buffer bi
        staged_experts_in_buf = {0: [], 1: []}
        orig_stage = ext.stage_records

        def tracked_stage(stg, ptrs):
            bi = 0 if stg is sc.staging_bufs[0] else 1
            staged_experts_in_buf[bi] = [int(p - 100000) for p in ptrs]
            orig_stage(stg, ptrs)

        ext.stage_records = tracked_stage

        # Mock run_plan that sums expert_vecs[li, expert] for every valid slot in topk_ids!
        def make_run_plan(li, is_resident, slot_to_expert_fn):
            def _run(plan, scratch, hidden_states, prepared, topk_weights, topk_ids, output, unit_scale_contract=False):
                timeline.append((fake_cur_stream[0].name, "resident_moe" if is_resident else f"scratch_moe_bi{prepared.bi}"))
                T_cur = topk_ids.shape[0]
                acc = np.zeros((T_cur, 8), dtype=np.float32)
                s2e = slot_to_expert_fn(prepared)
                ids_np = topk_ids.numpy()
                w_np = topk_weights.numpy()
                for t in range(T_cur):
                    for k_i in range(ids_np.shape[1]):
                        sl = int(ids_np[t, k_i])
                        if sl >= 0:
                            e = s2e[sl]
                            acc[t] += w_np[t, k_i] * expert_vecs[li, e]
                if output.dtype == torch.float32:
                    output.copy_(torch.from_numpy(acc))
                else:
                    output.copy_(torch.from_numpy(acc).to(torch.bfloat16))
            return _run

        # Patch module globals cleanly
        outputs = []
        final_tables = []
        with mock.patch.object(ct, "PREFILL_FAST_PLAN", fast_plan_flag), \
             mock.patch.object(ct, "PREFILL_FP32", fp32_mode), \
             mock.patch.object(ct, "PREFILL_WARM", 128 if do_warm_flag else 0), \
             mock.patch.object(ct, "SCRATCH_SLOTS", 128), \
             mock.patch.object(ct, "HID", 8), \
             mock.patch.object(ct, "_has_record", return_value=True), \
             mock.patch.object(ct, "_record_ptr", side_effect=lambda li, e: 100000 + int(e)), \
             mock.patch.object(ct, "_scratch_pool", return_value=sc), \
             mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False), \
             mock.patch.object(torch.cuda, "current_stream", side_effect=lambda *a, **kw: fake_cur_stream[0]), \
             mock.patch.object(torch.cuda, "stream", side_effect=lambda s: FakeCudaCtx(s)), \
             mock.patch.object(torch.cuda, "Event", side_effect=FakeEvent), \
             mock.patch.dict(os.environ, {"B12X_DYNAMIC_DETERMINISTIC_OUTPUT": "1"}):
            # Temporarily make is_cuda appear True for our CPU test tensors in on_apply/on_apply_end
            old_state = (ct.S.created, ct.S.E, ct.S.layout, ct.S.pools, ct.S.weights, ct.S.tier, ct.S.manager, ct.S.in_live_step, ct.S.step_had_prefill, ct.S.need_prefill_sync, ct.S.store)
            try:
                ct.S.created = True
                ct.S.E = E
                ct.S.layout = {"w13": 0, "w13s": 0, "w2": 0, "w2s": 0}
                ct.S.pools = pools
                ct.S.weights = {li: True for li in range(n_layers)}
                ct.S.tier = types.SimpleNamespace(ext=ext)
                ct.S.manager = FakeManager()
                ct.S.in_live_step = True
                ct.S.step_had_prefill = True
                ct.S.need_prefill_sync = False
                ct.S.store = None

                # Wrap torch.Tensor.is_cuda for CPU test tensors inside on_apply/on_apply_end
                # Better: test via a tiny Tensor subclass OR patch is_cuda property? PyTorch C-extension
                # Tensor.is_cuda is read-only; instead, pass a tiny wrapper? No — even cleaner:
                # verify BOTH the C++ CUDA kernel path (via mock wrapper subclass? Let's check!)
                class FakeCudaTensor(torch.Tensor):
                    @property
                    def is_cuda(self):
                        return True

                    @staticmethod
                    def __new__(cls, data):
                        return torch.Tensor._make_subclass(cls, data, require_grad=False)

                for li, T in enumerate(T_seq):
                    impl = types.SimpleNamespace(_moet_k31_layer=li)
                    # Build deterministic topk_ids covering 0, 1, or multiple rounds of missing experts!
                    raw_ids = np.zeros((T, TOPK), dtype=np.int32)
                    if li == 0:
                        # 0 missing experts (all resident!)
                        res_ids = np.nonzero(pools[li].slot_table.numpy() >= 0)[0]
                        for t in range(T):
                            raw_ids[t] = res_ids[:TOPK]
                    elif li == 1:
                        # ~20 missing experts -> 1 round!
                        res_ids = np.nonzero(pools[li].slot_table.numpy() >= 0)[0]
                        miss_ids = np.nonzero(pools[li].slot_table.numpy() < 0)[0]
                        for t in range(T):
                            raw_ids[t, :12] = res_ids[:12]
                            raw_ids[t, 12:] = miss_ids[(t * 4 + np.arange(4)) % 20]
                    else:
                        # ~300 missing experts -> 5 rounds!
                        for t in range(T):
                            raw_ids[t] = rng.choice(E, size=TOPK, replace=False)
                        raw_ids[0, -1] = -1  # test negative/unrouted id handling!
                    ids_t = FakeCudaTensor(torch.from_numpy(raw_ids))
                    wts_t = torch.full((T, TOPK), 1.0 / TOPK, dtype=torch.float32)
                    hs_t = torch.zeros((T, 8), dtype=torch.bfloat16)
                    out_t = torch.empty((T, 8), dtype=torch.bfloat16)

                    # 1. on_apply
                    res_sids = ct.on_apply(impl, hs_t, ids_t, wts_t)
                    # 2. resident_output_buf + resident MoE
                    moet_out = ct.resident_output_buf(impl, out_t) if fp32_mode >= 2 else out_t
                    snap_res_s2e = {}
                    for e_i, s_i in enumerate(pools[li].slot_table.tolist()):
                        if s_i >= 0:
                            snap_res_s2e[s_i] = e_i
                    make_run_plan(li, True, lambda _p, _m=snap_res_s2e: _m)(
                        None, None, hs_t, None, wts_t, res_sids, moet_out
                    )
                    # 3. on_apply_end
                    ct.on_apply_end(
                        impl, hs_t, wts_t, out_t,
                        make_run_plan(li, False, lambda p: staged_experts_in_buf[p.bi]),
                        lambda _p: 64,
                    )
                    outputs.append(out_t.clone())
                    final_tables.append(pools[li].slot_table.clone())
            finally:
                (ct.S.created, ct.S.E, ct.S.layout, ct.S.pools, ct.S.weights, ct.S.tier, ct.S.manager, ct.S.in_live_step, ct.S.step_had_prefill, ct.S.need_prefill_sync, ct.S.store) = old_state
        return outputs, final_tables, list(timeline), ext

    timeline = []
    fake_cur_stream = [None]
    T_seq = [16, 20, 64, 128, 32]
    for fp32_mode in (2, 1, 0):
        for do_warm in (True, False):
            out_legacy, tbl_legacy, tl_legacy, ext_legacy = run_sim(False, do_warm, len(T_seq), T_seq, fp32_mode)
            out_fast, tbl_fast, tl_fast, ext_fast = run_sim(True, do_warm, len(T_seq), T_seq, fp32_mode)
            for li in range(len(T_seq)):
                assert torch.equal(out_fast[li].view(torch.int16), out_legacy[li].view(torch.int16)), (
                    f"Output mismatch at layer {li}, fp32={fp32_mode}, warm={do_warm}"
                )
                assert torch.equal(tbl_fast[li], tbl_legacy[li]), (
                    f"Slot table lockstep mismatch at layer {li}, fp32={fp32_mode}, warm={do_warm}"
                )
            assert ext_fast.remap_count_calls == len(T_seq), f"Expected {len(T_seq)} fused remap+count calls"
            assert ext_fast.scratch_remap_calls > 0, "Expected fused scratch_remap calls"
            assert ext_legacy.remap_count_calls == 0 and ext_legacy.scratch_remap_calls == 0

            # Verify Round 0 overlap invariant on tl_fast:
            # Every sync_ev(hist_ev) must sync on a sequence number STRICTLY LESS than the resident_moe seq on cstream!
            res_idx_events = [i for i, ev in enumerate(tl_fast) if ev[:2] == ("cstream", "resident_moe")]
            sync_events = [i for i, ev in enumerate(tl_fast) if ev[:2] == ("cpu", "sync_ev")]
            assert len(sync_events) == len(T_seq), f"Expected 1 hist_ev sync per layer, got {len(sync_events)}"
            # Check strict overlap invariant:
            # 1) Every sync_ev(hist_ev) must synchronize on an event recorded BEFORE that layer's resident_moe!
            # 2) For every layer with missing rounds, Round 0's (and Round 1's if >= 2 rounds) sstream wait_ev
            #    must wait on a done_ev recorded BEFORE that layer's resident_moe (NEVER post-resident_moe)!
            cstream_rec_layer = {}
            cur_res_layer = -1
            layer_wait_rec_layers: dict[int, list[int]] = {}
            for ev in tl_fast:
                if ev[:2] == ("cstream", "record"):
                    cstream_rec_layer[(ev[2], ev[3])] = cur_res_layer
                elif ev[:2] == ("cstream", "resident_moe"):
                    cur_res_layer += 1
                    layer_wait_rec_layers[cur_res_layer] = []
                elif ev[:2] == ("cpu", "sync_ev"):
                    assert cstream_rec_layer[(ev[2], ev[4])] < cur_res_layer, (
                        f"hist_ev synced AFTER resident_moe for layer {cur_res_layer}!"
                    )
                elif ev[:2] == ("sstream", "wait_ev"):
                    layer_wait_rec_layers[cur_res_layer].append(cstream_rec_layer[(ev[2], ev[4])])
            # Layer 0 has 0 missing experts -> 0 sstream waits
            assert layer_wait_rec_layers[0] == []
            # Layer 1 has 1 round -> Round 0 waits on init done_ev (layer -1 < 1) -> overlaps resident MoE!
            assert len(layer_wait_rec_layers[1]) == 1 and layer_wait_rec_layers[1][0] < 1, layer_wait_rec_layers
            # Layers 2..4 have multi-rounds -> BOTH Round 0 and Round 1 wait on prior-layer done_ev (< li)!
            for li in range(2, len(T_seq)):
                waits = layer_wait_rec_layers[li]
                assert len(waits) >= 2, f"Expected >=2 rounds at layer {li}, got {waits}"
                assert waits[0] < li and waits[1] < li, f"Round 0/1 at layer {li} waited on post-resident event: {waits}"
    print("  [PASS] Patch D: 0 spills in both TP8/TP4 CUDA kernels; bit-exact output & slot tables across fp32={0,1,2} x warm={False,True} x rounds={0,1,5}; Round 0+1 overlap verified")
    return stats


def test_patch_e(site: Path) -> None:
    print("=== Test Patch E: b12x tile_m = 32 Deterministic Plain Store + Zero-Clear Cleanup ===", flush=True)
    dyn_py = site / "flashinfer/experimental/b12x/moe/_shared/kernels/dynamic.py"
    src = dyn_py.read_text(encoding="utf-8")
    assert "store_bf16x2" in src, "store_bf16x2 missing from dynamic.py"
    assert "not (self.deterministic_output and self.materialize_intermediate)" in src, (
        "Phase-0 zero-clear condition not updated in dynamic.py"
    )
    assert src.count("store_bf16x2(") == 2, f"Expected 2 store_bf16x2 call sites (row_lo, row_hi), got {src.count('store_bf16x2(')}"

    # Import & instantiate MoEDynamicKernelBackend on CPU (no CUDA context!) for tile_m in {16, 32, 64}
    from flashinfer.experimental.b12x._lib.intrinsics import store_bf16x2
    from flashinfer.experimental.b12x.moe._shared.kernels.dynamic import MoEDynamicKernelBackend

    assert callable(store_bf16x2)
    for tile_m, exp_mat, exp_ext_fc2, exp_warps in (
        (16, False, False, 4),
        (32, True, False, 4),
        (64, True, True, 8),
    ):
        for det in (False, True):
            k = MoEDynamicKernelBackend(
                sf_vec_size=32,
                mma_tiler_mn=(tile_m, 128),
                fast_math=True,
                share_input_across_experts=exp_mat,
                activation="situ",
                quant_recipe="w4a8_mx",
                w4a8_repacked=True,
                materialize_intermediate=exp_mat,
                deterministic_output=det,
                num_topk=16,
            )
            assert k.materialize_intermediate == exp_mat
            assert k.external_materialized_fc2 == exp_ext_fc2
            assert k.deterministic_output == det
            assert k.num_mma_warps == exp_warps
            skip_zero = bool(k.deterministic_output and k.materialize_intermediate)
            if tile_m == 16:
                assert not skip_zero, "tile_m=16 non-materialized MUST keep Phase-0 zero-clear!"
            elif tile_m in (32, 64):
                assert skip_zero == det, f"tile_m={tile_m}, det={det}: expected skip_zero={det}, got {skip_zero}"
    print("  [PASS] Patch E: store_bf16x2 + Phase-0 zero-clear skip verified for tile_m={16,32,64} x det={False,True}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast-dir", type=Path, default=Path("/opt/vllm-moet/k31_fast_sm120"))
    ap.add_argument("--cpu-tier-dir", type=Path, default=Path("/opt/vllm-moet/k31/cpu_tier"))
    ap.add_argument("--test-cap-nice", action="store_true", help="Verify privileged CAP_SYS_NICE (+19 -> +18)")
    args = ap.parse_args()

    import vllm
    site = Path(vllm.__file__).resolve().parent.parent

    if args.test_cap_nice:
        test_patch_c(args.cpu_tier_dir, test_cap_nice=True)
        return 0

    test_patch_a(args.fast_dir)
    test_patch_b(args.cpu_tier_dir)
    test_patch_c(args.cpu_tier_dir, test_cap_nice=False)
    test_patch_d(args.cpu_tier_dir)
    test_patch_e(site)
    print("\nALL 5 r9 CORE PATCH VERIFICATION TESTS PASSED (ZERO GPU ALLOCATIONS)!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
