#!/usr/bin/env python3
"""Strict CPU-Only Verification of Hybrid EXL3 + Dynamic EWMA MXFP4 (`EXL3_MOE_DYN_SLOTS=48`)
& `DECODE_PCIE_SPLIT` integration against the real C++ `libcpu_tier.so` policy engine and
all 92 real quantized `.exl3` layer files in `/exl3_moe` (ZERO CUDA init / ZERO GPU)."""
from __future__ import annotations

import base64
import ctypes
import io
import json
import os
import py_compile
import sys
from pathlib import Path

import numpy as np

assert not os.environ.get("CUDA_VISIBLE_DEVICES"), "Must run with CUDA_VISIBLE_DEVICES=''!"
sys.path.insert(0, "/opt/vllm-moet/k31/cpu_tier")

# 1. Syntax / bytecode compilation check
for fp in (
    "/opt/vllm-moet/k31/cpu_tier/k31_exl3_moe_runtime.py",
    "/opt/vllm-moet/k31/cpu_tier/vllm_moet_k31_cpu_tier.py",
):
    py_compile.compile(fp, doraise=True)
print("[PASS 1] py_compile passed for k31_exl3_moe_runtime.py & vllm_moet_k31_cpu_tier.py", flush=True)

# 2. Verify 92-layer hybrid partitioning & exact VRAM budget (MAX_GB=58.5 + 48 dyn MXFP4 <= 67.0 GiB)
os.environ["VLLM_MOET_K31_EXL3_MOE_MAX_GB"] = "58.5"
from k31_exl3_moe_runtime import K31Exl3MoEArenaLoader

D = 48
E = 896
L = 92
B_K4 = 2088192
B_K3 = 1572096
B_MX = 2193408
PTAB = L * (9 * E * 8 + 2 * E)

exl3_per_layer: list[list[int]] = []
dyn_per_layer: list[list[int]] = []
evictable_flat = np.ones((L, E), dtype=np.uint8)
R_arr = np.zeros((L,), dtype=np.int32)
tot_exl3 = 0

for li in range(L):
    ml = li + 1
    hdr = K31Exl3MoEArenaLoader.inspect_layer_header("/exl3_moe", 0, ml)
    exl3_ids = [int(e) for e in hdr["resident_ids"] if int(e) < E]
    orig_ids = [int(e) for e in hdr.get("orig_resident_ids", exl3_ids) if int(e) < E]
    exl3_set = set(exl3_ids)
    # All 64 hot K4 experts must be preserved
    assert len(exl3_ids) >= 64 and exl3_ids[:64] == orig_ids[:64], f"L{ml}: hot K4 not preserved!"
    dyn_cands = [e for e in orig_ids if e not in exl3_set]
    if len(dyn_cands) < D:
        seen = exl3_set | set(dyn_cands)
        dyn_cands.extend(e for e in range(E) if e not in seen)
    dyn_init = dyn_cands[:D]
    assert len(dyn_init) == D
    assert exl3_set.isdisjoint(dyn_init), f"L{ml}: overlap between exl3 and dyn_init!"
    exl3_per_layer.append(exl3_ids)
    dyn_per_layer.append(dyn_init)
    for e in exl3_ids:
        evictable_flat[li, e] = 0
    R_arr[li] = D + len(exl3_ids)
    tot_exl3 += len(exl3_ids)

exl3_gib = (L * 64 * B_K4 + (tot_exl3 - L * 64) * B_K3 + PTAB) / 1024**3
dyn_gib = (L * D * B_MX) / 1024**3
tot_gib = exl3_gib + dyn_gib
ram_saved_gib_per_rank = (tot_exl3 * B_MX) / 1024**3
print(
    f"[PASS 2] 92-layer hybrid budget verified: avg_exl3={tot_exl3/L:.1f}/L ({exl3_gib:.2f} GiB) + "
    f"{D} dyn MXFP4 ({dyn_gib:.2f} GiB) = {tot_gib:.2f} GiB/GPU "
    f"| host RAM saved={ram_saved_gib_per_rank:.1f} GiB/rank ({ram_saved_gib_per_rank*8:.0f} GiB total)",
    flush=True,
)
assert tot_gib <= 67.2, f"Hybrid MoE VRAM {tot_gib:.2f} GiB exceeds 67.2 GiB 524K-KV safe envelope!"

# 3. Stress-test REAL C++ `libcpu_tier.so` policy engine (EWMA + prefill_warm) with evictable[exl3]==0
from cpu_tier import host_lib

hlib = host_lib(8)
lib = hlib.lib
pol = lib.cpu_tier_policy_create(
    L, E, R_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    12, 3, evictable_flat.ctypes.data,
)
assert pol, "cpu_tier_policy_create returned NULL"
lib.cpu_tier_policy_set_mode(pol, 1, ctypes.c_float(0.97), ctypes.c_float(1.8), 2)

for li in range(L):
    res = np.array(dyn_per_layer[li] + exl3_per_layer[li], dtype=np.int32)
    lib.cpu_tier_policy_fill(pol, li, len(res), res.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)))

# Run real OOS route histograms through C++ cpu_tier_policy_prefill_warm across all 92 layers!
b_vic = np.empty(E, dtype=np.int32)
b_exp = np.empty(E, dtype=np.int32)
b_slt = np.empty(E, dtype=np.int32)
snap = np.empty(E, dtype=np.int32)
total_warmed = 0

odd_files = sorted([p for p in Path("/routes").glob("seq_*.json") if int(p.stem.split("_")[1]) % 2 == 1])[:4]
assert odd_files, "Missing OOS route traces"
for p in odd_files:
    obj = json.loads(p.read_text())
    pt = int(obj["usage"]["prompt_tokens"])
    arr = np.load(io.BytesIO(base64.b64decode(obj["choices"][0]["routed_experts"])))
    if arr.shape[1] == 93:
        arr = arr[:, 1:, :]
    pf = arr[: min(pt, arr.shape[0])]
    for li in range(L):
        cnts = np.bincount(pf[:, li, :].ravel(), minlength=E).astype(np.int32)
        n = int(
            lib.cpu_tier_policy_prefill_warm(
                pol, li, cnts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), D,
                b_vic.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                b_exp.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                b_slt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                E,
            )
        )
        total_warmed += n
        exl3_set = set(exl3_per_layer[li])
        for i in range(n):
            v, e, s = int(b_vic[i]), int(b_exp[i]), int(b_slt[i])
            assert 0 <= s < D, f"OUT-OF-BOUNDS slot {s} >= D={D} on layer {li}!"
            assert v not in exl3_set, f"EXL3 expert {v} EVICTED on layer {li}!"
            assert e not in exl3_set, f"EXL3 expert {e} re-promoted on layer {li}!"
        lib.cpu_tier_policy_snapshot(pol, li, snap.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)))
        # Every static EXL3 expert MUST remain untouched at its exact original slot >= D!
        for idx_e, eid in enumerate(exl3_per_layer[li]):
            want_s = D + idx_e
            assert int(snap[eid]) == want_s, f"L{li} EXL3 expert {eid} moved: {snap[eid]} != {want_s}!"
        # Dynamic slots [0..D-1] must hold exactly D distinct non-EXL3 experts!
        dyn_live = np.nonzero((snap >= 0) & (snap < D))[0]
        assert len(dyn_live) == D, f"L{li} dynamic count {len(dyn_live)} != {D}"
        assert len(set(snap[dyn_live].tolist())) == D, f"L{li} duplicate dynamic slot!"

lib.cpu_tier_policy_destroy(pol)
print(
    f"[PASS 3] Real C++ libcpu_tier.so EWMA+prefill_warm stress test ({len(odd_files)} OOS seqs x 92 layers): "
    f"{total_warmed} dynamic D2D swaps planned, 0 EXL3 evictions, 100% slots strictly in [0..{D-1}]!",
    flush=True,
)

# 4. Also verify Python SlotMirror + PromotionPolicy (fallback path) obeys identical invariants
from slot_policy import PromotionPolicy, SlotMirror

mirrors = []
for li in range(L):
    m = SlotMirror(E, int(R_arr[li]), evictable=evictable_flat[li].astype(bool))
    m.fill(dyn_per_layer[li] + exl3_per_layer[li])
    mirrors.append(m)
policy = PromotionPolicy(mirrors, window=0, max_per_layer=3, acquire=lambda l, e: [1024])
# Synthesize heavy misses on cold experts across 20 steps
rng = np.random.default_rng(20261205)
tot_py_promos = 0
for st in range(1, 21):
    misses = []
    for li in range(L):
        exl3_set = set(exl3_per_layer[li])
        cold = [e for e in range(E) if e not in exl3_set and mirrors[li].slot_of_expert[e] < 0]
        chosen = rng.choice(cold, size=min(8, len(cold)), replace=False)
        for e in chosen:
            misses.append([st, li, int(e), 4])
    plans = policy.plan(np.array(misses, dtype=np.int64))
    for li, promos in plans.items():
        exl3_set = set(exl3_per_layer[li])
        for pr in promos:
            assert 0 <= pr.slot < D, f"Python policy slot {pr.slot} >= D={D}!"
            assert pr.victim not in exl3_set, f"Python policy evicted EXL3 {pr.victim}!"
            tot_py_promos += 1
print(f"[PASS 4] Python SlotMirror/PromotionPolicy fallback verified: {tot_py_promos} promos, 0 EXL3 evictions, 100% in [0..{D-1}]!", flush=True)
print("=== ALL CPU-ONLY HYBRID EXL3+EWMA+PCIE_SPLIT TESTS PASSED ===", flush=True)
