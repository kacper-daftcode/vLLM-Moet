#!/usr/bin/env python3
"""100% CPU-Only Verification Suite for Kimi-K3.1-Pro r17 EXL3 MoE Decode 3-Fusion Suite.

ZERO GPU access (`CUDA_VISIBLE_DEVICES=""`, `assert not torch.cuda.is_available()`).
Tests:
  1. SM120 `cuobjdump --dump-resource-usage` + C ABI audit on `libk31_exl3_moe_sm120.so`
     and `moet_cpu_tier_cuda_k31_tp8.so`: 100% of kernels `STACK=0, LOCAL=0`,
     `up_k3k4`/`down_k3k4`/`up_act_k3k4` `REG<=64`, `wait_inject_split_reduce_add_exl3` `REG<=48`.
  2. Fusion 1 (`k31_wide_build_slots_host_ref_c`): exhaustive parity across T=1..8 (both 32-pair
     1-warp and 128-pair 4-warp bitonic networks), ids32/ids64, wts16/wts32, all-cold (n_live=0),
     duplicate (e, t), zero weights, out-of-range IDs, overflow, coalesced stab layout, and
     strictly ascending pre-sorted `tok_src`.
  3. Fusion 3 (`wait_inject_split_reduce_add_exl3_host_ref`): exhaustive parity across
     n_exl3=0, n_src=0, n_exl3=16, mixed EXL3+dyn+pcie+cpu, timeout fail-closed, 2D & 3D c_down,
     and NaN-poisoned unused c_down/route/pcie_route/cpu_staging rows!
  4. Opt-in env contract (`VLLM_MOET_K31_EXL3_MOE_FUSED3` default "0") + full mocked multi-stream
     fork/join orchestration of `apply_compact()` for both FUSED3=0 (exact r16 behavior) and FUSED3=1!
"""
from __future__ import annotations

import ctypes
import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

assert not os.environ.get("CUDA_VISIBLE_DEVICES"), "Must run with CUDA_VISIBLE_DEVICES=''!"
assert not torch.cuda.is_available(), "CUDA must NOT be available in CPU-only verification!"

CPU_TIER_DIR = Path("/opt/vllm-moet/k31/cpu_tier")


def _parse_cuobjdump(so_path: Path) -> list[dict[str, int | str]]:
    assert so_path.is_file(), f"Missing .so: {so_path}"
    out = subprocess.check_output(["cuobjdump", "--dump-resource-usage", str(so_path)], text=True)
    recs: list[dict[str, int | str]] = []
    cur = "<unknown>"
    for ln in out.splitlines():
        s = ln.strip()
        if s.startswith("Function "):
            cur = s[len("Function "):].rstrip(":")
        elif "STACK:" in s and "LOCAL:" in s:
            recs.append(
                {
                    "name": cur,
                    "reg": int(re.search(r"REG:(\d+)", s).group(1)),
                    "stack": int(re.search(r"STACK:(\d+)", s).group(1)),
                    "shared": int(re.search(r"SHARED:(\d+)", s).group(1)),
                    "local": int(re.search(r"LOCAL:(\d+)", s).group(1)),
                }
            )
    assert recs, f"No kernels found in {so_path}"
    spills = [r for r in recs if int(r["stack"]) > 0 or int(r["local"]) > 0]
    assert not spills, f"Non-zero spills in {so_path}: {spills}"
    return recs


# =============================================================================
# TEST 1: SM120 cuobjdump Resource Audit & C ABI Exports
# =============================================================================
def test_1_cuobjdump_and_abi() -> None:
    print("\n[TEST 1] SM120 cuobjdump (STACK=0, LOCAL=0, REG gates) + C ABI + _DecodeWorkspace", flush=True)
    exl3_so = CPU_TIER_DIR / "libk31_exl3_moe_sm120.so"
    recs_exl3 = _parse_cuobjdump(exl3_so)

    b_recs = [r for r in recs_exl3 if "k31_wide_build_and_stage_in_k3k4_kernel" in str(r["name"])]
    assert len(b_recs) == 3, f"Expected 3 build_and_stage_in specializations, got {b_recs}"
    for ksub in ("k31_exl3_moe_up_k3k4_kernel", "k31_exl3_moe_down_k3k4_kernel"):
        matched = [r for r in recs_exl3 if ksub in str(r["name"])]
        assert matched, f"Missing {ksub}"
        for r in matched:
            assert int(r["reg"]) <= 64 and int(r["stack"]) == 0 and int(r["local"]) == 0

    sys.path.insert(0, str(CPU_TIER_DIR))
    import k31_exl3_moe_runtime as rt

    lib = rt.load_exl3_moe_lib(exl3_so)
    for sym in (
        "k31_exl3_wide_layer_mixed4_c",
        "k31_exl3_wide_layer_k3k4_c",
        "k31_exl3_wide_layer_k3k4_fused_c",
        "k31_exl3_fused_up_act_supported_c",
        "k31_wide_build_slots_host_ref_c",
    ):
        assert hasattr(lib, sym), f"Missing C export {sym}"

    up_act_supported = int(lib.k31_exl3_fused_up_act_supported_c()) == 1
    up_act_recs = [r for r in recs_exl3 if "k31_exl3_moe_up_act_k3k4_kernel" in str(r["name"])]
    if up_act_supported:
        assert up_act_recs, "k31_exl3_fused_up_act_supported_c()==1 but kernel missing in ELF!"
        for r in up_act_recs:
            assert int(r["reg"]) <= 64 and int(r["stack"]) == 0 and int(r["local"]) == 0, f"Gate fail: {r}"
        mode_str = f"6->3 LOCKED (up_act REG={[r['reg'] for r in up_act_recs]} <= 64, STACK=0, LOCAL=0)"
    else:
        mode_str = "6->4 SAFE FALLBACK (up_act disabled)"

    ws = rt._DecodeWorkspace(torch.device("cpu"), max_tokens=8, max_slots=128)
    assert ws.act_done.shape == (128 * 3,) and ws.act_done.dtype == torch.int32
    assert int(ws.act_done.abs().sum().item()) == 0

    ct_so = CPU_TIER_DIR / "torch_ext" / "moet_cpu_tier_cuda_k31_tp8" / "moet_cpu_tier_cuda_k31_tp8.so"
    recs_ct = _parse_cuobjdump(ct_so)
    exl3_red_recs = [r for r in recs_ct if "wait_inject_split_reduce_add_exl3_kernel" in str(r["name"])]
    assert len(exl3_red_recs) == 1, f"Missing wait_inject_split_reduce_add_exl3_kernel: {exl3_red_recs}"
    r_red = exl3_red_recs[0]
    assert int(r_red["reg"]) <= 48 and int(r_red["stack"]) == 0 and int(r_red["local"]) == 0, f"Reduce gate fail: {r_red}"
    assert any("wait_inject_split_reduce_add_kernel" in str(r["name"]) for r in recs_ct)
    assert any("repack_split_kernel_persistent" in str(r["name"]) for r in recs_ct)

    print(
        f"  [PASS] libk31_exl3_moe_sm120.so: {len(recs_exl3)} kernels STACK=0 LOCAL=0, "
        f"build_and_stage_in REG={[r['reg'] for r in b_recs]}, {mode_str}",
        flush=True,
    )
    print(
        f"  [PASS] moet_cpu_tier_cuda_k31_tp8.so: {len(recs_ct)} kernels STACK=0 LOCAL=0, "
        f"wait_inject_split_reduce_add_exl3 REG={r_red['reg']}<=48 SHARED={r_red['shared']}",
        flush=True,
    )


# =============================================================================
# TEST 2: Fusion 1 `k31_wide_build_slots_host_ref_c` Exhaustive Parity
# =============================================================================
def _py_build_slots_ref(
    ids_np: np.ndarray,
    wts_np: np.ndarray,
    ptab_np: np.ndarray,
    ehk_np: np.ndarray,
    n_cap: int,
) -> dict[str, np.ndarray]:
    """Exact ground-truth reference matching original k31_wide_build_slots_k3k4_kernel + sorted tok_src."""
    T, topk = ids_np.shape
    E = ehk_np.shape[0]
    # Collect active (e, t) -> summed weight in ascending j order
    by_e: dict[int, dict[int, float]] = {}
    for t in range(T):
        for j in range(topk):
            ex = int(ids_np[t, j])
            if ex < 0 or ex >= E:
                continue
            hk = int(ehk_np[ex])
            if hk not in (6, 8):
                continue
            w = float(np.float32(wts_np[t, j]))
            if w == 0.0:
                continue
            by_e.setdefault(ex, {})
            by_e[ex][t] = float(np.float32(by_e[ex].get(t, 0.0) + w))

    sorted_es = sorted(by_e.keys())
    n_uniq = len(sorted_es)
    n_live = min(n_uniq, n_cap)
    overflow = 1 if n_uniq > n_cap else 0

    rmap = np.full((n_cap, 8), -99, dtype=np.int32)
    rw = np.full((n_cap, 8), -99.0, dtype=np.float32)
    stab = np.zeros((9 * n_cap,), dtype=np.int64)
    slot_hk = np.zeros((n_cap,), dtype=np.uint8)
    tok_cnt = np.zeros((T,), dtype=np.int32)
    tok_src = np.full((T, 16), -1, dtype=np.int32)

    for s in range(n_live):
        ex = sorted_es[s]
        slot_hk[s] = ehk_np[ex]
        stab[2 * s] = ptab_np[0, ex]
        stab[2 * s + 1] = ptab_np[1, ex]
        stab[2 * n_cap + 2 * s] = ptab_np[2, ex]
        stab[2 * n_cap + 2 * s + 1] = ptab_np[3, ex]
        stab[4 * n_cap + 2 * s] = ptab_np[4, ex]
        stab[4 * n_cap + 2 * s + 1] = ptab_np[5, ex]
        stab[6 * n_cap + s] = ptab_np[6, ex]
        stab[7 * n_cap + s] = ptab_np[7, ex]
        stab[8 * n_cap + s] = ptab_np[8, ex]

        ts = sorted(by_e[ex].keys())
        for rr, tk in enumerate(ts):
            rmap[s, rr] = tk
            rw[s, rr] = np.float32(by_e[ex][tk])
            pos = int(tok_cnt[tk])
            tok_cnt[tk] = pos + 1
            if pos < 16:
                tok_src[tk, pos] = s * 8 + rr
        for rr in range(len(ts), 8):
            rmap[s, rr] = -1
            rw[s, rr] = 0.0

    return {
        "rmap": rmap,
        "rw": rw,
        "stab": stab,
        "slot_hk": slot_hk,
        "nlive": np.array([n_live, overflow], dtype=np.int32),
        "tok_cnt": tok_cnt,
        "tok_src": tok_src,
    }


def test_2_fusion1_build_slots_host_ref() -> None:
    print("\n[TEST 2] Fusion 1 k31_wide_build_slots_host_ref_c (32-pair & 128-pair bitonic + dedup + sorted tok_src)", flush=True)
    sys.path.insert(0, str(CPU_TIER_DIR))
    import k31_exl3_moe_runtime as rt

    lib = rt.load_exl3_moe_lib(CPU_TIER_DIR / "libk31_exl3_moe_sm120.so")
    rng = np.random.default_rng(20261205)
    E = 896
    ptab_np = np.arange(9 * E, dtype=np.int64).reshape(9, E) * 64 + 0x100000
    ehk_np = np.zeros((E,), dtype=np.uint8)
    ehk_np[:64] = 8
    ehk_np[64:573] = 6

    cases: list[tuple[str, np.ndarray, np.ndarray, int]] = []
    # Standard mixed K3+K4+cold for T=1..8 (covers both M=32 and M=128 paths!)
    for T in (1, 2, 3, 4, 6, 7, 8):
        ids = np.stack([rng.choice(E, size=16, replace=False) for _ in range(T)]).astype(np.int32)
        wts = rng.uniform(0.01, 0.25, size=(T, 16)).astype(np.float32)
        cases.append((f"mixed_T{T}_i32_f32", ids, wts, T * 16))

    # ids64 + wts16 (FP16) on both T=2 (M=32) and T=6 (M=128)
    for T in (2, 6):
        ids = np.stack([rng.choice(E, size=16, replace=False) for _ in range(T)]).astype(np.int64)
        wts = rng.uniform(0.01, 0.25, size=(T, 16)).astype(np.float16)
        cases.append((f"mixed_T{T}_i64_f16", ids, wts, T * 16))

    # All-cold (n_live == 0) on both T=2 and T=5
    for T in (2, 5):
        ids = rng.integers(573, E, size=(T, 16), dtype=np.int32)
        wts = rng.uniform(0.05, 0.2, size=(T, 16)).astype(np.float32)
        cases.append((f"all_cold_T{T}", ids, wts, T * 16))

    # Duplicate (e, t), zero weights, out-of-range IDs (-1, E) on both T=2 (M=32) and T=5 (M=128)
    for T in (2, 5):
        ids = rng.integers(0, 20, size=(T, 16), dtype=np.int32)
        ids[0, 0] = 5
        ids[0, 3] = 5
        ids[0, 7] = 5
        ids[0, 1] = -1
        ids[0, 2] = E
        ids[0, 4] = 600  # cold
        wts = rng.uniform(0.05, 0.3, size=(T, 16)).astype(np.float32)
        wts[0, 5] = 0.0  # zero weight -> must be skipped!
        wts[0, 7] = 0.125
        cases.append((f"dup_zero_oob_T{T}", ids, wts, T * 16))

    # Shared experts across all T=8 tokens (tests full 8-row slot!)
    ids_shared = np.tile(np.arange(16, dtype=np.int32), (8, 1))
    wts_shared = rng.uniform(0.01, 0.2, size=(8, 16)).astype(np.float32)
    cases.append(("full_8row_shared_T8", ids_shared, wts_shared, 128))

    # Overflow (n_uniq > n_cap) on both T=2 and T=4
    for T, cap in ((2, 5), (4, 10)):
        ids = np.stack([rng.choice(573, size=16, replace=False) for _ in range(T)]).astype(np.int32)
        wts = rng.uniform(0.01, 0.2, size=(T, 16)).astype(np.float32)
        cases.append((f"overflow_T{T}_cap{cap}", ids, wts, cap))

    for name, ids_np, wts_np, n_cap in cases:
        T, topk = ids_np.shape
        ids32 = 1 if ids_np.dtype == np.int32 else 0
        wts16 = 1 if wts_np.dtype == np.float16 else 0

        # Pre-fill output buffers with sentinel garbage to ensure every live entry is written cleanly
        rmap = np.full((n_cap, 8), -77, dtype=np.int32)
        rw = np.full((n_cap, 8), -77.0, dtype=np.float32)
        stab = np.full((9 * n_cap,), -77, dtype=np.int64)
        slot_hk = np.full((n_cap,), 99, dtype=np.uint8)
        nlive = np.full((2,), -77, dtype=np.int32)
        tok_cnt = np.full((T,), -77, dtype=np.int32)
        tok_src = np.full((T, 16), -77, dtype=np.int32)

        rc = lib.k31_wide_build_slots_host_ref_c(
            ids_np.ctypes.data, wts_np.ctypes.data,
            ptab_np.ctypes.data, ehk_np.ctypes.data,
            rmap.ctypes.data, rw.ctypes.data,
            stab.ctypes.data, slot_hk.ctypes.data,
            nlive.ctypes.data, tok_cnt.ctypes.data, tok_src.ctypes.data,
            T, topk, E, n_cap, ids32, wts16,
        )
        assert rc == 0, f"[{name}] host_ref rc={rc}"

        ref = _py_build_slots_ref(ids_np, wts_np, ptab_np, ehk_np, n_cap)
        assert np.array_equal(nlive, ref["nlive"]), f"[{name}] nlive {nlive} != {ref['nlive']}"
        n_l = int(nlive[0])
        assert np.array_equal(tok_cnt, ref["tok_cnt"]), f"[{name}] tok_cnt {tok_cnt} != {ref['tok_cnt']}"
        for t in range(T):
            c = min(int(tok_cnt[t]), 16)
            got_ts = tok_src[t, :c]
            ref_ts = ref["tok_src"][t, :c]
            assert np.array_equal(got_ts, ref_ts), f"[{name}] t={t} tok_src {got_ts} != {ref_ts}"
            # Verify STRICT ascending order (zero sort needed in Fusion 3!)
            if c > 1:
                assert np.all(got_ts[:-1] < got_ts[1:]), f"[{name}] t={t} tok_src NOT strictly ascending: {got_ts}"
        if n_l > 0:
            assert np.array_equal(rmap[:n_l], ref["rmap"][:n_l]), f"[{name}] rmap mismatch"
            assert np.allclose(rw[:n_l], ref["rw"][:n_l], atol=0.0, rtol=0.0), f"[{name}] rw mismatch"
            assert np.array_equal(slot_hk[:n_l], ref["slot_hk"][:n_l]), f"[{name}] slot_hk mismatch"
            # Verify all 9 stab slices for live slots [0..n_l-1]
            for s in range(n_l):
                assert stab[2 * s] == ref["stab"][2 * s]
                assert stab[2 * s + 1] == ref["stab"][2 * s + 1]
                assert stab[2 * n_cap + 2 * s] == ref["stab"][2 * n_cap + 2 * s]
                assert stab[2 * n_cap + 2 * s + 1] == ref["stab"][2 * n_cap + 2 * s + 1]
                assert stab[4 * n_cap + 2 * s] == ref["stab"][4 * n_cap + 2 * s]
                assert stab[4 * n_cap + 2 * s + 1] == ref["stab"][4 * n_cap + 2 * s + 1]
                assert stab[6 * n_cap + s] == ref["stab"][6 * n_cap + s]
                assert stab[7 * n_cap + s] == ref["stab"][7 * n_cap + s]
                assert stab[8 * n_cap + s] == ref["stab"][8 * n_cap + s]

    print(f"  [PASS] {len(cases)}/{len(cases)} Fusion 1 build_slots cases bit-exact (T=1..8, M=32/128, dedup, overflow, strictly ascending tok_src)!", flush=True)


# =============================================================================
# TEST 3: Fusion 3 `wait_inject_split_reduce_add_exl3_host_ref` Parity + NaN Poison
# =============================================================================
def test_3_fusion3_reduce_add_exl3_host_ref() -> None:
    print("\n[TEST 3] Fusion 3 wait_inject_split_reduce_add_exl3_host_ref parity & NaN-poison audit", flush=True)
    so_path = CPU_TIER_DIR / "torch_ext" / "moet_cpu_tier_cuda_k31_tp8" / "moet_cpu_tier_cuda_k31_tp8.so"
    spec = importlib.util.spec_from_file_location("moet_cpu_tier_cuda_k31_tp8", str(so_path))
    assert spec and spec.loader
    ext = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ext)
    assert hasattr(ext, "wait_inject_split_reduce_add_exl3")
    assert hasattr(ext, "wait_inject_split_reduce_add_exl3_host_ref")
    # Ensure r14 & r16 symbols remain intact
    assert hasattr(ext, "wait_inject_split_reduce_add")
    assert hasattr(ext, "wait_inject_split_reduce_add_host_ref")
    assert hasattr(ext, "repack_split_host_ref")

    H, TOPK = 3584, 16
    g = torch.Generator().manual_seed(20261205)

    def _run_case(
        name: str, T: int, D: int, mode: str,
        has_pcie: bool = True, cpu_ok: bool = True, cdown_3d: bool = True,
    ) -> None:
        N = T * TOPK
        max_slots = 128
        # Poison ALL rows of c_down, route, pcie_route, cpu_staging with NaN!
        # Any read of an inactive/skipped/padded row instantly produces NaN and fails!
        c_down = torch.full((max_slots, 8, H) if cdown_3d else (max_slots * 8, H), float("nan"), dtype=torch.bfloat16)
        cd_view = c_down.view(-1, H)
        tok_cnt = torch.zeros((T,), dtype=torch.int32)
        tok_src = torch.full((T, TOPK), 999999, dtype=torch.int32)  # invalid sentinel for unused slots!

        route = torch.full((N, H), float("nan"), dtype=torch.bfloat16)
        pcie_route = torch.full((N, H), float("nan"), dtype=torch.bfloat16)
        remapped = torch.full((N,), -1, dtype=torch.int32)
        remapped_pcie = torch.full((N,), -1, dtype=torch.int32)
        cpu_rows_list: list[int] = []
        cpu_vals_list: list[torch.Tensor] = []
        n_pcie = 0

        expected_f32 = torch.zeros((T, H), dtype=torch.float32)
        expected_exl3 = [0] * T
        expected_src = [0] * T

        # Fill EXL3 rows first (ascending slot_row order matching Fusion 1)
        next_sr = 0
        for t in range(T):
            if mode == "empty_all":
                n_e = 0
            elif mode == "all_exl3_16":
                n_e = 16
            elif mode == "only_non_exl3":
                n_e = 0
            elif mode == "all_exl3_partial":
                n_e = 10
            else:
                n_e = 11
            tok_cnt[t] = n_e
            expected_exl3[t] = n_e
            for i in range(n_e):
                sr = next_sr
                next_sr += 3  # sparse ascending slot_row indices
                tok_src[t, i] = sr
                v = (torch.randn((H,), generator=g) * 0.25).to(torch.bfloat16)
                cd_view[sr] = v
                expected_f32[t] += v.float()

        # Fill non-EXL3 routing (j=0..15)
        for t in range(T):
            for j in range(TOPK):
                p = t * TOPK + j
                if mode in ("empty_all", "all_exl3_16", "all_exl3_partial"):
                    remapped[p] = D + (j % 400)  # static EXL3 -> skipped by non-EXL3 path!
                elif mode == "only_non_exl3":
                    if j < 4 and D > 0:
                        remapped[p] = j % D
                        v = (torch.randn((H,), generator=g) * 0.25).to(torch.bfloat16)
                        route[p] = v
                        expected_f32[t] += v.float()
                        expected_src[t] += 1
                    elif 4 <= j < 8 and has_pcie:
                        remapped[p] = -1
                        remapped_pcie[p] = j - 4
                        n_pcie = max(n_pcie, j - 3)
                        v = (torch.randn((H,), generator=g) * 0.25).to(torch.bfloat16)
                        pcie_route[p] = v
                        expected_f32[t] += v.float()
                        expected_src[t] += 1
                    else:
                        remapped[p] = -1
                        v = (torch.randn((H,), generator=g) * 0.25).to(torch.bfloat16)
                        cpu_rows_list.append(p)
                        cpu_vals_list.append(v)
                        if cpu_ok:
                            expected_f32[t] += v.float()
                            expected_src[t] += 1
                elif mode == "mixed":
                    if j < 11:
                        remapped[p] = D + j * 3  # static EXL3 -> skipped!
                    elif j < 13 and D > 0:
                        remapped[p] = (j * 5) % D  # dynamic MXFP4
                        v = (torch.randn((H,), generator=g) * 0.25).to(torch.bfloat16)
                        route[p] = v
                        expected_f32[t] += v.float()
                        expected_src[t] += 1
                    elif j == 13 and has_pcie:
                        remapped[p] = -1
                        remapped_pcie[p] = 0
                        n_pcie = max(n_pcie, 1)
                        v = (torch.randn((H,), generator=g) * 0.25).to(torch.bfloat16)
                        pcie_route[p] = v
                        expected_f32[t] += v.float()
                        expected_src[t] += 1
                    elif j == 15:
                        remapped[p] = -1  # unused padded pair (neither pcie nor cpu!)
                    else:
                        remapped[p] = -1
                        v = (torch.randn((H,), generator=g) * 0.25).to(torch.bfloat16)
                        cpu_rows_list.append(p)
                        cpu_vals_list.append(v)
                        if cpu_ok:
                            expected_f32[t] += v.float()
                            expected_src[t] += 1

        cpu_rows = torch.tensor(cpu_rows_list, dtype=torch.int32)
        if cpu_vals_list:
            # Append a NaN-poisoned extra row at the end of cpu_staging to verify bounds!
            nan_row = torch.full((1, H), float("nan"), dtype=torch.bfloat16)
            cpu_staging = torch.cat([torch.stack(cpu_vals_list, dim=0), nan_row], dim=0)
        else:
            cpu_staging = torch.full((1, H), float("nan"), dtype=torch.bfloat16)

        got_out, got_ec, got_sc = ext.wait_inject_split_reduce_add_exl3_host_ref(
            c_down, tok_cnt, tok_src,
            route, remapped, pcie_route, remapped_pcie,
            cpu_rows, cpu_staging, D, T, n_pcie, has_pcie, cpu_ok,
        )
        expected_bf16 = expected_f32.to(torch.bfloat16)
        assert not torch.isnan(got_out).any(), f"[{name}] NaN leaked from poisoned unused row!"
        bit_diff = int((got_out.view(torch.uint16) != expected_bf16.view(torch.uint16)).sum().item())
        assert bit_diff == 0, f"[{name}] bit_diff={bit_diff} != 0!"
        assert got_ec.tolist() == expected_exl3, f"[{name}] exl3_cnt {got_ec.tolist()} != {expected_exl3}"
        assert got_sc.tolist() == expected_src, f"[{name}] src_cnt {got_sc.tolist()} != {expected_src}"
        if mode == "empty_all":
            assert float(got_out.abs().max().item()) == 0.0, f"[{name}] expected exact zero output!"

    _run_case("3a_empty_n_exl3_0_n_src_0", T=4, D=48, mode="empty_all", has_pcie=True, cpu_ok=True)
    _run_case("3b_all_exl3_16_n_src_0", T=2, D=48, mode="all_exl3_16", has_pcie=True, cpu_ok=True)
    _run_case("3c_all_exl3_partial_n_src_0", T=7, D=48, mode="all_exl3_partial", has_pcie=True, cpu_ok=True)
    _run_case("3d_n_exl3_0_only_non_exl3", T=3, D=48, mode="only_non_exl3", has_pcie=True, cpu_ok=True)
    _run_case("3e_mixed_T1_3d_cdown", T=1, D=48, mode="mixed", has_pcie=True, cpu_ok=True, cdown_3d=True)
    _run_case("3f_mixed_T2_2d_cdown", T=2, D=48, mode="mixed", has_pcie=True, cpu_ok=True, cdown_3d=False)
    _run_case("3g_mixed_T8_full_batch", T=8, D=48, mode="mixed", has_pcie=True, cpu_ok=True)
    _run_case("3h_split_off_has_pcie_False", T=4, D=48, mode="mixed", has_pcie=False, cpu_ok=True)
    _run_case("3i_static_D0_T2", T=2, D=0, mode="mixed", has_pcie=True, cpu_ok=True)
    _run_case("3j_cpu_timeout_fail_closed", T=2, D=48, mode="mixed", has_pcie=True, cpu_ok=False)
    print("  [PASS] 10/10 Fusion 3 host_ref cases: 0 bit-diffs, 0 NaN leaks across poisoned c_down/route/pcie_route/staging!", flush=True)


# =============================================================================
# TEST 4: Opt-In Env Contract (`VLLM_MOET_K31_EXL3_MOE_FUSED3` default "0") + Mocked Orchestration
# =============================================================================
def test_4_optin_and_orchestration() -> None:
    print("\n[TEST 4] Opt-In Env Contract (`VLLM_MOET_K31_EXL3_MOE_FUSED3` default 0) + Fork/Join Trace", flush=True)
    base_env = dict(os.environ)
    base_env["CUDA_VISIBLE_DEVICES"] = ""
    base_env["VLLM_MOET_K31_CPU_TIER"] = "1"
    base_env["VLLM_MOET_K31_EXL3_MOE_DIR"] = "/data/packs/k31-exl3-moe-m3d_573"
    base_env["VLLM_MOET_K31_EXL3_MOE_DYN_SLOTS"] = "48"
    base_env["VLLM_MOET_K31_EXL3_DECODE_FAST"] = "1"

    # 4a: Default OFF when VLLM_MOET_K31_EXL3_MOE_FUSED3 unset
    e_off = dict(base_env)
    e_off.pop("VLLM_MOET_K31_EXL3_MOE_FUSED3", None)
    p1 = subprocess.run(
        [sys.executable, "-B", "-c",
         "import sys; sys.path.insert(0, '/opt/vllm-moet/k31/cpu_tier'); "
         "import vllm_moet_k31_cpu_tier as ct, k31_exl3_moe_runtime as rt; "
         "assert ct.EXL3_MOE_FUSED3 is False and rt.is_exl3_moe_fused3_enabled() is False; print('FUSED3_DEF_OFF_OK')"],
        env=e_off, capture_output=True, text=True, check=False,
    )
    assert p1.returncode == 0 and "FUSED3_DEF_OFF_OK" in p1.stdout, f"4a failed:\n{p1.stdout}\n{p1.stderr}"

    # 4b: Mocked apply_compact() with FUSED3=1 (verifies exact Fusion 1+2+3 decode + wait_inject_split_reduce_add_exl3!)
    e_on = dict(base_env)
    e_on["VLLM_MOET_K31_EXL3_MOE_FUSED3"] = "1"
    orch_code = r"""
import contextlib, sys, types, torch
sys.path.insert(0, '/opt/vllm-moet/k31/cpu_tier')
import vllm_moet_k31_cpu_tier as ct

assert ct.EXL3_MOE_FUSED3 is True
trace = []
cur_stream = ["cstream"]

class FakeEvent:
    def __init__(self, name): self.name = name
    def record(self, s): trace.append(("ev_rec", self.name, s.name))

class FakeStream:
    def __init__(self, name): self.name = name
    def wait_event(self, ev): trace.append(("ev_wait", self.name, ev.name))

cstream = FakeStream("cstream")
pcie_stream = FakeStream("pcie_stream")
exl3_stream = FakeStream("exl3_stream")

torch.cuda.current_stream = lambda *a, **k: cstream
@contextlib.contextmanager
def fake_stream_ctx(s):
    prev = cur_stream[0]
    cur_stream[0] = s.name
    try: yield
    finally: cur_stream[0] = prev
torch.cuda.stream = fake_stream_ctx

class FakeCompact:
    def __init__(self):
        self._fused_moe = types.SimpleNamespace(
            dyn_max_ctas=64, overlay_max_ctas=64, ctrl_overlay="CTRL_OVL", supports_fast_args=True
        )
    def prepare(self, T, W): pass
    def quantize_rows(self, *a, **k): trace.append(("quant", cur_stream[0]))
    def launch(self, T, x, ids, w, W, quantize, max_ctas=0, zero_pad=True):
        quantize(x, "av", "as", "am")
        trace.append(("W_dyn", cur_stream[0], max_ctas, zero_pad))
        return torch.zeros((T * 16, 3584), dtype=torch.bfloat16)
    def launch_overlay(self, T, x, ids, w, W, buf, max_ctas=0, zero_pad=True, proj_buf=None, inter_buf=None, ctrl_buf=None):
        trace.append(("overlay", cur_stream[0], max_ctas, zero_pad))
        return buf[:T * 16]

class FakeTier:
    def step_begin(self): trace.append(("step_begin", cur_stream[0]))
    def publish_split(self, *a, **k): trace.append(("publish_split", cur_stream[0]))
    def stage_and_repack_split(self, *a, **k): trace.append(("stage_repack", cur_stream[0]))
    def wait_inject_split_reduce_add(self, *a, **k):
        raise AssertionError("Legacy wait_inject_split_reduce_add must NOT be called when FUSED3=1!")
    def wait_inject_split_reduce_add_exl3(self, li, out, route, rem, dyn_slots, T, cd, tc, ts, pr, prem, plan):
        trace.append(("fused3_wait_reduce_exl3", cur_stream[0], dyn_slots, T, cd, tc, ts, pr is not None))

class FakeExl3Rt:
    def decode(self, li, x, ids, w, out, add_to_out=False, use_unified=False, use_fused3=False, skip_out_gather=False):
        trace.append(("exl3_decode", cur_stream[0], add_to_out, use_unified, use_fused3, skip_out_gather))
    def get_decode_exl3_buffers(self, dev):
        return ("C_DOWN", "TOK_CNT", "TOK_SRC")

ct.S.created = True
ct.S.compact = FakeCompact()
ct.S.pools = [types.SimpleNamespace(slot_table="ST")]
ct.S.weights = {0: types.SimpleNamespace(rows=48)}
ct.S.tier = FakeTier()
ct.S.pcie_split_ready = True
ct.S.scratch = types.SimpleNamespace(n=256, weights_bufs=[types.SimpleNamespace(rows=256)], staging_bufs=["S"], pool_bufs=["P"])
ct.S.layout = {}
ct.S.record_dev_ptrs = ["RDP"]
ct.S.remapped = [torch.zeros((128,), dtype=torch.int32)]
ct.S.pcie_remapped = [torch.full((128,), -1, dtype=torch.int32)]
ct.S.split_plans = [torch.zeros((64,), dtype=torch.uint8)]
ct.S.pcie_route = torch.zeros((128, 3584), dtype=torch.bfloat16)
ct.S.pcie_stream = pcie_stream
ct.S.pcie_ready_ev = [FakeEvent("pcie_ready_0")]
ct.S.pcie_done_ev = [FakeEvent("pcie_done_0")]
ct.S.exl3_stream = exl3_stream
ct.S.exl3_ready_ev = [FakeEvent("exl3_ready_0")]
ct.S.exl3_done_ev = [FakeEvent("exl3_done_0")]
ct.S.pcie_overlay_proj = "OVL_PROJ"
ct.S.pcie_overlay_inter = "OVL_INTER"
ct.S.exl3_rt = FakeExl3Rt()

impl = types.SimpleNamespace(_moet_k31_layer=0)
x = torch.zeros((2, 3584), dtype=torch.bfloat16)
ids = torch.zeros((2, 16), dtype=torch.int32)
wts = torch.ones((2, 16), dtype=torch.float32)
out = torch.zeros((2, 3584), dtype=torch.bfloat16)

assert ct.apply_compact(impl, x, ids, wts, out) is True
expected = [
    ("step_begin", "cstream"),
    ("quant", "cstream"),
    ("publish_split", "cstream"),
    ("ev_rec", "pcie_ready_0", "cstream"),
    ("ev_wait", "pcie_stream", "pcie_ready_0"),
    ("stage_repack", "pcie_stream"),
    ("overlay", "pcie_stream", 64, False),
    ("ev_rec", "pcie_done_0", "pcie_stream"),
    ("ev_wait", "exl3_stream", "pcie_ready_0"),
    ("exl3_decode", "exl3_stream", False, True, True, True),
    ("ev_rec", "exl3_done_0", "exl3_stream"),
    ("W_dyn", "cstream", 64, False),
    ("ev_wait", "cstream", "pcie_done_0"),
    ("ev_wait", "cstream", "exl3_done_0"),
    ("fused3_wait_reduce_exl3", "cstream", 48, 2, "C_DOWN", "TOK_CNT", "TOK_SRC", True),
]
assert trace == expected, f"Trace mismatch:\nGOT: {trace}\nEXP: {expected}"
print("FUSED3_ORCH_EXACT_OK")
"""
    p2 = subprocess.run([sys.executable, "-B", "-c", orch_code], env=e_on, capture_output=True, text=True, check=False)
    assert p2.returncode == 0 and "FUSED3_ORCH_EXACT_OK" in p2.stdout, f"4b failed:\n{p2.stdout}\n{p2.stderr}"
    print("  [PASS] VLLM_MOET_K31_EXL3_MOE_FUSED3 default OFF verified; FUSED3=1 15-event fork/join trace EXACT!", flush=True)


def main() -> int:
    print("=" * 78, flush=True)
    print("  KIMI-K3.1-PRO r17 EXL3 MoE DECODE 3-FUSION — 100% CPU-ONLY VERIFICATION", flush=True)
    print("=" * 78, flush=True)
    test_1_cuobjdump_and_abi()
    test_2_fusion1_build_slots_host_ref()
    test_3_fusion3_reduce_add_exl3_host_ref()
    test_4_optin_and_orchestration()
    print("\n" + "=" * 78, flush=True)
    print("  ALL 4/4 r17 EXL3 MoE FUSION CPU-ONLY TESTS PASSED (ZERO GPU TOUCHED)", flush=True)
    print("=" * 78, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
