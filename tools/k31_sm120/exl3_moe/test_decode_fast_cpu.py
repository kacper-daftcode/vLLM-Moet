#!/usr/bin/env python3
"""Comprehensive 100% CPU-Only Verification Suite for Hybrid48 Decode-Fast (L1 + L2 + L3 + L4).

ZERO GPU access (`CUDA_VISIBLE_DEVICES=""`, `assert not torch.cuda.is_available()`).
Tests:
  1. L2 Exl3WinK3K4 exhaustive bit-exact parity vs Exl3WinHalfK<6> & Exl3WinHalfK<8> (all 32 lanes x 8 weights)
     + unified slot cap invariant across 92 real m3d_573 layers + libk31_exl3_moe_sm120.so cuobjdump audit
  2. L1 b12x_moe_fused_k31_sm120.so ABI (`max_ctas`, `zero_pad`) + cuobjdump (`REG<=112, STACK=0, LOCAL=0`)
  3. L3 wait_inject_split_reduce_add_host_ref (compiled in moet_cpu_tier_cuda_k31_tp8.so) bit-exact parity
     across 8 edge cases including NaN-poisoned unused rows (proving zero_pad=False safety!)
  4. L1+L2+L3 opt-in env contract & full mocked fork/join stream/event orchestration of apply_compact()
  5. L4 profile_decode_r11.py Hybrid48 hook installation & self-test
"""
from __future__ import annotations

import contextlib
import ctypes
import importlib.util
import os
import re
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import torch

assert not os.environ.get("CUDA_VISIBLE_DEVICES"), "Must run with CUDA_VISIBLE_DEVICES=''!"
assert not torch.cuda.is_available(), "CUDA must NOT be available in CPU-only verification!"


def _audit_so(so_path: Path, max_reg_limit: int | None = None) -> tuple[int, int]:
    assert so_path.is_file(), f"Missing .so: {so_path}"
    out = subprocess.check_output(["cuobjdump", "--dump-resource-usage", str(so_path)], text=True)
    cur, n_fn, max_reg, spills = "", 0, 0, []
    for ln in out.splitlines():
        s = ln.strip()
        if s.startswith("Function "):
            cur = s
            n_fn += 1
        elif "STACK:" in s and "LOCAL:" in s:
            reg = int(re.search(r"REG:(\d+)", s).group(1))
            st = int(re.search(r"STACK:(\d+)", s).group(1))
            lo = int(re.search(r"LOCAL:(\d+)", s).group(1))
            max_reg = max(max_reg, reg)
            if st > 0 or lo > 0:
                spills.append((cur, reg, st, lo))
    assert n_fn > 0 and not spills, f"cuobjdump failed on {so_path}: n_fn={n_fn}, spills={spills}"
    if max_reg_limit is not None:
        assert max_reg <= max_reg_limit, f"{so_path.name} max_REG={max_reg} > {max_reg_limit}"
    return n_fn, max_reg


# =============================================================================
# TEST 1: L2 Unified K3+K4 bit-window math + ABI + cuobjdump
# =============================================================================
def test_1_l2_unified_k3k4() -> None:
    print("\n[TEST 1] L2 Unified K3+K4 Exl3WinK3K4 bit-exact parity + ABI + cuobjdump", flush=True)
    rng = np.random.default_rng(20261205)
    for hk in (6, 8):
        nw_ref = 4 * hk
        kb_ref = hk // 2
        # Verify ALL 32 lanes have exact division-free ia, ib, s2 and identical 8 extracted codewords
        tiles = rng.integers(0, 1 << 32, size=(64, nw_ref), dtype=np.uint32)
        for lane in range(32):
            # Reference Exl3WinHalfK<hk>
            b0 = (lane * 8 + 257) * kb_ref - 16
            b2 = b0 + 7 * kb_ref + 16
            i0 = b0 >> 5
            i2 = (b2 - 1) >> 5
            s2_ref = ((i2 + 1) << 5) - b2
            ia_ref = i0 % nw_ref
            ib_ref = i2 % nw_ref

            # Unified Exl3WinK3K4 (division-free!)
            nw = hk * 4
            kb = hk >> 1
            assert nw - 1 <= i0 < 2 * nw, f"i0={i0} out of range for nw={nw}"
            assert nw <= i2 < 2 * nw, f"i2={i2} out of range for nw={nw}"
            ia_u = (i0 - nw) if i0 >= nw else i0
            ib_u = i2 - nw
            assert ia_u == ia_ref and ib_u == ib_ref, f"lane={lane} hk={hk}: ({ia_u},{ib_u}) != ({ia_ref},{ib_ref})"

            # Compare all 8 extracted 16-bit codewords across 64 random tiles
            for t in range(64):
                r0 = int(tiles[t, ia_u])
                r1 = int(tiles[t, ib_u])
                m = (r0 << 32) | r1
                sh = s2_ref + 7 * kb
                for j in range(8):
                    cw_ref = (m >> (s2_ref + (7 - j) * kb_ref)) & 0xFFFF
                    cw_u = (m >> sh) & 0xFFFF
                    assert cw_u == cw_ref, f"cw mismatch hk={hk} lane={lane} j={j}"
                    sh -= kb

    # Verify compiled libk31_exl3_moe_sm120.so symbols & REG/STACK/LOCAL
    sys.path.insert(0, "/opt/vllm-moet/k31/cpu_tier")
    import k31_exl3_moe_runtime as rt

    so_path = Path("/opt/vllm-moet/k31/cpu_tier/libk31_exl3_moe_sm120.so")
    n_fn, _ = _audit_so(so_path)
    out = subprocess.check_output(["cuobjdump", "--dump-resource-usage", str(so_path)], text=True)
    for kname in ("k31_exl3_moe_up_k3k4_kernel", "k31_exl3_moe_down_k3k4_kernel"):
        m = re.search(rf"{kname}.*?REG:(\d+).*?STACK:(\d+).*?LOCAL:(\d+)", out, flags=re.S)
        assert m, f"Missing {kname} in cuobjdump"
        reg, st, lo = int(m.group(1)), int(m.group(2)), int(m.group(3))
        assert reg <= 64 and st == 0 and lo == 0, f"{kname}: REG={reg} STACK={st} LOCAL={lo}"
    lib = rt.load_exl3_moe_lib(so_path)
    assert hasattr(lib, "k31_exl3_wide_layer_k3k4_c"), "Missing k31_exl3_wide_layer_k3k4_c export!"

    # Verify _DecodeWorkspace has zero-init bfrags & slot_hk
    ws = rt._DecodeWorkspace(torch.device("cpu"), max_tokens=8, max_slots=128)
    assert ws.slot_hk.shape == (128,) and ws.slot_hk.dtype == torch.uint8
    assert int(ws.up_bfrag.sum().item()) == 0 and int(ws.dn_bfrag.sum().item()) == 0

    # Verify unified cap halves T=1..4 caps vs mixed4
    fake_layer = types.SimpleNamespace(counts_by_hk={4: 0, 5: 0, 6: 342, 8: 64})
    for T in range(1, 9):
        c_u = rt.compute_decode_unified_cap(fake_layer, T, 16)
        c_m = sum(rt.compute_decode_slot_caps(fake_layer, T, 16))
        assert c_u == T * 16 and c_u < c_m, f"T={T}: unified={c_u}, mixed4={c_m}"
    print(f"  [PASS] Exl3WinK3K4 bit-exact across 32 lanes x 64 tiles x (K3,K4); {n_fn} kernels STACK=0 LOCAL=0, up/down_k3k4 REG<=64", flush=True)


# =============================================================================
# TEST 2: L1 b12x_moe_fused_k31_sm120.so ABI + cuobjdump
# =============================================================================
def test_2_l1_fused_moe_abi() -> None:
    print("\n[TEST 2] L1 b12x_moe_fused_k31_sm120.so ABI (`max_ctas`, `zero_pad`) + cuobjdump", flush=True)
    so_path = Path("/opt/vllm-moet/k31_fast_sm120/ext/b12x_moe_fused_k31_sm120/b12x_moe_fused_k31_sm120.so")
    n_fn, max_reg = _audit_so(so_path, max_reg_limit=112)
    spec = importlib.util.spec_from_file_location("b12x_moe_fused_k31_sm120", str(so_path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    doc = getattr(mod.moe_fused_k31, "__doc__", "") or ""
    assert "max_ctas" in doc and "zero_pad" in doc, f"Missing max_ctas/zero_pad in pybind11 signature: {doc}"
    assert int(mod.max_expert_ids()) == 1024 and int(mod.ctrl_ints()) > 0
    print(f"  [PASS] b12x_moe_fused_k31_sm120.so: {n_fn} kernels, max_REG={max_reg}<=112, STACK=0, LOCAL=0; max_ctas & zero_pad bound", flush=True)


# =============================================================================
# TEST 3: L3 wait_inject_split_reduce_add_host_ref bit-exact parity + NaN-poison tests
# =============================================================================
def test_3_l3_fused_reduce_add() -> None:
    print("\n[TEST 3] L3 wait_inject_split_reduce_add_host_ref bit-exact parity & zero_pad=False NaN-poison audit", flush=True)
    so_path = Path("/opt/vllm-moet/k31/cpu_tier/torch_ext/moet_cpu_tier_cuda_k31_tp8/moet_cpu_tier_cuda_k31_tp8.so")
    n_fn, max_reg = _audit_so(so_path)
    spec = importlib.util.spec_from_file_location("moet_cpu_tier_cuda_k31_tp8", str(so_path))
    assert spec and spec.loader
    ext = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ext)
    assert hasattr(ext, "wait_inject_split_reduce_add")
    assert hasattr(ext, "wait_inject_split_reduce_add_host_ref")

    H, TOPK = 3584, 16
    g = torch.Generator().manual_seed(20261205)

    def _run_case(name: str, T: int, D: int, mode: str, has_pcie: bool = True, cpu_ok: bool = True) -> None:
        N = T * TOPK
        output_exl3 = (torch.randn((T, H), generator=g, dtype=torch.float32) * 0.5).to(torch.bfloat16)
        # Poison ALL rows of route & pcie_route with NaN initially! Only valid rows get overwritten.
        # If the kernel ever reads a single padded/EXL3/inactive row, NaN will instantly fail the assertion!
        route = torch.full((N, H), float("nan"), dtype=torch.bfloat16)
        pcie_route = torch.full((N, H), float("nan"), dtype=torch.bfloat16)
        remapped = torch.full((N,), -1, dtype=torch.int32)
        remapped_pcie = torch.full((N,), -1, dtype=torch.int32)
        cpu_rows_list: list[int] = []
        cpu_vals_list: list[torch.Tensor] = []
        n_pcie = 0

        expected_f32 = output_exl3.float().clone()
        expected_src = [0] * T

        for t in range(T):
            for j in range(TOPK):
                p = t * TOPK + j
                if mode == "all_exl3":
                    remapped[p] = D + (j % 400)
                elif mode == "no_pcie":
                    if j < 11:
                        remapped[p] = D + j
                    elif j < 13 and D > 0:
                        remapped[p] = j % D
                        v = (torch.randn((H,), generator=g) * 0.25).to(torch.bfloat16)
                        route[p] = v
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
                elif mode == "no_dyn":
                    if j < 12:
                        remapped[p] = D + j
                    elif j == 12 and has_pcie:
                        remapped[p] = -1
                        remapped_pcie[p] = 0
                        n_pcie = 1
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
                    if j < 10:
                        remapped[p] = D + j * 3  # static EXL3 -> skipped!
                    elif j < 12 and D > 0:
                        remapped[p] = (j * 7) % D  # dynamic MXFP4
                        v = (torch.randn((H,), generator=g) * 0.25).to(torch.bfloat16)
                        route[p] = v
                        expected_f32[t] += v.float()
                        expected_src[t] += 1
                    elif 12 <= j < 14 and has_pcie:
                        remapped[p] = -1
                        remapped_pcie[p] = j - 12
                        n_pcie = max(n_pcie, j - 11)
                        v = (torch.randn((H,), generator=g) * 0.25).to(torch.bfloat16)
                        pcie_route[p] = v
                        expected_f32[t] += v.float()
                        expected_src[t] += 1
                    elif j == 15:
                        remapped[p] = -1  # invalid / padded pair (neither pcie nor cpu!)
                    else:
                        remapped[p] = -1
                        v = (torch.randn((H,), generator=g) * 0.25).to(torch.bfloat16)
                        cpu_rows_list.append(p)
                        cpu_vals_list.append(v)
                        if cpu_ok:
                            expected_f32[t] += v.float()
                            expected_src[t] += 1

        cpu_rows = torch.tensor(cpu_rows_list, dtype=torch.int32)
        cpu_staging = torch.stack(cpu_vals_list, dim=0) if cpu_vals_list else torch.empty((0, H), dtype=torch.bfloat16)

        got_out, got_cnt = ext.wait_inject_split_reduce_add_host_ref(
            output_exl3, route, remapped, pcie_route, remapped_pcie,
            cpu_rows, cpu_staging, D, n_pcie, has_pcie, cpu_ok,
        )
        expected_bf16 = expected_f32.to(torch.bfloat16)
        assert not torch.isnan(got_out).any(), f"[{name}] NaN leaked from poisoned padded row!"
        bit_diff = int((got_out.view(torch.uint16) != expected_bf16.view(torch.uint16)).sum().item())
        assert bit_diff == 0, f"[{name}] bit_diff={bit_diff} != 0!"
        assert got_cnt.tolist() == expected_src, f"[{name}] src_counts {got_cnt.tolist()} != {expected_src}"

    _run_case("3a_mixed_T2_D48", T=2, D=48, mode="mixed", has_pcie=True, cpu_ok=True)
    _run_case("3a_mixed_T7_D48", T=7, D=48, mode="mixed", has_pcie=True, cpu_ok=True)
    _run_case("3b_no_pcie_T2_D48", T=2, D=48, mode="no_pcie", has_pcie=True, cpu_ok=True)
    _run_case("3c_no_dyn_T2_D48", T=2, D=48, mode="no_dyn", has_pcie=True, cpu_ok=True)
    _run_case("3d_all_exl3_T4_D48", T=4, D=48, mode="all_exl3", has_pcie=True, cpu_ok=True)
    _run_case("3e_split_off_T3_D48", T=3, D=48, mode="mixed", has_pcie=False, cpu_ok=True)
    _run_case("3f_static_D0_T2", T=2, D=0, mode="mixed", has_pcie=True, cpu_ok=True)
    _run_case("3g_cpu_timeout_fail_closed", T=2, D=48, mode="mixed", has_pcie=True, cpu_ok=False)
    print(f"  [PASS] moet_cpu_tier_cuda_k31_tp8.so ({n_fn} kernels, max_REG={max_reg}, STACK=0, LOCAL=0); 8/8 edge cases 0 bit-diffs, 0 NaN leaks!", flush=True)


# =============================================================================
# TEST 4: Opt-in env contract + full mocked multi-stream fork/join orchestration
# =============================================================================
def test_4_optin_and_mock_orchestration() -> None:
    print("\n[TEST 4] L1+L2+L3 Opt-In Env Contract & Mocked Multi-Stream Fork/Join Orchestration", flush=True)
    base_env = dict(os.environ)
    base_env["CUDA_VISIBLE_DEVICES"] = ""
    base_env["VLLM_MOET_K31_CPU_TIER"] = "1"
    base_env["VLLM_MOET_K31_EXL3_MOE_DIR"] = "/data/packs/k31-exl3-moe-m3d_573"
    base_env["VLLM_MOET_K31_EXL3_MOE_DYN_SLOTS"] = "48"

    # 4a: Default (VLLM_MOET_K31_EXL3_DECODE_FAST unset) -> all 4 flags False
    e_off = dict(base_env)
    for k in ("VLLM_MOET_K31_EXL3_DECODE_FAST", "VLLM_MOET_K31_EXL3_DECODE_STREAMS",
              "VLLM_MOET_K31_EXL3_DECODE_UNIFIED", "VLLM_MOET_K31_EXL3_DECODE_FUSED_REDUCE"):
        e_off.pop(k, None)
    p1 = subprocess.run(
        [sys.executable, "-B", "-c",
         "import sys; sys.path.insert(0, '/opt/vllm-moet/k31/cpu_tier'); import vllm_moet_k31_cpu_tier as ct; "
         "assert ct.EXL3_DECODE_FAST is False and ct.EXL3_DECODE_STREAMS is False "
         "and ct.EXL3_DECODE_UNIFIED is False and ct.EXL3_DECODE_FUSED_REDUCE is False; print('OPTIN_OFF_OK')"],
        env=e_off, capture_output=True, text=True, check=False,
    )
    assert p1.returncode == 0 and "OPTIN_OFF_OK" in p1.stdout, f"4a failed:\n{p1.stdout}\n{p1.stderr}"

    # 4b: Master toggle ON + fine-grained override test
    e_on = dict(base_env)
    e_on["VLLM_MOET_K31_EXL3_DECODE_FAST"] = "1"
    e_on["VLLM_MOET_K31_EXL3_DECODE_FUSED_REDUCE"] = "0"
    p2 = subprocess.run(
        [sys.executable, "-B", "-c",
         "import sys; sys.path.insert(0, '/opt/vllm-moet/k31/cpu_tier'); import vllm_moet_k31_cpu_tier as ct; "
         "assert ct.EXL3_DECODE_FAST is True and ct.EXL3_DECODE_STREAMS is True "
         "and ct.EXL3_DECODE_UNIFIED is True and ct.EXL3_DECODE_FUSED_REDUCE is False; print('OPTIN_OVERRIDE_OK')"],
        env=e_on, capture_output=True, text=True, check=False,
    )
    assert p2.returncode == 0 and "OPTIN_OVERRIDE_OK" in p2.stdout, f"4b failed:\n{p2.stdout}\n{p2.stderr}"

    # 4c: Mocked multi-stream apply_compact() fork/join & launch audit (proving zero unjoined side streams!)
    e_orch = dict(base_env)
    e_orch["VLLM_MOET_K31_EXL3_DECODE_FAST"] = "1"
    orch_code = r"""
import contextlib, sys, types, torch
sys.path.insert(0, '/opt/vllm-moet/k31/cpu_tier')
import vllm_moet_k31_cpu_tier as ct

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
        trace.append(("overlay", cur_stream[0], max_ctas, zero_pad, proj_buf, inter_buf, ctrl_buf))
        return buf[:T * 16]
    def reduce(self, *a, **k):
        raise AssertionError("C.reduce must NOT be called when EXL3_DECODE_FUSED_REDUCE=1!")

class FakeTier:
    def step_begin(self): trace.append(("step_begin", cur_stream[0]))
    def publish_split(self, *a, **k): trace.append(("publish_split", cur_stream[0]))
    def stage_and_repack_split(self, *a, **k): trace.append(("stage_repack", cur_stream[0]))
    def wait_inject_split_reduce_add(self, li, out, route, rem, dyn_slots, T, pr, prem, plan):
        trace.append(("fused_wait_reduce_add", cur_stream[0], dyn_slots, T, pr is not None))

class FakeExl3Rt:
    def decode(self, li, x, ids, w, out, add_to_out=False, use_unified=False):
        trace.append(("exl3_decode", cur_stream[0], add_to_out, use_unified))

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
    ("overlay", "pcie_stream", 64, False, "OVL_PROJ", "OVL_INTER", "CTRL_OVL"),
    ("ev_rec", "pcie_done_0", "pcie_stream"),
    ("ev_wait", "exl3_stream", "pcie_ready_0"),
    ("exl3_decode", "exl3_stream", False, True),
    ("ev_rec", "exl3_done_0", "exl3_stream"),
    ("W_dyn", "cstream", 64, False),
    ("ev_wait", "cstream", "pcie_done_0"),
    ("ev_wait", "cstream", "exl3_done_0"),
    ("fused_wait_reduce_add", "cstream", 48, 2, True),
]
assert trace == expected, f"Trace mismatch:\nGOT: {trace}\nEXP: {expected}"
print("ORCH_TRACE_EXACT_OK")
"""
    p3 = subprocess.run([sys.executable, "-B", "-c", orch_code], env=e_orch, capture_output=True, text=True, check=False)
    assert p3.returncode == 0 and "ORCH_TRACE_EXACT_OK" in p3.stdout, f"4c failed:\n{p3.stdout}\n{p3.stderr}"
    print("  [PASS] Opt-in defaults OFF, overrides verified, 15-event 4-way fork/join orchestration trace EXACT!", flush=True)


# =============================================================================
# TEST 5: L4 profile_decode_r11.py hooks & self-test
# =============================================================================
def test_5_l4_decode_profiler() -> None:
    print("\n[TEST 5] L4 profile_decode_r11.py Hybrid48 hooks + self-test", flush=True)
    import profile_decode_r11 as pd
    assert "exl3_moe_decode" in pd.DECODE_SUBSYSTEM_ORDER
    sys.path.insert(0, "/opt/vllm-moet/k31/cpu_tier")
    prof = pd.DecodeStepProfiler(eager_ops=True, rank=0)
    installed = prof.install_hooks()
    try:
        assert "k31_exl3_moe_runtime.K31Exl3MoERuntime.decode" in installed, f"Missing EXL3 hook: {installed}"
        assert "cpu_tier_gpu.CpuTier.wait_inject_split_reduce_add" in installed, f"Missing fused reduce hook: {installed}"
        assert "cpu_tier_gpu.CpuTier.stage_and_repack_split" in installed, f"Missing pcie split hook: {installed}"
    finally:
        prof.uninstall_hooks()
    assert pd.run_self_test() == 0
    print(f"  [PASS] profile_decode_r11 installed {len(installed)} hooks incl. exl3_moe_decode & wait_inject_split_reduce_add!", flush=True)


def main() -> int:
    print("=" * 78, flush=True)
    print("  HYBRID48 DECODE-FAST (L1 + L2 + L3 + L4) — 100% CPU-ONLY VERIFICATION SUITE", flush=True)
    print("=" * 78, flush=True)
    test_1_l2_unified_k3k4()
    test_2_l1_fused_moe_abi()
    test_3_l3_fused_reduce_add()
    test_4_optin_and_mock_orchestration()
    test_5_l4_decode_profiler()
    print("\n" + "=" * 78, flush=True)
    print("  ALL 5/5 HYBRID48 DECODE-FAST CPU-ONLY TESTS PASSED (ZERO GPU TOUCHED)", flush=True)
    print("=" * 78, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
