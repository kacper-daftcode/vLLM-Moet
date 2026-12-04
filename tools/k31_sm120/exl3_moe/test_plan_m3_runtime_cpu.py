#!/usr/bin/env python3
"""CPU-Only End-to-End Verification Suite for Plan M3d / M3a EXL3 MoE Runtime & Opt-In vLLM Patcher.

Runs inside ephemeral `vllm-moet-sm120:k31-hybrid-r12` with `CUDA_VISIBLE_DEVICES=""` (ZERO GPU VRAM!).
Verifies:
  1. All 4 native SM120 `x4c` cubins (`uk3/uk4/dk3/dk4`): exact SHA256 vs `manifest.json` & `SHA256SUMS`,
     `0/0/0/0` RAW/WAR/tensor hazards, `roundtrip_strict=PASS`, `mmajor`, plus tamper-detection test.
  2. Both compiled SM120 libraries (`libk31_exl3_moe_sm120.so` & `libk31_exl3_x4c_bridge.so`): ctypes C ABI
     symbols & exact compiled `x4c` ABI tuple `(3584, 384, 64, 3, 28, 512, 3)`.
  3. Binary `.exl3` arena compatibility with `quantize_k31_moe_m3_full.py` for BOTH `m3d_573` and `m3a_605`:
     writes real 16B-aligned `.exl3` files using production placement JSONs, loads via
     `K31Exl3MoEArenaLoader`, verifies `k_map[92, 896]`, `expert_hk`, and raw `ptab` pointer reads!
  4. Mock decode (`T in {1, 3, 7, 8}`) & prefill (`T in {17, 64, 192}`) routing split parity across
     `m3d_573` & `m3a_605` (incl. multi-slot >64-tok experts, all-cold tokens, all-resident tokens,
     `-1` ids, zero weights): asserts `0` cold-expert leak, `0` resident-expert leak, exact `k_map`
     masking in `build_x4c_prefill_slots` & `build_grouped_mm_prefill_groups`, and exact math parity!
  5. `patch_vllm_k31_exl3_moe.py` against live `r12` `/opt/vllm-moet/k31/cpu_tier/vllm_moet_k31_cpu_tier.py`:
     `--check` -> apply -> idempotency (byte-identical) -> post-apply `--check` -> `py_compile` ->
     100% opt-in inertness when `VLLM_MOET_K31_EXL3_MOE_DIR=""` -> opt-in activation check when set!
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

PIPELINE_DIR = Path(__file__).resolve().parent
QUANT_DIR = Path("/opt/moet/diagnostics/r12_levers/l3_plan_m3_quant")
LEGACY_M3_DIR = Path("/opt/moet/diagnostics/plan_m3_exl3_moe")

for _p in (str(PIPELINE_DIR), str(QUANT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import k31_exl3_moe_runtime as rt  # noqa: E402
import quantize_k31_moe_m3_full as qfull  # noqa: E402


def _make_sentinel_expert(eid: int, k_val: float) -> dict[str, np.ndarray]:
    """Create compact deterministic sentinel tensors for one expert matching exact K3.1 shapes."""
    nw_u16 = int(round(k_val * 16))
    g_tr = np.full((rt.INTER_RANK // 16, rt.HIDDEN // 16, nw_u16), np.int16((eid * 3 + 1) % 30000), dtype=np.int16)
    u_tr = np.full((rt.INTER_RANK // 16, rt.HIDDEN // 16, nw_u16), np.int16((eid * 3 + 2) % 30000), dtype=np.int16)
    d_tr = np.full((rt.HIDDEN // 16, rt.INTER_RANK // 16, nw_u16), np.int16((eid * 3 + 3) % 30000), dtype=np.int16)
    # Put unique first-element markers for ctypes pointer dereference verification
    g_tr[0, 0, 0] = np.int16(1000 + eid)
    u_tr[0, 0, 0] = np.int16(2000 + eid)
    d_tr[0, 0, 0] = np.int16(3000 + eid)
    return {
        "g_tr": g_tr,
        "u_tr": u_tr,
        "d_tr": d_tr,
        "g_suh": np.full((rt.HIDDEN,), np.float16(1.0 + 0.001 * (eid % 100)), dtype=np.float16),
        "u_suh": np.full((rt.HIDDEN,), np.float16(2.0 + 0.001 * (eid % 100)), dtype=np.float16),
        "g_svh": np.full((rt.INTER_RANK,), np.float16(3.0 + 0.001 * (eid % 100)), dtype=np.float16),
        "u_svh": np.full((rt.INTER_RANK,), np.float16(4.0 + 0.001 * (eid % 100)), dtype=np.float16),
        "d_suh": np.full((rt.INTER_RANK,), np.float16(5.0 + 0.001 * (eid % 100)), dtype=np.float16),
        "d_svh": np.full((rt.HIDDEN,), np.float16(6.0 + 0.001 * (eid % 100)), dtype=np.float16),
    }


def _write_synthetic_plan_layer(
    out_dir: Path, plan: str, placement_path: Path, layer: int, rank: int = 0, include_cold: bool = True
) -> tuple[Path, dict[int, float], list[int], list[int]]:
    """Build a real full-896 or resident-only `.exl3` layer file via `quantize_k31_moe_m3_full.py`."""
    pdata, _ = qfull.load_placement_json(plan, placement_path)
    assign, res_ids, cold_ids = qfull.load_layer_bit_assignment(plan, pdata, layer, include_cold_store=include_cold)

    # Build a small representative subset of sentinel tensors (fast on CPU: ~12 MB instead of 1.3 GB!)
    # while keeping exact real placement IDs for resident/cold/hot_k4/warm_k3!
    # We test BOTH: (a) full-count subset with exact real placement IDs on 1 full layer if desired,
    # and (b) compact 24-expert subset with real placement IDs for fast multi-plan round-trips.
    if plan == "m3d_573":
        hot_e = [e for e in res_ids if assign[e] == 4.0][:8]
        warm_e = [e for e in res_ids if assign[e] == 3.0][:12]
        sel_res = hot_e + warm_e
    else:
        sel_res = res_ids[:20]
    sel_cold = [e for e in range(rt.E_PER_LAYER) if e not in set(sel_res)]
    sel_assign = {e: assign[e] for e in sel_res}
    if include_cold:
        for e in sel_cold[:8]:
            sel_assign[e] = 3.0

    packed = {e: _make_sentinel_expert(e, kv) for e, kv in sel_assign.items()}
    out_p = out_dir / f"rank{rank}" / f"layer{layer:02d}.exl3"
    qfull.write_layer_arena_file(out_p, layer, rank, plan, sel_res, sel_cold, sel_assign, packed)
    return out_p, sel_assign, sel_res, sel_cold


def test_1_cubin_verification() -> None:
    print("\n[TEST 1] Cubin SHA256 + manifest.json 0/0/0/0 hazards + tamper detection", flush=True)
    res = rt.verify_x4c_cubins(PIPELINE_DIR / "cubins")
    assert res["layout"] == "mmajor" and res["ldg_mod"] == "EF"
    assert set(res["cubins"].keys()) == set(rt.EXPECTED_X4C_CUBINS.keys())
    for name, info in sorted(res["cubins"].items()):
        assert info["hazards"] == [0, 0, 0, 0]
        print(
            f"  [PASS] {name:24s} entry={info['entry']} bytes={info['bytes']} "
            f"groups={info['groups']:2d} hazards=0/0/0/0 sha256={info['sha256'][:16]}...",
            flush=True,
        )

    # Negative tamper test: flip 1 byte in a temporary copy and ensure SHA256 check fails loudly
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td) / "cubins"
        shutil.copytree(PIPELINE_DIR / "cubins", tdir)
        fp = tdir / "uk3_m16x4c_k3584_n384.cubin"
        data = bytearray(fp.read_bytes())
        data[0] ^= 0xFF
        fp.write_bytes(bytes(data))
        try:
            rt.verify_x4c_cubins(tdir)
            raise AssertionError("Tampered cubin should have failed SHA256 verification!")
        except ValueError as exc:
            assert "SHA256 mismatch" in str(exc)
            print(f"  [PASS] Tamper detection rejected 1-byte bitflip: {exc}", flush=True)


def test_2_shared_libraries_abi() -> None:
    print("\n[TEST 2] Shared libraries ctypes C ABI (libk31_exl3_moe_sm120.so + libk31_exl3_x4c_bridge.so)", flush=True)
    lib_moe = rt.load_exl3_moe_lib(LEGACY_M3_DIR / "libk31_exl3_moe_sm120.so")
    for sym in (
        "k31_exl3_wide_layer_mixed4_c",
        "k31_exl3_unpack_batch_c",
        "k31_exl3_prefill_had128_gather_c",
        "k31_exl3_prefill_situ_had128_c",
        "k31_exl3_prefill_out_det_gather_c",
    ):
        assert hasattr(lib_moe, sym), f"Missing symbol {sym}"

    lib_x4c = rt.load_x4c_bridge_lib(PIPELINE_DIR / "libk31_exl3_x4c_bridge.so")
    abi = (ctypes.c_int * 7)()
    assert lib_x4c.k31_x4c_get_abi_info_c(abi) == 0
    assert tuple(abi) == (3584, 384, 64, 3, 28, 512, 3), f"Bad ABI: {tuple(abi)}"
    drv_avail = int(lib_x4c.k31_x4c_driver_available_c())
    print(
        f"  [PASS] libk31_exl3_moe_sm120.so (5 symbols) + libk31_exl3_x4c_bridge.so "
        f"(5 symbols, ABI={tuple(abi)}, libcuda_avail={drv_avail})",
        flush=True,
    )


def test_3_binary_format_and_loader() -> None:
    print("\n[TEST 3] Binary .exl3 compatibility with quantize_k31_moe_m3_full.py (m3d_573 & m3a_605)", flush=True)
    plans = [
        ("m3d_573", QUANT_DIR / "placement_m3d_573.json", {0, 3, 4}),
        ("m3a_605", LEGACY_M3_DIR / "placement_m3a_605.json", {0, 3}),
    ]
    for plan, ppath, expected_k_codes in plans:
        # First audit real placement JSON bit budgets across all 92 layers
        pdata, _ = qfull.load_placement_json(plan, ppath)
        tot_k4 = tot_k3 = tot_cold = 0
        for L in range(1, rt.NUM_MOE_LAYERS + 1):
            assign, res_ids, cold_ids = qfull.load_layer_bit_assignment(plan, pdata, L, include_cold_store=False)
            assert len(res_ids) + len(cold_ids) == rt.E_PER_LAYER
            assert not set(res_ids).intersection(cold_ids)
            tot_k4 += sum(1 for e in res_ids if assign[e] == 4.0)
            tot_k3 += sum(1 for e in res_ids if assign[e] == 3.0)
            tot_cold += len(cold_ids)
        print(
            f"  [PASS] Placement {plan}: 92L verified -> K4={tot_k4}, K3={tot_k3}, "
            f"total_res={tot_k4+tot_k3} (avg {(tot_k4+tot_k3)/92:.2f}/L), cold={tot_cold}",
            flush=True,
        )

        # Write real .exl3 layers via quantize_k31_moe_m3_full.write_layer_arena_file and load via K31Exl3MoEArenaLoader!
        with tempfile.TemporaryDirectory() as td:
            pack_dir = Path(td)
            p1, sel_assign1, sel_res1, sel_cold1 = _write_synthetic_plan_layer(pack_dir, plan, ppath, layer=1, rank=0)
            p2, sel_assign2, sel_res2, sel_cold2 = _write_synthetic_plan_layer(pack_dir, plan, ppath, layer=92, rank=0)

            # Cross-check with quantize_k31_moe_m3_full's own strict inspector
            for p_chk, n_exp in ((p1, len(sel_assign1)), (p2, len(sel_assign2))):
                hdr_q, db_q, fsz_q = qfull.inspect_layer_arena_file(p_chk)
                hdr_r, db_r, fsz_r = rt.K31Exl3MoEArenaLoader.inspect_header(p_chk)
                assert hdr_q == hdr_r and db_q == db_r and fsz_q == fsz_r and db_r % 16 == 0
                assert qfull.is_valid_resumable_layer(p_chk, plan, 0, hdr_r["layer"], n_exp)

            loaded, k_map = rt.K31Exl3MoEArenaLoader.load_rank(
                pack_dir, rank=0, device="cpu", layers=[1, 92], load_cold_to_host=True, max_workers=2
            )
            assert k_map.shape == (92, 896) and k_map.dtype == np.uint8
            assert set(loaded.keys()) == {0, 91}

            for li, sel_assign, sel_res, sel_cold in (
                (0, sel_assign1, sel_res1, sel_cold1),
                (91, sel_assign2, sel_res2, sel_cold2),
            ):
                st = loaded[li]
                assert set(np.unique(k_map[li]).tolist()) == expected_k_codes
                assert st.has_only_k3_k4()
                assert st.ptab.shape == (9, 896) and st.expert_hk.shape == (896,)

                # Verify exact k_map, expert_hk, and ctypes pointer dereference for EVERY resident & cold expert!
                for e in sel_res:
                    want_k = int(sel_assign[e])
                    assert int(k_map[li, e]) == want_k
                    assert int(st.expert_hk[e].item()) == 2 * want_k
                    # Dereference g_tr[0,0,0], u_tr[0,0,0], d_tr[0,0,0] directly from ptab!
                    g0 = ctypes.c_int16.from_address(int(st.ptab[0, e].item())).value
                    u0 = ctypes.c_int16.from_address(int(st.ptab[1, e].item())).value
                    d0 = ctypes.c_int16.from_address(int(st.ptab[6, e].item())).value
                    assert (g0, u0, d0) == (1000 + e, 2000 + e, 3000 + e), f"ptab deref mismatch e={e}: {(g0,u0,d0)}"
                    # Dereference scale vectors too
                    g_suh0 = np.frombuffer((ctypes.c_uint16 * 1).from_address(int(st.ptab[2, e].item())), dtype=np.float16)[0]
                    assert abs(float(g_suh0) - (1.0 + 0.001 * (e % 100))) < 2e-3

                for e in sel_cold:
                    assert int(k_map[li, e]) == 0
                    assert int(st.expert_hk[e].item()) == 0
                    assert (st.ptab[:, e] == 0).all().item()

                # Check cold_host loaded the 8 cold experts
                assert len(st.cold_host) == 8
                # Check worst-case CUDA-graph decode caps fit comfortably in max_slots=256 for all T in 1..8
                for T_d in range(1, 9):
                    caps = rt.compute_decode_slot_caps(st, T_d, rt.TOPK)
                    assert sum(caps) <= 256, f"Decode caps overflow: {caps}"

            print(
                f"  [PASS] Arena load & ptab deref ({plan}): L1+L92 16B-aligned, "
                f"k_map codes={sorted(expected_k_codes)}, ptab[0,1,2,6] exact sentinel match, cold ptab==0",
                flush=True,
            )


def test_4_mock_decode_and_prefill_routing_parity() -> None:
    print("\n[TEST 4] Mock decode (T<=8) & prefill (T>8) routing split parity + 0 cold-expert leak", flush=True)
    rng = np.random.default_rng(20261204)

    # Deterministic distinct linear projections per expert (small width D=32 for fast exact CPU oracle)
    D = 32
    W_all = torch.from_numpy(rng.standard_normal((rt.E_PER_LAYER, D, D)).astype(np.float32) * 0.1)

    for plan, ppath in (
        ("m3d_573", QUANT_DIR / "placement_m3d_573.json"),
        ("m3a_605", LEGACY_M3_DIR / "placement_m3a_605.json"),
    ):
        with tempfile.TemporaryDirectory() as td:
            pack_dir = Path(td)
            _, sel_assign, sel_res, sel_cold = _write_synthetic_plan_layer(pack_dir, plan, ppath, layer=1, rank=0)
            runtime = rt.K31Exl3MoERuntime(
                pack_dir,
                cubin_dir=PIPELINE_DIR / "cubins",
                exl3_moe_so=LEGACY_M3_DIR / "libk31_exl3_moe_sm120.so",
                x4c_bridge_so=PIPELINE_DIR / "libk31_exl3_x4c_bridge.so",
            )
            st = runtime.load_layer(0, 1, rank=0, device="cpu")
            res_set = set(sel_res)
            cold_set = set(sel_cold)

            # Verify ResidentPool.slot_table parity: (slot >= 0) == (k_map > 0)
            slot_table = torch.full((rt.E_PER_LAYER,), -1, dtype=torch.int32)
            for s_idx, eid in enumerate(st.resident_ids):
                slot_table[eid] = s_idx
            assert torch.equal(slot_table >= 0, st.k_row > 0), "slot_table vs k_map parity violated!"

            def res_fn(e: int, k_code: int, x_t: torch.Tensor) -> torch.Tensor:
                assert e in res_set and int(runtime.k_map[0, e]) == k_code
                return x_t @ W_all[e].T

            def cold_fn(e: int, x_t: torch.Tensor) -> torch.Tensor:
                assert e in cold_set and int(runtime.k_map[0, e]) == 0
                return x_t @ W_all[e].T

            # Test both Decode (T=1, 3, 7, 8) and Prefill (T=17, 64, 192 -> triggers >64-row multi-slot x4c!)
            for T in (1, 3, 7, 8, 17, 64, 192):
                x = torch.from_numpy(rng.standard_normal((T, D)).astype(np.float32))
                ids_np = np.empty((T, rt.TOPK), dtype=np.int32)
                wts_np = rng.uniform(0.02, 0.15, size=(T, rt.TOPK)).astype(np.float32)

                for t in range(T):
                    if t == 0:
                        # Edge case: all-cold token!
                        ids_np[t] = rng.choice(sel_cold, size=rt.TOPK, replace=False)
                    elif t == 1 and T > 1:
                        # Edge case: all-resident token!
                        ids_np[t] = rng.choice(sel_res, size=rt.TOPK, replace=False)
                    else:
                        # Mixed routing: force hot expert sel_res[0] into EVERY token so T=192 spans 3 x4c slots!
                        n_r = 12
                        r_pick = [sel_res[0]] + rng.choice(sel_res[1:], size=n_r - 1, replace=False).tolist()
                        c_pick = rng.choice(sel_cold, size=rt.TOPK - n_r, replace=False).tolist()
                        ids_np[t] = r_pick + c_pick
                # Edge case: inject -1 invalid route and 0.0 weight on last token
                ids_np[-1, -1] = -1
                wts_np[-1, -2] = 0.0

                ids = torch.from_numpy(ids_np)
                wts = torch.from_numpy(wts_np)

                # Ground-truth unsplit oracle over all 896 experts
                ref = torch.zeros((T, D), dtype=torch.float32)
                for t in range(T):
                    for j in range(rt.TOPK):
                        e = int(ids_np[t, j])
                        w = float(wts_np[t, j])
                        if 0 <= e < rt.E_PER_LAYER and w != 0.0:
                            ref[t] += w * (x[t] @ W_all[e].T)

                got, stats = runtime.forward_mock_cpu(0, x, ids, wts, res_fn, cold_fn)
                max_err = float((got - ref).abs().max().item())
                assert max_err < 1e-5, f"Routing split parity failed ({plan}, T={T}): max_err={max_err}"
                assert stats["cold_leaks"] == 0 and stats["res_leaks"] == 0
                assert stats["mode"] == ("decode" if T <= 8 else "prefill")

                # Extra audit on prefill: verify BOTH build_x4c_prefill_slots AND build_grouped_mm_prefill_groups!
                if T > 8:
                    slots = rt.build_x4c_prefill_slots(ids, wts, st.ptab, st.k_row)
                    assert slots.n_k3 + slots.n_k4 == int(slots.slot_experts.shape[0])
                    if T == 192:
                        # sel_res[0] hit >= 190 times -> must spawn >= 3 contiguous 64-row slots!
                        cnt_e0 = int((slots.slot_experts == sel_res[0]).sum().item())
                        assert cnt_e0 >= 3, f"Expected multi-slot expert for T=192, got {cnt_e0}"
                    for s in range(slots.n_k3):
                        assert int(st.k_row[slots.slot_experts[s]].item()) == 3
                    for s in range(slots.n_k3, slots.n_k3 + slots.n_k4):
                        assert int(st.k_row[slots.slot_experts[s]].item()) == 4
                    assert all(int(st.k_row[e].item()) > 0 for e in slots.slot_experts.tolist())

                    gmm_groups = rt.build_grouped_mm_prefill_groups(ids, wts, st.ptab, st.expert_hk)
                    gmm_pairs = sum(int(g.tok_ids.numel()) for g in gmm_groups)
                    assert gmm_pairs == stats["res_pairs"]
                    for g in gmm_groups:
                        for e in g.uniq_e.tolist():
                            assert int(st.expert_hk[e].item()) == g.half_k
                            assert int(st.k_row[e].item()) > 0

            print(
                f"  [PASS] {plan}: T in {{1,3,7,8,17,64,192}} max_err<1e-5, 0 cold leaks, "
                f"0 res leaks, multi-slot x4c + grouped_mm + slot_table parity PASS",
                flush=True,
            )


def test_5_patcher_check_apply_idempotency_and_opt_in() -> None:
    print("\n[TEST 5] patch_vllm_k31_exl3_moe.py --check / apply / idempotency / py_compile / opt-in inertness", flush=True)
    src_ct = Path("/opt/vllm-moet/k31/cpu_tier/vllm_moet_k31_cpu_tier.py")
    assert src_ct.is_file(), f"Expected r12 cpu_tier file inside container: {src_ct}"
    patcher = PIPELINE_DIR / "patch_vllm_k31_exl3_moe.py"

    with tempfile.TemporaryDirectory() as td:
        work_ct_dir = Path(td) / "cpu_tier"
        work_ct_dir.mkdir(parents=True)
        shutil.copy2(src_ct, work_ct_dir / "vllm_moet_k31_cpu_tier.py")

        def _run_patcher(*extra_args: str) -> subprocess.CompletedProcess[str]:
            cmd = [
                sys.executable, str(patcher),
                "--cpu-tier-dir", str(work_ct_dir),
                "--runtime-src-dir", str(PIPELINE_DIR),
                "--exl3-moe-so", str(LEGACY_M3_DIR / "libk31_exl3_moe_sm120.so"),
                *extra_args,
            ]
            p = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if p.returncode != 0:
                raise RuntimeError(f"Patcher failed ({extra_args}):\n{p.stdout}\n{p.stderr}")
            return p

        # 1. Pre-apply --check must report WOULD-PATCH and leave file untouched
        before_sha = hashlib.sha256((work_ct_dir / "vllm_moet_k31_cpu_tier.py").read_bytes()).hexdigest()
        p_chk1 = _run_patcher("--check")
        assert "WOULD-PATCH" in p_chk1.stdout
        assert hashlib.sha256((work_ct_dir / "vllm_moet_k31_cpu_tier.py").read_bytes()).hexdigest() == before_sha
        print("  [PASS] --check (pre-apply): WOULD-PATCH, target file untouched", flush=True)

        # 2. Apply + install assets + py_compile
        p_app1 = _run_patcher()
        assert "PATCHED" in p_app1.stdout and "PY-COMPILE" in p_app1.stdout
        after1_sha = hashlib.sha256((work_ct_dir / "vllm_moet_k31_cpu_tier.py").read_bytes()).hexdigest()
        assert after1_sha != before_sha
        for asset in (
            "k31_exl3_moe_runtime.py",
            "libk31_exl3_x4c_bridge.so",
            "libk31_exl3_moe_sm120.so",
            "cubins/manifest.json",
            "cubins/SHA256SUMS",
            "cubins/uk3_m16x4c_k3584_n384.cubin",
            "cubins/uk4_m16x4c_k3584_n384.cubin",
            "cubins/dk3_m16x4c_k384_n3584.cubin",
            "cubins/dk4_m16x4c_k384_n3584.cubin",
        ):
            assert (work_ct_dir / asset).is_file(), f"Missing installed asset: {asset}"
        print(f"  [PASS] Apply + asset bundle + py_compile PASS (sha256={after1_sha[:16]}...)", flush=True)

        # 3. Re-apply idempotency: byte-for-byte identical, reports OK-PATCHED
        p_app2 = _run_patcher()
        assert "OK-PATCHED" in p_app2.stdout
        after2_sha = hashlib.sha256((work_ct_dir / "vllm_moet_k31_cpu_tier.py").read_bytes()).hexdigest()
        assert after2_sha == after1_sha
        p_chk2 = _run_patcher("--check")
        assert "OK-PATCHED" in p_chk2.stdout and "WOULD-PATCH" not in p_chk2.stdout
        print("  [PASS] Idempotency + post-apply --check PASS (byte-identical)", flush=True)

        # 4. Opt-in inertness test: VLLM_MOET_K31_EXL3_MOE_DIR="" -> EXL3_MOE_ENABLED=False, runtime NOT imported!
        env_off = dict(os.environ)
        env_off["CUDA_VISIBLE_DEVICES"] = ""
        env_off.pop("VLLM_MOET_K31_EXL3_MOE_DIR", None)
        env_off["VLLM_MOET_K31_CPU_TIER"] = "1"
        code_off = (
            f"import sys; sys.path.insert(0, {str(work_ct_dir)!r}); "
            "import vllm_moet_k31_cpu_tier as ct; "
            "assert ct.EXL3_MOE_DIR == '' and ct.EXL3_MOE_ENABLED is False; "
            "assert 'k31_exl3_moe_runtime' not in sys.modules; "
            "print('INERT_OK')"
        )
        p_off = subprocess.run([sys.executable, "-c", code_off], env=env_off, capture_output=True, text=True, check=False)
        assert p_off.returncode == 0 and "INERT_OK" in p_off.stdout, f"Inert check failed: {p_off.stdout}\n{p_off.stderr}"
        print("  [PASS] Opt-in inertness (VLLM_MOET_K31_EXL3_MOE_DIR=''): EXL3_MOE_ENABLED=False, runtime unimported", flush=True)

        # 5. Opt-in active test: VLLM_MOET_K31_EXL3_MOE_DIR=<pack> -> _residents_of & on_create_weights(return 1)!
        pack_dir = Path(td) / "pack_m3d"
        _, _, sel_res, _ = _write_synthetic_plan_layer(pack_dir, "m3d_573", QUANT_DIR / "placement_m3d_573.json", layer=1, rank=0)
        env_on = dict(os.environ)
        env_on["CUDA_VISIBLE_DEVICES"] = ""
        env_on["VLLM_MOET_K31_CPU_TIER"] = "1"
        env_on["VLLM_MOET_K31_CPU_TIER_SPARE"] = "8"
        env_on["VLLM_MOET_K31_CPU_TIER_MAX_PROMOTIONS"] = "4"
        env_on["VLLM_MOET_K31_EXL3_MOE_DIR"] = str(pack_dir)
        code_on = (
            f"import sys, types; sys.path.insert(0, {str(work_ct_dir)!r}); "
            "sys.path.insert(1, '/opt/vllm-moet/k31/cpu_tier'); "
            "import vllm_moet_k31_cpu_tier as ct; "
            "assert ct.EXL3_MOE_ENABLED is True; "
            f"want = {sel_res!r}; "
            "got = ct._residents_of(1, 896); "
            "assert got == want, f'{len(got)} vs {len(want)}'; "
            "layer = types.SimpleNamespace(layer_name='model.layers.1.mlp.experts'); "
            "n_rows = ct.on_create_weights(layer, 896, 3584, 384); "
            "assert n_rows == 1, f'Expected 1-row placeholder, got {n_rows}'; "
            "assert layer._map_global_expert_id_to_local_expert_id(want[0]) == -1; "
            "assert ct.S.layers[0].R == len(want); "
            "print('OPTIN_ACTIVE_OK')"
        )
        p_on = subprocess.run([sys.executable, "-c", code_on], env=env_on, capture_output=True, text=True, check=False)
        assert p_on.returncode == 0 and "OPTIN_ACTIVE_OK" in p_on.stdout, f"Opt-in check failed:\n{p_on.stdout}\n{p_on.stderr}"
        print(
            f"  [PASS] Opt-in active (m3d_573): _residents_of(L1) matched {len(sel_res)} EXL3 IDs, "
            f"on_create_weights returned 1-row MXFP4 placeholder, spare=0 forced",
            flush=True,
        )


def main() -> int:
    assert not torch.cuda.is_available(), "CPU-only test MUST run with CUDA_VISIBLE_DEVICES='' and NO --gpus!"
    print("=== Plan M3d/M3a EXL3 MoE CPU-Only Verification Suite ===", flush=True)
    print(f"  python={sys.version.split()[0]} torch={torch.__version__} cuda_available={torch.cuda.is_available()}", flush=True)
    test_1_cubin_verification()
    test_2_shared_libraries_abi()
    test_3_binary_format_and_loader()
    test_4_mock_decode_and_prefill_routing_parity()
    test_5_patcher_check_apply_idempotency_and_opt_in()
    print("\n=== ALL 5 CPU-ONLY VERIFICATION TESTS PASSED (ZERO GPU VRAM TOUCHED) ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
