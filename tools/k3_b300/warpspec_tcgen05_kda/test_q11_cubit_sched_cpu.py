"""CPU unit tests for opt-in B300 (sm_103a) Q11 cubit Mode A (`S3_wp1`) and Mode B scheduling."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest

_MOD_PATH = Path(__file__).resolve().parent / "q11_cubit_sched.py"
_SPEC = importlib.util.spec_from_file_location("q11_cubit_sched", _MOD_PATH)
assert _SPEC is not None and _SPEC.loader is not None
qcs = importlib.util.module_from_spec(_SPEC)
sys.modules["q11_cubit_sched"] = qcs
_SPEC.loader.exec_module(qcs)


def _valid_mode_a_dep_table_json() -> str:
    cells = [
        {"producer": prod, "consumer": cons, "role": role, "L": lat}
        for (prod, cons, role), lat in sorted(qcs.REQUIRED_MODE_A_DEP_CELLS.items())
    ]
    return json.dumps({"arch": "sm_103a", "schema": 1, "cells": cells})


def _write_fake_cubit_script(path: Path, *, probe_frozen_sass: str) -> None:
    """Create a tiny POSIX executable stub emulating `cubit asm` / `disassemble` for CPU tests."""
    script = f"""#!/usr/bin/env python3
import os, sys
from pathlib import Path

cmd = sys.argv[1]
out = Path(sys.argv[sys.argv.index("-o") + 1])
if cmd == "asm":
    out.write_bytes(b"FAKE_CUBIN_PAYLOAD")
    print("DEP_VERIFY 0 below a table cell, 0 waits closer than the arming distance to their barrier's setter, 0 below a resource spacing, 0 below a default")
    print("CUBIT_VERIFY_FLOW: 0 unprotected RAW, 0 broken WAR, 0 recycle-stale")
elif cmd == "disassemble":
    out.write_text({probe_frozen_sass!r}, encoding="utf-8")
else:
    sys.exit(2)
"""
    path.write_text(script, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


class TestQ11CubitSchedCPU(unittest.TestCase):
    def test_default_off(self) -> None:
        d = qcs.decide_q11_cubit_sched(sm_arch=103, env={})
        self.assertFalse(d.enabled)
        self.assertIn("disabled_by_default", d.reason)

    def test_fail_closed_non_sm103a(self) -> None:
        d = qcs.decide_q11_cubit_sched(
            sm_arch=120,
            env={qcs.ENV_Q11_CUBIT_SCHED: "1"},
        )
        self.assertFalse(d.enabled)
        self.assertIn("unsupported_arch", d.reason)

    def test_fail_closed_missing_binary_and_tables(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fake_bin = Path(td) / "cubit_cr5"
            fake_bin.write_text("#!/bin/sh\n")
            d1 = qcs.decide_q11_cubit_sched(
                sm_arch=103,
                env={qcs.ENV_Q11_CUBIT_SCHED: "1", qcs.ENV_Q11_CUBIT_BIN: str(fake_bin), qcs.ENV_Q11_CUBIT_TABLES: td},
            )
            self.assertFalse(d1.enabled)
            self.assertIn("missing_sm103a_tables", d1.reason)

            (Path(td) / "sm103a.json.gz").write_bytes(b"gz")
            (Path(td) / "dep_latency_sm103a.json").write_text("{}")
            d2 = qcs.decide_q11_cubit_sched(
                sm_arch=103,
                env={qcs.ENV_Q11_CUBIT_SCHED: "1", qcs.ENV_Q11_CUBIT_BIN: str(fake_bin), qcs.ENV_Q11_CUBIT_TABLES: td},
            )
            self.assertTrue(d2.enabled)
            self.assertEqual(d2.reason, "ok_sm103a_mode_b")
            self.assertEqual(d2.mode, qcs.Q11_CUBIT_MODE_B)

    def test_parse_and_candidate_guards(self) -> None:
        sass = "\n".join([
            ".entry test_k",
            "L_loop: [B------:R-:W-:-:S05] IADD3 R4, PT, PT, R4, 0x1, RZ ;",
            "    [B------:R-:W0:-:S04] LDG.E.128 R8, desc[UR4][R2.64] ;",
            "    [B------:R-:W-:-:S06] IMAD.WIDE.U32 R2, R4, 0x10, R2 ;",
            "    [B------:R-:W-:-:S12] IADD3 R5, PT, PT, R5, 0x1, RZ ;",
            "    [B------:R-:W-:Y:S05] @P0 BRA L_loop ;",
            ".endentry",
        ])
        lines, insns, in_loop = qcs.parse_frozen_sass(sass)
        self.assertEqual(len(insns), 5)
        self.assertTrue(all(in_loop))
        cands = qcs.select_mode_b_candidates(insns, in_loop)
        # Only indices 0 (IADD3 S05) and 2 (IMAD.WIDE S06) are eligible:
        # idx 1 has W0, idx 3 has S12 >= 12, idx 4 is BRA
        self.assertEqual(cands, [2, 0])
        # IMAD.WIDE floor must stay >= 5
        self.assertEqual(qcs.compute_safe_target_stall("IMAD.WIDE.U32 R2, R4, 0x10, R2", 6, 4), 5)
        self.assertEqual(qcs.compute_safe_target_stall("IADD3 R4, PT, PT, R4, 0x1, RZ", 5, 4), 1)
        rendered = qcs.render_frozen_with_stalls(lines, insns, [3, 4, 5, 12, 5])
        self.assertIn("S03] IADD3 R4", rendered)
        self.assertIn("S05] IMAD.WIDE.U32", rendered)

    def test_raw_word_detected(self) -> None:
        sass = "\n".join([
            ".entry test_raw",
            "    __raw__0x000ea8000800190cfe0000061808797e ;",
            ".endentry",
        ])
        _lines, insns, _in_loop = qcs.parse_frozen_sass(sass)
        self.assertEqual(len(insns), 1)
        self.assertEqual(insns[0][1], -1)

    def test_mode_a_fail_closed_on_stale_dep_table(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fake_bin = Path(td) / "cubit"
            fake_bin.write_text("#!/bin/sh\n")
            (Path(td) / "sm103a.json.gz").write_bytes(b"gz")
            # Missing tcgen05 R2UR / UIADD3 cells -> must fail closed for fused_mode_a and auto
            (Path(td) / "dep_latency_sm103a.json").write_text(
                json.dumps({"arch": "sm_103a", "schema": 1, "cells": []})
            )
            env_base = {
                qcs.ENV_Q11_CUBIT_SCHED: "1",
                qcs.ENV_Q11_CUBIT_BIN: str(fake_bin),
                qcs.ENV_Q11_CUBIT_TABLES: td,
            }
            d_a = qcs.decide_q11_cubit_sched(sm_arch=103, mode="fused_mode_a", env=env_base)
            self.assertFalse(d_a.enabled)
            self.assertIn("dep_table_missing_tcgen05_cells", d_a.reason)

            d_auto = qcs.decide_q11_cubit_sched(sm_arch=103, mode="auto", env=env_base)
            self.assertFalse(d_auto.enabled)
            self.assertIn("dep_table_missing_tcgen05_cells", d_auto.reason)

            # Now supply valid sm_103a tcgen05 cells -> decision succeeds
            (Path(td) / "dep_latency_sm103a.json").write_text(_valid_mode_a_dep_table_json())
            d_ok = qcs.decide_q11_cubit_sched(
                sm_arch=103,
                env={**env_base, qcs.ENV_Q11_CUBIT_MODE: "fused_mode_a"},
            )
            self.assertTrue(d_ok.enabled)
            self.assertEqual(d_ok.reason, "ok_sm103a_fused_mode_a")
            self.assertEqual(d_ok.mode, qcs.Q11_CUBIT_MODE_FUSED_A)

    def test_auto_routing_kernel_kinds_and_symbols(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fake_bin = Path(td) / "cubit"
            fake_bin.write_text("#!/bin/sh\n")
            (Path(td) / "sm103a.json.gz").write_bytes(b"gz")
            (Path(td) / "dep_latency_sm103a.json").write_text(_valid_mode_a_dep_table_json())
            env = {
                qcs.ENV_Q11_CUBIT_SCHED: "1",
                qcs.ENV_Q11_CUBIT_MODE: "auto",
                qcs.ENV_Q11_CUBIT_BIN: str(fake_bin),
                qcs.ENV_Q11_CUBIT_TABLES: td,
            }
            d_fused = qcs.decide_q11_cubit_sched(sm_arch=103, kernel_kind="fused_q11", env=env)
            self.assertTrue(d_fused.enabled)
            self.assertEqual(d_fused.mode, qcs.Q11_CUBIT_MODE_FUSED_A)

            d_st_b2 = qcs.decide_q11_cubit_sched(sm_arch=103, kernel_kind="standalone_b2", env=env)
            self.assertTrue(d_st_b2.enabled)
            self.assertEqual(d_st_b2.mode, qcs.Q11_CUBIT_MODE_B)

            d_r0 = qcs.decide_q11_cubit_sched(sm_arch=103, kernel_kind="gemm_r0", env=env)
            self.assertFalse(d_r0.enabled)
            self.assertIn("auto_skip_non_beneficial_kernel", d_r0.reason)

            d_bad = qcs.decide_q11_cubit_sched(sm_arch=103, mode="bogus_mode", env=env)
            self.assertFalse(d_bad.enabled)
            self.assertIn("invalid_mode", d_bad.reason)

        self.assertEqual(
            qcs.classify_q11_symbol_sched_mode("_ZN12_GLOBAL__N_118ws_q11_gemm_kernelILi4ELi4ELi0ELb1ELi0ELi0EEE"),
            qcs.Q11_CUBIT_MODE_FUSED_A,
        )
        self.assertEqual(
            qcs.classify_q11_symbol_sched_mode("_ZN12_GLOBAL__N_118ws_q11_gemm_kernelILi4ELi8ELi0ELb1ELi1ELi0EEE"),
            qcs.Q11_CUBIT_MODE_FUSED_A,
        )
        self.assertEqual(
            qcs.classify_q11_symbol_sched_mode("_ZN12_GLOBAL__N_118ws_q11_gemm_kernelILi4ELi4ELi0ELb0ELi0ELi0EEE"),
            "skip",
        )
        self.assertEqual(
            qcs.classify_q11_symbol_sched_mode("_ZN12_GLOBAL__N_126ws_q11_consumer_standaloneILi4ELi8ELi1EEE"),
            qcs.Q11_CUBIT_MODE_B,
        )
        self.assertEqual(
            qcs.classify_q11_symbol_sched_mode("_ZN12_GLOBAL__N_126ws_q11_consumer_standaloneILi4ELi4ELi0EEE"),
            "skip",
        )

    def test_verify_mode_a_frozen_sass_invariants(self) -> None:
        good_sass = "\n".join([
            ".entry ok_k",
            "    [B------:R-:W3:-:S02] FENCE.VIEW.ASYNC.S ;",
            "    [B------:R-:W-:-:S13] R2UR.BROADCAST UR12, R2 ;",
            "    [B---3--:R0:W-:-:S02] UTCHMMA gdesc[UR12], gdesc[UR14], tmem[UR6], tmem[UR4], idesc[UR5], !UPT ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        ok, reason = qcs.verify_mode_a_frozen_sass(good_sass)
        self.assertTrue(ok, reason)

        # Missing FENCE W3 wait on UTCHMMA must fail closed
        bad_fence = good_sass.replace("[B---3--:R0:W-:-:S02]", "[B------:R0:W-:-:S02]")
        ok_f, reason_f = qcs.verify_mode_a_frozen_sass(bad_fence)
        self.assertFalse(ok_f)
        self.assertIn("unwaited_fence_W3_before_UTCHMMA", reason_f)

        # R2UR -> UTCHMMA u0 under floor (S10 < 13) must fail closed
        bad_r2ur = good_sass.replace("S13] R2UR.BROADCAST", "S10] R2UR.BROADCAST")
        ok_r, reason_r = qcs.verify_mode_a_frozen_sass(bad_r2ur)
        self.assertFalse(ok_r)
        self.assertIn("r2ur_stage0_under_floor", reason_r)

        # Yield hazard at S13:Y must fail closed
        bad_y = good_sass.replace("-:S13] R2UR.BROADCAST", "Y:S13] R2UR.BROADCAST")
        ok_y, reason_y = qcs.verify_mode_a_frozen_sass(bad_y)
        self.assertFalse(ok_y)
        self.assertIn("post_emit_yield_hazard", reason_y)

    def test_mode_a_capability_probe_fail_closed_and_pass(self) -> None:
        good_probe_out = "\n".join([
            ".entry q11_mode_a_capability_probe",
            "    [B------:R-:W0:-:S02] FENCE.VIEW.ASYNC.S ;",
            "    [B------:R-:W-:-:S13] R2UR.BROADCAST UR12, R2 ;",
            "    [B0-----:R0:W-:-:S02] UTCHMMA gdesc[UR12], gdesc[UR14], tmem[UR6], tmem[UR4], idesc[UR5], !UPT ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        bad_probe_out = good_probe_out.replace("[B0-----:R0:W-:-:S02]", "[B------:R0:W-:-:S02]")

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            isa = tdp / "sm103a.json.gz"
            dep = tdp / "dep_latency_sm103a.json"
            isa.write_bytes(b"gz")
            dep.write_text(_valid_mode_a_dep_table_json(), encoding="utf-8")

            good_bin = tdp / "cubit_good"
            bad_bin = tdp / "cubit_old"
            _write_fake_cubit_script(good_bin, probe_frozen_sass=good_probe_out)
            _write_fake_cubit_script(bad_bin, probe_frozen_sass=bad_probe_out)

            ok_g, r_g = qcs.probe_cubit_mode_a_capabilities(
                cubit_bin=str(good_bin), isa_table=str(isa), dep_table=str(dep), work_dir=tdp / "p1"
            )
            self.assertTrue(ok_g, r_g)

            ok_b, r_b = qcs.probe_cubit_mode_a_capabilities(
                cubit_bin=str(bad_bin), isa_table=str(isa), dep_table=str(dep), work_dir=tdp / "p2"
            )
            self.assertFalse(ok_b)
            self.assertIn("unwaited_fence_W0_before_UTCHMMA", r_b)

            # Verify mode_a_env sets canonical S3_wp1 flags
            env = qcs.build_mode_a_env(dep_table=str(dep), base_env={"PATH": os.environ.get("PATH", "")})
            self.assertEqual(env["CUBIT_SYNC_CLASSES"], "1")
            self.assertEqual(env["CUBIT_SCHED2"], "1")
            self.assertEqual(env["CUBIT_SCHED2_LAT"], str(dep))
            self.assertEqual(env["CUBIT_SCHED2_MEMSTALL"], "table")
            self.assertEqual(env["CUBIT_SCHED2_LOWER"], "1")
            self.assertEqual(env["CUBIT_WAIT_POLICY"], "1")

    def test_ffma2_imad_hfma2_antipairing_rule(self) -> None:
        sass = "\n".join([
            ".entry antipair_k",
            "    [B------:R-:W-:-:S04] FFMA2 R4, R4, R2, R3 ;",
            "    [B------:R-:W-:-:S04] IMAD.U32 R8, R8, R9, R10 ;",
            "    [B------:R-:W-:-:S02] LOP3.LUT R12, R12, R13, RZ, 0x96, !PT ;",
            "    [B------:R-:W-:-:S04] FMUL2 R6, R6, R2 ;",
            "    [B------:R-:W-:-:S04] IMAD.MOV.U32 R14, RZ, RZ, R15 ;",
            "    [B------:R-:W-:-:S04] FADD2 R16, R16, R2 ;",
            "    [B------:R-:W-:-:S04] HFMA2 R18, R18, R19, R20 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        lines, insns, _in_loop = qcs.parse_frozen_sass(sass)
        hazards = qcs.find_ffma2_anti_pairing_hazards(insns, lines)
        # Bidirectional d=1 pairs: (0<->1 arith), (3<->4 mov), (5<->4 mov), (5<->6 arith)
        self.assertEqual(len(hazards), 4)
        budget = qcs.check_sm103a_ffma2_antipair_budget(sass)
        self.assertEqual(budget, {"d1_arith": 2, "d1_imad_mov": 2, "d1_total": 4})

        # Mode B stall floor protects d=1 FFMA2 x IMAD/HFMA2 pairs at >= Q11_FFMA2_ANTIPAIR_MIN_STALL (2)
        self.assertTrue(qcs.is_ffma2_anti_pair_index(insns, 0, lines))
        self.assertFalse(qcs.is_ffma2_anti_pair_index(insns, 2, lines))
        self.assertEqual(
            qcs.compute_safe_target_stall("FFMA2 R4, R4, R2, R3", 4, 4, min_stall=1, ffma2_anti_pair=True),
            qcs.Q11_FFMA2_ANTIPAIR_MIN_STALL,
        )
        self.assertEqual(
            qcs.compute_safe_target_stall("FFMA2 R4, R4, R2, R3", 4, 4, min_stall=1, ffma2_anti_pair=False),
            1,
        )

        # Mode A verify remains backward-compatible by default, and rejects when reject_ffma2_antipair=True
        ok_default, _ = qcs.verify_mode_a_frozen_sass(sass)
        self.assertTrue(ok_default)
        ok_strict, reason_strict = qcs.verify_mode_a_frozen_sass(sass, reject_ffma2_antipair=True)
        self.assertFalse(ok_strict)
        self.assertIn("post_emit_ffma2_antipair_hazard", reason_strict)


    def test_legacy_k3_env_alias_and_explicit_disable(self) -> None:
        self.assertTrue(qcs.is_q11_cubit_sched_requested({qcs.ENV_Q11_CUBIT_SCHED_LEGACY: "1"}))
        # Explicit canonical disable overrides legacy alias (fail-closed)
        self.assertFalse(
            qcs.is_q11_cubit_sched_requested(
                {qcs.ENV_Q11_CUBIT_SCHED: "0", qcs.ENV_Q11_CUBIT_SCHED_LEGACY: "1"}
            )
        )

    def test_run_k3_launcher_and_package_exports(self) -> None:
        repo_root = Path(__file__).resolve().parents[3]
        run_k3 = (repo_root / "docker/b300/run-k3.sh").read_text(encoding="utf-8")
        self.assertIn("VLLM_MOET_Q11_CUBIT_SCHED=1", run_k3)
        self.assertIn("VLLM_MOET_Q11_CUBIT_MODE", run_k3)
        self.assertIn("VLLM_MOET_Q11_CUBIT_BIN", run_k3)
        self.assertIn("VLLM_MOET_Q11_CUBIT_TABLES", run_k3)
        init_txt = (Path(__file__).resolve().parent / "__init__.py").read_text(encoding="utf-8")
        for sym in (
            "decide_q11_cubit_sched",
            "schedule_q11_cubin",
            "schedule_q11_cubin_mode_a",
            "schedule_cubin_native_cr16",
            "schedule_cubin_native_cr19",
            "build_native_cr16_env",
            "build_native_cr19_env",
            "probe_cubit_native_cr16_capabilities",
            "probe_cubit_native_cr19_capabilities",
            "build_cubit_scheduled_shared_lib",
        ):
            self.assertIn(sym, init_txt)
        for m in (
            "native_cr16",
            "native_cr16_elide",
            "native_cr16_elide_t2",
            "native_cr19",
            "native_cr19_elide",
            "native_cr19_elide_t2",
        ):
            self.assertIn(m, run_k3)

    def test_native_cr19_and_cr16_elide_t2_routing_pure_env_probe_and_ldtm_guard(self) -> None:
        self.assertEqual(qcs.normalize_q11_cubit_mode("native_cr19"), qcs.Q11_CUBIT_MODE_NATIVE_CR19)
        self.assertEqual(qcs.normalize_q11_cubit_mode("cr19"), qcs.Q11_CUBIT_MODE_NATIVE_CR19)
        self.assertEqual(qcs.normalize_q11_cubit_mode("native"), qcs.Q11_CUBIT_MODE_NATIVE_CR19)
        self.assertEqual(qcs.normalize_q11_cubit_mode("native_cr19_elide"), qcs.Q11_CUBIT_MODE_NATIVE_CR19_ELIDE)
        self.assertEqual(qcs.normalize_q11_cubit_mode("cr19_elide"), qcs.Q11_CUBIT_MODE_NATIVE_CR19_ELIDE)
        self.assertEqual(qcs.normalize_q11_cubit_mode("native_elide"), qcs.Q11_CUBIT_MODE_NATIVE_CR19_ELIDE)
        self.assertEqual(qcs.normalize_q11_cubit_mode("native_cr19_elide_t2"), qcs.Q11_CUBIT_MODE_NATIVE_CR19_ELIDE_T2)
        self.assertEqual(qcs.normalize_q11_cubit_mode("cr19_elide_t2"), qcs.Q11_CUBIT_MODE_NATIVE_CR19_ELIDE_T2)
        self.assertEqual(qcs.normalize_q11_cubit_mode("native_elide_t2"), qcs.Q11_CUBIT_MODE_NATIVE_CR19_ELIDE_T2)
        self.assertEqual(qcs.normalize_q11_cubit_mode("native_cr16"), qcs.Q11_CUBIT_MODE_NATIVE_CR16)
        self.assertEqual(qcs.normalize_q11_cubit_mode("cr16"), qcs.Q11_CUBIT_MODE_NATIVE_CR16)
        self.assertEqual(qcs.normalize_q11_cubit_mode("native_cr16_elide"), qcs.Q11_CUBIT_MODE_NATIVE_CR16_ELIDE)
        self.assertEqual(qcs.normalize_q11_cubit_mode("cr16_elide"), qcs.Q11_CUBIT_MODE_NATIVE_CR16_ELIDE)
        self.assertEqual(qcs.normalize_q11_cubit_mode("native_cr16_elide_t2"), qcs.Q11_CUBIT_MODE_NATIVE_CR16_ELIDE_T2)
        self.assertEqual(qcs.normalize_q11_cubit_mode("cr16_elide_t2"), qcs.Q11_CUBIT_MODE_NATIVE_CR16_ELIDE_T2)

        for mode in qcs.Q11_CUBIT_NATIVE_MODES:
            self.assertEqual(
                qcs.classify_q11_symbol_sched_mode(
                    "_ZN12_GLOBAL__N_118ws_q11_gemm_kernelILi4ELi4ELi0ELb1ELi0ELi0EEE",
                    mode=mode,
                ),
                mode,
            )
            self.assertEqual(
                qcs.classify_q11_symbol_sched_mode(
                    "_ZN12_GLOBAL__N_118ws_q11_gemm_kernelILi4ELi8ELi0ELb1ELi1ELi0EEE",
                    mode=mode,
                ),
                mode,
            )
            self.assertEqual(
                qcs.classify_q11_symbol_sched_mode(
                    "_ZN12_GLOBAL__N_126ws_q11_consumer_standaloneILi4ELi8ELi1EEE",
                    mode=mode,
                ),
                mode,
            )
            self.assertEqual(
                qcs.classify_q11_symbol_sched_mode(
                    "_ZN12_GLOBAL__N_126ws_q11_consumer_standaloneILi4ELi8ELi0EEE",
                    mode=mode,
                ),
                "skip",
            )
            self.assertEqual(
                qcs.classify_q11_symbol_sched_mode(
                    "_ZN12_GLOBAL__N_118ws_gemm_kda_kernelILi1ELb1ELi0EEEvPKt",
                    mode=mode,
                ),
                mode,
            )
            self.assertEqual(
                qcs.classify_q11_symbol_sched_mode(
                    "_ZN12_GLOBAL__N_118ws_gemm_kda_kernelILi0ELb0ELi0EEEvPKt",
                    mode=mode,
                ),
                "skip",
            )

        # Verify pure Mode A env uses built-in sm103a with zero derived table / Python wrapper overrides
        nenv = qcs.build_native_cr16_env(elide_membar_fence_rb=False, sched_tier2=False, base_env={"PATH": "/usr/bin"})
        self.assertEqual(
            nenv,
            {
                "PATH": "/usr/bin",
                "CUBIT_SYNC_CLASSES": "1",
                "CUBIT_SCHED2": "1",
                "CUBIT_SCHED2_LAT": "sm103a",
                "CUBIT_SCHED2_MEMSTALL": "table",
                "CUBIT_SCHED2_LOWER": "1",
                "CUBIT_WAIT_POLICY": "1",
            },
        )
        eenv = qcs.build_native_cr16_env(elide_membar_fence_rb=True, sched_tier2=False, base_env={"PATH": "/usr/bin"})
        self.assertEqual(eenv, dict(nenv, CUBIT_ELIDE_MEMBAR_FENCE_RB="1"))
        t2env = qcs.build_native_cr16_env(elide_membar_fence_rb=True, sched_tier2=True, base_env={"PATH": "/usr/bin"})
        self.assertEqual(t2env, dict(eenv, CUBIT_SCHED_TIER2="1"))

        # Verify LDTM :R read barrier is rejected fail-closed
        bad_ldtm = "\n".join([
            ".entry bad_ldtm_k",
            "    [B------:R1:W5:Y:S01] LDTM.x32 R36, tmem[UR4] ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        ok_l, r_l = qcs.verify_mode_a_frozen_sass(bad_ldtm)
        self.assertFalse(ok_l)
        self.assertIn("post_emit_ldtm_read_bar", r_l)

        good_probe_out = "\n".join([
            ".entry q11_mode_a_capability_probe",
            "    [B------:R-:W0:-:S02] FENCE.VIEW.ASYNC.S ;",
            "    [B------:R-:W-:-:S13] R2UR.BROADCAST UR12, R2 ;",
            "    [B0-----:R0:W-:-:S02] UTCHMMA gdesc[UR12], gdesc[UR14], tmem[UR6], tmem[UR4], idesc[UR5], !UPT ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            fake_bin = tdp / "cubit_cr16_r3"
            _write_fake_cubit_script(fake_bin, probe_frozen_sass=good_probe_out)
            (tdp / "sm103a.json.gz").write_bytes(b"gz")
            (tdp / "dep_latency_sm103a.json").write_text(_valid_mode_a_dep_table_json(), encoding="utf-8")

            env_def = {
                qcs.ENV_Q11_CUBIT_SCHED: "1",
                qcs.ENV_Q11_CUBIT_MODE: "native_cr16",
                qcs.ENV_Q11_CUBIT_BIN: str(fake_bin),
                qcs.ENV_Q11_CUBIT_TABLES: td,
            }
            dec_def = qcs.decide_q11_cubit_sched(sm_arch=103, env=env_def)
            self.assertTrue(dec_def.enabled)
            self.assertEqual(dec_def.mode, qcs.Q11_CUBIT_MODE_NATIVE_CR16)
            self.assertEqual(dec_def.reason, "ok_sm103a_native_cr16")
            tag_def = qcs.compute_cubit_sched_cache_tag(dec_def)
            self.assertTrue(tag_def.startswith("cubit_native_cr16_"))

            env_el = dict(env_def, **{qcs.ENV_Q11_CUBIT_MODE: "native_cr16_elide"})
            dec_el = qcs.decide_q11_cubit_sched(sm_arch=103, env=env_el)
            self.assertTrue(dec_el.enabled)
            self.assertEqual(dec_el.mode, qcs.Q11_CUBIT_MODE_NATIVE_CR16_ELIDE)
            self.assertEqual(dec_el.reason, "ok_sm103a_native_cr16_elide")
            tag_el = qcs.compute_cubit_sched_cache_tag(dec_el)
            self.assertTrue(tag_el.startswith("cubit_native_cr16_elide_"))

            env_t2 = dict(env_def, **{qcs.ENV_Q11_CUBIT_MODE: "native_cr16_elide_t2"})
            dec_t2 = qcs.decide_q11_cubit_sched(sm_arch=103, env=env_t2)
            self.assertTrue(dec_t2.enabled)
            self.assertEqual(dec_t2.mode, qcs.Q11_CUBIT_MODE_NATIVE_CR16_ELIDE_T2)
            self.assertEqual(dec_t2.reason, "ok_sm103a_native_cr16_elide_t2")
            tag_t2 = qcs.compute_cubit_sched_cache_tag(dec_t2)
            self.assertTrue(tag_t2.startswith("cubit_native_cr16_elide_t2_"))
            self.assertEqual(len({tag_def, tag_el, tag_t2}), 3)

            env_cr19 = dict(env_def, **{qcs.ENV_Q11_CUBIT_MODE: "native_cr19"})
            dec_19 = qcs.decide_q11_cubit_sched(sm_arch=103, env=env_cr19)
            self.assertTrue(dec_19.enabled)
            self.assertEqual(dec_19.mode, qcs.Q11_CUBIT_MODE_NATIVE_CR19)
            self.assertEqual(dec_19.reason, "ok_sm103a_native_cr19")
            self.assertTrue(qcs.compute_cubit_sched_cache_tag(dec_19).startswith("cubit_native_cr19_"))

            env_cr19_t2 = dict(env_def, **{qcs.ENV_Q11_CUBIT_MODE: "native_cr19_elide_t2"})
            dec_19_t2 = qcs.decide_q11_cubit_sched(sm_arch=103, env=env_cr19_t2)
            self.assertTrue(dec_19_t2.enabled)
            self.assertEqual(dec_19_t2.mode, qcs.Q11_CUBIT_MODE_NATIVE_CR19_ELIDE_T2)
            self.assertEqual(dec_19_t2.reason, "ok_sm103a_native_cr19_elide_t2")
            self.assertTrue(qcs.compute_cubit_sched_cache_tag(dec_19_t2).startswith("cubit_native_cr19_elide_t2_"))

            for elide, t2 in ((False, False), (True, False), (True, True)):
                ok_p, r_p = qcs.probe_cubit_native_cr19_capabilities(
                    cubit_bin=str(fake_bin),
                    isa_table=str(tdp / "sm103a.json.gz"),
                    work_dir=tdp / f"p_nat_{int(elide)}_{int(t2)}",
                    elide_membar_fence_rb=elide,
                    sched_tier2=t2,
                )
                self.assertTrue(ok_p, r_p)

    def test_rd9_5tier_tcgen05_ur_up_latency_and_y1_ge12_in_mode_a(self) -> None:
        # Verify REQUIRED_MODE_A_DEP_CELLS requires all 5 RD9 tiers
        for req in (
            ("UMOV", "UTCHMMA", "u0"),
            ("UMOV", "UTCQMMA", "u1"),
            ("UIADD3", "UTCHMMA", "u1"),
            ("ULOP3", "UTCQMMA", "u1"),
            ("ULEA", "UTCHMMA", "u0"),
            ("UISETP", "UTCHMMA", "p"),
            ("UISETP", "UTCQMMA", "p"),
            ("UISETP", "UTCHMMA", "g"),
            ("UISETP", "UTCQMMA", "g"),
        ):
            self.assertIn(req, qcs.REQUIRED_MODE_A_DEP_CELLS)

        # Tier 1: UMOV -> tmem[UR6] S01:Y passes
        t1_ok = "\n".join([
            ".entry t1_ok",
            "    [B------:R-:W-:Y:S01] UMOV UR6, 0x0 ;",
            "    [B------:R-:W0:-:S02] UTCHMMA gdesc[UR12], gdesc[UR14], tmem[UR6], tmem[UR4], idesc[UR5], !UPT ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        self.assertTrue(qcs.verify_mode_a_frozen_sass(t1_ok)[0])

        # Tier 2: UMOV -> gdesc[UR14] (odd hi UR15) fails S01:Y, passes S01:- and S02:Y
        t2_bad = "\n".join([
            ".entry t2_bad",
            "    [B------:R-:W-:Y:S01] UMOV UR15, 0x0 ;",
            "    [B------:R-:W0:-:S02] UTCHMMA gdesc[UR12], gdesc[UR14], tmem[UR6], tmem[UR4], idesc[UR5], !UPT ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        ok2, r2 = qcs.verify_mode_a_frozen_sass(t2_bad)
        self.assertFalse(ok2)
        self.assertIn("rd9_tcgen05_ur_up_under_floor", r2)
        self.assertTrue(qcs.verify_mode_a_frozen_sass(t2_bad.replace("Y:S01", "-:S01"))[0])
        self.assertTrue(qcs.verify_mode_a_frozen_sass(t2_bad.replace("Y:S01", "Y:S02"))[0])

        # Tier 3: UIADD3/ULOP3/ULEA -> gdesc[UR14] fails 7c, passes 8c
        t3_bad = "\n".join([
            ".entry t3_bad",
            "    [B------:R-:W-:-:S07] ULOP3.LUT UR15, UR15, 0xf, URZ, 0xc0, !UPT ;",
            "    [B------:R-:W0:-:S02] UTCQMMA gdesc[UR12], gdesc[UR14], tmem[UR6], idesc[UR5], !UPT ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        ok3, r3 = qcs.verify_mode_a_frozen_sass(t3_bad)
        self.assertFalse(ok3)
        self.assertIn("rd9_tcgen05_ur_up_under_floor", r3)
        self.assertTrue(qcs.verify_mode_a_frozen_sass(t3_bad.replace("-:S07", "-:S08"))[0])

        # Tier 4: UISETP -> acc UP3 fails 8c, passes 9c
        t4_bad = "\n".join([
            ".entry t4_bad",
            "    [B------:R-:W-:-:S08] UISETP.NE.AND UP3, UPT, UR4, URZ, UPT ;",
            "    [B------:R-:W0:-:S02] UTCQMMA gdesc[UR12], gdesc[UR14], tmem[UR6], idesc[UR5], UP3 ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        ok4, r4 = qcs.verify_mode_a_frozen_sass(t4_bad)
        self.assertFalse(ok4)
        self.assertIn("rd9_tcgen05_ur_up_under_floor", r4)
        self.assertTrue(qcs.verify_mode_a_frozen_sass(t4_bad.replace("-:S08", "-:S09"))[0])

        # Tier 5: UISETP -> @UP0 guard fails 9c, passes 10c
        t5_bad = "\n".join([
            ".entry t5_bad",
            "    [B------:R-:W-:-:S09] UISETP.NE.AND UP0, UPT, UR4, URZ, UPT ;",
            "    [B------:R-:W0:-:S02] @UP0 UTCOMMA gdesc[UR12], gdesc[UR14], tmem[UR6], idesc[UR5], !UPT ;",
            "    [B------:R-:W-:-:S05] EXIT ;",
            ".endentry",
        ])
        ok5, r5 = qcs.verify_mode_a_frozen_sass(t5_bad)
        self.assertFalse(ok5)
        self.assertIn("rd9_tcgen05_ur_up_under_floor", r5)
        self.assertTrue(qcs.verify_mode_a_frozen_sass(t5_bad.replace("-:S09", "-:S10"))[0])

        # Universal [Y=1, S12..S15] ban
        for st in (12, 13, 14, 15):
            y_bad = f".entry y{st}\n    [B------:R-:W-:Y:S{st:02d}] UMOV UR4, 0x0 ;\n    [B------:R-:W-:-:S05] EXIT ;\n.endentry\n"
            ok_y, r_y = qcs.verify_mode_a_frozen_sass(y_bad)
            self.assertFalse(ok_y)
            self.assertIn("RD9_B300_Y1_STALL_GE12", r_y)


if __name__ == "__main__":
    unittest.main()
