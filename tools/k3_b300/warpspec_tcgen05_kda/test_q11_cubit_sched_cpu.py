"""CPU unit tests for opt-in B300 (sm_103a) Q11 cubit_cr5 Mode B stall tightening."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

_MOD_PATH = Path(__file__).resolve().parent / "q11_cubit_sched.py"
_SPEC = importlib.util.spec_from_file_location("q11_cubit_sched", _MOD_PATH)
assert _SPEC is not None and _SPEC.loader is not None
qcs = importlib.util.module_from_spec(_SPEC)
sys.modules["q11_cubit_sched"] = qcs
_SPEC.loader.exec_module(qcs)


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


if __name__ == "__main__":
    unittest.main()
