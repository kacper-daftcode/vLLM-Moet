"""Opt-in B300 (`sm_103a`) `cubit_cr5` Mode B stall-tightening helper for Q11 B2 dequant kernels.

Default OFF (`VLLM_MOET_Q11_CUBIT_SCHED` unset -> zero-overhead no-op).
When explicitly opted in (`VLLM_MOET_Q11_CUBIT_SCHED=1`) on NVIDIA B300 (`sm_103a`) with a
verified `cubit` >= `f8d6288c` binary (`75`-cell `dep_latency_sm103a.json`), applies surgical
Mode B stall tightening to zero-`__raw__` Q11 B2 standalone consumer cubins (`q11_b2_4p4`,
verified `-1.213%` paired / `-1.610%` pos-aligned, `40/40` wins, `0` bad bits, `0` memcheck
errors; `q11_b2_4p8`, `-0.787%`, `37/40` wins, `0` bad bits).

Fail-closed invariants (strictly enforced before any cubin is emitted):
  1. Target architecture MUST be `sm_103a` (refuses non-`sm_103a` cleanly).
  2. Source kernel MUST contain zero `__raw__` words (opaque words break `CUBIT_DEP_VERIFY`).
  3. Never modifies barriers (`B`/`R`/`W`), yield flags (`Y`/`-`), instructions with `stall >= 12`,
     or opcodes outside the silicon-measured fixed-latency `SAFE_PRODS` whitelist (`IMAD.WIDE`
     floor kept `>= 5`).
  4. Every tightening round MUST satisfy `CUBIT_VERIFY=1`, `CUBIT_VERIFY_FLOW=1` (`0` new RAW/WAR),
     and `CUBIT_DEP_VERIFY=1` (`0` new violations vs stock V0 across all 4 `DEP_VERIFY` counters).
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from typing import Sequence

ENV_Q11_CUBIT_SCHED = "VLLM_MOET_Q11_CUBIT_SCHED"
ENV_Q11_CUBIT_BIN = "VLLM_MOET_Q11_CUBIT_BIN"
ENV_Q11_CUBIT_TABLES = "VLLM_MOET_Q11_CUBIT_TABLES"

Q11_CUBIT_MIN_SM = 103
Q11_IMAD_WIDE_MIN_STALL = 5
Q11_MAX_TOUCHABLE_STALL = 11

# Silicon-measured fixed-latency ALU/FMA/VIADD/FSEL/uniform producer whitelist on sm_103a
SAFE_PRODS: frozenset[str] = frozenset({
    "IADD3", "IMAD", "LOP3", "LEA", "SHF", "MOV", "SEL", "FSEL", "PRMT", "VIADD",
    "FADD", "FMUL", "FFMA", "FMNMX", "FMNMX3", "FADD2", "FMUL2", "FFMA2",
    "HFMA2", "HMUL2", "HADD2", "F2FP", "I2FP",
    "UIADD3", "ULEA", "USHF", "ULOP3", "UIMAD", "UMOV",
})

_INLINE_LBL_RE = re.compile(r"^\s*([A-Za-z0-9_.$]+):\s*(.*)$")
_WORD_RE = re.compile(r"^(.*\[B([0-5-]{6}):R([0-5-]):W([0-5-]):([Y-]):S)(\d\d)(\]\s*)(.*)$")
_DEP_RE = re.compile(
    r"DEP_VERIFY (\d+) below a table cell, (\d+) waits closer than the arming distance "
    r"to their barrier's setter, (\d+) below a resource spacing, (\d+) below a default"
)
_FLOW_RE = re.compile(
    r"CUBIT_VERIFY_FLOW: (\d+) unprotected RAW, (\d+) broken WAR, (\d+) recycle-stale"
)


@dataclass(frozen=True)
class Q11CubitSchedDecision:
    enabled: bool
    reason: str
    sm_arch: int
    cubit_bin: str | None = None
    isa_table: str | None = None
    dep_table: str | None = None


@dataclass(frozen=True)
class Q11ModeBResult:
    applied: bool
    reason: str
    n_edits: int
    v0_stall: int
    new_stall: int
    v0_loop_stall: int
    new_loop_stall: int
    out_cubin: Path | None = None
    sha256: str | None = None


def is_q11_cubit_sched_requested(env: dict[str, str] | None = None) -> bool:
    e = os.environ if env is None else env
    return e.get(ENV_Q11_CUBIT_SCHED, "").strip().lower() in {"1", "true", "yes", "on"}


def decide_q11_cubit_sched(
    *,
    sm_arch: int,
    env: dict[str, str] | None = None,
) -> Q11CubitSchedDecision:
    """Fail-closed policy check for opt-in Q11 Mode B stall tightening on B300 (`sm_103a`)."""
    e = os.environ if env is None else env
    if not is_q11_cubit_sched_requested(e):
        return Q11CubitSchedDecision(
            enabled=False,
            reason="disabled_by_default (set VLLM_MOET_Q11_CUBIT_SCHED=1 to opt in)",
            sm_arch=sm_arch,
        )
    if int(sm_arch) != Q11_CUBIT_MIN_SM:
        return Q11CubitSchedDecision(
            enabled=False,
            reason=f"unsupported_arch sm_{sm_arch} (requires sm_103a)",
            sm_arch=sm_arch,
        )
    cubit_bin = e.get(ENV_Q11_CUBIT_BIN, "").strip()
    tables_dir = e.get(ENV_Q11_CUBIT_TABLES, "").strip()
    if not cubit_bin or not Path(cubit_bin).is_file():
        return Q11CubitSchedDecision(
            enabled=False,
            reason=f"missing_cubit_bin (set {ENV_Q11_CUBIT_BIN})",
            sm_arch=sm_arch,
        )
    if not tables_dir:
        return Q11CubitSchedDecision(
            enabled=False,
            reason=f"missing_tables_dir (set {ENV_Q11_CUBIT_TABLES})",
            sm_arch=sm_arch,
        )
    isa = Path(tables_dir) / "sm103a.json.gz"
    dep = Path(tables_dir) / "dep_latency_sm103a.json"
    if not isa.is_file() or not dep.is_file():
        return Q11CubitSchedDecision(
            enabled=False,
            reason=f"missing_sm103a_tables in {tables_dir}",
            sm_arch=sm_arch,
        )
    return Q11CubitSchedDecision(
        enabled=True,
        reason="ok_sm103a_mode_b",
        sm_arch=sm_arch,
        cubit_bin=cubit_bin,
        isa_table=str(isa),
        dep_table=str(dep),
    )


def base_opcode(op_text: str) -> str:
    toks = op_text.split()
    if not toks:
        return ""
    op = toks[1] if (toks[0].startswith("@") and len(toks) > 1) else toks[0]
    return op.split(".")[0]


def parse_frozen_sass(text: str) -> tuple[list[str], list[tuple[int, int, str, str, str, str, str]], list[bool]]:
    """Parse frozen SASS lines into (lines, insns, in_loop). `__raw__` words receive stall = -1."""
    lines = text.splitlines()
    insns: list[tuple[int, int, str, str, str, str, str]] = []
    labels: dict[str, int] = {}
    for li, line in enumerate(lines):
        s = line.strip()
        if not s or s.startswith(".") or s.startswith("//"):
            continue
        lm = _INLINE_LBL_RE.match(s)
        if lm and not s.startswith("["):
            labels[lm.group(1)] = len(insns)
            s = lm.group(2).strip()
            if not s:
                continue
        wm = _WORD_RE.match(line)
        if wm:
            insns.append((
                li,
                int(wm.group(6)),
                wm.group(5),
                wm.group(4),
                wm.group(3),
                wm.group(2),
                wm.group(8).rstrip(";").strip(),
            ))
        elif s.startswith("__raw__"):
            insns.append((li, -1, "-", "-", "-", "------", s))
    in_loop = [False] * len(insns)
    for idx, it in enumerate(insns):
        txt = it[6]
        if "BRA" in txt or "JMP" in txt:
            for tok in re.findall(r"[A-Za-z0-9_.$]+", txt):
                if tok in labels and labels[tok] <= idx:
                    for j in range(labels[tok], idx + 1):
                        in_loop[j] = True
    return lines, insns, in_loop


def select_mode_b_candidates(
    insns: Sequence[tuple[int, int, str, str, str, str, str]],
    in_loop: Sequence[bool],
    *,
    min_stall: int = 1,
) -> list[int]:
    """Return eligible instruction indices ordered hot-loop first, largest stall first."""
    cands: list[int] = []
    for i, it in enumerate(insns):
        _li, st, _y, wb, rb, _bw, txt = it
        if st <= min_stall or st > Q11_MAX_TOUCHABLE_STALL:
            continue
        if wb != "-" or rb != "-":
            continue
        if base_opcode(txt) not in SAFE_PRODS:
            continue
        cands.append(i)
    cands.sort(key=lambda i: (0 if in_loop[i] else 1, -insns[i][1], i))
    return cands


def compute_safe_target_stall(op_text: str, cur_stall: int, slack: int, min_stall: int = 1) -> int:
    """Compute conservative Mode B target stall honoring the IMAD.WIDE floor >= 5."""
    floor_i = Q11_IMAD_WIDE_MIN_STALL if "IMAD.WIDE" in op_text else min_stall
    if slack <= 0:
        return cur_stall
    return max(floor_i, cur_stall - slack)


def render_frozen_with_stalls(
    lines: Sequence[str],
    insns: Sequence[tuple[int, int, str, str, str, str, str]],
    stalls_vec: Sequence[int],
) -> str:
    out_l = list(lines)
    for idx, it in enumerate(insns):
        if it[1] < 0:
            continue
        li = it[0]
        if stalls_vec[idx] != it[1]:
            m = _WORD_RE.match(out_l[li])
            if m is None:
                raise ValueError(f"failed to re-render frozen line {li}: {out_l[li]}")
            out_l[li] = f"{m.group(1)}{stalls_vec[idx]:02d}{m.group(7)}{m.group(8)}"
    return "\n".join(out_l) + "\n"


def tighten_q11_cubin_mode_b(
    *,
    base_cubin: Path,
    symbol: str,
    out_cubin: Path,
    work_dir: Path,
    decision: Q11CubitSchedDecision,
    min_stall: int = 1,
) -> Q11ModeBResult:
    """Apply verified Mode B stall tightening to a zero-`__raw__` sm_103a Q11 cubin."""
    if not decision.enabled or not decision.cubit_bin or not decision.isa_table or not decision.dep_table:
        return Q11ModeBResult(False, decision.reason, 0, 0, 0, 0, 0)

    work_dir.mkdir(parents=True, exist_ok=True)
    v0_sass = work_dir / "v0.frozen.sass"
    base_env = {"PATH": os.environ.get("PATH", ""), "HOME": os.environ.get("HOME", "/root")}
    subprocess.run(
        [decision.cubit_bin, "disassemble", "-t", decision.isa_table, "--frozen", "-k", symbol, str(base_cubin), "-o", str(v0_sass)],
        check=True, capture_output=True, text=True, env=base_env,
    )
    lines, insns, in_loop = parse_frozen_sass(v0_sass.read_text())
    if any(it[1] < 0 for it in insns):
        return Q11ModeBResult(False, "refused_opaque_raw_instructions", 0, 0, 0, 0, 0)

    n = len(insns)
    cells_f = work_dir / "cells.jsonl"

    def run_verify(sass_p: Path):
        if cells_f.exists():
            cells_f.unlink()
        env = dict(
            base_env,
            CUBIT_SYNC_CLASSES="1",
            CUBIT_DEP_TABLE=decision.dep_table,
            CUBIT_DEP_VERIFY="1",
            CUBIT_VERIFY="1",
            CUBIT_VERIFY_FLOW="1",
            CUBIT_HAZ="1",
            CUBIT_DEP_CELLS=str(cells_f),
        )
        r = subprocess.run(
            [decision.cubit_bin, "asm", str(sass_p), "-t", decision.isa_table, "-o", "/dev/null"],
            capture_output=True, text=True, env=env,
        )
        log = r.stdout + "\n" + r.stderr
        dep = [list(map(int, m)) for m in _DEP_RE.findall(log)]
        fl = [list(map(int, m)) for m in _FLOW_RE.findall(log)]
        edges = [json.loads(l) for l in cells_f.read_text().splitlines() if l.strip()] if cells_f.exists() else []
        return r.returncode == 0, (dep[0] if dep else [-1, -1, -1, -1]), (fl[0] if fl else [-1, -1, -1]), edges

    ok0, dep0, fl0, cur_edges = run_verify(v0_sass)
    if not ok0:
        return Q11ModeBResult(False, "v0_verify_failed", 0, 0, 0, 0, 0)

    cands = select_mode_b_candidates(insns, in_loop, min_stall=min_stall)
    v0_stalls = [it[1] for it in insns]
    cur_stalls = list(v0_stalls)
    trial_p = work_dir / "trial.sass"

    for _rnd in range(6):
        sl_arr = [99] * n
        for e in cur_edges:
            p, c, need, have = e["prod"], e["cons"], e["need"], e["have"]
            if p < c:
                sl = have - need
                for j in range(p, c):
                    if sl < sl_arr[j]:
                        sl_arr[j] = sl
            else:
                sl_arr[p] = 0
        proposed: list[tuple[int, int]] = []
        last_i = -10
        for i in cands:
            if sl_arr[i] > 0 and cur_stalls[i] > min_stall and (i - last_i) >= 4:
                new_s = compute_safe_target_stall(insns[i][6], cur_stalls[i], sl_arr[i], min_stall=min_stall)
                if new_s < cur_stalls[i]:
                    proposed.append((i, new_s))
                    last_i = i
        if not proposed:
            break
        trial = list(cur_stalls)
        for i, ns in proposed:
            trial[i] = ns
        trial_p.write_text(render_frozen_with_stalls(lines, insns, trial))
        ok_t, dep_t, fl_t, edges_t = run_verify(trial_p)
        if ok_t and all(dep_t[k] <= dep0[k] for k in range(4)) and fl_t[0] <= fl0[0] and fl_t[1] <= fl0[1]:
            cur_stalls = trial
            cur_edges = edges_t
        else:
            any_ok = False
            for i, ns in proposed:
                trial1 = list(cur_stalls)
                trial1[i] = ns
                trial_p.write_text(render_frozen_with_stalls(lines, insns, trial1))
                ok1, dep1, fl1, edges1 = run_verify(trial_p)
                if ok1 and all(dep1[k] <= dep0[k] for k in range(4)) and fl1[0] <= fl0[0] and fl1[1] <= fl0[1]:
                    cur_stalls = trial1
                    cur_edges = edges1
                    any_ok = True
            if not any_ok:
                break

    final_sass = work_dir / "tight.frozen.sass"
    final_sass.write_text(render_frozen_with_stalls(lines, insns, cur_stalls))
    env = dict(
        base_env,
        CUBIT_SYNC_CLASSES="1",
        CUBIT_DEP_TABLE=decision.dep_table,
        CUBIT_DEP_VERIFY="1",
        CUBIT_VERIFY="1",
        CUBIT_VERIFY_FLOW="1",
        CUBIT_HAZ="1",
    )
    rf = subprocess.run(
        [decision.cubit_bin, "asm", str(final_sass), "-T", str(base_cubin), "-k", symbol, "-t", decision.isa_table, "-o", str(out_cubin)],
        capture_output=True, text=True, env=env,
    )
    if rf.returncode != 0:
        return Q11ModeBResult(False, f"final_asm_failed: {rf.stderr[:200]}", 0, sum(v0_stalls), sum(v0_stalls), 0, 0)

    n_edits = sum(1 for i in range(n) if cur_stalls[i] != v0_stalls[i])
    v0_loop = sum(v0_stalls[i] for i in range(n) if in_loop[i])
    new_loop = sum(cur_stalls[i] for i in range(n) if in_loop[i])
    return Q11ModeBResult(
        applied=n_edits > 0,
        reason="ok" if n_edits > 0 else "no_tightenable_slack",
        n_edits=n_edits,
        v0_stall=sum(v0_stalls),
        new_stall=sum(cur_stalls),
        v0_loop_stall=v0_loop,
        new_loop_stall=new_loop,
        out_cubin=out_cubin,
        sha256=hashlib.sha256(out_cubin.read_bytes()).hexdigest(),
    )
