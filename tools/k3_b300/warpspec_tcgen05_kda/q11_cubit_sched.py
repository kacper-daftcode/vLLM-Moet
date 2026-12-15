"""Opt-in B300 (`sm_103a`) `cubit` Mode A (`S3_wp1`) and Mode B scheduling helpers for Q11 kernels.

Default OFF (`VLLM_MOET_Q11_CUBIT_SCHED` unset -> zero-overhead no-op).
When explicitly opted in (`VLLM_MOET_Q11_CUBIT_SCHED=1`) on NVIDIA B300 (`sm_103a`):

  - `mode="mode_b"` (default when `VLLM_MOET_Q11_CUBIT_MODE` is unset, preserving existing
    behavior): applies surgical Mode B stall tightening to zero-`__raw__` Q11 B2 standalone
    consumer cubins (`q11_b2_4p4`, verified `-1.213%`, `40/40` wins, `0` bad bits, `0` memcheck
    errors; `q11_b2_4p8`, `-0.769%`..`-1.461%`, `0` bad bits).
  - `mode="fused_mode_a"`: schedules zero-`__raw__` fused Q11 `tcgen05` (`UTCHMMA`) cubins with
    unmodified `cubit` (`>= 1db90d44`, `724`-cell `dep_latency_sm103a.json` carrying `R2UR` /
    uniform-ALU -> `tcgen05` latency floors and async-proxy `TOKEN_FENCE` waits on `UTC*` ops)
    under `CUBIT_SYNC_CLASSES=1 CUBIT_SCHED2=1 CUBIT_SCHED2_LAT=<table_path>
    CUBIT_SCHED2_MEMSTALL=table CUBIT_SCHED2_LOWER=1 CUBIT_WAIT_POLICY=1` (verified on B300
    `sm_103a` cold-L2 40-pair `AB`/`BA`, `0` bad bits, `0` memcheck errors, `0` new Xids:
    `K=7168 B1 4+4` `-1.659%` `40/40` wins, `K=7168 B2 4+4` `-1.650%` `40/40` wins,
    `K=3584 B1 4+4` `-0.542%` `35/40` wins, `K=3584 B2 4+8` `-0.885%` `40/40` wins).
  - `mode="auto"`: routes winning fused Q11 `tcgen05` kernels to Mode A (`fused_mode_a`),
    standalone Q11 B2 consumers to Mode B (`mode_b`), and leaves other kernels untouched.

Fail-closed invariants (strictly enforced before any cubin is emitted):
  1. Target architecture MUST be `sm_103a` (refuses non-`sm_103a` cleanly).
  2. Source kernel MUST contain zero `__raw__` words (opaque words break `CUBIT_DEP_VERIFY`).
  3. Mode B never modifies barriers (`B`/`R`/`W`), yield flags (`Y`/`-`), instructions with
     `stall >= 12`, or opcodes outside the silicon-measured fixed-latency `SAFE_PRODS` whitelist
     (`IMAD.WIDE` floor kept `>= 5`), and requires `0` new RAW/WAR or `DEP_VERIFY` regressions.
  4. Mode A refuses unless `dep_latency_sm103a.json` contains all required `R2UR`/`UIADD3 ->
     tcgen05` floor cells (`L >= 13` for Stage-0 `R2UR -> UTC*/LDTM`, `L >= 9` for
     `UIADD3 -> UTCQMMA u0`) AND the `cubit` binary passes a live synthetic capability probe
     verifying both `R2UR -> UTCHMMA` `S13 no-Y` and `FENCE.VIEW.ASYNC.S -> UTCHMMA` barrier
     wait under `CUBIT_WAIT_POLICY=1`. Every emitted Mode A cubin MUST satisfy
     `DEP_VERIFY == [0, 0, 0, 0]`, `CUBIT_VERIFY_FLOW` `0` RAW / `0` WAR, `0` `__raw__`,
     `0` yield flags on stalls `>= 12`, and `0` unwaited `FENCE.VIEW.ASYNC -> UTC*` edges.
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
ENV_Q11_CUBIT_SCHED_LEGACY = "VLLM_MOET_K3_Q11_CUBIT_SCHED"
ENV_Q11_CUBIT_BIN = "VLLM_MOET_Q11_CUBIT_BIN"
ENV_Q11_CUBIT_TABLES = "VLLM_MOET_Q11_CUBIT_TABLES"
ENV_Q11_CUBIT_MODE = "VLLM_MOET_Q11_CUBIT_MODE"

Q11_CUBIT_MODE_B = "mode_b"
Q11_CUBIT_MODE_FUSED_A = "fused_mode_a"
Q11_CUBIT_MODE_AUTO = "auto"
Q11_CUBIT_MODE_NATIVE_CR16 = "native_cr16"
Q11_CUBIT_MODE_NATIVE_CR16_ELIDE = "native_cr16_elide"
Q11_CUBIT_MODE_NATIVE_CR16_ELIDE_T2 = "native_cr16_elide_t2"
Q11_CUBIT_MODE_NATIVE_CR19 = "native_cr19"
Q11_CUBIT_MODE_NATIVE_CR19_ELIDE = "native_cr19_elide"
Q11_CUBIT_MODE_NATIVE_CR19_ELIDE_T2 = "native_cr19_elide_t2"
Q11_CUBIT_NATIVE_CR16_MODES: tuple[str, ...] = (
    Q11_CUBIT_MODE_NATIVE_CR16,
    Q11_CUBIT_MODE_NATIVE_CR16_ELIDE,
    Q11_CUBIT_MODE_NATIVE_CR16_ELIDE_T2,
)
Q11_CUBIT_NATIVE_CR19_MODES: tuple[str, ...] = (
    Q11_CUBIT_MODE_NATIVE_CR19,
    Q11_CUBIT_MODE_NATIVE_CR19_ELIDE,
    Q11_CUBIT_MODE_NATIVE_CR19_ELIDE_T2,
)
Q11_CUBIT_NATIVE_MODES: tuple[str, ...] = (
    *Q11_CUBIT_NATIVE_CR16_MODES,
    *Q11_CUBIT_NATIVE_CR19_MODES,
)
Q11_CUBIT_VALID_MODES: tuple[str, ...] = (
    Q11_CUBIT_MODE_B,
    Q11_CUBIT_MODE_FUSED_A,
    Q11_CUBIT_MODE_AUTO,
    *Q11_CUBIT_NATIVE_MODES,
)

Q11_CUBIT_MIN_SM = 103
Q11_IMAD_WIDE_MIN_STALL = 5
Q11_FFMA2_ANTIPAIR_MIN_STALL = 2  # B300 sm_103a: FFMA2 x IMAD/HFMA2 has 0% overlap (2-cy occupancy)
Q11_MAX_TOUCHABLE_STALL = 11

# B300 (sm_103a) packed FP32 vs IMAD/HFMA2 0%-overlap anti-pairing sets
PACKED_FP32_OPS: frozenset[str] = frozenset({"FFMA2", "FMUL2", "FADD2"})
FFMA2_ANTI_PAIR_OPS: frozenset[str] = frozenset({"IMAD", "HFMA2", "HMUL2", "HADD2"})

# Required sm_103a silicon-verified dependency cells for Mode A on tcgen05 kernels:
# (producer, consumer, role) -> minimum required latency L.
# Covers Stage-0 R2UR (13c) plus the RD9 5-tier tcgen05 UR/UP latency floors:
# UMOV->tmem 1c, UMOV->gdesc 2c, UIADD3/ULOP3/ULEA->gdesc 8c, UISETP->acc 9c, UISETP->@UPx guard 10c.
REQUIRED_MODE_A_DEP_CELLS: dict[tuple[str, str, str], int] = {
    ("R2UR", "UTCHMMA", "u0"): 13,
    ("R2UR", "UTCQMMA", "u0"): 13,
    ("R2UR", "UTCBAR", "u0"): 13,
    ("R2UR", "UTCCP", "u0"): 13,
    ("R2UR", "UTCATOMSWS", "u1"): 13,
    ("R2UR", "LDTM", "u1"): 13,
    ("UMOV", "UTCHMMA", "u0"): 2,
    ("UMOV", "UTCHMMA", "u1"): 2,
    ("UMOV", "UTCQMMA", "u0"): 2,
    ("UMOV", "UTCQMMA", "u1"): 2,
    ("UIADD3", "UTCHMMA", "u0"): 8,
    ("UIADD3", "UTCHMMA", "u1"): 8,
    ("UIADD3", "UTCQMMA", "u0"): 9,
    ("UIADD3", "UTCQMMA", "u1"): 8,
    ("ULOP3", "UTCHMMA", "u0"): 8,
    ("ULOP3", "UTCHMMA", "u1"): 8,
    ("ULOP3", "UTCQMMA", "u0"): 8,
    ("ULOP3", "UTCQMMA", "u1"): 8,
    ("ULEA", "UTCHMMA", "u0"): 8,
    ("ULEA", "UTCHMMA", "u1"): 8,
    ("ULEA", "UTCQMMA", "u0"): 8,
    ("ULEA", "UTCQMMA", "u1"): 8,
    ("UISETP", "UTCHMMA", "p"): 9,
    ("UISETP", "UTCQMMA", "p"): 9,
    ("UISETP", "UTCHMMA", "g"): 10,
    ("UISETP", "UTCQMMA", "g"): 10,
}

_TCGEN05_LAT_CONSUMERS: frozenset[str] = frozenset({
    "UTCQMMA", "UTCHMMA", "UTCOMMA", "UTCMMA", "UTCIMMA", "UTCBAR",
})
_UDP_ALU_PRODS: frozenset[str] = frozenset({
    "UIADD3", "ULOP3", "ULEA", "UIMAD", "USHF", "USEL", "UPRMT",
})
_UPRED_PRODS: frozenset[str] = frozenset({"UISETP", "UFSETP", "UPLOP3"})
_GDESC_UR_RE = re.compile(r"\bgdesc\[(UR\d+)\]", re.IGNORECASE)
_TMEM_UR_RE = re.compile(r"\btmem\[(UR\d+)\]", re.IGNORECASE)
_GUARD_UP_RE = re.compile(r"^@!?(UP\d+)\b", re.IGNORECASE)
_UP_OP_RE = re.compile(r"(?<![A-Za-z0-9_])!?(UP\d+)\b", re.IGNORECASE)

# Silicon-measured fixed-latency ALU/FMA/VIADD/FSEL/uniform producer whitelist on sm_103a
SAFE_PRODS: frozenset[str] = frozenset({
    "IADD3", "IMAD", "LOP3", "LEA", "SHF", "MOV", "SEL", "FSEL", "PRMT", "VIADD",
    "FADD", "FMUL", "FFMA", "FMNMX", "FMNMX3", "FADD2", "FMUL2", "FFMA2",
    "HFMA2", "HMUL2", "HADD2", "F2FP", "I2FP",
    "UIADD3", "ULEA", "USHF", "ULOP3", "UIMAD", "UMOV",
})

_FUSED_KERNEL_KINDS: frozenset[str] = frozenset({
    "fused_q11",
    "fused_b1",
    "fused_b2",
    "fused_tcgen05",
})
_STANDALONE_B2_KINDS: frozenset[str] = frozenset({
    "standalone_b2",
    "st_b2",
    "b2_standalone",
})

_INLINE_LBL_RE = re.compile(r"^\s*([A-Za-z0-9_.$]+):\s*(.*)$")
_WORD_RE = re.compile(r"^(.*\[B([0-5-]{6}):R([0-5-]):W([0-5-]):([Y-]):S)(\d\d)(\]\s*)(.*)$")
_STRIP_CTRL_RE = re.compile(r"\[B[0-5-]{6}:R[0-5-]:W[0-5-]:[Y-]:S\d\d\]\s*")
_DEP_RE = re.compile(
    r"DEP_VERIFY (\d+) below a table cell, (\d+) waits closer than the arming distance "
    r"to their barrier's setter, (\d+) below a resource spacing, (\d+) below a default"
)
_FLOW_RE = re.compile(
    r"CUBIT_VERIFY_FLOW: (\d+) unprotected RAW, (\d+) broken WAR, (\d+) recycle-stale"
)
_TIER2_RE = re.compile(
    r"tier2 reorder:\s*(\d+)/(\d+) block\(s\) reordered,\s*(\d+) insn\(s\) moved,\s*"
    r"span (\d+) -> (\d+) \(([+-]?\d+) cyc\),\s*peak R (\d+) -> (\d+),\s*"
    r"UR (\d+) -> (\d+) \((\d+) spills\)"
)
_R2UR_DST_RE = re.compile(r"R2UR(?:\.BROADCAST)?\s+(UR\d+)")

_MODE_A_CAPABILITY_PROBE_SASS = """\
.entry q11_mode_a_capability_probe
    .reg R0-R15
    .param ptr out
    MOV R2, 0x0 ;
    UMOV UR4, 0x0 ;
    UMOV UR5, 0x0 ;
    UMOV UR6, 0x0 ;
    UMOV UR12, 0x0 ;
    UMOV UR13, 0x0 ;
    UMOV UR14, 0x0 ;
    UMOV UR15, 0x0 ;
    STS.128 [R2+0x200], R4 ;
    MEMBAR.ALL.CTA ;
    FENCE.VIEW.ASYNC.S ;
    R2UR.BROADCAST UR12, R2 ;
    UTCHMMA gdesc[UR12], gdesc[UR14], tmem[UR6], tmem[UR4], idesc[UR5], !UPT ;
    BAR.SYNC.DEFER_BLOCKING 0x1, 0x400 ;
    EXIT ;
.endentry
"""


@dataclass(frozen=True)
class Q11CubitSchedDecision:
    enabled: bool
    reason: str
    sm_arch: int
    cubit_bin: str | None = None
    isa_table: str | None = None
    dep_table: str | None = None
    mode: str = Q11_CUBIT_MODE_B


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


@dataclass(frozen=True)
class Q11ModeAResult:
    applied: bool
    reason: str
    mode: str
    v0_stall: int
    new_stall: int
    v0_loop_stall: int
    new_loop_stall: int
    dep_verify: tuple[int, int, int, int] = (-1, -1, -1, -1)
    verify_flow: tuple[int, int, int] = (-1, -1, -1)
    out_cubin: Path | None = None
    sha256: str | None = None
    tier2_stats: dict[str, int] | None = None


def is_q11_cubit_sched_requested(env: dict[str, str] | None = None) -> bool:
    e = os.environ if env is None else env
    raw = e.get(ENV_Q11_CUBIT_SCHED)
    if raw is None or not raw.strip():
        raw = e.get(ENV_Q11_CUBIT_SCHED_LEGACY, "")
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def normalize_q11_cubit_mode(
    mode: str | None = None,
    env: dict[str, str] | None = None,
) -> str | None:
    """Resolve requested scheduling mode ('mode_b', 'fused_mode_a', 'auto', 'native_cr16*', or 'native_cr19*'); None if invalid."""
    e = os.environ if env is None else env
    raw = e.get(ENV_Q11_CUBIT_MODE, "") if mode is None else mode
    norm = str(raw).strip().lower()
    if norm in ("", "mode_b", "modeb", "b"):
        return Q11_CUBIT_MODE_B
    if norm in ("fused_mode_a", "mode_a", "modea", "s3_wp1", "a"):
        return Q11_CUBIT_MODE_FUSED_A
    if norm == "auto":
        return Q11_CUBIT_MODE_AUTO
    if norm in ("native_cr19", "cr19", "native"):
        return Q11_CUBIT_MODE_NATIVE_CR19
    if norm in ("native_cr19_elide", "cr19_elide", "native_elide"):
        return Q11_CUBIT_MODE_NATIVE_CR19_ELIDE
    if norm in ("native_cr19_elide_t2", "cr19_elide_t2", "native_elide_t2"):
        return Q11_CUBIT_MODE_NATIVE_CR19_ELIDE_T2
    if norm in ("native_cr16", "cr16"):
        return Q11_CUBIT_MODE_NATIVE_CR16
    if norm in ("native_cr16_elide", "cr16_elide"):
        return Q11_CUBIT_MODE_NATIVE_CR16_ELIDE
    if norm in ("native_cr16_elide_t2", "cr16_elide_t2"):
        return Q11_CUBIT_MODE_NATIVE_CR16_ELIDE_T2
    return None


def classify_q11_symbol_sched_mode(symbol: str, *, mode: str = Q11_CUBIT_MODE_AUTO) -> str:
    """Classify a mangled Q11/KDA kernel symbol for `auto` or `native_cr16*` routing.

    Returns:
      - Under `mode in ('native_cr16', 'native_cr16_elide', 'native_cr16_elide_t2')` (100% pure
        native Rust `cubit_cr16`, zero Python SASS rewriting): `mode` for ALL 16 fused Q11
        `tcgen05` 4+4/4+8 kernels (`ws_q11_gemm_kernel` with `FUSED=true`), ALL 3 standalone Q11
        B2 dequant consumers (`ws_q11_consumer_standalone` with `KIND=1`), and ALL 4 fused KDA
        kernels (`ws_gemm_kda_kernel` with `FUSED=true`); `'skip'` for all other symbols.
      - Under `mode='auto'` (default): `'fused_mode_a'` for fused Q11 `tcgen05` 4+4 / 4+8 kernels,
        `'mode_b'` for standalone Q11 B2 dequant consumers, `'skip'` for other kernels (`gemm_r0`,
        `kda_fused`, standalone B1, etc.).
    """
    if mode in Q11_CUBIT_NATIVE_MODES:
        if "ws_q11_gemm_kernel" in symbol:
            if "ELb1E" in symbol and ("ILi4ELi4E" in symbol or "ILi4ELi8E" in symbol):
                return mode
            return "skip"
        if "ws_gemm_kda_kernel" in symbol:
            if "ELb1E" in symbol:
                return mode
            return "skip"
        if "ws_q11_consumer_standalone" in symbol and "ELi1EE" in symbol:
            return mode
        return "skip"

    if "ws_q11_gemm_kernel" in symbol:
        if "ELb1E" in symbol and ("ILi4ELi4E" in symbol or "ILi4ELi8E" in symbol):
            return Q11_CUBIT_MODE_FUSED_A
        return "skip"
    if "ws_q11_consumer_standalone" in symbol:
        if "ELi1EE" in symbol:
            return Q11_CUBIT_MODE_B
        return "skip"
    return "skip"


def validate_sm103a_dep_table_for_mode_a(dep_table_path: Path) -> tuple[bool, str]:
    """Fail-closed validation that `dep_latency_sm103a.json` carries tcgen05 R2UR/UIADD3 floors."""
    try:
        data = json.loads(dep_table_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return False, f"invalid_dep_table_json: {exc}"
    if not isinstance(data, dict):
        return False, "invalid_dep_table_root"
    if data.get("arch") != "sm_103a":
        return False, f"dep_table_arch_mismatch: {data.get('arch')!r}"
    cells = data.get("cells")
    if not isinstance(cells, list):
        return False, "dep_table_missing_cells_list"

    found: dict[tuple[str, str, str], int] = {}
    for entry in cells:
        if not isinstance(entry, dict):
            continue
        key = (
            str(entry.get("producer", "")),
            str(entry.get("consumer", "")),
            str(entry.get("role", "")),
        )
        lat = entry.get("L")
        if isinstance(lat, int):
            prev = found.get(key)
            found[key] = lat if prev is None else max(prev, lat)

    missing: list[str] = []
    for req_key, min_lat in REQUIRED_MODE_A_DEP_CELLS.items():
        got = found.get(req_key)
        if got is None or got < min_lat:
            missing.append(f"{req_key[0]}->{req_key[1]}:{req_key[2]} (need>={min_lat}, got={got})")
    if missing:
        return False, "dep_table_missing_tcgen05_cells: " + ", ".join(missing)
    return True, "ok"


def decide_q11_cubit_sched(
    *,
    sm_arch: int,
    mode: str | None = None,
    kernel_kind: str | None = None,
    env: dict[str, str] | None = None,
) -> Q11CubitSchedDecision:
    """Fail-closed policy check for opt-in Q11 `cubit` scheduling on B300 (`sm_103a`)."""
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

    resolved_mode = normalize_q11_cubit_mode(mode=mode, env=e)
    if resolved_mode is None:
        raw_mode = e.get(ENV_Q11_CUBIT_MODE, "") if mode is None else mode
        return Q11CubitSchedDecision(
            enabled=False,
            reason=f"invalid_mode {raw_mode!r} (expected one of {Q11_CUBIT_VALID_MODES})",
            sm_arch=sm_arch,
        )

    if resolved_mode == Q11_CUBIT_MODE_AUTO and kernel_kind is not None:
        kk = str(kernel_kind).strip().lower()
        if kk in _FUSED_KERNEL_KINDS:
            resolved_mode = Q11_CUBIT_MODE_FUSED_A
        elif kk in _STANDALONE_B2_KINDS:
            resolved_mode = Q11_CUBIT_MODE_B
        else:
            return Q11CubitSchedDecision(
                enabled=False,
                reason=f"auto_skip_non_beneficial_kernel {kk}",
                sm_arch=sm_arch,
                mode=Q11_CUBIT_MODE_AUTO,
            )

    cubit_bin = e.get(ENV_Q11_CUBIT_BIN, "").strip()
    tables_dir = e.get(ENV_Q11_CUBIT_TABLES, "").strip()
    if not cubit_bin or not Path(cubit_bin).is_file():
        return Q11CubitSchedDecision(
            enabled=False,
            reason=f"missing_cubit_bin (set {ENV_Q11_CUBIT_BIN})",
            sm_arch=sm_arch,
            mode=resolved_mode,
        )
    if not tables_dir:
        return Q11CubitSchedDecision(
            enabled=False,
            reason=f"missing_tables_dir (set {ENV_Q11_CUBIT_TABLES})",
            sm_arch=sm_arch,
            mode=resolved_mode,
        )
    isa = Path(tables_dir) / "sm103a.json.gz"
    dep = Path(tables_dir) / "dep_latency_sm103a.json"
    if not isa.is_file() or not dep.is_file():
        return Q11CubitSchedDecision(
            enabled=False,
            reason=f"missing_sm103a_tables in {tables_dir}",
            sm_arch=sm_arch,
            mode=resolved_mode,
        )

    if resolved_mode in (
        Q11_CUBIT_MODE_FUSED_A,
        Q11_CUBIT_MODE_AUTO,
        *Q11_CUBIT_NATIVE_MODES,
    ):
        dep_ok, dep_reason = validate_sm103a_dep_table_for_mode_a(dep)
        if not dep_ok:
            return Q11CubitSchedDecision(
                enabled=False,
                reason=dep_reason,
                sm_arch=sm_arch,
                cubit_bin=cubit_bin,
                isa_table=str(isa),
                dep_table=str(dep),
                mode=resolved_mode,
            )

    reason_by_mode = {
        Q11_CUBIT_MODE_B: "ok_sm103a_mode_b",
        Q11_CUBIT_MODE_FUSED_A: "ok_sm103a_fused_mode_a",
        Q11_CUBIT_MODE_AUTO: "ok_sm103a_auto",
        Q11_CUBIT_MODE_NATIVE_CR16: "ok_sm103a_native_cr16",
        Q11_CUBIT_MODE_NATIVE_CR16_ELIDE: "ok_sm103a_native_cr16_elide",
        Q11_CUBIT_MODE_NATIVE_CR16_ELIDE_T2: "ok_sm103a_native_cr16_elide_t2",
        Q11_CUBIT_MODE_NATIVE_CR19: "ok_sm103a_native_cr19",
        Q11_CUBIT_MODE_NATIVE_CR19_ELIDE: "ok_sm103a_native_cr19_elide",
        Q11_CUBIT_MODE_NATIVE_CR19_ELIDE_T2: "ok_sm103a_native_cr19_elide_t2",
    }
    return Q11CubitSchedDecision(
        enabled=True,
        reason=reason_by_mode[resolved_mode],
        sm_arch=sm_arch,
        cubit_bin=cubit_bin,
        isa_table=str(isa),
        dep_table=str(dep),
        mode=resolved_mode,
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


def strip_control_words(frozen_text: str) -> str:
    """Strip frozen `[B......:R-:W-:-:S..]` prefixes to produce unfrozen SASS for Mode A."""
    return "\n".join(_STRIP_CTRL_RE.sub("", line) for line in frozen_text.splitlines()) + "\n"


def find_ffma2_anti_pairing_hazards(
    insns: Sequence[tuple[int, int, str, str, str, str, str]],
    lines: Sequence[str] | None = None,
) -> list[tuple[int, str, int, str, bool]]:
    """Detect `d=1` `FFMA2/FMUL2/FADD2 <-> {IMAD, HFMA2, HMUL2, HADD2}` B300 serialization pairs.

    On B300 (`sm_103a`), packed FP32 ops (`FFMA2`/`FMUL2`/`FADD2`) occupy both 16-wide FP32 paths
    for 2 cycles and exhibit 0% overlap with directly adjacent (`d=1`) `IMAD` (including `IMAD.MOV`)
    or `HFMA2`/`HMUL2`/`HADD2` instructions in the same basic block. Returns tuples of
    `(fp2_idx, fp2_op, hazard_idx, hazard_op, is_imad_mov)`.
    """
    n = len(insns)
    bb_id = [0] * n
    cur_bb = 0
    for i, it in enumerate(insns):
        li = it[0]
        if i > 0 and lines is not None and 0 <= li < len(lines):
            if _INLINE_LBL_RE.match(lines[li].strip()):
                cur_bb += 1
        bb_id[i] = cur_bb
        if base_opcode(it[6]) in ("BRA", "BRX", "EXIT", "RET", "BSYNC"):
            cur_bb += 1

    hazards: list[tuple[int, str, int, str, bool]] = []
    for i, it in enumerate(insns):
        op_i = it[6]
        if base_opcode(op_i) not in PACKED_FP32_OPS:
            continue
        for d in (-1, 1):
            j = i + d
            if j < 0 or j >= n or bb_id[j] != bb_id[i]:
                continue
            op_j = insns[j][6]
            if base_opcode(op_j) in FFMA2_ANTI_PAIR_OPS:
                toks_j = op_j.split()
                mnem_j = toks_j[1] if (toks_j and toks_j[0].startswith("@") and len(toks_j) > 1) else (toks_j[0] if toks_j else "")
                is_mov = mnem_j.startswith("IMAD.MOV")
                hazards.append((i, op_i, j, op_j, is_mov))
    return hazards


def is_ffma2_anti_pair_index(
    insns: Sequence[tuple[int, int, str, str, str, str, str]],
    idx: int,
    lines: Sequence[str] | None = None,
) -> bool:
    """Return True if instruction `idx` participates in a B300 `d=1` `FFMA2 x IMAD/HFMA2` pair."""
    if idx < 0 or idx >= len(insns):
        return False
    b_cur = base_opcode(insns[idx][6])
    if b_cur not in PACKED_FP32_OPS and b_cur not in FFMA2_ANTI_PAIR_OPS:
        return False
    for fp2_i, _fp2_op, haz_i, _haz_op, _is_mov in find_ffma2_anti_pairing_hazards(insns, lines):
        if idx == fp2_i or idx == haz_i:
            return True
    return False


def check_sm103a_ffma2_antipair_budget(frozen_text: str) -> dict[str, int]:
    """Count `d=1` `FFMA2/FMUL2/FADD2 x IMAD/HFMA2` anti-pairing collisions in frozen SASS."""
    lines, insns, _in_loop = parse_frozen_sass(frozen_text)
    hazards = find_ffma2_anti_pairing_hazards(insns, lines)
    n_mov = sum(1 for _i, _oi, _j, _oj, is_mov in hazards if is_mov)
    n_arith = len(hazards) - n_mov
    return {
        "d1_arith": n_arith,
        "d1_imad_mov": n_mov,
        "d1_total": len(hazards),
    }


def _parse_uniform_defs_mode_a(op_text: str) -> tuple[str, set[str], set[str]]:
    """Return `(base_op, dst_urs, dst_ups)` for a frozen SASS instruction body."""
    toks = op_text.split()
    if not toks:
        return "", set(), set()
    if toks[0].startswith("@"):
        toks = toks[1:]
    if not toks:
        return "", set(), set()
    mnem = toks[0].upper()
    parts = mnem.split(".")
    base = parts[0]
    mods = set(parts[1:])
    rest = " ".join(toks[1:])
    ops = [p.strip() for p in rest.split(",") if p.strip()]
    dst_urs: set[str] = set()
    dst_ups: set[str] = set()
    if base in _UPRED_PRODS:
        for tok in ops[:2]:
            t = tok.lstrip("!").upper()
            if re.fullmatch(r"UP\d+", t):
                dst_ups.add(t)
        return base, dst_urs, dst_ups
    if base in ("UMOV", "R2UR", "S2UR", "CS2UR", "LDCU", "ULDC") or base in _UDP_ALU_PRODS:
        for idx_tok, tok in enumerate(ops[:2]):
            t = tok.lstrip("!").upper()
            if re.fullmatch(r"UR\d+", t):
                u = int(t[2:])
                width = 4 if bool(mods & {"128", "U128", "B128"}) else (2 if bool(mods & {"64", "U64", "B64"}) else 1)
                for off in range(width):
                    dst_urs.add(f"UR{u + off}")
                break
            if idx_tok == 0 and re.fullmatch(r"UP\d+", t):
                dst_ups.add(t)
        if len(ops) >= 2 and base in _UDP_ALU_PRODS:
            t1 = ops[1].lstrip("!").upper()
            if re.fullmatch(r"UP\d+", t1):
                dst_ups.add(t1)
    return base, dst_urs, dst_ups


def _tcgen05_ur_up_reqs_mode_a(op_text: str) -> list[tuple[str, str]]:
    """Collect `(reg_key, tier)` from BOTH `@UPx` pred guard and operands on a `UTC*` op."""
    tier_prio = {"guard": 4, "acc": 3, "gdesc": 2, "tmem": 1}
    reqs: dict[str, str] = {}

    def _add(reg: str, tier: str) -> None:
        prev = reqs.get(reg)
        if prev is None or tier_prio[tier] > tier_prio[prev]:
            reqs[reg] = tier

    s = op_text.strip()
    gm = _GUARD_UP_RE.match(s)
    if gm:
        _add(gm.group(1).upper(), "guard")
        s = s[gm.end():].strip()
    toks = s.split(None, 1)
    rest = toks[1] if len(toks) > 1 else ""
    for um in _UP_OP_RE.finditer(rest):
        _add(um.group(1).upper(), "acc")
    for dm in _GDESC_UR_RE.finditer(rest):
        u = int(dm.group(1)[2:])
        _add(f"UR{u}", "gdesc")
        _add(f"UR{u + 1}", "gdesc")
    for tm in _TMEM_UR_RE.finditer(rest):
        u = int(tm.group(1)[2:])
        _add(f"UR{u}", "tmem")
    return list(reqs.items())


def verify_mode_a_frozen_sass(
    frozen_text: str,
    *,
    reject_ffma2_antipair: bool = False,
) -> tuple[bool, str]:
    """Verify post-emit Mode A `sm_103a` soundness invariants on disassembled frozen SASS.

    Checks:
      1. Zero `__raw__` opaque words.
      2. Zero yield flags (`Y`) on instructions with `stall >= 12` (`RD9_B300_Y1_STALL_GE12`:
         `S12/S13` execute as `<= 1c` and `S14/S15` collapse to `2..7c` at `W=32`).
      3. Zero `FENCE.VIEW.ASYNC.*` write barriers left unwaited before a subsequent `UTC*` op.
      4. Zero adjacent `R2UR -> {UTCHMMA, UTCQMMA, UTCBAR, UTCCP, UTCATOMSWS, LDTM}` Stage-0
         edges with total stall distance `< 13` cycles.
      5. RD9 5-tier stratified `tcgen05` `UR/UP` latency floor (`RD9_B300_TCGEN05_UR_UP_LATENCY`)
         checking BOTH operands AND `@UPx` predicate guard (expanding `gdesc[UR_k]` to `{k, k+1}`):
         `UMOV->tmem = 1c`, `UMOV->gdesc = 2c` (`[Y=1, S01]` rejected),
         `UIADD3/ULOP3/ULEA/UIMAD/USHF/USEL/UPRMT->gdesc/tmem = 8c`,
         `UISETP/UFSETP/UPLOP3->acc UPx = 9c`, `UISETP/UFSETP/UPLOP3->@UPx guard = 10c`.
      6. Optional (`reject_ffma2_antipair=True`): zero `d=1` arithmetic `FFMA2/FMUL2/FADD2 x
         {IMAD, HFMA2, HMUL2, HADD2}` anti-pairing serialization collisions.
    """
    lines, insns, _in_loop = parse_frozen_sass(frozen_text)
    if any(it[1] < 0 for it in insns):
        return False, "post_emit_opaque_raw_instructions"

    for idx, it in enumerate(insns):
        _li, st, y_flag, _wb, rb, _bw, op = it
        if st >= 12 and y_flag == "Y":
            return False, f"post_emit_yield_hazard_at_{idx} (RD9_B300_Y1_STALL_GE12): S{st:02d}:Y on {op}"
        if base_opcode(op) == "LDTM" and rb != "-":
            return False, f"post_emit_ldtm_read_bar_at_{idx}: R{rb} on {op}"

    # Assign basic-block ids so backward dataflow walks stay strictly intra-block
    n = len(insns)
    bb_id = [0] * n
    cur_bb = 0
    for idx, it in enumerate(insns):
        li = it[0]
        if idx > 0 and 0 <= li < len(lines) and _INLINE_LBL_RE.match(lines[li].strip()):
            cur_bb += 1
        bb_id[idx] = cur_bb
        if base_opcode(it[6]) in ("BRA", "BRX", "EXIT", "RET", "BSYNC"):
            cur_bb += 1

    # Check FENCE.VIEW.ASYNC.* -> UTC* barrier wait ordering
    for i, it in enumerate(insns):
        _li, _st, _y, wb, _rb, _bw, op = it
        if "FENCE.VIEW.ASYNC" in op and wb.isdigit():
            w_idx = int(wb)
            waited = False
            for j in range(i + 1, min(len(insns), i + 64)):
                if insns[j][5][w_idx] == wb:
                    waited = True
                jop = insns[j][6]
                jb = base_opcode(jop)
                if jb in ("UTCHMMA", "UTCQMMA", "UTCIMMA", "UTCMMA", "UTCBAR", "UTCCP"):
                    if not waited:
                        return False, f"unwaited_fence_W{wb}_before_{jb}_at_{j}"
                    break
                if jb in ("BAR", "EXIT", "RET"):
                    break

    # Check adjacent R2UR -> Stage-0 UTC*/LDTM operand distance >= 13
    for i, it in enumerate(insns):
        op = it[6]
        if "R2UR" not in op:
            continue
        m = _R2UR_DST_RE.search(op)
        if not m:
            continue
        ur = m.group(1)
        for j in range(i + 1, min(len(insns), i + 12)):
            jop = insns[j][6]
            jb = base_opcode(jop)
            if jb not in ("UTCHMMA", "UTCQMMA", "UTCIMMA", "UTCMMA", "UTCBAR", "UTCCP", "UTCATOMSWS", "LDTM"):
                continue
            # Stage-0 operand positions: first uniform operand after dest(s)
            toks = [t.strip(",") for t in jop.split()]
            if toks and toks[0].startswith("@"):
                toks = toks[1:]
            stage0_tok = None
            if jb in ("UTCHMMA", "UTCQMMA", "UTCIMMA", "UTCMMA", "UTCBAR", "UTCCP") and len(toks) >= 2:
                stage0_tok = toks[1]
            elif jb in ("LDTM", "UTCATOMSWS") and len(toks) >= 3:
                stage0_tok = toks[2]
            if stage0_tok and re.search(rf"\b{ur}\b", stage0_tok):
                dist = sum(insns[k][1] for k in range(i, j))
                if dist < 13:
                    return False, f"r2ur_stage0_under_floor_at_{i}_to_{j}: {ur}->{jb} dist={dist}<13"
                break

    # Check RD9 5-tier stratified tcgen05 UR/UP latency floor (operands AND @UPx guard)
    for j, it in enumerate(insns):
        jop = it[6]
        jb = base_opcode(jop)
        if jb not in _TCGEN05_LAT_CONSUMERS:
            continue
        for reg_key, tier in _tcgen05_ur_up_reqs_mode_a(jop):
            need_pred = tier in ("guard", "acc")
            for i in range(j - 1, -1, -1):
                if bb_id[i] != bb_id[j]:
                    break
                p_base, p_urs, p_ups = _parse_uniform_defs_mode_a(insns[i][6])
                if p_base in ("BAR", "BSYNC"):
                    break
                hit = (reg_key in p_ups) if need_pred else (reg_key in p_urs)
                if not hit:
                    continue
                dist = sum(max(1, insns[k][1]) for k in range(i, j))
                p_y = insns[i][2] == "Y"
                if p_base == "UMOV" and tier == "tmem":
                    if dist < 1:
                        return False, f"rd9_tcgen05_ur_up_under_floor_at_{i}_to_{j}: UMOV->{jb} tmem {reg_key} dist={dist}<1"
                elif p_base == "UMOV" and tier == "gdesc":
                    if dist < 1 or (dist == 1 and p_y):
                        return False, (
                            f"rd9_tcgen05_ur_up_under_floor_at_{i}_to_{j}: UMOV->{jb} gdesc {reg_key} "
                            f"dist={dist} Y={int(p_y)} (<2c floor; S01:Y fails 444/444)"
                        )
                elif p_base in _UDP_ALU_PRODS and tier in ("gdesc", "tmem"):
                    if dist < 8:
                        return False, (
                            f"rd9_tcgen05_ur_up_under_floor_at_{i}_to_{j}: {p_base}->{jb} {tier} "
                            f"{reg_key} dist={dist}<8"
                        )
                elif p_base in _UPRED_PRODS and tier == "acc":
                    if dist < 9:
                        return False, (
                            f"rd9_tcgen05_ur_up_under_floor_at_{i}_to_{j}: {p_base}->{jb} acc "
                            f"{reg_key} dist={dist}<9"
                        )
                elif p_base in _UPRED_PRODS and tier == "guard":
                    if dist < 10:
                        return False, (
                            f"rd9_tcgen05_ur_up_under_floor_at_{i}_to_{j}: {p_base}->{jb} guard "
                            f"@{reg_key} dist={dist}<10"
                        )
                break

    if reject_ffma2_antipair:
        arith_haz = [h for h in find_ffma2_anti_pairing_hazards(insns, lines) if not h[4]]
        if arith_haz:
            i, op_i, j, op_j, _ = arith_haz[0]
            return False, (
                f"post_emit_ffma2_antipair_hazard: {len(arith_haz)} d=1 pair(s), "
                f"first @{i} ({base_opcode(op_i)}) <-> @{j} ({base_opcode(op_j)})"
            )

    return True, "ok"


def build_mode_a_env(
    *,
    dep_table: str,
    base_env: dict[str, str] | None = None,
    flag_rule: str | None = None,
) -> dict[str, str]:
    """Return canonical unmodified `cubit` Mode A (`S3_wp1`) environment for `sm_103a`."""
    env = (
        {"PATH": os.environ.get("PATH", ""), "HOME": os.environ.get("HOME", "/root")}
        if base_env is None
        else dict(base_env)
    )
    env.update({
        "CUBIT_SYNC_CLASSES": "1",
        "CUBIT_SCHED2": "1",
        "CUBIT_SCHED2_LAT": dep_table,
        "CUBIT_SCHED2_MEMSTALL": "table",
        "CUBIT_SCHED2_LOWER": "1",
        "CUBIT_WAIT_POLICY": "1",
        "CUBIT_VERIFY": "1",
        "CUBIT_VERIFY_FLOW": "1",
        "CUBIT_HAZ": "1",
        "CUBIT_DEP_VERIFY": "1",
    })
    if flag_rule:
        env["CUBIT_FLAG_RULE"] = flag_rule
    return env


def probe_cubit_mode_a_capabilities(
    *,
    cubit_bin: str,
    isa_table: str,
    dep_table: str,
    work_dir: Path,
) -> tuple[bool, str]:
    """Fail-closed live probe verifying `cubit_bin` enforces `sm_103a` R2UR floors and UTC* TOKEN_FENCE."""
    work_dir.mkdir(parents=True, exist_ok=True)
    probe_sass = work_dir / "mode_a_probe.sass"
    probe_cubin = work_dir / "mode_a_probe.cubin"
    probe_fz = work_dir / "mode_a_probe.frozen.sass"
    probe_sass.write_text(_MODE_A_CAPABILITY_PROBE_SASS, encoding="utf-8")

    base_env = {"PATH": os.environ.get("PATH", ""), "HOME": os.environ.get("HOME", "/root")}
    env = build_mode_a_env(dep_table=dep_table, base_env=base_env)
    try:
        r_asm = subprocess.run(
            [cubit_bin, "asm", str(probe_sass), "-t", isa_table, "-o", str(probe_cubin)],
            capture_output=True, text=True, env=env, timeout=60,
        )
        if r_asm.returncode != 0:
            return False, f"cubit_probe_asm_failed: {(r_asm.stderr or r_asm.stdout)[:200]}"
        r_dis = subprocess.run(
            [cubit_bin, "disassemble", "-t", isa_table, "--frozen", str(probe_cubin), "-o", str(probe_fz)],
            capture_output=True, text=True, env=base_env, timeout=60,
        )
        if r_dis.returncode != 0 or not probe_fz.is_file():
            return False, f"cubit_probe_disasm_failed: {(r_dis.stderr or r_dis.stdout)[:200]}"
        fz_text = probe_fz.read_text(encoding="utf-8")
        ok, reason = verify_mode_a_frozen_sass(fz_text)
        if not ok:
            return False, f"cubit_probe_capability_missing: {reason}"
        # Also confirm the probe specifically saw FENCE.VIEW.ASYNC.S + UTCHMMA + R2UR.BROADCAST
        _lines, insns, _in_loop = parse_frozen_sass(fz_text)
        has_fence = any("FENCE.VIEW.ASYNC" in it[6] and it[3].isdigit() for it in insns)
        has_r2ur = any("R2UR.BROADCAST" in it[6] and it[1] >= 13 and it[2] == "-" for it in insns)
        has_utc = any(base_opcode(it[6]) == "UTCHMMA" for it in insns)
        if not (has_fence and has_r2ur and has_utc):
            return False, "cubit_probe_incomplete_schedule"
        return True, "ok"
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"cubit_probe_error: {exc}"
    finally:
        for p in (probe_sass, probe_cubin, probe_fz):
            p.unlink(missing_ok=True)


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


def compute_safe_target_stall(
    op_text: str,
    cur_stall: int,
    slack: int,
    min_stall: int = 1,
    *,
    ffma2_anti_pair: bool = False,
) -> int:
    """Compute conservative Mode B target stall honoring IMAD.WIDE (>=5) & FFMA2 anti-pairing (>=2)."""
    floor_i = Q11_IMAD_WIDE_MIN_STALL if "IMAD.WIDE" in op_text else min_stall
    if ffma2_anti_pair:
        floor_i = max(floor_i, Q11_FFMA2_ANTIPAIR_MIN_STALL)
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
    lines, insns, in_loop = parse_frozen_sass(v0_sass.read_text(encoding="utf-8"))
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
        edges = [json.loads(l) for l in cells_f.read_text(encoding="utf-8").splitlines() if l.strip()] if cells_f.exists() else []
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
                new_s = compute_safe_target_stall(
                    insns[i][6],
                    cur_stalls[i],
                    sl_arr[i],
                    min_stall=min_stall,
                    ffma2_anti_pair=is_ffma2_anti_pair_index(insns, i, lines),
                )
                if new_s < cur_stalls[i]:
                    proposed.append((i, new_s))
                    last_i = i
        if not proposed:
            break
        trial = list(cur_stalls)
        for i, ns in proposed:
            trial[i] = ns
        trial_p.write_text(render_frozen_with_stalls(lines, insns, trial), encoding="utf-8")
        ok_t, dep_t, fl_t, edges_t = run_verify(trial_p)
        if ok_t and all(dep_t[k] <= dep0[k] for k in range(4)) and fl_t[0] <= fl0[0] and fl_t[1] <= fl0[1]:
            cur_stalls = trial
            cur_edges = edges_t
        else:
            any_ok = False
            for i, ns in proposed:
                trial1 = list(cur_stalls)
                trial1[i] = ns
                trial_p.write_text(render_frozen_with_stalls(lines, insns, trial1), encoding="utf-8")
                ok1, dep1, fl1, edges1 = run_verify(trial_p)
                if ok1 and all(dep1[k] <= dep0[k] for k in range(4)) and fl1[0] <= fl0[0] and fl1[1] <= fl0[1]:
                    cur_stalls = trial1
                    cur_edges = edges1
                    any_ok = True
            if not any_ok:
                break

    final_sass = work_dir / "tight.frozen.sass"
    final_sass.write_text(render_frozen_with_stalls(lines, insns, cur_stalls), encoding="utf-8")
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


def schedule_q11_cubin_mode_a(
    *,
    base_cubin: Path,
    symbol: str,
    out_cubin: Path,
    work_dir: Path,
    decision: Q11CubitSchedDecision,
    flag_rule: str | None = None,
) -> Q11ModeAResult:
    """Schedule a zero-`__raw__` fused Q11 `sm_103a` cubin with unmodified `cubit` Mode A (`S3_wp1`)."""
    if not decision.enabled or not decision.cubit_bin or not decision.isa_table or not decision.dep_table:
        return Q11ModeAResult(False, decision.reason, decision.mode, 0, 0, 0, 0)
    if decision.mode not in (Q11_CUBIT_MODE_FUSED_A, Q11_CUBIT_MODE_AUTO):
        return Q11ModeAResult(False, f"mode_mismatch: expected fused_mode_a/auto, got {decision.mode}", decision.mode, 0, 0, 0, 0)

    dep_ok, dep_reason = validate_sm103a_dep_table_for_mode_a(Path(decision.dep_table))
    if not dep_ok:
        return Q11ModeAResult(False, dep_reason, Q11_CUBIT_MODE_FUSED_A, 0, 0, 0, 0)

    work_dir.mkdir(parents=True, exist_ok=True)
    cap_ok, cap_reason = probe_cubit_mode_a_capabilities(
        cubit_bin=decision.cubit_bin,
        isa_table=decision.isa_table,
        dep_table=decision.dep_table,
        work_dir=work_dir / "_probe",
    )
    if not cap_ok:
        return Q11ModeAResult(False, cap_reason, Q11_CUBIT_MODE_FUSED_A, 0, 0, 0, 0)

    v0_sass = work_dir / "v0.frozen.sass"
    uf_sass = work_dir / "v0.unfrozen.sass"
    out_fz = work_dir / "mode_a.frozen.sass"
    base_env = {"PATH": os.environ.get("PATH", ""), "HOME": os.environ.get("HOME", "/root")}

    subprocess.run(
        [decision.cubit_bin, "disassemble", "-t", decision.isa_table, "--frozen", "-k", symbol, str(base_cubin), "-o", str(v0_sass)],
        check=True, capture_output=True, text=True, env=base_env,
    )
    v0_text = v0_sass.read_text(encoding="utf-8")
    _lines, v0_insns, v0_in_loop = parse_frozen_sass(v0_text)
    if any(it[1] < 0 for it in v0_insns):
        return Q11ModeAResult(False, "refused_opaque_raw_instructions", Q11_CUBIT_MODE_FUSED_A, 0, 0, 0, 0)

    v0_stall = sum(it[1] for it in v0_insns)
    v0_loop = sum(it[1] for i, it in enumerate(v0_insns) if v0_in_loop[i])
    uf_sass.write_text(strip_control_words(v0_text), encoding="utf-8")

    env = build_mode_a_env(dep_table=decision.dep_table, base_env=base_env, flag_rule=flag_rule)
    r_asm = subprocess.run(
        [decision.cubit_bin, "asm", str(uf_sass), "-T", str(base_cubin), "-k", symbol, "-t", decision.isa_table, "-o", str(out_cubin)],
        capture_output=True, text=True, env=env,
    )
    log = r_asm.stdout + "\n" + r_asm.stderr
    dep_m = [tuple(map(int, m)) for m in _DEP_RE.findall(log)]
    fl_m = [tuple(map(int, m)) for m in _FLOW_RE.findall(log)]
    dep_v = dep_m[0] if dep_m else (-1, -1, -1, -1)
    fl_v = fl_m[0] if fl_m else (-1, -1, -1)

    if r_asm.returncode != 0:
        out_cubin.unlink(missing_ok=True)
        return Q11ModeAResult(False, f"mode_a_asm_failed: {log[:200]}", Q11_CUBIT_MODE_FUSED_A, v0_stall, v0_stall, v0_loop, v0_loop, dep_v, fl_v)
    if dep_v != (0, 0, 0, 0):
        out_cubin.unlink(missing_ok=True)
        return Q11ModeAResult(False, f"mode_a_dep_verify_nonzero: {list(dep_v)}", Q11_CUBIT_MODE_FUSED_A, v0_stall, v0_stall, v0_loop, v0_loop, dep_v, fl_v)
    if fl_v[0] != 0 or fl_v[1] != 0:
        out_cubin.unlink(missing_ok=True)
        return Q11ModeAResult(False, f"mode_a_flow_verify_failed: {list(fl_v)}", Q11_CUBIT_MODE_FUSED_A, v0_stall, v0_stall, v0_loop, v0_loop, dep_v, fl_v)

    subprocess.run(
        [decision.cubit_bin, "disassemble", "-t", decision.isa_table, "--frozen", "-k", symbol, str(out_cubin), "-o", str(out_fz)],
        check=True, capture_output=True, text=True, env=base_env,
    )
    out_text = out_fz.read_text(encoding="utf-8")
    post_ok, post_reason = verify_mode_a_frozen_sass(out_text)
    if not post_ok:
        out_cubin.unlink(missing_ok=True)
        return Q11ModeAResult(False, post_reason, Q11_CUBIT_MODE_FUSED_A, v0_stall, v0_stall, v0_loop, v0_loop, dep_v, fl_v)

    _ol, new_insns, new_in_loop = parse_frozen_sass(out_text)
    new_stall = sum(it[1] for it in new_insns)
    new_loop = sum(it[1] for i, it in enumerate(new_insns) if new_in_loop[i])
    return Q11ModeAResult(
        applied=True,
        reason="ok",
        mode=Q11_CUBIT_MODE_FUSED_A,
        v0_stall=v0_stall,
        new_stall=new_stall,
        v0_loop_stall=v0_loop,
        new_loop_stall=new_loop,
        dep_verify=dep_v,
        verify_flow=fl_v,
        out_cubin=out_cubin,
        sha256=hashlib.sha256(out_cubin.read_bytes()).hexdigest(),
    )


def schedule_q11_cubin(
    *,
    base_cubin: Path,
    symbol: str,
    out_cubin: Path,
    work_dir: Path,
    decision: Q11CubitSchedDecision,
    kernel_kind: str | None = None,
    min_stall: int = 1,
    flag_rule: str | None = None,
) -> Q11ModeAResult | Q11ModeBResult:
    """Unified opt-in Q11 cubin scheduler dispatching Mode B, Mode A (`S3_wp1`), or `auto`."""
    if not decision.enabled:
        return Q11ModeAResult(False, decision.reason, decision.mode, 0, 0, 0, 0)

    effective_mode = decision.mode
    if effective_mode == Q11_CUBIT_MODE_AUTO:
        if kernel_kind is not None:
            kk = str(kernel_kind).strip().lower()
            if kk in _FUSED_KERNEL_KINDS:
                effective_mode = Q11_CUBIT_MODE_FUSED_A
            elif kk in _STANDALONE_B2_KINDS:
                effective_mode = Q11_CUBIT_MODE_B
            else:
                return Q11ModeAResult(False, f"auto_skip_non_beneficial_kernel {kk}", Q11_CUBIT_MODE_AUTO, 0, 0, 0, 0)
        else:
            effective_mode = classify_q11_symbol_sched_mode(symbol)
            if effective_mode == "skip":
                return Q11ModeAResult(False, f"auto_skip_symbol {symbol}", Q11_CUBIT_MODE_AUTO, 0, 0, 0, 0)

    if effective_mode in Q11_CUBIT_NATIVE_MODES:
        return schedule_cubin_native_cr19(
            base_cubin=base_cubin,
            symbol=symbol,
            out_cubin=out_cubin,
            work_dir=work_dir,
            decision=decision,
            elide_membar_fence_rb=effective_mode in (
                Q11_CUBIT_MODE_NATIVE_CR16_ELIDE,
                Q11_CUBIT_MODE_NATIVE_CR16_ELIDE_T2,
                Q11_CUBIT_MODE_NATIVE_CR19_ELIDE,
                Q11_CUBIT_MODE_NATIVE_CR19_ELIDE_T2,
            ),
            sched_tier2=effective_mode in (
                Q11_CUBIT_MODE_NATIVE_CR16_ELIDE_T2,
                Q11_CUBIT_MODE_NATIVE_CR19_ELIDE_T2,
            ),
            mode_tag=effective_mode,
        )
    if effective_mode == Q11_CUBIT_MODE_FUSED_A:
        return schedule_q11_cubin_mode_a(
            base_cubin=base_cubin,
            symbol=symbol,
            out_cubin=out_cubin,
            work_dir=work_dir,
            decision=decision,
            flag_rule=flag_rule,
        )
    if effective_mode == Q11_CUBIT_MODE_B:
        return tighten_q11_cubin_mode_b(
            base_cubin=base_cubin,
            symbol=symbol,
            out_cubin=out_cubin,
            work_dir=work_dir,
            decision=decision,
            min_stall=min_stall,
        )
    return Q11ModeAResult(False, f"unsupported_mode {effective_mode}", effective_mode, 0, 0, 0, 0)


def build_native_cr16_env(
    *,
    elide_membar_fence_rb: bool = False,
    sched_tier2: bool = False,
    base_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Return 100% pure native Rust Mode A (`cubit_cr16`, built-in `sm103a` 897-cell K4-L Phase 2) environment.

    ZERO derived dependency table patching and ZERO Python SASS post-patching!
    - `elide_membar_fence_rb=True` -> opt-in `native_cr16_elide` (`CUBIT_ELIDE_MEMBAR_FENCE_RB=1`).
    - `elide_membar_fence_rb=True, sched_tier2=True` -> opt-in `native_cr16_elide_t2` (`+ CUBIT_SCHED_TIER2=1`).
    """
    env = (
        {"PATH": os.environ.get("PATH", ""), "HOME": os.environ.get("HOME", "/root")}
        if base_env is None
        else dict(base_env)
    )
    env.update({
        "CUBIT_SYNC_CLASSES": "1",
        "CUBIT_SCHED2": "1",
        "CUBIT_SCHED2_LAT": "sm103a",
        "CUBIT_SCHED2_MEMSTALL": "table",
        "CUBIT_SCHED2_LOWER": "1",
        "CUBIT_WAIT_POLICY": "1",
    })
    if elide_membar_fence_rb:
        env["CUBIT_ELIDE_MEMBAR_FENCE_RB"] = "1"
    if sched_tier2:
        env["CUBIT_SCHED_TIER2"] = "1"
    return env


def probe_cubit_native_cr16_capabilities(
    *,
    cubit_bin: str,
    isa_table: str,
    work_dir: Path,
    elide_membar_fence_rb: bool = False,
    sched_tier2: bool = False,
) -> tuple[bool, str]:
    """Fail-closed live probe verifying `cubit_bin` supports native built-in `sm103a` Mode A (+ optional Tier-2)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    probe_sass = work_dir / "native_cr16_probe.sass"
    probe_cubin = work_dir / "native_cr16_probe.cubin"
    probe_fz = work_dir / "native_cr16_probe.frozen.sass"
    probe_sass.write_text(_MODE_A_CAPABILITY_PROBE_SASS, encoding="utf-8")

    base_env = {"PATH": os.environ.get("PATH", ""), "HOME": os.environ.get("HOME", "/root")}
    env = build_native_cr16_env(
        elide_membar_fence_rb=elide_membar_fence_rb,
        sched_tier2=sched_tier2,
        base_env=base_env,
    )
    try:
        r_asm = subprocess.run(
            [cubit_bin, "asm", str(probe_sass), "-t", isa_table, "-o", str(probe_cubin)],
            capture_output=True, text=True, env=env, timeout=60,
        )
        if r_asm.returncode != 0:
            return False, f"cubit_native_cr16_probe_asm_failed: {(r_asm.stderr or r_asm.stdout)[:200]}"
        r_dis = subprocess.run(
            [cubit_bin, "disassemble", "-t", isa_table, "--frozen", str(probe_cubin), "-o", str(probe_fz)],
            capture_output=True, text=True, env=base_env, timeout=60,
        )
        if r_dis.returncode != 0 or not probe_fz.is_file():
            return False, f"cubit_native_cr16_probe_disasm_failed: {(r_dis.stderr or r_dis.stdout)[:200]}"
        fz_text = probe_fz.read_text(encoding="utf-8")
        ok, reason = verify_mode_a_frozen_sass(fz_text)
        if not ok:
            return False, f"cubit_native_cr16_probe_capability_missing: {reason}"
        _lines, insns, _in_loop = parse_frozen_sass(fz_text)
        has_fence = any("FENCE.VIEW.ASYNC" in it[6] and it[3].isdigit() for it in insns)
        has_r2ur = any("R2UR.BROADCAST" in it[6] and it[1] >= 13 and it[2] == "-" for it in insns)
        has_utc = any(base_opcode(it[6]) == "UTCHMMA" for it in insns)
        if not (has_fence and has_r2ur and has_utc):
            return False, "cubit_native_cr16_probe_incomplete_schedule"
        return True, "ok"
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"cubit_native_cr16_probe_error: {exc}"
    finally:
        for p in (probe_sass, probe_cubin, probe_fz):
            p.unlink(missing_ok=True)


def build_native_cr19_env(
    *,
    elide_membar_fence_rb: bool = False,
    sched_tier2: bool = False,
    base_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Return 100% pure native Rust Mode A (`cubit_cr19`, built-in `sm103a`) environment (ZERO Python SASS patching)."""
    return build_native_cr16_env(
        elide_membar_fence_rb=elide_membar_fence_rb,
        sched_tier2=sched_tier2,
        base_env=base_env,
    )


def probe_cubit_native_cr19_capabilities(
    *,
    cubit_bin: str,
    isa_table: str,
    work_dir: Path,
    elide_membar_fence_rb: bool = False,
    sched_tier2: bool = False,
) -> tuple[bool, str]:
    """Fail-closed live probe verifying `cubit_bin` supports native built-in `sm103a` Mode A (+ optional Tier-2)."""
    return probe_cubit_native_cr16_capabilities(
        cubit_bin=cubit_bin,
        isa_table=isa_table,
        work_dir=work_dir,
        elide_membar_fence_rb=elide_membar_fence_rb,
        sched_tier2=sched_tier2,
    )


def schedule_cubin_native_cr19(
    *,
    base_cubin: Path,
    symbol: str,
    out_cubin: Path,
    work_dir: Path,
    decision: Q11CubitSchedDecision,
    elide_membar_fence_rb: bool = False,
    sched_tier2: bool = False,
    skip_probe: bool = False,
    mode_tag: str | None = None,
) -> Q11ModeAResult:
    """Schedule a zero-`__raw__` Q11 or KDA `sm_103a` cubin with 100% native Rust `cubit_cr19` Mode A.

    Invokes `cubit_bin asm` directly using ONLY the canonical Mode A env vars (`CUBIT_SYNC_CLASSES=1`,
    `CUBIT_SCHED2=1`, `CUBIT_SCHED2_LAT=sm103a`, `CUBIT_SCHED2_MEMSTALL=table`, `CUBIT_SCHED2_LOWER=1`,
    `CUBIT_WAIT_POLICY=1`, plus `CUBIT_ELIDE_MEMBAR_FENCE_RB=1` for `*_elide` and
    `+ CUBIT_SCHED_TIER2=1` for `*_elide_t2`) — ZERO Python SASS rewriting and ZERO
    derived dep-table patching!
    """
    if mode_tag is None:
        if sched_tier2 and elide_membar_fence_rb:
            mode_tag = Q11_CUBIT_MODE_NATIVE_CR19_ELIDE_T2
        elif elide_membar_fence_rb:
            mode_tag = Q11_CUBIT_MODE_NATIVE_CR19_ELIDE
        else:
            mode_tag = Q11_CUBIT_MODE_NATIVE_CR19
    if not decision.enabled or not decision.cubit_bin or not decision.isa_table or not decision.dep_table:
        return Q11ModeAResult(False, decision.reason, mode_tag, 0, 0, 0, 0)

    work_dir.mkdir(parents=True, exist_ok=True)
    if not skip_probe:
        cap_ok, cap_reason = probe_cubit_native_cr16_capabilities(
            cubit_bin=decision.cubit_bin,
            isa_table=decision.isa_table,
            work_dir=work_dir / "_probe",
            elide_membar_fence_rb=elide_membar_fence_rb,
            sched_tier2=sched_tier2,
        )
        if not cap_ok:
            return Q11ModeAResult(False, cap_reason, mode_tag, 0, 0, 0, 0)

    v0_sass = work_dir / "v0.frozen.sass"
    uf_sass = work_dir / "v0.unfrozen.sass"
    out_fz = work_dir / f"{mode_tag}.frozen.sass"
    base_env = {"PATH": os.environ.get("PATH", ""), "HOME": os.environ.get("HOME", "/root")}

    subprocess.run(
        [decision.cubit_bin, "disassemble", "-t", decision.isa_table, "--frozen", "-k", symbol, str(base_cubin), "-o", str(v0_sass)],
        check=True, capture_output=True, text=True, env=base_env,
    )
    v0_text = v0_sass.read_text(encoding="utf-8")
    _v0_l, v0_insns, v0_loop_mask = parse_frozen_sass(v0_text)
    if any(it[1] < 0 for it in v0_insns):
        return Q11ModeAResult(False, "refused_opaque_raw_instructions", mode_tag, 0, 0, 0, 0)

    v0_stall = sum(it[1] for it in v0_insns)
    v0_loop = sum(it[1] for i, it in enumerate(v0_insns) if v0_loop_mask[i])
    uf_sass.write_text(strip_control_words(v0_text), encoding="utf-8")

    # Pure 100% native Rust Mode A assembly (ZERO Python SASS post-patching!)
    native_env = build_native_cr16_env(
        elide_membar_fence_rb=elide_membar_fence_rb,
        sched_tier2=sched_tier2,
        base_env=base_env,
    )
    r_asm = subprocess.run(
        [decision.cubit_bin, "asm", str(uf_sass), "-T", str(base_cubin), "-k", symbol, "-t", decision.isa_table, "-o", str(out_cubin)],
        capture_output=True, text=True, env=native_env,
    )
    if r_asm.returncode != 0 or not out_cubin.is_file():
        out_cubin.unlink(missing_ok=True)
        return Q11ModeAResult(
            False,
            f"{mode_tag}_asm_failed: {(r_asm.stderr or r_asm.stdout)[:200]}",
            mode_tag,
            v0_stall, v0_stall, v0_loop, v0_loop,
        )

    tier2_stats: dict[str, int] | None = None
    asm_log = (r_asm.stdout or "") + "\n" + (r_asm.stderr or "")
    t2_m = _TIER2_RE.search(asm_log)
    if t2_m is not None:
        tier2_stats = {
            "blocks_reordered": int(t2_m.group(1)),
            "blocks_considered": int(t2_m.group(2)),
            "moved": int(t2_m.group(3)),
            "span_before": int(t2_m.group(4)),
            "span_after": int(t2_m.group(5)),
            "span_delta": int(t2_m.group(6)),
            "peak_r_before": int(t2_m.group(7)),
            "peak_r_after": int(t2_m.group(8)),
            "peak_ur_before": int(t2_m.group(9)),
            "peak_ur_after": int(t2_m.group(10)),
            "spills": int(t2_m.group(11)),
        }
        if tier2_stats["spills"] != 0:
            out_cubin.unlink(missing_ok=True)
            return Q11ModeAResult(
                False,
                f"{mode_tag}_tier2_spills_nonzero: {tier2_stats['spills']}",
                mode_tag,
                v0_stall, v0_stall, v0_loop, v0_loop,
                tier2_stats=tier2_stats,
            )

    # Independent static verification: DEP_VERIFY == [0,0,0,0], FLOW == [0,0,*], roundtrip-strict, 0 Y@S12+, 0 LDTM:R, 0 __raw__
    subprocess.run(
        [decision.cubit_bin, "disassemble", "-t", decision.isa_table, "--frozen", "-k", symbol, str(out_cubin), "-o", str(out_fz)],
        check=True, capture_output=True, text=True, env=base_env,
    )
    ver_env = dict(
        base_env,
        CUBIT_SYNC_CLASSES="1",
        CUBIT_DEP_TABLE=decision.dep_table,
        CUBIT_DEP_VERIFY="1",
        CUBIT_VERIFY="1",
        CUBIT_VERIFY_FLOW="1",
        CUBIT_HAZ="1",
    )
    r_ver = subprocess.run(
        [decision.cubit_bin, "asm", str(out_fz), "-t", decision.isa_table, "-o", "/dev/null"],
        capture_output=True, text=True, env=ver_env,
    )
    log = r_ver.stdout + "\n" + r_ver.stderr
    dep_m = [tuple(map(int, m)) for m in _DEP_RE.findall(log)]
    fl_m = [tuple(map(int, m)) for m in _FLOW_RE.findall(log)]
    dep_v = dep_m[0] if dep_m else (-1, -1, -1, -1)
    fl_v = fl_m[0] if fl_m else (-1, -1, -1)

    if r_ver.returncode != 0 or dep_v != (0, 0, 0, 0):
        out_cubin.unlink(missing_ok=True)
        return Q11ModeAResult(False, f"{mode_tag}_dep_verify_failed: {list(dep_v)}", mode_tag, v0_stall, v0_stall, v0_loop, v0_loop, dep_v, fl_v, tier2_stats=tier2_stats)
    if fl_v[0] != 0 or fl_v[1] != 0:
        out_cubin.unlink(missing_ok=True)
        return Q11ModeAResult(False, f"{mode_tag}_flow_verify_failed: {list(fl_v)}", mode_tag, v0_stall, v0_stall, v0_loop, v0_loop, dep_v, fl_v, tier2_stats=tier2_stats)

    r_rt = subprocess.run(
        [decision.cubit_bin, "roundtrip-strict", "-t", decision.isa_table, str(out_cubin)],
        capture_output=True, text=True, env=base_env,
    )
    if r_rt.returncode != 0:
        out_cubin.unlink(missing_ok=True)
        return Q11ModeAResult(False, f"{mode_tag}_roundtrip_failed: {r_rt.stderr[:160]}", mode_tag, v0_stall, v0_stall, v0_loop, v0_loop, dep_v, fl_v, tier2_stats=tier2_stats)

    out_text = out_fz.read_text(encoding="utf-8")
    post_ok, post_reason = verify_mode_a_frozen_sass(out_text)
    if not post_ok:
        out_cubin.unlink(missing_ok=True)
        return Q11ModeAResult(False, post_reason, mode_tag, v0_stall, v0_stall, v0_loop, v0_loop, dep_v, fl_v, tier2_stats=tier2_stats)

    _ol, new_insns, new_loop_mask = parse_frozen_sass(out_text)
    new_stall = sum(it[1] for it in new_insns)
    new_loop = sum(it[1] for i, it in enumerate(new_insns) if new_loop_mask[i])
    return Q11ModeAResult(
        applied=True,
        reason="ok",
        mode=mode_tag,
        v0_stall=v0_stall,
        new_stall=new_stall,
        v0_loop_stall=v0_loop,
        new_loop_stall=new_loop,
        dep_verify=dep_v,
        verify_flow=fl_v,
        out_cubin=out_cubin,
        sha256=hashlib.sha256(out_cubin.read_bytes()).hexdigest(),
        tier2_stats=tier2_stats,
    )


def schedule_cubin_native_cr16(
    *,
    base_cubin: Path,
    symbol: str,
    out_cubin: Path,
    work_dir: Path,
    decision: Q11CubitSchedDecision,
    elide_membar_fence_rb: bool = False,
    sched_tier2: bool = False,
    skip_probe: bool = False,
) -> Q11ModeAResult:
    """Backward-compatible alias targeting `native_cr16*` mode tags via pure native Rust Mode A."""
    if sched_tier2 and elide_membar_fence_rb:
        tag = Q11_CUBIT_MODE_NATIVE_CR16_ELIDE_T2
    elif elide_membar_fence_rb:
        tag = Q11_CUBIT_MODE_NATIVE_CR16_ELIDE
    else:
        tag = Q11_CUBIT_MODE_NATIVE_CR16
    return schedule_cubin_native_cr19(
        base_cubin=base_cubin,
        symbol=symbol,
        out_cubin=out_cubin,
        work_dir=work_dir,
        decision=decision,
        elide_membar_fence_rb=elide_membar_fence_rb,
        sched_tier2=sched_tier2,
        skip_probe=skip_probe,
        mode_tag=tag,
    )


def compute_cubit_sched_cache_tag(decision: Q11CubitSchedDecision) -> str:
    """Compute deterministic cache-key suffix for a `cubit`-scheduled `.so` build."""
    if not decision.enabled or not decision.cubit_bin or not decision.isa_table or not decision.dep_table:
        return "stock"
    h = hashlib.sha256()
    h.update(f"mode={decision.mode}:sm={decision.sm_arch}:v6".encode("utf-8"))
    for p_str in (decision.cubit_bin, decision.isa_table, decision.dep_table):
        p = Path(p_str)
        if p.is_file():
            h.update(hashlib.sha256(p.read_bytes()).hexdigest().encode("utf-8"))
    return f"cubit_{decision.mode}_{h.hexdigest()[:12]}"


def build_cubit_scheduled_shared_lib(
    *,
    cu_file: Path,
    include_dir: Path,
    nvcc_path: str,
    nvcc_extra_flags: Sequence[str],
    out_so: Path,
    ptxas_path: Path,
    decision: Q11CubitSchedDecision,
) -> dict[str, object]:
    """Build a `.so` embedding `cubit`-scheduled `sm_103a` cubin via `nvcc --keep` + fatbin relink.

    Fail-closed: if `decision.enabled` is False or scheduling/verification fails, leaves the
    verified stock `.so` in `out_so` and returns `{"applied": False, ...}`.
    """
    import tempfile

    with tempfile.TemporaryDirectory(prefix="vllm_moet_cubit_so_") as td_str:
        td = Path(td_str)
        keep_dir = td / "keep"
        keep_dir.mkdir(parents=True, exist_ok=True)
        stock_so = td / "stock.so"
        base_cmd = [
            nvcc_path,
            "-gencode", "arch=compute_103a,code=sm_103a",
            "-O3",
            "-std=c++17",
            *list(nvcc_extra_flags),
            "--shared",
            "-Xcompiler", "-fPIC",
            "-Xptxas=-v",
            "-I", str(include_dir),
            "--keep", "--keep-dir", str(keep_dir),
            str(cu_file),
            "-o", str(stock_so),
        ]
        proc = subprocess.run(base_cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"nvcc compilation failed (rc={proc.returncode}):\n"
                f"CMD: {' '.join(base_cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        ptxas_text = (proc.stderr or "") + (proc.stdout or "")
        ptxas_path.write_text(ptxas_text, encoding="utf-8")

        cubins = sorted(keep_dir.glob("*.cubin"))
        cubins = [c for c in cubins if "dlink" not in c.name]
        if not decision.enabled or not cubins:
            out_so.write_bytes(stock_so.read_bytes())
            return {"applied": False, "reason": "disabled_or_no_cubin", "mode": decision.mode, "scheduled_symbols": []}

        # Run fail-closed capability probe once up front for pure native modes (cr16 & cr19)
        if decision.mode in Q11_CUBIT_NATIVE_MODES and decision.cubit_bin and decision.isa_table:
            use_elide = decision.mode in (
                Q11_CUBIT_MODE_NATIVE_CR16_ELIDE,
                Q11_CUBIT_MODE_NATIVE_CR16_ELIDE_T2,
                Q11_CUBIT_MODE_NATIVE_CR19_ELIDE,
                Q11_CUBIT_MODE_NATIVE_CR19_ELIDE_T2,
            )
            use_t2 = decision.mode in (
                Q11_CUBIT_MODE_NATIVE_CR16_ELIDE_T2,
                Q11_CUBIT_MODE_NATIVE_CR19_ELIDE_T2,
            )
            cap_ok, cap_reason = probe_cubit_native_cr19_capabilities(
                cubit_bin=decision.cubit_bin,
                isa_table=decision.isa_table,
                work_dir=td / "_probe",
                elide_membar_fence_rb=use_elide,
                sched_tier2=use_t2,
            )
            if not cap_ok:
                out_so.write_bytes(stock_so.read_bytes())
                return {"applied": False, "reason": cap_reason, "mode": decision.mode, "scheduled_symbols": []}

        work_cubin = cubins[0]
        nm_proc = subprocess.run(["nm", str(work_cubin)], capture_output=True, text=True, check=False)
        if nm_proc.returncode != 0:
            out_so.write_bytes(stock_so.read_bytes())
            return {"applied": False, "reason": "nm_failed", "mode": decision.mode, "scheduled_symbols": []}

        all_syms = [parts[2] for line in nm_proc.stdout.splitlines() if len((parts := line.split())) >= 3]
        scheduled_syms: list[dict[str, object]] = []
        failed_syms: list[dict[str, str]] = []
        cur_cubin = work_cubin
        sched_dir = td / "sched"
        sched_dir.mkdir(parents=True, exist_ok=True)

        for idx_s, sym in enumerate(all_syms):
            sym_mode = classify_q11_symbol_sched_mode(sym, mode=decision.mode)
            if sym_mode == "skip":
                continue
            nxt_cubin = sched_dir / f"step_{idx_s:02d}.cubin"
            sym_dec = Q11CubitSchedDecision(
                enabled=True,
                reason=decision.reason,
                sm_arch=decision.sm_arch,
                cubit_bin=decision.cubit_bin,
                isa_table=decision.isa_table,
                dep_table=decision.dep_table,
                mode=sym_mode,
            )
            if sym_mode in Q11_CUBIT_NATIVE_MODES:
                res = schedule_cubin_native_cr19(
                    base_cubin=cur_cubin,
                    symbol=sym,
                    out_cubin=nxt_cubin,
                    work_dir=sched_dir / f"w_{idx_s:02d}",
                    decision=sym_dec,
                    elide_membar_fence_rb=sym_mode in (
                        Q11_CUBIT_MODE_NATIVE_CR16_ELIDE,
                        Q11_CUBIT_MODE_NATIVE_CR16_ELIDE_T2,
                        Q11_CUBIT_MODE_NATIVE_CR19_ELIDE,
                        Q11_CUBIT_MODE_NATIVE_CR19_ELIDE_T2,
                    ),
                    sched_tier2=sym_mode in (
                        Q11_CUBIT_MODE_NATIVE_CR16_ELIDE_T2,
                        Q11_CUBIT_MODE_NATIVE_CR19_ELIDE_T2,
                    ),
                    skip_probe=True,
                    mode_tag=sym_mode,
                )
            else:
                res = schedule_q11_cubin(
                    base_cubin=cur_cubin,
                    symbol=sym,
                    out_cubin=nxt_cubin,
                    work_dir=sched_dir / f"w_{idx_s:02d}",
                    decision=sym_dec,
                )
            if res.applied and nxt_cubin.is_file():
                cur_cubin = nxt_cubin
                sym_entry: dict[str, object] = {
                    "symbol": sym,
                    "mode": sym_mode,
                    "v0_stall": res.v0_stall,
                    "new_stall": res.new_stall,
                    "v0_loop_stall": res.v0_loop_stall,
                    "new_loop_stall": res.new_loop_stall,
                    "sha256": res.sha256,
                }
                if isinstance(res, Q11ModeAResult):
                    sym_entry["dep_verify"] = list(res.dep_verify)
                    sym_entry["verify_flow"] = list(res.verify_flow)
                    if res.tier2_stats is not None:
                        sym_entry["tier2_stats"] = res.tier2_stats
                scheduled_syms.append(sym_entry)
            else:
                failed_syms.append({"symbol": sym, "mode": sym_mode, "reason": res.reason})

        if not scheduled_syms or (decision.mode in Q11_CUBIT_NATIVE_MODES and failed_syms):
            out_so.write_bytes(stock_so.read_bytes())
            return {
                "applied": False,
                "reason": "symbol_scheduling_failed" if failed_syms else "no_matching_symbols_scheduled",
                "mode": decision.mode,
                "scheduled_symbols": [],
                "failed_symbols": failed_syms[:8],
            }

        # Final fail-closed roundtrip-strict verification on the combined multi-symbol cubin
        if decision.cubit_bin and decision.isa_table:
            base_env = {"PATH": os.environ.get("PATH", ""), "HOME": os.environ.get("HOME", "/root")}
            r_rt_all = subprocess.run(
                [decision.cubit_bin, "roundtrip-strict", "-t", decision.isa_table, str(cur_cubin)],
                capture_output=True, text=True, env=base_env,
            )
            if r_rt_all.returncode != 0:
                out_so.write_bytes(stock_so.read_bytes())
                return {
                    "applied": False,
                    "reason": f"combined_roundtrip_strict_failed: {(r_rt_all.stderr or r_rt_all.stdout)[:180]}",
                    "mode": decision.mode,
                    "scheduled_symbols": [],
                }

        # Overwrite kept cubin with multi-symbol patched cubin and replay post-ptxas commands from nvcc --dryrun
        work_cubin.write_bytes(cur_cubin.read_bytes())
        sched_so = td / "sched.so"
        dry_cmd = [
            nvcc_path, "--dryrun",
            "-gencode", "arch=compute_103a,code=sm_103a",
            "-O3",
            "-std=c++17",
            *list(nvcc_extra_flags),
            "--shared",
            "-Xcompiler", "-fPIC",
            "-I", str(include_dir),
            "--keep", "--keep-dir", str(keep_dir),
            str(cu_file),
            "-o", str(sched_so),
        ]
        dry = subprocess.run(dry_cmd, capture_output=True, text=True, check=False)
        if dry.returncode != 0:
            out_so.write_bytes(stock_so.read_bytes())
            return {"applied": False, "reason": "nvcc_dryrun_failed", "mode": decision.mode, "scheduled_symbols": []}

        dry_env = os.environ.copy()
        post_cmds: list[str] = []
        seen_ptxas = False
        for raw_line in (dry.stderr + "\n" + dry.stdout).splitlines():
            if not raw_line.startswith("#$ "):
                continue
            body = raw_line[3:].strip()
            if not body:
                continue
            if not seen_ptxas:
                if "=" in body and not body.startswith(("gcc", "g++", "cudafe", "ptxas", "fatbinary", "nvlink", "\"")):
                    k, v = body.split("=", 1)
                    if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", k):
                        v_exp = os.path.expandvars(v.strip().strip('"'))
                        dry_env[k] = v_exp
                if body.startswith("ptxas ") or " ptxas " in body:
                    seen_ptxas = True
                continue
            if body.startswith("rm "):
                continue
            post_cmds.append(body)

        if not post_cmds:
            out_so.write_bytes(stock_so.read_bytes())
            return {"applied": False, "reason": "no_post_ptxas_cmds", "mode": decision.mode, "scheduled_symbols": []}

        for cmd_str in post_cmds:
            r_step = subprocess.run(cmd_str, shell=True, cwd=str(keep_dir), env=dry_env, capture_output=True, text=True)
            if r_step.returncode != 0:
                out_so.write_bytes(stock_so.read_bytes())
                return {
                    "applied": False,
                    "reason": f"relink_step_failed: {r_step.stderr[:180]}",
                    "mode": decision.mode,
                    "scheduled_symbols": [],
                }

        if not sched_so.is_file():
            out_so.write_bytes(stock_so.read_bytes())
            return {"applied": False, "reason": "sched_so_missing", "mode": decision.mode, "scheduled_symbols": []}

        out_so.write_bytes(sched_so.read_bytes())
        return {
            "applied": True,
            "reason": "ok",
            "mode": decision.mode,
            "scheduled_count": len(scheduled_syms),
            "scheduled_symbols": scheduled_syms,
            "cubin_sha256": hashlib.sha256(cur_cubin.read_bytes()).hexdigest(),
            "so_sha256": hashlib.sha256(out_so.read_bytes()).hexdigest(),
        }
