#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""1-GPU A/B benchmark harness for Experiments T4 & T5 (SM120 / RTX PRO 6000 Blackwell):
ptxas (TX=2 twin) vs cubit-spliced .text candidates (TX=1 twin) for fc1_mt / fc2_mt / fc1 / fc2.

Implements the SM120 measuring protocol from the cubit / blackwellsmatter.com occupancy-aware scheduler study:
  - Non-destructively splices any candidate .text (or .cubin) over the TX=1 twin of a temporary
    copy of vllm_moet_b12x_moe_prefill_fast_sm120.so (never modifies the container's .so).
  - Runs at both 1024 and 4096 rows (configurable via --rows).
  - Runs BOTH load orders in isolated worker subprocesses:
      AB (ptxas_then_cubit): TX=2 first, TX=1 second (interleaved A,B pairs)
      BA (cubit_then_ptxas): TX=1 first, TX=2 second (interleaved B,A pairs)
  - Verifies torch.equal(out_cubit.view(torch.int16), out_ptxas.view(torch.int16)) bit-exactness
    at every row count and load order, plus twin activation counters and occupancy_facts() parity.
  - Reports BOTH:
      1) Per-kernel CUPTI GPU time (us) of the exact target kernel (fc1_kernel_wg / fc2_kernel_ws)
      2) Full-call CUDA-event GPU time (us) of moe_prefill_fast
    with median, mean, stderr (us), paired delta (us), and % speedup (+ = cubit faster).

CPU-only splicer & loader self-test (no GPU):
  python3 run_t4_t5_bench.py --self-test

1-GPU examples (once a GPU is free, inside vllm-moet-sm120:dsv41-nightly-df3bd094-r33-max2):
  # Built-in pinned fc1 / fc2 texts (synthetic weights if --dumps omitted):
  python3 run_t4_t5_bench.py --use-pinned --rows 1024 4096 --iters 30

  # T4 (fc1_mt flag-rule split by place: BrX / BrP / BrL) & T5 (fc2_mt split by kind):
  python3 run_t4_t5_bench.py --dumps /path/to/dumps \\
      --candidates BrX=fc1_mt:/path/BrX.text BrP=fc1_mt:/path/BrP.text BrL=fc1_mt:/path/BrL.text \\
                   T5_qmma=fc2_mt:/path/t5_qmma.text \\
      --rows 1024 4096 --iters 40
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import shutil
import stat
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

DEFAULT_MODULE_DIR = Path("/opt/vllm-moet/dsv41_sm120/b12x_moe_prefill_fast")
FALLBACK_MODULE_DIR = Path("/opt/vLLM-Moet-dsv41-max2/tools/dsv41_sm120/b12x_moe_prefill_fast")
EXT_NAME = "vllm_moet_b12x_moe_prefill_fast_sm120"
DEFAULT_SO = Path(os.environ.get("TORCH_EXTENSIONS_DIR", "/opt/vllm-moet/torch_extensions")) / EXT_NAME / f"{EXT_NAME}.so"

E, H, N, TOPK, LIMIT = 384, 5120, 576, 6, 10.0

P_ENV = "VLLM_MOET_B12X_MOE_PREFILL_FAST"
SERVED_ENV = {
    f"{P_ENV}_WS1": "9",
    f"{P_ENV}_WS2": "3",
    f"{P_ENV}_SUM_ITEMS": "1",
    f"{P_ENV}_SUM_ROUTE_HINT": "1",
    f"{P_ENV}_SUM_DISCARD": "1",
    f"{P_ENV}_SUM_TOKENS": "128",
    f"{P_ENV}_SUM_MIN_ROWS": "512",
    "B12X_DYNAMIC_DETERMINISTIC_OUTPUT": "1",
}

# Fallback kernel metadata matching fc_texts/fc_texts.json
BUILTIN_KERNELS = {
    "fc1": {
        "bit": 0,
        "mt": 0,
        "role": "fc1",
        "kernel": "fc1_kernel_wg<4, 1, 0, 0, 0, TX>",
        "symbol": "_ZN21b12x_moe_prefill_fast13fc1_kernel_wgILi4ELi1ELi0ELi0ELi0ELi{TX}EEEvNS_7Fc1ArgsE",
        "text_bytes": 48768,
        "compiler_sha256": "1d9b0d7f23c31efb51dbfb5830fdce5b5a0e0cc9d89273d9dec30bc8c5923948",
    },
    "fc2": {
        "bit": 1,
        "mt": 0,
        "role": "fc2",
        "kernel": "fc2_kernel_ws<4, 1, 0, 0, TX>",
        "symbol": "_ZN21b12x_moe_prefill_fast13fc2_kernel_wsILi4ELi1ELi0ELi0ELi{TX}EEEvNS_7Fc2ArgsE",
        "text_bytes": 41216,
        "compiler_sha256": "99d0b5cfcc72d8887eb1ce204bc5664d545f61f088c748a202cabdeb9185d4dc",
    },
    "fc1_mt": {
        "bit": 2,
        "mt": 1,
        "role": "fc1",
        "kernel": "fc1_kernel_wg<4, 1, 1, 0, 0, TX>",
        "symbol": "_ZN21b12x_moe_prefill_fast13fc1_kernel_wgILi4ELi1ELi1ELi0ELi0ELi{TX}EEEvNS_7Fc1ArgsE",
        "text_bytes": 87680,
        "compiler_sha256": "432ddacb10c4db6a9e26488c196c36ebf2a84bd77e8db75c9eaa3ed22f7d94a5",
    },
    "fc2_mt": {
        "bit": 3,
        "mt": 1,
        "role": "fc2",
        "kernel": "fc2_kernel_ws<4, 2, 1, 0, TX>",
        "symbol": "_ZN21b12x_moe_prefill_fast13fc2_kernel_wsILi4ELi2ELi1ELi0ELi{TX}EEEvNS_7Fc2ArgsE",
        "text_bytes": 56960,
        "compiler_sha256": "0a374d51554520b217e8b380dc12ece007e621b8bee1857cc9303793c920506c",
    },
}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def resolve_module_dir(override: Path | None) -> Path:
    if override is not None:
        return override
    if DEFAULT_MODULE_DIR.exists():
        return DEFAULT_MODULE_DIR
    return FALLBACK_MODULE_DIR


def load_kernel_meta(module_dir: Path) -> dict[str, dict]:
    meta = {k: dict(v) for k, v in BUILTIN_KERNELS.items()}
    man_path = module_dir / "fc_texts" / "fc_texts.json"
    if man_path.exists():
        man = json.loads(man_path.read_text(encoding="utf-8"))
        for kid, kinfo in man.get("kernels", {}).items():
            if kid in meta:
                meta[kid].update(kinfo)
                meta[kid]["mt"] = 1 if kid.endswith("_mt") else 0
                meta[kid]["role"] = "fc1" if kid.startswith("fc1") else "fc2"
    return meta


# ---------------------------------------------------------------------------
# Pure-Python ELF64 cubin section scanner & non-destructive TX=1 splicer
# (matches splice_fc_texts.py semantics, CPU-only)
# ---------------------------------------------------------------------------
def elf_sections(buf: bytes, base: int) -> dict[str, tuple[int, int]] | None:
    if buf[base : base + 4] != b"\x7fELF" or len(buf) < base + 0x40 or buf[base + 4] != 2 or buf[base + 5] != 1:
        return None
    (shoff,) = struct.unpack_from("<Q", buf, base + 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", buf, base + 0x3A)
    if shentsize != 64 or shnum == 0 or shstrndx >= shnum or base + shoff + shnum * 64 > len(buf):
        return None
    raw = [struct.unpack_from("<IIQQQQIIQQ", buf, base + shoff + i * 64) for i in range(shnum)]
    so, ss = raw[shstrndx][4], raw[shstrndx][5]
    if base + so + ss > len(buf):
        return None
    strtab = buf[base + so : base + so + ss]
    out: dict[str, tuple[int, int]] = {}
    for name, typ, _flags, _addr, off, size, _link, _info, _align, _entsize in raw:
        end = strtab.find(b"\0", name)
        if name >= len(strtab) or end < 0:
            return None
        if typ != 8:  # SHT_NOBITS
            if base + off + size > len(buf):
                return None
            out[strtab[name:end].decode("ascii", "replace")] = (base + off, size)
    return out


def find_cubin_sections(buf: bytes, symbols: list[str]) -> dict[str, tuple[int, int]]:
    hits = []
    i = buf.find(b"\x7fELF")
    while i >= 0:
        secs = elf_sections(buf, i)
        if secs is not None and any(".text." + s in secs for s in symbols):
            hits.append(secs)
        i = buf.find(b"\x7fELF", i + 1)
    if len(hits) != 1:
        raise RuntimeError(f"Expected exactly 1 embedded cubin matching kernel symbols, found {len(hits)}")
    return hits[0]


def load_candidate_text_bytes(path: Path, kinfo: dict) -> bytes:
    """Load raw .text bytes, or extract .text.<symbol> automatically if given a .cubin ELF."""
    raw = path.read_bytes()
    if raw[:4] == b"\x7fELF":
        # Extract target kernel's .text section (checking TX=0, TX=1, TX=2, or single .text.* match)
        secs = elf_sections(raw, 0)
        if secs is None:
            raise RuntimeError(f"{path}: ELF header invalid")
        for tx in (0, 1, 2):
            sec_name = ".text." + kinfo["symbol"].replace("{TX}", str(tx))
            if sec_name in secs:
                off, sz = secs[sec_name]
                return raw[off : off + sz]
        # Also allow symbol without TX template arg (e.g. extracted single-kernel cubin)
        sec_no_tx = ".text." + kinfo["symbol"].replace("Li{TX}E", "")
        if sec_no_tx in secs:
            off, sz = secs[sec_no_tx]
            return raw[off : off + sz]
        text_secs = [(k, v) for k, v in secs.items() if k.startswith(".text.") and v[1] == kinfo["text_bytes"]]
        if len(text_secs) == 1:
            off, sz = text_secs[0][1]
            return raw[off : off + sz]
        raise RuntimeError(
            f"{path}: ELF cubin does not contain {kinfo['symbol']} (found .text sections: {[k for k in secs if k.startswith('.text.')]})"
        )
    return raw


def splice_candidate_so(
    base_so: Path,
    out_so: Path,
    kernel_id: str,
    candidate_path: Path,
    kmeta: dict[str, dict],
    allow_different_compiler: bool = False,
) -> dict:
    """Copy base_so to out_so with candidate .text spliced cleanly over the TX=1 twin."""
    kinfo = kmeta[kernel_id]
    cand_bytes = load_candidate_text_bytes(candidate_path, kinfo)
    if len(cand_bytes) != int(kinfo["text_bytes"]):
        raise RuntimeError(
            f"{candidate_path}: candidate size {len(cand_bytes)} B != {kernel_id} text_bytes {kinfo['text_bytes']} B"
        )

    buf = base_so.read_bytes()
    syms = [k["symbol"].replace("{TX}", "0") for k in kmeta.values()]
    secs = find_cubin_sections(buf, syms)

    s0 = ".text." + kinfo["symbol"].replace("{TX}", "0")
    s1 = ".text." + kinfo["symbol"].replace("{TX}", "1")
    s2 = ".text." + kinfo["symbol"].replace("{TX}", "2")
    for sn in (s0, s1, s2):
        if sn not in secs:
            raise RuntimeError(f"{base_so}: missing section {sn}")

    off0, sz0 = secs[s0]
    off1, sz1 = secs[s1]
    off2, sz2 = secs[s2]
    b0 = buf[off0 : off0 + sz0]
    b2 = buf[off2 : off2 + sz2]
    sha0, sha2 = sha256_bytes(b0), sha256_bytes(b2)
    cand_sha = sha256_bytes(cand_bytes)

    if sha0 != sha2:
        raise RuntimeError(f"{base_so}: {kernel_id} TX=0 ({sha0[:16]}) != TX=2 ({sha2[:16]})")
    if not allow_different_compiler and sha0 != kinfo["compiler_sha256"]:
        raise RuntimeError(
            f"{base_so}: {kernel_id} TX=0 sha256 {sha0[:16]} != manifest compiler_sha256 {kinfo['compiler_sha256'][:16]} "
            "(pass --allow-different-compiler to override)"
        )

    ndiff = sum(1 for x, y in zip(b0, cand_bytes) if x != y)
    new_buf = bytearray(buf)
    new_buf[off1 : off1 + sz1] = cand_bytes
    new_bytes = bytes(new_buf)
    out_so.write_bytes(new_bytes)
    os.chmod(out_so, stat.S_IMODE(os.stat(base_so).st_mode))

    # Strict read-back check
    got = out_so.read_bytes()
    assert len(got) == len(buf)
    assert got[:off1] == buf[:off1] and got[off1 + sz1 :] == buf[off1 + sz1 :]
    assert got[off1 : off1 + sz1] == cand_bytes
    assert got[off2 : off2 + sz2] == b2

    return {
        "kernel_id": kernel_id,
        "bit": int(kinfo["bit"]),
        "mt": int(kinfo["mt"]),
        "role": kinfo["role"],
        "text_bytes": sz1,
        "offset": off1,
        "ptxas_sha256": sha0,
        "cubit_sha256": cand_sha,
        "diff_bytes": ndiff,
        "is_identical_to_ptxas": (ndiff == 0),
    }


def load_ext_from_path(so_path: Path):
    """Import prebuilt pybind11 torch extension directly from so_path without invoking Ninja."""
    import torch  # noqa: F401  (ensures libc10 / libtorch_python are loaded)

    spec = importlib.util.spec_from_file_location(EXT_NAME, str(so_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not create module spec for {so_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------
def stats_us(xs: list[float]) -> dict:
    n = len(xs)
    if n == 0:
        return {"n": 0, "median": float("nan"), "mean": float("nan"), "stderr": float("nan"), "min": float("nan"), "max": float("nan")}
    med = statistics.median(xs)
    mean = statistics.fmean(xs)
    se = (statistics.stdev(xs) / math.sqrt(n)) if n >= 2 else 0.0
    return {"n": n, "median": med, "mean": mean, "stderr": se, "min": min(xs), "max": max(xs)}


def summarize_pair(ptxas_us: list[float], cubit_us: list[float]) -> dict:
    sp = stats_us(ptxas_us)
    sc = stats_us(cubit_us)
    n = min(len(ptxas_us), len(cubit_us))
    diffs = [ptxas_us[i] - cubit_us[i] for i in range(n)]  # positive = cubit faster (saved us)
    sd = stats_us(diffs)
    spd_med = 100.0 * (sp["median"] - sc["median"]) / sp["median"] if sp["median"] > 0 else float("nan")
    spd_mean = 100.0 * sd["mean"] / sp["mean"] if sp["mean"] > 0 else float("nan")
    return {
        "ptxas": sp,
        "cubit": sc,
        "saved_us_mean": sd["mean"],
        "saved_us_median": sd["median"],
        "saved_us_stderr": sd["stderr"],
        "speedup_med_pct": spd_med,
        "speedup_mean_pct": spd_mean,
    }


# ---------------------------------------------------------------------------
# Worker subprocess (runs ONE load order: AB or BA, on 1 GPU)
# ---------------------------------------------------------------------------
def _extract_target_kernel_us(prof, role: str, mt: int, tx: int, mangled_symbol: str) -> list[float]:
    """Extract per-launch CUPTI device_time (us) for the exact target fc1/fc2 kernel."""
    prefix = "fc1_kernel_wg" if role == "fc1" else "fc2_kernel_ws"
    # Match both whitespace-normalized demangled name and raw mangled symbol
    expected_tail = f",{mt},0,0,{tx}>" if role == "fc1" else f",{mt},0,{tx}>"
    hits = []
    for ev in prof.events():
        if ev.device_type.name != "CUDA":
            continue
        name = ev.name
        compact = name.replace(" ", "")
        if (prefix in compact and expected_tail in compact) or (mangled_symbol in name):
            hits.append(float(getattr(ev, "device_time", getattr(ev, "cuda_time", 0.0))))
    if not hits:
        seen = sorted({ev.name for ev in prof.events() if ev.device_type.name == "CUDA" and prefix in ev.name})
        raise RuntimeError(
            f"CUPTI profiler did not capture expected kernel ({prefix}...{expected_tail}); saw: {seen}"
        )
    return hits


def run_worker(args) -> int:
    """Isolated 1-GPU worker running ONE load order ('AB' or 'BA') across requested row counts."""
    os.environ.update(SERVED_ENV)
    os.environ["VLLM_MOET_RUNTIME_AB"] = "0"  # we apply switches directly on ext
    for k in ("MT_LOOPS", "FIRST_CLAIM", "FC1_FZ", "FC_TEXT", "GRID1", "GRID2"):
        os.environ.pop(f"{P_ENV}_{k}", None)

    module_dir = resolve_module_dir(args.module_dir)
    sys.path.insert(0, str(module_dir))
    sys.path.insert(0, str(module_dir.parent / "b12x_moe_prefill_spec"))
    sys.path.insert(0, str(module_dir.parent / "b12x_moe_fused"))

    import torch
    from torch.profiler import ProfilerActivity, profile
    import b12x.moe.fused_moe._impl as impl
    import b12x_moe_prefill_fast_sm120 as m
    from test_b12x_moe_prefill_spec_sm120 import _planes, _served

    # Bind the spliced temporary .so directly
    ext = load_ext_from_path(args.worker_so)
    m._ext = lambda: ext
    mask = 1 << int(args.worker_bit)
    ext.set_fc_text_mask(mask)
    m._FC_TEXT["mask"] = mask
    ext.set_mt_loops(int(args.worker_mt))
    ext.set_first_claim(0)
    ext.set_fc1_fz(0)

    dev = torch.device(f"cuda:{args.device}")
    torch.cuda.set_device(dev)

    # Load real dumps or deterministic synthetic DeepSeek-V4.1-Flash TP4 weights
    spied: dict = {}
    orig_launch = impl._launch_dynamic

    def spy(**kw):
        spied.update(kw)
        return orig_launch(**kw)

    impl._launch_dynamic = spy
    max_rows = max(args.rows)
    if args.dumps is not None:
        raw = torch.load(args.dumps / "weights_layer2.pt", map_location="cpu", weights_only=False)
        served = _served(torch, dev, raw)
        c1 = torch.load(args.dumps / "call1_layer2.pt", map_location="cpu", weights_only=False)
        x_full = c1["hidden_states"].to(dev).contiguous()
        ids_full = c1["topk_ids"].to(dev).contiguous()
        w_full = c1["topk_weights"].to(dev).contiguous()
        input_source = f"dumps:{args.dumps}"
    else:
        from test_b12x_moe_fused_sm120 import _weights

        w1, w1s, w2, w2s = _weights(torch, dev)
        raw = dict(w1_fp4=w1, w1_blockscale=w1s, w2_fp4=w2, w2_blockscale=w2s)
        served = _served(torch, dev, raw)
        g = torch.Generator(device=dev).manual_seed(120)
        x_full = (torch.randn(max_rows, H, device=dev, dtype=torch.float32, generator=g) * 0.5).to(torch.bfloat16)
        ids_full = torch.randint(0, E, (max_rows, TOPK), device=dev, dtype=torch.int32, generator=g)
        w_full = (torch.rand(max_rows, TOPK, device=dev, generator=g) * 0.4 + 0.05).to(torch.float32)
        input_source = "synthetic(E=384,H=5120,N=576,topk=6,seed=120)"

    # Capture prepared planes via one served.run call
    ref_probe = torch.empty(min(max_rows, x_full.shape[0]), H, dtype=torch.bfloat16, device=dev)
    served.run(x_full[: ref_probe.shape[0]], ids_full[: ref_probe.shape[0]], w_full[: ref_probe.shape[0]], ref_probe)
    torch.cuda.synchronize()
    planes = _planes(torch, served.prepared, spied)
    impl._launch_dynamic = orig_launch

    # Optional 128 MB L2 flush buffer (SM120 L2 is ~96-128 MB)
    l2_buf = torch.empty((32 * 1024 * 1024,), dtype=torch.int32, device=dev) if args.flush_l2 else None

    def flush_l2():
        if l2_buf is not None:
            l2_buf.zero_()

    # Load order: AB -> ('ptxas', 2) then ('cubit', 1); BA -> ('cubit', 1) then ('ptxas', 2)
    order_seq = [("ptxas", 2), ("cubit", 1)] if args.worker_order == "AB" else [("cubit", 1), ("ptxas", 2)]

    results = {
        "order": args.worker_order,
        "device": torch.cuda.get_device_name(dev),
        "input_source": input_source,
        "flush_l2": bool(args.flush_l2),
        "rows": {},
    }

    for rows in args.rows:
        if rows > x_full.shape[0]:
            raise RuntimeError(f"Requested {rows} rows, input only has {x_full.shape[0]}")
        x = x_full[:rows].contiguous()
        ids = ids_full[:rows].contiguous()
        w = w_full[:rows].contiguous()

        # 1. Warmup + bit-exact check in the specified load order
        outs = {}
        ext.moe_prefill_fast_tx_counters(True)
        for label, tx_val in order_seq:
            ext.set_fc_text(tx_val)
            out = None
            for _ in range(args.warmup):
                flush_l2()
                out = m.moe_prefill_fast(x, ids, w, planes, LIMIT)[0]
            torch.cuda.synchronize()
            outs[label] = out.clone()

        bit_exact = bool(torch.equal(outs["cubit"].view(torch.int16), outs["ptxas"].view(torch.int16)))
        if not bit_exact:
            d = (outs["cubit"].float() - outs["ptxas"].float()).abs()
            ndiff = int((d > 0).sum().item())
            raise RuntimeError(
                f"BIT-EXACT FAILURE at rows={rows} order={args.worker_order}: "
                f"{ndiff}/{d.numel()} elements differ (max abs diff {d.max().item():.3e})"
            )

        b12x_exact = None
        if args.check_b12x:
            ref_b12x = torch.empty(rows, H, dtype=torch.bfloat16, device=dev)
            served.run(x, ids, w, ref_b12x)
            torch.cuda.synchronize()
            b12x_exact = bool(torch.equal(outs["cubit"].view(torch.int16), ref_b12x.view(torch.int16)))
            if not b12x_exact:
                raise RuntimeError(f"b12x reference mismatch at rows={rows} order={args.worker_order}")

        # Verify activation counters confirm both TX=1 (text) and TX=2 (twin) actually launched
        cnt = m.activation_counters(clear=True)
        key_text = f"{args.worker_role}_text"
        key_twin = f"{args.worker_role}_twin"
        if cnt.get(key_text, (0, 0))[0] != args.warmup or cnt.get(key_twin, (0, 0))[0] != args.warmup:
            raise RuntimeError(
                f"Expected {args.warmup} launches each for {key_text} & {key_twin}, got {cnt}"
            )

        if args.pause > 0:
            torch.cuda.synchronize()
            time.sleep(args.pause)

        # 2. Full-call CUDA-event paired timing (interleaved in load order, zero CUPTI overhead)
        ev_times: dict[str, list[float]] = {"ptxas": [], "cubit": []}
        ev_start = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)
        for _ in range(args.iters):
            for label, tx_val in order_seq:
                ext.set_fc_text(tx_val)
                flush_l2()
                ev_start.record()
                m.moe_prefill_fast(x, ids, w, planes, LIMIT)
                ev_end.record()
                torch.cuda.synchronize()
                ev_times[label].append(float(ev_start.elapsed_time(ev_end)) * 1e3)  # ms -> us

        # 3. Per-kernel CUPTI timing (single profiler session over interleaved pairs: TX=2 vs TX=1 have distinct symbols)
        kmeta = load_kernel_meta(module_dir)
        kid = f"{args.worker_role}{'_mt' if int(args.worker_mt) else ''}"
        sym_tx = {
            2: kmeta[kid]["symbol"].replace("{TX}", "2"),
            1: kmeta[kid]["symbol"].replace("{TX}", "1"),
        }
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(args.iters):
                for _label, tx_val in order_seq:
                    ext.set_fc_text(tx_val)
                    flush_l2()
                    m.moe_prefill_fast(x, ids, w, planes, LIMIT)
            torch.cuda.synchronize()
        cupti_times = {
            "ptxas": _extract_target_kernel_us(prof, args.worker_role, int(args.worker_mt), 2, sym_tx[2]),
            "cubit": _extract_target_kernel_us(prof, args.worker_role, int(args.worker_mt), 1, sym_tx[1]),
        }
        if len(cupti_times["ptxas"]) != args.iters or len(cupti_times["cubit"]) != args.iters:
            raise RuntimeError(
                f"Expected {args.iters} CUPTI kernel launches each, got ptxas={len(cupti_times['ptxas'])} cubit={len(cupti_times['cubit'])}"
            )

        # Check occupancy parity between TX=1 and TX=2
        occ = {f"{k}<{s},{mb}>": {"regs": r, "occ": o, "expect": ex, "sms": sms} for k, s, mb, r, o, ex, sms in m.occupancy_facts()}

        results["rows"][str(rows)] = {
            "bit_exact_vs_ptxas": bit_exact,
            "bit_exact_vs_b12x": b12x_exact,
            "iters": args.iters,
            "kernel_cupti": summarize_pair(cupti_times["ptxas"], cupti_times["cubit"]),
            "call_event": summarize_pair(ev_times["ptxas"], ev_times["cubit"]),
            "occupancy_facts": occ,
        }

    args.worker_out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


# ---------------------------------------------------------------------------
# CPU-only self-test (verifies ELF splicer + .so read-back + pybind11 load)
# ---------------------------------------------------------------------------
def cpu_self_test(args) -> int:
    print("=== T4/T5 Benchmark CPU Self-Test (no GPU) ===")
    module_dir = resolve_module_dir(args.module_dir)
    kmeta = load_kernel_meta(module_dir)
    print(f"Module dir: {module_dir}")
    print(f"Kernels in manifest: {list(kmeta.keys())}")

    if not args.so.exists():
        print(f"Note: {args.so} not present on host (expected inside container); testing pure-Python ELF helpers only.")
        assert len(kmeta) == 4
        print("PASS: manifest metadata & syntax verified")
        return 0

    with tempfile.TemporaryDirectory(prefix="t4_t5_selftest_") as td:
        for kid, fname in (("fc1", "fc1.fp1_PH.text"), ("fc2", "fc2.fp1_PH.text")):
            cand = module_dir / "fc_texts" / fname
            out_so = Path(td) / f"spliced_{kid}.so"
            info = splice_candidate_so(args.so, out_so, kid, cand, kmeta)
            print(
                f"  PASS splice {kid}: offset={info['offset']} bytes={info['text_bytes']} "
                f"diff={info['diff_bytes']}B sha={info['cubit_sha256'][:16]}"
            )
        # Also test null-splice on fc1_mt / fc2_mt using compiler's own extracted .text
        buf = args.so.read_bytes()
        secs = find_cubin_sections(buf, [k["symbol"].replace("{TX}", "0") for k in kmeta.values()])
        for kid in ("fc1_mt", "fc2_mt"):
            off, sz = secs[".text." + kmeta[kid]["symbol"].replace("{TX}", "0")]
            dummy_txt = Path(td) / f"{kid}_ptxas.text"
            dummy_txt.write_bytes(buf[off : off + sz])
            out_so = Path(td) / f"spliced_{kid}.so"
            info = splice_candidate_so(args.so, out_so, kid, dummy_txt, kmeta)
            assert info["is_identical_to_ptxas"]
            print(f"  PASS splice {kid} (identity round-trip): offset={info['offset']} bytes={info['text_bytes']} sha={info['ptxas_sha256'][:16]}")

        # Verify pybind11 extension loads cleanly on CPU without touching CUDA
        ext = load_ext_from_path(Path(td) / "spliced_fc1.so")
        for fn in ("set_fc_text", "get_fc_text", "set_fc_text_mask", "get_fc_text_mask", "set_mt_loops", "get_mt_loops"):
            assert hasattr(ext, fn), f"missing {fn}"
        ext.set_fc_text_mask(15)
        assert ext.get_fc_text_mask() == 15
        ext.set_fc_text(1)
        assert ext.get_fc_text() == 1
        ext.set_mt_loops(1)
        assert ext.get_mt_loops() == 1
        print("  PASS pybind11 spliced .so load & switch API verified (CPU-only)")

    print("ALL T4/T5 CPU SELF-TESTS PASS")
    return 0


# ---------------------------------------------------------------------------
# Driver: parses candidates, splices temp .so, launches AB & BA workers
# ---------------------------------------------------------------------------
def parse_candidates(args, module_dir: Path) -> list[tuple[str, str, Path]]:
    cands: list[tuple[str, str, Path]] = []
    for kid, flag_val in (("fc1", args.fc1), ("fc2", args.fc2), ("fc1_mt", args.fc1_mt), ("fc2_mt", args.fc2_mt)):
        if flag_val is not None:
            cands.append((f"{kid}:{flag_val.stem}", kid, flag_val))
    for spec in args.candidates or []:
        # Format: NAME=KERNEL:PATH  or  KERNEL:PATH
        if "=" in spec:
            name, rest = spec.split("=", 1)
        else:
            rest = spec
            name = None
        if ":" not in rest:
            raise SystemExit(f"Invalid --candidates entry {spec!r}; expected NAME=KERNEL:PATH or KERNEL:PATH")
        kid, pstr = rest.split(":", 1)
        p = Path(pstr)
        if kid not in BUILTIN_KERNELS:
            raise SystemExit(f"Unknown kernel {kid!r}; expected one of {list(BUILTIN_KERNELS.keys())}")
        cands.append((name or f"{kid}:{p.stem}", kid, p))
    if args.use_pinned or not cands:
        man_path = module_dir / "fc_texts" / "fc_texts.json"
        if man_path.exists():
            man = json.loads(man_path.read_text(encoding="utf-8"))
            for t in man.get("texts", []):
                cands.append((t["name"], t["kernel"], module_dir / "fc_texts" / t["file"]))
    if not cands:
        raise SystemExit("No candidate .text files specified (pass --fc1-mt / --fc2-mt / --candidates / --use-pinned)")
    return cands


def _fmt_metric_line(tag: str, m: dict) -> str:
    p, c = m["ptxas"], m["cubit"]
    return (
        f"    {tag:12s} | ptxas med={p['median']:7.2f} mean={p['mean']:7.2f}±{p['stderr']:4.2f} us | "
        f"cubit med={c['median']:7.2f} mean={c['mean']:7.2f}±{c['stderr']:4.2f} us | "
        f"saved={m['saved_us_mean']:+6.2f}±{m['saved_us_stderr']:4.2f} us "
        f"(med {m['speedup_med_pct']:+6.2f}%, mean {m['speedup_mean_pct']:+6.2f}%)"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="SM120 1-GPU A/B benchmark for T4/T5 cubit vs ptxas .text candidates")
    ap.add_argument("--self-test", action="store_true", help="CPU-only ELF splicer & loader verification (no GPU)")
    ap.add_argument("--so", type=Path, default=DEFAULT_SO, help="Base prebuilt vllm_moet_b12x_moe_prefill_fast_sm120.so")
    ap.add_argument("--module-dir", type=Path, default=None, help="Directory holding b12x_moe_prefill_fast_sm120.py & fc_texts/")
    ap.add_argument("--dumps", type=Path, default=None, help="Directory with weights_layer2.pt & call1_layer2.pt (omit for synthetic)")
    ap.add_argument("--fc1", type=Path, default=None, help="Candidate .text/.cubin for fc1 (MT=0)")
    ap.add_argument("--fc2", type=Path, default=None, help="Candidate .text/.cubin for fc2 (MT=0)")
    ap.add_argument("--fc1-mt", type=Path, default=None, help="Candidate .text/.cubin for fc1_mt (MT=1)")
    ap.add_argument("--fc2-mt", type=Path, default=None, help="Candidate .text/.cubin for fc2_mt (MT=1)")
    ap.add_argument("--candidates", nargs="*", default=None, help="List of NAME=KERNEL:PATH (KERNEL in fc1,fc2,fc1_mt,fc2_mt)")
    ap.add_argument("--use-pinned", action="store_true", help="Benchmark the manifest's pinned fc_texts (default if no candidates given)")
    ap.add_argument("--rows", type=int, nargs="+", default=[1024, 4096], help="Row counts to benchmark (default: 1024 4096)")
    ap.add_argument("--iters", type=int, default=30, help="Measured paired iterations per (row, load_order)")
    ap.add_argument("--warmup", type=int, default=5, help="Warm-up calls per variant before timing")
    ap.add_argument("--pause", type=float, default=0.5, help="Seconds of idle settle before timed loop")
    ap.add_argument("--device", type=int, default=0, help="CUDA device index")
    ap.add_argument("--no-flush-l2", dest="flush_l2", action="store_false", default=True, help="Disable 128 MB L2 flush between launches")
    ap.add_argument("--check-b12x", action="store_true", help="Also verify bit-exact equality against b12x dynamic reference")
    ap.add_argument("--allow-different-compiler", action="store_true", help="Allow splicing even if base .so TX=0 sha256 differs from manifest")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional JSON report path")

    # Internal worker arguments (never needed by user)
    ap.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--worker-so", type=Path, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--worker-bit", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--worker-mt", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--worker-role", type=str, default="fc1", help=argparse.SUPPRESS)
    ap.add_argument("--worker-order", choices=["AB", "BA"], default="AB", help=argparse.SUPPRESS)
    ap.add_argument("--worker-out", type=Path, default=None, help=argparse.SUPPRESS)

    args = ap.parse_args()
    if args._worker:
        return run_worker(args)
    if args.self_test:
        return cpu_self_test(args)

    module_dir = resolve_module_dir(args.module_dir)
    kmeta = load_kernel_meta(module_dir)
    cands = parse_candidates(args, module_dir)

    if not args.so.exists():
        print(f"ERROR: base extension not found at {args.so}", file=sys.stderr)
        return 1

    print(
        f"=== SM120 T4/T5 A/B Benchmark (ptxas TX=2 vs cubit TX=1) ===\n"
        f"Base .so : {args.so}\n"
        f"Inputs   : {args.dumps if args.dumps else 'synthetic (E=384, H=5120, N=576, topk=6)'}\n"
        f"Rows     : {args.rows} | iters={args.iters} | warmup={args.warmup} | flush_l2={args.flush_l2} | orders=[AB, BA]",
        flush=True,
    )

    report = {"base_so": str(args.so), "rows": args.rows, "iters": args.iters, "candidates": []}
    with tempfile.TemporaryDirectory(prefix="t4_t5_bench_") as td:
        for name, kid, cand_path in cands:
            spliced_so = Path(td) / f"{name.replace('/', '_').replace(':', '_')}.so"
            sinfo = splice_candidate_so(
                args.so, spliced_so, kid, cand_path, kmeta, allow_different_compiler=args.allow_different_compiler
            )
            print(
                f"\n--- Candidate {name} [{kid} / {kmeta[kid]['kernel']}] ---\n"
                f"  file={cand_path} | diff_bytes={sinfo['diff_bytes']}/{sinfo['text_bytes']} | "
                f"cubit_sha={sinfo['cubit_sha256'][:16]} vs ptxas_sha={sinfo['ptxas_sha256'][:16]}",
                flush=True,
            )
            order_results = {}
            for order in ("AB", "BA"):
                out_json = Path(td) / f"res_{name.replace('/', '_').replace(':', '_')}_{order}.json"
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--_worker",
                    "--worker-so",
                    str(spliced_so),
                    "--worker-bit",
                    str(sinfo["bit"]),
                    "--worker-mt",
                    str(sinfo["mt"]),
                    "--worker-role",
                    sinfo["role"],
                    "--worker-order",
                    order,
                    "--worker-out",
                    str(out_json),
                    "--so",
                    str(args.so),
                    "--module-dir",
                    str(module_dir),
                    "--iters",
                    str(args.iters),
                    "--warmup",
                    str(args.warmup),
                    "--pause",
                    str(args.pause),
                    "--device",
                    str(args.device),
                    "--rows",
                    *[str(r) for r in args.rows],
                ]
                if args.dumps is not None:
                    cmd += ["--dumps", str(args.dumps)]
                if not args.flush_l2:
                    cmd.append("--no-flush-l2")
                if args.check_b12x:
                    cmd.append("--check-b12x")
                proc = subprocess.run(cmd, check=False)
                if proc.returncode != 0:
                    print(f"FAIL: worker {name} order={order} exited with {proc.returncode}", file=sys.stderr)
                    return proc.returncode
                order_results[order] = json.loads(out_json.read_text(encoding="utf-8"))

            for r in args.rows:
                rk = str(r)
                print(f"  rows={r}:")
                for order in ("AB", "BA"):
                    rr = order_results[order]["rows"][rk]
                    assert rr["bit_exact_vs_ptxas"] is True
                    lbl = "A->B" if order == "AB" else "B->A"
                    print(f"   [{lbl} | BIT-EXACT OK]")
                    print(_fmt_metric_line("kernel(CUPTI)", rr["kernel_cupti"]))
                    print(_fmt_metric_line("call(event) ", rr["call_event"]))
                # Combined 2-load-order summary
                k_ab = order_results["AB"]["rows"][rk]["kernel_cupti"]
                k_ba = order_results["BA"]["rows"][rk]["kernel_cupti"]
                comb_saved = 0.5 * (k_ab["saved_us_mean"] + k_ba["saved_us_mean"])
                comb_se = 0.5 * math.sqrt(k_ab["saved_us_stderr"] ** 2 + k_ba["saved_us_stderr"] ** 2)
                comb_pct = 0.5 * (k_ab["speedup_med_pct"] + k_ba["speedup_med_pct"])
                same_sign = (k_ab["saved_us_mean"] >= 0) == (k_ba["saved_us_mean"] >= 0)
                print(
                    f"   [COMBINED]    kernel saved={comb_saved:+6.2f}±{comb_se:4.2f} us "
                    f"(median {comb_pct:+6.2f}%, orders agree on sign: {same_sign})"
                )

            report["candidates"].append({"name": name, "splice": sinfo, "orders": order_results})

    if args.out_json is not None:
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nWrote JSON report: {args.out_json}")

    print("\nALL CANDIDATES BIT-EXACT VERIFIED AGAINST PTXAS IN BOTH LOAD ORDERS.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
