#!/usr/bin/env python3
"""The hybrid's own b12x kernels, compiled for an sm_120 GPU without one, and the table probe checked against the
activation kernel at the level of the PTX the compiler emits.

b12x compiles its kernels in worker processes that see no GPU: the target (compute capability, SM count, shared
memory) is described from outside and the compiled objects are not loaded. This script sets up the same target in
its own process (compile_pool._initialize_worker) and compiles, in the Kimi-K3.1-Pro geometry:

  1. what the hybrid launches outside b12x's dispatcher, per token count and slot count: the MXFP8 rows quantizer,
     the compact W4A8 micro launcher with activation="situ" (patch_flashinfer_b12x_compact_situ.py must be
     applied), b12x's top-k sum; and the SiTU table probe (situ_table_probe.py);
  2. from the PTX kept by the DSL: every value the activation kernel rounds to bf16 must be
     mul(up(u), gate(g)), where gate() and up() are, instruction for instruction and constant for constant, the two
     expressions the probe stores into its tables. The CPU expert kernel computes bf16(up_table[u] * gate_table[g]):
     with this property the tables carry everything of the activation that is not an IEEE operation;
  3. with --dynamic: b12x's own launchers for the plans vLLM's B12xExperts makes (plan_weights, plan with its Caps),
     per expert count and token count - for SiTU on MXFP4 weights the fused dynamic kernel, which the dispatcher
     cannot build without patch_flashinfer_b12x_situ_dynamic.py.

Nothing is launched: this shows that the DSL code lowers to a cubin for the target and what the activation's
instructions are, not what any kernel computes on a card.

    python3 compile_offline.py --out DIR [--site DIR] [--tokens 1,8] [--experts 24,32] [--tp 8] [--fast-math 1]
        [--dynamic] [--dynamic-tokens 1,8,128,4096] [--capability 12.0] [--sm-count 188] [--no-ptx-check]

`--site`: the directory that holds the `flashinfer` package when it is not installed (a source tree with the patches
applied). `--out`: PTX and the compile cache of this run (a fresh directory: a cached object is not recompiled and
leaves no PTX). The target's SM count and shared-memory sizes are this script's defaults, not read from a card: a
kernel that sizes itself from them would compile differently on a GPU that reports other values. Needs torch, triton
and nvidia-cutlass-dsl; exit code 0 = everything compiled and the check holds.
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys
import time
import traceback

_HERE = os.path.dirname(os.path.abspath(__file__))
HID, INTER, TOPK = 3584, 3072, 16          # the experts' input width, their intermediate rows, routes per token
COMMUTATIVE = {"mul.f32", "add.f32", "max.f32", "min.f32"}
_STMT = re.compile(r"^\s*([a-z][a-z0-9_.]*)\s+(.*?);\s*$")


def _operands(text: str) -> list[str]:
    return [t.strip() for t in text.split(",") if t.strip()]


def kernel_bodies(ptx: str) -> dict[str, list[str]]:
    """-> {entry name: the lines of its body}."""
    out, name, lines = {}, None, None
    for line in ptx.splitlines():
        m = re.match(r"^\.visible \.entry (\S+?)\(", line)
        if m:
            name, lines = m.group(1), None
        elif name is not None and lines is None:
            if line.startswith("{"):            # the parameter list ends, the body starts
                lines = []
        elif name is not None and line.startswith("}"):
            out[name], name = lines, None
        elif name is not None:
            lines.append(line)
    return out


def expressions(body: list[str]) -> tuple[list, list]:
    """Symbolic evaluation of a kernel's straight-line float code -> (the values stored as fp32, the values
    converted to bf16), each an expression tree over the bf16 values the kernel loads: ("op", operand, ...), with
    the operands of commutative operations sorted. A register written by anything this does not model is opaque."""
    reg: dict[str, object] = {}
    loads = 0
    stored, rounded = [], []
    depth = 0
    for line in body:
        text = line.split("//")[0]
        if "{" in text or "}" in text:          # a braced inline block: not modelled
            depth += text.count("{") - text.count("}")
            continue
        m = _STMT.match(text)
        if m is None:
            continue
        op, ops = m.group(1), _operands(m.group(2))
        if depth > 0:
            if ops and ops[0].startswith("%"):
                reg[ops[0]] = ("opaque", op)
            continue
        if op == "ld.global.b16":
            reg[ops[0]] = ("bf16", loads)
            loads += 1
        elif op == "cvt.f32.bf16":
            reg[ops[0]] = reg.get(ops[1], ("opaque", ops[1]))
        elif op == "cvt.rn.bf16.f32":
            value = reg.get(ops[1], ("opaque", ops[1]))
            rounded.append(value)
            reg[ops[0]] = ("rounded", value)
        elif op == "st.global.b32":
            stored.append(reg.get(ops[1], ("opaque", ops[1])))
        elif op.endswith(".f32") or op.endswith(".f32.f32") or op == "mov.b32":
            args = [reg.get(a, a) if a.startswith("%") else a for a in ops[1:]]
            if op == "mov.b32" and len(args) == 1:
                reg[ops[0]] = args[0]
                continue
            if op in COMMUTATIVE:
                args = sorted(args, key=repr)
            elif op.startswith("fma."):
                args = sorted(args[:2], key=repr) + args[2:]
            reg[ops[0]] = (op, *args)
        elif ops and ops[0].startswith("%"):   # integer and predicate code: kept as written
            reg[ops[0]] = (op, *[reg.get(a, a) if a.startswith("%") else a for a in ops[1:]])
    return stored, rounded


def leaves(e, acc=None) -> set:
    acc = set() if acc is None else acc
    if isinstance(e, tuple):
        if e[0] == "bf16":
            acc.add(e)
        else:
            for a in e[1:]:
                leaves(a, acc)
    return acc


def rename(e, old, new):
    if e == old:
        return new
    if isinstance(e, tuple) and e[0] != "bf16":
        args = [rename(a, old, new) for a in e[1:]]
        if e[0] in COMMUTATIVE:
            args = sorted(args, key=repr)
        elif e[0].startswith("fma."):
            args = sorted(args[:2], key=repr) + args[2:]
        return (e[0], *args)
    return e


def size(e) -> int:
    return 1 + sum(size(a) for a in e[1:]) if isinstance(e, tuple) and e[0] != "bf16" else 0


def ptx_check(dump_dir: str) -> bool:
    """The activation kernel's rounded values against the probe's two stored expressions."""
    X = ("bf16", "x")
    probe, act = None, None
    for path in sorted(glob.glob(os.path.join(dump_dir, "*.ptx"))):
        for name, body in kernel_bodies(open(path).read()).items():
            if "ProbeKernel" in name:
                probe = expressions(body)[0]
            elif "W4A8CompactMicroActivationKernel" in name:
                act = expressions(body)[1]
    if probe is None or act is None:
        print(f"FAIL PTX check: the probe's or the activation kernel's PTX is not in {dump_dir}", flush=True)
        return False
    if len(probe) < 2 or any(len(leaves(e)) != 1 for e in probe[:2]) or not act:
        print(f"FAIL PTX check: unexpected shape (the probe stores {len(probe)} values, the activation kernel rounds {len(act)})",
              flush=True)
        return False
    gate = rename(probe[0], next(iter(leaves(probe[0]))), X)
    up = rename(probe[1], next(iter(leaves(probe[1]))), X)
    bad = 0
    for value in act:
        ok = False
        ls = sorted(leaves(value))
        if isinstance(value, tuple) and value[0] == "mul.f32" and len(value) == 3 and len(ls) == 2:
            for g, u in ((ls[0], ls[1]), (ls[1], ls[0])):
                want = ("mul.f32", *sorted([rename(gate, X, g), rename(up, X, u)], key=repr))
                ok |= value == want
        bad += not ok
    ops = sorted({e[0] for e in _walk(gate)} | {e[0] for e in _walk(up)})
    print(f"PTX check: the probe's gate expression has {size(gate)} operations and its up expression {size(up)} "
          f"({', '.join(ops)}); the activation kernel rounds {len(act)} values to bf16, {len(act) - bad} of them are "
          f"mul.f32(up(u), gate(g)) with exactly these expressions", flush=True)
    return bad == 0


def _walk(e):
    if isinstance(e, tuple) and e[0] != "bf16":
        yield e
        for a in e[1:]:
            yield from _walk(a)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--site", default=None)
    ap.add_argument("--tokens", default="1,8")
    ap.add_argument("--experts", default="24,32", help="slot / expert counts per layer")
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--fast-math", type=int, default=1)
    ap.add_argument("--capability", default="12.0")
    ap.add_argument("--sm-count", type=int, default=188)
    ap.add_argument("--smem-block", type=int, default=101376, help="shared memory per block the target reports (assumed)")
    ap.add_argument("--smem-sm", type=int, default=102400, help="shared memory per multiprocessor (assumed)")
    ap.add_argument("--no-ptx-check", action="store_true")
    ap.add_argument("--dynamic", action="store_true", help="also b12x's own launchers for vLLM's plans")
    ap.add_argument("--dynamic-tokens", default="1,8,128,4096")
    args = ap.parse_args()
    out = os.path.abspath(args.out)
    dump = os.path.join(out, "ptx")
    if os.path.isdir(dump) and os.listdir(dump) or os.path.isdir(os.path.join(out, "cache")):
        print(f"{out} holds an earlier run: give a fresh directory", file=sys.stderr)
        return 2
    os.makedirs(dump, exist_ok=True)
    # before any CUDA-aware import: no device, the DSL keeps its PTX, objects go to this run's cache
    os.environ.update(CUDA_VISIBLE_DEVICES="", CUTE_DSL_KEEP_PTX="1", CUTE_DSL_DUMP_DIR=dump,
                      B12X_COMPILE_CACHE_DIR=os.path.join(out, "cache"))
    if args.site:
        sys.path[:0] = [args.site, os.path.join(args.site, "flashinfer", "experimental", "b12x", "_compat")]
    sys.path.insert(0, _HERE)
    import importlib.metadata as md
    import multiprocessing

    import torch

    import b12x
    from b12x._lib import compile_pool, compiler

    capability = tuple(int(v) for v in args.capability.split("."))
    activity = multiprocessing.get_context("spawn").Array("q", (0, 0))
    compile_pool._initialize_worker(0, capability, "GPU-offline-target", "offline target", args.sm_count, args.smem_block,
                                    args.smem_sm, activity)
    from cutlass.cutlass_dsl import CuTeDSL

    import b12x.moe._shared.kernels.w4a8_compact_micro as CM
    from b12x._lib.quant.mxfp8_rows import _get_compiled_mxfp8_rows_quant, mxfp8_rows_quant_launch_options
    from b12x.moe._shared.kernels.w4a16.kernel import compile_w4a16_topk_sum
    import inspect

    print(f"b12x from {os.path.dirname(b12x.__spec__.origin)}; nvidia-cutlass-dsl {md.version('nvidia-cutlass-dsl')}, torch "
          f"{torch.__version__}; target {CuTeDSL._get_dsl().envar.arch}, {args.sm_count} SMs", flush=True)
    if "activation" not in inspect.signature(CM.launch_w4a8_compact_micro).parameters:
        print("FAIL: this FlashInfer's compact W4A8 micro path has no activation option (apply "
              "patch_flashinfer_b12x_compact_situ.py)", flush=True)
        return 1
    import situ_table_probe

    fast, n = bool(args.fast_math), INTER // args.tp
    experts = [int(e) for e in args.experts.split(",")]
    results = []

    def run(name: str, fn) -> None:
        before = int(compiler.compile_cache_info()["compile_misses"])
        t0 = time.time()
        try:
            note = fn()
            compiled = int(compiler.compile_cache_info()["compile_misses"]) - before
            print(f"OK   {name}: {note + ', ' if isinstance(note, str) else ''}{compiled} compilation(s), {time.time() - t0:.1f} s",
                  flush=True)
            results.append(True)
        except Exception as ex:  # noqa: BLE001 - a compile error of any kind is the result
            print(f"FAIL {name}: {type(ex).__name__}: {str(ex)[:2000]}", flush=True)
            traceback.print_exc()
            results.append(False)

    for T in [int(t) for t in args.tokens.split(",")]:
        sub, threads = mxfp8_rows_quant_launch_options(T, "linear")
        run(f"rows quant, {T} token(s)",
            lambda: _get_compiled_mxfp8_rows_quant(HID, torch.bfloat16, sub, threads, "linear", 0.0, device_ordinal=0))
        for E in experts:
            run(f"compact micro with SiTU, {T} token(s) x top-{TOPK}, K {HID}, N {n}, {E} slots, fast_math {fast}",
                lambda: CM._compiled_direct_w4a8_compact(0, T, TOPK, HID, n, E, torch.int32, 1, 1, None, fast, False, "situ"))
        run(f"top-k sum, {T} token(s)",
            lambda: compile_w4a16_topk_sum(m=T, topk=TOPK, hidden_size=HID, element_dtype="bf16", route_ids_dtype=torch.int32,
                                           float32_output=False))
    run(f"SiTU table probe, fast_math {fast}", lambda: situ_table_probe.compile_probe(fast))
    if args.dynamic:
        from b12x.moe import fused_moe
        from b12x.moe.fused_moe import _preparation

        device = torch.device("cuda", 0)

        def planned(E: int, T: int) -> str:
            # the calls of vLLM's B12xExperts (_prepare_experts, _plan), then b12x's own list of what the plan launches
            weights = fused_moe.plan_weights(quant_modes="w4a8_mx", source_format="fp4_e8m0_k32", activation="situ",
                                             params_dtype=torch.bfloat16, num_experts=E, hidden_size=HID, intermediate_size=n,
                                             w13_layout="w31")
            plan = fused_moe.plan(fused_moe.Caps(max_tokens=T, num_topk=TOPK, device=device, weight_plan=weights,
                                                 core_token_counts=(T,), route_num_experts=0, quant_mode="w4a8_mx",
                                                 apply_router_weight_on_input=False, swiglu_limit=None, swiglu_alpha=None,
                                                 swiglu_beta=None, frozen=True))
            specs = plan.scratch_specs()
            assert len(specs) == 1 and specs[0].dtype == torch.uint8, specs
            launch = plan.launch_plan
            carriers = _preparation._program_carriers(
                plan, plan.caps, None, compact_launches=_preparation._compact_launches(launch, plan.caps),
                input_scale_count=1, intermediate_scale_count=1)
            return (f"implementation {launch.implementation!r}, tiles M{launch.execution.tile_m} x N{launch.execution.tile_n}, "
                    f"{launch.execution.reduction.value}, scratch {int(specs[0].shape[0]):,} B, {len(carriers)} launcher(s)")

        for E in experts:
            for T in [int(t) for t in args.dynamic_tokens.split(",")]:
                run(f"b12x's planned path, {E} experts, {T} token(s)", lambda: planned(E, T))
    if torch.cuda.is_initialized():
        print("FAIL: CUDA was initialized", flush=True)
        results.append(False)
    ok = all(results)
    if ok and not args.no_ptx_check:
        ok = ptx_check(dump)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
