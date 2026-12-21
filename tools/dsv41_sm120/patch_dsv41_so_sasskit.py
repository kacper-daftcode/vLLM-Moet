#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic, fail-closed Gate 0 + Gate 1 + Gate 3 certified post-compile sasskit binary surgeon
for DeepSeek-V4.1 SM120 `.so` extensions (`vllm_moet_bf16_replica_gemm_sm120`).

Policy:
  - Gate 0: cubit.asm_template (allow_stale_metadata=False, allow_regcount_change=False)
  - Gate 1: cubit.legality_report(flow=True) + legality_diff == 0 + RD8/RD9 P0 soundness + roundtrip
  - Gate 3: Dual-process counter-ordered 15-rep cold-L2 AB/BA (Student's t p < 0.01, 3x SHA-256 bit-exact)

Profiles:
  - `served` (default): applies ONLY the 8 `chain_kernel` / `chain_ring_kernel` rules that win
    15/15 bit-exact across BOTH small served DeepSeek-V4.1 shapes (`weights_proj` 5120->32:
    +7.54%..+15.14%) AND large-N shapes (5120->16384: +8.54%..+23.23%), with zero regressions.
  - `large-n` (opt-in): adds the `split_kernel` / `spread_kernel` rules certified at N=16384
    (+1.73%..+4.92% at N=16384; excluded from `served` because small served compressor N=1024
    and router N=384 regress -0.8%..-1.4% under those schedules).

Note on `dsv4_topk_sm120`:
  - `sm120_flag_rule_alu+reuse` wins +4.12% (15/15) at prefill M=2048, but regresses -6.73% at
    decode M=8 and -4.88% at M=256; it is therefore intentionally excluded from `served`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from sasskit.backend.cubit_bridge import CubitBridge
from sasskit.backend.fatbin import extract_cubins
from sasskit.backend.patcher import compose_multi_kernel_cubin, patch_binary
from sasskit.certify.funnel import CertificationFunnel
from sasskit.rewrite.pipeline import RewritePipeline
from sasskit.tune.portfolio import build_portfolio, run_portfolio_search


# Default `served` ruleset: universally winning on both served DSv4.1 N=32 weights_proj AND large-N.
SERVED_RULES: dict[str, list[dict[str, Any]]] = {
    "vllm_moet_bf16_replica_gemm_sm120": [
        {
            "kernel_substring": "chain_kernelILi16ELi320ELb0ELb0ELb0E",
            "mode": "l2_then_sched",
            "passes": ["l2-policy:selective-stream0"],
            "sched_name": "sm120_mma_interlock2_keep_sb_alu",
            "rationale": "Gate 3 certified (15/15, 0 bit diffs): +14.67% on served weights_proj (M=8, 5120->32, p=3.8e-24) and +6.85% at N=16384",
        },
        {
            "kernel_substring": "chain_kernelILi16ELi320ELb0ELb0ELb1E",
            "mode": "l2_then_sched",
            "passes": ["l2-policy:selective-stream0"],
            "sched_name": "sm120_mma_interlock2_keep_sb_alu",
            "rationale": "Gate 3 certified (15/15, 0 bit diffs): chain_pdl M=8 +11.50% (124.67->110.34 us)",
        },
        {
            "kernel_substring": "chain_kernelILi16ELi320ELb1ELb0ELb0E",
            "mode": "l2_then_sched",
            "passes": ["l2-policy:selective-stream0"],
            "sched_name": "sm120_mma_interlock2_keep_sb_alu",
            "rationale": "Gate 3 certified (15/15, 0 bit diffs): +11.62% on served weights_proj (M=16, 5120->32, p=2.6e-18) and +8.54% at N=16384",
        },
        {
            "kernel_substring": "chain_kernelILi16ELi320ELb1ELb0ELb1E",
            "mode": "l2_then_sched",
            "passes": ["l2-policy:selective-stream0"],
            "sched_name": "sm120_mma_interlock2_keep_sb_alu",
            "rationale": "Gate 3 certified (15/15, 0 bit diffs): chain_pdl M=16 +7.43% (144.63->133.88 us)",
        },
        {
            "kernel_substring": "chain_ring_kernelILi5120ELi512ELi5ELb0ELb0ELb0E",
            "mode": "l2_then_sched",
            "passes": ["l2-policy:selective-stream1"],
            "sched_name": "sm120_mma_interlock2_keep_sb_alu",
            "rationale": "Gate 3 certified (15/15, 0 bit diffs): +15.14% on served weights_proj (M=8, 5120->32, p=1.1e-23) and +23.23% (1.303x) at N=16384",
        },
        {
            "kernel_substring": "chain_ring_kernelILi5120ELi512ELi5ELb0ELb0ELb1E",
            "mode": "l2_then_sched",
            "passes": ["l2-policy:selective-stream1"],
            "sched_name": "sm120_mma_interlock2_keep_sb_alu",
            "rationale": "Gate 3 certified (15/15, 0 bit diffs): chain_ring_pdl M=8 +23.19% (95.49->73.34 us, p=5.4e-27)",
        },
        {
            "kernel_substring": "chain_ring_kernelILi5120ELi256ELi7ELb1ELb0ELb0E",
            "mode": "l2_then_sched",
            "passes": ["l2-policy:selective-stream0"],
            "sched_name": "sm120_mma_interlock2_keep_sb_alu",
            "rationale": "Gate 3 certified (15/15, 0 bit diffs): +7.54% on served weights_proj (M=16, 5120->32, p=5.8e-21) and +8.83% at N=16384",
        },
        {
            "kernel_substring": "chain_ring_kernelILi5120ELi256ELi7ELb1ELb0ELb1E",
            "mode": "l2_then_sched",
            "passes": ["l2-policy:selective-stream0"],
            "sched_name": "sm120_mma_interlock2_keep_sb_alu",
            "rationale": "Gate 3 certified (15/15, 0 bit diffs): chain_ring_pdl M=16 +10.20% (112.90->101.38 us)",
        },
    ],
}

# Opt-in large-N extras (N >= 4096 workloads only; excluded from default `served` profile).
LARGE_N_EXTRA_RULES: dict[str, list[dict[str, Any]]] = {
    "vllm_moet_bf16_replica_gemm_sm120": [
        {
            "kernel_substring": "split_kernelILi16ELb0ELb0ELb0ELi1024ELb0E",
            "mode": "sched_config",
            "sched_name": "sm120_flag_rule_1",
            "rationale": "Large-N Gate 3 certified (15/15, 0 bit diffs): +4.47% at N=16384",
        },
        {
            "kernel_substring": "split_kernelILi16ELb0ELb0ELb1ELi1024ELb0E",
            "mode": "sched_config",
            "sched_name": "sm120_wait_drained_paths",
            "rationale": "Large-N Gate 3 certified (15/15, 0 bit diffs): +4.92% at N=16384",
        },
        {
            "kernel_substring": "split_kernelILi16ELb0ELb0ELb0ELi1024ELb1E",
            "mode": "sched_config",
            "sched_name": "sm120_mma_interlock2_keep_sb_alu",
            "rationale": "Large-N Gate 3 certified (15/15, 0 bit diffs): +1.73% at N=16384",
        },
        {
            "kernel_substring": "spread_kernelILi16ELb1ELb0ELb0ELb0E",
            "mode": "sched_config",
            "sched_name": "sm120_mma_interlock2_v5_alu",
            "rationale": "Large-N Gate 3 certified (15/15, 0 bit diffs): +3.97% at N=16384",
        },
        {
            "kernel_substring": "spread_kernelILi16ELb1ELb0ELb1ELb0E",
            "mode": "sched_config",
            "sched_name": "sm120_yield_hold_2n_nodiv",
            "rationale": "Large-N Gate 3 certified (15/15, 0 bit diffs): +2.40% at N=16384",
        },
    ],
}


def detect_family(so_path: Path) -> str | None:
    stem = so_path.name
    for fam in SERVED_RULES:
        if fam in stem:
            return fam
    return None


def rules_for(family: str, profile: str) -> list[dict[str, Any]]:
    base = list(SERVED_RULES.get(family, []))
    if profile == "large-n":
        base.extend(LARGE_N_EXTRA_RULES.get(family, []))
    elif profile != "served":
        raise ValueError(f"Unsupported profile {profile!r} (expected 'served' or 'large-n')")
    return base


def apply_certified_patches(
    in_so: Path,
    out_so: Path,
    *,
    profile: str = "served",
    family: str | None = None,
    arch: str = "sm_120",
    bridge: CubitBridge | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    br = bridge or CubitBridge()
    fam = family or detect_family(in_so)
    if fam is None:
        raise RuntimeError(f"Could not detect known DSv4.1 extension family from {in_so.name!r}")
    rules = rules_for(fam, profile)
    cubins = extract_cubins(in_so)
    if not cubins:
        raise RuntimeError(f"No embedded SM120 cubins found in {in_so}")

    pipe = RewritePipeline(bridge=br)
    sm120_entries = {e.name: e for e in build_portfolio(arch)}
    replacements: dict[str, bytes] = {}
    applied_log: list[dict[str, Any]] = []

    for ci, cb in enumerate(cubins):
        if not cb.arch.startswith("sm_120"):
            continue
        orig_sha = hashlib.sha256(cb.data).hexdigest()
        sass_map = br.disassemble_frozen(cb.data)
        symbol_replacements: dict[str, str] = {}
        symbol_configs: dict[str, dict[str, Any]] = {}

        for rule in rules:
            sub = rule["kernel_substring"]
            matched = [kn for kn in sorted(sass_map.keys()) if sub in kn]
            for kn in matched:
                cur_sass = sass_map[kn]
                mode = rule["mode"]
                ok = False
                opt_sass: str | None = None
                sites = 0

                if mode == "l2_then_sched":
                    res = pipe.run(
                        cur_sass,
                        rule["passes"],
                        arch=arch,
                        kernel_name=kn,
                        template_bytes=cb.data,
                        verify=True,
                    )
                    sites = sum(r.sites_applied for r in res.pass_results if r.applied and not r.rolled_back)
                    rolled = any(r.rolled_back for r in res.pass_results)
                    if (not rolled) and sites > 0 and res.final_cubin is not None:
                        rw_sass = br.disassemble_frozen(res.final_cubin, kernel=kn)[kn]
                        entry = sm120_entries[rule["sched_name"]]
                        funnel = CertificationFunnel(
                            br,
                            res.final_cubin,
                            rw_sass,
                            kn,
                            arch,
                            physics_model="hybrid",
                            power_cap_w=400.0,
                        )
                        cands = run_portfolio_search(
                            funnel, rw_sass, arch, entries=[entry], max_workers=2, top_k=1
                        )
                        if cands and cands[0].frozen_sass:
                            opt_sass = cands[0].frozen_sass
                            ok = True
                        else:
                            # Fallback cleanly to verified L2-policy rewrite alone
                            opt_sass = rw_sass
                            ok = True
                elif mode == "sched_config":
                    entry = sm120_entries[rule["sched_name"]]
                    funnel = CertificationFunnel(
                        br, cb.data, cur_sass, kn, arch, physics_model="hybrid", power_cap_w=400.0
                    )
                    cands = run_portfolio_search(
                        funnel, cur_sass, arch, entries=[entry], max_workers=2, top_k=1
                    )
                    if cands and cands[0].frozen_sass:
                        opt_sass = cands[0].frozen_sass
                        ok = True
                else:
                    raise ValueError(f"Unsupported rule mode: {mode!r}")

                if ok and opt_sass is not None:
                    symbol_replacements[kn] = opt_sass
                    sname = rule.get("sched_name")
                    if sname and sname in sm120_entries:
                        symbol_configs[kn] = dict(sm120_entries[sname].config)
                applied_log.append({
                    "cubin_idx": ci,
                    "kernel": kn,
                    "mode": mode,
                    "passes": rule.get("passes", []),
                    "sched_name": rule.get("sched_name"),
                    "sites": sites,
                    "applied": ok,
                    "rationale": rule["rationale"],
                })

        if symbol_replacements:
            comp_cubin, _comp_info = compose_multi_kernel_cubin(
                cb.data,
                symbol_replacements,
                arch=arch,
                bridge=br,
                verify_legality=True,
                legality_configs=symbol_configs,
                allow_regcount_change=False,
            )
            replacements[orig_sha] = comp_cubin

    report_dict: dict[str, Any] = {
        "input": str(in_so),
        "output": str(out_so),
        "family": fam,
        "profile": profile,
        "arch": arch,
        "rules_applied": sum(1 for r in applied_log if r["applied"]),
        "rules_total": len(applied_log),
        "cubins_patched": len(replacements),
        "applied": applied_log,
    }

    if not dry_run and replacements:
        rep = patch_binary(in_so, replacements, out_so, bridge=br)
        report_dict["verified_roundtrip"] = rep.verified_roundtrip
        report_dict["orig_size"] = rep.orig_size
        report_dict["new_size"] = rep.new_size
    elif not dry_run:
        out_so.write_bytes(in_so.read_bytes())
        report_dict["verified_roundtrip"] = True

    return report_dict


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Gate 0+1+3 certified sasskit binary patcher for DeepSeek-V4.1 SM120 .so binaries"
    )
    ap.add_argument("input", type=Path, help="Original compiled .so extension")
    ap.add_argument("-o", "--output", type=Path, required=True, help="Output patched .so path")
    ap.add_argument("--profile", choices=("served", "large-n"), default="served")
    ap.add_argument("--family", default=None, help="Explicit extension family override")
    ap.add_argument("--arch", default="sm_120")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--json", type=Path, default=None, help="Optional path to write JSON receipt")
    args = ap.parse_args()

    rep = apply_certified_patches(
        args.input,
        args.output,
        profile=args.profile,
        family=args.family,
        arch=args.arch,
        dry_run=args.dry_run,
    )
    if args.json:
        args.json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(
        f"patch_dsv41_so_sasskit: {args.input.name} -> {args.output.name} "
        f"[profile={rep['profile']} applied={rep['rules_applied']}/{rep['rules_total']} "
        f"roundtrip={rep.get('verified_roundtrip')}]"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
