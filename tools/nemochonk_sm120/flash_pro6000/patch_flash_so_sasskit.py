#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic, fail-closed Gate 0 + Gate 1 + Gate 3 certified post-compile sasskit binary surgeon
for NemoChonk-Flash PRO 6000 SM120 `.so` binaries (merging Wave-1 W1 + W4 certified rulesets).

Policy:
  - Gate 0: cubit.asm_template (allow_stale_metadata=False, allow_regcount_change=False)
  - Gate 1: cubit.legality_report(flow=True) + legality_diff == 0 + verified_roundtrip == True
  - Gate 3: Cold-L2 16-block counter-ordered AB/BA silicon win + 0 bit diffs!
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from sasskit.audit.engine import extract_cubins
from sasskit.backend.cubit_bridge import CubitBridge
from sasskit.backend.patcher import patch_binary
from sasskit.certify.funnel import CertificationFunnel
from sasskit.rewrite.pipeline import RewritePipeline
from sasskit.tune.portfolio import build_portfolio, run_portfolio_search


CERTIFIED_RULES: dict[str, list[dict]] = {
    "vllm_moet_nemochonk_moe_w4a8_sm120": [
        {
            "kernel_substring": "moe_w4a8_v5_decode_kernelILi128ELi4ELi8ELi3EE",
            "mode": "rewrite",
            "passes": ["sm120-port-balance", "reuse-inject"],
            "rationale": "W16 Gate 3 certified: LOP3->SGXT Port-B offload + RFC .reuse on V5 128c_S4_R8 decode (0 bit diffs)",
        },
        {
            "kernel_substring": "moe_w4a8_v5_decode_kernelILi64ELi6ELi8ELi4EE",
            "mode": "rewrite",
            "passes": ["sm120-port-balance", "reuse-inject"],
            "rationale": "W16 Gate 3 certified: LOP3->SGXT + RFC .reuse on V5 64c_S6_R8 decode (-0.35% M=1, 0 bit diffs)",
        },
        {
            "kernel_substring": "moe_w4a8_v5_decode_kernelILi128ELi6ELi8ELi2EE",
            "mode": "rewrite",
            "passes": ["sm120-port-balance", "reuse-inject"],
            "rationale": "W16 Gate 3 certified: LOP3->SGXT + RFC .reuse on V5 128c_S6_R8 decode (0 bit diffs)",
        },
        {
            "kernel_substring": "moe_w4a8_v5_decode_kernelILi128ELi4ELi16ELi3EE",
            "mode": "rewrite",
            "passes": ["sm120-port-balance", "reuse-inject"],
            "rationale": "W16 Gate 3 certified: LOP3->SGXT + RFC .reuse on V5 128c_S4_R16 decode (0 bit diffs)",
        },
        {
            "kernel_substring": "topk_sum_v5",
            "mode": "rewrite",
            "passes": ["l2-policy:evict-first"],
            "rationale": "W16 Gate 3 certified: L2::evict_first on 10 streaming route_out loads in topk_sum_v5_pdl & pf_topk_sum_v5 (0 bit diffs)",
        },
    ],
    "vllm_moet_moe_gate_topk_fused_sm120": [
        {
            "kernel_substring": "gate_hmma256_direct_v5_kernelILi11ELi4ELi2ELi2ELb",
            "mode": "rewrite",
            "passes": ["sm120-port-balance", "reuse-inject"],
            "rationale": "W16 Gate 3 certified: RFC .reuse + port balance on HMMA256 M=16 11w SK=4 (-0.30%, 0 bit diffs)",
        },
        {
            "kernel_substring": "gate_hmma256_direct_v5_kernelILi4ELi11ELi1ELi2ELb",
            "mode": "sched_config",
            "sched_name": "sm120_tensor_yield_auto",
            "rationale": "W16 Gate 3 certified: sm120_tensor_yield_auto on HMMA256 M=2..8 4w SK=11 (-0.19% M=4, 0 bit diffs)",
        },
    ],
    "vllm_moet_nemochonk_gdp_sm120": [
        {
            "kernel_substring": "gdp_decode_w4_kernel",
            "mode": "sched_config",
            "sched_name": "sm120_flag_rule_alu",
            "rationale": "Gate 3 certified: -0.46% (4.441->4.421 us), t=+20.55, 16/16 wins, 0 bit diffs",
        },
    ],
    "vllm_moet_flash_trellis_kv_smqa": [
        {
            "kernel_substring": "k_smqa_trellis_gather_bf16",
            "mode": "rewrite",
            "passes": ["l2-policy:evict-first"],
            "rationale": "Gate 3 certified: -3.03% (8.220->7.971 us), t=+2.10, 13/16 wins, 0 bit diffs",
        },
    ],
    "vllm_moet_qwen4_exl3_sm120": [
        {
            "kernel_substring": "q4_exl3_dense_v2_kernelILi7ELi1",
            "mode": "rewrite",
            "passes": ["sm120-shfl-ffma-y0"],
            "rationale": "Gate 3 certified: -1.79% (40.061->39.342 us), t=+2.10, 12/16 wins, 0 bit diffs",
        },
    ],
}


def detect_family(so_path: Path) -> str | None:
    stem = so_path.name
    for fam in CERTIFIED_RULES:
        if fam in stem:
            return fam
    return None


def apply_certified_patches(
    in_so: Path,
    out_so: Path,
    *,
    family: str | None = None,
    arch: str = "sm_120",
    bridge: CubitBridge | None = None,
    dry_run: bool = False,
) -> dict:
    br = bridge or CubitBridge()
    fam = family or detect_family(in_so)
    rules = CERTIFIED_RULES.get(fam or "", [])
    cubins = extract_cubins(in_so)
    if not cubins:
        raise RuntimeError(f"No embedded SM120 cubins found in {in_so}")

    pipe = RewritePipeline(bridge=br)
    sm120_entries = {e.name: e for e in build_portfolio(arch)}
    replacements: dict[str, bytes] = {}
    applied_log: list[dict] = []

    for ci, cb in enumerate(cubins):
        orig_sha = hashlib.sha256(cb.data).hexdigest()
        cur_cubin = cb.data
        sass_map = br.disassemble_frozen(cur_cubin)
        cubin_changed = False

        for rule in rules:
            sub = rule["kernel_substring"]
            matched = [kn for kn in sorted(sass_map.keys()) if sub in kn]
            for kn in matched:
                cur_sass = br.disassemble_frozen(cur_cubin, kernel=kn)[kn]
                mode = rule["mode"]
                if mode == "rewrite":
                    res = pipe.run(
                        cur_sass,
                        rule["passes"],
                        arch=arch,
                        kernel_name=kn,
                        template_bytes=cur_cubin,
                        verify=True,
                    )
                    sites = sum(r.sites_applied for r in res.pass_results if r.applied and not r.rolled_back)
                    rolled = any(r.rolled_back for r in res.pass_results)
                    ok = (not rolled) and (sites > 0) and (res.final_cubin is not None)
                    if ok:
                        cur_cubin = res.final_cubin
                        cubin_changed = True
                    applied_log.append({
                        "cubin_idx": ci,
                        "kernel": kn,
                        "mode": mode,
                        "spec": rule["passes"],
                        "applied": ok,
                        "sites": sites,
                        "rolled_back": rolled,
                        "rationale": rule["rationale"],
                    })
                elif mode == "sched_config":
                    sname = rule["sched_name"]
                    entry = sm120_entries.get(sname)
                    if entry is None:
                        raise RuntimeError(f"Unknown SchedConfig entry: {sname}")
                    funnel = CertificationFunnel(
                        br, cur_cubin, cur_sass, kn, arch, physics_model="hybrid", power_cap_w=400.0
                    )
                    cands = run_portfolio_search(
                        funnel, cur_sass, arch, entries=[entry], max_workers=4, top_k=1
                    )
                    ok = bool(cands and cands[0].cubin_bytes is not None)
                    if ok:
                        cur_cubin = cands[0].cubin_bytes
                        cubin_changed = True
                    applied_log.append({
                        "cubin_idx": ci,
                        "kernel": kn,
                        "mode": mode,
                        "spec": sname,
                        "applied": ok,
                        "rationale": rule["rationale"],
                    })

        if cubin_changed:
            replacements[orig_sha] = cur_cubin

    roundtrip_ok = True
    if not dry_run:
        out_so.parent.mkdir(parents=True, exist_ok=True)
        if replacements:
            rep = patch_binary(in_so, replacements, out_so, bridge=br)
            roundtrip_ok = rep.verified_roundtrip
            assert roundtrip_ok, f"Roundtrip verification FAILED on {out_so}"
        else:
            out_so.write_bytes(in_so.read_bytes())

    return {
        "input": str(in_so),
        "output": str(out_so),
        "family": fam,
        "arch": arch,
        "dry_run": dry_run,
        "cubins_patched": len(replacements),
        "roundtrip_ok": roundtrip_ok,
        "kernels_patched": sum(1 for x in applied_log if x["applied"]),
        "details": applied_log,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Gate 0+1+3 certified sasskit binary patcher for Flash PRO 6000 .so binaries")
    ap.add_argument("input", type=Path)
    ap.add_argument("-o", "--output", type=Path, required=True)
    ap.add_argument("--family", type=str, default=None)
    ap.add_argument("--arch", type=str, default="sm_120")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    report = apply_certified_patches(
        args.input, args.output, family=args.family, arch=args.arch, dry_run=args.dry_run
    )
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"patch_flash_so_sasskit: {args.input.name} -> {args.output.name} "
        f"(family={report['family']}, kernels_patched={report['kernels_patched']}, roundtrip={report['roundtrip_ok']})"
    )
    for d in report["details"]:
        print(f"  [{'APPLIED' if d['applied'] else 'SKIPPED'}] {d['kernel'][:72]:72s} | {d['mode']}:{d['spec']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
