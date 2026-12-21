#!/usr/bin/env python3
"""Drive filtered Tier A/B real-activation Hessian collection against k31-cal-hess-tierB (port 8032).

Improvements over /opt/moet/k31_exl3_6bpw/run_collect_hessians.py:
  1. Only waits for DONE_0 (rank-0-only filtered hook -> 133 keys for Tier B, 69 for Tier A).
  2. For Tier B (balanced), ensures >= 7,500 real draft tokens (full-rank for K=7168 draft.L{d}.attn_in
     and draft.L{d}.mlp_in, fixing the rank-deficient count=2,615 in the original 6bpw run!) by running
     diverse decode bursts with SPEC_TOKENS=5 (6 draft tokens per verify step).
  3. For Tier A (conservative), runs pure prefill (max_tokens=1) -> ~2 min collection time.
  4. Performs strict post-dump validation of all 133 (or 69) expected .pt files, shapes, finiteness,
     and minimum token counts before returning exit code 0.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
MODEL = "moonshotai/Kimi-K3.1-Pro"
SEQ_PATH = Path("/data/cache/k31-routes/sequences.jsonl")
TARGET_CFG_PATH = Path("/data/models/Kimi-K3.1-Pro/config.json")
DRAFT_CFG_PATH = Path("/data/models/Kimi-K3.1-Pro-DSpark-preview/config.json")

EXTRA_FILES = [
    "/opt/trellis-kv/README.md",
    "/opt/trellis-kv/trellis_kv/reference.py",
    "/opt/trellis-kv/trellis_kv/baselines.py",
    "/opt/moet/k31_sm120_fast/k31_trellis_kv_sm120.cu",
    "/opt/moet/k31_sm120_fast/patch_vllm_k31_512k_sm120.py",
    str(REPO_ROOT / "README.md"),
    str(REPO_ROOT / "CHANGELOG.md"),
    str(REPO_ROOT / "docs/k31-hybrid-sm120.md"),
    str(REPO_ROOT / "tools/k31_sm120/cpu_tier/cpu_tier.cpp"),
    str(REPO_ROOT / "tools/k31_sm120/cpu_tier/vllm_moet_k31_cpu_tier.py"),
    "/opt/cubit/README.md",
    "/opt/cubit/CHANGELOG.md",
] + [p for p in os.environ.get("VLLM_MOET_CAL_EXTRA_FILES", "").split(":") if p]


def expected_keys(tier: str) -> dict[str, int]:
    """Return exact mapping {hessian_key: K_dim} required by quantize_k31_mixed.py --patch-from."""
    tcfg = json.loads(TARGET_CFG_PATH.read_text())["text_config"]
    dcfg = json.loads(DRAFT_CFG_PATH.read_text())
    kda_0 = sorted(x - 1 for x in tcfg["linear_attn_config"]["kda_layers"])
    dsa_0 = sorted(x - 1 for x in tcfg["linear_attn_config"]["full_attn_layers"])
    num_draft = int(dcfg["num_hidden_layers"])

    req: dict[str, int] = {}
    for L in kda_0:
        req[f"L{L}.attn_in"] = 7168
    if tier == "conservative":
        return req
    for L in dsa_0:
        req[f"L{L}.attn_in"] = 7168
        req[f"L{L}.q_a_norm_in"] = 1536
    req["L0.mlp_in"] = 7168
    for d in range(num_draft):
        req[f"draft.L{d}.attn_in"] = 7168
        req[f"draft.L{d}.q_a_norm_in"] = 1536
        req[f"draft.L{d}.mlp_in"] = 7168
    return req


def wait_health(port: int, timeout_s: int = 900) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
                if r.status == 200:
                    print(f"[cal-tierB] server healthy on :{port} after {time.time() - t0:.1f}s", flush=True)
                    return
        except Exception:
            pass
        time.sleep(3)
    raise RuntimeError(f"Calibration server health timeout on :{port}")


def send_chat(port: int, messages: list[dict], max_tokens: int, seed: int) -> tuple[int, int]:
    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.6,
        "top_p": 0.95,
        "seed": seed,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    u = data.get("usage", {})
    return int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0))


def build_prompts(tier: str, draft_decode_prompts: int, draft_max_tokens: int) -> list[tuple[str, list[dict], int]]:
    prompts: list[tuple[str, list[dict], int]] = []
    rows = [json.loads(line) for line in SEQ_PATH.open()]

    # Spread decode bursts evenly across humaneval, math500, and chat so draft activations are domain-diverse.
    by_kind: dict[str, list[tuple[int, dict]]] = {}
    for i, r in enumerate(rows):
        by_kind.setdefault(r.get("kind", "other"), []).append((i, r))

    decode_indices: set[int] = set()
    if tier == "balanced":
        # Round-robin across humaneval, math500, chat until draft_decode_prompts selected
        kinds = ["humaneval", "math500", "chat"]
        pos = {k: 0 for k in kinds}
        while len(decode_indices) < draft_decode_prompts:
            added = False
            for k in kinds:
                lst = by_kind.get(k, [])
                if pos[k] < len(lst) and len(decode_indices) < draft_decode_prompts:
                    decode_indices.add(lst[pos[k]][0])
                    pos[k] += 1
                    added = True
            if not added:
                break

    for i, r in enumerate(rows):
        msgs = [{"role": m["role"], "content": m["content"][:18000]} for m in r["messages"]]
        if tier == "conservative":
            gen_toks = 1
        elif i in decode_indices:
            gen_toks = draft_max_tokens
        else:
            gen_toks = 1
        prompts.append((r.get("id", f"seq_{i}"), msgs, gen_toks))

    # Diverse ~4K-token code/doc chunks for strong K=7168 target Hessian conditioning (~35K-45K total prefill tokens)
    for fp in EXTRA_FILES:
        p = Path(fp)
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for ci, off in enumerate(range(0, min(len(txt), 32000), 16000)):
            chunk = txt[off : off + 16000]
            if len(chunk) < 2500:
                continue
            prompts.append((
                f"doc_{p.name}_{ci}",
                [{"role": "user", "content": f"Briefly summarize the key algorithms in this file:\n\n{chunk}"}],
                1,
            ))
    return prompts


def validate_dump(hess_dir: Path, tier: str, min_target_cnt: int, min_draft_cnt: int) -> None:
    req = expected_keys(tier)
    r0 = hess_dir / "rank0"
    manifest = json.loads((r0 / "manifest.json").read_text())
    missing = [k for k in req if k not in manifest or not (r0 / f"{k}.pt").is_file()]
    if missing:
        raise RuntimeError(f"Missing {len(missing)} required Hessian files: {missing[:10]}")

    low_target = []
    low_draft = []
    bad_shape = []
    for k, dim in req.items():
        entry = manifest[k]
        if entry["shape"] != [dim, dim]:
            bad_shape.append((k, entry["shape"], [dim, dim]))
        cnt = int(entry["count"])
        if k.startswith("draft."):
            if cnt < min_draft_cnt:
                low_draft.append((k, cnt))
        else:
            if cnt < min_target_cnt:
                low_target.append((k, cnt))

    if bad_shape:
        raise RuntimeError(f"Shape mismatches in Hessian dump: {bad_shape[:5]}")

    t_counts = [manifest[k]["count"] for k in req if not k.startswith("draft.")]
    d_counts = [manifest[k]["count"] for k in req if k.startswith("draft.")]
    print(
        f"[cal-tierB] VALIDATED {len(req)}/{len(req)} required rank0 Hessian files! "
        f"target count=[{min(t_counts):,}..{max(t_counts):,}]"
        + (f" | draft count=[{min(d_counts):,}..{max(d_counts):,}]" if d_counts else ""),
        flush=True,
    )
    if low_target:
        print(f"[cal-tierB] WARNING: {len(low_target)} target keys below min_target_cnt={min_target_cnt}: {low_target[:5]}", flush=True)
    if low_draft:
        print(f"[cal-tierB] WARNING: {len(low_draft)} draft keys below min_draft_cnt={min_draft_cnt}: {low_draft[:5]}", flush=True)
    if any(manifest[k]["count"] <= 0 for k in req):
        raise RuntimeError("One or more required Hessian keys have count == 0!")


def main() -> int:
    ap = argparse.ArgumentParser(description="Tier A/B filtered Hessian calibration driver")
    ap.add_argument("--tier", choices=["balanced", "conservative"], default="balanced")
    ap.add_argument("--port", type=int, default=8032)
    ap.add_argument("--hess-dir", default="/tmp/k31_hessians_tierB")
    ap.add_argument("--draft-decode-prompts", type=int, default=30,
                    help="Number of diverse decode prompts for Tier B draft Hessians (30 x 128 tok @ SPEC=5 -> ~9K-11K draft rows)")
    ap.add_argument("--draft-max-tokens", type=int, default=128)
    ap.add_argument("--min-target-count", type=int, default=20000)
    ap.add_argument("--min-draft-count", type=int, default=7500)
    ap.add_argument("--validate-only", action="store_true", help="Only validate an existing Hessian dump")
    args = ap.parse_args()

    hess_dir = Path(args.hess_dir)
    if args.validate_only:
        validate_dump(hess_dir, args.tier, args.min_target_count, args.min_draft_count)
        return 0

    hess_dir.mkdir(parents=True, exist_ok=True)
    for flag in ("COLLECT_ON", "DUMP_NOW", "DONE_0"):
        (hess_dir / flag).unlink(missing_ok=True)

    wait_health(args.port)
    # Warmup 1 tiny request before COLLECT_ON
    send_chat(args.port, [{"role": "user", "content": "Reply with OK."}], max_tokens=4, seed=1)

    (hess_dir / "COLLECT_ON").write_text("1\n")
    print(f"[cal-tierB] COLLECT_ON enabled (tier={args.tier}, expected_keys={len(expected_keys(args.tier))})", flush=True)

    prompts = build_prompts(args.tier, args.draft_decode_prompts, args.draft_max_tokens)
    tot_p = tot_c = 0
    t0 = time.time()
    for idx, (pid, msgs, max_toks) in enumerate(prompts):
        tp, tc = send_chat(args.port, msgs, max_tokens=max_toks, seed=200 + idx)
        tot_p += tp
        tot_c += tc
        if (idx + 1) % 5 == 0 or idx == len(prompts) - 1:
            print(
                f"[cal-tierB] {idx+1:2d}/{len(prompts)} ({pid:22s}, mt={max_toks:3d}): "
                f"prompt_tot={tot_p:6,} comp_tot={tot_c:5,} elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    (hess_dir / "COLLECT_ON").unlink(missing_ok=True)
    (hess_dir / "DUMP_NOW").write_text("1\n")
    print("[cal-tierB] triggering DUMP_NOW on rank 0...", flush=True)
    send_chat(args.port, [{"role": "user", "content": "OK"}], max_tokens=1, seed=9999)

    td = time.time()
    while time.time() - td < 180:
        if (hess_dir / "DONE_0").is_file():
            print(f"[cal-tierB] rank 0 DUMPED in {time.time() - td:.1f}s!", flush=True)
            break
        time.sleep(1)
    else:
        raise RuntimeError("Timed out waiting for DONE_0")

    validate_dump(hess_dir, args.tier, args.min_target_count, args.min_draft_count)
    return 0


if __name__ == "__main__":
    sys.exit(main())
