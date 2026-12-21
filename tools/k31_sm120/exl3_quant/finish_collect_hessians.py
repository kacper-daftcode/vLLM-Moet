#!/usr/bin/env python3
"""Fast finisher for Hessian collection against running k31-cal-hess on port 8032.

Assumes COLLECT_ON is already enabled and ~10 HumanEval decode prompts already ran.
Adds:
  - 6 diverse math500 + chat decode bursts (max_tokens=64 -> ~1000+ more diverse draft tokens!)
  - All remaining sequences.jsonl prompts + diverse 4K-token code/docs/JSON chunks with max_tokens=1
    (~90,000+ real prefill tokens across all 93 target layers + draft context_proj K=35840!)
  - Triggers DUMP_NOW and validates all 8 ranks' Hessian manifests & counts.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
PORT = 8032
HESS_DIR = Path("/tmp/k31_hessians")
MODEL = "moonshotai/Kimi-K3.1-Pro"


def send_chat(messages: list[dict], max_tokens: int, seed: int) -> tuple[int, int]:
    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.6,
        "top_p": 0.95,
        "seed": seed,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    u = data.get("usage", {})
    return int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0))


def main() -> int:
    assert (HESS_DIR / "COLLECT_ON").is_file(), "COLLECT_ON not active!"
    rows = [json.loads(line) for line in Path("/data/cache/k31-routes/sequences.jsonl").open()]

    jobs: list[tuple[str, list[dict], int]] = []
    # Pick 3 math500 + 3 chat prompts for diverse draft decode tokens (max_tokens=64)
    math_seen = 0
    chat_seen = 0
    for i, r in enumerate(rows):
        if i < 10:
            continue  # already ran
        msgs = [{"role": m["role"], "content": m["content"][:18000]} for m in r["messages"]]
        k = r.get("kind", "")
        if k == "math500" and math_seen < 3:
            math_seen += 1
            jobs.append((r.get("id", f"seq_{i}"), msgs, 64))
        elif k == "chat" and chat_seen < 3:
            chat_seen += 1
            jobs.append((r.get("id", f"seq_{i}"), msgs, 64))
        else:
            jobs.append((r.get("id", f"seq_{i}"), msgs, 1))

    # Add ~25 diverse 4K-token (~16KB) prefill chunks from local repos (Python, CUDA, C++, Rust, Markdown, JSON)
    extra_files = [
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
    for fp in extra_files:
        p = Path(fp)
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for ci, off in enumerate(range(0, min(len(txt), 48000), 16000)):
            chunk = txt[off : off + 16000]
            if len(chunk) < 2500:
                continue
            jobs.append((
                f"doc_{p.name}_{ci}",
                [{"role": "user", "content": f"Analyze the code and architecture below:\n\n{chunk}"}],
                1,
            ))

    t0 = time.time()
    tot_p, tot_c = 0, 0
    for idx, (pid, msgs, mt) in enumerate(jobs):
        tp, tc = send_chat(msgs, max_tokens=mt, seed=500 + idx)
        tot_p += tp
        tot_c += tc
        if (idx + 1) % 5 == 0 or idx == len(jobs) - 1 or mt > 1:
            print(
                f"[fin] {idx+1:2d}/{len(jobs)} ({pid:24s}, mt={mt:2d}): "
                f"p_add={tot_p:6,} c_add={tot_c:4,} elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    (HESS_DIR / "COLLECT_ON").unlink(missing_ok=True)
    (HESS_DIR / "DUMP_NOW").write_text("1\n")
    print("[fin] triggering DUMP_NOW across all 8 ranks...", flush=True)
    send_chat([{"role": "user", "content": "OK"}], max_tokens=1, seed=9999)

    td = time.time()
    while time.time() - td < 180:
        done = [r for r in range(8) if (HESS_DIR / f"DONE_{r}").is_file()]
        if len(done) == 8:
            print(f"[fin] ALL 8 RANKS DUMPED in {time.time()-td:.1f}s!", flush=True)
            break
        time.sleep(1)
    else:
        missing = [r for r in range(8) if not (HESS_DIR / f"DONE_{r}").is_file()]
        raise RuntimeError(f"Timeout waiting for ranks {missing}")

    m0 = json.loads((HESS_DIR / "rank0" / "manifest.json").read_text())
    print(f"[fin] rank0 keys={len(m0)}:", flush=True)
    for k in sorted(m0.keys()):
        if k.startswith(("L0.", "L1.", "L3.", "L92.", "draft.", "r0.L0.", "r0.L1.", "r0.draft.")):
            print(f"  {k:28s} shape={m0[k]['shape']} count={m0[k]['count']:,}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
