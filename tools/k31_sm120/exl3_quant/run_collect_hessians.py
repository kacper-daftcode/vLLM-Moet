#!/usr/bin/env python3
"""Drive real-activation Hessian collection against the calibration vLLM server on port 8032.

Sends diverse calibration prompts (HumanEval, Math500, Chat, LongCtx from sequences.jsonl +
source code/docs from /opt/vLLM-Moet and /opt/trellis-kv), generating enough decode steps
(with SPEC_TOKENS=5 -> 6 draft tokens/step) so both all 93 target layers and all 5 DSpark
draft layers (+ context_proj 35840-wide input) get well-conditioned real X^T X Hessians.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from pathlib import Path

PORT = int(os.environ.get("CAL_PORT", "8032"))
HESS_DIR = Path(os.environ.get("HESS_DIR", "/tmp/k31_hessians"))
MODEL = "moonshotai/Kimi-K3.1-Pro"


def wait_health(timeout_s: int = 900) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3) as r:
                if r.status == 200:
                    print(f"[cal] server healthy after {time.time() - t0:.1f}s", flush=True)
                    return
        except Exception:
            pass
        time.sleep(3)
    raise RuntimeError("Calibration server health timeout")


def send_chat(messages: list[dict], max_tokens: int, seed: int = 42) -> tuple[int, int]:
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


def build_prompts() -> list[tuple[str, list[dict], int]]:
    prompts: list[tuple[str, list[dict], int]] = []
    # 1. Diverse sequences from /data/cache/k31-routes/sequences.jsonl (humaneval, math500, chat, longctx)
    seq_path = Path("/data/cache/k31-routes/sequences.jsonl")
    with seq_path.open() as f:
        rows = [json.loads(line) for line in f]
    # Keep prompts under ~6000 tokens (max_model_len=8192)
    for i, r in enumerate(rows):
        msgs = r["messages"]
        chars = sum(len(m.get("content", "")) for m in msgs)
        if chars > 20000:
            # Trim longctx prompt to ~18000 chars (~5000 tokens) so it fits max_model_len=8192
            trimmed = []
            for m in msgs:
                trimmed.append({"role": m["role"], "content": m["content"][:18000]})
            msgs = trimmed
        # Give higher decode budget on first 22 prompts (diverse mix) so draft layers get >= 6000 tokens!
        gen_toks = 128 if i < 22 else 24
        prompts.append((r.get("id", f"seq_{i}"), msgs, gen_toks))

    # 2. Extra diverse real code + markdown chunks (~40K tokens of prefill!) for rock-solid full-rank context_proj (K=35840)
    extra_files = [
        "/opt/trellis-kv/README.md",
        "/opt/trellis-kv/trellis_kv/reference.py",
        "/opt/trellis-kv/trellis_kv/baselines.py",
        "/opt/moet/k31_sm120_fast/k31_trellis_kv_sm120.cu",
        "/opt/moet/k31_sm120_fast/patch_vllm_k31_512k_sm120.py",
        "/opt/vLLM-Moet/README.md",
        "/opt/vLLM-Moet/CHANGELOG.md",
        "/opt/vLLM-Moet/tools/k31_sm120/cpu_tier/cpu_tier.cpp",
        "/opt/vLLM-Moet/tools/k31_sm120/cpu_tier/vllm_moet_k31_cpu_tier.py",
    ]
    for fp in extra_files:
        p = Path(fp)
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        # Split into ~16000-char (~4000-token) chunks
        for ci, off in enumerate(range(0, min(len(txt), 48000), 16000)):
            chunk = txt[off : off + 16000]
            if len(chunk) < 2000:
                continue
            prompts.append((
                f"code_{p.name}_{ci}",
                [{"role": "user", "content": f"Briefly summarize the key algorithms in this file:\n\n{chunk}"}],
                16,
            ))
    return prompts


def main() -> int:
    HESS_DIR.mkdir(parents=True, exist_ok=True)
    for flag in ("COLLECT_ON", "DUMP_NOW"):
        p = HESS_DIR / flag
        if p.exists():
            p.unlink()
    for r in range(8):
        p = HESS_DIR / f"DONE_{r}"
        if p.exists():
            p.unlink()

    wait_health()
    # Warmup 1 tiny request BEFORE enabling COLLECT_ON
    send_chat([{"role": "user", "content": "Reply with OK."}], max_tokens=4, seed=1)

    # Enable Hessian collection!
    (HESS_DIR / "COLLECT_ON").write_text("1\n")
    print("[cal] COLLECT_ON enabled!", flush=True)

    prompts = build_prompts()
    tot_p, tot_c = 0, 0
    t0 = time.time()
    for idx, (pid, msgs, max_toks) in enumerate(prompts):
        tp, tc = send_chat(msgs, max_tokens=max_toks, seed=100 + idx)
        tot_p += tp
        tot_c += tc
        if (idx + 1) % 5 == 0 or idx == len(prompts) - 1:
            print(
                f"[cal] {idx+1:2d}/{len(prompts)} ({pid}): prompt_tot={tot_p:,} comp_tot={tot_c:,} "
                f"elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    # Disable collection & trigger dump on all 8 ranks
    (HESS_DIR / "COLLECT_ON").unlink(missing_ok=True)
    (HESS_DIR / "DUMP_NOW").write_text("1\n")
    print("[cal] triggering DUMP_NOW across all 8 ranks...", flush=True)
    # 1 tiny request triggers hooked_apply -> _maybe_dump() on all 8 workers!
    send_chat([{"role": "user", "content": "1"}], max_tokens=1, seed=999)

    # Wait for all 8 DONE_{r} files
    td = time.time()
    while time.time() - td < 180:
        done = [r for r in range(8) if (HESS_DIR / f"DONE_{r}").is_file()]
        if len(done) == 8:
            print(f"[cal] ALL 8 RANKS DUMPED in {time.time() - td:.1f}s!", flush=True)
            break
        time.sleep(1)
    else:
        missing = [r for r in range(8) if not (HESS_DIR / f"DONE_{r}").is_file()]
        raise RuntimeError(f"Timed out waiting for ranks {missing} to dump Hessians")

    # Verify manifest summary
    m0 = json.loads((HESS_DIR / "rank0" / "manifest.json").read_text())
    print(f"[cal] rank0 keys={len(m0)}; sample counts:", flush=True)
    for k in sorted(m0.keys()):
        if k.startswith(("L0.", "L1.", "L3.", "draft.", "r0.L0.", "r0.L1.", "r0.draft.")):
            print(f"  {k:28s} shape={m0[k]['shape']} count={m0[k]['count']:,}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
