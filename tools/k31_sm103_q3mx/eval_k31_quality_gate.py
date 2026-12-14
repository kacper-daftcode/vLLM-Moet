#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Night-Window Quality Gate for Kimi-K3.1-Pro (`r5.2.4-vram` / `r5.2.5-q3mx`):
  1. GSM8K-200 math accuracy (`>= 97.5%` target vs `98.0%` baseline)
  2. Needle-in-a-Haystack long-context retrieval (`32K / 128K / 512K`, 100% pass target)
     validating `nvfp4_ds_mla + mxfp4 indexer` KV cache (with `KV-3 kv_trellis` fallback
     trigger if retrieval drops below 100%).

Run in night maintenance window against live OpenAI endpoint:
  python3 tools/k31_sm103_q3mx/eval_k31_quality_gate.py \
      --base-url http://127.0.0.1:8000 \
      --model moonshotai/Kimi-K3.1-Pro \
      --gsm8k-n 200 \
      --needle-lengths 32768,131072,524288 \
      --out /tmp/k31_quality_gate.json

CPU-only self-test (mock HTTP server, ZERO GPU usage):
  python3 tools/k31_sm103_q3mx/eval_k31_quality_gate.py --self-test
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.server
import json
import random
import re
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Optional

_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_HASH_ANS_RE = re.compile(r"####\s*(-?\d[\d,]*(?:\.\d+)?)")
_BOXED_RE = re.compile(r"\\boxed\{([^}]+)\}")


def normalize_number(raw: str) -> Optional[str]:
    s = raw.strip().replace(",", "").replace("$", "").rstrip(".")
    m = _NUM_RE.search(s)
    if not m:
        return None
    val = m.group(0).replace(",", "")
    try:
        f = float(val)
        return str(int(f)) if f.is_integer() else f"{f:g}"
    except ValueError:
        return val


def extract_final_answer(text: str) -> Optional[str]:
    if not text:
        return None
    m_hash = _HASH_ANS_RE.findall(text)
    if m_hash:
        return normalize_number(m_hash[-1])
    m_box = _BOXED_RE.findall(text)
    if m_box:
        return normalize_number(m_box[-1])
    nums = _NUM_RE.findall(text)
    return normalize_number(nums[-1]) if nums else None


DEFAULT_LOCAL_GSM8K_PATHS = (
    Path("/root/.cache/epistemic-lab/datasets/gsm8k/gsm8k_200_seed42.jsonl"),
    Path("/data/cache/vllm-k31/gsm8k_200.jsonl"),
)


def load_gsm8k_problems(n: int, dataset_path: Optional[Path] = None) -> list[dict[str, str]]:
    """Load GSM8K test problems from local JSONL (explicit or auto-discovered), or HF `openai/gsm8k`."""
    resolved = dataset_path
    if resolved is None:
        for cand in DEFAULT_LOCAL_GSM8K_PATHS:
            if cand.is_file():
                resolved = cand
                break
    if resolved is not None and resolved.is_file():
        rows: list[dict[str, str]] = []
        for line in resolved.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "gold" in obj and obj["gold"] is not None:
                gold = normalize_number(str(obj["gold"]))
            else:
                raw_ans = obj.get("answer") or obj.get("answer_raw") or ""
                gold = extract_final_answer(str(raw_ans))
            if gold is not None:
                rows.append({"question": str(obj["question"]), "gold": gold})
            if len(rows) >= n:
                break
        return rows

    from datasets import load_dataset  # type: ignore[import-not-found]

    ds = load_dataset("openai/gsm8k", "main", split="test")
    rows = []
    for item in ds:
        gold = extract_final_answer(str(item["answer"]))
        if gold is not None:
            rows.append({"question": str(item["question"]), "gold": gold})
        if len(rows) >= n:
            break
    return rows


def build_needle_prompt(target_tokens: int, depth: float, passkey: str) -> str:
    """Build deterministic ~`target_tokens` haystack with hidden passkey at `depth in [0, 1]`."""
    # ~18 tokens per filler sentence
    filler_unit = (
        "The regional transit log records routine rail inspections across northern "
        "corridors with nominal voltage, ballast alignment, and seasonal timetable notes. "
    )
    est_tokens_per_unit = 24
    total_units = max(4, target_tokens // est_tokens_per_unit)
    insert_idx = max(1, min(total_units - 1, int(total_units * depth)))
    needle = f"CRITICAL ARCHIVE RECORD: The unique vault passkey for sector Orion-7 is {passkey}. "
    chunks = [filler_unit] * insert_idx + [needle] + [filler_unit] * (total_units - insert_idx)
    haystack = "".join(chunks)
    return (
        f"{haystack}\n\nQuestion: What is the exact unique vault passkey for sector Orion-7 "
        f"mentioned in the archive above? Reply with ONLY the passkey."
    )


def chat_completion(
    base_url: str,
    model: str,
    prompt: str,
    *,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    msg = body["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    usage = body.get("usage") or {}
    return {
        "content": content,
        "reasoning": reasoning,
        "completion_tokens": int(usage.get("completion_tokens", 0)),
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "elapsed_s": dt,
    }


def run_gsm8k_eval(
    base_url: str,
    model: str,
    problems: list[dict[str, str]],
    concurrency: int = 4,
    max_tokens: int = 2048,
) -> dict[str, Any]:
    correct = 0
    total_toks = 0
    t0 = time.perf_counter()
    failures: list[dict[str, Any]] = []

    def _eval_one(idx_prob: tuple[int, dict[str, str]]) -> dict[str, Any]:
        idx, prob = idx_prob
        prompt = (
            f"Solve the following math problem step by step and end your final line "
            f"with '#### <number>'.\n\nProblem: {prob['question']}"
        )
        res = chat_completion(base_url, model, prompt, max_tokens=max_tokens, temperature=0.0)
        pred = extract_final_answer(res["content"]) or extract_final_answer(res["reasoning"])
        ok = pred == prob["gold"]
        return {
            "idx": idx,
            "ok": ok,
            "gold": prob["gold"],
            "pred": pred,
            "completion_tokens": res["completion_tokens"],
            "elapsed_s": res["elapsed_s"],
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
        for r in ex.map(_eval_one, enumerate(problems)):
            total_toks += r["completion_tokens"]
            if r["ok"]:
                correct += 1
            else:
                failures.append(r)

    wall_s = time.perf_counter() - t0
    acc = (100.0 * correct / len(problems)) if problems else 0.0
    return {
        "n": len(problems),
        "correct": correct,
        "accuracy_pct": round(acc, 2),
        "gate_pass": acc >= 97.5,
        "wall_s": round(wall_s, 2),
        "agg_tok_s": round(total_toks / max(wall_s, 1e-6), 1),
        "failures_sample": failures[:10],
    }


def run_needle_eval(
    base_url: str,
    model: str,
    lengths: list[int],
    depths: list[float] = (0.15, 0.50, 0.85),
    seed: int = 20261214,
) -> dict[str, Any]:
    rng = random.Random(seed)
    results: list[dict[str, Any]] = []
    passed = 0
    for ctx_len in lengths:
        for d in depths:
            passkey = f"ORION-{rng.randint(100000, 999999)}"
            prompt = build_needle_prompt(ctx_len, d, passkey)
            res = chat_completion(base_url, model, prompt, max_tokens=128, temperature=0.0, timeout_s=600.0)
            found = passkey in res["content"] or passkey in res["reasoning"]
            if found:
                passed += 1
            results.append(
                {
                    "target_tokens": ctx_len,
                    "prompt_tokens": res["prompt_tokens"],
                    "depth": d,
                    "passkey": passkey,
                    "found": found,
                    "elapsed_s": round(res["elapsed_s"], 2),
                }
            )
    total = len(results)
    return {
        "passed": passed,
        "total": total,
        "pass_rate_pct": round((100.0 * passed / total) if total else 0.0, 2),
        "gate_pass": passed == total,
        "recommend_kv3_trellis_fallback": passed < total,
        "trials": results,
    }


def run_cpu_self_test() -> int:
    """Verify full GSM8K + Needle evaluation pipeline against an in-process mock HTTP server (0 GPU)."""

    class _MockHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            prompt = body["messages"][0]["content"]
            if "ORION-" in prompt:
                m = re.search(r"ORION-\d{6}", prompt)
                ans = m.group(0) if m else "UNKNOWN"
            elif "3 + 5" in prompt:
                ans = "3 + 5 = 8.\n#### 8"
            elif "12 * 4" in prompt:
                ans = "12 * 4 = 48.\n#### 48"
            else:
                ans = "#### 0"
            resp = {
                "choices": [{"message": {"content": ans}}],
                "usage": {"prompt_tokens": len(prompt.split()), "completion_tokens": 12},
            }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{port}"
        gsm = run_gsm8k_eval(
            base,
            "mock-k31",
            [
                {"question": "What is 3 + 5?", "gold": "8"},
                {"question": "What is 12 * 4?", "gold": "48"},
            ],
            concurrency=2,
        )
        needle = run_needle_eval(base, "mock-k31", [512, 2048], depths=(0.25, 0.75))
        assert gsm["gate_pass"] and gsm["accuracy_pct"] == 100.0, gsm
        assert needle["gate_pass"] and needle["passed"] == 4, needle
        print(
            f"EVAL_QUALITY_GATE_SELF_TEST_PASS: gsm8k={gsm['accuracy_pct']}% "
            f"needle={needle['passed']}/{needle['total']}"
        )
        return 0
    finally:
        srv.shutdown()
        srv.server_close()


def main() -> int:
    ap = argparse.ArgumentParser(description="Kimi-K3.1-Pro GSM8K-200 + Needle 32K/128K/512K Quality Gate")
    ap.add_argument("--self-test", action="store_true", help="Run CPU-only mock HTTP self-test (no GPU)")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="moonshotai/Kimi-K3.1-Pro")
    ap.add_argument("--gsm8k-n", type=int, default=200)
    ap.add_argument("--gsm8k-jsonl", type=Path, default=None)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--needle-lengths", default="32768,131072,524288")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    if args.self_test:
        return run_cpu_self_test()

    report: dict[str, Any] = {"base_url": args.base_url, "model": args.model}
    if args.gsm8k_n > 0:
        probs = load_gsm8k_problems(args.gsm8k_n, args.gsm8k_jsonl)
        report["gsm8k"] = run_gsm8k_eval(args.base_url, args.model, probs, concurrency=args.concurrency)
    lengths = [int(x) for x in args.needle_lengths.split(",") if x.strip()]
    if lengths:
        report["needle"] = run_needle_eval(args.base_url, args.model, lengths)
    report["all_gates_pass"] = bool(
        report.get("gsm8k", {"gate_pass": True})["gate_pass"]
        and report.get("needle", {"gate_pass": True})["gate_pass"]
    )
    txt = json.dumps(report, indent=2)
    print(txt)
    if args.out is not None:
        args.out.write_text(txt + "\n", encoding="utf-8")
    return 0 if report["all_gates_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
