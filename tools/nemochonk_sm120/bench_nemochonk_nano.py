#!/usr/bin/env python3
"""Comprehensive SM120 speed + quality benchmark suite for NemoChonk-Nano-95B-A7B-Preview.

Mirrors the NemoChonk-Flash benchmark methodology (docs/benchmarks/nemochonk-sm120-2026-12-18.md):
  - C=1 decode: math_step, prime_check, code_fib, fraser_greedy, fraser_sampled (t=1.0, min_p=0.005)
    with Prometheus /metrics step-rate and MTP acceptance tracking
  - C=4 & C=8 concurrent aggregate decode
  - Cold prefill throughput (unique random prefix to defeat prefix cache) at 5K / 32K / 128K
  - Quality gates: greedy prefix dump (for SERVED=0 vs SERVED=1 parity), GSM8K-100 (or N),
    NIAH (32K / 128K / 256K), Mistral tool calling, Pixtral vision
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import json
import random
import re
import statistics
import struct
import sys
import time
import urllib.request
import zlib
from pathlib import Path
from typing import Any

PROMPTS = {
    "math_step": (
        "Solve step by step: Find all positive integers n such that n^2 + 5n + 13 is a perfect square. "
        "Verify every solution and prove there are no others."
    ),
    "prime_check": (
        "Write a well-structured Python module implementing deterministic Miller-Rabin primality testing "
        "for all 64-bit integers, Pollard's rho factorization, and a thorough test suite."
    ),
    "code_fib": (
        "Implement an ultra-fast Python library for computing Fibonacci numbers using fast doubling, "
        "matrix exponentiation, Pisano periods, and modular arithmetic, with docstrings and unit tests."
    ),
    "fraser_code": (
        "Write a complete, production-ready single-file Python asynchronous HTTP/1.1 reverse proxy and load "
        "balancer using only asyncio and the standard library. Include health checks, weighted round-robin "
        "routing, connection pooling, graceful shutdown, request timeouts, structured JSON logging, and "
        "an automated self-test."
    ),
}


def http_post(url: str, payload: dict[str, Any], timeout: float = 600.0) -> tuple[float, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
    dt = time.perf_counter() - t0
    return dt, json.loads(raw)


def stream_chat(url: str, payload: dict[str, Any], timeout: float = 600.0) -> dict[str, Any]:
    p = dict(payload)
    p["stream"] = True
    p["stream_options"] = {"include_usage": True}
    data = json.dumps(p).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    t_first: float | None = None
    usage: dict[str, Any] = {}
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            chunk = json.loads(body)
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning") or delta.get("reasoning_content") or ""
                if (c or r) and t_first is None:
                    t_first = time.perf_counter()
                if c:
                    content_parts.append(c)
                if r:
                    reasoning_parts.append(r)
    t_end = time.perf_counter()
    ttft = (t_first - t0) if t_first is not None else (t_end - t0)
    gen_dt = max(1e-6, t_end - (t_first if t_first is not None else t0))
    comp = int(usage.get("completion_tokens", 0))
    ptok = int(usage.get("prompt_tokens", 0))
    # Decode rate after first token (comp - 1 tokens over gen_dt)
    dec_tps = max(0, comp - 1) / gen_dt if comp > 1 else comp / max(1e-6, t_end - t0)
    return {
        "prompt_tokens": ptok,
        "completion_tokens": comp,
        "ttft_s": ttft,
        "wall_s": t_end - t0,
        "gen_s": gen_dt,
        "decode_tps": dec_tps,
        "wall_tps": comp / max(1e-6, t_end - t0),
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
    }


def get_metrics(base: str) -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        with urllib.request.urlopen(f"{base}/metrics", timeout=10) as r:
            text = r.read().decode("utf-8", errors="replace")
        for line in text.splitlines():
            if line.startswith("#") or not line.strip():
                continue
            for key in (
                "vllm:spec_decode_num_drafts_total",
                "vllm:spec_decode_num_draft_tokens_total",
                "vllm:spec_decode_num_accepted_tokens_total",
                "vllm:generation_tokens_total",
                "vllm:prompt_tokens_total",
            ):
                if line.startswith(key):
                    val = float(line.rsplit(" ", 1)[-1])
                    out[key] = out.get(key, 0.0) + val
    except Exception:
        pass
    return out


def bench_c1(base: str, model: str, max_tokens: int = 512, repeats: int = 2) -> dict[str, Any]:
    url = f"{base}/v1/chat/completions"
    # Warmup
    stream_chat(url, {"model": model, "messages": [{"role": "user", "content": "Count 1 to 20."}], "max_tokens": 64, "temperature": 0})

    results: dict[str, Any] = {}
    cases = [
        ("math_step", PROMPTS["math_step"], {"temperature": 0.0, "reasoning_effort": "low"}),
        ("prime_check", PROMPTS["prime_check"], {"temperature": 0.0, "reasoning_effort": "low"}),
        ("code_fib", PROMPTS["code_fib"], {"temperature": 0.0, "reasoning_effort": "low"}),
        ("fraser_greedy", PROMPTS["fraser_code"], {"temperature": 0.0, "reasoning_effort": "low"}),
        ("fraser_sampled", PROMPTS["fraser_code"], {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005, "reasoning_effort": "high"}),
    ]
    for name, prompt, extra in cases:
        runs = []
        for r in range(repeats):
            m0 = get_metrics(base)
            # Unique nonce avoids prefix cache hiding prefill / changes slightly? For pure decode speed use clean prompt on greedy!
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                **extra,
            }
            res = stream_chat(url, payload)
            m1 = get_metrics(base)
            drafts = m1.get("vllm:spec_decode_num_drafts_total", 0) - m0.get("vllm:spec_decode_num_drafts_total", 0)
            acc = m1.get("vllm:spec_decode_num_accepted_tokens_total", 0) - m0.get("vllm:spec_decode_num_accepted_tokens_total", 0)
            steps = drafts if drafts > 0 else res["completion_tokens"]
            steps_s = steps / res["gen_s"] if res["gen_s"] > 0 else 0.0
            mean_acc = (acc / drafts + 1.0) if drafts > 0 else 1.0
            runs.append({
                "decode_tps": round(res["decode_tps"], 2),
                "wall_tps": round(res["wall_tps"], 2),
                "ttft_s": round(res["ttft_s"], 3),
                "comp": res["completion_tokens"],
                "steps_s": round(steps_s, 2),
                "tok_per_step": round(mean_acc, 3),
                "sha16": hashlib.sha256((res["reasoning"] + res["content"]).encode()).hexdigest()[:16],
                "prefix80": (res["reasoning"] + res["content"])[:80],
            })
        med = statistics.median(x["decode_tps"] for x in runs)
        best = max(x["decode_tps"] for x in runs)
        med_steps = statistics.median(x["steps_s"] for x in runs)
        med_acc = statistics.median(x["tok_per_step"] for x in runs)
        results[name] = {
            "med_tps": round(med, 1),
            "best_tps": round(best, 1),
            "med_steps_s": round(med_steps, 1),
            "med_tok_per_step": round(med_acc, 2),
            "runs": runs,
        }
        print(f"  C=1 {name:16s}: med={med:6.1f} tok/s (best={best:6.1f}) | {med_steps:5.1f} steps/s | {med_acc:.2f} tok/step | comp={runs[-1]['comp']}", flush=True)
    return results


def bench_concurrent(base: str, model: str, conc: int, max_tokens: int = 512) -> dict[str, Any]:
    url = f"{base}/v1/chat/completions"
    prompts = [
        f"[Request #{i} seed={random.randint(1,999999)}] {PROMPTS['code_fib']}"
        for i in range(conc)
    ]
    m0 = get_metrics(base)
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
        futs = [
            ex.submit(
                stream_chat,
                url,
                {
                    "model": model,
                    "messages": [{"role": "user", "content": p}],
                    "max_tokens": max_tokens,
                    "temperature": 0.0,
                    "reasoning_effort": "low",
                },
            )
            for p in prompts
        ]
        outs = [f.result() for f in futs]
    wall = time.perf_counter() - t0
    m1 = get_metrics(base)
    tot_tok = sum(o["completion_tokens"] for o in outs)
    agg_tps = tot_tok / wall
    med_req_tps = statistics.median(o["decode_tps"] for o in outs)
    drafts = m1.get("vllm:spec_decode_num_drafts_total", 0) - m0.get("vllm:spec_decode_num_drafts_total", 0)
    steps_s = drafts / wall if drafts > 0 else 0.0
    res = {
        "conc": conc,
        "total_tokens": tot_tok,
        "wall_s": round(wall, 3),
        "agg_tps": round(agg_tps, 1),
        "med_per_req_tps": round(med_req_tps, 1),
        "batch_steps_s": round(steps_s, 1),
    }
    print(f"  C={conc:<2d} concurrent     : agg={agg_tps:7.1f} tok/s (per-req med={med_req_tps:5.1f}, batch {steps_s:5.1f} steps/s, {tot_tok} tok in {wall:.2f}s)", flush=True)
    return res


def bench_cold_prefill(base: str, model: str, target_tokens_list: list[int]) -> list[dict[str, Any]]:
    url = f"{base}/v1/chat/completions"
    rng = random.Random(int(time.time()))
    words = [
        "quantum", "telemetry", "kernel", "matrix", "vector", "pipeline", "scheduler", "memory",
        "latency", "bandwidth", "register", "thread", "cluster", "protocol", "network", "storage",
        "packet", "buffer", "cache", "compiler", "runtime", "dispatch", "barrier", "coalesce",
        "gradient", "tensor", "routing", "expert", "sparse", "context", "window", "residual",
    ]
    out = []
    for target in target_tokens_list:
        # ~1.3 tokens per word with random numbers to prevent prefix caching
        n_words = int(target * 0.72)
        nonce = f"COLD_RUN_{rng.randint(10**8, 10**9 - 1)}"
        body = " ".join(f"{words[rng.randrange(len(words))]}{rng.randrange(1000)}" for _ in range(n_words))
        prompt = f"{nonce} Ignore the telemetry log below and reply only with the word OK.\n{body}\nReply OK:"
        res = stream_chat(
            url,
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 8,
                "temperature": 0.0,
                "reasoning_effort": "low",
            },
            timeout=600.0,
        )
        pf_tps = res["prompt_tokens"] / max(1e-6, res["ttft_s"])
        row = {
            "target": target,
            "prompt_tokens": res["prompt_tokens"],
            "ttft_s": round(res["ttft_s"], 3),
            "prefill_tps": round(pf_tps, 0),
        }
        out.append(row)
        print(f"  Cold PF ~{target//1000:3d}K ({res['prompt_tokens']:6d} tok): TTFT={res['ttft_s']:6.2f}s -> {pf_tps:8.0f} tok/s", flush=True)
    return out


def test_niah(base: str, model: str, lengths: list[int]) -> list[dict[str, Any]]:
    url = f"{base}/v1/chat/completions"
    rng = random.Random(20261218)
    sentences = [
        "The telemetry station recorded steady atmospheric pressure across all coastal sectors.",
        "Engine maintenance logs indicated nominal thermal margins throughout the overnight shift.",
        "Archival records from the northern observatory were indexed without formatting errors.",
        "Regional freight schedules remained unchanged despite seasonal winds along the ridge.",
        "Calibration vectors for the acoustic array matched the previous quarterly baseline.",
    ]
    out = []
    for idx, target in enumerate(lengths):
        key = f"COBALT-{rng.randint(100000, 999999)}"
        depth = [0.50, 0.35, 0.65][idx % 3]
        # ~15 tokens per sentence
        n_sent = max(20, target // 16)
        ins = int(n_sent * depth)
        chunks = [f"[{i:05d}] {sentences[rng.randrange(len(sentences))]}" for i in range(n_sent)]
        chunks.insert(ins, f"IMPORTANT SECRET PASSKEY: The hidden vault code is {key}. Remember {key}.")
        prompt = (
            "Read the archive below and extract the exact hidden vault code (format COBALT-XXXXXX). "
            "Output ONLY the code.\n\n" + "\n".join(chunks) + "\n\nWhat is the hidden vault code?"
        )
        res = stream_chat(
            url,
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 256,
                "temperature": 0.0,
                "reasoning_effort": "low",
            },
            timeout=600.0,
        )
        text = res["content"] + "\n" + res["reasoning"]
        passed = key in text
        row = {
            "target": target,
            "prompt_tokens": res["prompt_tokens"],
            "depth": depth,
            "wall_s": round(res["wall_s"], 2),
            "pass": passed,
            "expected": key,
            "got": res["content"].strip()[:60],
        }
        out.append(row)
        print(f"  NIAH {res['prompt_tokens']:6d} tok (depth {depth:.0%}): {'PASS' if passed else 'FAIL'} in {res['wall_s']:.2f}s (got={row['got']!r})", flush=True)
    return out


def test_tools_and_vision(base: str, model: str, check_vision: bool = True) -> dict[str, Any]:
    url = f"{base}/v1/chat/completions"
    res: dict[str, Any] = {}
    # Tool calling
    dt, body = http_post(
        url,
        {
            "model": model,
            "messages": [{"role": "user", "content": "What is the current weather in Warsaw? Use the tool."}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather for a city",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"],
                        },
                    },
                }
            ],
            "tool_choice": "auto",
            "temperature": 0.0,
            "reasoning_effort": "low",
            "max_tokens": 256,
        },
    )
    msg = body["choices"][0]["message"]
    tcs = msg.get("tool_calls") or []
    tool_ok = bool(tcs and tcs[0]["function"]["name"] == "get_weather" and "warsaw" in tcs[0]["function"]["arguments"].lower())
    res["tool_calling"] = {"pass": tool_ok, "wall_s": round(dt, 2), "tool_calls": tcs}
    print(f"  Tool calling: {'PASS' if tool_ok else 'FAIL'} ({dt:.2f}s)", flush=True)

    # Vision (128x128 solid bright red PNG generated with stdlib zlib)
    if check_vision:
        def make_solid_png(w: int, h: int, r: int, g: int, b: int) -> bytes:
            raw = b"".join(b"\x00" + bytes([r, g, b]) * w for _ in range(h))
            def chunk(tag: bytes, data: bytes) -> bytes:
                return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
            ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
            return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")

        b64 = base64.b64encode(make_solid_png(128, 128, 240, 20, 20)).decode()
        try:
            dt, body = http_post(
                url,
                {
                    "model": model,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "What single primary color fills this image? Answer in one word."},
                                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                            ],
                        }
                    ],
                    "temperature": 0.0,
                    "reasoning_effort": "low",
                    "max_tokens": 128,
                },
            )
            txt = (body["choices"][0]["message"].get("content") or "").strip()
            vis_ok = "red" in txt.lower()
            res["vision"] = {"pass": vis_ok, "wall_s": round(dt, 2), "reply": txt[:80]}
            print(f"  Pixtral vision: {'PASS' if vis_ok else 'FAIL'} ({dt:.2f}s, reply={txt[:40]!r})", flush=True)
        except Exception as exc:
            res["vision"] = {"pass": False, "error": str(exc)[:160]}
            print(f"  Pixtral vision: FAIL ({exc})", flush=True)
    return res


def test_gsm8k(base: str, model: str, n: int = 100, conc: int = 8) -> dict[str, Any]:
    url = f"{base}/v1/chat/completions"
    cache = Path("/tmp/gsm8k_test_100.json")
    if not cache.is_file():
        # Fetch first 100 test rows from HuggingFace datasets server
        ds_url = "https://datasets-server.huggingface.co/rows?dataset=openai%2Fgsm8k&config=main&split=test&offset=0&length=100"
        with urllib.request.urlopen(ds_url, timeout=30) as r:
            rows = [item["row"] for item in json.load(r)["rows"]]
        cache.write_text(json.dumps(rows))
    else:
        rows = json.loads(cache.read_text())
    rows = rows[:n]

    def extract_gold(ans: str) -> str:
        m = re.search(r"####\s*([-+]?[\d,\.]+)", ans)
        return m.group(1).replace(",", "").strip() if m else ""

    def extract_pred(text: str) -> str:
        # Handle nested braces like \boxed{70{,}000} and LaTeX thin spaces
        boxed = []
        pos = 0
        while True:
            i = text.find(r"\boxed{", pos)
            if i < 0:
                break
            depth, j = 1, i + 7
            while j < len(text) and depth > 0:
                if text[j] == "{":
                    depth += 1
                elif text[j] == "}":
                    depth -= 1
                j += 1
            if depth == 0:
                boxed.append(text[i + 7 : j - 1])
            pos = j
        if boxed:
            cand = re.sub(r"\{,\}|\\[,;! ]|[\s,$]", "", boxed[-1])
            m2 = re.search(r"[-+]?\d+(?:\.\d+)?", cand)
            if m2:
                return m2.group(0)
        m_h = re.findall(r"####\s*([-+]?[\d,\.]+)", text)
        if m_h:
            return m_h[-1].replace(",", "").strip()
        cleaned = re.sub(r"\{,\}|\\[,;! ]", "", text)
        nums = re.findall(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?", cleaned)
        return nums[-1].replace(",", "") if nums else ""

    def run_one(i: int, row: dict[str, str]) -> dict[str, Any]:
        prompt = (
            f"{row['question']}\n\n"
            "Solve step by step and put your final numerical answer inside \\boxed{}."
        )
        res = stream_chat(
            url,
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 2048,
                "temperature": 0.0,
                "reasoning_effort": "high",
            },
            timeout=300.0,
        )
        gold = extract_gold(row["answer"])
        pred = extract_pred(res["content"] or res["reasoning"])
        try:
            ok = abs(float(gold) - float(pred)) < 1e-6
        except Exception:
            ok = gold == pred
        return {"idx": i, "ok": ok, "gold": gold, "pred": pred, "comp": res["completion_tokens"]}

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
        futs = [ex.submit(run_one, i, r) for i, r in enumerate(rows)]
        results = [f.result() for f in futs]
    wall = time.perf_counter() - t0
    passed = sum(1 for r in results if r["ok"])
    tot_tok = sum(r["comp"] for r in results)
    misses = [r for r in results if not r["ok"]]
    out = {
        "n": len(rows),
        "passed": passed,
        "pct": round(100.0 * passed / len(rows), 1),
        "agg_tps": round(tot_tok / wall, 1),
        "wall_s": round(wall, 1),
        "misses": misses[:10],
    }
    print(f"  GSM8K ({len(rows)}, C={conc}): {passed}/{len(rows)} ({out['pct']}%) in {wall:.1f}s ({out['agg_tps']} agg tok/s), misses={[m['idx'] for m in misses[:10]]}", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8012")
    ap.add_argument("--model", default="")
    ap.add_argument("--suites", default="c1,c4,c8,pf,niah,tools,gsm8k")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--pf-lengths", default="5000,32000,128000")
    ap.add_argument("--niah-lengths", default="32000,128000,256000")
    ap.add_argument("--gsm8k-n", type=int, default=100)
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    base = args.url.rstrip("/")
    with urllib.request.urlopen(f"{base}/v1/models", timeout=15) as r:
        model = args.model or json.load(r)["data"][0]["id"]
    print(f"=== Benchmarking {model} @ {base} ===", flush=True)

    suites = {s.strip() for s in args.suites.split(",") if s.strip()}
    report: dict[str, Any] = {"url": base, "model": model}

    if "c1" in suites:
        report["c1"] = bench_c1(base, model, max_tokens=args.max_tokens, repeats=args.repeats)
    if "c4" in suites:
        report["c4"] = bench_concurrent(base, model, 4, max_tokens=args.max_tokens)
    if "c8" in suites:
        report["c8"] = bench_concurrent(base, model, 8, max_tokens=args.max_tokens)
    if "pf" in suites:
        lens = [int(x) for x in args.pf_lengths.split(",") if x.strip()]
        report["cold_prefill"] = bench_cold_prefill(base, model, lens)
    if "niah" in suites:
        lens = [int(x) for x in args.niah_lengths.split(",") if x.strip()]
        report["niah"] = test_niah(base, model, lens)
    if "tools" in suites:
        report["tools_vision"] = test_tools_and_vision(base, model, check_vision=not args.no_vision)
    if "gsm8k" in suites:
        report["gsm8k"] = test_gsm8k(base, model, n=args.gsm8k_n, conc=8)

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2))
        print(f"Saved report -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
