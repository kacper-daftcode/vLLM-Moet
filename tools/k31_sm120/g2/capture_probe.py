#!/usr/bin/env python3
"""Calibration traffic for the runtime's capture (VLLM_MOET_K31_CPU_TIER_CAPTURE_DIR), sent from outside: long
prompts of real text, one request at a time, one generated token each, until a token budget is reached; then the
flush file is created and one short request makes the runtime write every layer. The probe creates the begin file
first: the runtime records nothing before it exists.

    PORT=8031 SERVED=k31 capture_probe.py --text DIR --capture DIR [--tokens 524288] [--prompt-tokens 15000]

--text is a directory of *.utf8 files; the mix follows the default calibration set of the EXL3 converter the pack
builders come from (weights by file name: wiki 50, c4 20, code 20, multilingual 10, technical 10, tiny 5; any other
file 10). Every prompt is one contiguous span of one file. The size of the next span of a file follows the
characters per token the server reported for the previous one, so prompts stay near --prompt-tokens (below the
server's batch of prefill tokens and its context). No tokenizer is needed here: the counts are the server's.

--capture is the capture directory as THIS process sees it (the same directory the server writes). The probe ends
when <capture>/flushed exists and the file count has stopped growing, and prints what was written.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
import urllib.request

WEIGHTS = {"wiki": 50, "c4": 20, "code": 20, "multilingual": 10, "technical": 10, "tiny": 5}


def complete(port: str, model: str, prompt: str, timeout: float) -> tuple[dict, float]:
    body = dict(model=model, prompt=prompt, max_tokens=1, temperature=0.0)
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time()
    d = json.load(urllib.request.urlopen(req, timeout=timeout))
    return d.get("usage") or {}, time.time() - t0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--capture", required=True)
    ap.add_argument("--tokens", type=int, default=524288)
    ap.add_argument("--prompt-tokens", type=int, default=15000)
    ap.add_argument("--first-chars", type=int, default=30000, help="span of the first prompt of a file (characters)")
    ap.add_argument("--budget-s", type=float, default=1500.0, help="no request is started after this many seconds")
    ap.add_argument("--timeout", type=float, default=900.0)
    args = ap.parse_args()
    port, model = os.environ.get("PORT", "8031"), os.environ.get("SERVED", "k31")
    files = sorted(glob.glob(os.path.join(args.text, "*.utf8")))
    assert files, f"no *.utf8 file in {args.text}"
    src = []
    for f in files:
        name = os.path.splitext(os.path.basename(f))[0]
        with open(f, encoding="utf8", errors="replace") as fh:
            src.append(dict(name=name, text=fh.read(), pos=0, cpt=None, weight=WEIGHTS.get(name, 10), tokens=0, prompts=0))
    wsum = sum(s["weight"] for s in src)
    print(f"{len(src)} files, {sum(len(s['text']) for s in src):,} characters; budget {args.tokens:,} tokens in prompts of "
          f"about {args.prompt_tokens:,}; model {model!r} on port {port}", flush=True)
    # the runtime records nothing before this file exists (the server's start-up runs stay out of the capture)
    open(os.path.join(args.capture, "begin"), "w").close()
    t_all, total, n = time.time(), 0, 0
    while total < args.tokens and time.time() - t_all < args.budget_s:
        # the file that is furthest below its share and still has text left
        live = [s for s in src if s["pos"] < len(s["text"]) - 2000]
        if not live:
            print("the text is used up before the token budget", flush=True)
            break
        s = min(live, key=lambda q: q["tokens"] / q["weight"])
        chars = args.first_chars if s["cpt"] is None else int(args.prompt_tokens * s["cpt"])
        span = s["text"][s["pos"]:s["pos"] + chars]
        try:
            usage, dt = complete(port, model, span, args.timeout)
        except Exception as e:  # noqa: BLE001
            print(f"request {n} ({s['name']}, {len(span):,} characters) failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
            return 1
        p = int(usage.get("prompt_tokens", 0))
        if p <= 0:
            print(f"request {n}: the server reported no prompt tokens: {usage}", flush=True)
            return 1
        if os.path.exists(os.path.join(args.capture, "error")):
            print(f"the runtime reports a capture error: {open(os.path.join(args.capture, 'error')).read().strip()}", flush=True)
            return 1
        s["pos"] += len(span)
        s["cpt"] = len(span) / p
        s["tokens"] += p
        s["prompts"] += 1
        total += p
        n += 1
        print(f"  {n:3d} {s['name']:13s} {len(span):7,d} characters = {p:6,d} tokens in {dt:6.1f} s ({p / dt:7.1f} tok/s); "
              f"total {total:,}", flush=True)
    for s in src:
        print(f"  {s['name']:13s} weight {s['weight']:2d} ({100 * s['weight'] / wsum:4.1f} %): {s['prompts']:3d} prompts, "
              f"{s['tokens']:8,d} tokens ({100 * s['tokens'] / max(total, 1):4.1f} %), {s['cpt'] or 0:.2f} characters per token")
    print(f"{n} prompts, {total:,} prompt tokens in {time.time() - t_all:.0f} s", flush=True)
    # ---- flush: the next call above 8 tokens of the first hybrid layer writes every layer ----
    open(os.path.join(args.capture, "flush"), "w").close()
    usage, dt = complete(port, model, "The capture is written now. " * 12, args.timeout)
    print(f"flush request: {usage.get('prompt_tokens')} tokens, {dt:.1f} s", flush=True)
    last, same = -1, 0
    for _ in range(120):
        files = glob.glob(os.path.join(args.capture, "*_layer*.pt"))
        done = os.path.exists(os.path.join(args.capture, "flushed"))
        if done and len(files) == last:
            same += 1
            if same >= 2:
                break
        else:
            same = 0
        last = len(files)
        time.sleep(1.0)
    h = sorted(glob.glob(os.path.join(args.capture, "H_layer*.pt")))
    x = sorted(glob.glob(os.path.join(args.capture, "x_layer*.pt")))
    size = sum(os.path.getsize(f) for f in h + x)
    ok = os.path.exists(os.path.join(args.capture, "flushed")) and len(h) == len(x) and len(h) > 0
    print(f"capture: {len(h)} H files, {len(x)} x files, {size / 2**30:.2f} GiB in {args.capture}; flushed: "
          f"{os.path.exists(os.path.join(args.capture, 'flushed'))} -> {'OK' if ok else 'INCOMPLETE'}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
