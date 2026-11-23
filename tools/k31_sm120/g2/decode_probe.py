#!/usr/bin/env python3
"""Decode speed of a served model over a long answer, measured from outside: tokens per second in consecutive
windows of the stream, so that a speed which changes while the answer is written (resident experts adapting to
the text, a slowing host tier) shows.

    PORT=8031 SERVED=k31 OUT=<dir> decode_probe.py [--prompts code,prose] [--max-tokens 700] [--window 100]
                                                  [--label TEXT]

One streaming /v1/completions request per prompt (temperature 0, a raw-text prompt that asks for a long answer),
one at a time. The request asks for the running usage record in every chunk, so a chunk that carries several
tokens (a server that decodes speculatively emits what a step accepted) is counted as what it holds; a server
that does not send it has every chunk taken as one token. Prints per prompt the tokens per second of every window
and of the whole answer after the first chunk, and the tokens per chunk; a JSON record per prompt goes to
OUT/decode_probe.jsonl. Standard library only.
"""
import argparse
import json
import os
import sys
import time
import urllib.request

PROMPTS = {
    "code": ("# A complete, well commented Python module: an LRU cache with time-to-live, a thread-safe wrapper, "
             "a small command line interface and unit tests for all of it.\n\nimport"),
    "prose": ("Poniżej długi, szczegółowy esej po polsku o historii kolei w Europie Środkowej, od pierwszych linii "
              "w XIX wieku do dziś.\n\nKolej"),
    "math": ("Below is a long, careful derivation, step by step with every formula written out, of the normal "
             "equations of least squares, of ridge regression and of their solution by the QR decomposition.\n\nLet"),
}


def stream(port: str, body: dict, timeout: float):
    """-> (arrival times of the chunks in seconds since the request, the running completion-token count at each
    chunk or None where the chunk did not carry it, the last usage dict or None, text)."""
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time()
    times, counts, usage, text = [], [], None, []
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            d = json.loads(data)
            if d.get("usage"):
                usage = d["usage"]
            if d.get("choices"):
                times.append(time.time() - t0)
                running = (d.get("usage") or {}).get("completion_tokens")
                counts.append(int(running) if running is not None else None)
                text.append(d["choices"][0].get("text") or "")
    return times, counts, usage, "".join(text)


def token_counts(counts: list) -> list:
    """The tokens received up to each chunk: the running counts where every chunk carried one (and they never
    fall), else one token per chunk."""
    if counts and all(c is not None for c in counts) and all(b >= a for a, b in zip(counts, counts[1:])):
        return counts
    return list(range(1, len(counts) + 1))


def window_rates(times: list, toks: list, window: int) -> list:
    """Tokens per second of consecutive spans of at least `window` tokens after the first chunk (a last span of
    less than a quarter of it, or of fewer than 10 tokens, is dropped)."""
    out, a = [], 0
    for b in range(1, len(times)):
        last = b == len(times) - 1
        got = toks[b] - toks[a]
        if got >= window or (last and got >= max(10, window // 4)):
            if times[b] > times[a]:
                out.append(round(got / (times[b] - times[a]), 2))
            a = b
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="code,prose")
    ap.add_argument("--max-tokens", type=int, default=700)
    ap.add_argument("--window", type=int, default=100)
    ap.add_argument("--label", default="")
    ap.add_argument("--timeout", type=float, default=1800.0)
    args = ap.parse_args()
    port, model, out = os.environ.get("PORT", "8031"), os.environ.get("SERVED", "k31"), os.environ.get("OUT", ".")
    failed = 0
    with open(os.path.join(out, "decode_probe.jsonl"), "a") as log:
        for name in [p for p in args.prompts.split(",") if p]:
            body = dict(model=model, prompt=f"[{int(time.time())}] " + PROMPTS[name], max_tokens=args.max_tokens, temperature=0.0,
                        stream=True, stream_options={"include_usage": True, "continuous_usage_stats": True})
            try:
                times, counts, usage, text = stream(port, body, args.timeout)
                if len(times) < 2:
                    raise RuntimeError(f"{len(times)} chunks in the stream")
            except Exception as ex:  # noqa: BLE001 - one failed request must not lose the others
                failed += 1
                print(f"  FAILED {name}: {type(ex).__name__}: {str(ex)[:300]}", flush=True)
                continue
            n = len(times)
            toks = token_counts(counts)
            windows = window_rates(times, toks, args.window)
            overall = (toks[-1] - toks[0]) / (times[-1] - times[0])
            C = int(usage["completion_tokens"]) if usage else toks[-1]
            per_chunk = toks[-1] / n
            rec = dict(label=args.label, prompt=name, chunks=n, completion_tokens=C, first_token_s=round(times[0], 3),
                       tok_s=round(overall, 2), tokens_per_chunk=round(per_chunk, 3), chunks_s=round((n - 1) / (times[-1] - times[0]), 2),
                       windows=windows, text=text[:300])
            log.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log.flush()
            print(f"[{args.label or 'decode'} / {name}] {C} tokens, {overall:5.2f} tok/s after the first chunk "
                  f"({n} chunks, {per_chunk:.2f} tokens per chunk, {rec['chunks_s']:.1f} chunks/s); windows of "
                  f"{args.window}: {' '.join(f'{w:.1f}' for w in windows)}", flush=True)
            print(f"      text: {text[:140]!r}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
