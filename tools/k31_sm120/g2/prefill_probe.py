#!/usr/bin/env python3
"""Prefill speed of a served model, measured from outside: long prompts of real text, one request at a time, the
time to the first generated token.

    PORT=8031 SERVED=k31 OUT=<dir> prefill_probe.py --text FILE_OR_DIR [--sizes 2000,8000,24000] [--max-tokens 48]
                                                    [--budget-s 1500] [--chars-per-token 3.6] [--recall]

For each size a prompt of about that many tokens is cut from the text (a directory: its *.md and *.py files in name
order, concatenated) at a different offset and with a different first line, so that no prompt is a prefix-cache hit
of an earlier one. The request is a streaming /v1/completions call (temperature 0): the prompt's token count comes
from the usage record, the prefill time is the time to the first streamed token, and the decode rate is taken from
the tokens after it (a server that does not stream gives the whole request's time as the prefill time). One line
per prompt and a JSON record in OUT/prefill_probe.jsonl. Requests go one at a time.
--recall: the prompt's first line states a six-digit code and its last line asks for it; the record says whether the
generated text contains the code - a check that what was read at the start of a long prompt is still there at its end.
Standard library only. Exit 0 = every request sent got an answer.
"""
import argparse
import json
import os
import sys
import time
import urllib.request


def load_text(path: str) -> str:
    if os.path.isdir(path):
        names = sorted(os.path.join(d, f) for d, _, fs in os.walk(path) for f in fs if f.endswith((".md", ".py")))
        return "\n\n".join(open(n, errors="replace").read() for n in names)
    return open(path, errors="replace").read()


def stream(port: str, body: dict, timeout: float):
    """-> (seconds to the first token, seconds in all, completion chunks, usage dict or None, generated text)."""
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time()
    first, chunks, usage, plain, text = None, 0, None, [], []
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                plain.append(line)
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            d = json.loads(data)
            if d.get("usage"):
                usage = d["usage"]
            if d.get("choices"):
                chunks += 1
                text.append(d["choices"][0].get("text") or "")
                if first is None:
                    first = time.time() - t0
    total = time.time() - t0
    if first is None and "".join(plain).strip():   # a server that answered without streaming: one JSON body
        d = json.loads("".join(plain))
        usage, first, chunks = d.get("usage"), total, 1
        text = [(c.get("text") or "") for c in d.get("choices", [])]
    return first, total, chunks, usage, "".join(text)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--sizes", default="2000,8000,24000", help="prompt sizes in tokens (approximate)")
    ap.add_argument("--max-tokens", type=int, default=48)
    ap.add_argument("--budget-s", type=float, default=1500.0, help="no request is started after this many seconds")
    ap.add_argument("--chars-per-token", type=float, default=3.6)
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--recall", action="store_true", help="a code in the first line, asked for in the last")
    args = ap.parse_args()
    port, model, out = os.environ.get("PORT", "8031"), os.environ.get("SERVED", "k31"), os.environ.get("OUT", ".")
    text = load_text(args.text)
    sizes = [int(s) for s in args.sizes.split(",") if s]
    print(f"{len(text):,} characters of text; prompts of about {sizes} tokens, one at a time, model {model!r} on port {port}",
          flush=True)
    t_all, failed, sent, wrong = time.time(), 0, 0, 0
    with open(os.path.join(out, "prefill_probe.jsonl"), "a") as log:
        for k, size in enumerate(sizes):
            if time.time() - t_all > args.budget_s:
                print(f"budget reached: {len(sizes) - k} prompts not sent", flush=True)
                break
            chars = int(size * args.chars_per_token)
            start = (k * 7919 * 13) % max(1, len(text) - chars)
            code = f"{(int(t_all) * 7 + k * 100003) % 900000 + 100000}"
            if args.recall:
                prompt = (f"[document {k + 1}, {int(t_all)}] The access code of this document is {code}.\n" + text[start:start + chars]
                          + "\n\nThe access code of this document, stated in its first line, is ")
            else:
                prompt = f"[document {k + 1}, {int(t_all)}]\n" + text[start:start + chars] + "\n\nSummary of the text above:\n"
            body = dict(model=model, prompt=prompt, max_tokens=args.max_tokens, temperature=0.0, stream=True,
                        stream_options={"include_usage": True})
            try:
                first, total, chunks, usage, answer = stream(port, body, args.timeout)
                if first is None or usage is None:
                    raise RuntimeError(f"no token or no usage record in the stream ({chunks} chunks)")
            except Exception as ex:  # noqa: BLE001 - one failed request must not lose the others
                failed += 1
                print(f"  FAILED prompt {k + 1} (~{size} tokens): {type(ex).__name__}: {str(ex)[:300]}", flush=True)
                continue
            sent += 1
            P, C = int(usage["prompt_tokens"]), int(usage["completion_tokens"])
            decode = (C - 1) / (total - first) if C > 1 and total > first else float("nan")
            rec = dict(prompt_tokens=P, completion_tokens=C, first_token_s=round(first, 3), total_s=round(total, 3),
                       prefill_tok_s=round(P / first, 1), decode_tok_s=round(decode, 2), text=answer[:400])
            if args.recall:
                rec["recall_ok"] = code in answer
                wrong += not rec["recall_ok"]
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(f"[{sent}] prompt {P:6d} tokens: first token after {first:7.2f} s = {P / first:8.1f} prompt tokens/s; "
                  f"then {C} tokens at {decode:5.1f} tok/s"
                  + (f"; code recalled: {rec['recall_ok']}" if args.recall else ""), flush=True)
            print(f"      text: {answer[:160]!r}", flush=True)
    print(f"sent {sent}, failed {failed}" + (f", code not recalled {wrong}" if args.recall else "") + f", in {time.time() - t_all:.0f} s")
    return 1 if failed or wrong or not sent else 0


if __name__ == "__main__":
    sys.exit(main())
