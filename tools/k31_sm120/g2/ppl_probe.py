#!/usr/bin/env python3
"""The log-probability a served model gives to fixed texts, token by token, to compare two configurations of the
same model (weights in another format, another arithmetic path) on the same tokens.

    PORT=8031 SERVED=k31 OUT=<dir> ppl_probe.py --text FILE_OR_DIR [--prompts 8] [--tokens 500] [--label TEXT]
    ppl_probe.py --compare A.json B.json

Run: cuts `--prompts` pieces of about `--tokens` tokens from the text (a directory: its *.md and *.py files in name
order), tokenizes each with the server's /tokenize, sends the token ids to /v1/completions with prompt_logprobs
(one generated token) and keeps the log-probability of every prompt token after the first. Writes
OUT/ppl_<label>.json and prints the perplexity. The server computes the logits of every prompt position for this:
keep the pieces short. Compare: the two files must hold the same tokens; prints both perplexities, the mean and
the largest absolute difference of the per-token log-probabilities and the share of positions whose most likely
token is the same. Standard library only.
"""
import argparse
import json
import math
import os
import sys
import urllib.request


def load_text(path: str) -> str:
    if os.path.isdir(path):
        names = sorted(os.path.join(d, f) for d, _, fs in os.walk(path) for f in fs if f.endswith((".md", ".py")))
        return "\n\n".join(open(n, errors="replace").read() for n in names)
    return open(path, errors="replace").read()


def post(port: str, route: str, body: dict, timeout: float = 1800.0) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{port}{route}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def compare(a_path: str, b_path: str) -> int:
    A, B = json.load(open(a_path)), json.load(open(b_path))
    la, lb, same_top, n_top = [], [], 0, 0
    for pa, pb in zip(A["prompts"], B["prompts"]):
        if pa["ids"] != pb["ids"]:
            print("the two files hold different tokens")
            return 2
        la += pa["logprobs"]
        lb += pb["logprobs"]
        for ta, tb in zip(pa["top"], pb["top"]):
            n_top += 1
            same_top += ta == tb
    n = len(la)
    diffs = [abs(x - y) for x, y in zip(la, lb)]
    ppl = lambda l: math.exp(-sum(l) / len(l))  # noqa: E731
    print(f"{n} tokens in {len(A['prompts'])} texts: perplexity {A['label']} {ppl(la):.4f}, {B['label']} {ppl(lb):.4f} "
          f"({100 * (ppl(lb) / ppl(la) - 1):+.3f} %); per-token log-probability: mean absolute difference {sum(diffs) / n:.5f}, "
          f"largest {max(diffs):.4f}; same most likely token at {100 * same_top / max(n_top, 1):.2f} % of the positions")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text")
    ap.add_argument("--prompts", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=500)
    ap.add_argument("--chars-per-token", type=float, default=3.6)
    ap.add_argument("--label", default="run")
    ap.add_argument("--compare", nargs=2)
    args = ap.parse_args()
    if args.compare:
        return compare(*args.compare)
    port, model, out = os.environ.get("PORT", "8031"), os.environ.get("SERVED", "k31"), os.environ.get("OUT", ".")
    text = load_text(args.text)
    chars = int(args.tokens * args.chars_per_token)
    record, total, count = dict(label=args.label, prompts=[]), 0.0, 0
    for k in range(args.prompts):
        start = (k * 7919 * 29) % max(1, len(text) - chars)
        ids = post(port, "/tokenize", dict(model=model, prompt=text[start:start + chars], add_special_tokens=True))["tokens"][:args.tokens]
        r = post(port, "/v1/completions", dict(model=model, prompt=ids, max_tokens=1, temperature=0.0, prompt_logprobs=1))
        rows = r["choices"][0]["prompt_logprobs"]
        logprobs, top = [], []
        for i in range(1, len(ids)):
            row = rows[i]
            own = row.get(str(ids[i]))
            if own is None:
                raise RuntimeError(f"text {k}, position {i}: the prompt token {ids[i]} is not in the returned log-probabilities")
            logprobs.append(float(own["logprob"]))
            top.append(int(max(row, key=lambda t: row[t]["logprob"])))
        record["prompts"].append(dict(ids=ids, logprobs=logprobs, top=top))
        total += sum(logprobs)
        count += len(logprobs)
        print(f"[{args.label}] text {k + 1}: {len(ids)} tokens, mean log-probability {sum(logprobs) / len(logprobs):.4f}", flush=True)
    path = os.path.join(out, f"ppl_{args.label}.json")
    with open(path, "w") as f:
        json.dump(record, f)
    print(f"[{args.label}] {count} tokens: perplexity {math.exp(-total / count):.4f}; {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
