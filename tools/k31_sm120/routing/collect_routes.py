"""Native routing traces of Kimi-K3.1-Pro through vLLM's routed-experts return, in the routes.npz format of
tools/dsv41_5090/routing (what placement and promotion policies are simulated on: promo_sim.py in this directory).

The server is a stock vLLM that serves Kimi-K3.1-Pro with `--enable-return-routed-experts`: every non-streaming
completion then carries `choices[0].routed_experts`, a base64 .npy of shape (prompt + output tokens - 1, 93, 16)
with the expert ids every layer's router chose at every position (one row per model layer; the dense layer 0 gives
zeros and is dropped here: the rows kept are [positions, 92, 16]). vLLM refuses that flag together with decode
context parallelism above 1, pipeline parallelism, adaptive speculative verification and some KV connectors, and
needs prefix caching on, so the trace server is a restart of the served configuration without those.

    python collect_routes.py build --out sequences.jsonl [--humaneval 164] [--math 60] [--longctx 6]
    python collect_routes.py send  --sequences sequences.jsonl --out-dir routes/ --base http://HOST:PORT
                                   [--model moonshotai/Kimi-K3.1-Pro] [--api-key-file FILE] [--workers 4]
    python collect_routes.py pack  --sequences sequences.jsonl --out-dir routes/ --out routes.npz

`build` (needs the network once) writes the requests: HumanEval problems, MATH-500 level-5 problems, general questions
(English and Polish) and long-context reviews of a ~15K-token module - real chat requests that the model answers
itself (reasoning included), so the decode positions are the model's own. `send` posts them (resumable: a sequence
whose rows are on disk is skipped) and keeps rows + a manifest line per sequence; `pack` writes routes.npz:
ids_<i> int16 [rows, 92, 16], decode_<i> bool [rows] (True from the first generated position on), kinds, seq_ids,
tokens, seq_index. Standard library + numpy.
"""
from __future__ import annotations

import argparse
import base64
import gzip
import io
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

N_LAYERS, TOPK, N_EXPERTS = 92, 16, 896
HE_URL = "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"
MATH_URL = "https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl"
CHAT = [
    "Explain how a B-tree differs from an LSM tree and when each is the better choice for a database index.",
    "Write a short story (about 300 words) about a lighthouse keeper who discovers the light attracts something other than ships.",
    "Summarize the main causes of the 2008 financial crisis for a first-year economics student.",
    "What is the difference between TCP congestion control algorithms Reno, CUBIC and BBR?",
    "Give me a week-long meal plan for a vegetarian marathon runner, with rough calories per day.",
    "Explain the proof that the square root of 2 is irrational, then generalize it to any non-square integer.",
    "Compare Rust's ownership model with C++ RAII and smart pointers. Where does each make concurrency bugs harder?",
    "Describe how mRNA vaccines work and why they need lipid nanoparticles.",
    "I have a Postgres table with 2 billion rows and a slow COUNT(DISTINCT user_id) per day. What are my options?",
    "Translate into German and then into Japanese: 'The meeting has been moved to Thursday because the auditors need more time.'",
    "Wyjaśnij, czym różni się wyrok zaoczny od nakazu zapłaty w polskim postępowaniu cywilnym.",
    "Napisz krótki esej (ok. 250 słów) o tym, dlaczego Wisła nigdy nie została w pełni uregulowana.",
    "Jak działa mechanizm odwróconego obciążenia VAT i kiedy się go stosuje? Podaj przykład liczbowy.",
    "Opisz krok po kroku, jak zdiagnozować wyciek pamięci w usłudze napisanej w Go działającej w Kubernetesie.",
    "Zaproponuj plan nauki analizy matematycznej na 8 tygodni dla osoby, która zna tylko materiał z liceum.",
    "Explain what a Kalman filter does to someone who knows linear algebra but no control theory. Include the update equations.",
    "Design a rate limiter for an API gateway that must work across 40 nodes. Discuss token bucket versus sliding window and the consistency trade-offs.",
    "What were the key engineering decisions behind the Apollo guidance computer, and what would we do differently today?",
    "Write a SQL query (and explain it) that finds, for every customer, the longest streak of consecutive days with at least one order.",
    "Explain the CAP theorem and then explain why 'CA systems' is a misleading label.",
    "Give a careful derivation of the backpropagation equations for a two-layer MLP with a softmax output and cross-entropy loss.",
    "How does a heat pump achieve an efficiency above 100 %? Explain with the Carnot limit and a realistic COP.",
    "Draft a polite but firm email declining a vendor's renewal quote that is 40 % above last year's, and ask for a justification.",
    "Describe the lifecycle of a star of eight solar masses from the main sequence to its end state.",
]


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "collect-routes"}), timeout=120) as r:
        return r.read()


def build(args) -> int:
    he = [json.loads(line) for line in gzip.decompress(fetch(HE_URL)).decode().splitlines() if line.strip()]
    math = [json.loads(line) for line in fetch(MATH_URL).decode().splitlines() if line.strip()]
    math5 = [m for m in math if int(m.get("level", 0)) == 5]
    seqs = []
    for i, it in enumerate(he[:args.humaneval]):
        seqs.append(dict(id=f"he/{i}", kind="humaneval", max_tokens=768, reasoning_effort="low", messages=[
            dict(role="user", content="Complete the following Python function. Answer with the complete function in one "
                 f"code block.\n\n```python\n{it['prompt']}```")]))
    for i, it in enumerate(math5[:args.math]):
        seqs.append(dict(id=f"math/{i}", kind="math500", max_tokens=1536, reasoning_effort="high", messages=[
            dict(role="user", content=f"{it['problem']}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}.")]))
    for i, q in enumerate(CHAT):
        seqs.append(dict(id=f"chat/{i}", kind="chat", max_tokens=768, reasoning_effort="low", messages=[dict(role="user", content=q)]))
    # long context: the HumanEval reference solutions as one module (about 15K tokens), a different review task per item
    module = "\n\n".join(it["prompt"] + it["canonical_solution"] for it in he)
    tasks = ["Which three functions in this module have the worst asymptotic complexity, and how would you rewrite them?",
             "Find the functions that would misbehave on empty inputs and propose minimal fixes.",
             "Group the functions of this module into at most eight thematic submodules and justify the grouping.",
             "Write property-based tests (hypothesis) for the five functions you consider most error-prone.",
             "Which functions duplicate functionality of the Python standard library? Name the replacement for each.",
             "Review the docstrings: list ten whose examples do not fully specify the behaviour and say what is missing."]
    for i, task in enumerate(tasks[:args.longctx]):
        seqs.append(dict(id=f"long/{i}", kind="longctx", max_tokens=1024, reasoning_effort="low", messages=[
            dict(role="user", content=f"Here is a Python module.\n\n```python\n{module}\n```\n\n{task}")]))
    with open(args.out, "w") as f:
        for s in seqs:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    kinds = {}
    for s in seqs:
        kinds[s["kind"]] = kinds.get(s["kind"], 0) + 1
    print(f"{len(seqs)} sequences -> {args.out}: {kinds}; long context module {len(module):,} characters")
    return 0


def _post(base: str, body: dict, key: str | None, timeout: float) -> dict:
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(f"{base}/v1/chat/completions", data=json.dumps(body).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def send(args) -> int:
    seqs = [json.loads(line) for line in open(args.sequences)]
    os.makedirs(args.out_dir, exist_ok=True)
    key = open(args.api_key_file).read().strip() if args.api_key_file else None
    manifest_path = os.path.join(args.out_dir, "manifest.jsonl")
    todo = [i for i in range(len(seqs)) if not os.path.exists(os.path.join(args.out_dir, f"seq_{i}.npy"))]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(seqs)} sequences, {len(seqs) - len(todo)} on disk, {len(todo)} to send to {args.base} ({args.workers} at a time)", flush=True)

    def one(i: int):
        s = seqs[i]
        body = dict(model=args.model, messages=s["messages"], max_tokens=int(s["max_tokens"]), stream=False,
                    temperature=1.0, top_p=0.95, seed=1000 + i, reasoning_effort=s.get("reasoning_effort", "low"))
        t0 = time.time()
        d = _post(args.base, body, key, args.timeout)
        ch = d["choices"][0]
        blob = ch.get("routed_experts")
        if not blob:
            raise RuntimeError(f"{s['id']}: the response carries no routed_experts - is the server started with "
                               f"--enable-return-routed-experts?")
        ids = np.load(io.BytesIO(base64.b64decode(blob)))
        # the server returns one row per model layer (93): layer 0 is dense and its row is zeros
        if ids.ndim == 3 and ids.shape[1] == N_LAYERS + 1 and not ids[:, 0, :].any():
            ids = ids[:, 1:, :]
        P, C = int(d["usage"]["prompt_tokens"]), int(d["usage"]["completion_tokens"])
        # one row per position but the last sampled token (vLLM's documented shape); a server that also returns that
        # row is accepted - the decode mask only needs the prompt length
        if ids.ndim != 3 or ids.shape[1:] != (N_LAYERS, TOPK) or ids.shape[0] not in (P + C - 1, P + C):
            raise RuntimeError(f"{s['id']}: routed_experts shape {ids.shape}, expected ({P + C - 1}, {N_LAYERS}, {TOPK})")
        if int(ids.max()) >= N_EXPERTS:
            raise RuntimeError(f"{s['id']}: expert id {int(ids.max())} >= {N_EXPERTS}")
        np.save(os.path.join(args.out_dir, f"seq_{i}.npy"), ids.astype(np.int16))
        return dict(i=i, id=s["id"], kind=s["kind"], prompt_tokens=P, completion_tokens=C, rows=int(ids.shape[0]),
                    finish_reason=ch.get("finish_reason"), secs=round(time.time() - t0, 2))

    done = failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex, open(manifest_path, "a") as mf:
        futures = {i: ex.submit(one, i) for i in todo}
        for i in todo:
            try:
                m = futures[i].result()
            except Exception as e:   # one failed request must not lose the others
                failed += 1
                print(f"  FAILED {seqs[i]['id']}: {e}", flush=True)
                continue
            mf.write(json.dumps(m) + "\n")
            mf.flush()
            done += 1
            print(f"[{done}/{len(todo)}] {m['id']:12s} prompt {m['prompt_tokens']:6d} + output {m['completion_tokens']:5d} tokens, "
                  f"{m['secs']:6.1f} s, {m['finish_reason']}", flush=True)
    print(f"sent {done}, failed {failed}; rows under {args.out_dir}")
    return 1 if failed else 0


def pack(args) -> int:
    seqs = [json.loads(line) for line in open(args.sequences)]
    manifest = {}
    for line in open(os.path.join(args.out_dir, "manifest.jsonl")):
        m = json.loads(line)
        manifest[m["i"]] = m   # a re-sent sequence: the last line wins
    out, kinds, seq_ids, tokens, index = {}, [], [], [], []
    n_dec = 0
    for i in sorted(manifest):
        path = os.path.join(args.out_dir, f"seq_{i}.npy")
        if not os.path.exists(path):
            continue
        ids = np.load(path)
        P = manifest[i]["prompt_tokens"]
        mask = np.arange(ids.shape[0]) >= P
        out[f"ids_{i}"] = ids.astype(np.int16)
        out[f"decode_{i}"] = mask
        kinds.append(seqs[i]["kind"])
        seq_ids.append(seqs[i]["id"])
        tokens.append(ids.shape[0])
        index.append(i)
        n_dec += int(mask.sum())
    out["kinds"], out["seq_ids"] = np.array(kinds), np.array(seq_ids)
    out["tokens"], out["seq_index"] = np.array(tokens), np.array(index)
    np.savez_compressed(args.out, **out)
    print(f"{len(index)} sequences, {int(sum(tokens)):,} positions ({n_dec:,} decode) -> {args.out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", required=True)
    b.add_argument("--humaneval", type=int, default=164)
    b.add_argument("--math", type=int, default=60)
    b.add_argument("--longctx", type=int, default=6)
    b.set_defaults(fn=build)
    s = sub.add_parser("send")
    s.add_argument("--sequences", required=True)
    s.add_argument("--out-dir", required=True)
    s.add_argument("--base", required=True)
    s.add_argument("--model", default="moonshotai/Kimi-K3.1-Pro")
    s.add_argument("--api-key-file", default="")
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--timeout", type=float, default=1800.0)
    s.set_defaults(fn=send)
    p = sub.add_parser("pack")
    p.add_argument("--sequences", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=pack)
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
