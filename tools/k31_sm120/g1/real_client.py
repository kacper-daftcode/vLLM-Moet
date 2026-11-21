#!/usr/bin/env python3
"""Requests of the first session with the real checkpoint (first_boot.sh AFTER_BOOT): a few of collect_routes.py's
chat sequences against the served model, the raw responses kept.

    PORT=8031 SERVED=k31 OUT=<dir> real_client.py --sequences sequences.jsonl [--pick chat:6,humaneval:3,math500:2]
                                                  [--budget-s 900] [--max-tokens 384] [--routes 1]

Each picked sequence is one non-streaming chat completion (collect_routes.py's request: temperature 1.0, top_p 0.95,
a seed per sequence, its reasoning effort; max_tokens capped by --max-tokens). The whole response goes to
OUT/routes/seq_<i>.json - with --routes 1 it must carry choices[0].routed_experts (the server runs with
--enable-return-routed-experts), which ../routing/collect_routes.py's `import` turns into its seq_<i>.npy rows - and
a line to OUT/routes/manifest.jsonl. Requests go one at a time (the hybrid serves one sequence); the picks are
interleaved over the kinds so that a short budget still sees every kind. A failed request is reported and the next
one is sent. Standard library only. Exit: 0 = every request sent got an answer (with routes, if asked for).
"""
import argparse
import json
import os
import sys
import time
import urllib.request


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sequences", required=True)
    ap.add_argument("--pick", default="chat:6,humaneval:3,math500:2", help="kind:count, in the file's order within a kind")
    ap.add_argument("--budget-s", type=float, default=900.0, help="no request is started after this many seconds")
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--routes", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=900.0)
    args = ap.parse_args()
    port, model, out = os.environ.get("PORT", "8031"), os.environ.get("SERVED", "k31"), os.environ["OUT"]
    seqs = [json.loads(line) for line in open(args.sequences)]
    want = [(k, int(n)) for k, n in (p.split(":") for p in args.pick.split(",") if p)]
    by_kind = {k: [i for i, s in enumerate(seqs) if s["kind"] == k][:n] for k, n in want}
    order = []
    for j in range(max((len(v) for v in by_kind.values()), default=0)):   # one of each kind in turn
        order += [v[j] for v in by_kind.values() if j < len(v)]
    rdir = os.path.join(out, "routes")
    os.makedirs(rdir, exist_ok=True)
    print(f"{len(order)} sequences picked of {len(seqs)} ({ {k: len(v) for k, v in by_kind.items()} }), one at a time, budget {args.budget_s:.0f} s, "
          f"model {model!r} on port {port}", flush=True)
    t_all, sent, failed, tot = time.time(), 0, 0, {}
    with open(os.path.join(rdir, "manifest.jsonl"), "a") as mf:
        for i in order:
            if time.time() - t_all > args.budget_s:
                print(f"budget reached: {len(order) - sent - failed} sequences not sent", flush=True)
                break
            s = seqs[i]
            body = dict(model=model, messages=s["messages"], max_tokens=min(int(s["max_tokens"]), args.max_tokens), stream=False,
                        temperature=1.0, top_p=0.95, seed=1000 + i, reasoning_effort=s.get("reasoning_effort", "low"))
            t0 = time.time()
            try:
                req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                             {"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=args.timeout) as r:
                    raw = r.read()
                d = json.loads(raw)
                ch = d["choices"][0]
                if args.routes and not ch.get("routed_experts"):
                    raise RuntimeError("the response carries no routed_experts (is the server started with --enable-return-routed-experts?)")
            except Exception as ex:   # one failed request must not lose the others
                failed += 1
                print(f"  FAILED {s['id']}: {type(ex).__name__}: {str(ex)[:300]}", flush=True)
                continue
            secs = time.time() - t0
            with open(os.path.join(rdir, f"seq_{i}.json"), "wb") as f:
                f.write(raw)
            P, C = int(d["usage"]["prompt_tokens"]), int(d["usage"]["completion_tokens"])
            msg = ch.get("message") or {}
            text = (msg.get("content") or "") or (msg.get("reasoning_content") or msg.get("reasoning") or "")
            m = dict(i=i, id=s["id"], kind=s["kind"], prompt_tokens=P, completion_tokens=C, finish_reason=ch.get("finish_reason"),
                     secs=round(secs, 2))
            mf.write(json.dumps(m) + "\n")
            mf.flush()
            sent += 1
            k = tot.setdefault(s["kind"], [0, 0, 0.0])
            k[0] += 1
            k[1] += C
            k[2] += secs
            print(f"[{sent}] {s['id']:12s} prompt {P:6d} + output {C:5d} tokens in {secs:6.1f} s ({C / secs:5.1f} tok/s with the prompt's time), "
                  f"{ch.get('finish_reason')}; text: {' '.join(text.split())[:110]!r}", flush=True)
    for kind, (n, c, t) in tot.items():
        print(f"{kind}: {n} sequences, {c} output tokens in {t:.0f} s = {c / t:.1f} tok/s (the prompts' time included)")
    print(f"sent {sent}, failed {failed}, in {time.time() - t_all:.0f} s; responses under {rdir}")
    return 1 if failed or not sent else 0


if __name__ == "__main__":
    sys.exit(main())
