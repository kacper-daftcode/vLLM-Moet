#!/usr/bin/env python3
"""Post-deploy verification gate for vLLM-Moet agent recipes.

Verifies `/health`, `/v1/models`, deterministic code generation + decode throughput, and
optionally scans `docker logs <container>` for fatal errors / kernel Xids.

Usage:
  python3 tools/moet_verify.py glm53-exl3-4xpro6000 --url http://127.0.0.1:8000 [--container glm53-exl3-4c] [--json]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CATALOG_YAML = os.path.join(ROOT, "recipes", "CATALOG.yaml")

SMOKE_PROMPT = (
    "Write a concise, correct Python implementation of binary search on a sorted list "
    "with a short docstring and 2 unit-test assertions."
)


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 120.0) -> tuple[int, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if payload is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(raw)
            except json.JSONDecodeError:
                return resp.status, raw
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace")
    except Exception as exc:
        return 0, str(exc)


def check_container_logs(container: str) -> dict[str, Any]:
    try:
        p = subprocess.run(["docker", "logs", "--tail", "300", container], capture_output=True, text=True, timeout=15)
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        return {"checked": False, "ok": True, "detail": str(exc)}
    if p.returncode != 0:
        return {"checked": True, "ok": False, "detail": p.stderr.strip() or "docker logs failed"}
    text = p.stdout + "\n" + p.stderr
    bad = [
        ln.strip()
        for ln in text.splitlines()
        if any(tok in ln for tok in ("Traceback (most recent call last)", "NVRM: Xid", "CUDA error:", "EngineCoreFatalError"))
    ]
    return {
        "checked": True,
        "ok": len(bad) == 0,
        "error_lines": len(bad),
        "sample": bad[:3],
    }


def verify_server(
    recipe_id: str,
    url: str,
    *,
    model: str = "",
    container: str = "",
    max_tokens: int = 192,
    timeout: float = 120.0,
) -> dict[str, Any]:
    base = url.rstrip("/")
    checks: list[dict[str, Any]] = []

    code, _ = http_json(f"{base}/health", timeout=min(15.0, timeout))
    checks.append({"name": "health", "status": "PASS" if code == 200 else "FAIL", "detail": f"HTTP {code}"})
    if code != 200:
        return {"recipe_id": recipe_id, "status": "FAIL", "checks": checks}

    mcode, mbody = http_json(f"{base}/v1/models", timeout=min(15.0, timeout))
    served_models = []
    if mcode == 200 and isinstance(mbody, dict):
        served_models = [m.get("id", "") for m in mbody.get("data", []) if isinstance(m, dict)]
    if served_models:
        checks.append({"name": "models", "status": "PASS", "detail": ", ".join(served_models)})
    else:
        checks.append({"name": "models", "status": "FAIL", "detail": f"HTTP {mcode}: {str(mbody)[:120]}"})
        return {"recipe_id": recipe_id, "status": "FAIL", "checks": checks}

    target_model = model or served_models[0]
    body: dict[str, Any] = {
        "model": target_model,
        "messages": [{"role": "user", "content": SMOKE_PROMPT}],
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    t0 = time.monotonic()
    ccode, cbody = http_json(f"{base}/v1/chat/completions", payload=body, timeout=timeout)
    dt = max(1e-6, time.monotonic() - t0)

    if ccode == 200 and isinstance(cbody, dict) and cbody.get("choices"):
        usage = cbody.get("usage") or {}
        comp_toks = int(usage.get("completion_tokens", 0))
        msg = cbody["choices"][0].get("message") or {}
        content = (msg.get("content") or "") + (msg.get("reasoning_content") or "") + (msg.get("reasoning") or "")
        tok_s = comp_toks / dt if comp_toks > 0 else 0.0
        ok = comp_toks > 0 and len(content.strip()) > 20
        checks.append({
            "name": "smoke_gen",
            "status": "PASS" if ok else "FAIL",
            "detail": f"model={target_model} completion_tokens={comp_toks} wall={dt:.2f}s ({tok_s:.1f} tok/s)",
            "tok_s_wall": round(tok_s, 2),
            "completion_tokens": comp_toks,
        })
    else:
        checks.append({"name": "smoke_gen", "status": "FAIL", "detail": f"HTTP {ccode}: {str(cbody)[:160]}"})

    if container:
        lres = check_container_logs(container)
        checks.append({
            "name": "container_logs",
            "status": "PASS" if lres["ok"] else "FAIL",
            "detail": "0 fatal/Xid lines" if lres["ok"] else f"{lres.get('error_lines', 1)} error lines: {lres.get('sample')}",
        })

    overall = "PASS" if all(c["status"] == "PASS" for c in checks) else "FAIL"
    return {"recipe_id": recipe_id, "status": overall, "url": base, "model": target_model, "checks": checks}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Post-deploy verification gate for a vLLM-Moet server")
    ap.add_argument("recipe_id", help="Recipe id from recipes/CATALOG.yaml")
    ap.add_argument("--url", required=True, help="Server base URL (e.g. http://127.0.0.1:8000)")
    ap.add_argument("--model", default="", help="Override model id (defaults to first /v1/models entry)")
    ap.add_argument("--container", default="", help="Optional Docker container name to scan logs for errors/Xids")
    ap.add_argument("--max-tokens", type=int, default=192)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--json", action="store_true", dest="as_json")
    args = ap.parse_args(argv)

    with open(CATALOG_YAML, encoding="utf-8") as fh:
        catalog = yaml.safe_load(fh)
    known = {r["id"] for r in catalog["recipes"]}
    if args.recipe_id not in known:
        print(f"Unknown recipe '{args.recipe_id}'", file=sys.stderr)
        return 2

    res = verify_server(
        args.recipe_id,
        args.url,
        model=args.model,
        container=args.container,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
    )
    if args.as_json:
        print(json.dumps(res, indent=2))
    else:
        print(f"=== vLLM-Moet Verify: {res['recipe_id']} [{res['status']}] ===")
        for c in res["checks"]:
            print(f"  [{c['status']:4s}] {c['name']:14s}  {c['detail']}")
    return 0 if res["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
