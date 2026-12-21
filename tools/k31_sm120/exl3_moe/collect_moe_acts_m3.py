#!/usr/bin/env python3
"""Drive ~3-minute Rank-0 Per-Layer MoE Latent Activation (`X_l`) + Full-Rank `H_in` Collection
against the ephemeral calibration server (default port 8032; NEVER touches live port 8031!).

Collects across all 92 MoE layers (`L = 1..92`):
  - `L{L}.moe_latent.pt`      : `[4096, 3584] bf16` (`28.0 MiB/L` = **2.52 GiB / 2.70 GB** total)
                                -> `10.67x` oversampled full-rank on-the-fly `H_down [384, 384]`
                                for every expert's `down_proj` (zero 500+ GiB Hessian disk bloat!).
  - `L{L}.H_in.pt`            : `[3584, 3584] fp32` (`49.0 MiB/L` = **4.40 GiB / 4.73 GB** total)
                                accumulated over ALL `~30K-45K` calibration tokens (`>8x` oversampled
                                full-rank Hessian for `gate_proj` & `up_proj`!).
  - `L1.moe_latent_test.pt`   : `[512, 3584] bf16` (`3.5 MiB`) strictly disjoint held-out test set
                                for leak-free `--verify-1layer` SQNR gate!

Prompt Corpus (~35K-45K tokens, domain-balanced):
  1. All 56 prompts from `/data/cache/k31-routes/sequences.jsonl` (HumanEval, Math500, Chat, LongCtx)
  2. Diverse repo code/documentation chunks (CUDA, C++, Python, Markdown)

Usage:
  # CPU-only dry-run (safe anytime — zero HTTP traffic, zero CUDA):
  python3 collect_moe_acts_m3.py --dry-run

  # Maintenance-window collection against ephemeral server on :8032:
  python3 collect_moe_acts_m3.py --port 8032 --out-dir /data/cache/k31-moe-acts-m3

  # Post-dump strict validation (CPU-only):
  python3 collect_moe_acts_m3.py --validate-only --out-dir /data/cache/k31-moe-acts-m3
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
MODEL = "moonshotai/Kimi-K3.1-Pro"
SEQ_PATH = Path("/data/cache/k31-routes/sequences.jsonl")
NUM_MOE_LAYERS = 92
MOE_LATENT_DIM = 3584
LIVE_PROD_PORT = 8031

EXTRA_CORPUS_FILES = [
    "/opt/trellis-kv/README.md",
    "/opt/trellis-kv/trellis_kv/reference.py",
    "/opt/trellis-kv/trellis_kv/baselines.py",
    str(REPO_ROOT / "README.md"),
    str(REPO_ROOT / "CHANGELOG.md"),
    str(REPO_ROOT / "docs/k31-hybrid-sm120.md"),
    str(REPO_ROOT / "tools/k31_sm120/cpu_tier/cpu_tier.cpp"),
    str(REPO_ROOT / "tools/k31_sm120/cpu_tier/vllm_moet_k31_cpu_tier.py"),
    str(REPO_ROOT / "tools/k31_sm120/fast_sm120/k31_trellis_kv_sm120.cu"),
    str(REPO_ROOT / "tools/k31_sm120/fast_sm120/patch_vllm_k31_fast_sm120.py"),
    "/opt/cubit/README.md",
    "/opt/cubit/CHANGELOG.md",
    "/opt/exllamav3/README.md",
    "/opt/exllamav3/exllamav3/modules/quant/exl3_lib/quantize.py",
] + [p for p in os.environ.get("VLLM_MOET_CAL_EXTRA_FILES", "").split(":") if p]


def build_prompts(
    seq_path: Path = SEQ_PATH,
    decode_prompts: int = 18,
    decode_max_tokens: int = 24,
    max_prompt_chars: int = 18000,
    extra_chunk_chars: int = 6800,
    extra_max_chunks_per_file: int = 1,
) -> list[tuple[str, str, list[dict[str, str]], int]]:
    """Build domain-diverse calibration prompts: (id, kind, messages, max_tokens)."""
    prompts: list[tuple[str, str, list[dict[str, str]], int]] = []
    assert seq_path.is_file(), f"Missing calibration sequences file: {seq_path}"
    rows = [json.loads(line) for line in seq_path.open(encoding="utf-8") if line.strip()]

    # Spread short decode bursts evenly across humaneval, math500, chat so decode activations enter X_l & H_in
    by_kind: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        by_kind.setdefault(r.get("kind", "other"), []).append(i)

    decode_indices: set[int] = set()
    kinds = ["humaneval", "math500", "chat", "longctx"]
    pos = {k: 0 for k in kinds}
    while len(decode_indices) < decode_prompts:
        added = False
        for k in kinds:
            lst = by_kind.get(k, [])
            if pos[k] < len(lst) and len(decode_indices) < decode_prompts:
                decode_indices.add(lst[pos[k]])
                pos[k] += 1
                added = True
        if not added:
            break

    for i, r in enumerate(rows):
        kind = str(r.get("kind", "other"))
        msgs = [{"role": str(m["role"]), "content": str(m.get("content", ""))[:max_prompt_chars]} for m in r["messages"]]
        gen_toks = decode_max_tokens if i in decode_indices else 1
        prompts.append((str(r.get("id", f"seq_{i}")), kind, msgs, gen_toks))

    # Add diverse repo code/prose chunks to comfortably exceed 30K-45K tokens (>8x oversampling for K=3584)
    for fp in EXTRA_CORPUS_FILES:
        p = Path(fp)
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        max_end = min(len(txt), extra_chunk_chars * extra_max_chunks_per_file)
        for ci, off in enumerate(range(0, max_end, extra_chunk_chars)):
            chunk = txt[off : off + extra_chunk_chars]
            if len(chunk) < 2000:
                continue
            kind = "repo_code" if p.suffix in (".py", ".cu", ".cpp", ".cuh", ".h") else "repo_prose"
            prompts.append((
                f"corpus_{p.name}_{ci}",
                kind,
                [{"role": "user", "content": f"Briefly summarize the key technical concepts in this excerpt:\n\n{chunk}"}],
                1,
            ))

    return prompts


def wait_health(port: int, timeout_s: int = 900) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
                if r.status == 200:
                    print(f"[cal-m3] server healthy on :{port} after {time.time() - t0:.1f}s", flush=True)
                    return
        except Exception:
            pass
        time.sleep(3)
    raise RuntimeError(f"Calibration server health timeout on :{port}")


def send_chat(port: int, messages: list[dict[str, str]], max_tokens: int, seed: int) -> tuple[int, int]:
    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.6,
        "top_p": 0.95,
        "seed": seed,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    u = data.get("usage", {})
    return int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0))


def validate_dump(
    out_dir: Path,
    expected_layers: int = NUM_MOE_LAYERS,
    expected_dim: int = MOE_LATENT_DIM,
    min_tokens_h: int = 16000,
    min_cal_rows: int = 2048,
    check_tensors_layers: tuple[int, ...] = (1, 46, 92),
) -> dict[str, Any]:
    """Strict CPU-only validation of dumped per-layer MoE latent activations + H_in Hessians."""
    try:
        import torch  # type: ignore
    except ImportError:
        torch = None  # type: ignore

    manifest_p = out_dir / "manifest.json"
    assert manifest_p.is_file(), f"Missing manifest.json in {out_dir}"
    assert (out_dir / "DONE_0").is_file(), f"Missing DONE_0 marker in {out_dir}"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    layers = manifest.get("layers", {})
    missing_layers = [L for L in range(1, expected_layers + 1) if str(L) not in layers]
    if missing_layers:
        raise RuntimeError(f"Missing {len(missing_layers)} MoE layers in manifest: {missing_layers[:10]}")

    missing_files = []
    low_h = []
    low_cal = []
    h_counts = []
    cal_counts = []
    for L in range(1, expected_layers + 1):
        xp = out_dir / f"L{L}.moe_latent.pt"
        hp = out_dir / f"L{L}.H_in.pt"
        if not xp.is_file() or xp.stat().st_size == 0:
            missing_files.append(xp.name)
        if not hp.is_file() or hp.stat().st_size == 0:
            missing_files.append(hp.name)
        ent = layers[str(L)]
        hc = int(ent["n_total_H"])
        cc = int(ent["n_cal_rows"])
        h_counts.append(hc)
        cal_counts.append(cc)
        if hc < min_tokens_h:
            low_h.append((L, hc))
        if cc < min_cal_rows:
            low_cal.append((L, cc))

    if missing_files:
        raise RuntimeError(f"Missing {len(missing_files)} files: {missing_files[:10]}")

    # Deep tensor inspection on sampled layers when torch is available (container runtime)
    sampled_checks: dict[str, Any] = {}
    if torch is not None:
        for L in check_tensors_layers:
            if L > expected_layers:
                continue
            x_t = torch.load(str(out_dir / f"L{L}.moe_latent.pt"), map_location="cpu", weights_only=True)
            h_d = torch.load(str(out_dir / f"L{L}.H_in.pt"), map_location="cpu", weights_only=True)
            assert isinstance(x_t, torch.Tensor) and x_t.ndim == 2 and x_t.shape[1] == expected_dim
            assert x_t.dtype == torch.bfloat16, f"L{L} X_l expected bf16, got {x_t.dtype}"
            assert torch.isfinite(x_t).all(), f"L{L} X_l contains NaN/Inf!"
            H = h_d["H_mean"]
            assert H.shape == (expected_dim, expected_dim) and H.dtype == torch.float32
            assert torch.isfinite(H).all(), f"L{L} H_in contains NaN/Inf!"
            sym_err = float((H - H.T).abs().max().item())
            diag_min = float(torch.diagonal(H).min().item())
            assert sym_err < 1e-5, f"L{L} H_in not symmetric: max |H - H^T| = {sym_err}"
            assert diag_min >= 0.0, f"L{L} H_in has negative diagonal: {diag_min}"
            sampled_checks[str(L)] = {
                "x_shape": list(x_t.shape),
                "H_count": int(h_d["count"]),
                "H_sym_err": sym_err,
                "H_diag_min": diag_min,
                "H_diag_mean": float(torch.diagonal(H).mean().item()),
            }

        test_l1 = out_dir / "L1.moe_latent_test.pt"
        if test_l1.is_file():
            xt = torch.load(str(test_l1), map_location="cpu", weights_only=True)
            assert xt.ndim == 2 and xt.shape[1] == expected_dim and xt.dtype == torch.bfloat16
            assert torch.isfinite(xt).all()
            sampled_checks["L1_test"] = {"shape": list(xt.shape)}
    else:
        sampled_checks["note"] = "host python3 without torch: verified manifest + DONE_0 + 184 file sizes"

    summary = {
        "layers_validated": expected_layers,
        "h_count_min": min(h_counts),
        "h_count_max": max(h_counts),
        "cal_rows_min": min(cal_counts),
        "cal_rows_max": max(cal_counts),
        "low_h_layers": len(low_h),
        "low_cal_layers": len(low_cal),
        "total_x_gib": round(manifest["total_x_bytes"] / 1024**3, 3),
        "total_H_gib": round(manifest["total_H_bytes"] / 1024**3, 3),
        "sampled_checks": sampled_checks,
    }
    print(
        f"[cal-m3] VALIDATED {expected_layers}/{expected_layers} MoE layers! "
        f"H_in count=[{min(h_counts):,}..{max(h_counts):,}] ({min(h_counts)/expected_dim:.1f}x oversampled) | "
        f"X_l rows=[{min(cal_counts)}..{max(cal_counts)}] ({min(cal_counts)/384:.1f}x down_proj oversampled) | "
        f"disk: X_l={summary['total_x_gib']:.2f} GiB + H_in={summary['total_H_gib']:.2f} GiB",
        flush=True,
    )
    if low_h:
        print(f"[cal-m3] WARNING: {len(low_h)} layers below min_tokens_h={min_tokens_h}: {low_h[:5]}", flush=True)
    if low_cal:
        print(f"[cal-m3] WARNING: {len(low_cal)} layers below min_cal_rows={min_cal_rows}: {low_cal[:5]}", flush=True)
    if min(h_counts) <= 0 or min(cal_counts) <= 0:
        raise RuntimeError("One or more layers captured zero tokens!")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8032, help="Ephemeral calibration server port (NEVER 8031)")
    ap.add_argument("--allow-prod-port", action="store_true", help="Explicit override if targeting port 8031")
    ap.add_argument("--out-dir", type=Path, default=Path("/data/cache/k31-moe-acts-m3"))
    ap.add_argument("--seq-path", type=Path, default=SEQ_PATH)
    ap.add_argument("--n-cal", type=int, default=4096)
    ap.add_argument("--decode-prompts", type=int, default=18)
    ap.add_argument("--decode-max-tokens", type=int, default=24)
    ap.add_argument("--min-tokens-h", type=int, default=20000)
    ap.add_argument("--min-cal-rows", type=int, default=4096)
    ap.add_argument("--validate-only", action="store_true", help="CPU-only validation of an existing dump")
    ap.add_argument("--dry-run", action="store_true", help="CPU-only corpus & storage audit (zero HTTP/CUDA)")
    args = ap.parse_args()

    if args.validate_only:
        validate_dump(args.out_dir, min_tokens_h=args.min_tokens_h, min_cal_rows=args.min_cal_rows)
        return 0

    prompts = build_prompts(
        seq_path=args.seq_path,
        decode_prompts=args.decode_prompts,
        decode_max_tokens=args.decode_max_tokens,
    )
    by_kind: dict[str, int] = {}
    est_chars = 0
    tot_gen = 0
    for _, kind, msgs, mt in prompts:
        by_kind[kind] = by_kind.get(kind, 0) + 1
        est_chars += sum(len(m["content"]) for m in msgs)
        tot_gen += mt
    est_prompt_toks = int(est_chars / 3.6)
    x_gib = NUM_MOE_LAYERS * args.n_cal * MOE_LATENT_DIM * 2 / (1024 ** 3)
    h_gib = NUM_MOE_LAYERS * MOE_LATENT_DIM * MOE_LATENT_DIM * 4 / (1024 ** 3)
    naive_hdown_rank_gib = NUM_MOE_LAYERS * 896 * 384 * 384 * 4 / (1024 ** 3)
    naive_hdown_all8_gib = 8.0 * naive_hdown_rank_gib
    naive_hdown_unsharded_gib = NUM_MOE_LAYERS * 896 * 3072 * 3072 * 4 / (1024 ** 3)

    if args.dry_run:
        print("=== Plan M3 Zero-Storage MoE Latent Activation Collector (DRY-RUN) ===", flush=True)
        print(f"  target port            : {args.port} (HTTP requests sent: 0)", flush=True)
        print(f"  out_dir                : {args.out_dir}", flush=True)
        print(f"  seq_path               : {args.seq_path} (exists={args.seq_path.is_file()})", flush=True)
        print(f"  prompts total          : {len(prompts)} ({dict(sorted(by_kind.items()))})", flush=True)
        print(f"  est. calibration tokens: ~{est_prompt_toks:,} prompt + {tot_gen:,} decode = ~{est_prompt_toks + tot_gen:,} tokens (~2-3 min)", flush=True)
        print(f"  H_in oversampling      : ~{(est_prompt_toks + tot_gen) / MOE_LATENT_DIM:.1f}x for [3584, 3584] gate/up", flush=True)
        print(f"  on-the-fly H_down      : {args.n_cal / 384.0:.2f}x for [384, 384] per-expert down_proj", flush=True)
        print(f"  storage footprint      : X_l={x_gib:.2f} GiB (28.0 MiB/L) + H_in={h_gib:.2f} GiB (49.0 MiB/L) = {x_gib + h_gib:.2f} GiB total", flush=True)
        print(f"  vs naive per-exp H_down: {naive_hdown_all8_gib:.1f} GiB (8 ranks TP8, {naive_hdown_all8_gib / x_gib:.0f}x smaller!) / {naive_hdown_unsharded_gib:.0f} GiB unsharded", flush=True)
        print("  [dry-run] COMPLETE (CUDA initialized: False, live server untouched).", flush=True)
        return 0

    if args.port == LIVE_PROD_PORT and not args.allow_prod_port:
        raise RuntimeError(
            f"SAFETY GUARD: Refusing to send calibration traffic to production port {LIVE_PROD_PORT}. "
            "Use ephemeral calibration port 8032 (or pass --allow-prod-port)."
        )

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    for flag in ("COLLECT_ON", "DUMP_NOW", "DONE_0"):
        (out_dir / flag).unlink(missing_ok=True)

    wait_health(args.port)
    # 1 tiny warmup request before COLLECT_ON so any lazy init settles
    send_chat(args.port, [{"role": "user", "content": "Reply with OK."}], max_tokens=2, seed=1)

    (out_dir / "COLLECT_ON").write_text("1\n")
    print(f"[cal-m3] COLLECT_ON enabled ({len(prompts)} prompts -> ~{est_prompt_toks + tot_gen:,} tokens)", flush=True)

    tot_p = tot_c = 0
    t0 = time.time()
    for idx, (pid, kind, msgs, max_toks) in enumerate(prompts):
        tp, tc = send_chat(args.port, msgs, max_tokens=max_toks, seed=300 + idx)
        tot_p += tp
        tot_c += tc
        if (idx + 1) % 5 == 0 or idx == len(prompts) - 1:
            print(
                f"[cal-m3] {idx+1:2d}/{len(prompts)} ({pid:24s} [{kind:9s}] mt={max_toks:2d}): "
                f"prompt_tot={tot_p:6,} comp_tot={tot_c:4,} elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    (out_dir / "COLLECT_ON").unlink(missing_ok=True)
    (out_dir / "DUMP_NOW").write_text("1\n")
    print("[cal-m3] triggering DUMP_NOW on rank 0...", flush=True)
    send_chat(args.port, [{"role": "user", "content": "OK"}], max_tokens=1, seed=9999)

    td = time.time()
    while time.time() - td < 180:
        if (out_dir / "DONE_0").is_file():
            print(f"[cal-m3] rank 0 DUMPED in {time.time() - td:.1f}s!", flush=True)
            break
        time.sleep(1)
    else:
        raise RuntimeError("Timed out waiting for DONE_0")

    validate_dump(out_dir, min_tokens_h=args.min_tokens_h, min_cal_rows=args.min_cal_rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
