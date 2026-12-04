#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Quality yardstick for Qwen4-35B-A3B: BF16 teacher vs FP8 vs EXL3 (+ trellis-kv / NVFP4 KV).

Computes per-token KL(p_teacher || p_cand) and top-1 agreement with paired 95% block-bootstrap CIs
(same statistical gate used in kacper-daftcode/trellis-kv and vllm-Moet GLM-5.3).

Modes:
  1. `score`   — run a model directory (BF16 or EXL3) via exllamav3-dev on a saved token file.
                 Supports:
                   * `--stream`        layer-by-layer streaming so 72 GB BF16 runs in <4 GiB VRAM
                                       on a single 32 GB RTX 5090!
                   * `--sim-w fp8b128` exact block [128,128] FP8 E4M3 fake-quant on routed experts
                                       only (matching official Qwen/Qwen4-35B-A3B-FP8 config).
                   * `--sim-kv none|trellis|nvfp4` QSA K/V cache format simulation (trellis = exact
                                       CUDA FWHT-256 + L=12 lloyd_kv12a round-trip; nvfp4 = QAT E2M1).
  2. `compare` — compare scored `.pt` runs against BF16 teacher and FP8 reference with paired 95%
                 block-bootstrap CIs and an explicit FP8-quality gate verdict (BETTER / PASS / FAIL).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch


def _fakequant_fp8_block128(w: torch.Tensor) -> torch.Tensor:
    """Exact [128, 128] block-wise FP8 E4M3 fake-quant matching Qwen4-35B-A3B-FP8."""
    orig_shape = w.shape
    orig_dtype = w.dtype
    r, c = orig_shape
    assert r % 128 == 0 and c % 128 == 0, f"fp8b128 requires 128-aligned dims, got {orig_shape}"
    blk = w.float().view(r // 128, 128, c // 128, 128)
    amax = blk.abs().amax(dim=(1, 3), keepdim=True).clamp(min=1e-12)
    scale = amax / 448.0
    q = (blk / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * scale
    return q.view(orig_shape).to(orig_dtype)


def _apply_sim_w_fp8b128(module) -> int:
    """Apply block-128 FP8 E4M3 fake-quant to routed experts only (matching Qwen4-35B-A3B-FP8)."""
    from exllamav3.modules.block_sparse_mlp import BlockSparseMLP

    n = 0
    for m in [module] + list(getattr(module, "modules", [])):
        if isinstance(m, BlockSparseMLP):
            for lst in (m.gates, m.ups, m.downs):
                for lin in lst:
                    inner = getattr(lin, "inner", None)
                    w = getattr(inner, "weight", None)
                    if w is not None and w.ndim == 2 and w.shape[0] % 128 == 0 and w.shape[1] % 128 == 0:
                        w.copy_(_fakequant_fp8_block128(w))
                        n += 1
    return n


def _fakequant_nvfp4_row(x: torch.Tensor) -> torch.Tensor:
    """Exact QAT NVFP4 E2M1 + E4M3 scale-per-16 round-trip matching vllm qsa_nvfp4.py."""
    orig_shape = x.shape
    g = x.float().reshape(-1, 16)
    amax = g.abs().amax(dim=-1, keepdim=True)
    scale = (amax / 6.0).clamp(min=2.0**-9, max=448.0).to(torch.float8_e4m3fn).float()
    ax = g.abs()
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=x.device, dtype=torch.float32)
    idx = (
        (ax > 0.25 * scale).to(torch.long)
        + (ax >= 0.75 * scale).to(torch.long)
        + (ax > 1.25 * scale).to(torch.long)
        + (ax >= 1.75 * scale).to(torch.long)
        + (ax > 2.5 * scale).to(torch.long)
        + (ax >= 3.5 * scale).to(torch.long)
        + (ax > 5.0 * scale).to(torch.long)
    )
    mag = levels[idx] * scale
    y = torch.where(g < 0, -mag, mag)
    return y.reshape(orig_shape).to(x.dtype)


def _fakequant_trellis_row(x: torch.Tensor, tkv_mod) -> torch.Tensor:
    """Exact 4-bit L=12 trellis-kv (lloyd_kv12a, FWHT-256, 132 B/vec) round-trip via CUDA ext."""
    orig_shape = x.shape
    assert orig_shape[-1] == 256, f"trellis-kv requires head_dim=256, got {orig_shape[-1]}"
    flat = x.reshape(-1, 1, 256).contiguous()
    T = flat.shape[0]
    cache = torch.empty((1, T, 1, 132), dtype=torch.uint8, device=x.device)
    slots = torch.arange(T, dtype=torch.int64, device=x.device)
    tkv_mod.qsa_store_trellis_cache(cache, slots, flat, do_rotate=True)
    dec = tkv_mod.decode_trellis_rows(cache.reshape(T, 132), do_unrotate=True)
    return dec.reshape(orig_shape).to(x.dtype)


def _hook_qsa_kv_sim(cache, model, sim_kv: str, tkv_mod):
    if sim_kv == "none":
        return
    from exllamav3.modules.attn import Attention

    hooked = 0
    for mod in model.modules:
        attn = getattr(mod, "attn", None)
        if isinstance(attn, Attention) and getattr(attn, "qsa_indexer", None) is not None:
            for cl in getattr(attn, "cache_layers", []):
                for fn_name in ("update_kv", "update_kv_direct"):
                    orig_fn = getattr(cl, fn_name, None)
                    if orig_fn is None:
                        continue

                    def _wrapped(cache_seqlens, block_table, k, v, length,
                                 _orig=orig_fn, _mode=sim_kv):
                        if _mode == "nvfp4":
                            k = _fakequant_nvfp4_row(k)
                            v = _fakequant_nvfp4_row(v)
                        else:
                            k = _fakequant_trellis_row(k, tkv_mod)
                            v = _fakequant_trellis_row(v, tkv_mod)
                        return _orig(cache_seqlens, block_table, k, v, length)

                    setattr(cl, fn_name, _wrapped)
                    hooked += 1
    print(f"Hooked {hooked} QSA cache update methods for sim_kv={sim_kv}", flush=True)


def _block_bootstrap_ci(
    diff: np.ndarray, block_size: int = 256, draws: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    n = diff.size
    mean = float(diff.mean())
    bs = min(block_size, max(1, n // 4))
    n_blocks = n // bs
    if n_blocks < 2:
        return mean, mean, mean
    blocks = diff[: n_blocks * bs].reshape(n_blocks, bs).mean(axis=1)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_blocks, size=(draws, n_blocks))
    samples = blocks[idx].mean(axis=1)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return mean, float(lo), float(hi)


def cmd_compare(args: argparse.Namespace) -> int:
    teacher = torch.load(args.teacher, map_location="cpu", weights_only=False)
    ref = torch.load(args.ref, map_location="cpu", weights_only=False) if args.ref else None

    t_top_ids = teacher["top_ids"]
    t_top_lp = teacher["top_logprobs"]
    t_probs = torch.softmax(t_top_lp, dim=-1)
    t_arg = t_top_ids[:, 0]
    n_tok = t_top_ids.shape[0]

    def _eval_one(blob: dict) -> tuple[np.ndarray, np.ndarray]:
        assert blob["token_sha256"] == teacher["token_sha256"], "token corpus mismatch!"
        c_lp_on_t = blob["teacher_top_logprobs"]
        c_arg = blob["top_ids"][:, 0]
        kl = (t_probs * (t_top_lp - c_lp_on_t)).sum(dim=-1).clamp(min=0.0).numpy()
        top1 = (c_arg == t_arg).to(torch.float32).numpy() * 100.0
        return kl, top1

    ref_kl = ref_top1 = None
    if ref is not None:
        ref_kl, ref_top1 = _eval_one(ref)

    sl = slice(args.skip_prefix, n_tok)
    print(f"Teacher: {args.teacher} ({n_tok} tokens, scoring [{args.skip_prefix}:{n_tok}])")
    if ref is not None:
        print(f"Ref FP8: {args.ref}  KL={ref_kl[sl].mean():.5f}  top1={ref_top1[sl].mean():.2f}%")
    print("-" * 108)
    print(f"{'tag':32s} {'KL':>9s} {'dKL vs FP8 [95% CI]':>29s} {'top1%':>8s} {'dtop1 [95% CI]':>24s} {'gate':>7s}")

    summary = []
    for cand_path in args.candidates:
        blob = torch.load(cand_path, map_location="cpu", weights_only=False)
        kl, top1 = _eval_one(blob)
        tag = Path(cand_path).stem
        kl_m = float(kl[sl].mean())
        t1_m = float(top1[sl].mean())
        if ref_kl is not None:
            dkl, dkl_lo, dkl_hi = _block_bootstrap_ci(kl[sl] - ref_kl[sl], block_size=args.block_size)
            dt1, dt1_lo, dt1_hi = _block_bootstrap_ci(top1[sl] - ref_top1[sl], block_size=args.block_size)
            kl_ok = dkl_lo <= 0.0
            t1_ok = dt1_hi >= 0.0
            gate = "BETTER" if (dkl_hi < 0.0 and dt1_lo > 0.0) else ("PASS" if (kl_ok and t1_ok) else "FAIL")
            print(
                f"{tag:32s} {kl_m:9.5f} {dkl:+8.5f} [{dkl_lo:+.5f},{dkl_hi:+.5f}]"
                f" {t1_m:8.2f} {dt1:+6.2f} [{dt1_lo:+.2f},{dt1_hi:+.2f}] {gate:>7s}"
            )
            summary.append(dict(
                tag=tag, kl=kl_m, dkl=dkl, dkl_ci=[dkl_lo, dkl_hi],
                top1=t1_m, dtop1=dt1, dtop1_ci=[dt1_lo, dt1_hi], gate=gate,
            ))
        else:
            print(f"{tag:32s} {kl_m:9.5f} {'-':>29s} {t1_m:8.2f} {'-':>24s} {'-':>7s}")
            summary.append(dict(tag=tag, kl=kl_m, top1=t1_m))

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


def cmd_score_exl3(args: argparse.Namespace) -> int:
    exl3_repo = os.environ.get("VLLM_MOET_EXL3_REPO", "/opt/exllamav3")
    if exl3_repo not in sys.path:
        sys.path.insert(0, exl3_repo)
    qwen4_dir = str(Path(__file__).resolve().parent)
    if qwen4_dir not in sys.path:
        sys.path.insert(0, qwen4_dir)

    from exllamav3.model.config import Config
    from exllamav3.model.model import Model
    from exllamav3.cache import Cache
    from exllamav3.modules.hyperconnections import hc_flush

    tokens = torch.load(args.tokens, map_location="cpu", weights_only=True)
    if tokens.ndim == 2:
        tokens = tokens[0]
    tokens = tokens[: args.seq_len].to(torch.long)
    tok_sha = hashlib.sha256(tokens.numpy().tobytes()).hexdigest()

    teacher_ids = None
    if args.teacher:
        t_blob = torch.load(args.teacher, map_location="cpu", weights_only=False)
        assert t_blob["token_sha256"] == tok_sha, "token sequence does not match teacher!"
        teacher_ids = t_blob["top_ids"]

    tkv_mod = None
    if args.sim_kv == "trellis":
        import trellis_kv_qsa as tkv_mod  # type: ignore

    dev = torch.device("cuda:0")
    cfg = Config.from_directory(args.model_dir)
    model = Model.from_config(cfg)
    cache_cap = ((args.seq_len + 255) // 256) * 256
    chunk = args.chunk_size
    top_k = args.top_k

    t_start = time.perf_counter()
    all_top_ids: list[torch.Tensor] = []
    all_top_lp: list[torch.Tensor] = []
    all_t_lp: list[torch.Tensor] = []

    if args.stream:
        # Layer-by-layer streaming: peak VRAM < 4 GiB even for 72 GB BF16 on single RTX 5090!
        from exllamav3.constants import PAGE_SIZE

        cache = Cache(model, max_num_tokens=cache_cap)
        _hook_qsa_kv_sim(cache, model, args.sim_kv, tkv_mod)
        rs = cache.get_new_state()
        block_table = torch.arange(cache_cap // PAGE_SIZE, dtype=torch.int32).unsqueeze(0)
        ranges = [(t0, min(t0 + chunk, tokens.numel())) for t0 in range(0, tokens.numel(), chunk)]
        states_cpu: list[torch.Tensor] = [tokens[a:b].unsqueeze(0) for a, b in ranges]
        chunk_params: list[dict] = []
        for idx_c, (a, b) in enumerate(ranges):
            inp_ids = tokens[a:b].unsqueeze(0)
            p = {
                "attn_mode": "flash_attn",
                "cache": cache,
                "block_table": block_table,
                "cache_seqlens": torch.tensor([a], dtype=torch.int32),
                "recurrent_states": [rs],
                "input_ids": inp_ids,
            }
            states_cpu[idx_c] = model.prepare_inputs(inp_ids, p).cpu()
            chunk_params.append(p)

        with torch.inference_mode():
            for m_idx, (module, instance, _) in enumerate(model.fwd_modules):
                t_m = time.perf_counter()
                target_dev = torch.device("cpu") if module.caps.get("prefer_cpu") else dev
                module.load(target_dev)
                n_fq = _apply_sim_w_fp8b128(module) if args.sim_w == "fp8b128" else 0
                is_logits = bool(module.caps.get("logits_output"))

                for idx_c, (a, b) in enumerate(ranges):
                    p = chunk_params[idx_c]
                    p["layer_instance"] = instance
                    x = states_cpu[idx_c]
                    x = module.prepare_for_device(x, p)
                    y = module.forward(x, p)
                    if is_logits:
                        logits = y[0].float()
                        lse = torch.logsumexp(logits, dim=-1, keepdim=True)
                        lp = logits - lse
                        vals, ids = torch.topk(lp, k=top_k, dim=-1)
                        all_top_ids.append(ids.to(torch.int32).cpu())
                        all_top_lp.append(vals.cpu())
                        if teacher_ids is not None:
                            tid = teacher_ids[a:b].to(lp.device, dtype=torch.long)
                            all_t_lp.append(torch.gather(lp, -1, tid).cpu())
                    else:
                        states_cpu[idx_c] = y.cpu()
                for p in chunk_params:
                    hc_flush(p)
                module.unload()
                cfg.stc.release_arena()
                torch.cuda.empty_cache()
                if m_idx % 5 == 0 or is_logits:
                    print(
                        f"  [{m_idx+1:2d}/{len(model.fwd_modules)}] {module.key:42s} "
                        f"({time.perf_counter()-t_m:.1f}s{f', fp8b128={n_fq}' if n_fq else ''})",
                        flush=True,
                    )
        rs.free()
        gc.collect()
    else:
        from exllamav3.constants import PAGE_SIZE

        cache = Cache(model, max_num_tokens=cache_cap)
        model.load(progressbar=True)
        if args.sim_w == "fp8b128":
            n_fq = sum(_apply_sim_w_fp8b128(m) for m in model.modules)
            print(f"Applied fp8b128 fake-quant to {n_fq} routed expert tensors")
        _hook_qsa_kv_sim(cache, model, args.sim_kv, tkv_mod)
        block_table = torch.arange(cache_cap // PAGE_SIZE, dtype=torch.int32).unsqueeze(0)
        with torch.inference_mode():
            rs = cache.get_new_state()
            for t0 in range(0, tokens.numel(), chunk):
                t1 = min(t0 + chunk, tokens.numel())
                inp = tokens[t0:t1].unsqueeze(0)
                logits = model.forward(
                    inp,
                    params={
                        "attn_mode": "flash_attn",
                        "cache": cache,
                        "block_table": block_table,
                        "cache_seqlens": torch.tensor([t0], dtype=torch.int32),
                        "recurrent_states": [rs],
                    },
                )[0].float()
                lse = torch.logsumexp(logits, dim=-1, keepdim=True)
                lp = logits - lse
                vals, ids = torch.topk(lp, k=top_k, dim=-1)
                all_top_ids.append(ids.to(torch.int32).cpu())
                all_top_lp.append(vals.cpu())
                if teacher_ids is not None:
                    tid = teacher_ids[t0:t1].to(lp.device, dtype=torch.long)
                    all_t_lp.append(torch.gather(lp, -1, tid).cpu())
            rs.free()

    payload = {
        "model_dir": str(args.model_dir),
        "sim_w": args.sim_w,
        "sim_kv": args.sim_kv,
        "seq_len": int(tokens.numel()),
        "token_sha256": tok_sha,
        "top_ids": torch.cat(all_top_ids, dim=0),
        "top_logprobs": torch.cat(all_top_lp, dim=0),
        "elapsed_s": time.perf_counter() - t_start,
    }
    if all_t_lp:
        payload["teacher_top_logprobs"] = torch.cat(all_t_lp, dim=0)
    torch.save(payload, args.out)
    print(f"Saved {args.out} ({tokens.numel()} tok, sim_w={args.sim_w}, sim_kv={args.sim_kv}, {payload['elapsed_s']:.1f}s)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Qwen4-35B-A3B KL / top-1 quality yardstick.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_s = sub.add_parser("score", help="Score a checkpoint via exllamav3-dev")
    p_s.add_argument("--model-dir", required=True)
    p_s.add_argument("--tokens", required=True, help="Saved 1D int64 token tensor (.pt)")
    p_s.add_argument("--seq-len", type=int, default=4096)
    p_s.add_argument("--chunk-size", type=int, default=512)
    p_s.add_argument("--top-k", type=int, default=64)
    p_s.add_argument("--stream", action="store_true", help="Layer-by-layer streaming (fits 72 GB BF16 on 32 GB 5090)")
    p_s.add_argument("--sim-w", choices=("none", "fp8b128"), default="none")
    p_s.add_argument("--sim-kv", choices=("none", "trellis", "nvfp4"), default="none")
    p_s.add_argument("--teacher", default=None, help="Teacher .pt (to gather candidate logprobs at teacher top-K)")
    p_s.add_argument("--out", required=True)

    p_c = sub.add_parser("compare", help="Compare scored runs vs BF16 teacher and FP8 reference")
    p_c.add_argument("--teacher", required=True)
    p_c.add_argument("--ref", default=None, help="FP8 reference .pt for paired FP8-quality gate")
    p_c.add_argument("--skip-prefix", type=int, default=0)
    p_c.add_argument("--block-size", type=int, default=256)
    p_c.add_argument("--json-out", default=None)
    p_c.add_argument("candidates", nargs="+")

    args = ap.parse_args()
    return cmd_score_exl3(args) if args.cmd == "score" else cmd_compare(args)


if __name__ == "__main__":
    sys.exit(main())
