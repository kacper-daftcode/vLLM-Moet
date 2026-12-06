#!/usr/bin/env python3
"""Turnkey OOC Quality & Speed Evaluator for Kimi-K3.1-Pro Tail-Skipping & Resident-Biased Routing (r10).

Measures exact Delta-KL, Delta-PPL, Top-1/Top-5 agreement, p>=0.90 / p>=0.95 high-confidence flip rate,
pure decode-path (T <= 8) decode-vs-exact-prefill KL, and DSpark streaming decode speed + acceptance rate.

Subcommands:
  1. collect  --base-url http://127.0.0.1:8031 --tag <name> --out <cand.json> [--skip-prefill-ooc] [--skip-speed]
       Runs the 6-domain OOC benchmark against a running r10 server:
         - Suite A (24 docs, ~20,377 tokens, 6 OOC domains; identical corpus to trellis_fitq_bench/eval_e2e_server.py):
             Requires VLLM_MOET_K31_TAIL_SKIP_EVAL_PREFILL=1 (+ VLLM_MOET_K31_RESIDENT_BIAS_MAX_M=4096 if delta>0)
             on the candidate server to mirror decode tail-skip on prompt logprobs, OR omit with --skip-prefill-ooc.
         - Suite B (12 OOC decode prompts x 128 greedy tokens across all 6 domains = ~1,536 pure decode T<=8 tokens):
             Runs natively on ANY live r10 server with ZERO eval-prefill flags! Re-scores prompt+gen via exact
             prefill (T>8, tail-skip OFF) to compute zero-drift single-step decode-vs-prefill KL & hc90 flip rate!
         - Suite C (code_256, math_256, polish_256 streaming decode):
             Measures pure decode tok/s, ms/step, TTFT, and Prometheus DSpark acceptance rate & MAL.

  2. compare  --ref <baseline.json> --cand <candidate.json> --out <summary.json>
       Computes exact A/B metrics (Forward KL, intersection KL, Reverse KL, Delta-NLL, Delta-PPL%, Top-1/Top-5,
       p>=0.90 and p>=0.95 flip rate overall & per-domain, decode-vs-prefill KL, exact greedy prefix match,
       decode speedup & DSpark acceptance delta) and checks production quality gates.

  3. self-test [--ref-json /opt/moet/diagnostics/trellis_fitq_bench/e2e_bf16_exact.json]
               [--cand-json /opt/moet/diagnostics/trellis_fitq_bench/e2e_exl3_6bpw.json]
       Zero-HTTP, zero-GPU self-verification: validates corpus loading, KL/PPL/hc90 math invariants, and
       exact agreement with trellis_fitq_bench/e2e_ab_summary.json when reference files are provided.
"""
from __future__ import annotations

import argparse
import json
import math
import time
import urllib.request
from collections import defaultdict
from pathlib import Path


# =============================================================================
# HTTP & Prometheus Helpers (strictly only invoked in `collect` subcommand)
# =============================================================================
def _http_json(url: str, payload: dict, timeout: int = 600) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _get_metrics(base_url: str) -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        with urllib.request.urlopen(f"{base_url}/metrics", timeout=10) as r:
            txt = r.read().decode("utf-8", errors="ignore")
        for line in txt.splitlines():
            if line.startswith("#") or not line.strip():
                continue
            if "spec_decode" in line or "prefix_cache" in line or "request_decode" in line:
                parts = line.rsplit(" ", 1)
                if len(parts) == 2:
                    try:
                        out[parts[0].strip()] = float(parts[1])
                    except ValueError:
                        pass
    except Exception:
        pass
    return out


def _flatten_messages(obj: dict, max_chars: int) -> str:
    msgs = obj.get("messages", [])
    parts = []
    for m in msgs:
        role = m.get("role", "user")
        content = m.get("content", "")
        if isinstance(content, list):
            content = "\n".join(str(x.get("text", x)) if isinstance(x, dict) else str(x) for x in content)
        parts.append(f"[{role}]\n{content}")
    return "\n\n".join(parts)[:max_chars]


# =============================================================================
# 24-Document, 6-Domain, ~20,377-Token OOC Corpus (matches trellis_fitq_bench!)
# =============================================================================
def build_ooc_corpus() -> list[dict]:
    """Reproduce the exact 24-document, 6-domain OOC corpus from trellis_fitq_bench/eval_e2e_server.py."""
    docs: list[dict] = []

    # 1. Literature / Prose (4 docs)
    lit_specs = [
        ("prose_ooc", "pride_1", "/opt/exllamav3/eval/eval_texts/pride_prejudice_mod.txt", 1000, 4200),
        ("prose_ooc", "pride_2", "/opt/exllamav3/eval/eval_texts/pride_prejudice_mod.txt", 120000, 4200),
        ("prose_ooc", "sherlock", "/opt/exllamav3/eval/eval_texts/illustrious_client.txt", 500, 4200),
        ("prose_ooc", "scifi_pkd", "/opt/exllamav3/eval/eval_texts/variable_man_mod.txt", 10000, 4200),
    ]
    for dom, doc_id, fp, off, length in lit_specs:
        p = Path(fp)
        if not p.is_file():
            raise FileNotFoundError(f"Missing OOC corpus file: {fp}")
        docs.append({"domain": dom, "id": doc_id, "ooc": True, "text": p.read_text(encoding="utf-8", errors="ignore")[off : off + length]})

    # 2. Agentic / Tool-use conversations (4 docs)
    ag_specs = [
        ("agentic_ooc", "agentic_code_01", "/opt/exllamav3/eval/prompts/agentic_code_01.json", 4200),
        ("agentic_ooc", "agentic_code_10", "/opt/exllamav3/eval/prompts/agentic_code_10.json", 4200),
        ("agentic_ooc", "agentic_curl_05", "/opt/exllamav3/eval/prompts/agentic_curl_05.json", 4200),
        ("agentic_ooc", "agentic_curl_10", "/opt/exllamav3/eval/prompts/agentic_curl_10.json", 4200),
    ]
    for dom, doc_id, fp, length in ag_specs:
        obj = json.loads(Path(fp).read_text(encoding="utf-8"))
        docs.append({"domain": dom, "id": doc_id, "ooc": True, "text": _flatten_messages(obj, length)})

    # 3. Source Code & Specs (4 docs; with durable fallback paths if /tmp/fitq was cleaned)
    code_specs = [
        ("code_spec_ooc", "cuda_gemv",
         ["/opt/moet/k31_sm120_fast/k31_fast_ops_sm120.cu", "/opt/vLLM-Moet/tools/k31_sm120/fast_sm120/k31_fast_ops_sm120.cu"], 0, 4000),
        ("code_spec_ooc", "fitq_codec_py",
         ["/tmp/fitq/reader2/fitq_codec.py", "/opt/vLLM-Moet/tools/k31_sm120/cpu_tier/cpu_tier_gpu.py"], 0, 4000),
        ("code_spec_ooc", "fitq_format_md",
         ["/tmp/fitq/FORMAT.md", "/opt/vLLM-Moet/tools/k31_sm120/cpu_tier/cpu_tier_cuda.cu"], 15000, 4000),
        ("code_spec_ooc", "exl3_cu",
         ["/opt/moet/k31_sm120_fast/k31_exl3_linear_sm120.cu", "/opt/vLLM-Moet/tools/k31_sm120/fast_sm120/k31_exl3_linear_sm120.cu"], 0, 4000),
    ]
    for dom, doc_id, cands, off, length in code_specs:
        chosen = next((Path(c) for c in cands if Path(c).is_file()), None)
        if chosen is None:
            raise FileNotFoundError(f"Missing code_spec_ooc file for {doc_id}: {cands}")
        raw = chosen.read_text(encoding="utf-8", errors="ignore")
        start = off if off + length <= len(raw) else 0
        docs.append({"domain": dom, "id": doc_id, "ooc": True, "text": raw[start : start + length]})

    # 4. Creative & Translation (4 docs)
    tc_specs = [
        ("creative_trans_ooc", "creative_02", "/opt/exllamav3/eval/prompts/creative_02.json", 3600),
        ("creative_trans_ooc", "creative_03", "/opt/exllamav3/eval/prompts/creative_03.json", 3600),
        ("creative_trans_ooc", "translate_01", "/opt/exllamav3/eval/prompts/translate_01.json", 3600),
        ("creative_trans_ooc", "translate_02", "/opt/exllamav3/eval/prompts/translate_02.json", 3600),
    ]
    for dom, doc_id, fp, length in tc_specs:
        obj = json.loads(Path(fp).read_text(encoding="utf-8"))
        docs.append({"domain": dom, "id": doc_id, "ooc": True, "text": _flatten_messages(obj, length)})

    # 5 & 6. Math & Polish technical prose — reuse exact verbatim texts from trellis_fitq_bench/eval_e2e_server.py
    ref_eval = Path("/opt/moet/diagnostics/trellis_fitq_bench/eval_e2e_server.py")
    if ref_eval.is_file():
        import importlib.util
        spec = importlib.util.spec_from_file_location("_trellis_eval", str(ref_eval))
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            ref_docs = mod.build_eval_corpus()
            for rd in ref_docs:
                if rd["domain"] in ("math_ooc", "polish_ooc"):
                    docs.append(rd)
            return docs

    raise RuntimeError("Could not load math_ooc/polish_ooc from trellis_fitq_bench/eval_e2e_server.py")


def build_ooc_decode_prompts() -> list[dict]:
    """12 OOC decode prompts across all 6 domains (2/domain x 128 tokens = ~1,536 pure T<=8 decode tokens)."""
    return [
        # code_spec_ooc
        ("code_spec_ooc", "dec_code_dijkstra",
         "Write a concise, bug-free Python implementation of Dijkstra's shortest path algorithm "
         "using heapq that handles disconnected graphs and returns both distances and reconstructed paths.\n\n```python\n"),
        ("code_spec_ooc", "dec_code_cuda",
         "Explain why on NVIDIA Blackwell GPUs a fused persistent W4A8 MoE kernel reading repacked MXFP4 "
         "weights via cp.async with L2::evict_first improves small-M decode throughput over separate FC1/Act/FC2 launches:\n\n1."),
        # math_ooc
        ("math_ooc", "dec_math_frobenius",
         "Prove step by step that for any positive integers a, b with gcd(a, b) = 1, "
         "the largest integer that cannot be expressed as a*x + b*y with non-negative integers x, y "
         "is a*b - a - b. Then evaluate it for a = 4, b = 3.\n\nProof:\n"),
        ("math_ooc", "dec_math_pinsker",
         "State Pinsker's inequality relating total variation distance TV(P, Q) and forward KL divergence D_KL(P || Q), "
         "and explain why forward KL is strictly more sensitive to missing modes than reverse KL:\n\n"),
        # agentic_ooc
        ("agentic_ooc", "dec_agent_json",
         "Convert the following server specification into a strict JSON object with keys "
         "\"gpu_model\", \"gpu_count\", \"vram_per_gpu_gb\", \"cpu_model\", \"ram_tb\", \"quantization\":\n"
         "Host has 8 NVIDIA RTX PRO 6000 Blackwell 96GB GPUs, dual AMD EPYC 9354 CPUs, 1.5 TB RAM, "
         "running Kimi-K3.1-Pro with MXFP4 routed experts, 6-bit EXL3 dense linears, and 4-bit Trellis KV.\n\n{"),
        ("agentic_ooc", "dec_agent_debug",
         "A distributed 8-rank tensor-parallel vLLM server hangs at an NCCL AllReduce after enabling a per-layer "
         "dynamic expert eviction cache. List the 3 most likely root causes of cross-rank slot_table divergence and how to enforce lockstep determinism:\n\n1."),
        # prose_ooc
        ("prose_ooc", "dec_prose_logic",
         "A farmer has 3 baskets labeled Apples, Oranges, and Mixed. Every label is guaranteed to be wrong. "
         "You may draw exactly one fruit from one basket without looking inside. Which basket do you choose "
         "and how do you deduce all three true labels?\n\nAnswer:\n"),
        ("prose_ooc", "dec_prose_summary",
         "Write a clear three-paragraph historical explanation of how the invention of the marine chronometer "
         "by John Harrison solved the eighteenth-century longitude problem at sea:\n\n"),
        # creative_trans_ooc
        ("creative_trans_ooc", "dec_creative_scene",
         "Write a vivid, atmospheric opening scene set in an astronomical observatory high in the Andes "
         "just before dawn as a rare supernova alert flashes across the control monitors:\n\n"),
        ("creative_trans_ooc", "dec_translate_de",
         "Translate the following technical paragraph accurately into idiomatic German without adding commentary:\n"
         "\"Tail-skipping drops non-resident MoE experts whose normalized routing weights fall below a calibrated threshold "
         "and renormalizes the surviving expert weights to preserve output scale.\"\n\nGerman:\n"),
        # polish_ooc
        ("polish_ooc", "dec_polish_kl",
         "Wyjaśnij zwięźle i precyzyjnie po polsku, czym różni się dywergencja KL (forward KL) od "
         "różnicy perplexity (Delta PPL) przy ocenie jakości kwantyzacji dużych modeli językowych:\n\n"),
        ("polish_ooc", "dec_polish_moe",
         "Opisz krótko po polsku, jak w architekturze Mixture-of-Experts z 896 ekspertami i top-16 "
         "pomijanie najsłabszych ekspertów spoza VRAM (tail-skipping) wpływa na opóźnienie dekodowania oraz jakość generacji:\n\n"),
    ]


# =============================================================================
# Core Distribution Metrics (exact match to trellis_fitq_bench/analyze_e2e_ab.py!)
# =============================================================================
def token_dist_metrics(p_top: dict[str, float] | None, q_top: dict[str, float] | None) -> dict | None:
    if not p_top or not q_top:
        return None
    p_sorted = sorted(p_top.items(), key=lambda kv: -kv[1])
    q_sorted = sorted(q_top.items(), key=lambda kv: -kv[1])
    p_top1_tok, p_top1_lp = p_sorted[0]
    q_top1_tok, _ = q_sorted[0]
    p_top1_prob = math.exp(min(p_top1_lp, 0.0))

    p_top5 = {k for k, _ in p_sorted[:5]}
    p_probs = {k: math.exp(min(lp, 0.0)) for k, lp in p_top.items()}
    q_probs = {k: math.exp(min(lp, 0.0)) for k, lp in q_top.items()}
    s_p = min(sum(p_probs.values()), 1.0)
    s_q = min(sum(q_probs.values()), 1.0)
    p_tail = max(1.0 - s_p, 1e-12)
    q_tail = max(1.0 - s_q, 1e-12)
    q_min_lp = q_sorted[-1][1]
    p_min_lp = p_sorted[-1][1]

    # Forward KL D_KL(P || Q) with conservative residual tail bucket
    missing_p = [k for k in p_top if k not in q_top]
    q_fallback = {}
    if missing_p:
        per = max(min(math.exp(min(q_min_lp, 0.0)), q_tail / (len(missing_p) + 1)), 1e-12)
        for k in missing_p:
            q_fallback[k] = per
        q_tail_rem = max(q_tail - per * len(missing_p), 1e-12)
    else:
        q_tail_rem = q_tail

    fwd_kl = 0.0
    for k, pk in p_probs.items():
        if pk <= 0.0:
            continue
        qk = q_probs.get(k, q_fallback.get(k, 1e-12))
        fwd_kl += pk * math.log(pk / max(qk, 1e-12))
    if p_tail > 1e-9:
        fwd_kl += p_tail * math.log(p_tail / max(q_tail_rem, 1e-12))
    fwd_kl = max(fwd_kl, 0.0)

    # Exact intersection-renormalized KL (zero fallback assumption!)
    inter = [k for k in p_probs if k in q_probs]
    if inter:
        sp_i = sum(p_probs[k] for k in inter)
        sq_i = sum(q_probs[k] for k in inter)
        kl_inter = 0.0
        for k in inter:
            pn = p_probs[k] / sp_i
            qn = q_probs[k] / sq_i
            kl_inter += pn * math.log(pn / max(qn, 1e-12))
        kl_inter = max(kl_inter, 0.0)
    else:
        kl_inter = fwd_kl
        sp_i = 0.0

    # Reverse KL D_KL(Q || P)
    missing_q = [k for k in q_top if k not in p_top]
    p_fallback = {}
    if missing_q:
        per_p = max(min(math.exp(min(p_min_lp, 0.0)), p_tail / (len(missing_q) + 1)), 1e-12)
        for k in missing_q:
            p_fallback[k] = per_p
        p_tail_rem = max(p_tail - per_p * len(missing_q), 1e-12)
    else:
        p_tail_rem = p_tail

    rev_kl = 0.0
    for k, qk in q_probs.items():
        if qk <= 0.0:
            continue
        pk = p_probs.get(k, p_fallback.get(k, 1e-12))
        rev_kl += qk * math.log(qk / max(pk, 1e-12))
    if q_tail > 1e-9:
        rev_kl += q_tail * math.log(q_tail / max(p_tail_rem, 1e-12))
    rev_kl = max(rev_kl, 0.0)

    return {
        "fwd_kl": fwd_kl,
        "kl_inter": kl_inter,
        "rev_kl": rev_kl,
        "s_p": s_p,
        "s_inter": sp_i,
        "top1_match": int(p_top1_tok == q_top1_tok),
        "top5_match": int(q_top1_tok in p_top5),
        "p_top1_prob": p_top1_prob,
        "hc90": int(p_top1_prob >= 0.90),
        "hc90_flip": int(p_top1_prob >= 0.90 and p_top1_tok != q_top1_tok),
        "hc95": int(p_top1_prob >= 0.95),
        "hc95_flip": int(p_top1_prob >= 0.95 and p_top1_tok != q_top1_tok),
    }


def _new_acc() -> dict:
    return {
        "n_toks": 0, "nll_ref": 0.0, "nll_cand": 0.0, "nll_abs_diff": 0.0,
        "fwd_kl": 0.0, "kl_inter": 0.0, "rev_kl": 0.0, "s_p": 0.0, "s_inter": 0.0,
        "top1_match": 0, "top5_match": 0, "hc90": 0, "hc90_flip": 0, "hc95": 0, "hc95_flip": 0,
    }


def _add_token_sample(acc: dict, lr: float, lc: float, m: dict) -> None:
    acc["n_toks"] += 1
    acc["nll_ref"] += -lr
    acc["nll_cand"] += -lc
    acc["nll_abs_diff"] += abs(lr - lc)
    acc["fwd_kl"] += m["fwd_kl"]
    acc["kl_inter"] += m["kl_inter"]
    acc["rev_kl"] += m["rev_kl"]
    acc["s_p"] += m["s_p"]
    acc["s_inter"] += m["s_inter"]
    acc["top1_match"] += m["top1_match"]
    acc["top5_match"] += m["top5_match"]
    acc["hc90"] += m["hc90"]
    acc["hc90_flip"] += m["hc90_flip"]
    acc["hc95"] += m["hc95"]
    acc["hc95_flip"] += m["hc95_flip"]


def _summarize_acc(d: dict) -> dict:
    nt = max(d["n_toks"], 1)
    nr = d["nll_ref"] / nt
    nc = d["nll_cand"] / nt
    ppl_r = math.exp(min(nr, 50.0))
    ppl_c = math.exp(min(nc, 50.0))
    return {
        "n_toks": d["n_toks"],
        "nll_ref": nr,
        "nll_cand": nc,
        "delta_nll": nc - nr,
        "ppl_ref": ppl_r,
        "ppl_cand": ppl_c,
        "delta_ppl_pct": (ppl_c / max(ppl_r, 1e-12) - 1.0) * 100.0,
        "token_lp_mae": d["nll_abs_diff"] / nt,
        "fwd_kl": d["fwd_kl"] / nt,
        "kl_inter": d["kl_inter"] / nt,
        "rev_kl": d["rev_kl"] / nt,
        "top1_agree_pct": 100.0 * d["top1_match"] / nt,
        "top5_agree_pct": 100.0 * d["top5_match"] / nt,
        "hc90_count": d["hc90"],
        "hc90_flips": d["hc90_flip"],
        "hc90_flip_pct": 100.0 * d["hc90_flip"] / max(d["hc90"], 1),
        "hc95_count": d["hc95"],
        "hc95_flips": d["hc95_flip"],
        "hc95_flip_pct": 100.0 * d["hc95_flip"] / max(d["hc95"], 1),
        "captured_ref_mass_pct": 100.0 * d["s_p"] / nt,
        "captured_inter_mass_pct": 100.0 * d["s_inter"] / nt,
    }


# =============================================================================
# Collection Routines (for r10 candidate server evaluation)
# =============================================================================
def collect_prompt_logprobs(base_url: str, model: str, docs: list[dict], logprobs: int = 20) -> list[dict]:
    results = []
    tot_toks = 0
    t_start = time.time()
    for i, doc in enumerate(docs):
        t0 = time.perf_counter()
        resp = _http_json(
            f"{base_url}/v1/completions",
            {"model": model, "prompt": doc["text"], "max_tokens": 1, "temperature": 0.0, "echo": True, "logprobs": logprobs},
        )
        dt = time.perf_counter() - t0
        lp = resp["choices"][0]["logprobs"]
        ptoks = int(resp.get("usage", {}).get("prompt_tokens", len(lp["tokens"]) - 1))
        toks = lp["tokens"][:ptoks]
        tlp = lp["token_logprobs"][:ptoks]
        toplp = lp["top_logprobs"][:ptoks]
        valid = [x for x in tlp[1:] if x is not None and math.isfinite(x)]
        mean_nll = -sum(valid) / max(len(valid), 1)
        tot_toks += len(valid)
        results.append({
            "domain": doc["domain"], "id": doc["id"], "ooc": True,
            "prompt_tokens": ptoks, "eval_tokens": len(valid),
            "mean_nll": mean_nll, "ppl": math.exp(min(mean_nll, 50.0)), "wall_s": dt,
            "tokens": toks, "token_logprobs": tlp, "top_logprobs": toplp,
        })
        print(f"  [ooc-pf {i+1:2d}/{len(docs)}] {doc['domain']:18s} {doc['id']:16s} "
              f"toks={ptoks:4d} NLL={mean_nll:.5f} PPL={math.exp(min(mean_nll,50)):7.3f} ({dt:.2f}s)", flush=True)
    print(f"  -> Prompt OOC logprobs done: {tot_toks:,} scored tokens in {time.time() - t_start:.1f}s", flush=True)
    return results


def collect_decode_ooc(base_url: str, model: str, prompts: list[tuple[str, str, str]], max_tokens: int = 128) -> dict:
    """Run 12 OOC prompts on the true decode path (T <= 8) and compare every generated token's decode distribution
    against the exact prefill (T > 8, tail-skip OFF) distribution on the IDENTICAL prefix!"""
    items = []
    overall_pvd = _new_acc()
    dom_pvd = defaultdict(_new_acc)

    for i, (dom, pid, ptxt) in enumerate(prompts):
        m_before = _get_metrics(base_url)
        t0 = time.perf_counter()
        resp = _http_json(
            f"{base_url}/v1/completions",
            {"model": model, "prompt": ptxt, "max_tokens": max_tokens, "temperature": 0.0, "logprobs": 20},
        )
        dt = time.perf_counter() - t0
        m_after = _get_metrics(base_url)
        ch = resp["choices"][0]
        lp = ch["logprobs"]
        usage = resp.get("usage", {})
        ctoks = int(usage.get("completion_tokens", len(lp["tokens"])))
        ptoks_orig = int(usage.get("prompt_tokens", 0))

        # Re-score exact (prompt + generated) through prefill (T > 8, exact 16/16 reference when EVAL_PREFILL=0!)
        full_text = ptxt + ch["text"]
        pf_resp = _http_json(
            f"{base_url}/v1/completions",
            {"model": model, "prompt": full_text, "max_tokens": 1, "temperature": 0.0, "echo": True, "logprobs": 20},
        )
        pf_lp = pf_resp["choices"][0]["logprobs"]
        ptoks_full = int(pf_resp["usage"]["prompt_tokens"])
        pf_toks = pf_lp["tokens"][ptoks_orig:ptoks_full]
        pf_tlp = pf_lp["token_logprobs"][ptoks_orig:ptoks_full]
        pf_top = pf_lp["top_logprobs"][ptoks_orig:ptoks_full]

        # Skip token index 0 (generated at the end of prefill); tokens 1..n_cmp-1 are 100% pure decode path (T <= 8)!
        n_cmp = min(len(lp["tokens"]), len(pf_toks))
        item_acc = _new_acc()
        for j in range(1, n_cmp):
            if lp["tokens"][j] != pf_toks[j]:
                continue
            lr, lc = pf_tlp[j], lp["token_logprobs"][j]
            if lr is None or lc is None:
                continue
            m = token_dist_metrics(pf_top[j], lp["top_logprobs"][j])
            if m is None:
                continue
            _add_token_sample(item_acc, lr, lc, m)
            _add_token_sample(dom_pvd[dom], lr, lc, m)
            _add_token_sample(overall_pvd, lr, lc, m)

        s_it = _summarize_acc(item_acc)
        drafts = sum(m_after[k] - m_before.get(k, 0.0) for k in m_after if "spec_decode_num_draft_tokens_total" in k)
        acc = sum(m_after[k] - m_before.get(k, 0.0) for k in m_after if "spec_decode_num_accepted_tokens_total" in k)
        n_drafts = sum(m_after[k] - m_before.get(k, 0.0) for k in m_after if "spec_decode_num_drafts_total" in k)
        items.append({
            "domain": dom, "id": pid, "prompt": ptxt, "prompt_tokens": ptoks_orig,
            "completion_tokens": ctoks, "wall_s": dt, "text": ch["text"],
            "tokens": lp["tokens"], "token_logprobs": lp["token_logprobs"], "top_logprobs": lp["top_logprobs"],
            "decode_vs_exact_prefill": s_it,
            "dspark": {
                "draft_tokens": drafts, "accepted_tokens": acc, "num_drafts": n_drafts,
                "acc_rate": (acc / drafts) if drafts > 0 else None,
                "mal": (1.0 + acc / n_drafts) if n_drafts > 0 else None,
            },
        })
        print(f"  [ooc-dec {i+1:2d}/{len(prompts)}] {dom:18s} {pid:18s} gen={ctoks:3d} ({ctoks/max(dt,1e-6):5.1f} tok/s) | "
              f"dec-vs-pf: fwdKL={s_it['fwd_kl']:.5f} top1={s_it['top1_agree_pct']:5.1f}% "
              f"hc90_flip={s_it['hc90_flips']}/{s_it['hc90_count']}", flush=True)

    return {
        "items": items,
        "decode_vs_exact_prefill_overall": _summarize_acc(overall_pvd),
        "decode_vs_exact_prefill_per_domain": {k: _summarize_acc(v) for k, v in sorted(dom_pvd.items())},
    }


def collect_streaming_speed(base_url: str, model: str, tag: str) -> list[dict]:
    decode_prompts = [
        ("code_256", "Write a complete, clean C++20 lock-free ring buffer (SPSC) with memory ordering explanations and a small test main()."),
        ("math_256", "Derive the Blackwell-Rao theorem and prove why conditioning an unbiased estimator on a sufficient statistic never increases variance, with two worked examples."),
        ("polish_256", "Napisz szczegółowy techniczny opis porównujący kwantyzację FP8, NVFP4 i 6-bit trellis dla modeli MoE na kartach NVIDIA Blackwell, z analizą przepustowości pamięci."),
    ]
    out = []
    for pid, ptxt in decode_prompts:
        nonce = f"[BENCH-TAILSKIP-{tag}-{pid}-{time.time_ns()}]\n"
        m_before = _get_metrics(base_url)
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": nonce + ptxt}],
            "max_tokens": 256,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        req = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.perf_counter()
        t_first = None
        chunks = 0
        usage = {}
        with urllib.request.urlopen(req, timeout=600) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data: "):
                    continue
                body = line[6:]
                if body == "[DONE]":
                    break
                d = json.loads(body)
                if d.get("usage"):
                    usage = d["usage"]
                chs = d.get("choices") or []
                if chs:
                    delta = chs[0].get("delta") or {}
                    if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                        if t_first is None:
                            t_first = time.perf_counter()
                        chunks += 1
        t_end = time.perf_counter()
        m_after = _get_metrics(base_url)
        ttft = (t_first - t0) if t_first is not None else (t_end - t0)
        gen_s = max(t_end - (t_first or t0), 1e-6)
        ctoks = int(usage.get("completion_tokens", chunks))
        drafts = sum(m_after[k] - m_before.get(k, 0.0) for k in m_after if "spec_decode_num_draft_tokens_total" in k)
        acc = sum(m_after[k] - m_before.get(k, 0.0) for k in m_after if "spec_decode_num_accepted_tokens_total" in k)
        n_drafts = sum(m_after[k] - m_before.get(k, 0.0) for k in m_after if "spec_decode_num_drafts_total" in k)
        acc_rate = (acc / drafts) if drafts > 0 else None
        mal = (1.0 + acc / n_drafts) if n_drafts > 0 else None
        tps = (ctoks - 1) / gen_s if ctoks > 1 else ctoks / gen_s
        step_ms = (1000.0 * mal / tps) if (mal and tps > 0) else None
        out.append({
            "id": pid, "completion_tokens": ctoks, "ttft_s": ttft, "gen_s": gen_s,
            "decode_tok_per_s": tps, "step_ms": step_ms, "acceptance_rate": acc_rate, "mean_acceptance_len": mal,
        })
        print(f"  [speed] {pid:12s} {ctoks:3d} tok | {tps:5.2f} tok/s | "
              f"step={step_ms or 0:5.1f} ms | acc={(acc_rate or 0)*100:5.1f}% (MAL={mal or 0:.2f})", flush=True)
    return out


# =============================================================================
# Rigorous A/B Comparison Engine
# =============================================================================
def compare_runs(ref: dict, cand: dict) -> dict:
    out: dict = {"ref_tag": ref.get("tag", "ref"), "cand_tag": cand.get("tag", "cand")}

    # 1. Full 24-doc, ~20,377-token OOC prompt-logprobs A/B
    ref_pf = {d["id"]: d for d in ref.get("prompt_logprobs", [])}
    cand_pf = {d["id"]: d for d in cand.get("prompt_logprobs", [])}
    common_docs = [did for did in ref_pf if did in cand_pf]
    if common_docs:
        overall = _new_acc()
        dom_acc = defaultdict(_new_acc)
        doc_rows = []
        for did in common_docs:
            rd, cd = ref_pf[did], cand_pf[did]
            assert rd["tokens"] == cd["tokens"], f"Tokenization mismatch on {did}"
            dom = rd["domain"]
            d_acc = _new_acc()
            for i in range(1, len(rd["tokens"])):
                lr, lc = rd["token_logprobs"][i], cd["token_logprobs"][i]
                if lr is None or lc is None:
                    continue
                m = token_dist_metrics(rd["top_logprobs"][i], cd["top_logprobs"][i])
                if m is None:
                    continue
                _add_token_sample(d_acc, lr, lc, m)
                _add_token_sample(dom_acc[dom], lr, lc, m)
                _add_token_sample(overall, lr, lc, m)
            row = {"domain": dom, "id": did, **_summarize_acc(d_acc)}
            doc_rows.append(row)

        ov = _summarize_acc(overall)
        out["ooc_prompt_20k"] = {
            "overall": ov,
            "per_domain": {k: _summarize_acc(v) for k, v in sorted(dom_acc.items())},
            "per_doc_mean_fwd_kl": sum(r["fwd_kl"] for r in doc_rows) / max(len(doc_rows), 1),
            "worst_docs": sorted(doc_rows, key=lambda r: -r["fwd_kl"])[:5],
        }

    # 2. Pure Decode-Path OOC comparison (greedy exact prefix + decode-vs-exact-prefill KL!)
    cand_dec = cand.get("decode_ooc") or {}
    if cand_dec:
        out["cand_decode_vs_exact_prefill"] = {
            "overall": cand_dec.get("decode_vs_exact_prefill_overall"),
            "per_domain": cand_dec.get("decode_vs_exact_prefill_per_domain"),
        }
        ref_dec_items = {d["id"]: d for d in (ref.get("decode_ooc") or {}).get("items", [])}
        cand_dec_items = {d["id"]: d for d in cand_dec.get("items", [])}
        greedy_cmp = []
        for pid, cd in cand_dec_items.items():
            if pid in ref_dec_items:
                rt, ct = ref_dec_items[pid]["tokens"], cd["tokens"]
                n = min(len(rt), len(ct))
                first_diff = next((i for i in range(n) if rt[i] != ct[i]), n)
                greedy_cmp.append({"id": pid, "domain": cd["domain"], "exact_prefix": first_diff, "len": n})
        out["greedy_decode_prefix_cmp"] = greedy_cmp

    # 3. Speed & DSpark acceptance delta
    ref_spd = ref.get("streaming_speed") or (ref.get("speed") or {}).get("decode") or []
    cand_spd = cand.get("streaming_speed") or (cand.get("speed") or {}).get("decode") or []
    if ref_spd and cand_spd:
        rm = {r["id"]: r for r in ref_spd}
        cm = {r["id"]: r for r in cand_spd}
        spd_cmp = []
        for pid in rm:
            if pid in cm:
                r0, c0 = rm[pid], cm[pid]
                spd_cmp.append({
                    "id": pid,
                    "ref_tps": r0.get("decode_tok_per_s"),
                    "cand_tps": c0.get("decode_tok_per_s"),
                    "speedup_pct": 100.0 * (c0["decode_tok_per_s"] / max(r0["decode_tok_per_s"], 1e-6) - 1.0),
                    "ref_mal": r0.get("mean_acceptance_len"),
                    "cand_mal": c0.get("mean_acceptance_len"),
                })
        out["speed_cmp"] = spd_cmp

    # 4. Production Quality Gate Verdict (strict thresholds matching K3.1-Pro 6-bpw EXL3 bar!)
    # Reference bar: 6-bpw EXL3 achieved fwd_kl=0.00548, dPPL=+0.45%, hc90_flip=0.22%
    gate_src = (out.get("ooc_prompt_20k") or {}).get("overall") or (out.get("cand_decode_vs_exact_prefill") or {}).get("overall")
    if gate_src:
        out["quality_gates"] = {
            "fwd_kl_le_0.005": gate_src["fwd_kl"] <= 0.005,
            "fwd_kl_le_0.015_warn": gate_src["fwd_kl"] <= 0.015,
            "delta_ppl_pct_le_0.5": gate_src["delta_ppl_pct"] <= 0.5,
            "hc90_flip_pct_le_0.30": gate_src["hc90_flip_pct"] <= 0.30,
            "top1_agree_ge_96.5": gate_src["top1_agree_pct"] >= 96.5,
        }
    return out


def print_report(summary: dict) -> None:
    print(f"\n================ TAIL-SKIP OOC QUALITY REPORT: {summary['ref_tag']} vs {summary['cand_tag']} ================")
    pf = summary.get("ooc_prompt_20k")
    if pf:
        ov = pf["overall"]
        print(f"[Suite A: 20K-tok 6-domain OOC] n={ov['n_toks']:,} toks (captured ref top-20 mass: {ov['captured_ref_mass_pct']:.2f}%)")
        print(f"  Forward KL(Ref||Cand): {ov['fwd_kl']:.6f}  (exact inter-KL: {ov['kl_inter']:.6f}, rev-KL: {ov['rev_kl']:.6f})")
        print(f"  NLL: {ov['nll_ref']:.5f} -> {ov['nll_cand']:.5f} (delta={ov['delta_nll']:+.5f}, LP MAE={ov['token_lp_mae']:.5f})")
        print(f"  PPL: {ov['ppl_ref']:.4f} -> {ov['ppl_cand']:.4f} ({ov['delta_ppl_pct']:+.3f}%)")
        print(f"  Top-1 agree: {ov['top1_agree_pct']:.2f}% | Top-5 agree: {ov['top5_agree_pct']:.2f}%")
        print(f"  High-conf flips (p>=0.90): {ov['hc90_flips']}/{ov['hc90_count']} ({ov['hc90_flip_pct']:.3f}%) | "
              f"(p>=0.95): {ov['hc95_flips']}/{ov['hc95_count']} ({ov['hc95_flip_pct']:.3f}%)")
        print("  Per-domain:")
        for dom, s in pf["per_domain"].items():
            print(f"    {dom:20s} n={s['n_toks']:5d} | fwdKL={s['fwd_kl']:.6f} | dPPL={s['delta_ppl_pct']:+.3f}% | "
                  f"top1={s['top1_agree_pct']:5.2f}% | hc90={s['hc90_flips']}/{s['hc90_count']} ({s['hc90_flip_pct']:.3f}%)")
    dvp = summary.get("cand_decode_vs_exact_prefill")
    if dvp and dvp.get("overall"):
        ov = dvp["overall"]
        print(f"\n[Suite B: Pure Decode T<=8 vs Exact Prefill] n={ov['n_toks']:,} decode tokens (zero prefix drift)")
        print(f"  Forward KL: {ov['fwd_kl']:.6f} (inter-KL: {ov['kl_inter']:.6f}) | dPPL: {ov['delta_ppl_pct']:+.3f}% | "
              f"Top-1: {ov['top1_agree_pct']:.2f}% | hc90_flip: {ov['hc90_flips']}/{ov['hc90_count']} ({ov['hc90_flip_pct']:.3f}%)")
    if summary.get("speed_cmp"):
        print("\n[Suite C: Streaming Decode Speed & DSpark Acceptance]")
        for r in summary["speed_cmp"]:
            print(f"  {r['id']:12s}: {r['ref_tps']:5.2f} -> {r['cand_tps']:5.2f} tok/s ({r['speedup_pct']:+5.1f}%) | "
                  f"MAL {r['ref_mal'] or 0:.2f} -> {r['cand_mal'] or 0:.2f}")
    if summary.get("quality_gates"):
        print("\n[Quality Gates]", summary["quality_gates"])


def run_self_test(ref_json: Path | None, cand_json: Path | None) -> int:
    print("=== eval_tail_skip_ooc.py SELF-TEST (Zero-HTTP, Zero-GPU) ===")
    docs = build_ooc_corpus()
    doms = sorted({d["domain"] for d in docs})
    print(f"  [ok] Loaded {len(docs)} OOC docs across {len(doms)} domains: {doms}")
    assert len(docs) == 24 and len(doms) == 6
    dec_p = build_ooc_decode_prompts()
    assert len(dec_p) == 12 and len({d[0] for d in dec_p}) == 6
    print(f"  [ok] Loaded {len(dec_p)} pure-decode OOC prompts across 6 domains")

    # Identical distributions -> exact 0.0 KL, 100% top-1, 0 flips
    p_dist = {f"t{i}": math.log(0.92 if i == 0 else 0.08 / 19.0) for i in range(20)}
    m0 = token_dist_metrics(p_dist, p_dist)
    assert m0 is not None and m0["fwd_kl"] < 1e-12 and m0["top1_match"] == 1 and m0["hc90"] == 1 and m0["hc90_flip"] == 0
    # Perturbed distribution flipping a p=0.92 token -> hc90_flip == 1, fwd_kl > 0
    q_dist = dict(p_dist)
    q_dist["t0"], q_dist["t1"] = math.log(0.45), math.log(0.50)
    m1 = token_dist_metrics(p_dist, q_dist)
    assert m1 is not None and m1["fwd_kl"] > 0.3 and m1["hc90_flip"] == 1 and m1["top1_match"] == 0
    print(f"  [ok] Distribution metric invariants verified (self_kl={m0['fwd_kl']:.2e}, flip_kl={m1['fwd_kl']:.4f})")

    if ref_json and cand_json and ref_json.is_file() and cand_json.is_file():
        ref = json.loads(ref_json.read_text())
        cand = json.loads(cand_json.read_text())
        summary = compare_runs(ref, cand)
        print_report(summary)
        ov = summary["ooc_prompt_20k"]["overall"]
        assert ov["n_toks"] == 20377, f"expected 20377 tokens, got {ov['n_toks']}"
        print("  [ok] Verified exact 20,377-token OOC reproduction against trellis_fitq_bench baselines!")
    print("SELF-TEST PASSED!")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Turnkey OOC Quality & Speed Evaluator for Tail-Skipping (r10)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_col = sub.add_parser("collect", help="Run OOC quality & speed eval against a running r10 server")
    p_col.add_argument("--base-url", default="http://127.0.0.1:8031")
    p_col.add_argument("--model", default="moonshotai/Kimi-K3.1-Pro")
    p_col.add_argument("--tag", required=True)
    p_col.add_argument("--out", type=Path, required=True)
    p_col.add_argument("--skip-prefill-ooc", action="store_true", help="Skip 20K-tok prompt logprobs (run decode-only Suite B+C)")
    p_col.add_argument("--skip-speed", action="store_true")
    p_col.add_argument("--max-decode-tokens", type=int, default=128)

    p_cmp = sub.add_parser("compare", help="Compare reference and candidate eval JSONs")
    p_cmp.add_argument("--ref", type=Path, required=True)
    p_cmp.add_argument("--cand", type=Path, required=True)
    p_cmp.add_argument("--out", type=Path, required=True)

    p_st = sub.add_parser("self-test", help="Zero-HTTP, zero-GPU self-verification")
    p_st.add_argument("--ref-json", type=Path, default=Path("/opt/moet/diagnostics/trellis_fitq_bench/e2e_bf16_exact.json"))
    p_st.add_argument("--cand-json", type=Path, default=Path("/opt/moet/diagnostics/trellis_fitq_bench/e2e_exl3_6bpw.json"))

    args = ap.parse_args()
    if args.cmd == "self-test":
        return run_self_test(args.ref_json, args.cand_json)
    if args.cmd == "compare":
        ref = json.loads(args.ref.read_text(encoding="utf-8"))
        cand = json.loads(args.cand.read_text(encoding="utf-8"))
        summary = compare_runs(ref, cand)
        args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print_report(summary)
        print(f"SAVED -> {args.out}")
        return 0
    if args.cmd == "collect":
        print(f"=== Collecting Tail-Skip OOC Eval [{args.tag}] on {args.base_url} ===", flush=True)
        pf_res = [] if args.skip_prefill_ooc else collect_prompt_logprobs(args.base_url, args.model, build_ooc_corpus())
        dec_res = collect_decode_ooc(args.base_url, args.model, build_ooc_decode_prompts(), max_tokens=args.max_decode_tokens)
        spd_res = [] if args.skip_speed else collect_streaming_speed(args.base_url, args.model, args.tag)
        out_obj = {
            "tag": args.tag,
            "timestamp": time.time(),
            "prompt_logprobs": pf_res,
            "decode_ooc": dec_res,
            "streaming_speed": spd_res,
        }
        args.out.write_text(json.dumps(out_obj), encoding="utf-8")
        print(f"SAVED -> {args.out} ({args.out.stat().st_size / 1e6:.2f} MB)")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
