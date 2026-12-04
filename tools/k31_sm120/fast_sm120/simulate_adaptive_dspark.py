#!/usr/bin/env python3
"""Analytical + Monte Carlo throughput simulator for Kimi-K3.1-Pro + DSpark Adaptive Speculation.

Grounded in live `r9` (`vllm-moet-sm120:k31-hybrid-r9`) telemetry:
  - Baseline static `SPEC_TOKENS=2` (`T_verify=3`):
      * `MAL = 2.07` (`pos0 = 65.6%`, `pos1 = 41.1%` -> conditional `p0 = 0.656`, `p1 = 0.627`)
      * `T_step = 54.1 ms` (`base GPU ~30.5 ms` = `26.0 ms target verify + 4.5 ms draft`,
        `cpu_tier ~23.6 ms @ T=3` scaling `~T^0.82`)
      * Throughput: `2.07 / 0.0541 = 38.26 tok/s` (~`38.4 tok/s` live `opencode`)
  - Extra verify token marginal cost: `~+6.2..6.8 ms/token` (dominated by CPU-tier missing experts).

Simulates static `k in {1, 2, 3, 4, 6}` vs Adaptive `confidence_head` (`cost_optimal`, `survival`,
`marginal`) + Suffix-Automaton Overlay across:
  1. Hard Reasoning (`mean p = 0.55`, heterogeneous step difficulty)
  2. Mixed `opencode` (`mean p = 0.68`, realistic 3-regime mixture: reasoning + syntax + edits)
  3. Code-Edit / Refactor (`mean p = 0.85` + suffix hits at 35% of steps)
  4. Stacking sensitivity with Tracks 2-5 (`r10` projected step costs -> 50-65+ tok/s path!)

Usage: python3 simulate_adaptive_dspark.py [--steps 20000] [--seed 42] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from k31_adaptive_dspark import (  # noqa: E402
    AdaptiveSpecConfig,
    build_default_step_cost_ms,
    select_adaptive_k,
    suffix_confidence_vector,
)


def step_cost_table(
    base_gpu_ms: float = 26.0,
    draft_ms_k2: float = 4.5,
    draft_ms_per_extra_k: float = 0.15,
    gpu_per_tok_ms: float = 0.55,
    cpu_t3_ms: float = 23.6,
    cpu_alpha: float = 0.82,
    k_draft_fixed: int | None = None,
    max_k: int = 6,
    adaptive_overhead_ms: float = 0.18,
) -> np.ndarray:
    """Exact step latency model in ms for `k in [0..max_k]` (`T_verify = 1 + k`).

    When `k_draft_fixed` is None (static k), DSpark drafts `k` tokens.
    When `k_draft_fixed = 6` (adaptive k), DSpark always drafts `6` tokens in 1 CUDA graph
    (+0.18 ms fresh sync/suffix CPU overhead), while target verify + cpu_tier run at `T = 1 + k`.
    """
    costs = np.zeros(max_k + 1, dtype=np.float64)
    for k in range(max_k + 1):
        t_verify = 1 + k
        kd = k if k_draft_fixed is None else k_draft_fixed
        draft_ms = draft_ms_k2 + draft_ms_per_extra_k * (kd - 2)
        gpu_verify_ms = base_gpu_ms + gpu_per_tok_ms * (t_verify - 3)
        cpu_ms = cpu_t3_ms * ((t_verify / 3.0) ** cpu_alpha)
        extra = adaptive_overhead_ms if k_draft_fixed is not None else 0.0
        costs[k] = gpu_verify_ms + draft_ms + cpu_ms + extra
    return costs


def analytical_static_eval(
    p_cond: float,
    costs_static: np.ndarray,
    k_list: list[int] = [1, 2, 3, 4, 6],
    pos_decay: float = 0.96,
) -> dict[int, dict[str, float]]:
    """Closed-form expected MAL, step time, and tok/s for constant conditional `p_cond`."""
    out: dict[int, dict[str, float]] = {}
    for k in k_list:
        probs = np.array([min(0.995, p_cond * (pos_decay ** j)) for j in range(k)])
        surv = np.cumprod(probs)
        mal = float(1.0 + np.sum(surv))
        t_ms = float(costs_static[k])
        out[k] = {
            "mal": mal,
            "t_ms": t_ms,
            "tok_s": mal / (t_ms / 1000.0),
            "acc_rate": float(np.sum(surv) / k),
        }
    return out


def sample_workload_steps(
    workload: str, n_steps: int, max_k: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate `(true_p, pred_p, suffix_len)` arrays of shape `(n_steps, max_k)`.

    Models realistic step-to-step difficulty heterogeneity (Beta/mixture regimes),
    mild position decay across `j=0..5`, realistic `confidence_head` calibration noise
    (Gaussian logit noise `sigma=0.35`, ~AUROC 0.88-0.91 matching trained DSpark heads),
    and `opencode` suffix-automaton exact matches.
    """
    pos_decay = np.array([0.965 ** j for j in range(max_k)], dtype=np.float64)

    if workload == "reasoning":
        # Hard reasoning: mean conditional p ~ 0.55 (mixture of hard 0.38, mid 0.58, easy 0.78)
        reg = rng.choice([0, 1, 2], size=n_steps, p=[0.42, 0.43, 0.15])
        base_p = np.where(
            reg == 0,
            rng.beta(3.8, 6.2, size=n_steps),   # mean 0.38
            np.where(
                reg == 1,
                rng.beta(5.8, 4.2, size=n_steps),  # mean 0.58
                rng.beta(7.8, 2.2, size=n_steps),  # mean 0.78
            ),
        )
        suffix_prob = 0.04
        suffix_mean_len = 4.0
    elif workload == "mixed_opencode":
        # Live opencode: mean conditional p ~ 0.68 across 3 realistic coding/agent regimes
        # - 35% hard reasoning/planning (mean ~0.46)
        # - 40% structured code/tool-calls (mean ~0.72)
        # - 25% boilerplate/imports/edits (mean ~0.91)
        reg = rng.choice([0, 1, 2], size=n_steps, p=[0.35, 0.40, 0.25])
        base_p = np.where(
            reg == 0,
            rng.beta(4.6, 5.4, size=n_steps),   # mean 0.46
            np.where(
                reg == 1,
                rng.beta(7.2, 2.8, size=n_steps),  # mean 0.72
                rng.beta(13.6, 1.4, size=n_steps), # mean 0.91
            ),
        )
        suffix_prob = 0.18
        suffix_mean_len = 5.2
    elif workload == "code_edit_refactor":
        # Heavy code-edit / refactoring in opencode: mean p ~ 0.85 + frequent suffix hits (42%)
        reg = rng.choice([0, 1, 2], size=n_steps, p=[0.12, 0.33, 0.55])
        base_p = np.where(
            reg == 0,
            rng.beta(5.5, 4.5, size=n_steps),   # mean 0.55
            np.where(
                reg == 1,
                rng.beta(8.0, 2.0, size=n_steps),  # mean 0.80
                rng.beta(18.8, 1.2, size=n_steps), # mean 0.94
            ),
        )
        suffix_prob = 0.42
        suffix_mean_len = 6.0
    else:
        raise ValueError(workload)

    true_p = np.clip(base_p[:, None] * pos_decay[None, :], 0.02, 0.995)

    # Confidence head prediction = noisy calibrated estimate of true_p (logit noise sigma=0.35)
    true_logits = np.log(true_p / (1.0 - true_p))
    pred_logits = true_logits + rng.normal(0.0, 0.35, size=true_p.shape)
    pred_p = 1.0 / (1.0 + np.exp(-np.clip(pred_logits, -20.0, 20.0)))

    # Suffix matches: when a >=4-token exact match hits, continuation matches target with ~96% per-tok prob
    has_suffix = rng.random(size=n_steps) < suffix_prob
    s_len_raw = np.clip(
        rng.poisson(lam=max(1.0, suffix_mean_len - 2.0), size=n_steps) + 2,
        1,
        max_k,
    )
    suffix_len = np.where(has_suffix, s_len_raw, 0)
    return true_p, pred_p, suffix_len


def run_monte_carlo(
    workload: str,
    n_steps: int,
    rng: np.random.Generator,
    *,
    base_gpu_ms: float = 26.0,
    draft_ms_k2: float = 4.5,
    draft_ms_per_extra_k: float = 0.15,
    gpu_per_tok_ms: float = 0.55,
    cpu_t3_ms: float = 23.6,
    cpu_alpha: float = 0.82,
    fused_markov_save_ms: float = 0.60,
    fused_prep_reject_save_ms: float = 0.15,
) -> dict[str, dict[str, float]]:
    max_k = 6
    true_p, pred_p, suffix_len = sample_workload_steps(workload, n_steps, max_k, rng)

    # Pre-draw uniform random outcomes for paired variance reduction across all strategies!
    u_base = rng.random(size=(n_steps, max_k))
    u_suffix = rng.random(size=(n_steps, max_k))

    # True acceptance outcomes without suffix vs with suffix overlay (suffix hits accept at ~96.5%/tok)
    acc_no_suf = u_base < true_p
    suf_p = np.array([0.975 * (0.99 ** j) for j in range(max_k)], dtype=np.float64)
    suf_mask = np.arange(max_k)[None, :] < suffix_len[:, None]
    eff_p_with_suf = np.where(suf_mask, np.maximum(true_p, suf_p[None, :]), true_p)
    acc_with_suf = np.where(suf_mask, u_suffix < eff_p_with_suf, acc_no_suf)

    # First-rejection accepted prefix length for every (step, k)
    def prefix_accepted(acc_mat: np.ndarray, k_arr: np.ndarray) -> np.ndarray:
        # acc_mat: [n_steps, max_k] bool; k_arr: [n_steps] int in [1..max_k]
        cum_ok = np.cumprod(acc_mat.astype(np.int32), axis=1)
        pos_mask = np.arange(max_k)[None, :] < k_arr[:, None]
        return np.sum(cum_ok * pos_mask, axis=1)

    costs_static = step_cost_table(
        base_gpu_ms=base_gpu_ms,
        draft_ms_k2=draft_ms_k2,
        draft_ms_per_extra_k=draft_ms_per_extra_k,
        gpu_per_tok_ms=gpu_per_tok_ms,
        cpu_t3_ms=cpu_t3_ms,
        cpu_alpha=cpu_alpha,
        k_draft_fixed=None,
        max_k=max_k,
    )
    # Adaptive with FusedMarkov + FusedPrepReject saves draft/overhead at k_max=6
    costs_adapt = step_cost_table(
        base_gpu_ms=base_gpu_ms - fused_prep_reject_save_ms,
        draft_ms_k2=max(2.0, draft_ms_k2 - fused_markov_save_ms * 0.35),
        draft_ms_per_extra_k=max(0.05, draft_ms_per_extra_k - fused_markov_save_ms * 0.16),
        gpu_per_tok_ms=gpu_per_tok_ms,
        cpu_t3_ms=cpu_t3_ms,
        cpu_alpha=cpu_alpha,
        k_draft_fixed=max_k,
        max_k=max_k,
        adaptive_overhead_ms=0.18,
    )

    results: dict[str, dict[str, float]] = {}

    def summarize(name: str, k_arr: np.ndarray, acc_mat: np.ndarray, cost_tbl: np.ndarray) -> None:
        accepted = prefix_accepted(acc_mat, k_arr)
        mal = float(np.mean(1.0 + accepted))
        t_ms = float(np.mean(cost_tbl[k_arr]))
        tok_s = float(np.sum(1.0 + accepted) / (np.sum(cost_tbl[k_arr]) / 1000.0))
        avg_k = float(np.mean(k_arr))
        acc_rate = float(np.sum(accepted) / np.sum(k_arr))
        hist = {k: round(float(np.mean(k_arr == k) * 100.0), 1) for k in range(1, max_k + 1)}
        results[name] = {
            "avg_k": avg_k,
            "mal": mal,
            "t_ms": t_ms,
            "tok_s": tok_s,
            "acc_rate": acc_rate,
            "k_pct": hist,
        }

    # Static baselines k=1,2,3,4,6
    for k in (1, 2, 3, 4, 6):
        summarize(f"static_k{k}", np.full(n_steps, k, dtype=np.int32), acc_no_suf, costs_static)

    # Adaptive policies (confidence_head only, and confidence_head + suffix overlay)
    for label, policy, min_k, thresh, use_suf in [
        ("adapt_surv055_min2", "survival", 2, 0.55, False),
        ("adapt_marg055_min2", "marginal", 2, 0.55, False),
        ("adapt_costopt_min2", "cost_optimal", 2, 0.55, False),
        ("adapt_costopt_min1", "cost_optimal", 1, 0.55, False),
        ("adapt_costopt_min2_suffix", "cost_optimal", 2, 0.55, True),
        ("adapt_costopt_min1_suffix", "cost_optimal", 1, 0.55, True),
        ("adapt_marg055_min1_suffix", "marginal", 1, 0.55, True),
    ]:
        cfg = AdaptiveSpecConfig(
            enabled=True,
            suffix_enabled=use_suf,
            min_k=min_k,
            max_k=max_k,
            conf_thresh=thresh,
            policy=policy,
            base_gpu_ms=base_gpu_ms - fused_prep_reject_save_ms,
            draft_ms=max(2.0, draft_ms_k2 - fused_markov_save_ms * 0.35),
            gpu_per_tok_ms=gpu_per_tok_ms,
            cpu_t3_ms=cpu_t3_ms,
            cpu_alpha=cpu_alpha,
        )
        k_arr = np.empty(n_steps, dtype=np.int32)
        for s in range(n_steps):
            c = pred_p[s].copy()
            if use_suf and suffix_len[s] > 0:
                sl = int(suffix_len[s])
                sc = suffix_confidence_vector(match_len=8, num_tokens=sl)
                c[:sl] = np.maximum(c[:sl], sc)
            k_arr[s] = select_adaptive_k(c, cfg, costs_adapt)
        summarize(label, k_arr, acc_with_suf if use_suf else acc_no_suf, costs_adapt)

    # Oracle upper bound (knows true_p + suffix with 0 noise)
    k_oracle = np.empty(n_steps, dtype=np.int32)
    cfg_or = AdaptiveSpecConfig(enabled=True, min_k=1, max_k=max_k, policy="cost_optimal")
    for s in range(n_steps):
        k_oracle[s] = select_adaptive_k(eff_p_with_suf[s], cfg_or, costs_adapt)
    summarize("oracle_min1_suffix", k_oracle, acc_with_suf, costs_adapt)

    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--json", type=str, default="")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    all_out: dict[str, object] = {}

    # 1. Exact r9 live calibration check
    costs_r9 = step_cost_table()
    print("=== r9 Calibrated Step Cost Curve (static k, T_verify = 1 + k) ===")
    for k in range(1, 7):
        t = 1 + k
        cpu = 23.6 * ((t / 3.0) ** 0.82)
        print(f"  k={k} (T={t}): total={costs_r9[k]:.2f} ms (cpu_tier={cpu:.2f} ms, gpu+draft={costs_r9[k]-cpu:.2f} ms)")

    # 2. Analytical constant-p table
    print("\n=== Analytical Constant-p Static Sweep (r9 baseline) ===")
    anal: dict[str, object] = {}
    for name, p in [("reasoning_p055", 0.55), ("mixed_p068", 0.68), ("code_edit_p085", 0.85)]:
        res = analytical_static_eval(p, costs_r9)
        anal[name] = res
        row = " | ".join(f"k={k}: MAL={v['mal']:.2f} {v['tok_s']:.1f} tok/s" for k, v in res.items())
        print(f"  {name:16s}: {row}")
    all_out["analytical_r9"] = anal

    # 3. Monte Carlo heterogeneous workloads on r9 hardware baseline
    print(f"\n=== Monte Carlo Simulation ({args.steps} steps/workload, r9 baseline) ===")
    mc_r9: dict[str, object] = {}
    for wl in ("reasoning", "mixed_opencode", "code_edit_refactor"):
        res = run_monte_carlo(wl, args.steps, rng)
        mc_r9[wl] = res
        base_tps = res["static_k2"]["tok_s"]
        print(f"\n--- Workload: {wl} (baseline static_k2 = {base_tps:.2f} tok/s) ---")
        print(f"  {'Strategy':28s} | {'avg_k':>5s} | {'MAL':>5s} | {'T_ms':>6s} | {'tok/s':>6s} | {'vs k=2':>8s} | k histogram (%)")
        for strat, v in res.items():
            delta = (v["tok_s"] / base_tps - 1.0) * 100.0
            h_str = " ".join(f"{k}:{p:.0f}%" for k, p in v["k_pct"].items() if p >= 1.0)
            print(
                f"  {strat:28s} | {v['avg_k']:5.2f} | {v['mal']:5.2f} | "
                f"{v['t_ms']:6.2f} | {v['tok_s']:6.2f} | {delta:+7.1f}% | {h_str}"
            )
    all_out["mc_r9"] = mc_r9

    # 4. Stacking projection with Tracks 2-5 (50+ tok/s blitz synergy!)
    # Suppose Tracks 2-5 reduce cpu_t3_ms 23.6 -> 15.0 ms (more resident slots + AVX/NUMA)
    # and base_gpu_ms 26.0 -> 21.5 ms (CUDA/EXL3/KDA/AR optimizations) => T_step(k=2) = 41.0 ms
    print("\n=== 50+ tok/s Blitz Synergy (r10 Projected: base_gpu=21.5 ms, cpu_t3=15.0 ms) ===")
    mc_r10: dict[str, object] = {}
    for wl in ("reasoning", "mixed_opencode", "code_edit_refactor"):
        res = run_monte_carlo(
            wl,
            args.steps,
            rng,
            base_gpu_ms=21.5,
            draft_ms_k2=4.2,
            cpu_t3_ms=15.0,
            cpu_alpha=0.80,
        )
        mc_r10[wl] = res
        print(
            f"  {wl:18s}: static_k2={res['static_k2']['tok_s']:.1f} tok/s -> "
            f"adapt_costopt_min1_suffix={res['adapt_costopt_min1_suffix']['tok_s']:.1f} tok/s "
            f"(MAL={res['adapt_costopt_min1_suffix']['mal']:.2f}, T={res['adapt_costopt_min1_suffix']['t_ms']:.1f} ms, "
            f"avg_k={res['adapt_costopt_min1_suffix']['avg_k']:.2f})"
        )
    all_out["mc_r10_synergy"] = mc_r10

    if args.json:
        Path(args.json).write_text(json.dumps(all_out, indent=2))
        print(f"\nSaved simulation results to {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
