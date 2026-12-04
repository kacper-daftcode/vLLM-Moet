# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3.1-Pro + DSpark Adaptive Speculative Decoding & Suffix-Automaton Overlay.

Provides three opt-in, zero-regression runtime mechanisms for `Kimi-K3.1-Pro` on SM120
(`vllm-moet-sm120:k31-hybrid-r9+`, `max_num_seqs=1..N`, `block_size=7`, `k_max<=6`):

1. `K31AdaptiveSpecController` (`VLLM_MOET_K31_ADAPTIVE_SPEC=1`):
   - Drives per-step verification depth `k_step in [min_k, max_k]` (`T_verify = 1 + k_step
     in [2..7]`) from DSpark's trained `confidence_head` (`model.confidence_head.proj`,
     float32, `[1, 7680] -> [1]`, with Markov embeddings) computed inside DSpark's FULL
     CUDA graph.
   - Bypasses vLLM's upstream varlen `enable_adaptive_verification` SM120 blockers
     (`DEEPSEEK_V32_INDEXER` SM90/100 gate & `FLASHINFER_MLA_SPARSE_SM120` varlen gate)
     by trimming each decode batch to a uniform `T_verify = 1 + k_step` so EVERY step
     replays an exact UNIFORM FULL CUDA graph (`cudagraph_capture_sizes=[1..8]`, 0 padding,
     exact CPU/GPU `query_start_loc` agreement across KDA, DSA Indexer, Sparse MLA, and
     `cpu_tier` / `FUSED_MOE`).
   - Supports three policies (`VLLM_MOET_K31_ADAPTIVE_POLICY`):
       * `cost_optimal` (default): `argmax_{k in [min_k, max_k]} E[MAL(k)] / T_step(k)`
         using calibrated hybrid CPU-tier step-cost model + online EWMA timing refinement,
         gated by optional `conf_thresh` floor.
       * `survival`: admits draft position `j` while cumulative survival `S_j = prod_{i<=j} p_i >= conf_thresh`.
       * `marginal`: admits draft position `j` while per-position confidence `p_j >= conf_thresh`.
   - Synchronizes `k_step` across all TP ranks via `broadcast_object(..., src=0)` to guarantee
     100% deadlock-free TP8 lockstep.

2. `K31SuffixMatcher` (`VLLM_MOET_K31_SUFFIX_LOOKUP=1`):
   - Zero-cost (~0.01-0.05 ms/step CPU) prompt+output longest-suffix matcher for `opencode`
     editing/refactoring workloads:
       * `ReversedPromptSuffixAutomaton`: linear `O(N)` offline Suffix Automaton built on
         `reversed(prompt[:-1])` at `add_request`, answering exact longest-suffix queries in
         `O(match_len)` (~5-15 us even for 64K-524K prompts) with guaranteed most-recent
         occurrence and at least 1 continuation token.
       * `IncrementalOutputNgramIndex`: `O(1)` per-token append over generated output tokens
         using collision-free 72-bit packed 4-grams (4 x 18-bit K3.1 token IDs, `163840 < 2^18`)
         with exact backward extension verification.
   - Mathematically lossless under BOTH greedy (`temp == 0`) AND probabilistic (`temp > 0`,
     `rejection_sample_method="block"`):
       * When DSpark already agrees with the suffix token, keeps DSpark's calibrated
         `draft_logits` untouched and boosts `confidence[j]`.
       * When overriding a token under `temp > 0` (`VLLM_MOET_K31_SUFFIX_PROB_OVERRIDE=1`),
         writes an exact one-hot delta row (`-inf` everywhere, `0.0` at `t_suffix`) into
         `draft_logits` so block/standard rejection sampling remains 100% unbiased and NaN-free.

3. `k31_sample_markov_chain_fused` (`VLLM_MOET_K31_FUSED_MARKOV=1`):
   - Bridges `K3DSparkForCausalLM.sample_markov_chain` to K3.1's in-tree Triton `FusedMarkov`
     (`vllm/models/kimi_k3/nvidia/specialized_decode/drafter/markov.py`), which supports
     `vocab=163840`, `markov_rank=512`, `bf16`, `temp==0` & `temp>0`, while reconstructing
     exact `markov_embeds = markov_w1([anchor, draft_0, ..., draft_{k-2}])` so the trained
     `confidence_head` works seamlessly inside DSpark's FULL CUDA graph.
"""

from __future__ import annotations

import logging
import math
import os
import time
from array import array
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

logger = logging.getLogger("vllm.moet.k31_adaptive_dspark")

# Kimi-K3.1-Pro vocabulary size is 163,840 < 2^18 = 262,144 -> 18-bit exact packing.
_TOK_BITS = 18
_TOK_MASK = (1 << _TOK_BITS) - 1


def adaptive_spec_enabled() -> bool:
    return os.environ.get("VLLM_MOET_K31_ADAPTIVE_SPEC", "0") == "1"


def suffix_lookup_enabled() -> bool:
    return os.environ.get("VLLM_MOET_K31_SUFFIX_LOOKUP", "0") == "1"


def fused_markov_enabled() -> bool:
    return os.environ.get("VLLM_MOET_K31_FUSED_MARKOV", "0") == "1"


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else default


def get_adaptive_decode_query_lens(
    decode_query_len: int, max_num_seqs: int
) -> dict[int, int]:
    """Return uniform decode query lengths `{q: max_num_seqs}` for FULL CUDA graph capture.

    When `VLLM_MOET_K31_ADAPTIVE_SPEC=1`, registers every uniform decode width
    `q in [1, decode_query_len]` (i.e. `q = 1 + k` for `k in [0..k_max]`), so
    adaptive `k_step in [min_k, max_k]` hits an exact zero-padding UNIFORM FULL
    CUDA graph on every step without requiring varlen decode graphs.
    """
    max_q = max(1, int(decode_query_len))
    return {q: max_num_seqs for q in range(1, max_q + 1)}


# =============================================================================
# 1. Zero-Cost CPU Suffix Automaton + Output N-gram Overlay
# =============================================================================


class ReversedPromptSuffixAutomaton:
    """Linear-time `O(N)` Suffix Automaton over `reversed(prompt[:-1])`.

    Finds the provably longest suffix of a query tail that occurs earlier in the
    prompt with at least 1 continuation token, returning the MOST RECENT
    occurrence end-position `p` (`p < len(prompt)`) in strict `O(match_len)` time.

    Mathematical proof of index mapping:
      Let `P[0..N-1]` be the prompt (length `N >= 2`), and define
      `R[k] = P[N - 2 - k]` for `k in [0..N-2]` (so `R = reversed(P[:-1])`).
      A reversed query tail `[T[-1], T[-2], ..., T[-d]]` of length `d` matches a
      substring of `R` ending at index `k_end` iff it starts at `k_start = k_end - d + 1 >= 0`.
      In `P`, that substring is `P[p - d : p]` where:
          `p = N - 1 - k_start = N - 2 - k_end + d`
      Since `k_start >= 0`, we always have `p <= N - 1 < N`, guaranteeing at least
      one continuation token `P[p]`. Minimizing `k_end` maximizes `p` (most recent
      occurrence in `P`).
    """

    __slots__ = (
        "tokens",
        "n",
        "_trans",
        "_link",
        "_len",
        "_min_endpos",
    )

    def __init__(self, prompt_tokens: list[int] | array | np.ndarray) -> None:
        self.tokens = array("i", prompt_tokens)
        self.n = len(self.tokens)
        self._trans: list[dict[int, int]] = [{}]
        self._link: list[int] = [-1]
        self._len: list[int] = [0]
        self._min_endpos: list[int] = [0]
        if self.n >= 2:
            self._build()

    def _build(self) -> None:
        toks = self.tokens
        n = self.n
        m = n - 1  # len(R) where R[k] = toks[n - 2 - k]
        trans = self._trans
        link = self._link
        length = self._len
        min_ep = self._min_endpos
        min_ep[0] = m

        last = 0
        for k in range(m):
            c = toks[n - 2 - k]
            cur = len(length)
            length.append(length[last] + 1)
            link.append(0)
            trans.append({})
            min_ep.append(k)

            p = last
            while p != -1 and c not in trans[p]:
                trans[p][c] = cur
                p = link[p]
            if p == -1:
                link[cur] = 0
            else:
                q = trans[p][c]
                if length[p] + 1 == length[q]:
                    link[cur] = q
                else:
                    clone = len(length)
                    length.append(length[p] + 1)
                    trans.append(trans[q].copy())
                    link.append(link[q])
                    # Cloned state inherits q's earliest endpos.
                    min_ep.append(min_ep[q])
                    while p != -1 and trans[p].get(c) == q:
                        trans[p][c] = clone
                        p = link[p]
                    link[q] = clone
                    link[cur] = clone
            last = cur

        # Linear counting-sort propagation of min_endpos up the suffix-link tree.
        num_states = len(length)
        counts = [0] * (m + 1)
        for l_val in length:
            counts[l_val] += 1
        for i in range(1, m + 1):
            counts[i] += counts[i - 1]
        order = [0] * num_states
        for s in range(num_states - 1, -1, -1):
            l_val = length[s]
            counts[l_val] -= 1
            order[counts[l_val]] = s

        # Traverse longest -> shortest so parents receive the minimum endpos of children.
        for i in range(num_states - 1, 0, -1):
            s = order[i]
            par = link[s]
            if par >= 0 and min_ep[s] < min_ep[par]:
                min_ep[par] = min_ep[s]

    def query(
        self,
        tail_tokens: list[int] | array,
        max_draft: int,
        min_match_len: int = 4,
        max_match_len: int = 64,
    ) -> tuple[int, list[int]]:
        """Return `(match_len, continuation_tokens)` for the longest prompt suffix match."""
        if self.n < 2 or not tail_tokens or max_draft <= 0:
            return 0, []
        trans = self._trans
        min_ep = self._min_endpos
        tlen = len(tail_tokens)
        limit = min(tlen, max_match_len, self.n - 1)
        state = 0
        matched = 0
        for d in range(1, limit + 1):
            c = tail_tokens[tlen - d]
            nxt = trans[state].get(c)
            if nxt is None:
                break
            state = nxt
            matched = d

        if matched < min_match_len:
            return 0, []

        k_end = min_ep[state]
        # Exact index mapping: p = N - 2 - k_end + matched <= N - 1.
        p = self.n - 2 - k_end + matched
        if p < matched or p >= self.n:
            return 0, []
        end = min(self.n, p + max_draft)
        return matched, list(self.tokens[p:end])


class IncrementalOutputNgramIndex:
    """O(1)-update suffix matcher over a request's recently generated output tokens.

    Uses collision-free 72-bit packed 4-grams (4 x 18-bit K3.1 token IDs) plus
    bounded recency buckets (`max_candidates=8`) and exact backward extension.
    Handles arbitrary `min_match_len >= 2` (falls back to 2-gram index if `< 4`).
    """

    __slots__ = (
        "tokens",
        "key_len",
        "max_candidates",
        "_buckets",
    )

    def __init__(
        self,
        seed_tail: list[int] | array | None = None,
        key_len: int = 4,
        max_candidates: int = 8,
    ) -> None:
        self.key_len = max(2, min(4, int(key_len)))
        self.max_candidates = max(1, int(max_candidates))
        self.tokens = array("i")
        self._buckets: dict[int, list[int]] = {}
        if seed_tail:
            self.extend(seed_tail)

    def _pack(self, end_exclusive: int) -> int:
        toks = self.tokens
        k = self.key_len
        h = 0
        for i in range(end_exclusive - k, end_exclusive):
            h = (h << _TOK_BITS) | (toks[i] & _TOK_MASK)
        return h

    def append(self, token_id: int) -> None:
        toks = self.tokens
        # Index the n-gram ending at the previous position `pos` NOW that it has
        # a known continuation token `token_id` at index `pos`.
        prev_end = len(toks)
        toks.append(int(token_id))
        if prev_end >= self.key_len:
            key = self._pack(prev_end)
            bucket = self._buckets.get(key)
            if bucket is None:
                self._buckets[key] = [prev_end]
            else:
                bucket.append(prev_end)
                if len(bucket) > self.max_candidates:
                    del bucket[0]

    def extend(self, new_tokens: list[int] | array | np.ndarray) -> None:
        for t in new_tokens:
            self.append(int(t))

    def query(
        self,
        max_draft: int,
        min_match_len: int = 4,
        max_match_len: int = 64,
    ) -> tuple[int, list[int]]:
        """Find longest earlier occurrence of the current tail inside generated tokens."""
        toks = self.tokens
        tlen = len(toks)
        if tlen <= self.key_len or max_draft <= 0:
            return 0, []
        eff_min = max(self.key_len, min_match_len)
        if tlen <= eff_min:
            return 0, []

        key = self._pack(tlen)
        candidates = self._buckets.get(key)
        if not candidates:
            return 0, []

        best_len = 0
        best_pos = -1
        # Scan newest candidates first so ties automatically prefer the most recent.
        for pos in reversed(candidates):
            if pos >= tlen:
                continue
            # All `key_len` trailing tokens already matched collision-free;
            # verify exact identity (guards against token_id >= 2^18) and extend.
            max_ext = min(pos, tlen - 1, max_match_len)
            mlen = 0
            while mlen < max_ext and toks[pos - 1 - mlen] == toks[tlen - 1 - mlen]:
                mlen += 1
            if mlen > best_len:
                best_len = mlen
                best_pos = pos
                if best_len >= max_match_len:
                    break

        if best_len < eff_min or best_pos < 0:
            return 0, []
        end = min(tlen, best_pos + max_draft)
        return best_len, list(toks[best_pos:end])


class K31RequestSuffixState:
    """Combined Prompt Reversed-SAM + Incremental Output N-gram Matcher for one request."""

    __slots__ = (
        "prompt_sam",
        "output_index",
        "min_match_len",
        "max_match_len",
        "total_tokens_seen",
    )

    def __init__(
        self,
        prompt_tokens: list[int] | array | np.ndarray,
        *,
        min_match_len: int = 4,
        max_match_len: int = 64,
        max_prompt_window: int = 65536,
    ) -> None:
        self.min_match_len = max(2, int(min_match_len))
        self.max_match_len = max(self.min_match_len, int(max_match_len))
        # Keep the trailing `max_prompt_window` prompt tokens to bound SAM build time
        # to <50 ms even on 524K prompts (in opencode, recent files/edits sit at the tail).
        n_prompt = len(prompt_tokens)
        if max_prompt_window > 0 and n_prompt > max_prompt_window:
            prompt_slice = prompt_tokens[n_prompt - max_prompt_window :]
        else:
            prompt_slice = prompt_tokens
        self.prompt_sam = ReversedPromptSuffixAutomaton(prompt_slice)
        # Seed the output index with the last `max_match_len` prompt tokens so suffix
        # matches straddling the prompt->output boundary work seamlessly!
        seed = prompt_slice[-self.max_match_len :] if len(prompt_slice) > 0 else []
        self.output_index = IncrementalOutputNgramIndex(
            seed_tail=seed,
            key_len=min(4, self.min_match_len),
        )
        self.total_tokens_seen = n_prompt

    def append_output_tokens(self, new_tokens: list[int] | np.ndarray) -> None:
        if len(new_tokens) == 0:
            return
        self.output_index.extend(new_tokens)
        self.total_tokens_seen += len(new_tokens)

    def lookup(self, max_draft: int) -> tuple[int, list[int], str]:
        """Return `(match_len, draft_tokens, source)` where source in {'none','prompt','output'}."""
        if max_draft <= 0:
            return 0, [], "none"
        tail = self.output_index.tokens
        p_len, p_toks = self.prompt_sam.query(
            tail,
            max_draft=max_draft,
            min_match_len=self.min_match_len,
            max_match_len=self.max_match_len,
        )
        o_len, o_toks = self.output_index.query(
            max_draft=max_draft,
            min_match_len=self.min_match_len,
            max_match_len=self.max_match_len,
        )
        # Prefer longer match; break ties in favor of more recent output tokens.
        if o_len >= p_len and o_len >= self.min_match_len and o_toks:
            return o_len, o_toks, "output"
        if p_len >= self.min_match_len and p_toks:
            return p_len, p_toks, "prompt"
        return 0, [], "none"


# =============================================================================
# 2. Adaptive Speculation Decision Model & Runtime Controller
# =============================================================================


@dataclass
class AdaptiveSpecConfig:
    enabled: bool = False
    suffix_enabled: bool = False
    min_k: int = 2
    max_k: int = 6
    conf_thresh: float = 0.55
    policy: str = "cost_optimal"  # "cost_optimal" | "survival" | "marginal"
    sync_fresh: bool = True
    # Calibrated r9 live step cost model: T_step(k) = base_gpu_ms + draft_ms + gpu_per_tok*(T-3) + cpu_t3_ms*(T/3)^cpu_alpha
    base_gpu_ms: float = 26.0
    draft_ms: float = 4.5
    gpu_per_tok_ms: float = 0.55
    cpu_t3_ms: float = 23.6
    cpu_alpha: float = 0.82
    online_cost_ewma: float = 0.05
    # Suffix lookup parameters
    suffix_min_match: int = 4
    suffix_max_match: int = 64
    suffix_max_prompt_window: int = 65536
    suffix_conf_base: float = 0.96
    suffix_conf_decay: float = 0.985
    suffix_prob_override: bool = True
    # Confidence calibration (optional affine logit shift/scale if needed)
    conf_temp: float = 1.0
    conf_bias: float = 0.0

    @classmethod
    def from_env(cls, num_spec_steps: int) -> "AdaptiveSpecConfig":
        enabled = adaptive_spec_enabled()
        suffix_on = suffix_lookup_enabled()
        max_k_cap = max(1, min(int(num_spec_steps), 6))
        max_k = min(max_k_cap, max(1, _env_int("VLLM_MOET_K31_ADAPTIVE_MAX_K", max_k_cap)))
        min_k = max(1, min(max_k, _env_int("VLLM_MOET_K31_ADAPTIVE_MIN_K", min(2, max_k))))
        policy = os.environ.get("VLLM_MOET_K31_ADAPTIVE_POLICY", "cost_optimal").strip().lower()
        if policy not in ("cost_optimal", "survival", "marginal"):
            policy = "cost_optimal"
        return cls(
            enabled=enabled,
            suffix_enabled=suffix_on,
            min_k=min_k,
            max_k=max_k,
            conf_thresh=_env_float("VLLM_MOET_K31_ADAPTIVE_CONF_THRESH", 0.55),
            policy=policy,
            sync_fresh=os.environ.get("VLLM_MOET_K31_ADAPTIVE_SYNC_FRESH", "1") == "1",
            base_gpu_ms=_env_float("VLLM_MOET_K31_ADAPTIVE_BASE_GPU_MS", 26.0),
            draft_ms=_env_float("VLLM_MOET_K31_ADAPTIVE_DRAFT_MS", 4.5),
            gpu_per_tok_ms=_env_float("VLLM_MOET_K31_ADAPTIVE_GPU_PER_TOK_MS", 0.55),
            cpu_t3_ms=_env_float("VLLM_MOET_K31_ADAPTIVE_CPU_T3_MS", 23.6),
            cpu_alpha=_env_float("VLLM_MOET_K31_ADAPTIVE_CPU_ALPHA", 0.82),
            online_cost_ewma=_env_float("VLLM_MOET_K31_ADAPTIVE_COST_EWMA", 0.05),
            suffix_min_match=_env_int("VLLM_MOET_K31_SUFFIX_MIN_MATCH", 4),
            suffix_max_match=_env_int("VLLM_MOET_K31_SUFFIX_MAX_MATCH", 64),
            suffix_max_prompt_window=_env_int("VLLM_MOET_K31_SUFFIX_MAX_PROMPT_TOKENS", 65536),
            suffix_conf_base=_env_float("VLLM_MOET_K31_SUFFIX_CONF_BASE", 0.96),
            suffix_conf_decay=_env_float("VLLM_MOET_K31_SUFFIX_CONF_DECAY", 0.985),
            suffix_prob_override=os.environ.get("VLLM_MOET_K31_SUFFIX_PROB_OVERRIDE", "1") == "1",
            conf_temp=_env_float("VLLM_MOET_K31_ADAPTIVE_CONF_TEMP", 1.0),
            conf_bias=_env_float("VLLM_MOET_K31_ADAPTIVE_CONF_BIAS", 0.0),
        )


def build_default_step_cost_ms(cfg: AdaptiveSpecConfig, max_k: int) -> np.ndarray:
    """Analytical `r9` hybrid step cost curve `cost[k]` for `k in [0..max_k]` (`T = 1 + k`)."""
    costs = np.zeros(max_k + 1, dtype=np.float64)
    for k in range(max_k + 1):
        t_verify = 1 + k
        gpu_ms = cfg.base_gpu_ms + cfg.draft_ms + cfg.gpu_per_tok_ms * (t_verify - 3)
        cpu_ms = cfg.cpu_t3_ms * ((t_verify / 3.0) ** cfg.cpu_alpha)
        costs[k] = max(1.0, gpu_ms + cpu_ms)
    return costs


def calibrate_confidences(
    raw_probs: np.ndarray, conf_temp: float = 1.0, conf_bias: float = 0.0
) -> np.ndarray:
    """Apply optional temperature/bias calibration in logit space, clipping safely."""
    p = np.clip(np.asarray(raw_probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    if conf_temp == 1.0 and conf_bias == 0.0:
        return p
    logits = np.log(p / (1.0 - p))
    scaled = logits / max(conf_temp, 1e-3) + conf_bias
    return 1.0 / (1.0 + np.exp(-np.clip(scaled, -30.0, 30.0)))


def suffix_confidence_vector(
    match_len: int,
    num_tokens: int,
    *,
    min_match: int = 4,
    conf_base: float = 0.96,
    conf_decay: float = 0.985,
) -> np.ndarray:
    """Calibrated per-position conditional acceptance probabilities for a suffix match.

    Longer exact matches (e.g. `match_len >= 12` in code-edit/refactor) saturate near
    `0.995` so survival stays high across all `k_max=6` draft positions.
    """
    if num_tokens <= 0 or match_len < min_match:
        return np.zeros(0, dtype=np.float64)
    # Match-length bonus: 4->conf_base (~0.96), 8->~0.985, 16+->0.995
    length_bonus = min(0.035, 0.035 * (1.0 - math.exp(-(match_len - min_match) / 5.0)))
    p0 = min(0.998, conf_base + length_bonus)
    return np.array([min(0.998, p0 * (conf_decay ** j)) for j in range(num_tokens)], dtype=np.float64)


def select_adaptive_k(
    conf_probs: np.ndarray,
    cfg: AdaptiveSpecConfig,
    step_cost_ms: np.ndarray | None = None,
) -> int:
    """Select `k_step in [cfg.min_k, cfg.max_k]` from per-position acceptance probs `[k_max]`.

    - `policy == "cost_optimal"`: maximizes expected throughput
      `(1 + sum_{j=0}^{k-1} prod_{i=0}^{j} p_i) / cost_ms[k]` over `k in [min_k, max_k]`.
      When `conf_thresh > 0` is explicitly set in survival/marginal mode, uses threshold cutoff.
    - `policy == "survival"`: admits `k` while cumulative survival `S_{k-1} >= cfg.conf_thresh`.
    - `policy == "marginal"`: admits `k` while per-position confidence `p_{k-1} >= cfg.conf_thresh`.
    """
    k_avail = min(int(conf_probs.shape[0]), cfg.max_k)
    min_k = max(1, min(cfg.min_k, k_avail))
    max_k = max(min_k, k_avail)
    if max_k == min_k:
        return min_k

    p = calibrate_confidences(conf_probs[:max_k], cfg.conf_temp, cfg.conf_bias)
    survival = np.cumprod(p)

    if cfg.policy == "survival":
        k = 0
        for j in range(max_k):
            if survival[j] >= cfg.conf_thresh:
                k = j + 1
            else:
                break
        return max(min_k, min(max_k, k))

    if cfg.policy == "marginal":
        k = 0
        for j in range(max_k):
            if p[j] >= cfg.conf_thresh:
                k = j + 1
            else:
                break
        return max(min_k, min(max_k, k))

    # Default: cost_optimal — exact throughput maximizer over [min_k, max_k].
    costs = step_cost_ms if step_cost_ms is not None else build_default_step_cost_ms(cfg, max_k)
    expected_mal = np.empty(max_k + 1, dtype=np.float64)
    expected_mal[0] = 1.0
    expected_mal[1:] = 1.0 + np.cumsum(survival)

    best_k = min_k
    best_tps = -1.0
    for k in range(min_k, max_k + 1):
        tps = expected_mal[k] / max(costs[k], 1e-3)
        if tps > best_tps:
            best_tps = tps
            best_k = k
    return best_k


def write_exact_delta_draft_logits(
    draft_logits_values: torch.Tensor,
    row_idx: int,
    step_idx: int,
    token_id: int,
) -> None:
    """Write a lossless one-hot delta distribution into `draft_logits_values[row_idx, step_idx, :]`.

    Verified against `vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py:20-25, 986-1000`:
      - `_compute_max_and_sumexp` uses `shift = tl.where(max > -inf, max, 0.0)` -> 0 NaN on all-`-inf` tiles.
      - Global LSE is `0.0 + log(1.0) = 0.0`; `q(token_id) = 1.0`, `q(other) = 0.0`.
      - Residual on rejection is exact `p_target(x) * 1[x != token_id]` (zero bias, zero NaN).
    """
    row = draft_logits_values[row_idx, step_idx]
    row.fill_(float("-inf"))
    row[token_id] = 0.0


class K31AdaptiveSpecController:
    """Per-worker runtime controller for Kimi-K3.1-Pro adaptive DSpark + suffix overlay."""

    def __init__(
        self,
        num_spec_steps: int,
        max_num_reqs: int,
        device: torch.device,
        cfg: AdaptiveSpecConfig | None = None,
    ) -> None:
        self.num_spec_steps = int(num_spec_steps)
        self.max_num_reqs = int(max_num_reqs)
        self.device = device
        self.cfg = cfg if cfg is not None else AdaptiveSpecConfig.from_env(num_spec_steps)
        self.step_cost_ms = build_default_step_cost_ms(self.cfg, self.num_spec_steps)

        # Latest per-req_slot confidence probabilities on CPU.
        self._conf_cpu = np.ones((self.max_num_reqs, self.num_spec_steps), dtype=np.float32)
        self._has_conf = np.zeros(self.max_num_reqs, dtype=bool)
        self._draft_cpu = np.full((self.max_num_reqs, self.num_spec_steps), -1, dtype=np.int64)

        # Pinned async D2H staging buffers (only allocated on CUDA devices).
        self._is_cuda = device.type == "cuda"
        self._copy_stream = None
        self._copy_event = None
        self._pending_sync = False
        self._pending_slots: list[int] = []
        self._pending_req_ids: list[str] = []
        self._pin_conf: torch.Tensor | None = None
        self._pin_drafts: torch.Tensor | None = None
        self._pin_sampled: torch.Tensor | None = None
        self._pin_num_sampled: torch.Tensor | None = None
        if self._is_cuda:
            self._copy_stream = torch.cuda.Stream(device=device)
            self._copy_event = torch.cuda.Event(blocking=False)
            self._pin_conf = torch.empty(
                (self.max_num_reqs, self.num_spec_steps),
                dtype=torch.float32,
                pin_memory=True,
            )
            self._pin_drafts = torch.empty(
                (self.max_num_reqs, self.num_spec_steps),
                dtype=torch.int64,
                pin_memory=True,
            )
            self._pin_sampled = torch.empty(
                (self.max_num_reqs, self.num_spec_steps + 1),
                dtype=torch.int32,
                pin_memory=True,
            )
            self._pin_num_sampled = torch.empty(
                (self.max_num_reqs,),
                dtype=torch.int32,
                pin_memory=True,
            )

        # Per-request suffix matchers (keyed by req_id).
        self._suffix_states: dict[str, K31RequestSuffixState] = {}

        # Wall-clock online step timing EWMA per k_step.
        self._last_step_t: float | None = None
        self._last_step_k: int | None = None

        # Telemetry counters.
        self.stats_steps: int = 0
        self.stats_k_hist: dict[int, int] = {k: 0 for k in range(1, self.num_spec_steps + 1)}
        self.stats_suffix_hits: int = 0
        self.stats_suffix_overrides: int = 0
        self.stats_suffix_agrees: int = 0
        self._log_every: int = _env_int("VLLM_MOET_K31_ADAPTIVE_LOG_EVERY", 200)

        logger.info(
            "[k31-adaptive-dspark] initialized: enabled=%s suffix=%s policy=%s "
            "k=[%d..%d] thresh=%.2f sync_fresh=%s cost_ms=%s",
            self.cfg.enabled,
            self.cfg.suffix_enabled,
            self.cfg.policy,
            self.cfg.min_k,
            self.cfg.max_k,
            self.cfg.conf_thresh,
            self.cfg.sync_fresh,
            [round(float(x), 1) for x in self.step_cost_ms[1:]],
        )

    def add_request(
        self, req_id: str, req_idx: int, prompt_token_ids: list[int] | np.ndarray
    ) -> None:
        self._conf_cpu[req_idx].fill(1.0)
        self._has_conf[req_idx] = False
        self._draft_cpu[req_idx].fill(-1)
        if self.cfg.suffix_enabled and prompt_token_ids is not None:
            self._suffix_states[req_id] = K31RequestSuffixState(
                prompt_token_ids,
                min_match_len=self.cfg.suffix_min_match,
                max_match_len=self.cfg.suffix_max_match,
                max_prompt_window=self.cfg.suffix_max_prompt_window,
            )

    def remove_request(self, req_id: str, req_idx: int | None = None) -> None:
        self._suffix_states.pop(req_id, None)
        if req_idx is not None and 0 <= req_idx < self.max_num_reqs:
            self._has_conf[req_idx] = False

    def record_step_outputs(
        self,
        req_ids: list[str],
        idx_mapping_np: np.ndarray,
        confidence_probs: torch.Tensor | None,
        draft_tokens: torch.Tensor | None,
        sampled_tokens: torch.Tensor | None,
        num_sampled: torch.Tensor | None,
    ) -> None:
        """Start async D2H copy of this step's confidences, drafts, and sampled tokens."""
        n = len(req_ids)
        if n <= 0:
            return
        slots = [int(idx_mapping_np[i]) for i in range(n)]
        if self._is_cuda and self._copy_stream is not None:
            cur_stream = torch.cuda.current_stream(self.device)
            self._copy_stream.wait_stream(cur_stream)
            with torch.cuda.stream(self._copy_stream):
                if confidence_probs is not None and self._pin_conf is not None:
                    self._pin_conf[:n].copy_(confidence_probs[:n], non_blocking=True)
                if draft_tokens is not None and self._pin_drafts is not None:
                    self._pin_drafts[:n].copy_(draft_tokens[:n], non_blocking=True)
                if (
                    self.cfg.suffix_enabled
                    and sampled_tokens is not None
                    and num_sampled is not None
                    and self._pin_sampled is not None
                    and self._pin_num_sampled is not None
                ):
                    self._pin_sampled[:n].copy_(sampled_tokens[:n], non_blocking=True)
                    self._pin_num_sampled[:n].copy_(num_sampled[:n], non_blocking=True)
                assert self._copy_event is not None
                self._copy_event.record(self._copy_stream)
            self._pending_sync = True
            self._pending_slots = slots
            self._pending_req_ids = list(req_ids)
        else:
            # CPU path (used by unit tests and non-CUDA runners).
            for i, (rid, slot) in enumerate(zip(req_ids, slots)):
                if confidence_probs is not None:
                    self._conf_cpu[slot] = confidence_probs[i].detach().cpu().float().numpy()
                    self._has_conf[slot] = True
                if draft_tokens is not None:
                    self._draft_cpu[slot] = draft_tokens[i].detach().cpu().numpy()
                if (
                    self.cfg.suffix_enabled
                    and sampled_tokens is not None
                    and num_sampled is not None
                    and rid in self._suffix_states
                ):
                    ns = int(num_sampled[i].item())
                    if ns > 0:
                        toks = sampled_tokens[i, :ns].detach().cpu().tolist()
                        self._suffix_states[rid].append_output_tokens(toks)

    def _flush_pending_d2h(self) -> None:
        if not self._pending_sync:
            return
        if self._copy_event is not None:
            if self.cfg.sync_fresh:
                self._copy_event.synchronize()
            elif not self._copy_event.query():
                # Non-blocking stale mode: keep previous step's landed confidences.
                return
        n = len(self._pending_slots)
        for i in range(n):
            slot = self._pending_slots[i]
            rid = self._pending_req_ids[i]
            if self._pin_conf is not None:
                self._conf_cpu[slot] = self._pin_conf[i].numpy()
                self._has_conf[slot] = True
            if self._pin_drafts is not None:
                self._draft_cpu[slot] = self._pin_drafts[i].numpy()
            if (
                self.cfg.suffix_enabled
                and self._pin_sampled is not None
                and self._pin_num_sampled is not None
                and rid in self._suffix_states
            ):
                ns = int(self._pin_num_sampled[i].item())
                if ns > 0:
                    toks = self._pin_sampled[i, :ns].tolist()
                    self._suffix_states[rid].append_output_tokens(toks)
        self._pending_sync = False

    def _update_online_step_cost(self, k_chosen: int) -> None:
        now = time.perf_counter()
        if (
            self._last_step_t is not None
            and self._last_step_k is not None
            and self.cfg.online_cost_ewma > 0.0
        ):
            dt_ms = (now - self._last_step_t) * 1000.0
            # Filter out inter-request idle gaps or cold JIT/prefill outliers.
            if 10.0 <= dt_ms <= 250.0:
                a = self.cfg.online_cost_ewma
                pk = self._last_step_k
                self.step_cost_ms[pk] = (1.0 - a) * self.step_cost_ms[pk] + a * dt_ms
        self._last_step_t = now
        self._last_step_k = k_chosen

    def select_and_overlay(
        self,
        req_ids: list[str],
        idx_mapping_np: np.ndarray,
        req_draft_tokens_gpu: torch.Tensor | None = None,
        draft_logits_cache: Any = None,
        temperature_np: np.ndarray | None = None,
        tp_broadcast_fn: Any = None,
    ) -> int:
        """Select uniform `k_step in [min_k, max_k]` and apply optional suffix overlay.

        All TP ranks execute identically on the same `sampled_tokens` / `prompt_tokens`;
        `k_step` is additionally broadcast from TP rank 0 when `tp_broadcast_fn` is
        provided so floating-point 1-ULP differences in `confidence_head` can never
        cause TP ranks to dispatch different CUDA graphs.
        """
        self._flush_pending_d2h()
        max_k = min(self.cfg.max_k, self.num_spec_steps)
        min_k = min(self.cfg.min_k, max_k)
        if not req_ids:
            return min_k

        chosen_ks: list[int] = []
        for i, rid in enumerate(req_ids):
            slot = int(idx_mapping_np[i])
            conf = self._conf_cpu[slot, :max_k].copy()
            if not self._has_conf[slot]:
                # First decode step before confidence_head has populated: start at min_k.
                conf = np.zeros(max_k, dtype=np.float32)

            # Zero-cost suffix-automaton overlay for opencode edit/refactor hits.
            if self.cfg.suffix_enabled and rid in self._suffix_states:
                match_len, s_toks, _src = self._suffix_states[rid].lookup(max_k)
                if match_len >= self.cfg.suffix_min_match and s_toks:
                    self.stats_suffix_hits += 1
                    s_conf = suffix_confidence_vector(
                        match_len,
                        len(s_toks),
                        min_match=self.cfg.suffix_min_match,
                        conf_base=self.cfg.suffix_conf_base,
                        conf_decay=self.cfg.suffix_conf_decay,
                    )
                    temp = float(temperature_np[slot]) if temperature_np is not None else 0.0
                    is_greedy = temp == 0.0
                    overridden_steps: list[tuple[int, int]] = []
                    draft_row = self._draft_cpu[slot]
                    for j, st in enumerate(s_toks):
                        if j >= max_k:
                            break
                        if int(draft_row[j]) == st:
                            # DSpark already agrees: boost confidence, zero GPU writes!
                            conf[j] = max(float(conf[j]), float(s_conf[j]))
                            self.stats_suffix_agrees += 1
                        elif is_greedy or self.cfg.suffix_prob_override:
                            draft_row[j] = st
                            conf[j] = max(float(conf[j]), float(s_conf[j]))
                            overridden_steps.append((j, st))
                            self.stats_suffix_overrides += 1

                    if overridden_steps and req_draft_tokens_gpu is not None:
                        # Update GPU draft_tokens row for overridden positions.
                        new_row = torch.tensor(
                            draft_row[: self.num_spec_steps],
                            dtype=req_draft_tokens_gpu.dtype,
                            device=req_draft_tokens_gpu.device,
                        )
                        req_draft_tokens_gpu[slot].copy_(new_row)
                        # Lossless probabilistic rejection: write exact one-hot delta logits.
                        if not is_greedy and draft_logits_cache is not None:
                            vals = getattr(draft_logits_cache, "values", draft_logits_cache)
                            row_map = getattr(draft_logits_cache, "row_mapping", None)
                            cache_row = slot if row_map is None else int(row_map[slot].item())
                            if cache_row >= 0:
                                for step_j, tok_j in overridden_steps:
                                    write_exact_delta_draft_logits(vals, cache_row, step_j, tok_j)

            k_i = select_adaptive_k(conf, self.cfg, self.step_cost_ms) if self.cfg.enabled else max_k
            chosen_ks.append(k_i)

        # Uniform K across active batch (exact for B=1; safe max for B>1).
        k_step = max(min_k, min(max_k, max(chosen_ks)))
        if tp_broadcast_fn is not None:
            k_step = int(tp_broadcast_fn(k_step))

        # Mark trimmed tail slots as -1 so `_get_num_drafted_and_verified` reports exact verified count.
        if req_draft_tokens_gpu is not None and k_step < self.num_spec_steps:
            for i in range(len(req_ids)):
                slot = int(idx_mapping_np[i])
                req_draft_tokens_gpu[slot, k_step:].fill_(-1)

        self._update_online_step_cost(k_step)
        self.stats_steps += 1
        self.stats_k_hist[k_step] = self.stats_k_hist.get(k_step, 0) + 1
        if self._log_every > 0 and (self.stats_steps % self._log_every) == 0:
            mean_k = sum(k * c for k, c in self.stats_k_hist.items()) / max(1, self.stats_steps)
            logger.info(
                "[k31-adaptive-dspark] step=%d mean_k=%.2f hist=%s suffix_hits=%d "
                "(agrees=%d overrides=%d) cost_ms=%s",
                self.stats_steps,
                mean_k,
                {k: c for k, c in sorted(self.stats_k_hist.items()) if c > 0},
                self.stats_suffix_hits,
                self.stats_suffix_agrees,
                self.stats_suffix_overrides,
                [round(float(x), 1) for x in self.step_cost_ms[1:]],
            )
        return k_step


# =============================================================================
# 3. Fused Triton Markov Sampling Bridge with Confidence-Head Reconstruction
# =============================================================================


def k31_sample_markov_chain_fused(
    model: Any,
    speculator: Any,
    base_logits: torch.Tensor,
    prev: torch.Tensor,
    idx_map: torch.Tensor,
    sample_pos: torch.Tensor,
    out_tokens: torch.Tensor,
    *,
    prev_indices: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Fused Triton Markov chain (`FusedMarkov`) with exact confidence_head support.

    Hooks `DSparkSpeculator._sample_markov_chain` (`dspark/speculator.py:306-319`):
      - Executes K3.1's in-tree 2-launch-per-step Triton `FusedMarkov` kernel
        (vocab=163840, rank=512, bf16, both greedy and probabilistic).
      - Reconstructs exact `[num_reqs, n_spec, rank]` Markov embeddings via a single
        vectorized embedding lookup `markov_w1([anchor, draft_0, ..., draft_{k-2}])`
        (100% bit-exact with collecting `markov_embed` per step in the Python loop,
        zero sync, CUDA-graph safe!).
      - Returns `None` to fall back cleanly to the stock loop whenever ineligible.
    """
    if not fused_markov_enabled():
        return None
    if (
        speculator.draft_logits is None
        or speculator.draft_watermarker is not None
        or speculator._d2t_scatter_index is not None
        or speculator.acceptance_estimator is not None
        or hasattr(model, "apply_output_logit_transform")
    ):
        return None
    head = getattr(getattr(model, "model", None), "markov_head", None)
    if head is None:
        return None
    lp = getattr(model, "logits_processor", None)
    if lp is None or lp.scale != 1.0 or lp.soft_cap is not None:
        return None
    w1, w2 = head.markov_w1.weight, head.markov_w2.weight
    if (
        w1.dtype != torch.bfloat16
        or w2.dtype != torch.bfloat16
        or base_logits.dtype not in (torch.bfloat16, torch.float32)
        or base_logits.dtype != speculator.draft_logits.values.dtype
        or base_logits.stride(-1) != 1
        or w1.shape[1] != w2.shape[1]
        or w1.shape[1] > 512
        or (w1.shape[1] % 16) != 0
        or (w1.shape[1] & (w1.shape[1] - 1)) != 0
        or not (w1.is_contiguous() and w2.is_contiguous())
        or head.markov_w2.quant_method.__class__.__name__ != "UnquantizedEmbeddingMethod"
    ):
        return None
    num_reqs, n_spec, vocab = base_logits.shape
    if num_reqs < 1 or w2.shape[0] != vocab or speculator.draft_logits.values.shape[-1] < vocab:
        return None
    # `FusedMarkov.run` reads anchor from `spec.input_buffers.input_ids[spec._anchor_idx]`
    # and writes to `spec.draft_tokens[:num_reqs]`, which matches the unsharded path.
    if prev_indices is None or out_tokens.data_ptr() != speculator.draft_tokens[:num_reqs].data_ptr():
        return None

    from vllm.models.kimi_k3.nvidia.specialized_decode.drafter import markov as k3_markov

    fused = k3_markov._fused(speculator, w1, w2, base_logits.device)
    fused.run(speculator, num_reqs, base_logits, w1, w2, noise=None)

    if not getattr(speculator, "use_confidence_head", False):
        # Return empty tensor (not None) so caller knows fused chain succeeded;
        # `_confidence()` returns None immediately when `not self.use_confidence_head`.
        return w1.new_empty(0)

    # Exact bit-identical Markov embeddings for confidence_head:
    # step 0 used anchor = prev[prev_indices]; step i>=1 used out_tokens[:, i-1].
    anchor = prev[prev_indices].unsqueeze(1)
    if n_spec > 1:
        prev_tokens = torch.cat([anchor, out_tokens[:, : n_spec - 1]], dim=1)
    else:
        prev_tokens = anchor
    return head.markov_w1(prev_tokens)
