#!/usr/bin/env python3
"""Idempotent, `--check`-Verified Patcher Enabling Full Continuous Batching (C=1..8)
Inside `T = B * (1 + k) <= 8` FULL CUDA Graphs + `apply_compact` on Kimi-K3.1-Pro SM120.

Preserves 100% identical behavior at `MAX_NUM_SEQS=1` (`r12`/`r13`/`r14`/`r15` regression-free)
while enabling smooth multi-request Continuous Batching (`MAX_NUM_SEQS=2..8`):
  - `C = 1`: full Adaptive DSpark `k in [1..6]` (`T = 2..7 <= 8`, FULL CG + Decode-Fast)
  - `C = 2`: Adaptive DSpark `k in [1..3]` (`T = 4, 6, 8 <= 8`, FULL CG + Decode-Fast)
  - `C = 3..8` (default `ADAPTIVE_MAX_SPEC_BATCH=2`, or `C = 5..8` if `=4`):
      * Scheduler `num_speculative_tokens_per_batch_size` sets `K=0` -> DSpark skips the
        5-layer draft pass (`-4.5 ms/step`) while keeping DSpark's context KV cache 100% in sync!
      * Target runs pure batched decode `T = C <= 8` in FULL CUDA Graph `(C, 1)` + `apply_compact`!
  - Transition steps (`[6, 3]`, `[6, 0, 0, 0]`, etc.): uniformly trimmed to `k_step <= min(min_drafts, (8 // B) - 1)`
    so EVERY pure-decode batch stays strictly inside `T <= 8` FULL CUDA Graphs (0 prefill-path cliffs!).
  - `B > 1` steps never pollute `B = 1`'s online `step_cost_ms[1..6]` curve, and `sampled_tokens`
    of shape `[B, 1]` / `[B]` at `k = 0` safely keep each request's suffix automaton 100% warm
    across `C=1 -> C=4 -> C=1` transitions without latching stale `confidence_probs`.

Targets patched:
  1. `/usr/local/lib/python3.14/dist-packages/k31_adaptive_dspark.py` (mirrored to `/opt/vllm-moet/k31_fast_sm120/` if present)
  2. `/usr/local/lib/python3.14/dist-packages/vllm/v1/worker/gpu/model_runner.py`

Usage:
  python3 -B patch_r15_continuous_batching.py
  python3 -B patch_r15_continuous_batching.py --check
"""
from __future__ import annotations

import argparse
import py_compile
import shutil
import sys
from pathlib import Path

MARKER = "[vllm-moet] k31 r15 continuous-batching"
DEFAULT_SITE_PKGS = Path("/usr/local/lib/python3.14/dist-packages")
DEFAULT_FAST_DIR = Path("/opt/vllm-moet/k31_fast_sm120")


def _apply_edits(path: Path, edits: list[tuple[str, str, str]], check: bool) -> bool:
    if not path.is_file():
        raise FileNotFoundError(f"Missing target file: {path}")
    src = path.read_text(encoding="utf-8")
    cur = src
    changed = False
    for desc, old, new in edits:
        if new in cur:
            continue
        if old not in cur:
            raise RuntimeError(f"Anchor mismatch in {path} for '{desc}': expected snippet not found.")
        cnt = cur.count(old)
        if cnt != 1:
            raise RuntimeError(f"Anchor ambiguity in {path} for '{desc}': matched {cnt} times (expected 1).")
        cur = cur.replace(old, new, 1)
        changed = True
    if changed and not check:
        path.write_text(cur, encoding="utf-8")
    tag = "OK-PATCHED" if not changed else ("WOULD-PATCH" if check else "PATCHED")
    print(f"[{tag:11s}] {path}", flush=True)
    return changed


def edits_k31_adaptive_dspark() -> list[tuple[str, str, str]]:
    # 1. get_adaptive_decode_query_lens: cap every q to B * q <= max_batch_tokens (8) & max_spec_batch
    old_qlens = """def get_adaptive_decode_query_lens(
    decode_query_len: int, max_num_seqs: int
) -> dict[int, int]:
    \"\"\"Return uniform decode query lengths `{q: max_num_seqs}` for FULL CUDA graph capture.

    When `VLLM_MOET_K31_ADAPTIVE_SPEC=1`, registers every uniform decode width
    `q in [1, decode_query_len]` (i.e. `q = 1 + k` for `k in [0..k_max]`), so
    adaptive `k_step in [min_k, max_k]` hits an exact zero-padding UNIFORM FULL
    CUDA graph on every step without requiring varlen decode graphs.
    \"\"\"
    max_q = max(1, int(decode_query_len))
    return {q: max_num_seqs for q in range(1, max_q + 1)}"""

    new_qlens = f"""def get_adaptive_decode_query_lens(
    decode_query_len: int,
    max_num_seqs: int,
    compact_max_tokens: int | None = None,
    max_spec_batch: int | None = None,
) -> dict[int, int]:
    \"\"\"Return uniform decode query lengths `{{q: max_reqs_for_q}}` for FULL CUDA graph capture.

    # {MARKER}: enforces `B * q <= compact_max_tokens` (default 8 = COMPACT_MAX_TOKENS) and
    # `B <= max_spec_batch` for `q > 1` so every captured decode graph stays inside fast
    # `apply_compact()` without wasting VRAM on unreachable `T > 8` graphs.
    \"\"\"
    max_q = max(1, int(decode_query_len))
    cap_toks = (
        max(1, int(compact_max_tokens))
        if compact_max_tokens is not None
        else max(1, _env_int("VLLM_MOET_K31_ADAPTIVE_MAX_BATCH_TOKENS", 8))
    )
    spec_b = (
        int(max_spec_batch)
        if max_spec_batch is not None
        else _env_int("VLLM_MOET_K31_ADAPTIVE_MAX_SPEC_BATCH", 2)
    )
    out: dict[int, int] = {{}}
    for q in range(1, max_q + 1):
        lim = min(int(max_num_seqs), cap_toks // q)
        if q > 1 and spec_b > 0:
            lim = min(lim, spec_b)
        if lim >= 1:
            out[q] = lim
    return out or {{1: max(1, int(max_num_seqs))}}"""

    # 2. AdaptiveSpecConfig: add max_batch_tokens & max_spec_batch (without touching r12 L1-2A lines!)
    old_cfg = """    # Confidence calibration (optional affine logit shift/scale if needed)
    conf_temp: float = 1.0
    conf_bias: float = 0.0"""
    new_cfg = f"""    # Confidence calibration (optional affine logit shift/scale if needed)
    conf_temp: float = 1.0
    conf_bias: float = 0.0
    # {MARKER}: continuous batching token-budget & max-spec-batch caps (`B * (1 + k) <= 8`)
    max_batch_tokens: int = 8
    max_spec_batch: int = 2"""

    old_from_env = """            conf_temp=_env_float("VLLM_MOET_K31_ADAPTIVE_CONF_TEMP", 1.0),
            conf_bias=_env_float("VLLM_MOET_K31_ADAPTIVE_CONF_BIAS", 0.0),
        )"""
    new_from_env = f"""            conf_temp=_env_float("VLLM_MOET_K31_ADAPTIVE_CONF_TEMP", 1.0),
            conf_bias=_env_float("VLLM_MOET_K31_ADAPTIVE_CONF_BIAS", 0.0),
            max_batch_tokens=max(1, _env_int("VLLM_MOET_K31_ADAPTIVE_MAX_BATCH_TOKENS", 8)),  # {MARKER}
            max_spec_batch=max(0, _env_int("VLLM_MOET_K31_ADAPTIVE_MAX_SPEC_BATCH", 2)),
        )"""

    # 3. _pending_has_conf tracking + shape-safe record_step_outputs & _flush_pending_d2h
    old_pending_init = """        self._pending_sync = False
        self._pending_slots: list[int] = []
        self._pending_req_ids: list[str] = []"""
    new_pending_init = f"""        self._pending_sync = False
        self._pending_slots: list[int] = []
        self._pending_req_ids: list[str] = []
        self._pending_has_conf: bool = False  # {MARKER}"""

    old_rec = """    def record_step_outputs(
        self,
        req_ids: list[str],
        idx_mapping_np: np.ndarray,
        confidence_probs: torch.Tensor | None,
        draft_tokens: torch.Tensor | None,
        sampled_tokens: torch.Tensor | None,
        num_sampled: torch.Tensor | None,
    ) -> None:
        \"\"\"Start async D2H copy of this step's confidences, drafts, and sampled tokens.\"\"\"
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
                self._draft_cpu[slot] = self._pin_drafts[i].numpy()"""

    new_rec = f"""    def record_step_outputs(
        self,
        req_ids: list[str],
        idx_mapping_np: np.ndarray,
        confidence_probs: torch.Tensor | None,
        draft_tokens: torch.Tensor | None,
        sampled_tokens: torch.Tensor | None,
        num_sampled: torch.Tensor | None,
        num_proposed: int | None = None,
    ) -> None:
        \"\"\"Start async D2H copy of this step's confidences, drafts, and sampled tokens.\"\"\"
        # {MARKER}: shape-safe [n,1]/[n] sampled_tokens + skip stale confidences when num_proposed == 0
        n = len(req_ids)
        if n <= 0:
            return
        slots = [int(idx_mapping_np[i]) for i in range(n)]
        has_fresh_conf = (confidence_probs is not None) and (num_proposed is None or int(num_proposed) > 0)
        if self._is_cuda and self._copy_stream is not None:
            cur_stream = torch.cuda.current_stream(self.device)
            self._copy_stream.wait_stream(cur_stream)
            with torch.cuda.stream(self._copy_stream):
                if has_fresh_conf and self._pin_conf is not None:
                    w_c = min(int(confidence_probs.shape[1]), int(self._pin_conf.shape[1]))
                    self._pin_conf[:n, :w_c].copy_(confidence_probs[:n, :w_c], non_blocking=True)
                if draft_tokens is not None and self._pin_drafts is not None:
                    if draft_tokens.ndim == 2 and draft_tokens.shape[1] > 0:
                        w_d = min(int(draft_tokens.shape[1]), int(self._pin_drafts.shape[1]))
                        self._pin_drafts[:n, :w_d].copy_(draft_tokens[:n, :w_d], non_blocking=True)
                        if w_d < self._pin_drafts.shape[1]:
                            self._pin_drafts[:n, w_d:].fill_(-1)
                    else:
                        self._pin_drafts[:n].fill_(-1)
                if (
                    self.cfg.suffix_enabled
                    and sampled_tokens is not None
                    and num_sampled is not None
                    and self._pin_sampled is not None
                    and self._pin_num_sampled is not None
                ):
                    st = sampled_tokens[:n]
                    if st.ndim == 1:
                        st = st.unsqueeze(1)
                    w_s = min(int(st.shape[1]), int(self._pin_sampled.shape[1]))
                    self._pin_sampled[:n, :w_s].copy_(st[:, :w_s], non_blocking=True)
                    self._pin_num_sampled[:n].copy_(num_sampled[:n], non_blocking=True)
                assert self._copy_event is not None
                self._copy_event.record(self._copy_stream)
            self._pending_sync = True
            self._pending_slots = slots
            self._pending_req_ids = list(req_ids)
            self._pending_has_conf = has_fresh_conf
        else:
            # CPU path (used by unit tests and non-CUDA runners).
            for i, (rid, slot) in enumerate(zip(req_ids, slots)):
                if has_fresh_conf and confidence_probs is not None:
                    self._conf_cpu[slot] = confidence_probs[i].detach().cpu().float().numpy()
                    self._has_conf[slot] = True
                elif num_proposed is not None and int(num_proposed) == 0:
                    self._has_conf[slot] = False
                if draft_tokens is not None:
                    dt_i = draft_tokens[i].detach().cpu().numpy()
                    self._draft_cpu[slot].fill(-1)
                    w_d = min(int(dt_i.shape[0]), int(self._draft_cpu.shape[1]))
                    if w_d > 0:
                        self._draft_cpu[slot, :w_d] = dt_i[:w_d]
                if (
                    self.cfg.suffix_enabled
                    and sampled_tokens is not None
                    and num_sampled is not None
                    and rid in self._suffix_states
                ):
                    ns = int(num_sampled[i].item())
                    if ns > 0:
                        st_i = sampled_tokens[i]
                        if st_i.ndim == 0:
                            toks = [int(st_i.item())]
                        else:
                            toks = st_i[:ns].detach().cpu().tolist()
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
            if self._pending_has_conf and self._pin_conf is not None:
                self._conf_cpu[slot] = self._pin_conf[i].numpy()
                self._has_conf[slot] = True
            elif not self._pending_has_conf:
                self._has_conf[slot] = False
            if self._pin_drafts is not None:
                self._draft_cpu[slot] = self._pin_drafts[i].numpy()"""

    # 4. select_and_overlay: enforce B * (1 + k) <= max_batch_tokens, max_spec_batch, max_k_override,
    #    clean k=0 return, and isolate B>1 from B=1's online step_cost_ms EWMA!
    old_sel_sig = """    def select_and_overlay(
        self,
        req_ids: list[str],
        idx_mapping_np: np.ndarray,
        req_draft_tokens_gpu: torch.Tensor | None = None,
        draft_logits_cache: Any = None,
        temperature_np: np.ndarray | None = None,
        tp_broadcast_fn: Any = None,
    ) -> int:
        \"\"\"Select uniform `k_step in [min_k, max_k]` and apply optional suffix overlay.

        All TP ranks execute identically on the same `sampled_tokens` / `prompt_tokens`;
        `k_step` is additionally broadcast from TP rank 0 when `tp_broadcast_fn` is
        provided so floating-point 1-ULP differences in `confidence_head` can never
        cause TP ranks to dispatch different CUDA graphs.
        \"\"\"
        self._flush_pending_d2h()
        max_k = min(self.cfg.max_k, self.num_spec_steps)
        min_k = min(self.cfg.min_k, max_k)
        if not req_ids:
            return min_k"""

    new_sel_sig = f"""    def select_and_overlay(
        self,
        req_ids: list[str],
        idx_mapping_np: np.ndarray,
        req_draft_tokens_gpu: torch.Tensor | None = None,
        draft_logits_cache: Any = None,
        temperature_np: np.ndarray | None = None,
        tp_broadcast_fn: Any = None,
        max_k_override: int | None = None,
    ) -> int:
        \"\"\"Select uniform `k_step in [min_k, max_k]` and apply optional suffix overlay.

        # {MARKER}: enforces `B * (1 + k_step) <= cfg.max_batch_tokens` (8) and
        # `B <= cfg.max_spec_batch` so multi-request continuous batching stays 100% inside
        # FULL CUDA graphs + `apply_compact()` without polluting `B=1`'s cost_ms curve.
        \"\"\"
        self._flush_pending_d2h()
        num_reqs = len(req_ids)
        if num_reqs <= 0:
            return min(self.cfg.min_k, min(self.cfg.max_k, self.num_spec_steps))
        if num_reqs > 1 and self.cfg.max_spec_batch > 0 and num_reqs > self.cfg.max_spec_batch:
            batch_cap_k = 0
        else:
            batch_cap_k = max(0, (self.cfg.max_batch_tokens // num_reqs) - 1)
        max_k = min(self.cfg.max_k, self.num_spec_steps, batch_cap_k)
        if max_k_override is not None:
            max_k = min(max_k, max(0, int(max_k_override)))
        min_k = min(self.cfg.min_k, max_k)
        if max_k == 0:
            k_step = 0
            if tp_broadcast_fn is not None:
                k_step = int(tp_broadcast_fn(k_step))
            if req_draft_tokens_gpu is not None:
                for i in range(num_reqs):
                    slot = int(idx_mapping_np[i])
                    req_draft_tokens_gpu[slot, :].fill_(-1)
            self._last_step_t = None
            self._last_step_k = None
            self.stats_steps += 1
            self.stats_k_hist[0] = self.stats_k_hist.get(0, 0) + 1
            return k_step"""

    old_sel_end = """        self._update_online_step_cost(k_step)
        self.stats_steps += 1"""

    new_sel_end = f"""        # {MARKER}: only update B=1 online step_cost_ms EWMA (B>1 has higher total-token cost)
        if num_reqs == 1 and k_step >= 1:
            self._update_online_step_cost(k_step)
        else:
            self._last_step_t = None
            self._last_step_k = None
        self.stats_steps += 1"""

    return [
        ("cap get_adaptive_decode_query_lens to B*q <= max_batch_tokens & max_spec_batch", old_qlens, new_qlens),
        ("add max_batch_tokens & max_spec_batch to AdaptiveSpecConfig", old_cfg, new_cfg),
        ("read max_batch_tokens & max_spec_batch in AdaptiveSpecConfig.from_env", old_from_env, new_from_env),
        ("add _pending_has_conf state flag", old_pending_init, new_pending_init),
        ("make record_step_outputs & _flush_pending_d2h shape-safe & k=0 aware", old_rec, new_rec),
        ("enforce B*(1+k)<=8 & max_spec_batch in select_and_overlay", old_sel_sig, new_sel_sig),
        ("isolate B>1 from B=1 online step_cost_ms EWMA", old_sel_end, new_sel_end),
    ]


def edits_model_runner() -> list[tuple[str, str, str]]:
    old_gather = """        # [vllm-moet] k31 adaptive DSpark + suffix-automaton uniform batch trim
        if (
            self.k31_adaptive_spec is not None
            and not dummy_run
            and draft_tokens
            and num_draft_tokens_np is not None
            and not has_prefill
            and decode_graph_eligible
            and not scheduler_output.has_structured_output_requests
            and self.model_state.num_new_sampled_tokens_per_step == 1
            and int(num_draft_tokens_np.min()) == self.num_speculative_steps
            and int(num_draft_tokens_np.max()) == self.num_speculative_steps
            and bool(np.all(num_scheduled_tokens == 1 + self.num_speculative_steps))
        ):
            from vllm.distributed import get_tp_group as _get_tp_group
            _tp_group = _get_tp_group()
            _tp_bcast = (
                (lambda _k: _tp_group.broadcast_object(_k, src=0))
                if _tp_group.world_size > 1
                else None
            )
            _k_step = self.k31_adaptive_spec.select_and_overlay(
                req_ids=req_ids,
                idx_mapping_np=idx_mapping_np,
                req_draft_tokens_gpu=self.req_states.draft_tokens,
                draft_logits_cache=(
                    self.speculator.draft_logits if self.speculator is not None else None
                ),
                temperature_np=(
                    self.sampler.sampling_states.temperature.np
                    if self.sampler is not None
                    else None
                ),
                tp_broadcast_fn=_tp_bcast,
            )
            if _k_step < self.num_speculative_steps:
                num_draft_tokens_np = np.full(num_reqs, _k_step, dtype=np.int32)
                num_scheduled_tokens = np.full(num_reqs, 1 + _k_step, dtype=np.int32)
                num_toks = int(num_reqs * (1 + _k_step))
                max_query_len = 1 + _k_step"""

    new_gather = f"""        # [vllm-moet] k31 adaptive DSpark + suffix-automaton uniform batch trim
        # {MARKER}: supports dynamic_sd schedules (e.g. B=2 K=3), transition steps ([6,3]/[6,0]), & B*(1+k)<=8 cap!
        if (
            self.k31_adaptive_spec is not None
            and not dummy_run
            and draft_tokens
            and num_draft_tokens_np is not None
            and not has_prefill
            and decode_graph_eligible
            and not scheduler_output.has_structured_output_requests
            and self.model_state.num_new_sampled_tokens_per_step == 1
            and int(num_draft_tokens_np.max()) > 0
            and bool(np.all(num_scheduled_tokens == 1 + num_draft_tokens_np))
        ):
            from vllm.distributed import get_tp_group as _get_tp_group
            _tp_group = _get_tp_group()
            _tp_bcast = (
                (lambda _k: _tp_group.broadcast_object(_k, src=0))
                if _tp_group.world_size > 1
                else None
            )
            _k_avail_min = int(num_draft_tokens_np.min())
            _k_avail_max = int(num_draft_tokens_np.max())
            _k_step = self.k31_adaptive_spec.select_and_overlay(
                req_ids=req_ids,
                idx_mapping_np=idx_mapping_np,
                req_draft_tokens_gpu=self.req_states.draft_tokens,
                draft_logits_cache=(
                    self.speculator.draft_logits if self.speculator is not None else None
                ),
                temperature_np=(
                    self.sampler.sampling_states.temperature.np
                    if self.sampler is not None
                    else None
                ),
                tp_broadcast_fn=_tp_bcast,
                max_k_override=_k_avail_min,
            )
            if _k_step < _k_avail_max:
                num_draft_tokens_np = np.full(num_reqs, _k_step, dtype=np.int32)
                num_scheduled_tokens = np.full(num_reqs, 1 + _k_step, dtype=np.int32)
                num_toks = int(num_reqs * (1 + _k_step))
                max_query_len = 1 + _k_step"""

    old_rec_call = """            if self.k31_adaptive_spec is not None:  # [vllm-moet] k31 adaptive DSpark
                self.k31_adaptive_spec.record_step_outputs(
                    req_ids=input_batch.req_ids,
                    idx_mapping_np=input_batch.idx_mapping_np,
                    confidence_probs=(
                        self.speculator.draft_token_confidence_probs
                        if getattr(self.speculator, "use_confidence_head", False)
                        else None
                    ),
                    draft_tokens=draft_tokens,
                    sampled_tokens=sampler_output.sampled_token_ids,
                    num_sampled=num_sampled,
                )"""

    new_rec_call = f"""            if self.k31_adaptive_spec is not None:  # [vllm-moet] k31 adaptive DSpark ({MARKER})
                self.k31_adaptive_spec.record_step_outputs(
                    req_ids=input_batch.req_ids,
                    idx_mapping_np=input_batch.idx_mapping_np,
                    confidence_probs=(
                        self.speculator.draft_token_confidence_probs
                        if (num_spec_tokens > 0 and getattr(self.speculator, "use_confidence_head", False))
                        else None
                    ),
                    draft_tokens=draft_tokens,
                    sampled_tokens=sampler_output.sampled_token_ids,
                    num_sampled=num_sampled,
                    num_proposed=num_spec_tokens,
                )"""

    return [
        ("generalize k31_adaptive_spec trim guard in gather_batch_req_state for B=1..8 & dynamic_sd", old_gather, new_gather),
        ("gate stale confidence_probs on num_spec_tokens > 0 in record_step_outputs", old_rec_call, new_rec_call),
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--site-packages", type=Path, default=DEFAULT_SITE_PKGS)
    ap.add_argument("--fast-dir", type=Path, default=DEFAULT_FAST_DIR)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    print(f"=== patch_r15_continuous_batching ({'CHECK' if args.check else 'APPLY'}) ===", flush=True)
    ad_site = args.site_packages / "k31_adaptive_dspark.py"
    mr_path = args.site_packages / "vllm" / "v1" / "worker" / "gpu" / "model_runner.py"

    c1 = _apply_edits(ad_site, edits_k31_adaptive_dspark(), args.check)
    c2 = _apply_edits(mr_path, edits_model_runner(), args.check)

    # Mirror k31_adaptive_dspark.py copy into fast_dir if distinct copy exists
    c3 = False
    ad_fast = args.fast_dir / "k31_adaptive_dspark.py"
    if ad_fast.is_file() and ad_fast.resolve() != ad_site.resolve():
        same = ad_fast.read_bytes() == ad_site.read_bytes()
        if not same:
            c3 = True
            if not args.check:
                shutil.copy2(ad_site, ad_fast)
        tag = "OK-SYNCED" if same else ("WOULD-SYNC" if args.check else "SYNCED")
        print(f"[{tag:11s}] {ad_fast}", flush=True)

    if args.check:
        if c1 or c2 or c3:
            print("[CHECK-FAIL ] Unpatched continuous-batching changes pending.", flush=True)
            return 1
        print("[DONE ] patch_r15_continuous_batching --check PASSED (100% patched & synced).", flush=True)
        return 0

    for pyf in (ad_site, mr_path):
        py_compile.compile(str(pyf), doraise=True)
        print(f"[ok   ] py_compile passed on {pyf}", flush=True)

    print(f"[DONE ] patch_r15_continuous_batching completed cleanly (changed={c1 or c2 or c3}).", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
